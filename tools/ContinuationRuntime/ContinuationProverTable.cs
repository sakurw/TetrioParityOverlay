// Shared table of proven bounds. Every entry is a fact about a position (board, hold, 5 visible pieces, bag set, n), so entries stay
// valid for later positions and games; old ones are only replaced first. Full 256-bit keys: no false hits.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>10 x 20 bits of board + 56 bits of tag. The tag is never 0.</summary>
internal readonly struct ProverKey(ulong a, ulong b, ulong c, ulong d)
{
    public readonly ulong A = a, B = b, C = c, D = d;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ProverKey Make(ref ProverBoard b, ulong tag)
    {
        return new ProverKey(Three(ref b, 0) | (tag & 15) << 60, Three(ref b, 3) | (tag >> 4 & 15) << 60,
            Three(ref b, 6) | (tag >> 8 & 15) << 60, ProverBoard.At(ref b, 9) | (tag >> 12) << 20);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static ulong Three(ref ProverBoard b, int x) =>
            ProverBoard.At(ref b, x) | (ulong)ProverBoard.At(ref b, x + 1) << 20 | (ulong)ProverBoard.At(ref b, x + 2) << 40;
    }

    public ulong Hash
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            return Mix(Mix(Mix(Mix(0, A), B), C), D);

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static ulong Mix(ulong h, ulong v)
            {
                h = (BitOperations.RotateLeft(h, 23) ^ v) * 0x9E37_79B9_7F4A_7C15;
                return h ^ h >> 29;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Is(in ProverKey k) => ((A ^ k.A) | (B ^ k.B) | (C ^ k.C) | (D ^ k.D)) == 0;
}

/// <summary>
/// Copy of an entry. Per piece that can be revealed next (deterministic search: index 0): bounds of the value, and the largest
/// budget + 1 with which a proof of "value = 1" failed (0 = not tried).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct ProverRecord
{
    private Floats _lo, _hi;
    private ulong _tried;

    [InlineArray(7)]
    private struct Floats { private float _v; }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly float Lo(int p) => _lo[p];
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly float Hi(int p) => _hi[p];
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly int Tried(int p) => (int)(_tried >> 8 * p & 255);

    public void Clear()
    {
        for (var p = 0; p < 7; p++) (_lo[p], _hi[p]) = (0, 1);
        _tried = 0;
    }

    /// <summary>Bounds only ever get tighter, so facts found by several threads can be merged in any order.</summary>
    public void Merge(int p, float lo, float hi, int tried)
    {
        if (lo > _lo[p]) _lo[p] = lo;
        if (hi < _hi[p]) _hi[p] = hi;
        if (tried > Tried(p)) _tried = (_tried & ~(255UL << 8 * p)) | (ulong)tried << 8 * p;
    }
}

internal sealed class ProverTable
{
    private const int RecordWords = 8;

    [StructLayout(LayoutKind.Sequential)]
    private struct Entry
    {
        public ulong A, B, C, D;
        public ProverRecord Record;
        public uint Work;
        public int Age;
        public int Version; // odd while a thread writes
    }

    private readonly Entry[] _entries;
    private readonly ulong _mask;
    private int _age = 1;

    public ProverTable(int megabytes)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(megabytes, 1);
        var n = Math.Min(((ulong)megabytes << 20) / (ulong)Unsafe.SizeOf<Entry>(), 1UL << 30);
        _entries = new Entry[BitOperations.IsPow2(n) ? n : BitOperations.RoundUpToPowerOf2(n) >> 1];
        _mask = (ulong)_entries.Length - 2;
        if (Unsafe.SizeOf<ProverRecord>() != RecordWords * 8) throw new InvalidOperationException("record size");
    }

    public int Capacity => _entries.Length;

    /// <summary>Entries written from now on are kept longer than older ones.</summary>
    public void NextAge() => _age++;

    public void Clear() => Array.Clear(_entries);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Find(in ProverKey k, out ProverRecord record)
    {
        ref var e = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_entries), (nint)(k.Hash & _mask));
        return Read(ref e, k, out record) || Read(ref Unsafe.Add(ref e, 1), k, out record);
    }

    private static bool Read(ref Entry e, in ProverKey k, out ProverRecord record)
    {
        Unsafe.SkipInit(out record);
        while (true)
        {
            var version = Volatile.Read(ref e.Version);
            // Volatile reads are not reordered: the copy lies between the two reads of the version.
            var same = Volatile.Read(ref e.D) == k.D && Volatile.Read(ref e.A) == k.A && Volatile.Read(ref e.B) == k.B && Volatile.Read(ref e.C) == k.C;
            if (same)
            {
                ref var from = ref Unsafe.As<ProverRecord, ulong>(ref e.Record);
                ref var to = ref Unsafe.As<ProverRecord, ulong>(ref record);
                for (var i = 0; i < RecordWords; i++) Unsafe.Add(ref to, i) = Volatile.Read(ref Unsafe.Add(ref from, i));
            }
            if ((version & 1) == 0 && Volatile.Read(ref e.Version) == version) return same;
            Thread.SpinWait(4);
        }
    }

    /// <summary>Adds what was found out about piece p; lo and hi are rounded outwards. work = nodes spent on it.</summary>
    public void Put(in ProverKey k, int p, double lo, double hi, int tried, long work)
    {
        var (l, h) = ((float)lo, (float)hi);
        if (l > lo) l = MathF.BitDecrement(l);
        if (h < hi) h = MathF.BitIncrement(h);
        ref var e = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_entries), (nint)(k.Hash & _mask));
        var spent = (uint)Math.Min(work, uint.MaxValue);
        // the two entries of a pair are guarded by the version of the first one while an entry is chosen
        Lock(ref e);
        ref var second = ref Unsafe.Add(ref e, 1);
        if (Holds(ref e, k)) Merge(ref e);
        else
        {
            Lock(ref second);
            if (!Holds(ref second, k))
            {
                ref var old = ref Keep(ref second) < Keep(ref e) ? ref second : ref e;
                (old.A, old.B, old.C, old.D) = (k.A, k.B, k.C, k.D);
                old.Record.Clear();
                old.Work = 0;
                Merge(ref old);
            }
            else Merge(ref second);
            Unlock(ref second);
        }
        Unlock(ref e);

        void Merge(ref Entry x)
        {
            x.Record.Merge(p, l, h, tried);
            x.Work = (uint)Math.Min((ulong)x.Work + spent, uint.MaxValue);
            x.Age = _age;
        }

        static bool Holds(ref Entry x, in ProverKey k) => x.D == k.D && x.A == k.A && x.B == k.B && x.C == k.C;

        static void Lock(ref Entry x)
        {
            while (true)
            {
                var v = Volatile.Read(ref x.Version);
                if ((v & 1) == 0 && Interlocked.CompareExchange(ref x.Version, v + 1, v) == v) return;
                Thread.SpinWait(4);
            }
        }

        static void Unlock(ref Entry x) => Volatile.Write(ref x.Version, x.Version + 1);
    }

    /// <summary>Worth of an entry: its work, one eighth of it per position since it was last written.</summary>
    private long Keep(ref Entry e) => (e.D | e.C | e.B | e.A) == 0 ? -1 : (long)e.Work + 1 >> Math.Min(3 * (_age - e.Age), 40);
}
