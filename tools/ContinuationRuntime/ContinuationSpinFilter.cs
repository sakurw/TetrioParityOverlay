// Which placements on a board can create a T-spin at all? Most children of a board have none, and the test for it needs the poses a T
// can reach. One search on the parent answers it for nearly all children: a placement only fills cells, so a T reaches in the child
// at most what it reaches in the parent when every kick may be used. Only the children that touch one of those poses are tested.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Result of ProverMoves.Filter for one board. Holds for the boards after one placement that clears no row.</summary>
internal sealed class SpinFilter
{
    private const int Row = 20;
    /// <summary>Longest run of cells of a piece in one row (I J L O S T Z).</summary>
    private static readonly int[] Longest = [4, 3, 3, 2, 2, 3, 2];

    private ProverBoard _parent, _near;
    private readonly ulong[] _seen = new ulong[Row];
    private readonly (int Column, int Length, int Y)[] _runs = new (int, int, int)[Row * 40];
    private int _count, _shortest;
    private bool _always, _any;

    /// <summary>[rotation * 20 + x]: the poses of a T that can be reached, or more; planes as in ProverMoves.</summary>
    public readonly ulong[] Reach = new ulong[80];

    /// <summary>The poses that a turn from one of those can reach, or more.</summary>
    public readonly ulong[] Turned = new ulong[80];

    public void Reset(in ProverBoard parent)
    {
        (_parent, _near, _count, _shortest, _always, _any) = (parent, default, 0, int.MaxValue, false, false);
        _seen.AsSpan().Clear();
    }

    /// <summary>No child is ruled out by where it is filled.</summary>
    public void Always() => _always = true;


    /// <summary>A pose that already completes a row: a cell of the piece next to it could make it a T-spin.</summary>
    public void Near(int column, int y)
    {
        _any = true;
        var rows = y > 0 ? 31u << (y - 1) : 15u;
        for (var x = Math.Max(0, column - 1); x <= Math.Min(9, column + 3); x++) _near[x] |= rows;
    }

    /// <summary>A pose that completes row y when a piece fills `empty`, the other empty cells of that row (bit x).</summary>
    public void Fill(int empty, int y)
    {
        var column = BitOperations.TrailingZeroCount(empty);
        var run = empty >> column;
        if ((run & (run + 1)) != 0 || run > 15) return; // no piece fills it alone
        var length = BitOperations.PopCount((uint)run);
        var bit = 1UL << (column + 10 * (length - 1));
        if ((_seen[y] & bit) != 0) return;
        _seen[y] |= bit;
        _runs[_count++] = (column, length, y);
        _shortest = Math.Min(_shortest, length);
    }

    /// <summary>False: no placement of the piece creates a T-spin.</summary>
    public bool Possible(int piece) => _always || _any || _shortest <= Longest[piece];

    /// <summary>False: the child has no T-spin.</summary>
    public bool Possible(ref ProverBoard child)
    {
        if (_always) return true;
        var near = 0u;
        for (var x = 0; x < 10; x++) near |= (ProverBoard.At(ref child, x) ^ ProverBoard.At(ref _parent, x)) & ProverBoard.At(ref _near, x);
        if (near != 0) return true;
        foreach (var (column, length, y) in _runs.AsSpan(0, _count))
        {
            var all = ProverBoard.At(ref child, column);
            for (var i = 1; i < length; i++) all &= ProverBoard.At(ref child, column + i);
            if ((all >> y & 1) != 0) return true;
        }
        return false;
    }
}

internal sealed partial class ProverMoves
{
    private static readonly ulong[] NoStops = new ulong[4 * Nx];
    private readonly ulong[] _region = new ulong[Nx];

    /// <summary>
    /// `to` = poses of a T that can be reached, or more: a pose leads to every legal pose of any rotation at most KickX columns and KickY
    /// rows away. False: it can not spawn. After Legal(T).
    /// </summary>
    private bool Coarse(int top, ulong[] to)
    {
        if ((_legal[7] & 1UL << (B0 - 20)) == 0) return false;
        ref var region = ref MemoryMarshal.GetArrayDataReference(_region);
        ref var legal = ref MemoryMarshal.GetArrayDataReference(_legal);
        // seeds: the air above the board, as in Closure
        var air = Vector256.Create(((1UL << (B0 - top + 1)) - 1) & ~((1UL << (B0 - 20)) - 1));
        Span<Vector256<ulong>> any = stackalloc Vector256<ulong>[3];
        for (var i = 0; i < 3; i++)
        {
            var x = Xa + 4 * i;
            any[i] = Vector256.LoadUnsafe(ref legal, (nuint)x) | Vector256.LoadUnsafe(ref legal, (nuint)(Nx + x))
                | Vector256.LoadUnsafe(ref legal, (nuint)(2 * Nx + x)) | Vector256.LoadUnsafe(ref legal, (nuint)(3 * Nx + x));
            (any[i] & air).StoreUnsafe(ref region, (nuint)x);
        }
        _region[7] |= 1UL << (B0 - 20);
        while (true)
        {
            var added = Vector256<ulong>.Zero;
            for (var i = 0; i < 3; i++)
            {
                var old = Vector256.LoadUnsafe(ref region, (nuint)(Xa + 4 * i));
                var next = old | Around(ref Unsafe.Add(ref region, Xa + 4 * i)) & any[i];
                added |= next ^ old;
                next.StoreUnsafe(ref region, (nuint)(Xa + 4 * i));
            }
            if (added == Vector256<ulong>.Zero) break;
        }
        ref var t = ref MemoryMarshal.GetArrayDataReference(to);
        for (var i = 0; i < 3; i++)
        {
            var x = Xa + 4 * i;
            var around = Around(ref Unsafe.Add(ref region, x));
            for (var r = 0; r < 4; r++) (around & Vector256.LoadUnsafe(ref legal, (nuint)(r * Nx + x))).StoreUnsafe(ref t, (nuint)(r * Nx + x));
        }
        return true;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<ulong> Around(ref ulong at)
        {
            var v = Vector256.LoadUnsafe(ref at) | Vector256.LoadUnsafe(ref Unsafe.Add(ref at, -KickX)) | Vector256.LoadUnsafe(ref Unsafe.Add(ref at, KickX));
            v |= v << 1 | v >>> 1;
            return v | v << 1 | v >>> 1; // KickY = 2
        }
    }

    private const int KickX = 1, KickY = 2;

    /// <summary>For the tests: the farthest kick of a T.</summary>
    internal static bool KicksFit => Kicks.AsSpan(T * 12, 12).ToArray().SelectMany(k => k).All(k => Math.Abs(k.X) <= KickX && Math.Max(k.Up, k.Down) <= KickY);

    /// <summary>HasSpin for a child of the board of the filter.</summary>
    public bool HasSpin(ref ProverBoard b, SpinFilter parent)
    {
        if (!parent.Possible(ref b)) return false;
        FreePlanes(ref b);
        Legal(T);
        if (!SpinPoses()) return false;
        if (!Meet(_pose, parent.Turned)) return false;
        // the turns that are possible here from any pose the parent allows
        for (var i = 0; i < 4 * Nx; i += 4) (Vector256.LoadUnsafe(ref _legal[i]) & Vector256.LoadUnsafe(ref parent.Reach[i])).StoreUnsafe(ref _seen[i]);
        Turned(_legal);
        if (!Meet(_pose, _turned)) return false;
        if (!Closure(T, ProverBoard.Top(b), _legal)) return false;
        Turned(_legal);
        return Meet(_pose, _turned);

        static bool Meet(ulong[] a, ulong[] b)
        {
            var any = Vector256<ulong>.Zero;
            for (var i = 0; i < 4 * Nx; i += 4) any |= Vector256.LoadUnsafe(ref a[i]) & Vector256.LoadUnsafe(ref b[i]);
            return any != Vector256<ulong>.Zero;
        }
    }

    /// <summary>b: a board without full rows.</summary>
    public void Filter(ref ProverBoard b, SpinFilter to)
    {
        to.Reset(b);
        Span<int> rows = stackalloc int[20];
        rows.Clear();
        for (var x = 0; x < 10; x++)
            for (var m = ProverBoard.At(ref b, x); m != 0; m &= m - 1) rows[BitOperations.TrailingZeroCount(m)] |= 1 << x;
        // rows that a T (at most 3 cells in a row) and a piece (at most 4) can complete, flipped as the planes
        var open = 0UL;
        for (var y = 0; y < 20; y++) if (BitOperations.PopCount((uint)rows[y]) >= 3) open |= 1UL << (B0 - y);
        if (open == 0) return;
        FreePlanes(ref b);
        Legal(T);
        if (!Coarse(ProverBoard.Top(b), to.Reach)) return;
        to.Reach.AsSpan().CopyTo(_seen);
        Turned(NoStops);
        _turned.AsSpan().CopyTo(to.Turned);
        for (var r = 0; r < 4; r++)
        {
            var s = T * 4 + r;
            var (ylo, yhi) = (MinY[s], MaxY[s]);
            var reach = 0UL;
            for (var dy = ylo; dy <= yhi; dy++) reach |= open << dy;
            reach &= ~0UL << (B0 - 19 + yhi);
            for (var x = Xa; x <= Xb; x++)
                for (var m = _turned[r * Nx + x] & reach; m != 0; m &= m - 1)
                {
                    var bit = BitOperations.TrailingZeroCount(m);
                    var y = B0 - bit;
                    for (var dy = ylo; dy <= yhi; dy++)
                    {
                        var (from, end) = (x - 4 + RowMin[s * 4 + dy], x - 4 + RowMax[s * 4 + dy]);
                        var empty = ~rows[y + dy] & 0x3FF & ~((1 << (end + 1)) - (1 << from));
                        if (empty != 0) { to.Fill(empty, y + dy); continue; }
                        if (SpinLike(r, x, bit)) { to.Always(); return; } // only the way there can be missing: any cell may change it
                        to.Near(x - 4, y);
                    }
                }
        }
    }

    /// <summary>The pose lies on something and has three corners or no way out, as in SpinPoses.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool SpinLike(int r, int x, int bit)
    {
        var at = r * Nx + x;
        if ((_legal[at] >> (bit + 1) & 1) != 0) return false;
        var (bl, br) = (~_free[x] >> bit & 1, ~_free[x + 2] >> bit & 1);
        var (tl, tr) = ((~_free[x] << 2 | 3) >> bit & 1, (~_free[x + 2] << 2 | 3) >> bit & 1);
        return bl + br + tl + tr >= 3 || ((_legal[at - 1] >> bit | _legal[at + 1] >> bit | _legal[at] << 1 >> bit) & 1) == 0;
    }

    private readonly List<ProverBoard> _after = [];

    /// <summary>
    /// Appends the moves of Moves(...) with the T-spin counts of the boards after them (CountSpins, one byte each). filter: Filter(b), used
    /// for every piece but T.
    /// </summary>
    public void Children(ref ProverBoard b, int p, SpinFilter filter, List<(ContinuationMove Move, ulong Spins)> to)
    {
        if (p != T)
        {
            _placed.Count = 0;
            Expand(ref b, p, _placed);
            for (var i = 0; i < _placed.Count; i++)
            {
                ref var child = ref _placed.Items[i];
                to.Add((new ContinuationMove(Key(ref child), false, 0, -1), HasSpin(ref child, filter) ? Packed(ref child) : 0));
            }
            return;
        }
        FindSpins(ref b);
        var first = to.Count;
        _after.Clear();
        foreach (var (after, code) in _found)
        {
            _after.Add(after);
            to.Add((new ContinuationMove(default, true, (byte)(code >> 8), (sbyte)(code & 255)), 0));
        }
        for (var i = 0; i < _after.Count; i++)
        {
            var after = _after[i];
            to[first + i] = (to[first + i].Move with { After = Key(ref after) }, Packed(ref after));
        }
    }

    private ulong Packed(ref ProverBoard b)
    {
        Span<int> count = stackalloc int[8];
        CountSpins(ref b, count);
        var v = 0UL;
        for (var k = 0; k < 8; k++) v |= (ulong)Math.Min(count[k], 255) << 8 * k;
        return v;
    }

    /// <summary>ContinuationStateKey.Make of the rows: six rows of 10 bits per word.</summary>
    private static ContinuationStateKey Key(ref ProverBoard b)
    {
        const ulong row = 1 | 1UL << 10 | 1UL << 20 | 1UL << 30 | 1UL << 40 | 1UL << 50;
        ulong k0 = 0, k1 = 0, k2 = 0, k3 = 0;
        for (var x = 0; x < 10; x++)
        {
            ulong c = ProverBoard.At(ref b, x);
            var bits = row << x;
            k0 |= Bmi2.X64.ParallelBitDeposit(c, bits);
            k1 |= Bmi2.X64.ParallelBitDeposit(c >> 6, bits);
            k2 |= Bmi2.X64.ParallelBitDeposit(c >> 12, bits);
            k3 |= Bmi2.X64.ParallelBitDeposit(c >> 18, bits & 0xFFFFF);
        }
        return new ContinuationStateKey(k0, k1, k2, k3);
    }
}
