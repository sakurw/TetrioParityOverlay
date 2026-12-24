// Move generator of the prover: all poses of one column at once in a ulong (bit 42 - y = row y), four columns per AVX2 vector.
// Port of benchmarks/exact_fullboard/src/movegen.rs. Same rules as ContinuationMoveGenerator with the TETR.IO I-kick table; the
// geometry and kick tables are read from there. Tests compare the children of both.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

/// <summary>10 columns of 20 bits, bit y = row y.</summary>
[InlineArray(10)]
internal struct ProverBoard
{
    private uint _column;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ref uint At(ref ProverBoard b, int x) => ref Unsafe.Add(ref Unsafe.As<ProverBoard, uint>(ref b), x);

    public static ProverBoard FromRows(ReadOnlySpan<ushort> rows)
    {
        var b = new ProverBoard();
        for (var y = 0; y < Math.Min(rows.Length, 20); y++)
            for (var x = 0; x < 10; x++) b[x] |= (uint)(rows[y] >> x & 1) << y;
        return b;
    }

    public static void ToRows(in ProverBoard b, Span<ushort> rows)
    {
        rows.Clear();
        for (var y = 0; y < 20; y++)
            for (var x = 0; x < 10; x++) rows[y] |= (ushort)((b[x] >> y & 1) << x);
    }

    /// <summary>Number of rows up to the highest filled cell.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Top(in ProverBoard board)
    {
        ref var b = ref Unsafe.AsRef(in board);
        var all = At(ref b, 0) | At(ref b, 1) | At(ref b, 2) | At(ref b, 3) | At(ref b, 4)
            | At(ref b, 5) | At(ref b, 6) | At(ref b, 7) | At(ref b, 8) | At(ref b, 9);
        return 32 - BitOperations.LeadingZeroCount(all);
    }

    /// <summary>Number of filled cells.</summary>
    public static int Cells(in ProverBoard b)
    {
        var n = 0;
        for (var x = 0; x < 10; x++) n += BitOperations.PopCount(b[x]);
        return n;
    }

    public static bool Same(in ProverBoard a, in ProverBoard b)
    {
        ref var p = ref Unsafe.As<ProverBoard, byte>(ref Unsafe.AsRef(in a));
        ref var q = ref Unsafe.As<ProverBoard, byte>(ref Unsafe.AsRef(in b));
        return Vector256.LoadUnsafe(ref p) == Vector256.LoadUnsafe(ref q)
            && Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref p, 32)) == Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref q, 32));
    }
}

/// <summary>Growing list that hands out references.</summary>
internal sealed class ProverBoards
{
    public ProverBoard[] Items = new ProverBoard[256];
    public int Count;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ref ProverBoard Add(in ProverBoard b)
    {
        if (Count == Items.Length) Array.Resize(ref Items, Count * 2);
        ref var r = ref Items[Count++];
        r = b;
        return ref r;
    }
}

/// <summary>One instance per thread (scratch planes).</summary>
internal sealed partial class ProverMoves
{
    public const uint Full20 = (1u << 20) - 1;
    public const int T = ContinuationValueConstants.TIndex;
    private const int B0 = 42, Nx = 20, Xa = 2, Xb = 12;
    private const ulong Field = ((1UL << 40) - 1) << 3;

    public static bool IsSupported => Avx2.IsSupported && Bmi2.IsSupported;

    // [piece * 16 + rotation * 4 + cell]
    private static readonly int[] CellX = new int[7 * 16], CellY = new int[7 * 16];
    // [piece * 4 + rotation]: smallest / largest x and y of the cells
    private static readonly int[] MinX = new int[28], MaxX = new int[28], MinY = new int[28], MaxY = new int[28];
    // [(piece * 4 + rotation) * 4 + dy]: smallest / largest x in that row of the piece
    private static readonly int[] RowMin = new int[112], RowMax = new int[112];

    private readonly record struct Kick(int X, int Down, int Up); // Down / Up: shift of the flipped column, one of them is 0

    /// <summary>[(piece * 4 + from) * 3 + turn - 1], to = from + turn.</summary>
    private static readonly Kick[][] Kicks = new Kick[7 * 4 * 3][];

    static ProverMoves()
    {
        for (var p = 0; p < 7; p++)
            for (var r = 0; r < 4; r++)
            {
                var cells = ContinuationMoveGenerator.LocalCells(p, r);
                var s = p * 4 + r;
                for (var i = 0; i < 4; i++) (CellX[s * 4 + i], CellY[s * 4 + i]) = cells[i];
                (MinX[s], MaxX[s]) = (cells.Min(c => c.X), cells.Max(c => c.X));
                (MinY[s], MaxY[s]) = (cells.Min(c => c.Y), cells.Max(c => c.Y));
                for (var dy = 0; dy < 4; dy++)
                {
                    var row = cells.Where(c => c.Y == dy).ToArray();
                    (RowMin[s * 4 + dy], RowMax[s * 4 + dy]) = row.Length == 0 ? (9, -9) : (row.Min(c => c.X), row.Max(c => c.X));
                }
                for (var d = 1; d < 4; d++)
                    Kicks[s * 3 + d - 1] =
                    [
                        new Kick(0, 0, 0),
                        .. ContinuationMoveGenerator.KickOffsets(p, r, (r + d) & 3, ContinuationRulesTable.TetrioCorrected)
                            .Select(k => new Kick(k.X, Math.Max(k.Y, 0), Math.Max(-k.Y, 0))),
                    ];
            }
    }

    private readonly ulong[] _free = new ulong[Nx + 4], _legal = new ulong[4 * Nx], _seen = new ulong[4 * Nx], _turned = new ulong[4 * Nx], _pose = new ulong[4 * Nx];
    private readonly ulong[] _left = new ulong[Nx], _right = new ulong[Nx];
    private readonly ulong[] _lock = new ulong[4 * 10];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong Shift(ulong v, int dy) => dy >= 0 ? v >> dy : v << -dy;

    /// <summary>Extends the seeds s downwards (towards higher bits) through l.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong Fill(ulong s, ulong l) => s | (((l + s) ^ l) & l);

    private void FreePlanes(ref ProverBoard b)
    {
        ref var f = ref MemoryMarshal.GetArrayDataReference(_free);
        for (var x = 0; x < 10; x++)
        {
            ulong v = ProverBoard.At(ref b, x);
            // bit y -> bit 42 - y
            v = (v >> 1 & 0x5555555555555555) | (v & 0x5555555555555555) << 1;
            v = (v >> 2 & 0x3333333333333333) | (v & 0x3333333333333333) << 2;
            v = (v >> 4 & 0x0F0F0F0F0F0F0F0F) | (v & 0x0F0F0F0F0F0F0F0F) << 4;
            Unsafe.Add(ref f, x + 4) = Field & ~(BinaryPrimitives(v) >> 21);
        }

        static ulong BinaryPrimitives(ulong v) => System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(v);
    }

    private void Legal(int s, int r)
    {
        ref var f = ref MemoryMarshal.GetArrayDataReference(_free);
        ref var l = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_legal), r * Nx);
        ref var cx = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(CellX), s * 4);
        ref var cy = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(CellY), s * 4);
        for (var x = Xa; x <= Xb; x += 4)
        {
            var v = Vector256<ulong>.AllBitsSet;
            for (var i = 0; i < 4; i++)
                v &= Avx2.ShiftLeftLogical(Vector256.LoadUnsafe(ref Unsafe.Add(ref f, x + Unsafe.Add(ref cx, i))), Vector128.CreateScalar((ulong)Unsafe.Add(ref cy, i)));
            v.StoreUnsafe(ref Unsafe.Add(ref l, x));
        }
    }

    /// <summary>
    /// All turns r -> r + d with their kick tests; returns the rotation as a bit when a pose was new. A test ends the turn when its
    /// pose is in `stops` (= legal, except in Wait) and counts when the pose is legal.
    /// </summary>
    private static uint Turn(Kick[] kicks, int r, int d, ref ulong legal, ref ulong stops, ref ulong seen, ref ulong target)
    {
        var to = (r + d) & 3;
        ref var l = ref Unsafe.Add(ref legal, to * Nx);
        ref var e = ref Unsafe.Add(ref stops, to * Nx);
        ref var t = ref Unsafe.Add(ref target, to * Nx);
        ref var s = ref Unsafe.Add(ref seen, r * Nx + Xa);
        var (a, b, c) = (Vector256.LoadUnsafe(ref s), Vector256.LoadUnsafe(ref Unsafe.Add(ref s, 4)), Vector256.LoadUnsafe(ref Unsafe.Add(ref s, 8)));
        var fresh = Vector256<ulong>.Zero;
        foreach (var k in kicks)
        {
            var (down, up) = (Vector128.CreateScalar((ulong)k.Down), Vector128.CreateScalar((ulong)k.Up));
            ref var lk = ref Unsafe.Add(ref l, Xa + k.X);
            ref var ek = ref Unsafe.Add(ref e, Xa + k.X);
            ref var tk = ref Unsafe.Add(ref t, Xa + k.X);
            a = Step(a, ref lk, ref ek, ref tk, down, up, ref fresh);
            b = Step(b, ref Unsafe.Add(ref lk, 4), ref Unsafe.Add(ref ek, 4), ref Unsafe.Add(ref tk, 4), down, up, ref fresh);
            c = Step(c, ref Unsafe.Add(ref lk, 8), ref Unsafe.Add(ref ek, 8), ref Unsafe.Add(ref tk, 8), down, up, ref fresh);
            if ((a | b | c) == Vector256<ulong>.Zero) break;
        }
        return fresh != Vector256<ulong>.Zero ? 1u << to : 0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<ulong> Step(Vector256<ulong> rest, ref ulong l, ref ulong e, ref ulong t, Vector128<ulong> down, Vector128<ulong> up, ref Vector256<ulong> fresh)
        {
            var moved = Avx2.ShiftLeftLogical(Avx2.ShiftRightLogical(rest, down), up);
            var hit = moved & Vector256.LoadUnsafe(ref l);
            var end = moved & Vector256.LoadUnsafe(ref e);
            var old = Vector256.LoadUnsafe(ref t);
            fresh |= Vector256.AndNot(hit, old);
            (old | hit).StoreUnsafe(ref t);
            return Vector256.AndNot(rest, Avx2.ShiftLeftLogical(Avx2.ShiftRightLogical(end, up), down));
        }
    }

    private uint Spread(int p, int r, ref ulong stops)
    {
        ref var l0 = ref MemoryMarshal.GetArrayDataReference(_legal);
        ref var s0 = ref MemoryMarshal.GetArrayDataReference(_seen);
        ref var l = ref Unsafe.Add(ref l0, r * Nx);
        ref var s = ref Unsafe.Add(ref s0, r * Nx);
        ulong prev = 0, added = 0;
        for (var x = Xa; x <= Xb; x++)
        {
            var lx = Unsafe.Add(ref l, x);
            prev = Fill(Unsafe.Add(ref s, x) | (prev & lx), lx);
            Unsafe.Add(ref s, x) = prev;
        }
        prev = 0;
        for (var x = Xb; x >= Xa; x--)
        {
            var lx = Unsafe.Add(ref l, x);
            var old = Unsafe.Add(ref s, x);
            prev = Fill(old | (prev & lx), lx);
            added |= prev ^ old;
            Unsafe.Add(ref s, x) = prev;
        }
        var dirty = (added != 0 ? 1u : 0u) << r;
        if (p == 3) return dirty;
        var k = (p * 4 + r) * 3;
        dirty |= Turn(Kicks[k], r, 1, ref l0, ref stops, ref s0, ref s0);
        dirty |= Turn(Kicks[k + 2], r, 3, ref l0, ref stops, ref s0, ref s0);
        dirty |= Turn(Kicks[k + 1], r, 2, ref l0, ref stops, ref s0, ref s0);
        return dirty;
    }

    private void Legal(int p)
    {
        for (var r = 0; r < (p == 3 ? 1 : 4); r++) Legal(p * 4 + r, r);
    }

    /// <summary>Reachable poses among the legal ones; false = the piece can not spawn.</summary>
    private bool Closure(int p, int top, ulong[] stops)
    {
        var states = p == 3 ? 1 : 4;
        const ulong start = 1UL << (B0 - 20);
        if ((_legal[7] & start) == 0) return false;
        // Rows >= top are empty, so there every pose with y <= 20 inside the walls is reachable: starting from all of them gives
        // the same closure faster.
        _seen.AsSpan().Clear();
        for (var r = 0; r < states; r++)
        {
            var low = top - MinY[p * 4 + r];
            var m = ((1UL << (B0 - low + 1)) - 1) & ~((1UL << (B0 - 20)) - 1);
            for (var x = Xa; x <= Xb; x++) _seen[r * Nx + x] = _legal[r * Nx + x] & m;
        }
        _seen[7] |= start;
        var dirty = (1u << states) - 1;
        while (dirty != 0)
            for (var r = 0; r < states; r++)
                if ((dirty >> r & 1) != 0) dirty = (dirty & ~(1u << r)) | Spread(p, r, ref MemoryMarshal.GetArrayDataReference(stops));
        return true;
    }

    /// <summary>Appends every distinct child of a non-T placement or a T-spin (p = 5) of a board without full rows.</summary>
    public void Expand(ref ProverBoard b, int p, ProverBoards to)
    {
        FreePlanes(ref b);
        Legal(p);
        if (p == T && !SpinPoses() || !Closure(p, ProverBoard.Top(b), _legal)) return;
        if (p == T) Spins(ref b, to);
        else Placements(ref b, p, to);
    }

    /// <summary>Is there a row that one T could complete? It has at most 3 empty cells.</summary>
    private static bool MayClear(ref ProverBoard b)
    {
        uint c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        for (var x = 0; x < 10; x++)
        {
            var e = ~ProverBoard.At(ref b, x);
            c4 |= c3 & e;
            c3 |= c2 & e;
            c2 |= c1 & e;
            c1 |= e;
        }
        return (~c4 & Full20) != 0;
    }

    /// <summary>Is there any T-spin placement?</summary>
    public bool HasSpin(ref ProverBoard b)
    {
        if (!MayClear(ref b)) return false;
        FreePlanes(ref b);
        Legal(T);
        if (!SpinPoses() || !Closure(T, ProverBoard.Top(b), _legal)) return false;
        Turned(_legal);
        var any = Vector256<ulong>.Zero;
        for (var i = 0; i < 4 * Nx; i += 4) any |= Vector256.LoadUnsafe(ref _turned[i]) & Vector256.LoadUnsafe(ref _pose[i]);
        return any != Vector256<ulong>.Zero;
    }

    /// <summary>
    /// Poses of a T that would be T-spins clearing a row if a turn reached them, from the legal poses alone (_pose); false = none,
    /// which saves the search for reachable poses.
    /// </summary>
    private bool SpinPoses()
    {
        // rows complete left of column c: _left[c + 4]; from column c to the right: _right[c + 4]
        ref var left = ref MemoryMarshal.GetArrayDataReference(_left);
        ref var right = ref MemoryMarshal.GetArrayDataReference(_right);
        ref var free = ref MemoryMarshal.GetArrayDataReference(_free);
        var v = Field;
        Unsafe.Add(ref left, 4) = v;
        for (var x = 4; x < 14; x++) Unsafe.Add(ref left, x + 1) = v &= ~Unsafe.Add(ref free, x);
        var already = Vector256.Create(v != 0 ? ~0UL : 0); // rows that were full before: never in a search
        v = Field;
        Unsafe.Add(ref right, 14) = v;
        for (var x = 13; x >= 4; x--) Unsafe.Add(ref right, x) = v &= ~Unsafe.Add(ref free, x);
        var any = Vector256<ulong>.Zero;
        var walls = Vector256.Create(3UL);
        for (var r = 0; r < 4; r++)
        {
            var s = T * 4 + r;
            var (ylo, yhi) = (MinY[s], MaxY[s]);
            var inside = Vector256.Create(~0UL << (B0 - 19 + yhi));
            ref var legal = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_legal), r * Nx);
            ref var pose = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_pose), r * Nx);
            for (var x = Xa; x <= Xb; x += 4)
            {
                var l = Vector256.LoadUnsafe(ref Unsafe.Add(ref legal, x));
                var complete = already;
                for (var dy = ylo; dy <= yhi; dy++)
                    complete |= Avx2.ShiftLeftLogical(Vector256.LoadUnsafe(ref Unsafe.Add(ref left, x + RowMin[s * 4 + dy]))
                        & Vector256.LoadUnsafe(ref Unsafe.Add(ref right, x + RowMax[s * 4 + dy] + 1)), Vector128.CreateScalar((ulong)dy));
                // corners: bottom = the row of the origin, top = two rows higher; walls and the floor count as filled
                var (bl, br) = (~Vector256.LoadUnsafe(ref Unsafe.Add(ref free, x)), ~Vector256.LoadUnsafe(ref Unsafe.Add(ref free, x + 2)));
                var (tl, tr) = (bl << 2 | walls, br << 2 | walls);
                var three = (bl & br & (tl | tr)) | (tl & tr & (bl | br));
                var moves = Vector256.LoadUnsafe(ref Unsafe.Add(ref legal, x - 1)) | Vector256.LoadUnsafe(ref Unsafe.Add(ref legal, x + 1)) | l << 1;
                var m = Vector256.AndNot(l, l >>> 1) & inside & complete & (three | ~moves);
                m.StoreUnsafe(ref Unsafe.Add(ref pose, x));
                any |= m;
            }
        }
        return any != Vector256<ulong>.Zero;
    }

    /// <summary>Poses that a turn reaches.</summary>
    private void Turned(ulong[] stops)
    {
        _turned.AsSpan().Clear();
        ref var l0 = ref MemoryMarshal.GetArrayDataReference(_legal);
        ref var s0 = ref MemoryMarshal.GetArrayDataReference(_seen);
        ref var t0 = ref MemoryMarshal.GetArrayDataReference(_turned);
        for (var r = 0; r < 4; r++)
            for (var d = 1; d < 4; d++) Turn(Kicks[(T * 4 + r) * 3 + d - 1], r, d, ref l0, ref MemoryMarshal.GetArrayDataReference(stops), ref s0, ref t0);
    }

    /// <summary>clears: also those that complete a row (it stays in the board).</summary>
    private void Placements(ref ProverBoard b, int p, ProverBoards to, bool clears = false)
    {
        // rows complete without the columns lo..hi: pre[lo] & suf[hi + 1] (flipped bits)
        Span<ulong> pre = stackalloc ulong[11], suf = stackalloc ulong[11];
        pre[0] = suf[10] = Field;
        for (var c = 0; c < 10; c++) pre[c + 1] = pre[c] & ~_free[c + 4];
        for (var c = 9; c >= 0; c--) suf[c] = suf[c + 1] & ~_free[c + 4];
        if (pre[10] != 0) return;
        var states = p == 3 ? 1 : 4;
        var orient = p == 3 ? 1 : p is 0 or 4 or 6 ? 2 : 4; // rotations with different cells
        _lock.AsSpan().Clear();
        for (var r = 0; r < states; r++)
        {
            var (o, s) = (r % orient, p * 4 + r);
            for (var c = 0; c < 10 + MinX[s] - MaxX[s]; c++)
            {
                var x = r * Nx + c - MinX[s] + 4;
                _lock[o * 10 + c] |= Shift(_seen[x] & ~(_legal[x] >> 1), MinY[s] - MinY[p * 4 + o]);
            }
        }
        for (var r = 0; r < orient; r++)
        {
            var s = p * 4 + r;
            var (lo, ylo, yhi) = (MinX[s], MinY[s], MaxY[s]);
            for (var c = 0; c < 10 + lo - MaxX[s]; c++)
            {
                var m = _lock[r * 10 + c] & (~0UL << (B0 - 19 + yhi));
                if (m == 0) continue;
                if (!clears) for (var dy = ylo; dy <= yhi; dy++) m &= ~((pre[c + RowMin[s * 4 + dy] - lo] & suf[c + RowMax[s * 4 + dy] - lo + 1]) << dy);
                while (m != 0)
                {
                    var y = B0 - BitOperations.TrailingZeroCount(m);
                    m &= m - 1;
                    ref var o = ref to.Add(b);
                    for (var i = s * 4; i < s * 4 + 4; i++) o[c - lo + CellX[i]] |= 1u << (y + CellY[i]);
                }
            }
        }
    }

    private void Spins(ref ProverBoard b, ProverBoards to)
    {
        var from = to.Count;
        Turned(_legal);
        Span<uint> pre = stackalloc uint[11], suf = stackalloc uint[11];
        pre[0] = suf[10] = Full20;
        for (var c = 0; c < 10; c++) pre[c + 1] = pre[c] & b[c];
        for (var c = 9; c >= 0; c--) suf[c] = suf[c + 1] & b[c];
        for (var r = 0; r < 4; r++)
        {
            var s = T * 4 + r;
            var (lo, ylo, yhi) = (MinX[s], MinY[s], MaxY[s]);
            for (var c = 0; c + MaxX[s] - lo < 10; c++)
            {
                var x = c - lo + 4;
                var at = r * Nx + x;
                var m = _turned[at] & _pose[at];
                while (m != 0)
                {
                    var y = B0 - BitOperations.TrailingZeroCount(m);
                    m &= m - 1;
                    var full = pre[10];
                    for (var dy = ylo; dy <= yhi; dy++)
                        full |= ((pre[c + RowMin[s * 4 + dy] - lo] & suf[c + RowMax[s * 4 + dy] - lo + 1]) >> (y + dy) & 1) << (y + dy);
                    if (full == 0) continue;
                    var o = b;
                    for (var i = s * 4; i < s * 4 + 4; i++) o[c - lo + CellX[i]] |= 1u << (y + CellY[i]);
                    for (var i = 0; i < 10; i++) o[i] = Bmi2.ParallelBitExtract(o[i], ~full);
                    var known = false;
                    for (var i = from; i < to.Count && !known; i++) known = ProverBoard.Same(to.Items[i], o);
                    if (!known) to.Add(o);
                }
            }
        }
    }
}
