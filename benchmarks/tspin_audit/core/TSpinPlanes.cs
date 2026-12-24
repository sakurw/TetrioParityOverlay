// Bit-board kernel of the complete T-spin enumerator: boards as ten column words, reachability of a piece on whole planes
// (16 lanes of 32 bits per rotation, Vector256), bit-parallel test for T-spin slots. Same code as benchmarks/tspin_audit/fast_cs,
// which was checked against the native enumerator and the brute-force truth. Rules: TetrioCorrected, spawn (3, 20), ceiling 20.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

internal sealed class TSpinPlanes
{
    public const int T = 5, O = 3, Ceil = 20, Stride = 24, Pad = 4;
    private static readonly (int X, int Y)[][][] Cells = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
    private static readonly (int To, (int X, int Y)[] Offsets, int Upgrade)[][][] Kicks = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r =>
        new[] { 1, 3, 2 }.Select(d =>
        {
            var to = (r + d) % 4;
            var off = new[] { (0, 0) }.Concat(p == O ? [] : ContinuationMoveGenerator.KickOffsets(p, r, to, ContinuationRulesTable.TetrioCorrected)).ToArray();
            var up = off.Length > 4 && ContinuationMoveGenerator.UpgradeOffset(r, to) is { } u && u == off[4] ? 4 : 99;
            return (to, off, up);
        }).ToArray()).ToArray()).ToArray();
    private static readonly int[][] MaxDy = Cells.Select(p => p.Select(r => r.Max(c => c.Y)).ToArray()).ToArray();
    private static readonly (int R, int Ox, int Oy)[][] Canon = MakeCanon();
    private static readonly (int Dy, int Min, int W)[][] TRows = Enumerable.Range(0, 4).Select(r => Enumerable.Range(0, 3)
        .Select(dy => (dy, Cells[T][r].Where(c => c.Y == dy).Select(c => c.X).DefaultIfEmpty(0).Min(), Cells[T][r].Count(c => c.Y == dy))).Where(t => t.Item3 > 0).ToArray()).ToArray();

    private static (int, int, int)[][] MakeCanon()
    {
        var canon = new (int, int, int)[7][];
        for (var p = 0; p < 7; p++)
        {
            canon[p] = new (int, int, int)[4];
            for (var r = 0; r < 4; r++)
            {
                canon[p][r] = (r, 0, 0);
                var a = Cells[p][r].OrderBy(c => c).ToArray();
                for (var c = 0; c < r; c++)
                {
                    var b = Cells[p][c].OrderBy(x => x).ToArray();
                    var (ox, oy) = (a[0].X - b[0].X, a[0].Y - b[0].Y);
                    if (Enumerable.Range(0, 4).All(i => a[i].X - b[i].X == ox && a[i].Y - b[i].Y == oy)) { canon[p][r] = (c, ox, oy); break; }
                }
            }
        }
        return canon;
    }

    // planes: 4 rotations x 24 lanes (4 lanes of padding on both sides, lane x + 2 at offset Pad)
    public readonly uint[] _free = new uint[4 * Stride], _reach = new uint[4 * Stride], _spin = new uint[4 * Stride], _upg = new uint[4 * Stride],
        _ground = new uint[4 * Stride], _cand = new uint[4 * Stride], _pend = new uint[4 * Stride], _n = new uint[Stride], _c = new uint[Stride], _land = new uint[Stride];
    public long Searches;
    private readonly uint[] _own = new uint[4 * Stride]; // resting poses per rotation before rotations with the same cells are merged

    /// <summary>
    /// The pose to name for the merged placement (r, lane, bit) of Ground: the lowest rotation with these cells in which the piece
    /// really comes to rest there (a pose list by rotation has it under exactly this name).
    /// </summary>
    public (int Rotation, int X, int Y) Name(int p, int r, int xi, int b)
    {
        if ((At(_own, r, xi) >> b & 1) != 0) return (r, xi - 2, b - 3);
        for (var other = r + 1; other < 4; other++)
        {
            var (cr, ox, oy) = Canon[p][other];
            if (cr != r || other == r) continue;
            var (lane, bit) = (xi - ox, b - oy);
            if ((uint)lane < 13 && (uint)bit < 32 && (At(_own, other, lane) >> bit & 1) != 0) return (other, lane - 2, bit - 3);
        }
        throw new InvalidOperationException("a merged placement without a pose");
    }

    /// <summary>Can the piece at (r, lane, bit) be dropped straight down from the spawn height in this rotation?</summary>
    public bool Straight(int r, int xi, int b) => (~At(_free, r, xi) >> b & ((1u << (24 - b)) - 1)) == 0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ref uint At(uint[] a, int r, int lane) => ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(a), r * Stride + Pad + lane);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<uint> Lo(uint[] a, int r, int shift = 0) => Vector256.LoadUnsafe(ref At(a, r, -shift));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<uint> Hi(uint[] a, int r, int shift = 0) => Vector256.LoadUnsafe(ref At(a, r, 8 - shift));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(uint[] a, int r, Vector256<uint> lo, Vector256<uint> hi) { lo.StoreUnsafe(ref At(a, r, 0)); hi.StoreUnsafe(ref At(a, r, 8)); }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<uint> Shift(Vector256<uint> v, int s) => s >= 0 ? Vector256.ShiftLeft(v, s) : Vector256.ShiftRightLogical(v, -s);

    public void Prepare(ReadOnlySpan<uint> cols, int p)
    {
        Searches++;
        Span<uint> pad = stackalloc uint[24];
        pad.Clear();
        for (var c = 0; c < 10; c++) pad[c + 6] = ~cols[c] & 0x0FFFFFFF;
        var nr = p == O ? 1 : 4;
        for (var r = 0; r < nr; r++)
        {
            var cells = Cells[p][r];
            for (var xi = 0; xi < 13; xi++)
            {
                var f = 0x7FFFFFFFu;
                foreach (var (dx, dy) in cells) f &= pad[4 + dx + xi] << (3 - dy);
                At(_free, r, xi) = f;
            }
        }
    }

    /// <summary>Reachability of piece p from the free planes; fills reach and ground, for the T also spin and upg.</summary>
    /// <summary>Passes of the last Flood, and whether it stopped before the end because every T candidate was settled.</summary>
    public int Passes;
    public bool Early;
    private readonly uint[] _needUp = new uint[4 * Stride]; // T candidates that are full only when the upgrade kick ends there

    /// <summary>
    /// For the T search of a board whose candidates (TSlots) are in _cand: stop as soon as every candidate is known to be a T-spin
    /// of a settled kind. A candidate that is reached by a rotation stays so; its kind is settled when it does not hang on the
    /// upgrade kick, or that kick has come. Candidates that never arrive need the whole search.
    /// </summary>
    public bool FloodForCandidates(ReadOnlySpan<uint> cols)
    {
        Array.Clear(_needUp);
        for (var r = 0; r < 4; r++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = At(_cand, r, xi);
                while (g != 0)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    if (TStatic(cols, r, xi, b) == 1) At(_needUp, r, xi) |= 1u << b;
                }
            }
        return Flood(cols, T, candidates: true);
    }

    public bool Flood(ReadOnlySpan<uint> cols, int p, bool candidates = false)
    {
        Passes = 0;
        Early = false;
        var nr = p == O ? 1 : 4;
        if ((At(_free, 0, 5) >> 23 & 1) == 0) return false;
        Array.Clear(_reach);
        Array.Clear(_pend);
        var isT = p == T;
        if (isT) { Array.Clear(_spin); Array.Clear(_upg); }
        uint any = 0;
        for (var c = 0; c < 10; c++) any |= cols[c];
        var top = 32 - BitOperations.LeadingZeroCount(any);
        if (top >= 20) { At(_reach, 0, 5) = 1u << 23; At(_pend, 0, 5) = 1u << 23; }
        else
        {
            var sky = ((1u << 24) - 1) & ~((1u << (top + 3)) - 1);
            for (var r = 0; r < nr; r++)
                for (var i = 0; i < 13; i++) At(_reach, r, i) = At(_pend, r, i) = At(_free, r, i) & sky;
        }
        while (true)
        {
            var work = false;
            for (var r = 0; r < nr; r++)
            {
                var (nLo, nHi) = (Lo(_pend, r), Hi(_pend, r));
                if ((nLo | nHi) == Vector256<uint>.Zero) continue;
                work = true;
                Store(_pend, r, Vector256<uint>.Zero, Vector256<uint>.Zero);
                var (fLo, fHi) = (Lo(_free, r), Hi(_free, r));
                var (rLo, rHi) = (Lo(_reach, r), Hi(_reach, r));
                while (true)
                {
                    var dLo = Vector256.ShiftRightLogical(nLo, 1) & fLo & ~rLo;
                    var dHi = Vector256.ShiftRightLogical(nHi, 1) & fHi & ~rHi;
                    rLo |= dLo; rHi |= dHi; nLo |= dLo; nHi |= dHi;
                    var grew = dLo | dHi;
                    Store(_n, 0, nLo, nHi);
                    for (var k = -1; k <= 1; k += 2)
                    {
                        dLo = Lo(_n, 0, k) & fLo & ~rLo;
                        dHi = Hi(_n, 0, k) & fHi & ~rHi;
                        rLo |= dLo; rHi |= dHi; nLo |= dLo; nHi |= dHi;
                        grew |= dLo | dHi;
                    }
                    if (grew == Vector256<uint>.Zero) break;
                }
                Store(_reach, r, rLo, rHi);
                if (p == O) continue;
                Store(_n, 0, nLo, nHi);
                for (var d = 0; d < 3; d++)
                {
                    var (to, offsets, up) = Kicks[p][r][d];
                    var (cLo, cHi) = (nLo, nHi);
                    Store(_c, 0, cLo, cHi);
                    for (var a = 0; a < offsets.Length; a++)
                    {
                        var (kx, ky) = offsets[a];
                        var lLo = Shift(Lo(_c, 0, kx), ky) & Lo(_free, to);
                        var lHi = Shift(Hi(_c, 0, kx), ky) & Hi(_free, to);
                        if ((lLo | lHi) == Vector256<uint>.Zero) continue;
                        if (isT)
                        {
                            Store(_spin, to, Lo(_spin, to) | lLo, Hi(_spin, to) | lHi);
                            if (a == up) Store(_upg, to, Lo(_upg, to) | lLo, Hi(_upg, to) | lHi);
                        }
                        var (tLo, tHi) = (Lo(_reach, to), Hi(_reach, to));
                        Store(_pend, to, Lo(_pend, to) | (lLo & ~tLo), Hi(_pend, to) | (lHi & ~tHi));
                        Store(_reach, to, tLo | lLo, tHi | lHi);
                        Store(_land, 0, lLo, lHi);
                        cLo &= ~Shift(Lo(_land, 0, -kx), -ky);
                        cHi &= ~Shift(Hi(_land, 0, -kx), -ky);
                        if ((cLo | cHi) == Vector256<uint>.Zero) break;
                        Store(_c, 0, cLo, cHi);
                    }
                }
            }
            if (!work) break;
            Passes++;
            if (candidates)
            {
                var open = Vector256<uint>.Zero;
                for (var r = 0; r < 4; r++)
                    open |= (Lo(_cand, r) & ~Lo(_spin, r)) | (Hi(_cand, r) & ~Hi(_spin, r)) | (Lo(_needUp, r) & ~Lo(_upg, r)) | (Hi(_needUp, r) & ~Hi(_upg, r));
                if (open == Vector256<uint>.Zero) { Early = true; break; }
            }
        }
        return true;
    }

    public void Ground(int p)
    {
        var nr = p == O ? 1 : 4;
        for (var r = 0; r < nr; r++)
        {
            var keep = (1u << (Ceil + 3 - MaxDy[p][r])) - 1;
            for (var i = 0; i < 13; i++) At(_ground, r, i) = At(_own, r, i) = At(_reach, r, i) & ~(At(_free, r, i) << 1) & keep;
        }
        for (var r = 0; r < nr; r++)
        {
            var (cr, ox, oy) = Canon[p][r];
            if (cr == r) continue;
            for (var i = 0; i < 13; i++)
            {
                var g = At(_ground, r, i);
                if (g == 0) continue;
                At(_ground, cr, i + ox) |= oy >= 0 ? g << oy : g >> -oy;
                At(_ground, r, i) = 0;
            }
        }
    }

    private readonly uint[] _m = new uint[48]; // rows that miss exactly 1 / 2 / 3 adjacent cells from lane x + 2 on (set by TSlots)
    private static readonly (int From, int X, int Y)[][] UpgradeInto = Enumerable.Range(0, 4).Select(to => Enumerable.Range(0, 4)
        .Where(from => ContinuationMoveGenerator.UpgradeOffset(from, to) is not null)
        .Select(from => (from, ContinuationMoveGenerator.UpgradeOffset(from, to)!.Value.X, ContinuationMoveGenerator.UpgradeOffset(from, to)!.Value.Y)).ToArray()).ToArray();

    /// <summary>Lines the T at (r, lane, bit) clears (after TSlots).</summary>
    public int TLines(int r, int xi, int b)
    {
        var n = 0;
        foreach (var (dy, min, w) in TRows[r]) n += (int)(_m[16 * (w - 1) + xi + min] >> (b - 3 + dy) & 1);
        return n;
    }

    /// <summary>
    /// What a T resting there can be, whatever way it comes (after TSlots): 2 = full only (both front corners), 0 = mini only,
    /// 1 = mini, or full when the upgrade kick ends there (three corners and a free place that kick could come from).
    /// </summary>
    public int TStatic(ReadOnlySpan<uint> cols, int r, int xi, int b)
    {
        var (px, py) = (xi - 1, b - 2);
        int a = Occ(cols, px - 1, py + 1), bb = Occ(cols, px + 1, py + 1), c = Occ(cols, px - 1, py - 1), d = Occ(cols, px + 1, py - 1);
        if (a + bb + c + d < 3) return 0;
        if ((r switch { 0 => a + bb, 1 => bb + d, 2 => c + d, _ => a + c }) == 2) return 2;
        foreach (var (from, ox, oy) in UpgradeInto[r])
        {
            var (lane, bit) = (xi - ox, b - oy);
            if ((uint)lane < 13 && (uint)bit < 31 && (At(_free, from, lane) >> bit & 1) != 0) return 1;
        }
        return 0;
    }

    public bool TSlots(ReadOnlySpan<uint> cols)
    {
        Prepare(cols, T);
        Span<uint> pre = stackalloc uint[11], suf = stackalloc uint[11];
        var m = _m.AsSpan();
        pre[0] = 0xFFFFF; suf[10] = 0xFFFFF;
        for (var c = 0; c < 10; c++) { pre[c + 1] = pre[c] & cols[c]; }
        for (var c = 9; c >= 0; c--) { suf[c] = suf[c + 1] & cols[c]; }
        m.Clear();
        for (var x = 0; x < 10; x++)
        {
            var e0 = ~cols[x];
            m[x + 2] = pre[x] & e0 & suf[x + 1];
            if (x < 9)
            {
                var e1 = e0 & ~cols[x + 1];
                m[16 + x + 2] = pre[x] & e1 & suf[x + 2];
                if (x < 8) m[32 + x + 2] = pre[x] & e1 & ~cols[x + 2] & suf[x + 3];
            }
        }
        uint any = 0;
        for (var r = 0; r < 4; r++)
        {
            var keep = (1u << (Ceil + 3 - MaxDy[T][r])) - 1;
            for (var xi = 0; xi < 13; xi++)
            {
                uint c = 0;
                foreach (var (dy, min, w) in TRows[r]) c |= m[16 * (w - 1) + xi + min] << (3 - dy);
                var f = At(_free, r, xi);
                c &= f & ~(f << 1) & keep;
                var g = c;
                while (g != 0)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    var (px, py) = (xi - 1, b - 2);
                    var corners = Occ(cols, px - 1, py + 1) + Occ(cols, px + 1, py + 1) + Occ(cols, px - 1, py - 1) + Occ(cols, px + 1, py - 1);
                    if (corners < 3 && ((At(_free, r, xi - 1) >> b & 1) != 0 || (At(_free, r, xi + 1) >> b & 1) != 0 || (f >> (b + 1) & 1) != 0)) c &= ~(1u << b);
                }
                At(_cand, r, xi) = c;
                any |= c;
            }
        }
        return any != 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Occ(ReadOnlySpan<uint> cols, int x, int y) => (uint)x >= 10 || y < 0 || (cols[x] >> y & 1) != 0 ? 1 : 0;

    public int SpinKind(ReadOnlySpan<uint> cols, int r, int xi, int b)
    {
        if ((At(_spin, r, xi) >> b & 1) == 0) return 0;
        var (px, py) = (xi - 1, b - 2);
        int a = Occ(cols, px - 1, py + 1), bb = Occ(cols, px + 1, py + 1), c = Occ(cols, px - 1, py - 1), d = Occ(cols, px + 1, py - 1);
        if (a + bb + c + d >= 3)
        {
            var front = r switch { 0 => a + bb, 1 => bb + d, 2 => c + d, _ => a + c };
            return front == 2 || (At(_upg, r, xi) >> b & 1) != 0 ? 2 : 1;
        }
        return (At(_free, r, xi - 1) >> b & 1) == 0 && (At(_free, r, xi + 1) >> b & 1) == 0 && (At(_free, r, xi) >> (b + 1) & 1) == 0 ? 1 : 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Apply(ReadOnlySpan<uint> cols, int p, int r, int x, int y, Span<uint> o)
    {
        cols.CopyTo(o);
        foreach (var (dx, dy) in Cells[p][r]) o[x + dx] |= 1u << (y + dy);
        var full = o[0] & o[1] & o[2] & o[3] & o[4] & o[5] & o[6] & o[7] & o[8] & o[9];
        if (full == 0) return 0;
        for (var c = 0; c < 10; c++) o[c] = Bmi2.ParallelBitExtract(o[c], ~full);
        return BitOperations.PopCount(full);
    }

}
