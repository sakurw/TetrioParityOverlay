// C# port of the kernel of benchmarks/tspin_audit/fast (version 2): column boards, reachability on whole planes with Vector256,
// bit-parallel slot test, the last layer streamed. One thread. Rule tables from tools/ContinuationRuntime (TetrioCorrected).
//   time <states.tsv> <out.jsonl> <max k> <clears 0|1> <t-setup 0|1>
//       per position and k (each k its own run): [ms, full pairs, mini pairs of exactly k, 0, searches, children, slot tests, T searches]
// The output has the form of the native "time2", so check_fast.py compares both with the counting run.
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using TetrioParity.ContinuationRuntime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var maxK = int.Parse(args[3]);
var (clears, tsetup) = (args[4] != "0", args[5] != "0");
using var output = new StreamWriter(args[2]);
var search = new Enumerator();
foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
{
    var f = line.Split('\t');
    var rows = f[1].Split(',').Select(int.Parse).ToArray();
    var cols = new uint[10];
    for (var y = 0; y < rows.Length; y++) for (var c = 0; c < 10; c++) cols[c] |= (uint)(rows[y] >> c & 1) << y;
    var flow = new Flow(byte.Parse(f[2]), byte.Parse(f[3]), 0, f[4] == "0");
    var next = f[5].Split(',').Select(byte.Parse).ToArray();
    var parts = new List<string>();
    for (var k = 1; k <= maxK; k++)
    {
        var clock = Stopwatch.StartNew();
        var (full, mini) = search.Run(cols, flow, next, k, clears, tsetup);
        parts.Add($"[{clock.Elapsed.TotalMilliseconds:F3},{full},{mini},0,{search.Searches},{search.Children},{search.SlotTests},{search.TSearches}]");
    }
    output.WriteLine($"{{\"i\":{f[0]},\"first_t\":{flow.UntilT(next)},\"threads\":1,\"k\":[{string.Join(',', parts)}]}}");
}

public readonly record struct Flow(byte Cur, byte Hold, byte Qi, bool Can)
{
    public const int T = 5;
    public int Options(byte[] next, Span<(byte Piece, Flow After)> o)
    {
        var n = 0;
        byte At(int i) => i < next.Length ? next[i] : (byte)8;
        if (Cur < 7) o[n++] = (Cur, new Flow(At(Qi), Hold, (byte)Math.Min(Qi + 1, 15), true));
        if (Can)
        {
            if (Hold < 7) { if (Hold != Cur) o[n++] = (Hold, new Flow(At(Qi), Cur, (byte)Math.Min(Qi + 1, 15), true)); }
            else if (At(Qi) < 7 && At(Qi) != Cur) o[n++] = (At(Qi), new Flow(At(Qi + 1), Cur, (byte)Math.Min(Qi + 2, 15), true));
        }
        return n;
    }
    public bool PlayableT(byte[] next)
    {
        Span<(byte, Flow)> o = stackalloc (byte, Flow)[2];
        var n = Options(next, o);
        for (var i = 0; i < n; i++) if (o[i].Item1 == T) return true;
        return false;
    }
    public int UntilT(byte[] next)
    {
        if (Cur == T) return 1;
        if (Hold == T) return Can ? 1 : 2;
        for (var i = Qi; i < next.Length; i++)
            if (next[i] == T)
            {
                var ahead = i - Qi;
                return Hold == 7 && Can && Cur < 7 ? Math.Max(1, ahead + 1) : ahead + 2;
            }
        return 99;
    }
}

public readonly record struct Key(ulong A, ulong B, ulong C, ulong D)
{
    public static Key Pack(ReadOnlySpan<uint> c) => new(c[0] | (ulong)c[1] << 20 | (ulong)c[2] << 40, c[3] | (ulong)c[4] << 20 | (ulong)c[5] << 40,
        c[6] | (ulong)c[7] << 20 | (ulong)c[8] << 40, c[9]);
    public void Unpack(Span<uint> c)
    {
        c[0] = (uint)A & 0xFFFFF; c[1] = (uint)(A >> 20) & 0xFFFFF; c[2] = (uint)(A >> 40) & 0xFFFFF;
        c[3] = (uint)B & 0xFFFFF; c[4] = (uint)(B >> 20) & 0xFFFFF; c[5] = (uint)(B >> 40) & 0xFFFFF;
        c[6] = (uint)C & 0xFFFFF; c[7] = (uint)(C >> 20) & 0xFFFFF; c[8] = (uint)(C >> 40) & 0xFFFFF;
        c[9] = (uint)D;
    }
    public override int GetHashCode()
    {
        var h = (A * 0x9E3779B97F4A7C15 ^ BitOperations.RotateLeft(B, 23)) * 0xD6E8FEB86659FD93;
        h = (h ^ BitOperations.RotateLeft(C, 41) ^ D) * 0x9E3779B97F4A7C15;
        return (int)(h >> 32);
    }
}

public sealed unsafe class Gen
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
    public bool Flood(ReadOnlySpan<uint> cols, int p)
    {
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
        }
        return true;
    }

    public void Ground(int p)
    {
        var nr = p == O ? 1 : 4;
        for (var r = 0; r < nr; r++)
        {
            var keep = (1u << (Ceil + 3 - MaxDy[p][r])) - 1;
            for (var i = 0; i < 13; i++) At(_ground, r, i) = At(_reach, r, i) & ~(At(_free, r, i) << 1) & keep;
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

    public bool TSlots(ReadOnlySpan<uint> cols)
    {
        Prepare(cols, T);
        Span<uint> pre = stackalloc uint[11], suf = stackalloc uint[11], m = stackalloc uint[48];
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

public sealed class Enumerator
{
    private const int T = Gen.T, O = Gen.O;
    private readonly Gen _s = new(), _t = new();
    public long Searches => _s.Searches + _t.Searches;
    public long Children, SlotTests, TSearches;
    private readonly HashSet<(Key, int)> _found = [], _foundNext = [];

    private void Finals(ReadOnlySpan<uint> cols, HashSet<(Key, int)> found)
    {
        SlotTests++;
        if (!_t.TSlots(cols)) return;
        TSearches++;
        if (!_t.Flood(cols, T)) return;
        var key = Key.Pack(cols);
        for (var r = 0; r < 4; r++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = Gen.At(_t._cand, r, xi) & Gen.At(_t._reach, r, xi) & Gen.At(_t._spin, r, xi);
                while (g != 0)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    found.Add((key, _t.SpinKind(cols, r, xi, b) << 16 | r << 12 | xi << 6 | b));
                }
            }
    }

    /// <summary>Full and mini T-spins (distinct board before the T and T placement) with exactly maxK placements.</summary>
    public (int Full, int Mini) Run(uint[] root, Flow flow, byte[] next, int maxK, bool clears, bool tsetup)
    {
        _s.Searches = _t.Searches = Children = SlotTests = TSearches = 0;
        var layer = new List<(Key Board, Flow Flow)> { (Key.Pack(root), flow) };
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10];
        Span<(byte Piece, Flow After)> options = stackalloc (byte, Flow)[2];
        for (var k = 1; k <= maxK; k++)
        {
            _found.Clear();
            _foundNext.Clear();
            var streaming = k + 1 == maxK;
            var seen = new HashSet<(Key, Flow)>();
            var nextLayer = new List<(Key, Flow)>();
            foreach (var (board, fl) in layer)
            {
                board.Unpack(cols);
                if (fl.PlayableT(next)) Finals(cols, _found);
                if (k == maxK) continue;
                var n = fl.Options(next, options);
                for (var i = 0; i < n; i++)
                {
                    var (p, after) = options[i];
                    if (after.UntilT(next) > maxK - k || (p == T && !tsetup)) continue;
                    _s.Prepare(cols, p);
                    if (!_s.Flood(cols, p)) continue;
                    _s.Ground(p);
                    var tNext = after.PlayableT(next);
                    var nr = p == O ? 1 : 4;
                    for (var r = 0; r < nr; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = Gen.At(_s._ground, r, xi);
                            while (g != 0)
                            {
                                var b = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                var lines = Gen.Apply(cols, p, r, xi - 2, b - 3, child);
                                if (lines > 0 && (!clears || (p == T && _s.SpinKind(cols, r, xi, b) != 0))) continue;
                                Children++;
                                if (streaming)
                                {
                                    if (tNext) Finals(child, _foundNext);
                                    continue;
                                }
                                var key = Key.Pack(child);
                                if (seen.Add((key, after))) nextLayer.Add((key, after));
                            }
                        }
                }
            }
            if (k == maxK) return Count(_found);
            if (streaming) return Count(_foundNext);
            layer = nextLayer;
        }
        return (0, 0);
    }

    private static (int, int) Count(HashSet<(Key, int)> found)
    {
        var full = found.Count(e => e.Item2 >> 16 == 2);
        return (full, found.Count - full);
    }
}
