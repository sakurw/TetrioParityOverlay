// Certificate for "one more T-spin is certain, whatever comes before the next T" (not in the Rust solver).
// A board has a T-spin ready now. The other columns are split into parking areas. Every non-T piece is dropped into a parking area
// until the T arrives, so all later boards lie between the board b and b + (parking columns filled up to row 19). It is enough that
//   1. the T reaches the pose on all these boards: each shift and drop is legal with the parking columns full, and each turn uses
//      a kick test that is legal with full parking columns while the earlier tests are blocked by b itself;
//   2. ground, corners and the completed row of that T-spin come from b itself;
//   3. no row can be completed while parking: every row that parking can touch keeps an empty cell of b outside the parking columns;
//   4. the areas hold as many arbitrary non-T pieces as can arrive before the T (Rise, worst case over the pieces).
// Rows 20 and above stay empty, so a piece can be turned and moved above any column and then dropped.
using System.Numerics;
using System.Runtime.Intrinsics;

namespace TetrioParity.ContinuationRuntime;

/// <summary>How many arbitrary non-T pieces fit on a surface of 2..6 columns.</summary>
internal static class ProverParking
{
    public const int MaxPieces = 12; // most non-T pieces between two T of a 7-bag sequence
    private const int MinWidth = 2, MaxWidth = 6;

    /// <summary>[width][profile * (MaxPieces + 1) + k]: rows by which the highest column grows at most when k pieces are parked well.</summary>
    private static readonly byte[]?[] Rise = Build();

    /// <summary>A profile digit is the depth of a column below the highest one, at most this.</summary>
    private static int Depth(int width) => width == 6 ? 3 : 4;

    /// <summary>Pieces that certainly fit below row 20. heights: one per column of the area.</summary>
    public static int Capacity(ReadOnlySpan<int> heights)
    {
        var w = heights.Length;
        if (w < MinWidth) return 0;
        if (w > MaxWidth)
        {
            var most = 0;
            for (var a = Math.Max(MinWidth, w - MaxWidth); a <= Math.Min(MaxWidth, w - MinWidth); a++)
                most = Math.Max(most, Capacity(heights[..a]) + Capacity(heights[a..]));
            return most;
        }
        var top = 0;
        foreach (var h in heights) top = Math.Max(top, h);
        // a deeper column counts as less deep: pieces then land at most as high as assumed
        var (at, d) = (0, Depth(w));
        foreach (var h in heights) at = at * (d + 1) + Math.Min(top - h, d);
        var rise = Rise[w].AsSpan(at * (MaxPieces + 1), MaxPieces + 1);
        var k = 0;
        while (k < MaxPieces && rise[k + 1] <= 20 - top) k++;
        return k;
    }

    private static byte[]?[] Build()
    {
        // per piece: orientations as (lowest, highest) row per column
        var shapes = Enumerable.Range(0, 7).Where(p => p != ProverMoves.T).Select(p => Enumerable.Range(0, 4).Select(r =>
        {
            var cells = ContinuationMoveGenerator.LocalCells(p, r);
            var (x0, y0) = (cells.Min(c => c.X), cells.Min(c => c.Y));
            return cells.GroupBy(c => c.X - x0).OrderBy(g => g.Key).Select(g => (Low: g.Min(c => c.Y) - y0, High: g.Max(c => c.Y) - y0)).ToArray();
        }).ToArray()).ToArray();
        var all = new byte[]?[MaxWidth + 1];
        for (var w = MinWidth; w <= MaxWidth; w++)
        {
            var d = Depth(w);
            var profiles = (int)Math.Pow(d + 1, w);
            // moves of every profile and piece: (next profile, rise of the highest column)
            var moves = new (int Next, int Rise)[profiles][][];
            int[] h = new int[w], g = new int[w];
            for (var i = 0; i < profiles; i++)
            {
                for (int x = w - 1, v = i; x >= 0; x--, v /= d + 1) h[x] = d - v % (d + 1); // highest column = d
                moves[i] = new (int, int)[shapes.Length][];
                for (var p = 0; p < shapes.Length; p++)
                {
                    var list = new List<(int, int)>();
                    foreach (var shape in shapes[p])
                        for (var x = 0; x + shape.Length <= w; x++)
                        {
                            var y = 0;
                            for (var c = 0; c < shape.Length; c++) y = Math.Max(y, h[x + c] - shape[c].Low);
                            h.CopyTo(g, 0);
                            for (var c = 0; c < shape.Length; c++) g[x + c] = y + shape[c].High + 1;
                            var top = d;
                            foreach (var v in g) top = Math.Max(top, v);
                            var next = 0;
                            foreach (var v in g) next = next * (d + 1) + Math.Min(top - v, d);
                            list.Add((next, top - d));
                        }
                    moves[i][p] = list.Distinct().ToArray();
                }
            }
            var rise = all[w] = new byte[profiles * (MaxPieces + 1)];
            for (var k = 1; k <= MaxPieces; k++)
                for (var i = 0; i < profiles; i++)
                {
                    var worst = 0;
                    foreach (var options in moves[i])
                    {
                        var best = 255;
                        foreach (var (next, r) in options) best = Math.Min(best, r + rise[next * (MaxPieces + 1) + k - 1]);
                        worst = Math.Max(worst, best);
                    }
                    rise[i * (MaxPieces + 1) + k] = (byte)worst;
                }
        }
        return all;
    }
}

internal sealed partial class ProverMoves
{
    private readonly ulong[] _base = new ulong[4 * Nx];

    /// <summary>
    /// Number k such that a T-spin is certain when the next T arrives after at most k other pieces; -1 = no T-spin ready or not
    /// certain at all. Not the largest possible k: stops as soon as `enough` is reached.
    /// </summary>
    public int Wait(ref ProverBoard b, int enough)
    {
        if (!MayClear(ref b)) return -1;
        FreePlanes(ref b);
        Legal(T);
        if (!SpinPoses()) return -1;
        _legal.AsSpan().CopyTo(_base);
        Span<int> heights = stackalloc int[10];
        for (var x = 0; x < 10; x++) heights[x] = 32 - BitOperations.LeadingZeroCount(ProverBoard.At(ref b, x));
        var best = -1;
        Span<ulong> poses = stackalloc ulong[10];
        poses.Clear();
        // first column of the pose -> widths in use (bit 0: 2 columns, bit 1: 3 columns)
        for (var r = 0; r < 4; r++)
            for (var x = Xa; x <= Xb; x++)
                if (_pose[r * Nx + x] != 0) poses[x - 4 + MinX[T * 4 + r]] |= 1UL << (MaxX[T * 4 + r] - MinX[T * 4 + r] - 1);
        for (var c = 0; c < 10; c++)
            for (var w = 2; w <= 3; w++)
            {
                if ((poses[c] >> (w - 2) & 1) == 0) continue;
                for (var extra = 0; extra < 3; extra++)
                {
                    var (lo, hi) = (c - (extra == 1 ? 1 : 0), c + w + (extra == 2 ? 1 : 0)); // columns lo..hi - 1 stay free
                    if (lo < 0 || hi > 10) continue;
                    var left = Area(ref b, heights, 0, lo, lo, hi);
                    var right = Area(ref b, heights, hi, 10, lo, hi);
                    // a gap of the other area can also be the empty cell that keeps a row open, but this is rarely needed
                    if (left + right > best && Reaches(ref b, left > 0 ? lo : 0, right > 0 ? hi : 10)) (best, WaitColumns) = (left + right, (left > 0 ? lo : 0, right > 0 ? hi : 10));
                    else
                    {
                        if (left > best && right > 0 && Reaches(ref b, lo, 10)) (best, WaitColumns) = (left, (lo, 10));
                        if (right > best && left > 0 && Reaches(ref b, 0, hi)) (best, WaitColumns) = (right, (0, hi));
                    }
                    if (best >= enough) return best;
                }
            }
        return best;
    }

    /// <summary>Tests: columns lo..hi - 1 that the last Wait keeps free of parked pieces.</summary>
    public (int Lo, int Hi) WaitColumns { get; private set; }

    /// <summary>Tests: capacity of the columns below lo and from hi on.</summary>
    public static int ParkingRoom(ProverBoard b, int lo, int hi)
    {
        Span<int> heights = stackalloc int[10];
        for (var x = 0; x < 10; x++) heights[x] = 32 - BitOperations.LeadingZeroCount(b[x]);
        return ProverParking.Capacity(heights[..lo]) + ProverParking.Capacity(heights[hi..]);
    }

    /// <summary>Capacity of the columns from..to - 1; 0 when parking there could complete a row (free columns lo..hi - 1).</summary>
    private static int Area(ref ProverBoard b, ReadOnlySpan<int> heights, int from, int to, int lo, int hi)
    {
        if (to - from < 2) return 0;
        uint open = 0;
        for (var x = lo; x < hi; x++) open |= ~ProverBoard.At(ref b, x);
        var low = 20;
        for (var x = from; x < to; x++) low = Math.Min(low, heights[x]);
        // rows from the lowest surface up to row 19 need an empty cell in the free columns
        if ((~open & Full20) >> low != 0) return 0;
        return ProverParking.Capacity(heights[from..to]);
    }

    /// <summary>Does a T reach one of the poses in _pose on every board between b and b with the columns below lo and from hi on filled?</summary>
    private bool Reaches(ref ProverBoard b, int lo, int hi)
    {
        FreePlanes(ref b);
        for (var x = 0; x < 10; x++) if (x < lo || x >= hi) _free[x + 4] &= (1UL << (B0 - 19)) - 1; // only rows 20 and above
        Legal(T);
        var any = Vector256<ulong>.Zero;
        for (var i = 0; i < 4 * Nx; i += 4) any |= Vector256.LoadUnsafe(ref _legal[i]) & Vector256.LoadUnsafe(ref _pose[i]);
        if (any == Vector256<ulong>.Zero || !Closure(T, 20, _base)) return false;
        Turned(_base);
        any = Vector256<ulong>.Zero;
        for (var i = 0; i < 4 * Nx; i += 4) any |= Vector256.LoadUnsafe(ref _turned[i]) & Vector256.LoadUnsafe(ref _pose[i]);
        return any != Vector256<ulong>.Zero;
    }
}
