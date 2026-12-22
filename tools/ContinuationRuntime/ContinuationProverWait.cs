// Certificate for "one more T-spin is certain, whatever comes before the next T" (not in the Rust solver).
// A board has a T-spin ready now. The other columns are split into parking areas. Every non-T piece is dropped into a parking area
// until the T arrives, so all later boards lie between the board b and b + (parking columns filled up to row 19). It is enough that
//   1. the T reaches the pose on all these boards: each shift and drop is legal with the parking columns full, and each turn uses
//      a kick test that is legal with full parking columns while the earlier tests are blocked by b itself;
//   2. ground, corners and the completed row of that T-spin come from b itself;
//   3. no row can be completed while parking: every row that parking can touch keeps an empty cell of b outside the parking columns;
//   4. the areas hold the non-T pieces that can come before the T, in every order (Rise: any pieces; else ProverParkingGame).
// Rows 20 and above stay empty, so a piece can be turned and moved above any column and then dropped.
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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

    private readonly ProverParkingGame _parking = new();

    /// <summary>Counts the questions to the parking game that were not answered from its memory.</summary>
    public int GamesPlayed => _parking.Played;

    /// <summary>
    /// Is a T-spin certain when the next T comes after the `length` known pieces of `rest` (none is a T) and then the pieces of the
    /// bag set `bag`? hold: piece in hold after the placement that led here (7 = none, + 8 = locked). spins = 2: two T-spins are ready
    /// one after the other, and the second one is certain with the T after the next (more than two: tried, not worth the time).
    /// limit: the claim is only made for at most so many pieces
    /// between `rest` and the T (one T-spin only).
    /// </summary>
    public bool Wait(ref ProverBoard b, int hold, uint rest, int length, int bag, int spins, int limit = ProverParkingGame.NoLimit)
    {
        if (!MayClear(ref b)) return false;
        FreePlanes(ref b);
        Legal(T);
        if (!SpinPoses()) return false;
        if (spins > 1)
        {
            // necessary: the T-spins are there without any parking
            if (!Follows(ref b)) return false;
            FreePlanes(ref b);
            Legal(T);
            SpinPoses();
        }
        _legal.AsSpan().CopyTo(_base);
        var pieces = length + Math.Min(limit, ProverWorker.LongestWait(bag) + 6 * (spins - 1));
        Span<int> heights = stackalloc int[10];
        for (var x = 0; x < 10; x++) heights[x] = 32 - BitOperations.LeadingZeroCount(ProverBoard.At(ref b, x));
        Span<ulong> poses = stackalloc ulong[10];
        poses.Clear();
        // first column of the pose -> widths in use (bit 0: 2 columns, bit 1: 3 columns)
        for (var r = 0; r < 4; r++)
            for (var x = Xa; x <= Xb; x++)
                if (_pose[r * Nx + x] != 0) poses[x - 4 + MinX[T * 4 + r]] |= 1UL << (MaxX[T * 4 + r] - MinX[T * 4 + r] - 1);
        // column sets that stay free: the columns of a pose, with one more on either side
        Span<int> sets = stackalloc int[MaxSets];
        var (count, tries) = (0, 0);
        for (var c = 0; c < 10; c++)
            for (var w = 2; w <= 3; w++)
            {
                if ((poses[c] >> (w - 2) & 1) == 0) continue;
                var set = ((1 << w) - 1) << c;
                foreach (var more in (ReadOnlySpan<int>)[set, set | set >> 1, (set | set << 1) & 1023])
                    if (count < MaxSets && (more != set || sets[..count].IndexOf(set) < 0)) sets[count++] = more;
            }
        for (var i = 0; i < count; i++)
        {
            if (Try(ref b, sets[i], heights)) return true;
            // two T-spins in different places
            for (var j = 0; spins > 1 && j < count; j++)
                if ((sets[i] & sets[j]) == 0 && Try(ref b, sets[i] | sets[j], heights)) return true;
        }
        return false;

        bool Try(ref ProverBoard b, int free, Span<int> heights)
        {
            // an area where parking could complete a row stays free too
            var capacity = Areas(ref b, heights, ref free);
            if (free == 1023) return pieces == 0 && Holds(ref b, free, 0, heights);
            if (Holds(ref b, free, capacity, heights)) return true;
            // parking on one side only
            for (var x = 0; x < 10; x++)
            {
                if ((free >> x & 1) != 0 || x > 0 && (free >> (x - 1) & 1) == 0) continue;
                var run = Run(free, x);
                var other = free | run;
                if (other == 1023) continue;
                capacity = Areas(ref b, heights, ref other);
                if (other != 1023 && Holds(ref b, other, capacity, heights)) return true;
            }
            return false;
        }

        bool Holds(ref ProverBoard b, int free, int capacity, Span<int> heights)
        {
            var room = 0;
            for (var x = 0; x < 10; x++) if ((free >> x & 1) == 0) room += 20 - heights[x] + 3 * (spins - 1);
            if (capacity < pieces && room < 4 * (pieces - 1) || ++tries > MaxTries || !Reaches(ref b, free)) return false;
            var cleared = 0;
            var ok = true;
            if (spins > 1)
            {
                cleared = Second(ref b, free);
                ok = cleared > 0;
            }
            ok = ok && (capacity >= pieces || _parking.Fits(ProverParkingGame.Surface(heights, free), hold, rest, length, bag, spins, cleared, limit));
            if (ok) WaitFree = free;
            else if (spins > 1) // the planes of the first T-spin are needed again
            {
                FreePlanes(ref b);
                Legal(T);
                SpinPoses();
                _legal.AsSpan().CopyTo(_base);
            }
            return ok;
        }
    }

    /// <summary>Tests: Wait for one given set of free columns.</summary>
    internal bool StillWaits(ref ProverBoard b, int free, int hold, uint rest, int length, int bag, int spins, int limit = ProverParkingGame.NoLimit)
    {
        Span<int> heights = stackalloc int[10];
        for (var x = 0; x < 10; x++) heights[x] = 32 - BitOperations.LeadingZeroCount(b[x]);
        var same = free;
        var capacity = Areas(ref b, heights, ref same);
        FreePlanes(ref b);
        Legal(T);
        if (same != free || !SpinPoses()) return false;
        _legal.AsSpan().CopyTo(_base);
        if (!Reaches(ref b, free)) return false;
        var cleared = spins > 1 ? Second(ref b, free) : 0;
        return (spins == 1 || cleared > 0) && (capacity >= length + Math.Min(limit, ProverWorker.LongestWait(bag) + 6 * (spins - 1))
            || _parking.Fits(ProverParkingGame.Surface(heights, free), hold, rest, length, bag, spins, cleared, limit));
    }

    /// <summary>Is there a T-spin after which another one is there? SpinPoses has run for the board.</summary>
    private bool Follows(ref ProverBoard b)
    {
        if (!Closure(T, ProverBoard.Top(b), _legal)) return false;
        _follow.Count = 0;
        Spins(ref b, _follow);
        for (var i = 0; i < _follow.Count; i++) if (HasSpin(ref _follow.Items[i])) return true;
        return false;
    }

    private readonly ProverBoards _follow = new();
    private const int MaxSets = 32, MaxTries = 48;

    /// <summary>Columns from x on that are not free.</summary>
    private static int Run(int free, int x)
    {
        var run = 0;
        for (; x < 10 && (free >> x & 1) == 0; x++) run |= 1 << x;
        return run;
    }

    /// <summary>
    /// Number of arbitrary pieces that certainly fit in the columns that are not free. Columns where parking could complete a row
    /// (no empty cell of the row in a free column) are added to `free` first.
    /// </summary>
    private static int Areas(ref ProverBoard b, ReadOnlySpan<int> heights, ref int free)
    {
        while (true)
        {
            uint open = 0;
            for (var x = 0; x < 10; x++) if ((free >> x & 1) != 0) open |= ~ProverBoard.At(ref b, x);
            var (capacity, before) = (0, free);
            for (var x = 0; x < 10; x++)
            {
                if ((free >> x & 1) != 0) continue;
                var run = Run(before, x);
                var to = x + BitOperations.PopCount((uint)run);
                var low = 20;
                for (var c = x; c < to; c++) low = Math.Min(low, heights[c]);
                // rows from the lowest surface up to row 19
                if ((~open & Full20) >> low != 0) free |= run;
                else capacity += ProverParking.Capacity(heights[x..to]);
                x = to;
            }
            if (free == before) return capacity;
        }
    }

    /// <summary>Tests: bit x = column x that the last successful Wait keeps free of parked pieces.</summary>
    public int WaitFree { get; private set; }

    /// <summary>
    /// After Reaches: most rows cleared by a T-spin that leaves another one ready which stays reachable with the same parking columns; 0 = none.
    /// The first one must clear the same rows on every board between b and b with full parking columns: then all boards after it lie
    /// between the two boards after it, and the argument for one T-spin applies again.
    /// </summary>
    private int Second(ref ProverBoard b, int free)
    {
        _firsts.Count = 0;
        for (var r = 0; r < 4; r++)
            for (var x = Xa; x <= Xb; x++)
            {
                var s = T * 4 + r;
                for (var m = _turned[r * Nx + x] & _pose[r * Nx + x]; m != 0; m &= m - 1)
                {
                    var y = B0 - BitOperations.TrailingZeroCount(m);
                    var o = b;
                    for (var i = s * 4; i < s * 4 + 4; i++) o[x - 4 + CellX[i]] |= 1u << (y + CellY[i]);
                    uint full = Full20, filled = Full20;
                    for (var c = 0; c < 10; c++)
                    {
                        full &= o[c];
                        if ((free >> c & 1) != 0) filled &= o[c];
                    }
                    if (full == 0 || full != filled) continue;
                    for (var c = 0; c < 10; c++) o[c] = Bmi2.ParallelBitExtract(o[c], ~full);
                    _firsts.Add(o);
                }
            }
        Span<int> heights = stackalloc int[10];
        var most = 0;
        for (var i = 0; i < _firsts.Count; i++)
        {
            ref var o = ref _firsts.Items[i];
            var rows = (ProverBoard.Cells(b) + 4 - ProverBoard.Cells(o)) / 10;
            if (rows <= most) continue;
            if (!MayClear(ref o)) continue;
            for (var x = 0; x < 10; x++) heights[x] = 32 - BitOperations.LeadingZeroCount(o[x]);
            var same = free;
            Areas(ref o, heights, ref same);
            if (same != free) continue; // parking could complete a row
            FreePlanes(ref o);
            Legal(T);
            if (!SpinPoses()) continue;
            _legal.AsSpan().CopyTo(_base);
            if (Reaches(ref o, free)) most = rows;
        }
        return most;
    }

    private readonly ProverBoards _firsts = new();

    /// <summary>Does a T reach one of the poses in _pose on every board between b and b with the columns that are not free filled?</summary>
    private bool Reaches(ref ProverBoard b, int free)
    {
        FreePlanes(ref b);
        for (var x = 0; x < 10; x++) if ((free >> x & 1) == 0) _free[x + 4] &= (1UL << (B0 - 19)) - 1; // only rows 20 and above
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
