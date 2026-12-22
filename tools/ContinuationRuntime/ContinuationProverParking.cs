// Parking game: can every order of the pieces that may come before the next T be stacked in the given columns below row 20?
// Used by the waiting certificate (ContinuationProverWait.cs). Only column heights matter there, so this is a small search of its own:
// the player places a piece on the surface of an area (or swaps it with the held one), then any piece that is left in the bag comes.
// Cells under an overhang count as filled, so the real board is never higher than the assumed one. "false" proves nothing.
using System.Numerics;

namespace TetrioParity.ContinuationRuntime;

/// <summary>One instance per thread. What was found out for a surface stays valid for every board.</summary>
internal sealed class ProverParkingGame
{
    private const int Slots = 1 << 16, Closed = 31, NoPiece = 6, Locked = 8, NodeLimit = 1500;
    public const int NoLimit = 15;
    private const int WideCount = 4;

    /// <summary>Orientation of a piece: lowest cell and height above the landing row per column.</summary>
    private readonly record struct Shape(int[] Low, int[] High);

    // index of the non-T pieces: I J L O S Z
    private static readonly int[] PieceIndex = [0, 1, 2, 3, 4, -1, 5];
    private static readonly Shape[][] Shapes = Enumerable.Range(0, 7).Where(p => p != ProverMoves.T).Select(p => Enumerable.Range(0, 4).Select(r =>
    {
        var cells = ContinuationMoveGenerator.LocalCells(p, r);
        var (x0, y0) = (cells.Min(c => c.X), cells.Min(c => c.Y));
        var columns = cells.GroupBy(c => c.X - x0).OrderBy(g => g.Key).ToArray();
        return new Shape(columns.Select(g => g.Min(c => c.Y) - y0).ToArray(), columns.Select(g => g.Max(c => c.Y) - y0 + 1).ToArray());
    }).DistinctBy(s => string.Join(",", s.Low) + "/" + string.Join(",", s.High)).ToArray()).ToArray();

    private readonly ulong[] _keys = new ulong[Slots];
    private readonly ushort[] _tags = new ushort[Slots]; // bags that follow, what they take away, and the limit
    private readonly bool[] _values = new bool[Slots];
    /// <summary>Calls of Fits that searched.</summary>
    public int Played { get; private set; }

    private int _nodes, _cleared, _spins;

    /// <summary>
    /// surface: 5 bits per column, height 0..20, or Closed for a column that is not used. rest: `length` known pieces (4 bits each, no T)
    /// that come first (hold: 7 = none, + 8 = locked); then the non-T pieces of the bag set `bag` in any order and those of the next bags, up to the spins-th T.
    /// limit: at most so many pieces come from the bags before the T.
    /// spins: 1 or 2; cleared: rows that the first of two T-spins takes away.
    /// </summary>
    public bool Fits(ulong surface, int hold, uint rest, int length, int bag, int spins, int cleared, int limit = NoLimit)
    {
        if ((hold & 7) == ProverMoves.T) return false;
        var left = 0;
        for (var p = 0; p < 7; p++) if (p != ProverMoves.T && (bag >> p & 1) != 0) left |= 1 << PieceIndex[p];
        var again = spins - 1 + ((bag >> ProverMoves.T & 1) == 0 ? 1 : 0); // whole bags that follow
        var unseen = BitOperations.PopCount((uint)left) + 6 * again;
        if (limit >= unseen) limit = NoLimit;
        var pieces = length + Math.Min(limit, unseen) - (hold == 7 ? 1 : 0);
        var room = 0;
        for (var x = 0; x < 10; x++) { var h = (int)(surface >> 5 * x & 31); if (h != Closed) room += 20 - h + cleared * (spins - 1); }
        if (room < 4 * pieces) return false;
        (_nodes, _cleared, _spins) = (0, spins > 1 ? cleared : 0, spins);
        var r = Known(surface, hold == 7 ? NoPiece : PieceIndex[hold & 7] + (hold & 8), rest, length, left, again, limit) && _nodes < NodeLimit;
        if (_nodes > 0) Played++;
        return r;
    }

    public static ulong Surface(ReadOnlySpan<int> heights, int free)
    {
        ulong s = 0;
        for (var x = 0; x < 10; x++) s |= (ulong)((free >> x & 1) != 0 ? Closed : heights[x]) << 5 * x;
        return s;
    }

    /// <summary>Pieces whose order is known.</summary>
    private bool Known(ulong surface, int hold, uint rest, int length, int left, int again, int limit)
    {
        if (length == 0) return Any(surface, hold, left, again, limit);
        return Place(surface, hold, PieceIndex[rest & 7], left, again, rest >> 4, length - 1, limit);
    }

    /// <summary>Every piece of `left` can come next.</summary>
    private bool Any(ulong surface, int hold, int left, int again, int limit)
    {
        if (limit == 0) return true;
        if (left == 0)
        {
            if (again == 0) return true;
            (left, again) = (63, again - 1);
            // the bag that is over had a T (except the rest of a bag whose T was gone), so its rows are gone now
            if (again <= _spins - 2 && _cleared > 0)
                for (var x = 0; x < 10; x++)
                {
                    var h = (int)(surface >> 5 * x & 31);
                    if (h != Closed) surface = surface & ~(31UL << 5 * x) | (ulong)Math.Max(h - _cleared, 0) << 5 * x;
                }
        }
        var key = surface | (ulong)left << 50 | (ulong)hold << 56 | 1UL << 60;
        var tag = (ushort)(again | (again == 0 ? 0 : _cleared << 3 | (again == _spins ? 32 : 0)) | limit << 6);
        var slot = (int)(key * 0x9E37_79B9_7F4A_7C15 >> 48);
        if (_keys[slot] == key && _tags[slot] == tag) return _values[slot];
        if (++_nodes >= NodeLimit) return false;
        var r = true;
        // S and Z are the hardest to place, O and I follow
        foreach (var p in (ReadOnlySpan<int>)[4, 5, 3, 0, 1, 2])
        {
            if ((left >> p & 1) == 0 || Place(surface, hold, p, left & ~(1 << p), again, 0, 0, limit == NoLimit ? limit : limit - 1)) continue;
            r = false;
            break;
        }
        // with the nodes used up the question counts as answered with no: asking again would cost as much and end the same way
        (_keys[slot], _tags[slot], _values[slot]) = (key, tag, r);
        return r;
    }

    /// <summary>Best placements of the piece that came, or of the held one.</summary>
    private bool Place(ulong surface, int hold, int piece, int left, int again, uint rest, int length, int limit)
    {
        if (_nodes >= NodeLimit) return false;
        Span<(int Score, ulong Surface, int Hold)> best = stackalloc (int, ulong, int)[WideCount];
        Span<int> heights = stackalloc int[10];
        for (var x = 0; x < 10; x++) heights[x] = (int)(surface >> 5 * x & 31);
        var count = 0;
        Try(surface, heights, piece, hold >= Locked ? hold - Locked : hold, best, ref count);
        if (hold < NoPiece && hold != piece) Try(surface, heights, hold, piece, best, ref count);
        if (hold == NoPiece && Known(surface, piece + Locked, rest, length, left, again, limit)) return true; // the next piece has to be placed
        for (var i = 0; i < count; i++) if (Known(best[i].Surface, best[i].Hold, rest, length, left, again, limit)) return true;
        return false;
    }

    /// <summary>
    /// Adds the placements of a piece to the best ones, lowest score first: few covered cells, low, and an even surface around the piece.
    /// </summary>
    private static void Try(ulong surface, ReadOnlySpan<int> heights, int piece, int keep, Span<(int Score, ulong Surface, int Hold)> to, ref int n)
    {
        foreach (var shape in Shapes[piece])
        {
            var (low, high) = (shape.Low, shape.High);
            for (var x = 0; x + low.Length <= heights.Length; x++)
            {
                var y = 0;
                for (var c = 0; c < low.Length; c++) y = Math.Max(y, heights[x + c] - low[c]); // Closed columns are higher than 20
                if (y >= 20) continue;
                var (holes, top) = (0, 0);
                for (var c = 0; c < low.Length; c++)
                {
                    holes += y + low[c] - heights[x + c];
                    top = Math.Max(top, y + high[c]);
                }
                if (top > 20) continue;
                // change of the steps between neighbours, at most 4 each
                var bumps = 0;
                for (var c = 0; c <= low.Length; c++)
                {
                    var (i, j) = (x + c - 1, x + c);
                    if (i < 0 || j > 9 || heights[i] == Closed || heights[j] == Closed) continue;
                    bumps += Math.Min(Math.Abs((c > 0 ? y + high[c - 1] : heights[i]) - (c < low.Length ? y + high[c] : heights[j])), 4)
                        - Math.Min(Math.Abs(heights[i] - heights[j]), 4);
                }
                var score = 8 * holes + 2 * top + bumps;
                if (n == to.Length && to[^1].Score <= score) continue;
                var s = surface;
                for (var c = 0; c < low.Length; c++) s = s & ~(31UL << 5 * (x + c)) | (ulong)(y + high[c]) << 5 * (x + c);
                var at = n < to.Length ? n++ : to.Length - 1;
                for (; at > 0 && to[at - 1].Score > score; at--) to[at] = to[at - 1];
                to[at] = (score, s, keep);
            }
        }
    }
}
