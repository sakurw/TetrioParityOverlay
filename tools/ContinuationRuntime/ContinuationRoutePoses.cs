// Placements with their pose, for routes only: ordinary line clears are allowed here. The probability model drops them (ContinuationMoveGenerator).
using System.Numerics;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>A reachable resting pose. Kind: 0 no T-spin, 1 mini, 2 / 3 / 4 full with 1 / 2 / 3 lines. MiniLines matter for a mini that clears two.</summary>
internal readonly record struct ContinuationPose(int Rotation, int X, int Y, byte Kind, int Lines, ContinuationStateKey After);

internal static class ContinuationRoutePoses
{
    private const int W = 10, Ceiling = ContinuationValueConstants.Ceiling, Off = 3, XSpan = W + 2 * Off, YSpan = 32;
    private static readonly (int X, int Y)[][][] Cells = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
    // [piece][from][turn - 1]: the direct test, then the kicks
    private static readonly (int X, int Y)[][][][] Kicks = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r => Enumerable.Range(1, 3)
        .Select(d => p == 3 ? [] : ((int X, int Y)[])[(0, 0), .. ContinuationMoveGenerator.KickOffsets(p, r, (r + d) & 3, ContinuationRulesTable.TetrioCorrected)]).ToArray()).ToArray()).ToArray();

    /// <summary>Every resting pose of the piece below the ceiling, T-spins (with at least one line) marked. rows: 40, without full rows, empty from row 20 on.</summary>
    public static List<ContinuationPose> All(ushort[] rows, int piece)
    {
        var list = new List<ContinuationPose>();
        var spin = new sbyte[4 * XSpan * YSpan]; // -1 = not reached; bit 0: a turn ends here; bit 1: by the kick that makes it full
        Array.Fill(spin, (sbyte)-1);
        var queue = new List<int>();
        bool Free(int r, int x, int y)
        {
            foreach (var (dx, dy) in Cells[piece][r])
            {
                var (cx, cy) = (x + dx, y + dy);
                if ((uint)cx >= W || (uint)cy >= rows.Length || (rows[cy] >> cx & 1) != 0) return false;
            }
            return true;
        }
        static int Index(int r, int x, int y) => (r * XSpan + x + Off) * YSpan + y + Off;
        void Reach(int r, int x, int y, sbyte mark)
        {
            var i = Index(r, x, y);
            if (spin[i] < 0) { spin[i] = 0; queue.Add(i); }
            spin[i] |= mark;
        }
        if (!Free(0, 3, 20)) return list;
        Reach(0, 3, 20, 0);
        for (var q = 0; q < queue.Count; q++)
        {
            var (r, x, y) = (queue[q] / YSpan / XSpan, queue[q] / YSpan % XSpan - Off, queue[q] % YSpan - Off);
            if (Free(r, x - 1, y)) Reach(r, x - 1, y, 0);
            if (Free(r, x + 1, y)) Reach(r, x + 1, y, 0);
            if (Free(r, x, y - 1)) Reach(r, x, y - 1, 0);
            for (var d = 0; d < 3; d++)
            {
                var (to, tests) = ((r + d + 1) & 3, Kicks[piece][r][d]);
                for (var k = 0; k < tests.Length; k++)
                {
                    if (!Free(to, x + tests[k].X, y + tests[k].Y)) continue;
                    // the fourth kick after the direct test, when it is the long one, makes a T-spin full (as ContinuationMoveGenerator)
                    var full = k == 4 && ContinuationMoveGenerator.UpgradeOffset(r, to) is { } u && u == tests[k];
                    Reach(to, x + tests[k].X, y + tests[k].Y, (sbyte)(full ? 3 : 1));
                    break;
                }
            }
        }
        var after = new ushort[rows.Length];
        foreach (var i in queue)
        {
            var (r, x, y) = (i / YSpan / XSpan, i / YSpan % XSpan - Off, i % YSpan - Off);
            if (Free(r, x, y - 1) || Cells[piece][r].Max(c => c.Y) + y >= Ceiling) continue;
            rows.CopyTo(after, 0);
            foreach (var (dx, dy) in Cells[piece][r]) after[y + dy] |= (ushort)(1 << (x + dx));
            var kept = 0;
            for (var row = 0; row < after.Length; row++) if (after[row] != 0x3FF) after[kept++] = after[row];
            var lines = after.Length - kept;
            Array.Clear(after, kept, lines);
            byte kind = 0;
            if (piece == ContinuationValueConstants.TIndex && lines > 0 && (spin[i] & 1) != 0)
            {
                bool Filled(int cx, int cy) => (uint)cx >= W || cy < 0 || (rows[cy] >> cx & 1) != 0;
                var (px, py) = (x + 1, y + 1);
                var (tl, tr, bl, br) = (Filled(px - 1, py + 1), Filled(px + 1, py + 1), Filled(px - 1, py - 1), Filled(px + 1, py - 1));
                var front = r switch { 0 => tl && tr, 1 => tr && br, 2 => bl && br, _ => tl && bl };
                var corners = (tl ? 1 : 0) + (tr ? 1 : 0) + (bl ? 1 : 0) + (br ? 1 : 0);
                if (corners >= 3) kind = front || (spin[i] & 2) != 0 ? (byte)(1 + Math.Min(lines, 3)) : (byte)1;
                else if (!Free(r, x - 1, y) && !Free(r, x + 1, y) && !Free(r, x, y + 1)) kind = 1;
            }
            list.Add(new(r, x, y, kind, lines, ContinuationStateKey.Make(after, 0, 0)));
        }
        return list;
    }
}

internal sealed partial class ProverMoves
{
    /// <summary>Every distinct child of an ordinary placement, ordinary line clears included (rows removed); a T too, without its T-spins being marked.</summary>
    public void ExpandOrdinary(ref ProverBoard b, int p, ProverBoards to)
    {
        FreePlanes(ref b);
        Legal(p);
        if (!Closure(p, ProverBoard.Top(b), _legal)) return;
        var from = to.Count;
        Placements(ref b, p, to, clears: true);
        for (var i = from; i < to.Count; i++)
        {
            ref var o = ref to.Items[i];
            var full = Full20;
            for (var x = 0; x < 10; x++) full &= o[x];
            if (full == 0) continue;
            for (var x = 0; x < 10; x++) o[x] = System.Runtime.Intrinsics.X86.Bmi2.ParallelBitExtract(o[x], ~full);
        }
    }
}

internal sealed partial class ProverMoves
{
    /// <summary>
    /// 0: no T-spin here. Else the best one: 4 + lines for a full one (both corners in front filled, or reached by the long kick), lines for a mini.
    /// </summary>
    public int SpinRank(ref ProverBoard b)
    {
        if (!HasSpin(ref b)) return 0; // leaves _turned and _pose
        Span<uint> pre = stackalloc uint[11], suf = stackalloc uint[11];
        pre[0] = suf[10] = Full20;
        for (var c = 0; c < 10; c++) pre[c + 1] = pre[c] & b[c];
        for (var c = 9; c >= 0; c--) suf[c] = suf[c + 1] & b[c];
        var best = 0;
        for (var r = 0; r < 4; r++)
        {
            var s = T * 4 + r;
            var (lo, ylo, yhi) = (MinX[s], MinY[s], MaxY[s]);
            for (var c = 0; c + MaxX[s] - lo < 10; c++)
            {
                var x = c - lo;
                var m = _turned[r * Nx + x + 4] & _pose[r * Nx + x + 4];
                while (m != 0)
                {
                    var y = B0 - BitOperations.TrailingZeroCount(m);
                    m &= m - 1;
                    var lines = 0;
                    for (var dy = ylo; dy <= yhi; dy++) lines += (int)((pre[c + RowMin[s * 4 + dy] - lo] & suf[c + RowMax[s * 4 + dy] - lo + 1]) >> (y + dy) & 1);
                    var (tl, tr, bl, br) = (Filled(b, x, y + 2), Filled(b, x + 2, y + 2), Filled(b, x, y), Filled(b, x + 2, y));
                    var front = r switch { 0 => tl && tr, 1 => tr && br, 2 => bl && br, _ => tl && bl };
                    var three = (tl ? 1 : 0) + (tr ? 1 : 0) + (bl ? 1 : 0) + (br ? 1 : 0) >= 3;
                    best = Math.Max(best, (three && (front || LongKick(r, x, y)) ? 4 : 0) + Math.Max(1, lines));
                }
            }
        }
        return best;

        static bool Filled(in ProverBoard b, int x, int y) => (uint)x >= 10 || y < 0 || y < 32 && (b[x] >> y & 1) != 0;
    }

    /// <summary>Is there a reachable pose whose turn ends here by the fifth test with the offset that makes a T-spin full?</summary>
    private bool LongKick(int to, int x, int y)
    {
        for (var from = 0; from < 4; from++)
        {
            if (from == to || ContinuationMoveGenerator.UpgradeOffset(from, to) is not { } u) continue;
            var tests = Kicks[(T * 4 + from) * 3 + ((to - from) & 3) - 1];
            if (tests.Length < 5 || tests[4].X != u.X || tests[4].Down - tests[4].Up != u.Y) continue;
            var (fx, fy) = (x - u.X, y - u.Y);
            if (!Is(_seen, from, fx, fy)) continue;
            var first = 0;
            while (first < 4 && !Is(_legal, to, fx + tests[first].X, fy + tests[first].Down - tests[first].Up)) first++;
            if (first == 4) return true;
        }
        return false;

        static bool Is(ulong[] plane, int r, int x, int y) => (uint)(x + 4) < Nx && (uint)(B0 - y) < 64 && (plane[r * Nx + x + 4] >> (B0 - y) & 1) != 0;
    }
}

/// <summary>Exact search for the first T-spin within a few pieces, ordinary line clears allowed. One thread, no net.</summary>
internal sealed class ContinuationExactRoutes
{
    /// <summary>One position on the way: the board after a placement (or after storing a piece into an empty HOLD: Placed = -1).</summary>
    private readonly record struct Node(ProverBoard Board, int Hold, bool Locked, int Parent, int Placed, bool UsesHold);

    /// <summary>A T-spin from node Parent. Clears: ordinary line clears on the way.</summary>
    public sealed record End(int Pieces, int Parent, bool UsesHold, ContinuationPose Pose);

    private readonly ProverMoves _moves = new();
    private readonly ProverBoards _children = new();
    private readonly List<Node> _nodes = [];
    private readonly HashSet<(ulong, ulong, ulong, ulong)> _known = [];
    private readonly List<(int Rank, int Node, bool Swap)> _spins = [];
    private const int CloserLook = 160; // positions of one length whose T-spins are told apart, the most promising ones

    /// <summary>
    /// T-spins by the number of pieces, until a full double or triple is among them, or any T-spin and all lines of ContinuationRoute.Near placements are done; nothing after
    /// `most` pieces. T-spins with fewer than minimumLines lines count as none. found: after each length with a new one. Stops early when cancelled: Complete is false then, and what was found so far is right.
    /// </summary>
    public (List<End> Ends, bool Complete) Find(ContinuationRootRequest request, int most, CancellationToken token, Action<List<End>>? found = null, bool withoutHold = false, int minimumLines = 0)
    {
        const int t = ContinuationValueConstants.TIndex, empty = 7;
        var ends = new List<End>();
        if (!ProverMoves.IsSupported || request.Rows.AsSpan(ContinuationValueConstants.Ceiling).IndexOfAnyExcept((ushort)0) >= 0) return (ends, false);
        _nodes.Clear();
        _nodes.Add(new(ProverBoard.FromRows(request.Rows), request.Hold, request.HoldUsed || withoutHold, -1, -1, false));
        most = Math.Min(most, 1 + request.Next.Count);
        var near = ContinuationRoute.Near + (request.Hold == empty && !request.HoldUsed && !withoutHold ? 1 : 0); // one piece can go into an empty HOLD
        var (first, count, told) = (0, 1, 0);
        var rows = new ushort[ContinuationValueConstants.RowCount];
        for (var k = 0; k < most; k++)
        {
            int Piece(int i) => i == 0 ? request.Current : request.Next[i - 1];
            var piece = Piece(k);
            _spins.Clear();
            for (var n = first; n < first + count; n++)
            {
                if ((n & 63) == 0 && token.IsCancellationRequested) return (ends, false);
                var node = _nodes[n];
                var swap = !node.Locked && node.Hold != empty && node.Hold != piece;
                if (piece != t && !(swap && node.Hold == t)) continue;
                var board = node.Board;
                if (_moves.SpinRank(ref board) is > 0 and var rank) _spins.Add((rank, n, piece != t));
            }
            foreach (var (_, n, swap) in _spins.OrderByDescending(q => q.Rank).Take(CloserLook)) // stable: the first ones found stay in front
            {
                ProverBoard.ToRows(_nodes[n].Board, rows);
                foreach (var pose in ContinuationRoutePoses.All(rows, t)) if (pose.Kind != 0 && pose.Lines >= minimumLines) ends.Add(new(k + 1, n, swap, pose));
            }
            if (ends.Any(e => ContinuationRoute.Rank(e.Pose.Kind > 1, e.Pose.Lines) == 3) || k == most - 1 || ends.Count > 0 && k + 1 >= near) return (ends, true);
            if (ends.Count > told) found?.Invoke(ends);
            told = ends.Count;
            // no T can come any more within `most`: every T of a line is the current piece, a later one, or in HOLD
            var later = Enumerable.Range(k + 1, most - k - 1).Any(i => Piece(i) == t);
            _known.Clear();
            var next = _nodes.Count;
            for (var n = first; n < first + count; n++)
            {
                if ((n & 63) == 0 && token.IsCancellationRequested) return (ends, false);
                var node = _nodes[n];
                if (!node.Locked && node.Hold == empty)
                {
                    if (later || piece == t) Add(new(node.Board, piece, true, n, -1, true));
                }
                if (later || node.Hold == t) Place(n, piece, node.Hold, false);
                if (!node.Locked && node.Hold != empty && node.Hold != piece && (later || piece == t)) Place(n, node.Hold, piece, true);
            }
            (first, count) = (next, _nodes.Count - next);
            if (count == 0) return (ends, true);
        }
        return (ends, true);

        void Place(int n, int piece, int hold, bool swapped)
        {
            var node = _nodes[n];
            var board = node.Board;
            _children.Count = 0;
            _moves.ExpandOrdinary(ref board, piece, _children);
            var usesHold = swapped || node.Placed < 0 && node.Parent >= 0;
            for (var i = 0; i < _children.Count; i++) Add(new(_children.Items[i], hold, withoutHold, n, piece, usesHold));
        }

        void Add(in Node node)
        {
            var b = node.Board;
            ref var c = ref System.Runtime.CompilerServices.Unsafe.As<ProverBoard, uint>(ref b);
            var s = MemoryMarshal.CreateSpan(ref c, 10); // 20 bits each
            var key = ((ulong)s[0] | (ulong)s[1] << 20 | (ulong)s[2] << 40, (ulong)s[3] | (ulong)s[4] << 20 | (ulong)s[5] << 40, (ulong)s[6] | (ulong)s[7] << 20 | (ulong)s[8] << 40,
                (ulong)s[9] | (ulong)node.Hold << 20 | (node.Locked ? 1UL << 24 : 0));
            if (_known.Add(key)) _nodes.Add(node);
        }
    }

    /// <summary>
    /// Gives back what large positions have taken. Only when nothing is searched for a while: after every position the buffers would be made anew each time, which costs far more
    /// memory than they hold. The ends of the last Find can not be read any more.
    /// </summary>
    public void Trim()
    {
        _nodes.Clear();
        _nodes.TrimExcess();
        _known.Clear();
        _known.TrimExcess();
    }

    /// <summary>Placements up to and including the T-spin.</summary>
    public int Placements(End end)
    {
        var placed = 1;
        for (var n = end.Parent; _nodes[n].Parent >= 0; n = _nodes[n].Parent) if (_nodes[n].Placed >= 0) placed++;
        return placed;
    }

    /// <summary>Ordinary line clears on the way.</summary>
    public int Clears(End end)
    {
        var clears = 0;
        for (var n = end.Parent; _nodes[n].Parent >= 0; n = _nodes[n].Parent)
        {
            var node = _nodes[n];
            if (node.Placed >= 0 && ProverBoard.Cells(node.Board) != ProverBoard.Cells(_nodes[node.Parent].Board) + 4) clears++;
        }
        return clears;
    }

    /// <summary>The placements of a line, with their poses. Null: a placement was not found again (never seen).</summary>
    public ContinuationRoute? Route(End end)
    {
        var steps = new List<ContinuationRouteStep> { Step(ContinuationValueConstants.TIndex, end.Pose, end.UsesHold || _nodes[end.Parent] is { Placed: < 0, Parent: >= 0 }) };
        var rows = new ushort[ContinuationValueConstants.RowCount];
        for (var n = end.Parent; _nodes[n].Parent >= 0; n = _nodes[n].Parent)
        {
            var node = _nodes[n];
            if (node.Placed < 0) continue;
            ProverBoard.ToRows(_nodes[node.Parent].Board, rows);
            var from = (ushort[])rows.Clone();
            ProverBoard.ToRows(node.Board, rows);
            var after = ContinuationStateKey.Make(rows, 0, 0);
            var poses = ContinuationRoutePoses.All(from, node.Placed);
            var at = poses.FindIndex(p => p.Kind == 0 && p.After == after);
            if (at < 0) at = poses.FindIndex(p => p.After == after);
            if (at < 0) return null;
            steps.Add(Step(node.Placed, poses[at], node.UsesHold));
        }
        steps.Reverse();
        return new(steps, end.Pose.Kind, end.Pose.Lines, end.Pieces) { OrdinaryClears = Clears(end) };
    }

    /// <summary>HOLD after the T-spin.</summary>
    public int HoldAfter(End end, int piece) => end.UsesHold ? piece : _nodes[end.Parent].Hold;

    internal static ContinuationRouteStep Step(int piece, ContinuationPose pose, bool usesHold) =>
        new(piece, pose.Rotation, pose.X, pose.Y, usesHold, ContinuationMoveGenerator.LocalCells(piece, pose.Rotation).Select(c => (c.X + pose.X, c.Y + pose.Y)).ToArray()) { Lines = pose.Lines };
}
