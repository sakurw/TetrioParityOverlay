// The value after one more move: the move of the search is played, every piece that can come next is looked at, and the position is searched again. What a
// search reads wrong at a depth goes away once that move is really made (docs/LOOKAHEAD_ANALYSIS_20261223.md, docs/CPU_REFINE_20261223.md).
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class ContinuationQueueRootSearch
{
    /// <summary>One beam for one number of T-spins: Current and the five Next pieces are played, the large net gives the value. Bag: the set before Next[0].</summary>
    private sealed class Line(int board, int hold, bool holdAllowed, int bag, int current, int[] next, int spins)
    {
        public readonly int Board = board, Hold = hold, Bag = bag, Current = current, Spins = spins;
        public readonly bool HoldAllowed = holdAllowed;
        public readonly int[] Next = next;
        /// <summary>The value as the display would show it (ShownValue), and the first move of the best line.</summary>
        public double Value;
        public Child? First;
    }

    /// <summary>
    /// [n - 1] for every n of need: mean of the shown values after the best move for P_n, over all pieces that can come into sight. Needs one bag
    /// hypothesis and five NEXT pieces. Can run next to Evaluate of the same object. Throws OperationCanceledException.
    /// </summary>
    public double?[] AfterOneMove(ContinuationRootRequest request, IReadOnlyList<int> need, int threads, CancellationToken token) => AfterOneMove(request, need, threads, token, null);

    /// <summary>moved: called for every n with a move: n, the board after it, hold (8 + piece: just stored, the next piece must be placed), T-spin or not.</summary>
    internal double?[] AfterOneMove(ContinuationRootRequest request, IReadOnlyList<int> need, int threads, CancellationToken token, Action<int, ushort[], int, bool>? moved)
    {
        if (request.RemainingBagHypotheses.Count != 1 || request.Next.Count < MaxN) throw new ArgumentException("one bag hypothesis and five NEXT pieces");
        return Alone(token, (engine, stop) =>
        {
            var options = DisplayFor(1) with { Threads = threads };
            var s = Start(engine, stop, options, _model.HasInt8);
            var width = Math.Max(options.Beam, options.WidestBeam);
            var (bag, q) = (request.RemainingBagHypotheses[0], request.Next.Take(MaxN).ToArray());
            var root = s.Board(ContinuationStateKey.Make(request.Rows, 0, 0), -1);
            var first = need.Select(n => new Line(root, request.Hold, !request.HoldUsed, bag, request.Current, q, n)).ToArray();
            SearchLines(s, first, width, options.Leaves);
            var left = q.Aggregate(bag, ContinuationQueueModel.BagAfter);
            var after = new List<(Line Root, Line Line)>();
            var result = new double?[MaxN];
            foreach (var l in first)
            {
                result[l.Spins - 1] = 0;
                if (l.First is not { } move) continue; // no move at all
                if (moved is not null)
                {
                    var rows = new ushort[ContinuationValueConstants.RowCount];
                    s.Boards[move.Board].Rows(rows);
                    moved(l.Spins, rows, move.Hold, move.Kind != 0);
                }
                var spins = l.Spins - (move.Kind != 0 ? 1 : 0);
                if (spins == 0) { result[l.Spins - 1] = 1; continue; }
                for (var p = 0; p < 7; p++)
                    if ((left >> p & 1) != 0) after.Add((l, new Line(move.Board, move.Hold, true, ContinuationQueueModel.BagAfter(bag, q[0]), q[0], [.. q[1..], p], spins)));
            }
            SearchLines(s, after.Select(a => a.Line).ToArray(), width, options.Leaves);
            foreach (var g in after.GroupBy(a => a.Root)) result[g.Key.Spins - 1] = g.Average(a => a.Line.Value);
            return result;
        });
    }

    /// <summary>The beams of all lines side by side: one batch of net values per level, every board and its moves once. Same rules as SearchBeam.</summary>
    private void SearchLines(Session s, Line[] lines, int width, int leaves)
    {
        if (lines.Length == 0) return;
        var beams = lines.Select(l => (Kept[]?)[new Kept(l.Board, l.Hold, l.Spins, -1)]).ToArray(); // null = finished
        var context = lines.Select(l => new Context(l.Bag, l.Next[0], l.Next[1], l.Next[2], l.Next[3], l.Next[4])).ToArray();
        var value = new float[lines.Length];
        List<Child> firstLevel = [];
        var candidates = new Candidates();
        for (var k = 0; k <= MaxN && beams.Any(b => b is not null); k++)
        {
            int Piece(int i) => k == 0 ? lines[i].Current : lines[i].Next[k - 1];
            bool HoldFree(int i) => k > 0 || lines[i].HoldAllowed;
            var jobs = new HashSet<(int Board, int Piece)>();
            for (var i = 0; i < lines.Length; i++)
                foreach (var x in beams[i] ?? [])
                {
                    jobs.Add((x.Board, Piece(i)));
                    if (HoldFree(i) && x.Hold < Empty && x.Hold != Piece(i)) jobs.Add((x.Board, x.Hold));
                }
            GenerateMoves(s, jobs.Where(j => !s.Moves.ContainsKey(j)).OrderBy(j => j.Board).ToArray());

            var children = new List<Child>();
            var from = new Dictionary<(int Board, int Hold, int Piece, bool HoldFree), (int First, int Count)>();
            var states = new List<State>();
            var rows = new Dictionary<int, int>[lines.Length]; // child -> row in the values
            for (var i = 0; i < lines.Length; i++)
            {
                rows[i] = [];
                var places = new Dictionary<(int, int), int>();
                var id = s.ContextId(context[i]);
                foreach (var x in beams[i] ?? [])
                {
                    var key = (x.Board, x.Hold, Piece(i), HoldFree(i));
                    if (!from.TryGetValue(key, out var at))
                    {
                        var start = children.Count;
                        AddChildren(s, x.Board, x.Hold, Piece(i), HoldFree(i), children);
                        from[key] = at = (start, children.Count - start);
                    }
                    for (var c = at.First; c < at.First + at.Count; c++)
                    {
                        if (rows[i].ContainsKey(c) || x.Rem == 1 && children[c].Kind != 0) continue;
                        ref var place = ref CollectionsMarshal.GetValueRefOrAddDefault(places, (children[c].Board, children[c].Hold), out var exists);
                        if (!exists) { place = states.Count; states.Add(new State(children[c].Board, children[c].Hold, id)); }
                        rows[i][c] = place;
                    }
                }
            }
            if (k == 0) firstLevel = children;
            var small = Net(s, states, s.Small);
            // the last level: the large net values the best leaves of the small one
            var chosen = new Dictionary<(int Row, int Rem), int>?[lines.Length];
            float[] large = [];
            if (k == MaxN && s.Small is not null)
            {
                var index = new Dictionary<int, int>();
                var best = new List<State>();
                for (var i = 0; i < lines.Length; i++)
                {
                    if (beams[i] is null) continue;
                    candidates.Clear(states.Count * (MaxN + 1));
                    var hit = false;
                    foreach (var (c, rem, _) in Moves(i))
                        if (rem == 0) hit = true;
                        else candidates.Add(rows[i][c] * (MaxN + 1) + rem, small[rows[i][c] * _outputs + rem - 1], new Kept(rows[i][c], 0, rem, 0));
                    if (hit) continue;
                    var mine = chosen[i] = [];
                    foreach (var x in candidates.Best(leaves))
                    {
                        if (index.TryAdd(x.Board, best.Count)) best.Add(states[x.Board]);
                        mine[(x.Board, x.Rem)] = index[x.Board];
                    }
                }
                large = Net(s, best);
            }
            for (var i = 0; i < lines.Length; i++)
            {
                if (beams[i] is null) continue;
                var (found, top, move) = (false, 0f, -1);
                candidates.Clear(states.Count * (MaxN + 1));
                foreach (var (c, rem, before) in Moves(i))
                {
                    var m = k == 0 ? c : before;
                    if (rem == 0) { (found, top, move) = (true, 1f, m); break; }
                    var score = chosen[i] is not { } mine ? small[rows[i][c] * _outputs + rem - 1] : mine.TryGetValue((rows[i][c], rem), out var r) ? large[r * _outputs + rem - 1] : -1f;
                    if (!found || score > top) (found, top, move) = (true, score, m);
                    if (k < MaxN) candidates.Add(rows[i][c] * (MaxN + 1) + rem, score, new Kept(children[c].Board, children[c].Hold, rem, m));
                }
                value[i] = found ? top : 0; // a beam that died
                if (move >= 0) lines[i].First = firstLevel[move];
                beams[i] = !found || top >= 1f || k == MaxN ? null : candidates.Best(width);
                context[i] = context[i].Next(ContinuationQueueModel.Hidden);
            }

            // (child, T-spins still needed after it, first move of its line)
            IEnumerable<(int Child, int Rem, int Move)> Moves(int i)
            {
                foreach (var x in beams[i]!)
                {
                    var (start, count) = from[(x.Board, x.Hold, Piece(i), HoldFree(i))];
                    for (var c = start; c < start + count; c++) yield return (c, x.Rem - (children[c].Kind != 0 ? 1 : 0), x.Move);
                }
            }
        }

        // as shown: mixed with the large net's own value of the chosen move
        var moved = Enumerable.Range(0, lines.Length).Where(i => lines[i].First is not null).ToArray();
        var own = ShownValue is null ? [] : Net(s, moved.Select(i => new State(lines[i].First!.Value.Board, lines[i].First!.Value.Hold,
            s.ContextId(new Context(lines[i].Bag, lines[i].Next[0], lines[i].Next[1], lines[i].Next[2], lines[i].Next[3], lines[i].Next[4])))).ToList());
        for (var j = 0; j < moved.Length; j++)
        {
            var (l, v) = (lines[moved[j]], value[moved[j]]);
            var left = l.Spins - (l.First!.Value.Kind != 0 ? 1 : 0);
            var wide = ShownValue?.Wide?.Beam == width;
            l.Value = ShownValue is { } mix && (wide || mix.Beam == width) ? mix.Mix(l.Spins, v, left == 0 ? 1 : own[j * _outputs + left - 1], wide) : v;
        }
    }
}
