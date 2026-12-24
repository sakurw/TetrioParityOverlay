// The first T-spin inside the visible pieces and the way to it, for the suggestions of the app. No value changes: the positions the beam has kept anyway are read,
// and a small exact search next to it covers the first pieces, there with ordinary line clears.
namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// One placed piece. X, Y: origin of the box as in ContinuationMoveGenerator.LocalCells; Cells: before lines are cleared, y = 0 at the bottom; Lines: cleared by it.
/// UsesHold: HOLD is pressed before it.
/// </summary>
public sealed record ContinuationRouteStep(int Piece, int Rotation, int X, int Y, bool UsesHold, IReadOnlyList<(int X, int Y)> Cells)
{
    public int Lines { get; init; }
}

/// <summary>
/// Steps up to and including the T-spin. Kind: 1 mini, 2 / 3 / 4 full single / double / triple. Pieces: drawn until then, the current one included.
/// OrdinaryClears: placements before it that clear lines; the probability model does not know them.
/// </summary>
public sealed record ContinuationRoute(IReadOnlyList<ContinuationRouteStep> Steps, byte Kind, int Lines, int Pieces)
{
    public int OrdinaryClears { get; init; }

    /// <summary>Value of the position after it, only to order routes that are equal otherwise.</summary>
    public float Score { get; init; }

    public bool IsProper => Kind > 1;

    /// <summary>Placements up to and including the T-spin (Pieces without one that only went into an empty HOLD).</summary>
    public int Placements => Steps.Count;

    /// <summary>A way of at most this many placements goes before every longer one.</summary>
    public const int Near = 3;

    /// <summary>3: a full double or triple, 2: a full single, 1: a mini.</summary>
    public static int Rank(bool proper, int lines) => !proper ? 1 : lines >= 2 ? 3 : 2;

    /// <summary>The order of the suggestions: ways within Near placements first; then the better kind; then fewer placements. 0: neither is better, what is shown stays.</summary>
    public static int Compare(int placements, int rank, int otherPlacements, int otherRank) =>
        (placements <= Near) != (otherPlacements <= Near) ? (placements <= Near ? -1 : 1) : rank != otherRank ? otherRank.CompareTo(rank) : placements.CompareTo(otherPlacements);

    public bool IsBetterThan(ContinuationRoute other) => Compare(Placements, Rank(IsProper, Lines), other.Placements, Rank(other.IsProper, other.Lines)) < 0;
}

/// <summary>A T-spin that a search has met; Build: the way to it, null when it can not be told.</summary>
internal sealed record ContinuationRouteEnd(int Placements, int Kind, int Lines, int Clears, float Score, Func<ContinuationRoute?> Build)
{
    public int Rank => ContinuationRoute.Rank(Kind > 1, Lines);
}

/// <summary>
/// Every line of the first pieces, with ordinary line clears: finds the first T-spin usually within a few milliseconds and without a net. One thread; one
/// caller at a time. search: only for the order of equal routes, null = by lines alone.
/// </summary>
public sealed class ContinuationRouteFinder(ContinuationQueueRootSearch? search = null)
{
    private const int Scored = 32; // of one length and kind

    private readonly ContinuationExactRoutes _exact = new();

    /// <summary>
    /// Lines of at most `most` pieces, for at most budgetMilliseconds: shorter ones are complete before longer ones are begun. Ends with a full double or triple, or with any
    /// T-spin after ContinuationRoute.Near placements. found: called after each length with a new T-spin while longer lines are still searched. The result can hold more. withoutHold: no line uses HOLD (its piece is not known). minimumLines:
    /// T-spins that clear fewer lines are not looked at.
    /// </summary>
    public IReadOnlyList<ContinuationRoute> Find(ContinuationRootRequest request, int most, double budgetMilliseconds, Action<IReadOnlyList<ContinuationRoute>>? found, CancellationToken token, bool withoutHold = false, int minimumLines = 0)
    {
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(token);
        limit.CancelAfter(TimeSpan.FromMilliseconds(budgetMilliseconds));
        var (ends, _) = _exact.Find(request, most, limit.Token, found is null ? null : some => found(Routes(request, some, token)), withoutHold, minimumLines);
        token.ThrowIfCancellationRequested();
        return Routes(request, ends, token);
    }

    /// <summary>Gives the buffers back (up to about 190 MB after large positions). For a pause of the game, not between positions; not while Find runs.</summary>
    public void Trim() => _exact.Trim();

    private IReadOnlyList<ContinuationRoute> Routes(ContinuationRootRequest request, List<ContinuationExactRoutes.End> ends, CancellationToken token)
    {
        if (ends.Count == 0) return [];
        var chosen = ends.GroupBy(e => (e.Pieces, ContinuationRoute.Rank(e.Pose.Kind > 1, e.Pose.Lines))).SelectMany(g => g.OrderByDescending(e => e.Pose.Lines).Take(Scored)).ToList();
        var scores = search?.RouteScores(request, chosen.Select(e => (e.Pose.After, _exact.HoldAfter(e, e.Pieces == 1 ? request.Current : request.Next[e.Pieces - 2]), e.Pieces)).ToList(), token);
        return Select(chosen.Select((e, i) => new ContinuationRouteEnd(_exact.Placements(e), e.Pose.Kind, e.Pose.Lines, _exact.Clears(e), scores?[i] ?? 0, () => _exact.Route(e))).ToList());
    }

    /// <summary>The routes of several searches for the same position as one list.</summary>
    public static IReadOnlyList<ContinuationRoute> Merge(IEnumerable<ContinuationRoute> routes) =>
        Select(routes.Select(r => new ContinuationRouteEnd(r.Placements, r.Kind, r.Lines, r.OrdinaryClears, r.Score, () => r)).ToList());

    /// <summary>
    /// First the best one: ContinuationRoute.Compare, then the better position after it, then more lines, then no ordinary line clears on the way. Second the soonest one,
    /// when it is sooner. Then those that begin differently, one of a better kind than the first before the others.
    /// </summary>
    internal static IReadOnlyList<ContinuationRoute> Select(List<ContinuationRouteEnd> all)
    {
        if (all.Count == 0) return [];
        var ordered = all.OrderBy(e => e, Comparer<ContinuationRouteEnd>.Create((a, b) => ContinuationRoute.Compare(a.Placements, a.Rank, b.Placements, b.Rank) is var c and not 0 ? c
            : a.Score != b.Score ? b.Score.CompareTo(a.Score) : a.Lines != b.Lines ? b.Lines.CompareTo(a.Lines) : (a.Clears > 0).CompareTo(b.Clears > 0))).ToList(); // stable
        var routes = new List<ContinuationRoute>();
        bool Take(IEnumerable<ContinuationRouteEnd> list, Func<ContinuationRoute, bool>? good = null)
        {
            foreach (var e in list.Take(24))
                if (e.Build() is { } r && (good is null || good(r))) { routes.Add(r with { Score = e.Score }); return true; }
            return false;
        }
        static string Start(ContinuationRoute r) => string.Join(' ', r.Steps[0].Cells.Order()) + r.Steps[0].UsesHold;
        bool Other(ContinuationRoute r) => routes.All(q => Start(q) != Start(r));
        if (!Take(ordered)) return [];
        var (length, rank) = (routes[0].Placements, ContinuationRoute.Rank(routes[0].IsProper, routes[0].Lines));
        Take(ordered.Where(e => e.Placements < length).OrderBy(e => e.Placements));
        if (routes.Count < 3) Take(ordered.Where(e => e.Rank > rank), Other);
        if (routes.Count < 3) Take(ordered, Other);
        return routes;
    }
}

public sealed partial class ContinuationQueueRootSearch
{
    /// <summary>Positions of the beam reached without a T-spin, with the one before; and the first T-spins found from them.</summary>
    private sealed class RouteBook
    {
        private readonly Dictionary<(int Level, int Board, int Hold), (int Board, int Hold)> _before = new() { [(0, -1, 0)] = (-1, 0) };
        private readonly Dictionary<(int Board, byte Kind), (int Level, int Board, int Hold, Child End, float Score)> _ends = [];

        public void Spins(int level, Dictionary<(int, int), (int First, int Count)> from, List<Child> children, Func<int, float> score)
        {
            foreach (var ((board, hold), (first, count)) in from)
            {
                if (!_before.ContainsKey((level, board, hold))) continue;
                for (var i = first; i < first + count; i++)
                {
                    if (children[i].Kind == 0) continue;
                    var s = score(i);
                    var key = (children[i].Board, children[i].Kind);
                    if (!_ends.TryGetValue(key, out var old) || level < old.Level || level == old.Level && s > old.Score) _ends[key] = (level, board, hold, children[i], s);
                }
            }
        }

        public void Next(int level, Dictionary<(int, int), (int First, int Count)> from, List<Child> children, HashSet<(int, int)> kept)
        {
            foreach (var ((board, hold), (first, count)) in from)
            {
                if (!_before.ContainsKey((level, board, hold))) continue;
                for (var i = first; i < first + count; i++)
                    if (children[i].Kind == 0 && kept.Contains((children[i].Board, children[i].Hold))) _before.TryAdd((level + 1, children[i].Board, children[i].Hold), (board, hold));
            }
        }

        public IEnumerable<ContinuationRouteEnd> Ends(Session s, ContinuationRootRequest request, int[] known)
        {
            foreach (var e in _ends.Values)
            {
                var lines = Math.Max(1, e.End.Kind == 1 ? Lines(s, e.Board, e.End.Board) : e.End.Kind - 1);
                // one draw went into an empty HOLD
                var stored = request.Hold == Empty && e.End.Hold != Empty ? 1 : 0;
                yield return new(e.Level + 1 - stored, e.End.Kind, lines, 0, e.Score, () => Read(s, request, known, e.Level, e.Board, e.Hold, e.End));
            }

            static int Lines(Session s, int from, int to)
            {
                static int Cells(ContinuationStateKey k) => System.Numerics.BitOperations.PopCount(k.A) + System.Numerics.BitOperations.PopCount(k.B)
                    + System.Numerics.BitOperations.PopCount(k.C) + System.Numerics.BitOperations.PopCount(k.D & 0xFFFFF);
                return (Cells(s.Boards[Math.Max(from, 0)]) + 4 - Cells(s.Boards[to])) / 10;
            }
        }

        private ContinuationRoute? Read(Session s, ContinuationRootRequest request, int[] known, int last, int board, int holdBefore, Child end)
        {
            var nodes = new List<(int Board, int Hold)> { (end.Board, end.Hold) };
            for (var (level, at) = (last, (Board: board, Hold: holdBefore)); level >= 0; at = _before[(level, at.Board, at.Hold)], level--) nodes.Add(at);
            nodes.Reverse();
            var steps = new List<ContinuationRouteStep>();
            var stored = false;
            for (var k = 0; k + 1 < nodes.Count; k++)
            {
                var piece = k == 0 ? request.Current : known[k - 1];
                var (from, to) = (Math.Max(nodes[k].Board, 0), nodes[k + 1]);
                var held = k == 0 ? request.Hold : nodes[k].Hold > Empty ? nodes[k].Hold - ContinuationQueueModel.HoldLocked : nodes[k].Hold;
                if (held == Empty && to.Hold != Empty) { stored = true; continue; } // stored into an empty HOLD: no placement
                var swapped = to.Hold != held;
                var placed = swapped ? held : piece;
                var kind = k + 2 == nodes.Count ? end.Kind : (byte)0;
                var rows = new ushort[ContinuationValueConstants.RowCount];
                s.Boards[from].Rows(rows);
                var after = s.Boards[to.Board].Board;
                var poses = ContinuationRoutePoses.All(rows, placed);
                var i = poses.FindIndex(p => p.Kind == kind && p.After == after);
                if (i < 0) return null;
                steps.Add(ContinuationExactRoutes.Step(placed, poses[i], swapped || stored));
                stored = false;
            }
            return new(steps, end.Kind, steps[^1].Lines, last + 1);
        }
    }

    /// <summary>
    /// Value of the positions after the T-spins of a route search (P_4 by the small net, for the order of routes that are equal otherwise). pieces: drawn until then.
    /// Its own engine: it can run next to Evaluate.
    /// </summary>
    internal float[] RouteScores(ContinuationRootRequest request, IReadOnlyList<(ContinuationStateKey After, int Hold, int Pieces)> ends, CancellationToken token) =>
        Alone(token, (engine, stop) =>
        {
            var s = Start(engine, stop, new ContinuationSearchOptions(Threads: 1), false);
            var known = request.Next;
            int Next(int i) => i < known.Count ? known[i] : ContinuationQueueModel.Hidden;
            var states = ends.Select(e =>
            {
                var c = new Context(request.RemainingBagHypotheses[0], Next(0), Next(1), Next(2), Next(3), Next(4));
                for (var k = 1; k < e.Pieces; k++) c = c.Next(ContinuationQueueModel.Hidden);
                return new State(s.Board(e.After, 0), e.Hold, s.ContextId(c));
            }).ToList();
            var v = Net(s, states, s.Small);
            return Enumerable.Range(0, ends.Count).Select(i => v[i * _outputs + Math.Min(3, _outputs - 1)]).ToArray();
        });
}
