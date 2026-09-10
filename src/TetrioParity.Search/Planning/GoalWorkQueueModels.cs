namespace TetrioParity.Search.Planning;

/// <summary>
/// Production scheduling policy for resumable goal buckets. Both policies preserve
/// the same legal search space and completion semantics; only service order changes.
/// </summary>
public enum GoalWorkSchedulingMode
{
    LegacyMultiQueue,
    AnytimeMultiHeuristic,
}

/// <summary>Independent ordering policies. None is a legality or coverage proof.</summary>
public enum GoalWorkQueue
{
    AnchorExact,
    TstScarcity,
    TsdScarcity,
    MissingFill,
    RotationAlternatives,
    PostSpinHole,
    ParityPotential,
    FirstMoveNovelty,
    PatternMatch,
}

/// <summary>
/// Immutable, ordering-only estimates. Null means unknown, never impossible or
/// perfect. Hole/parity refer to a projected board, not a verified terminal rank.
/// Novelty is observed new-first-move yield; pattern matches use a real index.
/// </summary>
public sealed record GoalWorkHints(int? MissingFillCells = null, int? RotationAlternatives = null,
    int? PostSpinHoles = null, int? ParityPotential = null,
    int? FirstMoveNovelty = null, int? PatternMatches = null)
{
    public GoalWorkHints Validate()
    {
        if (MissingFillCells < 0 || RotationAlternatives < 0 || PostSpinHoles < 0 ||
            ParityPotential < 0 || FirstMoveNovelty < 0 || PatternMatches < 0)
            throw new ArgumentOutOfRangeException(nameof(MissingFillCells), "Known queue hints must be nonnegative.");
        return this;
    }
}

/// <summary>Detached cumulative accounting. Verification follows the originating queue even across a later flush.</summary>
public sealed record GoalWorkQueueMetrics(GoalWorkQueue Queue, long Quanta = 0,
    long States = 0, long Results = 0, long OrderedCalls = 0, long ExactVerified = 0,
    long NewPaths = 0, long NewFirstMoves = 0);

/// <summary>One primary comparison per queue, never a composite weighted score.</summary>
internal static class GoalWorkQueueOrdering
{
    internal static int Compare(GoalWorkQueue queue, GoalWorkHints left, GoalWorkHints right,
        int leftClear, int rightClear)
    {
        return queue switch
        {
            GoalWorkQueue.AnchorExact => 0,
            GoalWorkQueue.TstScarcity => (leftClear == 3 ? 0 : 1).CompareTo(rightClear == 3 ? 0 : 1),
            GoalWorkQueue.TsdScarcity => (leftClear == 2 ? 0 : 1).CompareTo(rightClear == 2 ? 0 : 1),
            GoalWorkQueue.MissingFill => CompareKnown(left.MissingFillCells, right.MissingFillCells),
            GoalWorkQueue.RotationAlternatives => CompareKnown(left.RotationAlternatives, right.RotationAlternatives, descending: true),
            GoalWorkQueue.PostSpinHole => CompareKnown(left.PostSpinHoles, right.PostSpinHoles),
            GoalWorkQueue.ParityPotential => CompareKnown(left.ParityPotential, right.ParityPotential),
            GoalWorkQueue.FirstMoveNovelty => CompareKnown(left.FirstMoveNovelty, right.FirstMoveNovelty, descending: true),
            GoalWorkQueue.PatternMatch => CompareKnown(left.PatternMatches, right.PatternMatches, descending: true),
            _ => throw new ArgumentOutOfRangeException(nameof(queue)),
        };
    }

    private static int CompareKnown(int? left, int? right, bool descending = false)
    {
        if (left is null) return right is null ? 0 : 1;
        if (right is null) return -1;
        return descending ? right.Value.CompareTo(left.Value) : left.Value.CompareTo(right.Value);
    }
}

internal sealed class GoalWorkQueueCounters
{
    private readonly GoalWorkQueueMetrics[] _metrics = Enum.GetValues<GoalWorkQueue>()
        .Select(queue => new GoalWorkQueueMetrics(queue)).ToArray();
    internal IReadOnlyList<GoalWorkQueueMetrics> Snapshot => Array.AsReadOnly((GoalWorkQueueMetrics[])_metrics.Clone());
    internal void Select(GoalWorkQueue queue) => Add(queue, quanta: 1);
    internal void Add(GoalWorkQueue queue, long states = 0, long results = 0, long ordered = 0,
        long exactVerified = 0, long newPaths = 0, long newFirstMoves = 0, long quanta = 0)
    {
        if (!Enum.IsDefined(queue)) throw new ArgumentOutOfRangeException(nameof(queue));
        if (states < 0 || results < 0 || ordered < 0 || exactVerified < 0 ||
            newPaths < 0 || newFirstMoves < 0 || quanta < 0) throw new ArgumentOutOfRangeException(nameof(states));
        var before = _metrics[(int)queue];
        _metrics[(int)queue] = before with
        {
            Quanta = Sum(before.Quanta, quanta), States = Sum(before.States, states),
            Results = Sum(before.Results, results), OrderedCalls = Sum(before.OrderedCalls, ordered),
            ExactVerified = Sum(before.ExactVerified, exactVerified), NewPaths = Sum(before.NewPaths, newPaths),
            NewFirstMoves = Sum(before.NewFirstMoves, newFirstMoves),
        };
    }
    private static long Sum(long left, long right) => left > long.MaxValue - right ? long.MaxValue : left + right;
}
