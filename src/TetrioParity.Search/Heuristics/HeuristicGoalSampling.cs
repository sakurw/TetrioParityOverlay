using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;
using static TetrioParity.Search.Heuristics.HeuristicPortfolioIdentity;

namespace TetrioParity.Search.Heuristics;

/// <summary>Independent bounded priority views; candidates are shared, never synthesized.</summary>
internal static class HeuristicGoalQueues
{
    internal static GoalWorkQueue[] ForClear(int clear) => Enum.GetValues<GoalWorkQueue>()
        .Where(queue => (queue != GoalWorkQueue.TstScarcity || clear == 3) &&
            (queue != GoalWorkQueue.TsdScarcity || clear == 2)).ToArray();
}

internal sealed class HeuristicSamplingWindow
{
    private readonly int _capacity;
    private readonly Dictionary<GoalWorkQueue, List<HeuristicGoalSample>> _views;
    private readonly HashSet<HeuristicGoalKey> _seen = [];
    public HeuristicSamplingWindow(int capacity, int clear, GoalWorkQueue queue)
    {
        _capacity = capacity;
        Queue = queue;
        _views = HeuristicGoalQueues.ForClear(clear).ToDictionary(kind => kind, _ => new List<HeuristicGoalSample>(capacity));
    }
    public GoalWorkQueue Queue { get; }
    public int Steps { get; set; }
    public long GoalsSeen { get; set; }
    // Shared samples are conservatively charged in every retaining view.
    public long EstimatedMemoryBytes => 1024L + _views.Values.Sum(view => view.Count * 4096L) + _seen.Count * 768L;
    public bool Consider(HeuristicGoalSample sample)
    {
        if (!_seen.Add(sample.Key)) return false;
        var replaced = false;
        foreach (var pair in _views)
        {
            var view = pair.Value;
            if (view.Count < _capacity) { view.Add(sample); continue; }
            var comparer = new HeuristicGoalSampleComparer(pair.Key);
            var worst = 0;
            for (var index = 1; index < view.Count; index++)
                if (comparer.Compare(view[worst], view[index]) < 0) worst = index;
            if (comparer.Compare(sample, view[worst]) >= 0) continue;
            view[worst] = sample;
            replaced = true;
        }
        return replaced;
    }
    public HeuristicGoalSample? Best(GoalWorkQueue queue, ISet<HeuristicGoalKey> selected) =>
        _views[queue].Where(sample => !selected.Contains(sample.Key)).Order(new HeuristicGoalSampleComparer(queue)).FirstOrDefault();
}

internal sealed class HeuristicGoalSampleComparer(GoalWorkQueue queue) : IComparer<HeuristicGoalSample>
{
    public int Compare(HeuristicGoalSample? left, HeuristicGoalSample? right)
    {
        if (ReferenceEquals(left, right)) return 0;
        if (left is null) return 1;
        if (right is null) return -1;
        var compared = GoalWorkQueueOrdering.Compare(queue, left.Hints, right.Hints,
            left.Goal.TargetClearRows.Count, right.Goal.TargetClearRows.Count);
        if (compared != 0) return compared;
        // The anchor keeps admission order; heuristic ties are stable seeded
        // tickets, never another semantic score with a hidden giant weight.
        compared = queue == GoalWorkQueue.AnchorExact
            ? left.Ordinal.CompareTo(right.Ordinal) : left.Ticket.CompareTo(right.Ticket);
        return compared != 0 ? compared : CompareGoalKeys(left.Key, right.Key);
    }
}

internal sealed record HeuristicGoalSample(TSpinGoal Goal, HeuristicGoalKey Key, GoalWorkHints Hints, ulong Ticket, long Ordinal);
