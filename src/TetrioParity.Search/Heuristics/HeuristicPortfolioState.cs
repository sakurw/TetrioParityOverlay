using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;
using static TetrioParity.Search.Heuristics.HeuristicPortfolioIdentity;

namespace TetrioParity.Search.Heuristics;

/// <summary>Explicit ownership of sampled goals, live cursor reservations and pending exact proofs.</summary>
internal sealed class HeuristicPortfolioLane(PieceFlowPlan plan, int clearCount, ulong planHash)
{
    private readonly GoalWorkQueue[] _queues = HeuristicGoalQueues.ForClear(clearCount);
    private int _nextQueue;
    public PieceFlowPlan Plan { get; } = plan;
    public int Depth => Plan.TotalPieceCount;
    public int ClearCount { get; } = clearCount;
    public ulong PlanHash { get; } = planHash;
    public IEnumerator<TSpinGoal?>? Enumerator { get; set; }
    public HeuristicSamplingWindow? Window { get; set; }
    public Queue<HeuristicSelectedGoal> Ready { get; } = [];
    public HeuristicLaneCounters Counters { get; } = new();
    public int RestartIndex { get; set; }
    public long DroppedFrontiers { get; set; }
    public bool NoMoreSampling { get; set; }
    public bool IsFinished { get; set; }
    public GoalWorkQueue NextQueue => _queues[_nextQueue];
    public GoalWorkQueue TakeQueue()
    {
        var result = NextQueue;
        _nextQueue = (_nextQueue + 1) % _queues.Length;
        return result;
    }
    public long EstimatedMemoryBytes => 2048L + (Window?.EstimatedMemoryBytes ?? 0) + Ready.Count * 4096L;
}

internal sealed class HeuristicPortfolioFrontier(HeuristicPortfolioLane lane, HeuristicSelectedGoal selected, GoalFamilySearchCursor cursor)
{
    public HeuristicPortfolioLane Lane { get; } = lane;
    public HeuristicSelectedGoal Selected { get; } = selected;
    public GoalFamilySearchCursor Cursor { get; } = cursor;
    public long States { get; set; }
    public int Results { get; set; }
    public long OrderedScheduled { get; set; }
    // A logical quantum can cross many public one-state Advance calls.
    public long QuantumRemaining { get; set; }
}

internal sealed record HeuristicSelectedGoal(TSpinGoal Goal, int RestartIndex, GoalWorkQueue Queue);
internal sealed record HeuristicPendingCandidate(HeuristicPortfolioLane Lane, int RestartIndex, TSpinGoal Goal,
    StructuralConstruction Construction, GoalWorkQueue Queue);
internal sealed class HeuristicLaneCounters
{
    public long Advances, States, Results, Ordered, NewPaths, NewFirstMoves;
}
internal readonly record struct HeuristicOrderedCandidateKey(HeuristicGoalKey Goal, string Plan, string PlacementSet);
