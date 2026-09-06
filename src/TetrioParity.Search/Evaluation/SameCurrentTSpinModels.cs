using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;

namespace TetrioParity.Search.Evaluation;

public sealed record SameCurrentTSpinRoute(
    RotationEndEdge FinalRotationEdge,
    TSpinRuleResult SpinRuleResult);

public sealed class SameCurrentTSpinCandidate
{
    private readonly IReadOnlyList<SameCurrentTSpinRoute> _routes;

    public SameCurrentTSpinCandidate(
        PlacementPoseEvidence pose,
        IEnumerable<SameCurrentTSpinRoute> routes,
        LockedPlacementSimulationResult simulation,
        TerrainTransitionResult parityTransition)
    {
        Pose = pose ?? throw new ArgumentNullException(nameof(pose));
        ArgumentNullException.ThrowIfNull(routes);
        var routeCopy = routes.ToArray();
        if (routeCopy.Length == 0 || routeCopy.Any(static route => !route.SpinRuleResult.IsSpin))
        {
            throw new ArgumentException("A terminal candidate requires at least one T-spin route.", nameof(routes));
        }

        _routes = Array.AsReadOnly(routeCopy);
        Simulation = simulation ?? throw new ArgumentNullException(nameof(simulation));
        ParityTransition = parityTransition ?? throw new ArgumentNullException(nameof(parityTransition));
    }

    public PlacementPoseEvidence Pose { get; }

    public IReadOnlyList<SameCurrentTSpinRoute> Routes => _routes;

    public LockedPlacementSimulationResult Simulation { get; }

    public TerrainTransitionResult ParityTransition { get; }

    public TSpinClassification BestClassification => _routes.Any(
        static route => route.SpinRuleResult.Classification == TSpinClassification.Full)
            ? TSpinClassification.Full
            : TSpinClassification.Mini;

    public int ActualClearCount => Simulation.ClearedRows.Count;
}

public sealed class SameCurrentTSpinSearchResult
{
    private readonly IReadOnlyList<SameCurrentTSpinCandidate> _candidates;

    public SameCurrentTSpinSearchResult(
        IEnumerable<SameCurrentTSpinCandidate> candidates,
        int reachableStateCount,
        int groundedPoseCount,
        int rotationEndedPoseCount,
        TSpinStageCounters? stageCounters = null,
        IEnumerable<TSpinClearStageCounters>? clearStageCounters = null,
        bool isComplete = true)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        if (reachableStateCount < 0 || groundedPoseCount < 0 || rotationEndedPoseCount < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(reachableStateCount),
                "Search counters cannot be negative.");
        }

        _candidates = Array.AsReadOnly(candidates.ToArray());
        ReachableStateCount = reachableStateCount;
        GroundedPoseCount = groundedPoseCount;
        RotationEndedPoseCount = rotationEndedPoseCount;
        StageCounters = stageCounters;
        ClearStageCounters = Array.AsReadOnly((clearStageCounters ?? []).ToArray());
        IsComplete = isComplete;
    }

    public IReadOnlyList<SameCurrentTSpinCandidate> Candidates => _candidates;

    public int ReachableStateCount { get; }

    public int GroundedPoseCount { get; }

    public int RotationEndedPoseCount { get; }

    /// <summary>Null for legacy injected analyzers which do not report measured stages.</summary>
    public TSpinStageCounters? StageCounters { get; }

    public IReadOnlyList<TSpinClearStageCounters> ClearStageCounters { get; }

    public bool IsComplete { get; }
}
