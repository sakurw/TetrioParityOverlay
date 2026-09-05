using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Reachability;

namespace TetrioParity.Search.Evaluation;

public interface ISameCurrentTSpinSearch
{
    SameCurrentTSpinSearchResult Search(
        SearchBoard board,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        IReadOnlyList<ParityFrame>? targetFrames = null,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Exhaustively evaluates every current-T lock pose which has a reachable
/// incoming rotation edge. Geometry, spin classification, actual clears, and
/// parity are delegated to the shared Core implementations.
/// </summary>
public sealed class SameCurrentTSpinSearch : ISameCurrentTSpinSearch
{
    private readonly ISearchReachableLockEnumerator _reachability;
    private readonly ITSpinRuleEvaluator _spinRuleEvaluator;
    private readonly ILockedPlacementSimulator _placementSimulator;
    private readonly IUnifiedTerrainTransitionEngine _transitionEngine;

    internal bool UsesDefaultReachability { get; }

    public SameCurrentTSpinSearch(
        ISearchReachableLockEnumerator? reachability = null,
        ITSpinRuleEvaluator? spinRuleEvaluator = null,
        ILockedPlacementSimulator? placementSimulator = null,
        IUnifiedTerrainTransitionEngine? transitionEngine = null)
    {
        UsesDefaultReachability = reachability is null;
        _reachability = reachability ?? new SearchBoardReachableLockEnumerator();
        _spinRuleEvaluator = spinRuleEvaluator ?? new TSpinRuleEvaluator();
        _placementSimulator = placementSimulator ?? new LockedPlacementSimulator();
        _transitionEngine = transitionEngine ?? new UnifiedTerrainTransitionEngine();
    }

    public SameCurrentTSpinSearchResult Search(
        SearchBoard board,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        IReadOnlyList<ParityFrame>? targetFrames = null,
        CancellationToken cancellationToken = default) =>
        SearchCore(
            board,
            movementRules,
            spinRules,
            targetFrames,
            sharedReachabilityCache: null,
            cancellationToken);

    internal SameCurrentTSpinSearchResult SearchWithCache(
        SearchBoard board,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        IReadOnlyList<ParityFrame>? targetFrames,
        SearchReachabilityCache sharedReachabilityCache,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sharedReachabilityCache);
        return SearchCore(
            board,
            movementRules,
            spinRules,
            targetFrames,
            sharedReachabilityCache,
            cancellationToken);
    }

    private SameCurrentTSpinSearchResult SearchCore(
        SearchBoard board,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        IReadOnlyList<ParityFrame>? targetFrames,
        SearchReachabilityCache? sharedReachabilityCache,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(movementRules);
        ArgumentNullException.ThrowIfNull(spinRules);
        cancellationToken.ThrowIfCancellationRequested();
        var requestedFrames = targetFrames?.ToArray() ?? [];
        var beforeBoard = board.ToBoardSnapshot();
        var reachable = sharedReachabilityCache is null
            ? _reachability.Enumerate(
                board,
                CellKind.T,
                movementRules,
                cancellationToken)
            : sharedReachabilityCache.GetOrEnumerate(
                board,
                CellKind.T,
                movementRules,
                _reachability,
                cancellationToken,
                out _);

        var candidates = new List<SameCurrentTSpinCandidate>();
        var rotationEndedPoseCount = 0;

        foreach (var reachableLock in reachable.Locks
                     .OrderByDescending(item => TSpinExplorationOrder.CountCompletedRows(board, item.Pose))
                     .ThenBy(static item => PracticalRotationOrder.Priority(item.Pose.Rotation))
                     .ThenBy(static item => item.Pose.OriginY)
                     .ThenBy(static item => item.Pose.OriginX))
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (reachableLock.Pose.Piece != CellKind.T || !reachableLock.CanEndWithRotation)
            {
                continue;
            }

            rotationEndedPoseCount++;
            var placedCells = reachableLock.Pose.Cells
                .Select(static cell => (GridPoint)cell)
                .ToArray();
            var simulation = _placementSimulator.Simulate(
                beforeBoard,
                CellKind.T,
                placedCells);
            if (!simulation.IsValid ||
                simulation.AfterBoard is null ||
                simulation.ClearedRows.Count is < 1 or > 3)
            {
                continue;
            }

            var routes = reachableLock.RotationEndEdges
                .Select(edge => new SameCurrentTSpinRoute(
                    edge,
                    _spinRuleEvaluator.Evaluate(new TSpinEvaluationRequest(
                        beforeBoard,
                        reachableLock.Pose,
                        lastSuccessfulActionWasRotation: true,
                        spinRules,
                        edge.KickEvidence))))
                .Where(static route => route.SpinRuleResult.IsSpin)
                .OrderByDescending(static route => route.SpinRuleResult.Classification)
                .ThenBy(static route => route.FinalRotationEdge.Kind)
                .ThenBy(static route => route.FinalRotationEdge.From.Rotation)
                .ThenBy(static route => route.FinalRotationEdge.From.OriginY)
                .ThenBy(static route => route.FinalRotationEdge.From.OriginX)
                .ThenBy(static route => route.FinalRotationEdge.KickEvidence.OverallAttemptIndex)
                .ToArray();
            if (routes.Length == 0)
            {
                continue;
            }

            var preferred = routes[0];
            var placement = new LockedPlacementTransition(
                beforeBoard,
                simulation.AfterBoard,
                CellKind.T,
                placedCells,
                simulation.ClearedRows,
                new SpinEvidence
                {
                    LastSuccessfulActionWasRotation = true,
                    FinalRotationQuarterTurns = (int)reachableLock.Pose.Rotation,
                    FinalOrigin = reachableLock.Pose.Origin,
                    KickIndex = preferred.FinalRotationEdge.KickEvidence.OverallAttemptIndex,
                    IsMini = preferred.SpinRuleResult.Classification == TSpinClassification.Mini,
                });
            var parity = _transitionEngine.Analyze(
                new TerrainTransitionRequest(placement, requestedFrames));
            candidates.Add(new SameCurrentTSpinCandidate(
                reachableLock.Pose,
                routes,
                simulation,
                parity));
        }

        return new SameCurrentTSpinSearchResult(
            candidates,
            reachable.ReachableStateCount,
            reachable.Locks.Count,
            rotationEndedPoseCount);
    }
}
