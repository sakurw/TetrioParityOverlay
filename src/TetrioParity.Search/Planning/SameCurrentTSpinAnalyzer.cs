using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;

namespace TetrioParity.Search.Planning;

public interface ISameCurrentTSpinAnalyzer
{
    SameCurrentTSpinSearchResult Analyze(
        GoalDirectedSearchRequest request,
        DirectTerrainAssessment currentTerrain,
        CancellationToken cancellationToken = default);
}

/// <summary>Runs the complete Phase-3 fast path when CURRENT is T.</summary>
public sealed class SameCurrentTSpinAnalyzer : ISameCurrentTSpinAnalyzer
{
    private readonly SameCurrentTSpinSearch _search;

    internal bool UsesDefaultReachability => _search.UsesDefaultReachability;

    public SameCurrentTSpinAnalyzer(SameCurrentTSpinSearch? search = null)
    {
        _search = search ?? new SameCurrentTSpinSearch();
    }

    public SameCurrentTSpinSearchResult Analyze(
        GoalDirectedSearchRequest request,
        DirectTerrainAssessment currentTerrain,
        CancellationToken cancellationToken = default) =>
        AnalyzeCore(
            request,
            currentTerrain,
            sharedReachabilityCache: null,
            cancellationToken);

    internal SameCurrentTSpinSearchResult AnalyzeWithCache(
        GoalDirectedSearchRequest request,
        DirectTerrainAssessment currentTerrain,
        SearchReachabilityCache sharedReachabilityCache,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sharedReachabilityCache);
        return AnalyzeCore(
            request,
            currentTerrain,
            sharedReachabilityCache,
            cancellationToken);
    }

    private SameCurrentTSpinSearchResult AnalyzeCore(
        GoalDirectedSearchRequest request,
        DirectTerrainAssessment currentTerrain,
        SearchReachabilityCache? sharedReachabilityCache,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(currentTerrain);
        cancellationToken.ThrowIfCancellationRequested();
        if (request.PieceFlow.CurrentPiece != CellKind.T)
        {
            return Empty();
        }

        // currentTerrain.Frame is the pre-event board frame, not a candidate's
        // post-collapse next frame. Reusing it would attach a false target
        // transition to SAME. The fast path only needs event/spin counting;
        // ordered candidates resolve their own after-board frames in Phase 7.
        IReadOnlyList<ParityFrame> frames = Array.Empty<ParityFrame>();
        return sharedReachabilityCache is null
            ? _search.Search(
                request.InitialBoard,
                request.MovementRules,
                request.SpinRules,
                frames,
                cancellationToken)
            : _search.SearchWithCache(
                request.InitialBoard,
                request.MovementRules,
                request.SpinRules,
                frames,
                sharedReachabilityCache,
                cancellationToken);
    }

    public static SameCurrentTSpinSearchResult Empty() => new([], 0, 0, 0);
}
