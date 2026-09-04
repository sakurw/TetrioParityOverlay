using TetrioParity.Search.Evaluation;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

public interface IGoalDirectedTSpinSearch
{
    GoalDirectedTSpinSearchResult Search(
        GoalDirectedSearchRequest request,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Runs total-piece layers in increasing order and publishes only sound
/// completeness claims. Its general Top-K proof is restricted to complete
/// iterative-deepening layer boundaries with an admissible optimistic bound.
/// </summary>
public sealed class GoalDirectedTSpinSearch : IGoalDirectedTSpinSearch
{
    private readonly IPieceFlowAnalyzer _pieceFlowAnalyzer;
    private readonly IGoalDirectedSearchLayerExplorer _layerExplorer;
    private readonly IFirstMoveAggregator _aggregator;
    private readonly IDirectTerrainEvaluator _currentTerrainEvaluator;
    private readonly ISameCurrentTSpinAnalyzer _sameCurrentAnalyzer;

    public GoalDirectedTSpinSearch(
        IPieceFlowAnalyzer? pieceFlowAnalyzer = null,
        IGoalDirectedSearchLayerExplorer? layerExplorer = null,
        IFirstMoveAggregator? aggregator = null,
        IDirectTerrainEvaluator? currentTerrainEvaluator = null,
        ISameCurrentTSpinAnalyzer? sameCurrentAnalyzer = null)
    {
        _pieceFlowAnalyzer = pieceFlowAnalyzer ?? new PieceFlowAnalyzer();
        _layerExplorer = layerExplorer ?? new GoalDirectedSearchLayerExplorer();
        _aggregator = aggregator ?? new FirstMoveAggregator();
        _currentTerrainEvaluator = currentTerrainEvaluator ?? new DirectTerrainEvaluator();
        _sameCurrentAnalyzer = sameCurrentAnalyzer ?? new SameCurrentTSpinAnalyzer();
    }

    public GoalDirectedTSpinSearchResult Search(
        GoalDirectedSearchRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        var evaluatedGameplayPathKeys = new HashSet<string>(StringComparer.Ordinal);
        var budgetLedger = new SearchBudgetLedger(request.StructuralBudget);
        var metrics = new List<SearchLayerMetrics>();
        ParityRank? frontierUpperBound = null;
        PieceFlowAnalysis? pieceFlow = null;
        var currentTerrain = _currentTerrainEvaluator.Evaluate(
            request.InitialBoard.ToBoardSnapshot());
        var sameCurrent = SameCurrentTSpinAnalyzer.Empty();
        using var timeoutSource = request.TimeLimit is { } timeLimit
            ? new CancellationTokenSource(timeLimit)
            : null;
        using var linkedSource = timeoutSource is null
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)
            : CancellationTokenSource.CreateLinkedTokenSource(
                cancellationToken,
                timeoutSource.Token);
        var workToken = linkedSource.Token;

        try
        {
            workToken.ThrowIfCancellationRequested();
            sameCurrent = _sameCurrentAnalyzer.Analyze(request, currentTerrain, workToken);
            workToken.ThrowIfCancellationRequested();
            pieceFlow = _pieceFlowAnalyzer.Analyze(
                request.PieceFlow,
                request.SearchOptions.MaxTotalPieces);
            workToken.ThrowIfCancellationRequested();

            if (pieceFlow.Status == PieceFlowAnalysisStatus.NoReachableTargetT)
            {
                return BuildResult(
                    SearchCompleteness.NoReachableTargetT,
                    "The exact CURRENT/NEXT/HOLD prefix contains no reachable terminal T.");
            }

            var completedLayers = new HashSet<int>();
            for (var totalPieceCount = 1;
                 totalPieceCount <= request.SearchOptions.MaxTotalPieces;
                 totalPieceCount++)
            {
                workToken.ThrowIfCancellationRequested();
                var plans = pieceFlow.Plans
                    .Where(plan => plan.TotalPieceCount == totalPieceCount)
                    .ToArray();
                var layer = _layerExplorer.Explore(
                    request,
                    totalPieceCount,
                    plans,
                    evaluatedGameplayPathKeys,
                    budgetLedger,
                    workToken);
                foreach (var path in layer.Paths)
                {
                    paths.TryAdd(path.GameplayPathKey, path);
                }

                var exactPieceFlow = pieceFlow.Status == PieceFlowAnalysisStatus.Complete;
                var completed = layer.IsComplete && exactPieceFlow;
                metrics.Add(layer.Metrics with { Completed = completed });
                if (completed)
                {
                    completedLayers.Add(totalPieceCount);
                }

                var aggregation = _aggregator.Aggregate(paths.Values);
                // A later plan can report an early T endpoint, but the exact
                // PieceFlowAnalyzer also emitted that physical prefix as its
                // own shallower terminal plan. Completed shallower layers plus
                // GameplayPathKey dedup therefore make d+1 the minimum depth
                // of every still-unseen physical path.
                frontierUpperBound = completed &&
                    totalPieceCount < request.SearchOptions.MaxTotalPieces
                        ? new ParityRank(
                            IsQualityConfirmed: true,
                            TerrainQuality.Balanced,
                            TotalPieceCount: totalPieceCount + 1)
                        : null;
                if (request.TopKOptions.EnableLayerBoundaryTopKCertification &&
                    frontierUpperBound is { } upperBound &&
                    CanCertifyTopK(
                        aggregation,
                        upperBound,
                        request.TopKOptions.ResultLimit))
                {
                    return BuildResult(
                        SearchCompleteness.CertifiedTopK,
                        "Five distinct first moves strictly outrank the optimistic later-layer frontier.",
                        aggregation);
                }

                var entireConfiguredScopeComplete = completed &&
                    totalPieceCount == request.SearchOptions.MaxTotalPieces;
                if (!entireConfiguredScopeComplete &&
                    request.TopKOptions.AllowParityMaxTieSubsetStop &&
                    exactPieceFlow &&
                    CanCertifyParityMaxFive(
                        aggregation,
                        completedLayers,
                        request.TopKOptions.ResultLimit))
                {
                    return BuildResult(
                        SearchCompleteness.CertifiedParityMax5,
                        "Five distinct Balanced first moves are confirmed; tied candidates were not fully enumerated.",
                        aggregation);
                }

                if (!layer.IsComplete)
                {
                    return BuildResult(
                        layer.StopReason ?? SearchCompleteness.NodeLimitReached,
                        layer.Diagnostic ?? "The current layer stopped before exhaustive completion.",
                        aggregation);
                }

                workToken.ThrowIfCancellationRequested();
            }

            if (pieceFlow.Status == PieceFlowAnalysisStatus.Incomplete)
            {
                return BuildResult(
                    MapPieceFlowIncomplete(pieceFlow.IncompleteReasons),
                    "Only fully known piece-flow prefixes were searched; unknown pieces were not invented.");
            }

            return BuildResult(
                SearchCompleteness.CompleteAutoScope,
                "Every layer, exact piece-flow plan, generated goal, structure, and ordering in the configured scope was exhausted.");
        }
        catch (OperationCanceledException) when (
            timeoutSource?.IsCancellationRequested == true &&
            !cancellationToken.IsCancellationRequested)
        {
            return BuildResult(
                SearchCompleteness.TimeLimitReached,
                $"The search exceeded its {request.TimeLimit} time limit.");
        }
        catch (OperationCanceledException)
        {
            return BuildResult(
                SearchCompleteness.CancelledByNewerContext,
                "Search was cancelled by a newer decision context.");
        }

        GoalDirectedTSpinSearchResult BuildResult(
            SearchCompleteness completeness,
            string diagnostic,
            FirstMoveAggregationResult? aggregation = null) =>
            new(
                completeness,
                aggregation ?? _aggregator.Aggregate(paths.Values),
                metrics,
                request.SearchOptions.MaxTotalPieces,
                currentTerrain,
                sameCurrent,
                pieceFlow,
                diagnostic,
                frontierUpperBound);
    }

    private static bool CanCertifyTopK(
        FirstMoveAggregationResult aggregation,
        ParityRank frontierUpperBound,
        int resultLimit)
    {
        if (aggregation.RankedFirstMoves.Count < resultLimit)
        {
            return false;
        }

        var fifth = aggregation.RankedFirstMoves[resultLimit - 1].Rank;
        return ParityRankComparer.Instance.Compare(fifth, frontierUpperBound) < 0;
    }

    private static bool CanCertifyParityMaxFive(
        FirstMoveAggregationResult aggregation,
        IReadOnlySet<int> completedLayers,
        int resultLimit)
    {
        var top = aggregation.RankedFirstMoves.Take(resultLimit).ToArray();
        if (top.Length != resultLimit ||
            top.Any(candidate =>
                !candidate.Rank.IsQualityConfirmed ||
                candidate.Rank.Quality != TerrainQuality.Balanced))
        {
            return false;
        }

        var deepestWinningLayer = top.Max(static candidate => candidate.Rank.TotalPieceCount);
        for (var layer = 1; layer < deepestWinningLayer; layer++)
        {
            if (!completedLayers.Contains(layer))
            {
                return false;
            }
        }

        return true;
    }

    private static SearchCompleteness MapPieceFlowIncomplete(
        IReadOnlyList<PieceFlowCompleteness> reasons)
    {
        if (reasons.Contains(PieceFlowCompleteness.UnknownCurrentPiece))
        {
            return SearchCompleteness.UnknownCurrentPiece;
        }

        if (reasons.Contains(PieceFlowCompleteness.UnknownHold))
        {
            return SearchCompleteness.UnknownHold;
        }

        return SearchCompleteness.UnknownQueueSuffix;
    }
}
