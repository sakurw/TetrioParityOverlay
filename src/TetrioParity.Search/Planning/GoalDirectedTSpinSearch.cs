using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;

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
    private const long RequestReachabilityCacheBytes = 8L * 1024 * 1024;
    private readonly IPieceFlowAnalyzer _pieceFlowAnalyzer;
    private readonly IGoalDirectedSearchLayerExplorer _layerExplorer;
    private readonly IFirstMoveAggregator _aggregator;
    private readonly IDirectTerrainEvaluator _currentTerrainEvaluator;
    private readonly ISameCurrentTSpinAnalyzer _sameCurrentAnalyzer;
    private readonly GoalDirectedSearchLayerExplorer? _cacheAwareLayerExplorer;
    private readonly SameCurrentTSpinAnalyzer? _cacheAwareSameCurrentAnalyzer;
    private readonly bool _useScheduledDiscovery;
    private readonly bool _useExactTwoPiece;
    private readonly ContinuationPatternCache? _continuationCache;
    private readonly TSpinContinuationRanker? _continuationRanker;

    public GoalDirectedTSpinSearch(
        IPieceFlowAnalyzer? pieceFlowAnalyzer = null,
        IGoalDirectedSearchLayerExplorer? layerExplorer = null,
        IFirstMoveAggregator? aggregator = null,
        IDirectTerrainEvaluator? currentTerrainEvaluator = null,
        ISameCurrentTSpinAnalyzer? sameCurrentAnalyzer = null,
        ContinuationPatternCache? continuationCache = null)
    {
        _useScheduledDiscovery = pieceFlowAnalyzer is null && layerExplorer is null &&
            aggregator is null && currentTerrainEvaluator is null && sameCurrentAnalyzer is null;
        // Presentation/ranking instrumentation cannot silently narrow the physical
        // N2 movement scope. Explicit injected movement/flow explorers retain their seam.
        _useExactTwoPiece = pieceFlowAnalyzer is null && layerExplorer is null && sameCurrentAnalyzer is null;
        _pieceFlowAnalyzer = pieceFlowAnalyzer ?? new PieceFlowAnalyzer();
        _layerExplorer = layerExplorer ?? new GoalDirectedSearchLayerExplorer();
        _aggregator = aggregator ?? new FirstMoveAggregator();
        _currentTerrainEvaluator = currentTerrainEvaluator ?? new DirectTerrainEvaluator();
        _sameCurrentAnalyzer =
            sameCurrentAnalyzer ?? new SameCurrentTSpinAnalyzer();
        _continuationCache = continuationCache;
        _continuationRanker = continuationCache is null ? null : new TSpinContinuationRanker();

        if (_layerExplorer is GoalDirectedSearchLayerExplorer
            {
                UsesDefaultReachability: true,
            } concreteLayerExplorer &&
            _sameCurrentAnalyzer is SameCurrentTSpinAnalyzer
            {
                UsesDefaultReachability: true,
            } concreteSameCurrentAnalyzer)
        {
            _cacheAwareLayerExplorer = concreteLayerExplorer;
            _cacheAwareSameCurrentAnalyzer = concreteSameCurrentAnalyzer;
        }
    }

    /// <summary>
    /// Internal integration-test seam. Both concrete consumers receive the
    /// same enumerator instance, so sharing remains safe while BFS calls can
    /// be counted without adding a production-global diagnostic hook.
    /// </summary>
    internal GoalDirectedTSpinSearch(
        ISearchReachableLockEnumerator sharedDefaultReachabilityProbe)
    {
        ArgumentNullException.ThrowIfNull(sharedDefaultReachabilityProbe);
        _pieceFlowAnalyzer = new PieceFlowAnalyzer();
        _aggregator = new FirstMoveAggregator();
        _currentTerrainEvaluator = new DirectTerrainEvaluator();
        _cacheAwareLayerExplorer = new GoalDirectedSearchLayerExplorer(
            orderedVerifier: new OrderedConstructionVerifier(
                reachability: sharedDefaultReachabilityProbe));
        _cacheAwareSameCurrentAnalyzer = new SameCurrentTSpinAnalyzer(
            new SameCurrentTSpinSearch(
                reachability: sharedDefaultReachabilityProbe));
        _layerExplorer = _cacheAwareLayerExplorer;
        _sameCurrentAnalyzer = _cacheAwareSameCurrentAnalyzer;
        _continuationCache = null;
        _continuationRanker = null;
    }

    public GoalDirectedTSpinSearchResult Search(
        GoalDirectedSearchRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var requestStarted = Stopwatch.GetTimestamp();
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        var pool = request.Objective == SearchObjective.CandidateDiscovery ? new CandidatePool() : null;
        IReadOnlyCollection<RankedTerminalPath> CurrentPaths() => pool is null ? paths.Values : pool.Paths;
        void AddPath(RankedTerminalPath path)
        {
            if (path.Rank.LineClearCount < request.SearchOptions.MinimumLineClearCount)
            {
                return;
            }
            if (pool is null) paths.TryAdd(path.GameplayPathKey, path);
            else pool.Add(path);
        }
        var evaluatedGameplayPathKeys = new HashSet<string>(StringComparer.Ordinal);
        var budgetLedger = new SearchBudgetLedger(request.StructuralBudget);
        var metrics = new List<SearchLayerMetrics>();
        ParityRank? frontierUpperBound = null;
        PieceFlowAnalysis? pieceFlow = null;
        var currentTerrain = _currentTerrainEvaluator.Evaluate(
            request.InitialBoard.ToBoardSnapshot());
        var sameCurrent = SameCurrentTSpinAnalyzer.Empty();
        SameCurrentTSpinSearchResult? immediateEvaluation = null;
        IReadOnlyList<PieceFlowHoldAction> immediateSourceActions = [];
        var immediateComplete = false;
        TwoPieceExactLayer? twoPiece = null;
        var requestReachabilityCache =
            _cacheAwareLayerExplorer is not null &&
            _cacheAwareSameCurrentAnalyzer is not null
                ? new SearchReachabilityCache(RequestReachabilityCacheBytes)
                : null;
        using var timeoutSource = request.TimeLimit is { } timeLimit
            ? new CancellationTokenSource()
            : null;
        using var linkedSource = timeoutSource is null
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)
            : CancellationTokenSource.CreateLinkedTokenSource(
                cancellationToken,
                timeoutSource.Token);
        var workToken = linkedSource.Token;

        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!request.MovementRules.IsSupportedTetrioRecognitionProfile || !request.SpinRules.IsSupported)
                return BuildResult(!request.MovementRules.IsSupportedTetrioRecognitionProfile
                    ? SearchCompleteness.UnsupportedMovementRules : SearchCompleteness.UnsupportedSpinRules,
                    "Unsupported rules do not provide a complete immediate or construction scope.");
            var immediateStarted = Stopwatch.GetTimestamp();
            var immediateAllocated = GC.GetAllocatedBytesForCurrentThread();
            var immediateActions = immediateSourceActions = ImmediateTSpinLayer.Actions(request.PieceFlow);
            var immediate = SameCurrentTSpinAnalyzer.Empty();
            if (immediateActions.Count != 0)
            {
                var immediateRequest = request.PieceFlow.CurrentPiece == CellKind.T ? request :
                    new GoalDirectedSearchRequest(request.InitialBoard, new PieceFlowInput(CellKind.T, []),
                        request.MovementRules, request.SpinRules, request.SearchOptions,
                        request.TopKOptions, request.StructuralBudget, request.KnownEventAxisColumn);
                immediate = requestReachabilityCache is null
                    ? _sameCurrentAnalyzer.Analyze(immediateRequest, currentTerrain, cancellationToken)
                    : _cacheAwareSameCurrentAnalyzer!.AnalyzeWithCache(immediateRequest,
                        currentTerrain, requestReachabilityCache, cancellationToken);
                if (request.PieceFlow.CurrentPiece == CellKind.T) sameCurrent = immediate;
                immediateEvaluation = immediate;
                foreach (var path in ImmediateTSpinLayer.Rank(request, immediate, immediateActions, cancellationToken))
                {
                    AddPath(path);
                    evaluatedGameplayPathKeys.Add(path.GameplayPathKey);
                }
            }
            var immediatePaths = CurrentPaths();
            immediateComplete = new PieceFlowAnalyzer().Analyze(request.PieceFlow, 1).Status != PieceFlowAnalysisStatus.Incomplete;
            var immediateLayer = new SearchLayerExploration(immediatePaths, new SearchLayerMetrics(
                1, immediateActions.Count, immediatePaths.Count, null, 0, 0, 0, immediatePaths.Count, immediatePaths.Count,
                immediatePaths.Count(path => path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine),
                immediatePaths.Select(path => path.FirstMove).Distinct().Count(), 0, null,
                GC.GetAllocatedBytesForCurrentThread() - immediateAllocated,
                Stopwatch.GetElapsedTime(immediateStarted), immediateEvaluation?.IsComplete ?? true));
            // Retain the bounded immediate-T result, but charge its elapsed
            // time to the SAME request budget. NEXT/context cancellation also
            // interrupts this initial movement query; it has no artificial wait.
            if (request.TimeLimit is { } timeBudget)
            {
                var remaining = timeBudget - Stopwatch.GetElapsedTime(requestStarted);
                if (remaining <= TimeSpan.Zero) timeoutSource!.Cancel();
                else timeoutSource!.CancelAfter(remaining);
            }
            workToken.ThrowIfCancellationRequested();
            pieceFlow = _pieceFlowAnalyzer.Analyze(
                request.PieceFlow,
                request.SearchOptions.MaxTotalPieces);
            if (_useExactTwoPiece && request.SearchOptions.MaxTotalPieces >= 2)
                twoPiece = new TwoPieceExactLayer(request, requestReachabilityCache!);
            workToken.ThrowIfCancellationRequested();

            if (pieceFlow.Status == PieceFlowAnalysisStatus.NoReachableTargetT)
            {
                return BuildResult(
                    SearchCompleteness.NoReachableTargetT,
                    "The exact CURRENT/NEXT/HOLD prefix contains no reachable terminal T.");
            }

            if (_useScheduledDiscovery && request.Objective == SearchObjective.CandidateDiscovery)
            {
                metrics.Add(immediateLayer.Metrics with { Completed = immediateComplete });
                using var work = new GoalDirectedDiscoveryWork(request, pieceFlow, requestReachabilityCache!,
                    minimumTotalPieces: 3);
                try
                {
                    ExactShallowSearchIntegration.AdvanceDiscovery(request, requestStarted, twoPiece, work,
                        pool!, evaluatedGameplayPathKeys, workToken);
                }
                finally
                {
                    if (twoPiece is not null) metrics.Add(TwoPieceExactDiagnostics.ProjectLayer(twoPiece));
                    metrics.AddRange(work.LayerMetrics);
                }
                if (work.IsComplete && (twoPiece is null || twoPiece.IsComplete))
                    return pieceFlow.Status == PieceFlowAnalysisStatus.Complete
                        ? BuildResult(SearchCompleteness.CompleteAutoScope, "All exact scheduled work lanes in scope were exhausted.")
                        : BuildResult(MapPieceFlowIncomplete(pieceFlow.IncompleteReasons), "All known exact piece-flow work was exhausted; unknown pieces were not invented.");
                return BuildResult(work.StructuralStates + (twoPiece?.States ?? 0) >= request.StructuralBudget.MaxVisitedStates ||
                    work.StructuralResults + (twoPiece?.EmittedCandidates ?? 0) >= request.StructuralBudget.MaxResults
                        ? SearchCompleteness.NodeLimitReached : SearchCompleteness.TimeLimitReached,
                    "The one-shot allowance ended with resumable work remaining; candidate count did not stop discovery.");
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
                var layer = totalPieceCount == 1 && _cacheAwareLayerExplorer is not null
                    ? immediateLayer
                    : totalPieceCount == 2 && twoPiece is not null
                    ? ExactShallowSearchIntegration.ExploreLayer(request, requestStarted, twoPiece, budgetLedger, AddPath, workToken)
                    : requestReachabilityCache is null
                    ? _layerExplorer.Explore(
                        request,
                        totalPieceCount,
                        plans,
                        evaluatedGameplayPathKeys,
                        budgetLedger,
                        workToken)
                    : _cacheAwareLayerExplorer!.ExploreWithCache(
                        request,
                        totalPieceCount,
                        plans,
                        evaluatedGameplayPathKeys,
                        budgetLedger,
                        requestReachabilityCache,
                        workToken);
                foreach (var path in layer.Paths)
                {
                    AddPath(path);
                }

                var exactPieceFlow = pieceFlow.Status == PieceFlowAnalysisStatus.Complete;
                var layerFlowComplete = _pieceFlowAnalyzer.Analyze(request.PieceFlow, totalPieceCount).Status !=
                    PieceFlowAnalysisStatus.Incomplete;
                var completed = layer.IsComplete && layerFlowComplete;
                metrics.Add(layer.Metrics with { Completed = completed });
                if (completed)
                {
                    completedLayers.Add(totalPieceCount);
                }

                var aggregation = _aggregator.Aggregate(CurrentPaths());
                // A later plan can report an early T endpoint, but the exact
                // PieceFlowAnalyzer also emitted that physical prefix as its
                // own shallower terminal plan. Completed shallower layers plus
                // GameplayPathKey dedup therefore make d+1 the minimum depth
                // of every still-unseen physical path.
                frontierUpperBound = completed && exactPieceFlow &&
                    totalPieceCount < request.SearchOptions.MaxTotalPieces
                        ? new ParityRank(
                            IsQualityConfirmed: true,
                            TerrainQuality.Balanced,
                            TotalPieceCount: totalPieceCount + 1,
                            LineClearCount: 3, PostSpinHoleCount: 0)
                        : null;
                if (request.Objective != SearchObjective.ExhaustiveInScope &&
                    request.TopKOptions.EnableLayerBoundaryTopKCertification &&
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

                if (request.Objective == SearchObjective.CertifiedBest &&
                    request.TopKOptions.EnableLayerBoundaryTopKCertification &&
                    frontierUpperBound is { } bestUpperBound &&
                    CanCertifyBest(aggregation, bestUpperBound))
                {
                    return BuildResult(
                        SearchCompleteness.CertifiedBest,
                        "The best first move strictly outranks the optimistic later-layer frontier; lower ranks were not fully enumerated.",
                        aggregation);
                }

                var entireConfiguredScopeComplete = completed &&
                    totalPieceCount == request.SearchOptions.MaxTotalPieces;
                if (!entireConfiguredScopeComplete &&
                    request.Objective == SearchObjective.CertifiedBest &&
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
            FirstMoveAggregationResult? aggregation = null)
        {
            var currentPaths = CurrentPaths();
            aggregation ??= _aggregator.Aggregate(currentPaths);
            var continuation = _continuationRanker is null || currentPaths.Count == 0 ||
                               cancellationToken.IsCancellationRequested
                ? null
                : _continuationRanker.Rank(request, currentPaths, _continuationCache, cancellationToken);
            return new(
                completeness,
                aggregation,
                metrics,
                request.SearchOptions.MaxTotalPieces,
                currentTerrain,
                sameCurrent,
                pieceFlow,
                diagnostic,
                frontierUpperBound,
                objective: request.Objective)
            {
                Immediate = ImmediateTSpinDiagnosticProjection.Create(immediateEvaluation, immediateSourceActions,
                    currentPaths, aggregation.TakeTop(5), immediateComplete),
                TwoPiece = TwoPieceExactDiagnostics.Create(twoPiece),
                VerifiedTerminalPaths = currentPaths,
                ContinuationRanking = continuation,
            };
        }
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
        return LineClearFirstParityRankComparer.Instance.Compare(fifth, frontierUpperBound) < 0;
    }

    private static bool CanCertifyBest(
        FirstMoveAggregationResult aggregation,
        ParityRank frontierUpperBound)
    {
        if (aggregation.RankedFirstMoves.Count == 0)
        {
            return false;
        }

        var best = aggregation.RankedFirstMoves[0].Rank;
        if (!best.IsQualityConfirmed || best.Quality != TerrainQuality.Balanced)
        {
            return false;
        }

        return LineClearFirstParityRankComparer.Instance.Compare(
            best,
            frontierUpperBound) < 0;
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
                candidate.Rank.Quality != TerrainQuality.Balanced ||
                candidate.Rank.PostSpinHoleCount != 0 ||
                candidate.Rank.LineClearCount != 3 || candidate.Rank.IsMini))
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
