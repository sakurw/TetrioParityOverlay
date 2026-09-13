using System.Collections.ObjectModel;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

public enum SearchCompleteness
{
    NoReachableTargetT,
    CompleteAutoScope,
    CertifiedBest,
    CertifiedTopK,
    CertifiedParityMax5,
    UnknownCurrentPiece,
    UnknownHold,
    UnknownQueueSuffix,
    UnsupportedMovementRules,
    UnsupportedSpinRules,
    NodeLimitReached,
    TimeLimitReached,
    MemoryLimitReached,
    CancelledByNewerContext,
}

public sealed record SearchLayerMetrics(
    int TotalPieceCount,
    long PieceFlowPlans,
    long GeneratedGoals,
    long? GoalsPrunedByBounds,
    long LineFillStates,
    long RoofStates,
    long StructuralCandidates,
    long OrderedCandidates,
    long ReachableTerminalTs,
    long ExactParityCandidates,
    long DistinctFirstMoves,
    long TranspositionHits,
    long? PeakFrontier,
    long AllocatedBytes,
    TimeSpan Elapsed,
    bool Completed)
{
    public SafePruningMetrics Pruning { get; init; } = new();
}

public sealed record TopKSearchOptions(
    int ResultLimit = TSpinSearchOptions.RequiredResultLimit,
    bool AllowParityMaxTieSubsetStop = true,
    bool EnableLayerBoundaryTopKCertification = true)
{
    public TopKSearchOptions Validate()
    {
        if (ResultLimit != TSpinSearchOptions.RequiredResultLimit)
        {
            throw new ArgumentOutOfRangeException(
                nameof(ResultLimit),
                ResultLimit,
                "Phase 7 certifies exactly five distinct first moves.");
        }

        return this;
    }
}

public sealed record GoalDirectedSearchRequest
{
    public GoalDirectedSearchRequest(
        SearchBoard initialBoard,
        PieceFlowInput pieceFlow,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        TSpinSearchOptions? searchOptions = null,
        TopKSearchOptions? topKOptions = null,
        SearchBudget? structuralBudget = null,
        int? knownEventAxisColumn = null,
        TimeSpan? timeLimit = null,
        SearchObjective objective = SearchObjective.CandidateDiscovery)
    {
        InitialBoard = initialBoard;
        PieceFlow = pieceFlow ?? throw new ArgumentNullException(nameof(pieceFlow));
        MovementRules = movementRules ?? throw new ArgumentNullException(nameof(movementRules));
        SpinRules = spinRules ?? throw new ArgumentNullException(nameof(spinRules));
        SearchOptions = (searchOptions ?? new TSpinSearchOptions()).Validate();
        TopKOptions = (topKOptions ?? new TopKSearchOptions()).Validate();
        StructuralBudget = (structuralBudget ?? new SearchBudget()).Validate();
        if (SearchOptions.ResultLimit != TopKOptions.ResultLimit)
        {
            throw new ArgumentException("Search and Top-K result limits must match.", nameof(topKOptions));
        }

        if (knownEventAxisColumn is < 0 or >= SearchBitboard.Width)
        {
            throw new ArgumentOutOfRangeException(nameof(knownEventAxisColumn));
        }

        if (timeLimit is { } limit && limit <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(timeLimit));
        }

        KnownEventAxisColumn = knownEventAxisColumn;
        TimeLimit = timeLimit;
        if (!Enum.IsDefined(objective)) throw new ArgumentOutOfRangeException(nameof(objective));
        Objective = objective;
    }

    public SearchBoard InitialBoard { get; }

    public PieceFlowInput PieceFlow { get; }

    public MovementRuleProfile MovementRules { get; }

    public SpinRuleProfile SpinRules { get; }

    public TSpinSearchOptions SearchOptions { get; }

    public TopKSearchOptions TopKOptions { get; }

    public SearchBudget StructuralBudget { get; }

    /// <summary>
    /// Independently known event axis. Null deliberately does not fall back to
    /// the post-board deepest-column selector.
    /// </summary>
    public int? KnownEventAxisColumn { get; }

    public TimeSpan? TimeLimit { get; }

    public SearchObjective Objective { get; }
}

public sealed class SearchLayerExploration
{
    private readonly IReadOnlyList<RankedTerminalPath> _paths;

    public SearchLayerExploration(
        IEnumerable<RankedTerminalPath> paths,
        SearchLayerMetrics metrics,
        SearchCompleteness? stopReason = null,
        string? diagnostic = null)
    {
        ArgumentNullException.ThrowIfNull(paths);
        _paths = new ReadOnlyCollection<RankedTerminalPath>(paths.ToArray());
        Metrics = metrics ?? throw new ArgumentNullException(nameof(metrics));
        if (metrics.Completed && stopReason is not null)
        {
            throw new ArgumentException("A completed layer cannot have a stop reason.", nameof(stopReason));
        }

        Paths = _paths;
        StopReason = stopReason;
        Diagnostic = diagnostic;
    }

    public IReadOnlyList<RankedTerminalPath> Paths { get; }

    public SearchLayerMetrics Metrics { get; }

    public SearchCompleteness? StopReason { get; }

    public string? Diagnostic { get; }

    public bool IsComplete => Metrics.Completed && StopReason is null;
}

/// <summary>
/// Mutable request-scoped ledger shared by every iterative-deepening layer.
/// Each structural invocation receives only the remaining global allowance.
/// </summary>
public sealed class SearchBudgetLedger
{
    public SearchBudgetLedger(SearchBudget limits)
    {
        Limits = (limits ?? throw new ArgumentNullException(nameof(limits))).Validate();
    }

    public SearchBudget Limits { get; }

    public long UsedStructuralStates { get; private set; }

    public long UsedStructuralResults { get; private set; }

    public bool TryCreateRemainingBudget(out SearchBudget remaining)
    {
        var states = Limits.MaxVisitedStates - UsedStructuralStates;
        var results = Limits.MaxResults - UsedStructuralResults;
        if (states <= 0 || results <= 0)
        {
            remaining = Limits;
            return false;
        }

        remaining = Limits with
        {
            MaxVisitedStates = states,
            MaxResults = (int)Math.Min(int.MaxValue, results),
        };
        return true;
    }

    public void Consume(StructuralSearchResult result)
    {
        ArgumentNullException.ThrowIfNull(result);
        UsedStructuralStates = SaturatingAdd(
            UsedStructuralStates,
            SaturatingAdd(
                result.Diagnostics.LineFillStates,
                result.Diagnostics.ScaffoldStates));
        UsedStructuralResults = SaturatingAdd(
            UsedStructuralResults,
            result.Constructions.Count);
    }

    internal void ConsumeExactMovement(long workItems, long results)
    {
        if (workItems < 0 || results < 0) throw new ArgumentOutOfRangeException(nameof(workItems));
        UsedStructuralStates = SaturatingAdd(UsedStructuralStates, workItems);
        UsedStructuralResults = SaturatingAdd(UsedStructuralResults, results);
    }

    private static long SaturatingAdd(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;
}

public sealed class GoalDirectedTSpinSearchResult
{
    private readonly IReadOnlyList<RankedFirstMove> _allFirstMoves;
    private readonly IReadOnlyList<RankedFirstMove> _topCandidates;
    private readonly IReadOnlyList<SearchLayerMetrics> _layerMetrics;
    private Evaluation.TSpinContinuationRankingResult? _continuationRanking;
    private IReadOnlyList<RankedFirstMove>? _recommendationCandidates;

    public GoalDirectedTSpinSearchResult(
        SearchCompleteness completeness,
        FirstMoveAggregationResult aggregation,
        IEnumerable<SearchLayerMetrics> layerMetrics,
        int maxTotalPieces,
        DirectTerrainAssessment currentTerrain,
        Evaluation.SameCurrentTSpinSearchResult sameCurrentSearch,
        PieceFlowAnalysis? pieceFlowAnalysis,
        string? diagnostic = null,
        ParityRank? frontierUpperBound = null,
        SearchCoverageStatus? coverageStatus = null,
        SearchObjective objective = SearchObjective.CertifiedBest)
    {
        ArgumentNullException.ThrowIfNull(aggregation);
        ArgumentNullException.ThrowIfNull(layerMetrics);
        if (maxTotalPieces is < 1 or > 7)
        {
            throw new ArgumentOutOfRangeException(nameof(maxTotalPieces));
        }

        Completeness = completeness;
        _allFirstMoves = new ReadOnlyCollection<RankedFirstMove>(
            aggregation.RankedFirstMoves.ToArray());
        _topCandidates = new ReadOnlyCollection<RankedFirstMove>(
            aggregation.RankedFirstMoves
                .Take(TSpinSearchOptions.RequiredResultLimit)
                .ToArray());
        _layerMetrics = new ReadOnlyCollection<SearchLayerMetrics>(
            layerMetrics.OrderBy(static metrics => metrics.TotalPieceCount).ToArray());
        MaxTotalPieces = maxTotalPieces;
        CurrentTerrain = currentTerrain ?? throw new ArgumentNullException(nameof(currentTerrain));
        SameCurrentSearch = sameCurrentSearch ?? throw new ArgumentNullException(nameof(sameCurrentSearch));
        PieceFlowAnalysis = pieceFlowAnalysis;
        Diagnostic = diagnostic;
        FrontierUpperBound = frontierUpperBound;
        CoverageStatus = coverageStatus ?? SearchCoverageMapping.FromLegacy(completeness);
        Objective = objective;
    }

    public SearchCompleteness Completeness { get; }

    public SearchCoverageStatus CoverageStatus { get; }

    public SearchObjective Objective { get; }

    public SearchCompleteness StopReason => Completeness;

    public IReadOnlyList<RankedFirstMove> AllFirstMoves => _allFirstMoves;

    /// <summary>At most five distinct first moves under the sole CLEAR ranking.</summary>
    public IReadOnlyList<RankedFirstMove> TopCandidates => _topCandidates;

    /// <summary>
    /// User-facing recommendation order. When depth-1 continuation evidence is
    /// attached, any first move with a verified follow-up T-spin precedes moves
    /// without one. TopCandidates remains the unchanged CLEAR-ranked evidence.
    /// </summary>
    public IReadOnlyList<RankedFirstMove> RecommendationCandidates =>
        _recommendationCandidates ?? _topCandidates;

    /// <summary>
    /// Exact post-search depth-1 evidence. This is deliberately independent of
    /// ParityRank and cannot alter root search completeness or certification.
    /// </summary>
    public Evaluation.TSpinContinuationRankingResult? ContinuationRanking
    {
        get => _continuationRanking;
        init
        {
            _continuationRanking = value;
            _recommendationCandidates = value is null
                ? null
                : new ReadOnlyCollection<RankedFirstMove>(value.RankedFirstMoves
                    .Take(TSpinSearchOptions.RequiredResultLimit)
                    .Select(static item => new RankedFirstMove(
                        item.Key,
                        item.BestPath,
                        item.TotalPathCount,
                        item.TerminalCandidateCount))
                    .ToArray());
        }
    }

    /// <summary>
    /// Returns the same root-search evidence with independently computed
    /// continuation ranking attached. Canonical CLEAR ordering, coverage,
    /// certification, diagnostics, and retained terminal evidence are copied
    /// unchanged.
    /// </summary>
    public GoalDirectedTSpinSearchResult WithContinuationRanking(
        Evaluation.TSpinContinuationRankingResult continuationRanking)
    {
        ArgumentNullException.ThrowIfNull(continuationRanking);
        return new GoalDirectedTSpinSearchResult(
            Completeness,
            new FirstMoveAggregationResult(_allFirstMoves),
            _layerMetrics,
            MaxTotalPieces,
            CurrentTerrain,
            SameCurrentSearch,
            PieceFlowAnalysis,
            Diagnostic,
            FrontierUpperBound,
            CoverageStatus,
            Objective)
        {
            Immediate = Immediate,
            TwoPiece = TwoPiece,
            VerifiedTerminalPaths = VerifiedTerminalPaths,
            ContinuationRanking = continuationRanking,
        };
    }

    /// <summary>
    /// Retained verified terminal paths that produced this publication. This is
    /// observation-only evidence for post-search evaluators; mutating ranking or
    /// certification still belongs to the primary search.
    /// </summary>
    public IReadOnlyCollection<RankedTerminalPath> VerifiedTerminalPaths { get; init; } = [];

    public IReadOnlyList<SearchLayerMetrics> LayerMetrics => _layerMetrics;

    public int MaxTotalPieces { get; }

    public DirectTerrainAssessment CurrentTerrain { get; }

    public Evaluation.SameCurrentTSpinSearchResult SameCurrentSearch { get; }

    public ImmediateTSpinDiagnostics Immediate { get; init; } = ImmediateTSpinDiagnostics.NotStarted;
    public TwoPieceExactDiagnostics? TwoPiece { get; init; }

    public int SameCurrentTSpinCount => SameCurrentSearch.Candidates.Count;

    public PieceFlowAnalysis? PieceFlowAnalysis { get; }

    public string? Diagnostic { get; }

    /// <summary>
    /// Optimistic semantic rank for every unsearched later layer at the last
    /// completed boundary. Null means that no admissible open frontier exists.
    /// </summary>
    public ParityRank? FrontierUpperBound { get; }

    public int DistinctFirstMoveCount => _allFirstMoves.Count;

    /// <summary>
    /// Counts represented gameplay paths after duplicate search-goal keys were
    /// removed. EquivalentPathCount and distinct final-rotation routes are included.
    /// </summary>
    public long TotalTerminalPathCount => _allFirstMoves.Aggregate(
        0L,
        static (sum, item) => SaturatingAdd(sum, item.TotalPathCount));

    public long GeneratedGoalCount => _layerMetrics.Aggregate(
        0L,
        static (sum, item) => SaturatingAdd(sum, item.GeneratedGoals));

    public bool TieSetFullyEnumerated => Completeness == SearchCompleteness.CompleteAutoScope;

    /// <summary>
    /// True only when the first ranked move is globally optimal inside the
    /// configured automatic-search scope.
    /// </summary>
    public bool IsBestCertified =>
        _topCandidates.Count > 0 &&
        Completeness is
            SearchCompleteness.CompleteAutoScope or
            SearchCompleteness.CertifiedBest or
            SearchCompleteness.CertifiedTopK or
            SearchCompleteness.CertifiedParityMax5;

    /// <summary>
    /// True when the returned set of up to five moves is final inside the
    /// configured scope. CertifiedBest deliberately does not satisfy this.
    /// </summary>
    public bool IsTopFiveCertified =>
        _topCandidates.Count > 0 &&
        Completeness is
            SearchCompleteness.CompleteAutoScope or
            SearchCompleteness.CertifiedTopK;

    public bool IsProvisional => Completeness is
        SearchCompleteness.UnknownCurrentPiece or
        SearchCompleteness.UnknownHold or
        SearchCompleteness.UnknownQueueSuffix or
        SearchCompleteness.UnsupportedMovementRules or
        SearchCompleteness.UnsupportedSpinRules or
        SearchCompleteness.NodeLimitReached or
        SearchCompleteness.TimeLimitReached or
        SearchCompleteness.MemoryLimitReached or
        SearchCompleteness.CancelledByNewerContext;

    /// <summary>
    /// An admissible bound is exposed only after an exact, completely searched
    /// layer with at least one deeper configured layer.
    /// </summary>
    public bool HasAdmissibleTopKFrontierBound => FrontierUpperBound is not null;

    private static long SaturatingAdd(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;
}

public interface IGoalDirectedSearchLayerExplorer
{
    SearchLayerExploration Explore(
        GoalDirectedSearchRequest request,
        int totalPieceCount,
        IReadOnlyList<PieceFlowPlan> plans,
        ISet<string> evaluatedGameplayPathKeys,
        SearchBudgetLedger budgetLedger,
        CancellationToken cancellationToken = default);
}
