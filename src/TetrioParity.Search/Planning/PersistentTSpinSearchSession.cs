using System.Diagnostics;
using System.Runtime.InteropServices;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Single-worker, resumable exact discovery. A time quantum yields live cursors;
/// only a context cancellation, natural exact-scope completion, or enabled ceiling ends their lifetime.
/// </summary>
public sealed partial class PersistentTSpinSearchSession : IPersistentTSpinSearchSession
{
    private readonly HashSet<string> _evaluated = new(StringComparer.Ordinal);
    private readonly Queue<SearchSliceMetrics> _recent = new();
    private readonly SearchReachabilityCache _reachability;
    private readonly PlacementCatalogCache _catalogCache;
    private readonly DirectTerrainAssessment _terrain;
    private GoalDirectedDiscoveryWork? _work;
    private PatternCandidateWork? _patterns;
    private TwoPieceExactLayer? _twoPiece;
    private OrderedPrefixKernelSearch? _prefixKernel;
    private BeamStackCandidateWork? _beamStack;
    private readonly PositiveFrontierDag _positiveFrontiers;
    private IReadOnlyList<PositiveFrontierSeed> _pendingFrontiers = [];
    private long TotalStates => (_work?.StructuralStates ?? 0) + (_patterns?.States ?? 0) + (_heuristics?.States ?? 0) +
        (_twoPiece?.States ?? 0) + (_prefixKernel?.States ?? 0) + (_beamStack?.States ?? 0);
    private long TotalExplorationWork => SaturatingAdd(TotalStates, TotalOrderedVerifications);
    private long TotalStructuralResults => (_work?.StructuralResults ?? 0) + (_patterns?.MatchedEmbeddings ?? 0) +
        (_heuristics?.StructuralResults ?? 0) + (_twoPiece?.EmittedCandidates ?? 0) +
        (_prefixKernel?.StructuralResults ?? 0) + (_beamStack?.StructuralResults ?? 0);
    private PieceFlowAnalysis? _flow;
    private SameCurrentTSpinSearchResult _sameCurrent = SameCurrentTSpinAnalyzer.Empty();
    private SameCurrentTSpinSearchResult? _immediateEvaluation;
    private IReadOnlyList<PieceFlowHoldAction> _immediateActions = [];
    private SearchLayerMetrics? _immediateMetrics;
    private SearchCompleteness _completeness = SearchCompleteness.TimeLimitReached;
    private SearchCoverageStatus? _terminalCoverage;
    private string? _diagnostic;
    private string? _publishedSignature;
    private bool _initialized, _disposed;
    private long _sliceCount, _allocated, _peakMemory;
    private TimeSpan _activeElapsed, _budgetCpu;
    private bool _cpuAvailable = true;
    private DynamicDepthExpansionOptions? _depthExpansion;
    private ClearRankStagnationTracker? _depthStagnation;
    private int _depthExpansionActivations;
    private long _depthActivatedAtWork;
    private readonly ContinuationPatternCache? _continuationCache;
    private readonly TSpinContinuationRanker? _continuationRanker;

    public PersistentTSpinSearchSession(
        GoalDirectedSearchRequest request,
        PersistentSearchOptions? options = null,
        ContinuationPatternCache? continuationCache = null)
        : this(request, options ?? PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview),
            null, null, continuationCache) { }

    internal PersistentTSpinSearchSession(GoalDirectedSearchRequest request, PersistentSearchOptions options,
        SearchReachabilityCache? sharedReachability, PlacementCatalogCache? sharedCatalog = null,
        ContinuationPatternCache? continuationCache = null)
    {
        Request = request ?? throw new ArgumentNullException(nameof(request));
        Options = options.Validate();
        if (request.Objective != SearchObjective.CandidateDiscovery)
            throw new ArgumentException("Use the exact one-shot facade for proof objectives.", nameof(request));
        Key = SearchSessionKey.Create(request, Options.ConstructionPolicy);
        _reachability = sharedReachability ?? new SearchReachabilityCache(Options.ReachabilityCacheBytes);
        _catalogCache = sharedCatalog ?? new PlacementCatalogCache(Options.ReachabilityCacheBytes);
        _terrain = new DirectTerrainEvaluator().Evaluate(request.InitialBoard.ToBoardSnapshot());
        _continuationCache = continuationCache;
        _continuationRanker = continuationCache is null ? null : new TSpinContinuationRanker();
        VerifiedPlans = new VerifiedPlanTrie(request, Options.ConstructionPolicy);
        _positiveFrontiers = new(request, Options.ConstructionPolicy, Options.PositiveFrontierCapacity);
    }

    public GoalDirectedSearchRequest Request { get; }
    public PersistentSearchOptions Options { get; }
    public SearchSessionKey Key { get; }
    public VerifiedPlanTrie VerifiedPlans { get; }
    internal PositiveFrontierDag PositiveFrontiers => _positiveFrontiers;
    public CandidatePool CandidatePool { get; } = new();
    private bool MeetsMinimumLineClearCount(RankedTerminalPath path) =>
        path.Rank.LineClearCount >= Request.SearchOptions.MinimumLineClearCount;
    public bool CanContinue => !_disposed && _terminalCoverage is null;
    public long EstimatedResidentBytes => 8192 + (_work?.EstimatedMemoryBytes ?? 0) +
        (_work is null ? _catalogCache.EstimatedRetainedBytes : 0) +
        _reachability.EstimatedRetainedBytes + CandidatePool.Count * 65536L +
        _evaluated.Sum(key => 80L + key.Length * 2L) + _recent.Count * 256L +
        VerifiedPlans.EstimatedMemoryBytes + _pendingSuffixes.Count * 65536L + (_patterns?.EstimatedMemoryBytes ?? 0) +
        (_heuristics?.EstimatedMemoryBytes ?? 0) + (_twoPiece?.EstimatedMemoryBytes ?? 0) +
        (_prefixKernel?.EstimatedMemoryBytes ?? 0) + (_beamStack?.EstimatedMemoryBytes ?? 0) + _generatorSchedule.Count * 256L +
        _positiveFrontiers.EstimatedMemoryBytes + _pendingFrontiers.Sum(seed => seed.EstimatedMemoryBytes);

    public PersistentSearchSnapshot Advance(SearchSliceBudget budget, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        budget.Validate();
        if (!CanContinue) return Snapshot(cancellationToken);
        var started = Stopwatch.GetTimestamp();
        var startCpu = ThreadCpuClock.Read();
        var startAllocation = GC.GetAllocatedBytesForCurrentThread();
        var startStates = TotalStates;
        var startExplorationWork = TotalExplorationWork;
        var startResults = TotalStructuralResults;
        var startOrdered = TotalOrderedVerifications;
        var startPaths = _evaluated.Count;
        var startFirst = CandidatePool.Aggregate().DistinctFirstMoveCount;
        var previousBest = CandidatePool.Paths.FirstOrDefault()?.Rank;
        var hits = _reachability.Hits;
        var misses = _reachability.Misses;
        var evictions = _reachability.Evictions;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            CheckCeilings();
            if (CanContinue && !_initialized) Initialize(cancellationToken);
            _work?.SetResearchElapsed(_activeElapsed);
            TryActivateDepthWhenCurrentScopeExhausted();
            CheckCeilings();
            if (CanContinue) AdvanceReusedSuffixes(budget, started, startOrdered, cancellationToken);
            if (CanContinue) AdvanceDiscoveryGenerators(budget, started, startStates, startResults, startOrdered, cancellationToken);
            if (CanContinue && _work?.IsComplete == true && (_twoPiece is null || _twoPiece.IsComplete) &&
                (_patterns is null || _patterns.IsComplete) &&
                (_prefixKernel is null || _prefixKernel.IsExhausted) &&
                (_beamStack is null || _beamStack.IsExhausted) &&
                _pendingSuffixes.Count == 0) FinishKnownScope();
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            _terminalCoverage = SearchCoverageStatus.Cancelled;
            _completeness = SearchCompleteness.CancelledByNewerContext;
            _diagnostic = "Context work was cancelled; no stale publication is authorized.";
        }
        finally
        {
            var elapsed = Stopwatch.GetElapsedTime(started);
            var endCpu = ThreadCpuClock.Read();
            TimeSpan? cpu = startCpu is { } before && endCpu is { } after ? after - before : null;
            _cpuAvailable &= cpu is not null;
            _activeElapsed += elapsed;
            // On unsupported platforms only active elapsed is available, explicitly labelled in metrics.
            _budgetCpu += cpu ?? elapsed;
            var allocated = Math.Max(0, GC.GetAllocatedBytesForCurrentThread() - startAllocation);
            _allocated += allocated;
            _sliceCount++;
            _peakMemory = Math.Max(_peakMemory, EstimatedResidentBytes);
            var best = CandidatePool.Paths.FirstOrDefault()?.Rank;
            ObserveDepthStagnation(Math.Max(0, TotalExplorationWork - startExplorationWork));
            _recent.Enqueue(new SearchSliceMetrics(_sliceCount, elapsed, cpu,
                TotalStates - startStates,
                (int)Math.Min(int.MaxValue, TotalStructuralResults - startResults),
                TotalOrderedVerifications - startOrdered,
                _evaluated.Count - startPaths,
                Math.Max(0, CandidatePool.Aggregate().DistinctFirstMoveCount - startFirst),
                best is { } next && (previousBest is not { } previous ||
                    LineClearFirstParityRankComparer.Instance.Compare(next, previous) < 0) ? 1 : 0,
                allocated, EstimatedResidentBytes, _reachability.Hits - hits,
                _reachability.Misses - misses, _reachability.Evictions - evictions));
            while (_recent.Count > 64) _recent.Dequeue();
            _peakMemory = Math.Max(_peakMemory, EstimatedResidentBytes);
            CheckCeilings();
        }
        return Snapshot(cancellationToken);
    }

    private void Initialize(CancellationToken token)
    {
        var started = Stopwatch.GetTimestamp();
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        if (!Request.MovementRules.IsSupportedTetrioRecognitionProfile || !Request.SpinRules.IsSupported)
        {
            _terminalCoverage = SearchCoverageStatus.UnsupportedRules;
            _completeness = !Request.MovementRules.IsSupportedTetrioRecognitionProfile
                ? SearchCompleteness.UnsupportedMovementRules : SearchCompleteness.UnsupportedSpinRules;
            _initialized = true;
            return;
        }
        var actions = _immediateActions = ImmediateTSpinLayer.Actions(Request.PieceFlow);
        if (actions.Count > 0)
        {
            var immediateRequest = Request.PieceFlow.CurrentPiece == CellKind.T ? Request :
                new GoalDirectedSearchRequest(Request.InitialBoard, new PieceFlowInput(CellKind.T, []),
                    Request.MovementRules, Request.SpinRules, Request.SearchOptions, Request.TopKOptions,
                    Request.StructuralBudget, Request.KnownEventAxisColumn);
            var immediate = new SameCurrentTSpinAnalyzer().AnalyzeWithCache(immediateRequest,
                _terrain, _reachability, token);
            _immediateEvaluation = immediate;
            if (Request.PieceFlow.CurrentPiece == CellKind.T) _sameCurrent = immediate;
            foreach (var path in ImmediateTSpinLayer.Rank(Request, immediate, actions, token))
            {
                if (!MeetsMinimumLineClearCount(path)) continue;
                CandidatePool.Add(path);
                _evaluated.Add(path.GameplayPathKey);
                VerifiedPlans.Add(path);
            }
        }
        _flow = new PieceFlowAnalyzer().Analyze(Request.PieceFlow, Request.SearchOptions.MaxTotalPieces);
        _immediateMetrics = new SearchLayerMetrics(1, actions.Count, CandidatePool.Count, null, 0, 0, 0,
            CandidatePool.Count, CandidatePool.Count,
            CandidatePool.Paths.Count(path => path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine),
            CandidatePool.Aggregate().DistinctFirstMoveCount, 0, null,
            GC.GetAllocatedBytesForCurrentThread() - allocated, Stopwatch.GetElapsedTime(started),
            new PieceFlowAnalyzer().Analyze(Request.PieceFlow, 1).Status != PieceFlowAnalysisStatus.Incomplete);
        _initialized = true;
        if (_flow.Status == PieceFlowAnalysisStatus.NoReachableTargetT)
        {
            _terminalCoverage = SearchCoverageStatus.NoReachableTargetT;
            _completeness = SearchCompleteness.NoReachableTargetT;
        }
        else
        {
            PatternDatabaseLoadResult? load = null;
            if (Request.SearchOptions.MaxTotalPieces >= 2) _twoPiece = new TwoPieceExactLayer(Request, _reachability);
            if (Options.EnablePatternDatabase || Options.EnableOrderedPrefixKernel)
            {
                load = PatternDatabaseSource.Load(Options.PatternDatabasePath, Math.Max(1, Options.MaxEstimatedResidentBytes / 4));
                if (Options.EnablePatternDatabase)
                    _patterns = new PatternCandidateWork(Request, _flow, Options.ConstructionPolicy, load, _reachability);
                if (Options.EnableOrderedPrefixKernel)
                    _prefixKernel = new(Request, _flow, Options.ConstructionPolicy, load, _reachability,
                        Options.PrefixKernelOptions, ownsIndexMemory: _patterns is null);
            }
            _work = new GoalDirectedDiscoveryWork(Request, _flow, _reachability, VerifiedPlans.Add, _catalogCache,
                Options.EnableMitm, Options.MaxEstimatedResidentBytes / 4, Options.ConstructionPolicy, Options.ParkingOptions,
                minimumTotalPieces: 3, patternIndex: load?.Index, research: Options.Research,
                initialActiveDepth: InitialDiscoveryDepth(), schedulingMode: Options.SchedulingMode,
                enableLearningDiagnostics: Options.EnableLearningDiagnostics,
                learningPruning: Options.LearningPruning);
            InitializeDepthExpansion();
            if (Options.EnableHeuristicPortfolio)
                _heuristics = new HeuristicPortfolioWork(Request, _flow, Options.HeuristicOptions ?? new(),
                    _reachability, _catalogCache, patternIndex: load?.Index);
            if (Options.EnableBeamStack)
            {
                _beamStack = new(Request, _flow, _reachability, Options.BeamOptions,
                    recordPrefix: _positiveFrontiers.Record, positiveSeeds: _pendingFrontiers);
                _reuse = _reuse with { ReusedPositiveFrontiers = _reuse.ReusedPositiveFrontiers + _beamStack.Metrics.ImportedFrontiers,
                    ReusedStructuralStates = _reuse.ReusedStructuralStates + _beamStack.Metrics.ImportedFrontiers,
                    ReusedPrefixLocks = _reuse.ReusedPrefixLocks + _beamStack.Metrics.ImportedPrefixLocks };
                _pendingFrontiers = [];
            }
        }
    }

    private int InitialDiscoveryDepth()
    {
        var settings = EffectiveDepthExpansion();
        return settings?.InitialDepth ?? 7;
    }

    private DynamicDepthExpansionOptions? EffectiveDepthExpansion()
    {
        var settings = Options.Research is null ? Options.DynamicDepthExpansion : null;
        return settings is not null && Request.SearchOptions.MaxTotalPieces >= settings.FinalDepth
            ? settings
            : null;
    }

    private void InitializeDepthExpansion()
    {
        _depthExpansion = EffectiveDepthExpansion();
        if (_depthExpansion is null) return;
        _depthStagnation = new ClearRankStagnationTracker(_depthExpansion.StagnantWorkThreshold);
        _depthStagnation.Initialize(CurrentSemanticTopRanks());
    }

    private void ObserveDepthStagnation(long workDelta)
    {
        if (_depthExpansion is null || _depthStagnation is null || _work is null ||
            _work.ActiveDepth >= _depthExpansion.FinalDepth) return;
        if (_depthStagnation.Observe(CurrentSemanticTopRanks(), workDelta)) ActivateFinalDepth();
    }

    private void TryActivateDepthWhenCurrentScopeExhausted()
    {
        if (_depthExpansion is null || _work is null || _work.ActiveDepth >= _depthExpansion.FinalDepth ||
            _work.HasEligibleWork) return;
        ActivateFinalDepth();
    }

    private void ActivateFinalDepth()
    {
        if (_depthExpansion is null || _work?.ActivateDepth(_depthExpansion.FinalDepth) != true) return;
        _depthExpansionActivations++;
        _depthActivatedAtWork = TotalExplorationWork;
    }

    private ParityRank[] CurrentSemanticTopRanks() => CandidatePool.Aggregate().TakeTop(5)
        .Select(candidate => candidate.Rank).ToArray();

    private DynamicDepthExpansionMetrics ProjectDepthExpansionMetrics() => _depthExpansion is null
        ? new()
        : new(true, _depthExpansion.InitialDepth, _work?.ActiveDepth ?? _depthExpansion.InitialDepth,
            _depthExpansion.FinalDepth, _depthExpansion.StagnantWorkThreshold,
            _depthStagnation?.WorkSinceImprovement ?? 0, _depthExpansionActivations, _depthActivatedAtWork);

    private static long SaturatingAdd(long left, long right) =>
        right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;

    private void FinishKnownScope()
    {
        if (_flow!.Status == PieceFlowAnalysisStatus.Complete && Options.ConstructionPolicy == ConstructionPolicy.HeuristicTwoParking)
        {
            Limit(SearchCompleteness.NodeLimitReached, "All scheduled work ended, but the two-parking beam did not certify exhaustive coverage.");
        }
        else if (_flow!.Status == PieceFlowAnalysisStatus.Complete)
        {
            _terminalCoverage = SearchCoverageStatus.CompleteInScope;
            _completeness = SearchCompleteness.CompleteAutoScope;
            _diagnostic = "All exact work in the declared construction scope was exhausted.";
        }
        else
        {
            _terminalCoverage = SearchCoverageStatus.UnknownPieceFlow;
            _completeness = _flow.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownCurrentPiece)
                ? SearchCompleteness.UnknownCurrentPiece
                : _flow.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownHold)
                    ? SearchCompleteness.UnknownHold : SearchCompleteness.UnknownQueueSuffix;
            _diagnostic = "All known piece-flow work was exhausted; unknown pieces were not invented.";
        }
    }

    private void CheckCeilings()
    {
        if (!CanContinue) return;
        if (EstimatedResidentBytes >= Options.MaxEstimatedResidentBytes)
            Limit(SearchCompleteness.MemoryLimitReached, "Estimated retained payload reached the configured memory ceiling.");
        else if (!Options.HasUnlimitedCumulativeWork && _budgetCpu >= Options.CumulativeCpuLimit)
            Limit(SearchCompleteness.TimeLimitReached, "The cumulative CPU allowance was reached.");
        else if (!Options.HasUnlimitedCumulativeWork && (TotalStates >= Options.CumulativeStateLimit ||
                 TotalOrderedVerifications >= Options.CumulativeOrderedLimit))
            Limit(SearchCompleteness.NodeLimitReached, "The cumulative structural/ordered allowance was reached.");
    }

    private void Limit(SearchCompleteness reason, string diagnostic)
    {
        _completeness = reason;
        _terminalCoverage = SearchCoverageStatus.ResourceLimited;
        _diagnostic = diagnostic;
    }

    private PersistentSearchSnapshot Snapshot(CancellationToken cancellationToken = default)
    {
        var aggregation = CandidatePool.Aggregate();
        var top = aggregation.TakeTop(5);
        var coverage = _terminalCoverage ?? (top.Count >= 5 && top.All(candidate =>
            candidate.Rank.IsQualityConfirmed && candidate.Rank.Quality == TerrainQuality.Balanced &&
            candidate.Rank.PostSpinHoleCount == 0) ? SearchCoverageStatus.HighQualitySet :
            top.Count > 0 ? SearchCoverageStatus.BestFound : SearchCoverageStatus.Searching);
        var layers = (_immediateMetrics is null ? Array.Empty<SearchLayerMetrics>() : new[] { _immediateMetrics })
            .Concat(_twoPiece is null ? [] : new[] { TwoPieceExactDiagnostics.ProjectLayer(_twoPiece) })
            .Concat(_work?.LayerMetrics ?? []).ToArray();
        var immediate = ImmediateTSpinDiagnosticProjection.Create(_immediateEvaluation, _immediateActions,
            CandidatePool.Paths, top, _immediateMetrics?.Completed == true);
        var continuation = _continuationRanker is null || CandidatePool.Paths.Count == 0 ||
                           cancellationToken.IsCancellationRequested
            ? null
            : _continuationRanker.Rank(Request, CandidatePool.Paths, _continuationCache, cancellationToken);
        var result = new GoalDirectedTSpinSearchResult(_completeness, aggregation, layers,
            Request.SearchOptions.MaxTotalPieces, _terrain, _sameCurrent, _flow,
            _diagnostic ?? "Exact discovery continues from retained cursors; no best/Top-5 proof is claimed.",
            coverageStatus: coverage, objective: Request.Objective)
            {
                Immediate = immediate,
                TwoPiece = TwoPieceExactDiagnostics.Create(_twoPiece),
                VerifiedTerminalPaths = CandidatePool.Paths,
                ContinuationRanking = continuation,
            };
        // Progress-only counters do not trigger UI repaint. Coverage, visible routes/rank and depth state do.
        var signature = $"{coverage}|" + string.Join(';', result.RecommendationCandidates.Select(candidate =>
            $"{candidate.BestPath.GameplayPathKey}:{candidate.Rank}")) + "|" +
            string.Join(';', layers.Select(layer => $"{layer.TotalPieceCount}:{layer.Completed}"));
        var changed = !string.Equals(signature, _publishedSignature, StringComparison.Ordinal);
        _publishedSignature = signature;
        var metrics = new SearchSessionMetrics(_sliceCount, _activeElapsed, _cpuAvailable ? _budgetCpu : null,
            TotalStates, TotalStructuralResults, TotalOrderedVerifications,
            _allocated, EstimatedResidentBytes, _peakMemory, _reachability.Hits, _reachability.Misses,
            _reachability.Evictions, _evaluated.Count, Array.AsReadOnly(_recent.ToArray()),
            _work?.Scheduler.BucketMetrics ?? [])
        { Reuse = ProjectReuseMetrics(), Sharing = _work?.SharingMetrics ?? new(), Solvers = _work?.SolverMetrics ?? new(),
            Generators = (_work?.GeneratorMetrics ?? []).Concat(_patterns?.GeneratorMetrics ?? [])
                .Concat(_heuristics?.GeneratorMetrics ?? []).Concat(_prefixKernel?.GeneratorMetrics ?? [])
                .Concat(_beamStack?.GeneratorMetrics ?? []).ToArray(),
            Parking = _work?.ParkingMetrics ?? new(0, 0, 0, 0, 0, 0, false), Patterns = _patterns?.Metrics ?? new(),
            Heuristics = _heuristics?.Metrics, PrefixKernel = _prefixKernel?.Metrics ?? new(),
            BeamStack = _beamStack?.Metrics ?? new(), GeneratorSchedule = GeneratorScheduleMetrics,
            GoalQueues = _work?.QueueMetrics ?? [], PortfolioQueues = _heuristics?.QueueMetrics ?? [],
            VerifiedDag = VerifiedPlans.Metrics, PositiveDag = _positiveFrontiers.Metrics,
            Candidates = CandidatePool.GetMetrics(), Cursors = _work?.CursorMetrics ?? new(), Immediate = immediate,
            TwoPiece = TwoPieceExactDiagnostics.Create(_twoPiece), Pruning = _work?.PruningMetrics ?? new(),
            Research = _work?.ResearchMetrics ?? new(), DepthExpansion = ProjectDepthExpansionMetrics(),
            LearningSamples = _work?.LearningSamples ?? [], LearningPruning = _work?.LearningPruningMetrics ?? new() };
        return new(result, metrics, changed, CanContinue);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _work?.Dispose();
        _patterns?.Dispose();
        _heuristics?.Dispose();
        _prefixKernel?.Dispose();
        _beamStack?.Dispose();
        _positiveFrontiers.Dispose();
        _pendingFrontiers = [];
        _twoPiece = null;
    }
}

internal static class ThreadCpuClock
{
    internal static TimeSpan? Read()
    {
        if (!OperatingSystem.IsWindows()) return null;
        return GetThreadTimes(GetCurrentThread(), out _, out _, out var kernel, out var user)
            ? TimeSpan.FromTicks(kernel + user) : null;
    }

    [DllImport("kernel32.dll")] private static extern IntPtr GetCurrentThread();
    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetThreadTimes(IntPtr thread, out long creation, out long exit,
        out long kernel, out long user);
}
