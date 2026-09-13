using System.Diagnostics;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

public sealed record DiscoveryWorkSlice(
    IReadOnlyList<RankedTerminalPath> NewPaths,
    long StructuralStates,
    int StructuralResults,
    long OrderedVerifications,
    TimeSpan Elapsed,
    bool IsComplete);

/// <summary>
/// A persistent portfolio of exact depth/clear work lanes. This owns live cursors;
/// exhausting a lane's quantum does not exhaust that lane or the whole search.
/// CandidateDiscovery uses this engine; strict legacy proof modes retain their facade.
/// </summary>
public sealed class GoalDirectedDiscoveryWork : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly PieceFlowAnalysis _flow;
    private readonly Dictionary<SearchBucketKey, Bucket> _buckets;
    private readonly OrderedConstructionVerifier _verifier = new();
    private readonly OrderedParityEvaluator _parity = new();
    private readonly SearchReachabilityCache _reachability;
    private readonly PlacementCatalogCache _catalogCache;
    private readonly bool _enableMitm;
    private readonly long _maxMitmHalfBytes;
    private readonly ConstructionPolicy _policy;
    private readonly ParkingSearchOptions? _parkingOptions;
    private readonly ParkingConstructionVerifier _parkingVerifier = new();
    private readonly StructuralSolverPlanner _solverPlanner = new();
    private readonly Action<RankedTerminalPath>? _pathVerified;
    private readonly TerminalTGoalGenerator _generator = new();
    private readonly CancellationTokenSource _contextStop = new();
    private readonly GoalWorkHintBuilder _hints;
    private readonly SearchResearchOptions? _research;
    private readonly SearchResearchCounters _researchCounters = new();
    private readonly bool _learningDiagnosticsEnabled;
    private readonly GoalLearningPruningOptions? _learningPruning;
    private readonly Dictionary<StructuralProblemKey, GoalLearningAccumulator> _learning = [];
    private long _learningPruningConsidered, _learningPruningPruned;
    private long _cursorsAtActivation;
    private readonly HashSet<FirstMoveKey> _knownFirstMoves = [];
    private SearchBucketKey? _activeBucket;
    private GoalWorkQueue _activeQueue;
    private long _remainingQuantum, _quantumStates;
    private int _quantumPaths, _quantumFirst;
    private bool _disposed;

    public GoalDirectedDiscoveryWork(GoalDirectedSearchRequest request, PieceFlowAnalysis flow)
        : this(request, flow, new SearchReachabilityCache(8L * 1024 * 1024)) { }

    internal GoalDirectedDiscoveryWork(GoalDirectedSearchRequest request, PieceFlowAnalysis flow,
        SearchReachabilityCache reachability, Action<RankedTerminalPath>? pathVerified = null,
        PlacementCatalogCache? catalogCache = null, bool enableMitm = true,
        long maxMitmHalfBytes = 16L * 1024 * 1024,
        ConstructionPolicy policy = ConstructionPolicy.StrictRelevant, ParkingSearchOptions? parkingOptions = null,
        int minimumTotalPieces = 2, PatternDatabaseIndex? patternIndex = null,
        SearchResearchOptions? research = null, int initialActiveDepth = 7,
        GoalWorkSchedulingMode schedulingMode = GoalWorkSchedulingMode.LegacyMultiQueue,
        bool enableLearningDiagnostics = false,
        GoalLearningPruningOptions? learningPruning = null)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        _flow = flow ?? throw new ArgumentNullException(nameof(flow));
        _reachability = reachability;
        _catalogCache = catalogCache ?? new PlacementCatalogCache(8L * 1024 * 1024);
        _enableMitm = enableMitm;
        _maxMitmHalfBytes = maxMitmHalfBytes;
        _policy = policy;
        _parkingOptions = parkingOptions;
        _pathVerified = pathVerified;
        _hints = new(request, patternIndex, policy);
        _research = research?.Validate();
        _learningDiagnosticsEnabled = enableLearningDiagnostics;
        _learningPruning = learningPruning?.Validate();
        var maxParking = policy switch { ConstructionPolicy.ExactOneParking => 1,
            ConstructionPolicy.HeuristicTwoParking => 2, _ => 0 };
        _buckets = flow.Plans.Where(plan => plan.TotalPieceCount >= minimumTotalPieces)
            .GroupBy(plan => plan.TotalPieceCount)
            .SelectMany(group => new[] { 3, 2, 1 }
                .Where(clear => clear >= request.SearchOptions.MinimumLineClearCount)
                .SelectMany(clear =>
                Enumerable.Range(0, Math.Min(maxParking, group.Key - 1) + 1).Select(parking => new Bucket(
                    new SearchBucketKey(group.Key, clear, GeneratorKind: ParkingGenerator(parking),
                        ConstructionPolicy: ParkingPolicy(parking)), group.ToArray(), parking))))
            .ToDictionary(bucket => bucket.Key);
        Scheduler = new GoalWorkScheduler(_buckets.Keys, research: research, initialActiveDepth: initialActiveDepth,
            schedulingMode: schedulingMode);
    }

    public SearchResearchMetrics ResearchMetrics => _researchCounters.Snapshot(
        Scheduler.ResearchDepthActivations, _cursorsAtActivation);

    public IReadOnlyList<GoalLearningSample> LearningSamples => _learning.Values
        .Select(sample => sample.ToSample())
        .OrderBy(sample => sample.Bucket.TotalPieceCount)
        .ThenByDescending(sample => sample.Bucket.TargetClearCount)
        .ThenBy(sample => sample.TerminalY)
        .ThenBy(sample => sample.TerminalX)
        .ThenBy(sample => sample.TerminalRotation)
        .ToArray();

    public GoalLearningPruningMetrics LearningPruningMetrics => _learningPruning is null
        ? new()
        : new(true, _learningPruning.Policy, _learningPruningConsidered, _learningPruningPruned);

    internal void SetResearchElapsed(TimeSpan elapsed)
    {
        if (_research is null) return;
        var before = Scheduler.ResearchDepthActivations;
        Scheduler.SetResearchElapsed(elapsed);
        if (Scheduler.ResearchDepthActivations > before)
            _cursorsAtActivation += _buckets.Values.Count(bucket => bucket.Cursor is not null);
    }

    public GoalWorkScheduler Scheduler { get; }
    internal int ActiveDepth => Scheduler.ActiveDepth;
    internal bool HasEligibleWork => Scheduler.HasEligibleWork;
    internal bool ActivateDepth(int depth) => Scheduler.ActivateDepth(depth);
    public IReadOnlyList<GoalWorkQueueMetrics> QueueMetrics => Scheduler.QueueMetrics;
    public bool IsComplete => _buckets.Values.All(bucket => bucket.Complete);
    public long StructuralStates => _buckets.Values.Sum(bucket => bucket.TotalStates);
    public long StructuralResults => _buckets.Values.Sum(bucket => bucket.StructuralResults);
    public long OrderedVerifications => _buckets.Values.Sum(bucket => bucket.OrderedVerifications);
    public long EstimatedMemoryBytes => 4096 + Scheduler.EstimatedMemoryBytes + _hints.EstimatedMemoryBytes +
        _knownFirstMoves.Count * 160L + _catalogCache.EstimatedRetainedBytes + _generator.GoalCacheEstimatedBytes + _buckets.Values.Sum(bucket =>
        1024L + bucket.Plans.Count * 512L + (bucket.Cursor?.EstimatedMemoryBytes ?? 0) +
        bucket.Pending.Sum(pending => 8192L + (pending.ParkingCursor?.EstimatedMemoryBytes ?? 0)));

    public ParkingMetrics ParkingMetrics => _buckets.Values.Select(bucket => bucket.Parking)
        .Aggregate(new ParkingMetrics(0, 0, 0, 0, 0, 0, false), AddParking);

    public SafePruningMetrics PruningMetrics => _buckets.Values.Aggregate(_generator.PruningMetrics,
        (sum, bucket) => sum + bucket.Pruning);

    public StructuralCursorReuseMetrics CursorMetrics => new(
        _buckets.Values.Sum(bucket => bucket.CursorsCreated),
        _buckets.Values.Sum(bucket => bucket.CursorResumeCalls),
        _buckets.Values.Sum(bucket => bucket.CursorsCompleted));

    public StructuralSharingMetrics SharingMetrics => new(_buckets.Values.Sum(bucket => bucket.Families),
        _buckets.Values.Sum(bucket => bucket.PlanSolvesAvoided),
        _buckets.Values.Sum(bucket => bucket.LineFillReuses + ((bucket.Cursor as GoalFamilySearchCursor)?.LineFillReuses ?? 0)),
        _catalogCache.Hits, _catalogCache.Misses, _catalogCache.Evictions, _catalogCache.EstimatedRetainedBytes);

    public StructuralSolverMetrics SolverMetrics => new(_buckets.Values.Sum(bucket => bucket.DfsFamilies),
        _buckets.Values.Sum(bucket => bucket.MitmFamilies),
        _buckets.Values.Sum(bucket => bucket.MitmLeft + ((bucket.Cursor as MitmGoalFamilySearchCursor)?.MitmMetrics.LeftHalfCount ?? 0)),
        _buckets.Values.Sum(bucket => bucket.MitmRight + ((bucket.Cursor as MitmGoalFamilySearchCursor)?.MitmMetrics.RightHalfCount ?? 0)),
        _buckets.Values.Sum(bucket => bucket.MitmJoins + ((bucket.Cursor as MitmGoalFamilySearchCursor)?.MitmMetrics.JoinAttempts ?? 0)),
        _buckets.Values.Sum(bucket => bucket.MitmAccepted + ((bucket.Cursor as MitmGoalFamilySearchCursor)?.MitmMetrics.AcceptedJoins ?? 0)));

    public IReadOnlyList<GeneratorExecutionMetrics> GeneratorMetrics => _buckets.Values.SelectMany(bucket =>
        bucket.Generators.Select(pair => new GeneratorExecutionMetrics(bucket.Key.TotalPieceCount,
            bucket.Key.TargetClearCount, pair.Key, pair.Value.Advances, pair.Value.States,
            pair.Value.Results, pair.Value.Ordered, pair.Value.NewPaths))).ToArray();

    public IReadOnlyList<int> VisitedDepths => _buckets.Values.Where(bucket => bucket.Visits > 0)
        .Select(bucket => bucket.Key.TotalPieceCount).Distinct().Order().ToArray();

    public IReadOnlyList<SearchLayerMetrics> LayerMetrics => _buckets.Values.Where(bucket => bucket.Visits > 0)
        .GroupBy(bucket => bucket.Key.TotalPieceCount)
        .OrderBy(group => group.Key).Select(group => new SearchLayerMetrics(group.Key,
            group.First().Plans.Count, group.Sum(bucket => bucket.Goals), null,
            group.Sum(bucket => bucket.LineStates), group.Sum(bucket => bucket.RoofStates),
            group.Sum(bucket => bucket.StructuralResults), group.Sum(bucket => bucket.OrderedCandidates),
            group.Sum(bucket => bucket.ReachableTs), group.Sum(bucket => bucket.ExactParity),
            group.SelectMany(bucket => bucket.FirstMoves).Distinct().LongCount(),
            group.Sum(bucket => bucket.TranspositionHits), null, group.Sum(bucket => bucket.Allocated),
            TimeSpan.FromTicks(group.Sum(bucket => bucket.Elapsed.Ticks)),
            _buckets.Values.Where(bucket => bucket.Key.TotalPieceCount == group.Key).All(bucket => bucket.Complete) &&
                _flow.Status == PieceFlowAnalysisStatus.Complete && _policy != ConstructionPolicy.HeuristicTwoParking)
            { Pruning = group.Aggregate(new SafePruningMetrics(), (sum, bucket) => sum + bucket.Pruning) }).ToArray();

    public DiscoveryWorkSlice Advance(SearchSliceBudget budget, CandidatePool pool,
        ISet<string> evaluatedGameplayPathKeys, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        budget.Validate();
        ArgumentNullException.ThrowIfNull(pool);
        ArgumentNullException.ThrowIfNull(evaluatedGameplayPathKeys);
        cancellationToken.ThrowIfCancellationRequested();
        _contextStop.Token.ThrowIfCancellationRequested();
        // Slice expiry is not cancellation. Explicit context cancellation terminates
        // this work lifetime and also interrupts a lower-bound operation inside MoveNext.
        using var cancellationRegistration = cancellationToken.Register(_contextStop.Cancel);
        var started = Stopwatch.GetTimestamp();
        var startStates = StructuralStates;
        var startResults = StructuralResults;
        var startOrdered = OrderedVerifications;
        var paths = new List<RankedTerminalPath>();
        foreach (var path in pool.Paths) _knownFirstMoves.Add(path.FirstMove);
        while (!IsComplete && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
            StructuralStates - startStates < budget.StructuralStateQuantum &&
            StructuralResults - startResults < budget.StructuralResultQuantum &&
            OrderedVerifications - startOrdered < budget.OrderedVerificationQuantum)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var remaining = budget.TimeQuantum - Stopwatch.GetElapsedTime(started);
            // Small lanes make the initial all-depth pass useful even in a 100ms slice.
            // The baseline showed 1,500 states could otherwise stop at depth 3.
            var laneTime = remaining < TimeSpan.FromMilliseconds(4) ? remaining : TimeSpan.FromMilliseconds(4);
            if (laneTime <= TimeSpan.Zero) break;
            if (_activeBucket is null)
            {
                if (!Scheduler.TryNext(out var selected, out _activeQueue)) break;
                _activeBucket = selected;
                _remainingQuantum = Scheduler.GetStateQuantum(selected);
                _quantumStates = 0; _quantumPaths = 0; _quantumFirst = 0;
            }
            var key = _activeBucket.Value;
            var bucket = _buckets[key];
            var beforeStates = StructuralStates;
            var beforeSteps = bucket.GoalEnumerationSteps;
            var beforeOrdered = bucket.OrderedVerifications;
            var beforeFirst = pool.Aggregate().DistinctFirstMoveCount;
            var beforePaths = paths.Count;
            var laneBudget = new SearchSliceBudget(laneTime,
                Math.Min(_remainingQuantum, budget.StructuralStateQuantum - (StructuralStates - startStates)),
                (int)Math.Min(4, budget.StructuralResultQuantum - (StructuralResults - startResults)),
                Math.Min(4, budget.OrderedVerificationQuantum - (OrderedVerifications - startOrdered)));
            AdvanceBucket(bucket, laneBudget, pool, evaluatedGameplayPathKeys, paths, cancellationToken,
                queue: _activeQueue, operationLimit: _remainingQuantum);
            var charged = StructuralStates - beforeStates;
            _quantumStates += charged;
            _quantumPaths += paths.Count - beforePaths;
            _quantumFirst += Math.Max(0, pool.Aggregate().DistinctFirstMoveCount - beforeFirst);
            // Goal-enumerator work consumes a reservation even before a cursor
            // exists. The public structural-state definition remains unchanged.
            _remainingQuantum -= Math.Max(1, charged + bucket.GoalEnumerationSteps - beforeSteps +
                bucket.OrderedVerifications - beforeOrdered);
            if (_remainingQuantum <= 0 || bucket.Complete)
            {
                Scheduler.ReportWork(key, _quantumStates, _quantumPaths, _quantumFirst, bucket.Complete);
                _activeBucket = null;
            }
            Scheduler.SetClearClassCounts(pool.Paths.GroupBy(path => path.Construction.ActualClearCount)
                .ToDictionary(group => group.Key, group => group.Select(path => path.FirstMove).Distinct().Count()));
        }
        // A structural quota bounds generation, not verification of the result that
        // reached that quota. In particular a one-shot MaxResults=1 must not discard
        // its first construction without attempting ordered verification.
        foreach (var bucket in _buckets.Values.Where(bucket => bucket.Pending.Count > 0 && bucket.ParkingCount == 0))
        {
            var remaining = budget.TimeQuantum - Stopwatch.GetElapsedTime(started);
            var orderedRemaining = budget.OrderedVerificationQuantum - (OrderedVerifications - startOrdered);
            if (remaining <= TimeSpan.Zero || orderedRemaining <= 0) break;
            AdvanceBucket(bucket, new SearchSliceBudget(remaining, 1, 1, orderedRemaining),
                pool, evaluatedGameplayPathKeys, paths, cancellationToken, pendingOnly: true);
        }
        return new(Array.AsReadOnly(paths.ToArray()), StructuralStates - startStates,
            (int)Math.Min(int.MaxValue, StructuralResults - startResults), OrderedVerifications - startOrdered,
            Stopwatch.GetElapsedTime(started), IsComplete);
    }

    private void AdvanceBucket(Bucket bucket, SearchSliceBudget budget, CandidatePool pool,
        ISet<string> evaluated, List<RankedTerminalPath> newPaths, CancellationToken cancellationToken,
        bool pendingOnly = false, GoalWorkQueue queue = GoalWorkQueue.AnchorExact, long operationLimit = long.MaxValue)
    {
        var started = Stopwatch.GetTimestamp();
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var startStates = bucket.TotalStates;
        var startResults = bucket.StructuralResults;
        var startOrdered = bucket.OrderedVerifications;
        var generatorSteps = 0;
        bucket.Visits++;
        try
        {
            while (!bucket.Complete && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
                (bucket.Pending.Count > 0 || (!pendingOnly && generatorSteps +
                    bucket.TotalStates - startStates < operationLimit &&
                    bucket.TotalStates - startStates < budget.StructuralStateQuantum &&
                    bucket.StructuralResults - startResults < budget.StructuralResultQuantum)) &&
                bucket.OrderedVerifications - startOrdered < budget.OrderedVerificationQuantum)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (bucket.Pending.TryPeek(out var pending))
                {
                    var goal = pending.Goal;
                    if (bucket.ParkingCount > 0)
                    {
                        var states = budget.StructuralStateQuantum - (bucket.TotalStates - startStates);
                        var time = budget.TimeQuantum - Stopwatch.GetElapsedTime(started);
                        if (pendingOnly || states <= 0 || time <= TimeSpan.Zero) break;
                        pending.ParkingCursor ??= _parkingVerifier.CreateCursor(_request.InitialBoard, goal,
                            pending.Construction.Placements, goal.PieceFlowPlan, _request.MovementRules, _request.SpinRules,
                            ParkingPolicy(bucket.ParkingCount), _request.SearchOptions.RequireConstructionRelevance,
                            _parkingOptions, _reachability);
                        var before = pending.ParkingCursor.Metrics;
                        ParkingVerificationSlice parking;
                        var counter = bucket.Generator(ParkingGenerator(bucket.ParkingCount));
                        try
                        {
                            parking = pending.ParkingCursor.Advance(new(time, states, budget.StructuralResultQuantum,
                                budget.OrderedVerificationQuantum - (bucket.OrderedVerifications - startOrdered)), cancellationToken);
                        }
                        finally
                        {
                            var after = pending.ParkingCursor.Metrics;
                            counter.Advances++;
                            counter.States += after.VisitedStates - before.VisitedStates;
                            counter.Ordered += after.ExactVerifierCalls - before.ExactVerifierCalls;
                            bucket.OrderedVerifications += after.ExactVerifierCalls - before.ExactVerifierCalls;
                            Scheduler.ReportQueueWork(pending.Queue, ordered: after.ExactVerifierCalls - before.ExactVerifierCalls);
                        }
                        counter.Results += parking.VerifiedConstructions.Count;
                        bucket.OrderedCandidates += parking.VerifiedConstructions.Count;
                        bucket.ReachableTs += parking.VerifiedConstructions.Count;
                        Scheduler.ReportQueueWork(pending.Queue, exactVerified: parking.VerifiedConstructions.Count);
                        foreach (var terminal in parking.VerifiedConstructions)
                            Accept(terminal, new(ParkingGenerator(bucket.ParkingCount), ParkingPolicy(bucket.ParkingCount),
                                bucket.ParkingCount == 2 ? (_parkingOptions ?? new()).DeterministicSeed : null),
                                goal, bucket, pool, evaluated, newPaths, pending.Queue);
                        if (pending.ParkingCursor.IsComplete)
                        {
                            bucket.CompletedParking = AddParking(bucket.CompletedParking, pending.ParkingCursor.Metrics);
                            bucket.Pending.Dequeue();
                        }
                        continue;
                    }
                    // Exact actual flow is checked before SRS. A setup T can
                    // terminate early, so full-plan impossibility is not a prune there.
                    if (pending.Construction.Placements.All(placement => placement.Piece != TetrioParity.Core.Domain.CellKind.T))
                    {
                        var flowCheck = SetupOrderFeasibility.CheckPieceFlow(_request.InitialBoard,
                            pending.Construction.Placements, _request.PieceFlow, goal.PieceFlowPlan, cancellationToken);
                        bucket.OrderedPruning += new SafePruningMetrics(PieceFlowChecks: 1,
                            PieceFlowPrunes: flowCheck.CanPrune ? 1 : 0,
                            Inconclusive: flowCheck.Status == SafeFeasibilityStatus.Inconclusive ? 1 : 0);
                        if (flowCheck.CanPrune) { bucket.Pending.Dequeue(); continue; }
                    }
                    bucket.OrderedVerifications++;
                    Scheduler.ReportQueueWork(pending.Queue, ordered: 1);
                    bucket.Generator(pending.Provenance?.GeneratorKind ?? CandidateGeneratorKind.GoalDirectedDfs).Ordered++;
                    var ordered = _verifier.VerifyWithOptions(_request.InitialBoard, goal, pending.Construction.Placements,
                        goal.PieceFlowPlan, _request.MovementRules, _request.SpinRules,
                        new(_request.SearchOptions.RequireConstructionRelevance), _reachability, cancellationToken);
                    // Keep pending intact until exact verification has completed successfully.
                    bucket.Pending.Dequeue();
                    bucket.OrderedCandidates += ordered.Constructions.Count;
                    Scheduler.ReportQueueWork(pending.Queue, exactVerified: ordered.Constructions.Count);
                    bucket.ReachableTs += ordered.Diagnostics.ReachableTerminalTs;
                    bucket.OrderedPruning += ordered.Diagnostics.Pruning;
                    bucket.OrderedTranspositionHits += ordered.Diagnostics.TranspositionHits;
                    foreach (var terminal in ordered.Constructions)
                        Accept(terminal, pending.Provenance ?? CandidateProvenance.GoalDirectedDfs,
                            pending.Goal, bucket, pool, evaluated, newPaths, pending.Queue);
                    continue;
                }
                if (bucket.Cursor is not null)
                {
                    if (bucket.Cursor.IsComplete)
                    {
                        bucket.FinishCursor();
                        continue;
                    }
                    var remainingTime = budget.TimeQuantum - Stopwatch.GetElapsedTime(started);
                    if (remainingTime <= TimeSpan.Zero) break;
                    var generator = bucket.Generator(bucket.ActiveGenerator);
                    var beforeAdvance = bucket.LineStates + bucket.RoofStates;
                    StructuralSliceResult slice;
                    if (bucket.CursorAdvanceCalls++ > 0) bucket.CursorResumeCalls++;
                    try
                    {
                        slice = bucket.Cursor.Advance(new SearchSliceBudget(remainingTime,
                            budget.StructuralStateQuantum - (bucket.TotalStates - startStates),
                            1, 1), cancellationToken);
                    }
                    finally
                    {
                        generator.Advances++;
                        generator.States += bucket.LineStates + bucket.RoofStates - beforeAdvance;
                    }
                    generator.Results += slice.Constructions.Count;
                    Scheduler.ReportQueueWork(queue, results: slice.Constructions.Count);
                    foreach (var result in slice.BoundConstructions)
                    foreach (var plan in result.Binding.CompatiblePlans)
                    {
                        var structuralPlan = result.Binding.StructuralPlan(plan);
                        var goal = result.Binding.FullGoal(plan);
                        // Occurrence identities belong to ordered binding, not the shared geometry.
                        var pieces = structuralPlan.Turns.Take(structuralPlan.TotalPieceCount - 1)
                            .Select((turn, index) => new PieceOccurrence(index, turn.Piece)).ToArray();
                        var placements = StructuralPlacementHelpers.AssignOccurrences(
                            result.Construction.Placements.Select(StructuralPlacementHelpers.ToCanonical), pieces);
                        bucket.Pending.Enqueue(new(goal, new StructuralConstruction(placements, result.Construction.SetupBoard), result.Provenance, queue));
                    }
                    bucket.StructuralResults += slice.Constructions.Count;
                    continue;
                }
                if (++generatorSteps > 128) break;
                bucket.GoalSteps ??= EnumerateGoals(bucket).GetEnumerator();
                bucket.GoalEnumerationSteps++;
                if (!bucket.GoalSteps.MoveNext()) { bucket.Complete = true; break; }
                if (bucket.GoalSteps.Current is not { } family) continue;
                bucket.Goals += family.Count;
                bucket.Families++;
                bucket.PlanSolvesAvoided += family.Sum(binding => binding.CompatiblePlans.Count - 1);
                if (_learningDiagnosticsEnabled)
                {
                    foreach (var binding in family)
                    foreach (var plan in binding.CompatiblePlans)
                        RecordLearningGoal(binding.FullGoal(plan), bucket, cancellationToken);
                }
                IReadOnlyList<GoalPlanBinding> searchFamily = family;
                if (_learningPruning is not null)
                {
                    var retained = new List<GoalPlanBinding>(family.Count);
                    foreach (var binding in family)
                    {
                        var plans = new List<PieceFlowPlan>(binding.CompatiblePlans.Count);
                        foreach (var plan in binding.CompatiblePlans)
                        {
                            var goal = binding.FullGoal(plan);
                            var hints = _hints.Create(goal, cancellationToken);
                            _learningPruningConsidered++;
                            if (ShouldPrune(bucket.Key, hints, goal, _learningPruning))
                                _learningPruningPruned++;
                            else
                                plans.Add(plan);
                        }
                        if (plans.Count > 0) retained.Add(binding with { CompatiblePlans = plans.ToArray() });
                    }
                    if (retained.Count == 0) continue;
                    searchFamily = retained;
                }
                var representativeGoal = searchFamily[0].FullGoal(searchFamily[0].CompatiblePlans[0]);
                Scheduler.UpdateHints(bucket.Key, _hints.Create(representativeGoal, cancellationToken));
                var decision = _solverPlanner.Choose(new(_request.InitialBoard,
                    searchFamily[0].StructuralGoal(searchFamily[0].CompatiblePlans[0]), _request.StructuralBudget)
                    { CatalogCache = _catalogCache, RequireConstructionRelevance = _request.SearchOptions.RequireConstructionRelevance },
                    _enableMitm, _maxMitmHalfBytes, cancellationToken);
                if (decision.Kind == StructuralSolverKind.MeetInTheMiddle)
                {
                    bucket.Cursor = new MitmGoalFamilySearchCursor(_request.InitialBoard, searchFamily, _request.StructuralBudget,
                        _catalogCache, _request.SearchOptions.RequireConstructionRelevance);
                    bucket.ActiveGenerator = CandidateGeneratorKind.GoalDirectedMitm;
                    bucket.MitmFamilies++;
                }
                else
                {
                    bucket.Cursor = new GoalFamilySearchCursor(_request.InitialBoard, searchFamily, _request.StructuralBudget,
                        _catalogCache, _request.SearchOptions.RequireConstructionRelevance,
                        _research?.Method ?? SearchResearchMethod.None, _researchCounters);
                    bucket.ActiveGenerator = CandidateGeneratorKind.GoalDirectedDfs;
                    bucket.DfsFamilies++;
                }
                bucket.CursorsCreated++;
                bucket.CursorAdvanceCalls = 0;
            }
        }
        finally
        {
            Scheduler.ReportQueueWork(queue, states: Math.Max(0, bucket.TotalStates - startStates));
            bucket.Elapsed += Stopwatch.GetElapsedTime(started);
            bucket.Allocated += Math.Max(0, GC.GetAllocatedBytesForCurrentThread() - allocated);
        }
    }

    private IEnumerable<IReadOnlyList<GoalPlanBinding>?> EnumerateGoals(Bucket bucket)
    {
        foreach (var plans in bucket.Plans.SelectMany(plan => PieceMultiset.FromPlan(plan).Subsets(bucket.ParkingCount)
            .Select(parking => (Plan: plan, Parking: parking, Structural: PieceMultiset.FromPlan(plan).Without(parking))))
            .GroupBy(binding => (binding.Structural, binding.Parking)))
        {
            var compatible = Array.AsReadOnly(plans.Select(binding => binding.Plan).ToArray());
            var structuralPlan = GoalPlanBinding.CreateStructuralPlan(compatible[0], plans.Key.Parking);
            var family = new List<GoalPlanBinding>();
            LineFillProblemKey? key = null;
            foreach (var step in _generator.GenerateProgressively(_request.InitialBoard, structuralPlan,
                _request.MovementRules, _request.SpinRules, bucket.Key.TargetClearCount, _contextStop.Token))
            {
                if (step is null)
                {
                    if (family.Count > 0) { yield return family.ToArray(); family.Clear(); }
                    yield return null;
                    continue;
                }
                var nextKey = LineFillProblemKey.Create(_request.InitialBoard, step.Geometry);
                if (family.Count > 0 && key != nextKey) { yield return family.ToArray(); family.Clear(); }
                key = nextKey;
                var structuralKey = StructuralProblemKey.Create(_request.InitialBoard, step.Geometry,
                    bucket.Key.ConstructionPolicy, _request.SearchOptions.RequireConstructionRelevance);
                if (!family.Any(binding => StructuralProblemKey.Create(_request.InitialBoard, binding.Geometry,
                    bucket.Key.ConstructionPolicy, _request.SearchOptions.RequireConstructionRelevance) == structuralKey))
                    family.Add(new(step.Geometry, compatible, plans.Key.Parking));
            }
            if (family.Count > 0) yield return family.ToArray();
        }
    }

    private void Accept(VerifiedOrderedConstruction terminal, CandidateProvenance provenance, TSpinGoal goal, Bucket bucket,
        CandidatePool pool, ISet<string> evaluated, List<RankedTerminalPath> newPaths, GoalWorkQueue queue)
    {
        if (terminal.ActualClearCount < _request.SearchOptions.MinimumLineClearCount) return;
        if (!evaluated.Add(terminal.GameplayPathKey))
        { pool.AddProvenance(terminal.GameplayPathKey, provenance); return; }
        var path = _parity.Evaluate(terminal, _request.KnownEventAxisColumn).WithProvenance(provenance);
        RecordLearningRank(goal, bucket, path.Rank);
        pool.Add(path);
        _pathVerified?.Invoke(path);
        newPaths.Add(path);
        bucket.Generator(provenance.GeneratorKind).NewPaths++;
        bucket.FirstMoves.Add(path.FirstMove);
        Scheduler.ReportQueueWork(queue, newPaths: 1, newFirstMoves: _knownFirstMoves.Add(path.FirstMove) ? 1 : 0);
        if (path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine) bucket.ExactParity++;
    }

    private void RecordLearningGoal(TSpinGoal goal, Bucket bucket, CancellationToken token)
    {
        if (!_learningDiagnosticsEnabled) return;
        var key = StructuralProblemKey.Create(_request.InitialBoard, goal.Geometry,
            bucket.Key.ConstructionPolicy, _request.SearchOptions.RequireConstructionRelevance);
        if (_learning.ContainsKey(key)) return;
        _learning[key] = new GoalLearningAccumulator(bucket.Key, _hints.Create(goal, token), goal);
    }

    private void RecordLearningRank(TSpinGoal goal, Bucket bucket, ParityRank rank)
    {
        if (!_learningDiagnosticsEnabled) return;
        var key = StructuralProblemKey.Create(_request.InitialBoard, goal.Geometry,
            bucket.Key.ConstructionPolicy, _request.SearchOptions.RequireConstructionRelevance);
        if (!_learning.TryGetValue(key, out var sample))
        {
            sample = new GoalLearningAccumulator(bucket.Key, _hints.Create(goal), goal);
            _learning.Add(key, sample);
        }
        sample.Observe(rank);
    }

    private static bool ShouldPrune(SearchBucketKey bucket, GoalWorkHints hints, TSpinGoal goal,
        GoalLearningPruningOptions model)
    {
        Span<double> features = stackalloc double[GoalLearningPruningOptions.FeatureCount]
        {
            bucket.TotalPieceCount,
            bucket.TargetClearCount,
            bucket.OrientationClass,
            bucket.PivotBand,
            (int)bucket.GeneratorKind,
            (int)bucket.ConstructionPolicy,
            (int)goal.TerminalT.Rotation,
            goal.TerminalT.OriginX,
            goal.TerminalT.OriginY,
            goal.Envelope.Width,
            goal.Envelope.Height,
            goal.MinLineFillPieces,
            goal.LowerBandAxisColumn ?? -1,
            hints.MissingFillCells ?? -1,
            hints.RotationAlternatives ?? -1,
            hints.PostSpinHoles ?? -1,
            hints.ParityPotential ?? -1,
            hints.PatternMatches ?? -1,
        };
        var z = model.Weights[0];
        for (var i = 0; i < features.Length; i++)
            z += (features[i] - model.Mean[i]) / model.Scale[i] * model.Weights[i + 1];
        var score = z >= 0 ? 1.0 / (1.0 + Math.Exp(-z)) : Math.Exp(z) / (1.0 + Math.Exp(z));
        return score <= model.Threshold;
    }

    private static CandidateGeneratorKind ParkingGenerator(int count) => count switch
    { 1 => CandidateGeneratorKind.ExactOneParking, 2 => CandidateGeneratorKind.HeuristicTwoParking,
        _ => CandidateGeneratorKind.GoalDirectedDfs };
    private static ConstructionPolicy ParkingPolicy(int count) => count switch
    { 1 => ConstructionPolicy.ExactOneParking, 2 => ConstructionPolicy.HeuristicTwoParking,
        _ => ConstructionPolicy.StrictRelevant };
    private static ParkingMetrics AddParking(ParkingMetrics a, ParkingMetrics b) => new(
        a.AttemptedParkingLocks + b.AttemptedParkingLocks, a.AcceptedParkingLocks + b.AcceptedParkingLocks,
        a.VisitedStates + b.VisitedStates, a.BeamPrunes + b.BeamPrunes, a.ExactVerifierCalls + b.ExactVerifierCalls,
        a.GeneratedVerifiedCandidates + b.GeneratedVerifiedCandidates, a.IsProvisional || b.IsProvisional);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var bucket in _buckets.Values) bucket.GoalSteps?.Dispose();
        _contextStop.Dispose();
    }

    private sealed class Bucket(SearchBucketKey key, IReadOnlyList<PieceFlowPlan> plans, int parkingCount)
    {
        public SearchBucketKey Key { get; } = key;
        public IReadOnlyList<PieceFlowPlan> Plans { get; } = plans;
        public int ParkingCount { get; } = parkingCount;
        public ParkingMetrics CompletedParking = new(0, 0, 0, 0, 0, 0, false);
        public ParkingMetrics Parking => Pending.Aggregate(CompletedParking,
            (metrics, pending) => pending.ParkingCursor is { } cursor ? AddParking(metrics, cursor.Metrics) : metrics);
        public long TotalStates => LineStates + RoofStates + CompletedParking.VisitedStates +
            (Pending.TryPeek(out var pending) && pending.ParkingCursor is { } cursor ? cursor.Metrics.VisitedStates : 0);
        public IEnumerator<IReadOnlyList<GoalPlanBinding>?>? GoalSteps { get; set; }
        public IStructuralSearchCursor? Cursor { get; set; }
        public Queue<PendingOrderedConstruction> Pending { get; } = [];
        public HashSet<FirstMoveKey> FirstMoves { get; } = [];
        public bool Complete { get; set; }
        public long Visits, Goals, StructuralResults, OrderedVerifications, OrderedCandidates, ReachableTs, ExactParity;
        public long GoalEnumerationSteps;
        public long CompletedLineStates, CompletedRoofStates, CompletedTranspositionHits, OrderedTranspositionHits, Allocated;
        public SafePruningMetrics CompletedPruning = new();
        public SafePruningMetrics OrderedPruning = new();
        public SafePruningMetrics Pruning => CompletedPruning + OrderedPruning + (Cursor?.Diagnostics.Pruning ?? new());
        public long Families, PlanSolvesAvoided, LineFillReuses;
        public long DfsFamilies, MitmFamilies, MitmLeft, MitmRight, MitmJoins, MitmAccepted;
        public long CursorsCreated, CursorResumeCalls, CursorsCompleted, CursorAdvanceCalls;
        public CandidateGeneratorKind ActiveGenerator;
        public Dictionary<CandidateGeneratorKind, GeneratorCounters> Generators { get; } = [];
        public GeneratorCounters Generator(CandidateGeneratorKind kind)
        {
            if (!Generators.TryGetValue(kind, out var counters)) Generators.Add(kind, counters = new());
            return counters;
        }
        public TimeSpan Elapsed;
        public long LineStates => CompletedLineStates + (Cursor?.Diagnostics.LineFillStates ?? 0);
        public long RoofStates => CompletedRoofStates + (Cursor?.Diagnostics.ScaffoldStates ?? 0);
        public long TranspositionHits => CompletedTranspositionHits + OrderedTranspositionHits + (Cursor?.Diagnostics.TranspositionHits ?? 0);
        public void FinishCursor()
        {
            CursorsCompleted++;
            var diagnostics = Cursor!.Diagnostics;
            CompletedLineStates += diagnostics.LineFillStates;
            CompletedRoofStates += diagnostics.ScaffoldStates;
            CompletedTranspositionHits += diagnostics.TranspositionHits;
            CompletedPruning += diagnostics.Pruning;
            LineFillReuses += (Cursor as GoalFamilySearchCursor)?.LineFillReuses ?? 0;
            if (Cursor is MitmGoalFamilySearchCursor mitm)
            {
                MitmLeft += mitm.MitmMetrics.LeftHalfCount;
                MitmRight += mitm.MitmMetrics.RightHalfCount;
                MitmJoins += mitm.MitmMetrics.JoinAttempts;
                MitmAccepted += mitm.MitmMetrics.AcceptedJoins;
            }
            Cursor = null;
        }
    }

    private sealed record PendingOrderedConstruction(TSpinGoal Goal, StructuralConstruction Construction,
        CandidateProvenance? Provenance = null, GoalWorkQueue Queue = GoalWorkQueue.AnchorExact)
    {
        public IParkingConstructionCursor? ParkingCursor { get; set; }
    }
    private sealed class GoalLearningAccumulator(SearchBucketKey bucket, GoalWorkHints hints, TSpinGoal goal)
    {
        private ParityRank? _bestRank;

        public void Observe(ParityRank rank)
        {
            if (_bestRank is not { } best || LineClearFirstParityRankComparer.Instance.Compare(rank, best) < 0)
                _bestRank = rank;
        }

        public GoalLearningSample ToSample() => new(bucket, hints, (int)goal.TerminalT.Rotation,
            goal.TerminalT.OriginX, goal.TerminalT.OriginY, goal.Envelope.Width, goal.Envelope.Height,
            goal.MinLineFillPieces, goal.LowerBandAxisColumn, _bestRank);
    }
    private sealed class GeneratorCounters { public long Advances, States, Results, Ordered, NewPaths; }
}
