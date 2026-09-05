using System.Diagnostics;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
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
    private readonly StructuralSolverPlanner _solverPlanner = new();
    private readonly Action<RankedTerminalPath>? _pathVerified;
    private readonly TerminalTGoalGenerator _generator = new();
    private readonly CancellationTokenSource _contextStop = new();
    private bool _disposed;

    public GoalDirectedDiscoveryWork(GoalDirectedSearchRequest request, PieceFlowAnalysis flow)
        : this(request, flow, new SearchReachabilityCache(8L * 1024 * 1024)) { }

    internal GoalDirectedDiscoveryWork(GoalDirectedSearchRequest request, PieceFlowAnalysis flow,
        SearchReachabilityCache reachability, Action<RankedTerminalPath>? pathVerified = null,
        PlacementCatalogCache? catalogCache = null, bool enableMitm = true,
        long maxMitmHalfBytes = 16L * 1024 * 1024)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        _flow = flow ?? throw new ArgumentNullException(nameof(flow));
        _reachability = reachability;
        _catalogCache = catalogCache ?? new PlacementCatalogCache(8L * 1024 * 1024);
        _enableMitm = enableMitm;
        _maxMitmHalfBytes = maxMitmHalfBytes;
        _pathVerified = pathVerified;
        _buckets = flow.Plans.Where(plan => plan.TotalPieceCount > 1)
            .GroupBy(plan => plan.TotalPieceCount)
            .SelectMany(group => new[] { 3, 2, 1 }.Select(clear => new Bucket(
                new SearchBucketKey(group.Key, clear), group.ToArray())))
            .ToDictionary(bucket => bucket.Key);
        Scheduler = new GoalWorkScheduler(_buckets.Keys);
    }

    public GoalWorkScheduler Scheduler { get; }
    public bool IsComplete => _buckets.Values.All(bucket => bucket.Complete);
    public long StructuralStates => _buckets.Values.Sum(bucket => bucket.LineStates + bucket.RoofStates);
    public long StructuralResults => _buckets.Values.Sum(bucket => bucket.StructuralResults);
    public long OrderedVerifications => _buckets.Values.Sum(bucket => bucket.OrderedVerifications);
    public long EstimatedMemoryBytes => 4096 + _catalogCache.EstimatedRetainedBytes + _buckets.Values.Sum(bucket =>
        1024L + bucket.Plans.Count * 512L + (bucket.Cursor?.EstimatedMemoryBytes ?? 0) + bucket.Pending.Count * 8192L);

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
                _flow.Status == PieceFlowAnalysisStatus.Complete)).ToArray();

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
            if (!Scheduler.TryNext(out var key)) break;
            var bucket = _buckets[key];
            var beforeStates = StructuralStates;
            var beforeFirst = pool.Aggregate().DistinctFirstMoveCount;
            var beforePaths = paths.Count;
            var laneBudget = new SearchSliceBudget(laneTime,
                Math.Min(Scheduler.GetStateQuantum(key), budget.StructuralStateQuantum - (StructuralStates - startStates)),
                (int)Math.Min(4, budget.StructuralResultQuantum - (StructuralResults - startResults)),
                Math.Min(4, budget.OrderedVerificationQuantum - (OrderedVerifications - startOrdered)));
            AdvanceBucket(bucket, laneBudget, pool, evaluatedGameplayPathKeys, paths, cancellationToken);
            Scheduler.ReportWork(key, StructuralStates - beforeStates, paths.Count - beforePaths,
                Math.Max(0, pool.Aggregate().DistinctFirstMoveCount - beforeFirst), bucket.Complete);
            Scheduler.SetClearClassCounts(pool.Paths.GroupBy(path => path.Construction.ActualClearCount)
                .ToDictionary(group => group.Key, group => group.Select(path => path.FirstMove).Distinct().Count()));
        }
        // A structural quota bounds generation, not verification of the result that
        // reached that quota. In particular a one-shot MaxResults=1 must not discard
        // its first construction without attempting ordered verification.
        foreach (var bucket in _buckets.Values.Where(bucket => bucket.Pending.Count > 0))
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
        bool pendingOnly = false)
    {
        var started = Stopwatch.GetTimestamp();
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var startStates = bucket.LineStates + bucket.RoofStates;
        var startResults = bucket.StructuralResults;
        var startOrdered = bucket.OrderedVerifications;
        var generatorSteps = 0;
        bucket.Visits++;
        try
        {
            while (!bucket.Complete && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
                (bucket.Pending.Count > 0 || (!pendingOnly &&
                    bucket.LineStates + bucket.RoofStates - startStates < budget.StructuralStateQuantum &&
                    bucket.StructuralResults - startResults < budget.StructuralResultQuantum)) &&
                bucket.OrderedVerifications - startOrdered < budget.OrderedVerificationQuantum)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (bucket.Pending.TryPeek(out var pending))
                {
                    var goal = pending.Goal;
                    bucket.OrderedVerifications++;
                    bucket.Generator(pending.Provenance?.GeneratorKind ?? CandidateGeneratorKind.GoalDirectedDfs).Ordered++;
                    var ordered = _verifier.Verify(_request.InitialBoard, goal, pending.Construction.Placements,
                        goal.PieceFlowPlan, _request.MovementRules, _request.SpinRules, _reachability, cancellationToken);
                    // Keep pending intact until exact verification has completed successfully.
                    bucket.Pending.Dequeue();
                    bucket.OrderedCandidates += ordered.Constructions.Count;
                    bucket.ReachableTs += ordered.Diagnostics.ReachableTerminalTs;
                    bucket.OrderedTranspositionHits += ordered.Diagnostics.TranspositionHits;
                    foreach (var terminal in ordered.Constructions)
                    {
                        var provenance = pending.Provenance ?? CandidateProvenance.GoalDirectedDfs;
                        if (!evaluated.Add(terminal.GameplayPathKey))
                        { pool.AddProvenance(terminal.GameplayPathKey, provenance); continue; }
                        var path = _parity.Evaluate(terminal, _request.KnownEventAxisColumn).WithProvenance(provenance);
                        pool.Add(path);
                        _pathVerified?.Invoke(path);
                        newPaths.Add(path);
                        bucket.Generator(provenance.GeneratorKind).NewPaths++;
                        bucket.FirstMoves.Add(path.FirstMove);
                        if (path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine) bucket.ExactParity++;
                    }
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
                    try
                    {
                        slice = bucket.Cursor.Advance(new SearchSliceBudget(remainingTime,
                            budget.StructuralStateQuantum - (bucket.LineStates + bucket.RoofStates - startStates),
                            1, 1), cancellationToken);
                    }
                    finally
                    {
                        generator.Advances++;
                        generator.States += bucket.LineStates + bucket.RoofStates - beforeAdvance;
                    }
                    generator.Results += slice.Constructions.Count;
                    foreach (var result in slice.BoundConstructions)
                    foreach (var plan in result.Binding.CompatiblePlans)
                    {
                        var goal = result.Binding.Geometry.Bind(plan);
                        // Occurrence identities belong to ordered binding, not the shared geometry.
                        var pieces = plan.Turns.Take(goal.SetupPieceCount)
                            .Select((turn, index) => new PieceOccurrence(index, turn.Piece)).ToArray();
                        var placements = StructuralPlacementHelpers.AssignOccurrences(
                            result.Construction.Placements.Select(StructuralPlacementHelpers.ToCanonical), pieces);
                        bucket.Pending.Enqueue(new(goal, new StructuralConstruction(placements, result.Construction.SetupBoard), result.Provenance));
                    }
                    bucket.StructuralResults += slice.Constructions.Count;
                    continue;
                }
                if (++generatorSteps > 128) break;
                bucket.GoalSteps ??= EnumerateGoals(bucket).GetEnumerator();
                if (!bucket.GoalSteps.MoveNext()) { bucket.Complete = true; break; }
                if (bucket.GoalSteps.Current is not { } family) continue;
                bucket.Goals += family.Count;
                bucket.Families++;
                bucket.PlanSolvesAvoided += family.Sum(binding => binding.CompatiblePlans.Count - 1);
                var decision = _solverPlanner.Choose(new(_request.InitialBoard,
                    family[0].Geometry.Bind(family[0].CompatiblePlans[0]), _request.StructuralBudget)
                    { CatalogCache = _catalogCache }, _enableMitm, _maxMitmHalfBytes, cancellationToken);
                if (decision.Kind == StructuralSolverKind.MeetInTheMiddle)
                {
                    bucket.Cursor = new MitmGoalFamilySearchCursor(_request.InitialBoard, family, _request.StructuralBudget, _catalogCache);
                    bucket.ActiveGenerator = CandidateGeneratorKind.GoalDirectedMitm;
                    bucket.MitmFamilies++;
                }
                else
                {
                    bucket.Cursor = new GoalFamilySearchCursor(_request.InitialBoard, family, _request.StructuralBudget, _catalogCache);
                    bucket.ActiveGenerator = CandidateGeneratorKind.GoalDirectedDfs;
                    bucket.DfsFamilies++;
                }
            }
        }
        finally
        {
            bucket.Elapsed += Stopwatch.GetElapsedTime(started);
            bucket.Allocated += Math.Max(0, GC.GetAllocatedBytesForCurrentThread() - allocated);
        }
    }

    private IEnumerable<IReadOnlyList<GoalPlanBinding>?> EnumerateGoals(Bucket bucket)
    {
        foreach (var plans in bucket.Plans.GroupBy(PieceMultiset.FromPlan))
        {
            var compatible = Array.AsReadOnly(plans.ToArray());
            var family = new List<GoalPlanBinding>();
            LineFillProblemKey? key = null;
            foreach (var step in _generator.GenerateProgressively(_request.InitialBoard, compatible[0],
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
                var structuralKey = StructuralProblemKey.Create(_request.InitialBoard, step.Geometry);
                if (!family.Any(binding => StructuralProblemKey.Create(_request.InitialBoard, binding.Geometry) == structuralKey))
                    family.Add(new(step.Geometry, compatible));
            }
            if (family.Count > 0) yield return family.ToArray();
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var bucket in _buckets.Values) bucket.GoalSteps?.Dispose();
        _contextStop.Dispose();
    }

    private sealed class Bucket(SearchBucketKey key, IReadOnlyList<PieceFlowPlan> plans)
    {
        public SearchBucketKey Key { get; } = key;
        public IReadOnlyList<PieceFlowPlan> Plans { get; } = plans;
        public IEnumerator<IReadOnlyList<GoalPlanBinding>?>? GoalSteps { get; set; }
        public IStructuralSearchCursor? Cursor { get; set; }
        public Queue<PendingOrderedConstruction> Pending { get; } = [];
        public HashSet<FirstMoveKey> FirstMoves { get; } = [];
        public bool Complete { get; set; }
        public long Visits, Goals, StructuralResults, OrderedVerifications, OrderedCandidates, ReachableTs, ExactParity;
        public long CompletedLineStates, CompletedRoofStates, CompletedTranspositionHits, OrderedTranspositionHits, Allocated;
        public long Families, PlanSolvesAvoided, LineFillReuses;
        public long DfsFamilies, MitmFamilies, MitmLeft, MitmRight, MitmJoins, MitmAccepted;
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
            var diagnostics = Cursor!.Diagnostics;
            CompletedLineStates += diagnostics.LineFillStates;
            CompletedRoofStates += diagnostics.ScaffoldStates;
            CompletedTranspositionHits += diagnostics.TranspositionHits;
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
        CandidateProvenance? Provenance = null);
    private sealed class GeneratorCounters { public long Advances, States, Results, Ordered, NewPaths; }
}
