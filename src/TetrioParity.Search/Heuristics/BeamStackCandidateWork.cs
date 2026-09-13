using System.Diagnostics;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Heuristics;

/// <summary>
/// Independent depth-4..7 strict auxiliary discovery. A persistent round robin
/// advances every depth/clear bucket by one atomic operation, including goal
/// enumeration. The finite strict goal scope and retained beam boundaries do
/// not authorize a complete/certified session result.
/// </summary>
internal sealed class BeamStackCandidateWork : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly SearchReachabilityCache _cache;
    private readonly BeamStackOptions _options;
    private readonly TerminalTGoalGenerator _goals = new();
    private readonly OrderedConstructionVerifier _verifier = new();
    private readonly OrderedParityEvaluator _parity = new();
    private readonly Bucket[] _buckets;
    private readonly Func<PieceFlowPlan, int, IEnumerable<TSpinGoal?>> _source;
    private readonly Action<CorePrefixFrontier>? _recordPrefix;
    private readonly Dictionary<BeamStackPartitionKey, BeamStackPartitionMetrics> _finished = [];
    private readonly HashSet<FirstMoveKey> _first = [];
    private int _next;
    private bool _disposed;
    private string? _stop;
    private long _states, _goalCount, _expanded, _deferred, _backtracks, _results, _ordered;
    private long _verified, _paths, _novelty, _duplicates, _empty, _coverage, _rotation, _midClear, _flow, _peak;
    private readonly int _importedFrontiers;
    private readonly long _importedPrefixLocks;

    internal BeamStackCandidateWork(GoalDirectedSearchRequest request, PieceFlowAnalysis flow,
        SearchReachabilityCache cache, BeamStackOptions? options = null,
        Func<PieceFlowPlan, int, IEnumerable<TSpinGoal?>>? goalSource = null,
        Action<CorePrefixFrontier>? recordPrefix = null, IReadOnlyList<PositiveFrontierSeed>? positiveSeeds = null)
    {
        _request = request;
        _cache = cache;
        _options = (options ?? new()).Validate();
        _recordPrefix = recordPrefix;
        _source = goalSource ?? ((plan, clear) => _goals.GenerateProgressively(request.InitialBoard, plan,
            request.MovementRules, request.SpinRules, clear));
        var imported = (positiveSeeds ?? [])
            .Where(seed => seed.Goal.TargetClearRows.Count >= request.SearchOptions.MinimumLineClearCount)
            .GroupBy(seed => seed.GoalKey).Select(group =>
        {
            var goal = group.First().Goal;
            var cursor = new OrderedBeamStackCursor(request, goal, cache, _options.Width, _recordPrefix, group.ToArray());
            _states += cursor.States;
            _deferred += cursor.DeferredNodes;
            _goalCount++;
            return new Bucket(goal.PieceFlowPlan.TotalPieceCount, goal.TargetClearRows.Count, new())
            { Imported = true, Plan = goal.PieceFlowPlan, Goal = goal, Cursor = cursor, States = cursor.States };
        }).ToArray();
        _importedFrontiers = imported.Sum(bucket => bucket.Cursor!.ImportedFrontiers);
        _importedPrefixLocks = imported.Sum(bucket => bucket.Cursor!.ImportedPrefixLocks);
        _buckets = imported.Concat(flow.Plans.Where(plan => plan.TotalPieceCount is >= 4 and <= 7)
            .GroupBy(plan => plan.TotalPieceCount).OrderBy(group => group.Key)
            .SelectMany(group => new[] { 3, 2, 1 }
                .Where(clear => clear >= request.SearchOptions.MinimumLineClearCount)
                .Select(clear => new Bucket(group.Key, clear, new(group))))).ToArray();
        if (request.PieceFlow.CurrentPiece is null) _stop = "UnknownCurrent";
    }

    internal bool IsExhausted => _stop is not null || _buckets.All(bucket => bucket.Complete);
    internal long States => _states;
    internal long StructuralResults => _results;
    internal long OrderedCalls => _ordered;
    internal long EstimatedMemoryBytes => _disposed ? 0 : 4096L + _goals.GoalCacheEstimatedBytes +
        _buckets.Sum(bucket => 2048L + bucket.Plans.Count * 512L + (bucket.Cursor?.EstimatedMemoryBytes ?? 0) +
            bucket.Verified.Count * 65_536L + (bucket.Offer is null ? 0 : 4096)) + _finished.Count * 512L + _first.Count * 128L;
    internal BeamStackMetrics Metrics => new(_stop ?? (IsExhausted ? "FiniteAuxiliaryWorkExhausted" : "Running"),
        _states, _goalCount, _expanded, _deferred, _backtracks, _results, _ordered, _verified,
        _paths, _novelty, _duplicates, _empty, _coverage, _rotation, _midClear, _flow,
        EstimatedMemoryBytes, _peak, IsExhausted) { Partitions = PartitionMetrics(), ImportedFrontiers = _importedFrontiers,
            ImportedPrefixLocks = _importedPrefixLocks, ImportedOrderedCalls = _buckets.Where(bucket => bucket.Imported).Sum(bucket => bucket.Ordered),
            ImportedVerifiedPaths = _buckets.Where(bucket => bucket.Imported).Sum(bucket => bucket.Paths),
            ImportedExactVerifiedCandidates = _buckets.Where(bucket => bucket.Imported).Sum(bucket => bucket.VerifiedCount) };
    internal IReadOnlyList<GeneratorExecutionMetrics> GeneratorMetrics => _buckets.Select(bucket =>
        new GeneratorExecutionMetrics(bucket.Depth, bucket.Clear, CandidateGeneratorKind.BeamStack,
            bucket.Advances, bucket.States, bucket.Results, bucket.Ordered, bucket.Paths)).ToArray();

    internal void Advance(SearchSliceBudget budget, CandidatePool pool, ISet<string> evaluated,
        Action<RankedTerminalPath> pathVerified, CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        budget.Validate();
        token.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var initialStates = _states;
        var initialResults = _results;
        var initialOrdered = _ordered;
        while (!IsExhausted && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
            _states - initialStates < budget.StructuralStateQuantum &&
            _results - initialResults < budget.StructuralResultQuantum &&
            _ordered - initialOrdered < budget.OrderedVerificationQuantum)
        {
            token.ThrowIfCancellationRequested();
            CheckLimits();
            if (IsExhausted) break;
            var bucket = NextBucket();
            if (bucket is null) break;
            var before = _states;
            bucket.Advances++;
            Step(bucket, pool, evaluated, pathVerified, token);
            bucket.States += _states - before;
            CheckLimits();
        }
    }

    private Bucket? NextBucket()
    {
        for (var offset = 0; offset < _buckets.Length; offset++)
        {
            var index = (_next + offset) % _buckets.Length;
            if (_buckets[index].Complete) continue;
            _next = (index + 1) % _buckets.Length;
            return _buckets[index];
        }
        return null;
    }

    private void Step(Bucket bucket, CandidatePool pool, ISet<string> evaluated,
        Action<RankedTerminalPath> pathVerified, CancellationToken token)
    {
        if (bucket.Verified.TryPeek(out var proof))
        {
            var provenance = new CandidateProvenance(CandidateGeneratorKind.BeamStack);
            if (proof.ActualClearCount < _request.SearchOptions.MinimumLineClearCount)
            {
                bucket.Verified.Dequeue();
                _states++; _verified++;
                bucket.VerifiedCount++;
                return;
            }
            var path = evaluated.Contains(proof.GameplayPathKey) ? null :
                _parity.Evaluate(proof, _request.KnownEventAxisColumn).WithProvenance(provenance);
            bucket.Verified.Dequeue();
            _states++; _verified++;
            bucket.VerifiedCount++;
            if (path is null) { _duplicates++; pool.AddProvenance(proof.GameplayPathKey, provenance); return; }
            evaluated.Add(path.GameplayPathKey); pool.Add(path);
            _paths++; bucket.Paths++;
            if (_first.Add(path.FirstMove)) _novelty++;
            pathVerified(path);
            return;
        }
        if (bucket.Offer is not null)
        {
            _states++; _ordered++; bucket.Ordered++;
            var result = _verifier.VerifyWithOptions(_request.InitialBoard, bucket.Goal!, bucket.Offer,
                bucket.Plan!, _request.MovementRules, _request.SpinRules,
                new(_request.SearchOptions.RequireConstructionRelevance), _cache, token);
            bucket.Offer = null;
            foreach (var construction in result.Constructions.Where(construction =>
                construction.TerminalKind == OrderedTerminalKind.PlannedGoal &&
                construction.ActualTotalPieceCount == bucket.Depth && construction.ActualClearCount == bucket.Clear))
                bucket.Verified.Enqueue(construction);
            return;
        }
        if (bucket.Cursor is { } cursor)
        {
            var before = (cursor.States, cursor.ExpandedNodes, cursor.DeferredNodes, cursor.Backtracks,
                cursor.EmptyRejects, cursor.CoverageRejects, cursor.RotationRejects, cursor.IntermediateClearRejects);
            bucket.Offer = cursor.Step(token);
            _states += cursor.States - before.States;
            _expanded += cursor.ExpandedNodes - before.ExpandedNodes;
            _deferred += cursor.DeferredNodes - before.DeferredNodes;
            _backtracks += cursor.Backtracks - before.Backtracks;
            _empty += cursor.EmptyRejects - before.EmptyRejects;
            _coverage += cursor.CoverageRejects - before.CoverageRejects;
            _rotation += cursor.RotationRejects - before.RotationRejects;
            _midClear += cursor.IntermediateClearRejects - before.IntermediateClearRejects;
            if (bucket.Offer is not null) { _results++; bucket.Results++; }
            if (cursor.IsComplete && bucket.Offer is null)
            {
                _peak = Math.Max(_peak, EstimatedMemoryBytes);
                foreach (var metrics in cursor.PartitionMetrics) Merge(_finished, metrics);
                cursor.Dispose(); bucket.Cursor = null; bucket.Goal = null;
            }
            return;
        }
        _states++;
        if (bucket.Source is null)
        {
            if (!bucket.Plans.TryDequeue(out var plan)) return;
            bucket.Plan = plan;
            bucket.Source = _source(plan, bucket.Clear).GetEnumerator();
            return;
        }
        if (!bucket.Source.MoveNext())
        { bucket.Source.Dispose(); bucket.Source = null; bucket.Plan = null; return; }
        var goal = bucket.Source.Current;
        if (goal is null) return;
        if (goal.PieceFlowPlan != bucket.Plan || goal.TargetClearRows.Count != bucket.Clear)
            throw new InvalidOperationException("A beam goal must belong to its exact plan/clear bucket.");
        _goalCount++;
        bucket.Goal = goal;
        bucket.Cursor = new(_request, goal, _cache, _options.Width, _recordPrefix);
        _flow += bucket.Cursor.PieceFlowRejects;
        _midClear += bucket.Cursor.IntermediateClearRejects;
        _empty += bucket.Cursor.EmptyRejects;
    }

    private void CheckLimits()
    {
        _peak = Math.Max(_peak, EstimatedMemoryBytes);
        _stop ??= _states >= _options.MaxWorkStates ? "WorkLimit" :
            EstimatedMemoryBytes >= _options.MaxEstimatedFrontierBytes ? "FrontierMemoryLimit" : null;
    }
    private IReadOnlyList<BeamStackPartitionMetrics> PartitionMetrics()
    {
        var result = new Dictionary<BeamStackPartitionKey, BeamStackPartitionMetrics>(_finished);
        foreach (var cursor in _buckets.Select(bucket => bucket.Cursor).OfType<OrderedBeamStackCursor>())
        foreach (var metrics in cursor.PartitionMetrics) Merge(result, metrics);
        return result.Values.OrderBy(item => item.Key.TotalPieceCount).ThenByDescending(item => item.Key.TargetClearCount)
            .ThenBy(item => item.Key.TerminalOrientation).ThenBy(item => item.Key.PivotBand)
            .ThenBy(item => item.Key.FirstMove.Piece).ThenBy(item => item.Key.FirstMove.Rotation)
            .ThenBy(item => item.Key.FirstMove.OriginX).ThenBy(item => item.Key.FirstMove.OriginY)
            .ThenBy(item => item.Key.FirstMove.UsesHoldBeforePlacement).ToArray();
    }
    private static void Merge(Dictionary<BeamStackPartitionKey, BeamStackPartitionMetrics> target, BeamStackPartitionMetrics value)
    {
        if (!target.TryGetValue(value.Key, out var before)) { target.Add(value.Key, value); return; }
        target[value.Key] = value with { States = before.States + value.States,
            DeferredNodes = before.DeferredNodes + value.DeferredNodes, Backtracks = before.Backtracks + value.Backtracks,
            Results = before.Results + value.Results, IsExhausted = before.IsExhausted && value.IsExhausted };
    }
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _stop ??= "Disposed";
        foreach (var bucket in _buckets)
        {
            bucket.Source?.Dispose(); bucket.Cursor?.Dispose(); bucket.Plans.Clear(); bucket.Verified.Clear();
            bucket.Source = null; bucket.Cursor = null; bucket.Offer = null; bucket.Goal = null; bucket.Plan = null;
        }
        _finished.Clear(); _first.Clear();
    }
    private sealed class Bucket(int depth, int clear, Queue<PieceFlowPlan> plans)
    {
        internal int Depth => depth;
        internal int Clear => clear;
        internal Queue<PieceFlowPlan> Plans => plans;
        internal PieceFlowPlan? Plan;
        internal IEnumerator<TSpinGoal?>? Source;
        internal TSpinGoal? Goal;
        internal OrderedBeamStackCursor? Cursor;
        internal IReadOnlyList<PlacedPieceTemplate>? Offer;
        internal Queue<VerifiedOrderedConstruction> Verified { get; } = [];
        internal bool Complete => Plans.Count == 0 && Source is null && Cursor is null && Offer is null && Verified.Count == 0;
        internal long Advances, States, Results, Ordered, Paths, VerifiedCount;
        internal bool Imported;
    }
}
