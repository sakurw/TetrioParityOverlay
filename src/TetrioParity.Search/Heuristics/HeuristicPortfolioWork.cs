using System.Diagnostics;
using System.Globalization;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;
using static TetrioParity.Search.Heuristics.HeuristicPortfolioIdentity;

namespace TetrioParity.Search.Heuristics;

/// <summary>
/// Deterministic supplementary discovery lane. Its finite restart limits are
/// operational limits only and never constitute an exact coverage proof.
/// </summary>
internal sealed class HeuristicPortfolioWork : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly HeuristicPortfolioOptions _options;
    private readonly SearchReachabilityCache _reachability;
    private readonly PlacementCatalogCache _catalog;
    private readonly GoalWorkHintBuilder _hints;
    private readonly GoalWorkQueueCounters _queueCounters = new();
    private readonly HashSet<FirstMoveKey> _knownFirstMoves = [];
    private readonly TerminalTGoalGenerator _goalGenerator = new();
    private readonly OrderedConstructionVerifier _verifier = new();
    private readonly OrderedParityEvaluator _parity = new();
    private readonly CancellationTokenSource _lifetime = new();
    private readonly List<HeuristicPortfolioLane> _lanes;
    private readonly Queue<HeuristicPortfolioFrontier> _frontiers = [];
    private readonly Queue<HeuristicPendingCandidate> _pending = [];
    private readonly HashSet<HeuristicOrderedCandidateKey> _scheduled = [];
    private readonly HashSet<FirstMoveKey> _firstMoves = [];
    private readonly string _initialStatus;
    private int _nextLane;
    private bool _preferLane = true;
    private bool _frontierQuantumActive;
    private bool _disposed;
    private long _plansConsidered;
    private long _plansNotSelected;
    private long _goalSteps;
    private long _goalsConsidered;
    private long _goalsSelected;
    private long _goalsNotSelected;
    private long _reservoirReplacements;
    private long _restartsStarted;
    private long _restartWindowsCompleted;
    private long _goalFrontiersDropped;
    private long _structuralCompleted;
    private long _structuralDropped;
    private long _structuralStates;
    private long _structuralResults;
    private long _duplicateStructural;
    private long _orderedDropped;
    private long _orderedCalls;
    private long _exactVerified;
    private long _duplicateGameplay;
    private long _newPaths;

    internal HeuristicPortfolioWork(
        GoalDirectedSearchRequest request,
        PieceFlowAnalysis flow,
        HeuristicPortfolioOptions options,
        SearchReachabilityCache sharedReachability,
        PlacementCatalogCache sharedCatalog, PatternDatabaseIndex? patternIndex = null)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        ArgumentNullException.ThrowIfNull(flow);
        _options = (options ?? throw new ArgumentNullException(nameof(options))).Validate();
        _reachability = sharedReachability ?? throw new ArgumentNullException(nameof(sharedReachability));
        _catalog = sharedCatalog ?? throw new ArgumentNullException(nameof(sharedCatalog));
        _hints = new(request, patternIndex);
        try
        {
            RootSeed = DeriveRootSeed(request, _options.SeedSalt);
            _lanes = CreateLanes(flow);
            _initialStatus = _lanes.Count == 0 ? "NoPlans" : "Running";
        }
        catch (Exception exception) when (exception is ArgumentException or
            InvalidOperationException or NotSupportedException)
        {
            RootSeed = 0;
            _lanes = [];
            _initialStatus = "UnsupportedRules";
        }
    }

    public ulong RootSeed { get; }
    public bool IsExhausted => _lanes.All(static lane => lane.IsFinished) &&
        _frontiers.Count == 0 && _pending.Count == 0;
    public long States => SaturatingAdd(_goalSteps, _structuralStates);
    public long StructuralStates => _structuralStates;
    public long StructuralResults => _structuralResults;
    public long OrderedCalls => _orderedCalls;
    public IReadOnlyList<GoalWorkQueueMetrics> QueueMetrics => _queueCounters.Snapshot;
    public long EstimatedMemoryBytes => _disposed ? 0 : 8192L + _hints.EstimatedMemoryBytes +
        _goalGenerator.GoalCacheEstimatedBytes + _knownFirstMoves.Count * 160L +
        _lanes.Sum(static lane => lane.EstimatedMemoryBytes) +
        _frontiers.Sum(static frontier => SaturatingAdd(4096, frontier.Cursor.EstimatedMemoryBytes)) +
        _pending.Count * 12_288L + EstimatedScheduledBytes() + _firstMoves.Count * 160L;

    public HeuristicPortfolioMetrics Metrics => new(
        RootSeed, _plansConsidered, _plansNotSelected, _goalSteps,
        _goalsConsidered, _goalsSelected, _goalsNotSelected,
        _reservoirReplacements, _restartsStarted, _restartWindowsCompleted,
        _goalFrontiersDropped, _structuralCompleted, _structuralDropped,
        _structuralStates, _structuralResults, _duplicateStructural,
        _orderedDropped, _orderedCalls, _exactVerified, _duplicateGameplay,
        _newPaths, _firstMoves.Count, EstimatedMemoryBytes, IsExhausted, true,
        _initialStatus != "Running" ? _initialStatus : IsExhausted ? "Exhausted" : "Running");

    public IReadOnlyList<GeneratorExecutionMetrics> GeneratorMetrics => _lanes
        .GroupBy(static lane => (lane.Depth, lane.ClearCount))
        .OrderBy(static group => group.Key.Depth)
        .ThenByDescending(static group => group.Key.ClearCount)
        .Select(static group => new GeneratorExecutionMetrics(
            group.Key.Depth,
            group.Key.ClearCount,
            CandidateGeneratorKind.HeuristicPortfolio,
            group.Sum(static lane => lane.Counters.Advances),
            group.Sum(static lane => lane.Counters.States),
            group.Sum(static lane => lane.Counters.Results),
            group.Sum(static lane => lane.Counters.Ordered),
            group.Sum(static lane => lane.Counters.NewPaths)))
        .ToArray();

    public void Advance(
        SearchSliceBudget budget,
        CandidatePool pool,
        ISet<string> evaluatedGameplayPathKeys,
        Action<RankedTerminalPath> pathVerified,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        budget.Validate();
        ArgumentNullException.ThrowIfNull(pool);
        ArgumentNullException.ThrowIfNull(evaluatedGameplayPathKeys);
        ArgumentNullException.ThrowIfNull(pathVerified);
        cancellationToken.ThrowIfCancellationRequested();
        using var registration = cancellationToken.Register(_lifetime.Cancel);
        var started = Stopwatch.GetTimestamp();
        var startStates = States;
        var startResults = _structuralResults;
        var startOrdered = _orderedCalls;
        foreach (var path in pool.Paths) _knownFirstMoves.Add(path.FirstMove);

        while (!IsExhausted && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_pending.Count > 0)
            {
                // Proof feedback is applied before generating more work, even
                // when the caller split the preceding quantum into tiny slices.
                if (_orderedCalls - startOrdered >= budget.OrderedVerificationQuantum) break;
                VerifyNext(pool, evaluatedGameplayPathKeys, pathVerified, cancellationToken);
                continue;
            }
            if (States - startStates >= budget.StructuralStateQuantum ||
                _structuralResults - startResults >= budget.StructuralResultQuantum)
                break;

            var progressed = false;
            if (_frontierQuantumActive)
                progressed = TryAdvanceFrontier(budget, started, startStates, startResults, cancellationToken);
            else if (_preferLane)
            {
                progressed = TryAdvanceLane(cancellationToken);
                if (progressed) _preferLane = false;
                else
                    progressed = TryAdvanceFrontier(budget, started, startStates, startResults, cancellationToken);
            }
            else
            {
                progressed = TryAdvanceFrontier(budget, started, startStates, startResults, cancellationToken);
                if (!progressed)
                {
                    progressed = TryAdvanceLane(cancellationToken);
                    if (progressed) _preferLane = false;
                }
            }
            if (!progressed) break;
        }

        // A structural result at the result boundary must still receive its
        // exact ordered proof whenever this slice has an ordered/time allowance.
        while (_pending.Count > 0 &&
            _orderedCalls - startOrdered < budget.OrderedVerificationQuantum &&
            Stopwatch.GetElapsedTime(started) < budget.TimeQuantum)
        {
            cancellationToken.ThrowIfCancellationRequested();
            VerifyNext(pool, evaluatedGameplayPathKeys, pathVerified, cancellationToken);
        }
    }

    private List<HeuristicPortfolioLane> CreateLanes(PieceFlowAnalysis flow)
    {
        var all = flow.Plans
            .Where(plan => plan.TotalPieceCount is >= 2 and <= 7 &&
                plan.TotalPieceCount <= _request.SearchOptions.MaxTotalPieces)
            .GroupBy(PlanIdentity, StringComparer.Ordinal)
            .Select(static group => group.First())
            .ToArray();
        _plansConsidered = all.Length;
        var selected = all.GroupBy(static plan => plan.TotalPieceCount)
            .SelectMany(group => group
                .OrderBy(plan => Mix(RootSeed ^ HashPlan(plan)))
                .ThenBy(PlanIdentity, StringComparer.Ordinal)
                .Take(_options.MaxPlansPerDepth))
            .ToArray();
        _plansNotSelected = all.Length - selected.Length;
        var byDepth = selected.GroupBy(static plan => plan.TotalPieceCount)
            .ToDictionary(static group => group.Key, static group => group.ToArray());
        var depths = byDepth.Keys.Order().ToArray();
        if (depths.Length == 0) return [];
        Rotate(depths, (int)(RootSeed % (uint)depths.Length));
        var lanes = new List<HeuristicPortfolioLane>();
        var maximumPlans = byDepth.Values.Max(static plans => plans.Length);
        for (var planIndex = 0; planIndex < maximumPlans; planIndex++)
        foreach (var depth in depths)
        {
            if (planIndex >= byDepth[depth].Length) continue;
            var plan = byDepth[depth][planIndex];
            var clears = new[] { 3, 2, 1 }
                .Where(clear => clear >= _request.SearchOptions.MinimumLineClearCount)
                .ToArray();
            if (clears.Length == 0) continue;
            Rotate(clears, (int)(Mix(RootSeed ^ (uint)depth ^ (uint)planIndex) % (uint)clears.Length));
            foreach (var clear in clears)
                lanes.Add(new HeuristicPortfolioLane(plan, clear, HashPlan(plan)));
        }
        return lanes;
    }

    private bool TryAdvanceLane(CancellationToken cancellationToken)
    {
        if (_lanes.Count == 0) return false;
        for (var scan = 0; scan < _lanes.Count; scan++)
        {
            var lane = _lanes[_nextLane];
            _nextLane = (_nextLane + 1) % _lanes.Count;
            if (lane.IsFinished) continue;

            if (lane.Ready.Count > 0)
            {
                if (_frontiers.Count >= _options.MaxActiveFrontiers) return false;
                var selected = lane.Ready.Dequeue();
                var binding = new GoalPlanBinding(
                    selected.Goal.Geometry,
                    Array.AsReadOnly(new[] { lane.Plan }));
                var cursor = new GoalFamilySearchCursor(
                    _request.InitialBoard,
                    [binding],
                    _request.StructuralBudget,
                    _catalog,
                    _request.SearchOptions.RequireConstructionRelevance);
                _frontiers.Enqueue(new HeuristicPortfolioFrontier(lane, selected, cursor));
                return true;
            }

            if (lane.NoMoreSampling)
            {
                lane.IsFinished = true;
                continue;
            }

            lane.Enumerator ??= _goalGenerator.GenerateProgressively(
                _request.InitialBoard,
                lane.Plan,
                _request.MovementRules,
                _request.SpinRules,
                lane.ClearCount,
                _lifetime.Token).GetEnumerator();
            if (lane.Window is null)
            {
                lane.Window = new HeuristicSamplingWindow(_options.GoalReservoirSize, lane.ClearCount, lane.NextQueue);
                _queueCounters.Select(lane.Window.Queue);
            }

            cancellationToken.ThrowIfCancellationRequested();
            var hasNext = lane.Enumerator.MoveNext();
            _goalSteps++;
            lane.Counters.Advances++;
            lane.Counters.States++;
            _queueCounters.Add(lane.Window.Queue, states: 1);
            if (!hasNext)
            {
                CompleteWindow(lane, sourceExhausted: true);
                return true;
            }

            lane.Window.Steps++;
            if (lane.Enumerator.Current is { } goal)
            {
                _goalsConsidered++;
                lane.Window.GoalsSeen++;
                if (lane.Window.Consider(CreateSample(lane, goal, lane.RestartIndex, cancellationToken)))
                    _reservoirReplacements++;
            }
            if (lane.Window.Steps >= _options.GoalLookaheadSteps)
                CompleteWindow(lane, sourceExhausted: false);
            return true;
        }
        return false;
    }

    private void CompleteWindow(HeuristicPortfolioLane lane, bool sourceExhausted)
    {
        var window = lane.Window ?? throw new InvalidOperationException("Missing sampling window.");
        var restart = lane.RestartIndex++;
        _restartsStarted++;
        _restartWindowsCompleted++;
        var chosen = new List<HeuristicSelectedGoal>();
        var selectedKeys = new HashSet<HeuristicGoalKey>();
        for (var index = 0; index < _options.GoalsPerRestart; index++)
        {
            var queue = lane.TakeQueue();
            if (window.Best(queue, selectedKeys) is not { } sample) break;
            selectedKeys.Add(sample.Key);
            chosen.Add(new(sample.Goal, restart, queue));
        }
        foreach (var selected in chosen) lane.Ready.Enqueue(selected);
        _goalsSelected += chosen.Count;
        _goalsNotSelected += Math.Max(0, window.GoalsSeen - chosen.Count);
        lane.Window = null;

        if (sourceExhausted)
        {
            lane.Enumerator?.Dispose();
            lane.Enumerator = null;
            lane.NoMoreSampling = true;
        }
        else if (lane.RestartIndex >= _options.MaxRestartsPerLane)
        {
            lane.Enumerator?.Dispose();
            lane.Enumerator = null;
            lane.NoMoreSampling = true;
            _goalFrontiersDropped++;
        }
    }

    private bool TryAdvanceFrontier(
        SearchSliceBudget outerBudget,
        long started,
        long startStates,
        long startResults,
        CancellationToken cancellationToken)
    {
        if (_frontiers.Count == 0) return false;
        var frontier = _frontiers.Peek();
        var restartStateAllowance =
            _options.StructuralStatesPerRestart - frontier.States;
        var restartResultAllowance =
            _options.StructuralResultsPerRestart - frontier.Results;
        if (restartStateAllowance <= 0 || restartResultAllowance <= 0)
        {
            DropFrontier(frontier);
            _frontiers.Dequeue();
            _frontierQuantumActive = false;
            _preferLane = true;
            return true;
        }
        var outerStateAllowance =
            outerBudget.StructuralStateQuantum - (States - startStates);
        var outerResultAllowance =
            outerBudget.StructuralResultQuantum - (int)Math.Min(
                int.MaxValue,
                _structuralResults - startResults);
        var timeAllowance =
            outerBudget.TimeQuantum - Stopwatch.GetElapsedTime(started);
        if (outerStateAllowance <= 0 || outerResultAllowance <= 0 ||
            timeAllowance <= TimeSpan.Zero)
            return false;
        if (!_frontierQuantumActive)
        {
            frontier.QuantumRemaining = _options.FrontierStateQuantum;
            _frontierQuantumActive = true;
            _preferLane = false;
            _queueCounters.Select(frontier.Selected.Queue);
        }
        var stateAllowance = Math.Min(
            frontier.QuantumRemaining,
            Math.Min(restartStateAllowance, outerStateAllowance));
        var resultAllowance = Math.Min(
            restartResultAllowance,
            outerResultAllowance);

        var beforeStates = frontier.Cursor.Diagnostics.LineFillStates +
            frontier.Cursor.Diagnostics.ScaffoldStates;
        StructuralSliceResult slice;
        try
        {
            slice = frontier.Cursor.Advance(
                new SearchSliceBudget(
                    timeAllowance,
                    stateAllowance,
                    resultAllowance,
                    1),
                cancellationToken);
        }
        finally
        {
            frontier.Lane.Counters.Advances++;
            var afterStates = frontier.Cursor.Diagnostics.LineFillStates +
                frontier.Cursor.Diagnostics.ScaffoldStates;
            var charged = Math.Max(0, afterStates - beforeStates);
            frontier.States = SaturatingAdd(frontier.States, charged);
            _structuralStates = SaturatingAdd(_structuralStates, charged);
            frontier.Lane.Counters.States =
                SaturatingAdd(frontier.Lane.Counters.States, charged);
            frontier.QuantumRemaining = Math.Max(0, frontier.QuantumRemaining - charged);
            _queueCounters.Add(frontier.Selected.Queue, states: charged);
        }

        frontier.Results += slice.Constructions.Count;
        _structuralResults += slice.Constructions.Count;
        frontier.Lane.Counters.Results += slice.Constructions.Count;
        _queueCounters.Add(frontier.Selected.Queue, results: slice.Constructions.Count);
        foreach (var bound in slice.BoundConstructions)
        {
            foreach (var plan in bound.Binding.CompatiblePlans)
            {
                var goal = bound.Binding.FullGoal(plan);
                var key = new HeuristicOrderedCandidateKey(
                    HeuristicGoalKey.From(goal),
                    PlanIdentity(plan),
                    bound.Construction.StableKey);
                if (!_scheduled.Add(key))
                {
                    _duplicateStructural++;
                    continue;
                }
                if (frontier.OrderedScheduled >= _options.OrderedVerificationsPerRestart)
                {
                    _orderedDropped++;
                    continue;
                }
                frontier.OrderedScheduled++;
                _pending.Enqueue(new HeuristicPendingCandidate(
                    frontier.Lane,
                    frontier.Selected.RestartIndex,
                    goal,
                    bound.Construction,
                    frontier.Selected.Queue));
            }
        }

        if (frontier.Cursor.IsComplete)
        {
            _structuralCompleted++;
            _frontiers.Dequeue();
            _frontierQuantumActive = false;
            _preferLane = true;
            return true;
        }
        if (frontier.States >= _options.StructuralStatesPerRestart ||
            frontier.Results >= _options.StructuralResultsPerRestart)
        {
            DropFrontier(frontier);
            _frontiers.Dequeue();
            _frontierQuantumActive = false;
            _preferLane = true;
            return true;
        }
        if (frontier.QuantumRemaining == 0)
        {
            _frontiers.Dequeue();
            _frontiers.Enqueue(frontier);
            _frontierQuantumActive = false;
            _preferLane = true;
        }
        return true;
    }

    private void DropFrontier(HeuristicPortfolioFrontier frontier)
    {
        _structuralDropped++;
        frontier.Lane.DroppedFrontiers++;
    }

    private void VerifyNext(
        CandidatePool pool,
        ISet<string> evaluated,
        Action<RankedTerminalPath> pathVerified,
        CancellationToken cancellationToken)
    {
        var pending = _pending.Peek();
        _orderedCalls++;
        pending.Lane.Counters.Ordered++;
        _queueCounters.Add(pending.Queue, ordered: 1);
        var verified = _verifier.VerifyWithOptions(
            _request.InitialBoard,
            pending.Goal,
            pending.Construction.Placements,
            pending.Goal.PieceFlowPlan,
            _request.MovementRules,
            _request.SpinRules,
            new OrderedVerificationOptions(
                _request.SearchOptions.RequireConstructionRelevance),
            _reachability,
            cancellationToken);
        _pending.Dequeue();
        var provenance = new CandidateProvenance(
            CandidateGeneratorKind.HeuristicPortfolio,
            ConstructionPolicy.StrictRelevant,
            RootSeed,
            pending.RestartIndex);
        foreach (var construction in verified.Constructions)
        {
            _exactVerified++;
            _queueCounters.Add(pending.Queue, exactVerified: 1);
            if (construction.ActualClearCount < _request.SearchOptions.MinimumLineClearCount) continue;
            if (!evaluated.Add(construction.GameplayPathKey))
            {
                _duplicateGameplay++;
                pool.AddProvenance(construction.GameplayPathKey, provenance);
                continue;
            }
            var path = _parity.Evaluate(
                construction,
                _request.KnownEventAxisColumn).WithProvenance(provenance);
            pool.Add(path);
            _firstMoves.Add(path.FirstMove);
            var newFirst = _knownFirstMoves.Add(path.FirstMove) ? 1 : 0;
            pending.Lane.Counters.NewFirstMoves += newFirst;
            _queueCounters.Add(pending.Queue, newPaths: 1, newFirstMoves: newFirst);
            _newPaths++;
            pending.Lane.Counters.NewPaths++;
            pathVerified(path);
        }
    }

    private HeuristicGoalSample CreateSample(HeuristicPortfolioLane lane, TSpinGoal goal, int restartIndex, CancellationToken token)
    {
        var key = HeuristicGoalKey.From(goal);
        var hints = _hints.Create(goal, token) with
        { FirstMoveNovelty = (int)Math.Min(int.MaxValue, lane.Counters.NewFirstMoves) };
        var ticket = Mix(
            RootSeed ^
            lane.PlanHash ^
            StableGoalHash(key) ^
            unchecked((ulong)(uint)restartIndex * 0x9E3779B97F4A7C15UL));
        return new HeuristicGoalSample(goal, key, hints, ticket, _goalsConsidered);
    }


    private long EstimatedScheduledBytes()
    {
        var total = 0L;
        foreach (var key in _scheduled)
            total = SaturatingAdd(total, 768L +
                (key.Plan.Length + key.PlacementSet.Length) * 2L);
        return total;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _lifetime.Cancel();
        foreach (var lane in _lanes) lane.Enumerator?.Dispose();
        _lanes.Clear(); _frontiers.Clear(); _pending.Clear(); _scheduled.Clear();
        _firstMoves.Clear(); _knownFirstMoves.Clear();
        _lifetime.Dispose();
    }




}
