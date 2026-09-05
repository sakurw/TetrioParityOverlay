using System.Diagnostics;
using System.Globalization;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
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
/// Deterministic supplementary discovery lane. Its finite restart limits are
/// operational limits only and never constitute an exact coverage proof.
/// </summary>
internal sealed class HeuristicPortfolioWork : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly HeuristicPortfolioOptions _options;
    private readonly SearchReachabilityCache _reachability;
    private readonly PlacementCatalogCache _catalog;
    private readonly TerminalTGoalGenerator _goalGenerator = new();
    private readonly OrderedConstructionVerifier _verifier = new();
    private readonly OrderedParityEvaluator _parity = new();
    private readonly CancellationTokenSource _lifetime = new();
    private readonly List<Lane> _lanes;
    private readonly Queue<Frontier> _frontiers = [];
    private readonly Queue<PendingCandidate> _pending = [];
    private readonly HashSet<OrderedCandidateKey> _scheduled = [];
    private readonly HashSet<FirstMoveKey> _firstMoves = [];
    private readonly string _initialStatus;
    private int _nextLane;
    private bool _preferLane = true;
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
        PlacementCatalogCache sharedCatalog)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        ArgumentNullException.ThrowIfNull(flow);
        _options = (options ?? throw new ArgumentNullException(nameof(options))).Validate();
        _reachability = sharedReachability ?? throw new ArgumentNullException(nameof(sharedReachability));
        _catalog = sharedCatalog ?? throw new ArgumentNullException(nameof(sharedCatalog));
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
    public long EstimatedMemoryBytes => 8192L +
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

        while (!IsExhausted && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_pending.Count > 0 &&
                _orderedCalls - startOrdered < budget.OrderedVerificationQuantum)
            {
                VerifyNext(pool, evaluatedGameplayPathKeys, pathVerified, cancellationToken);
                continue;
            }
            if (States - startStates >= budget.StructuralStateQuantum ||
                _structuralResults - startResults >= budget.StructuralResultQuantum)
                break;

            var progressed = false;
            if (_preferLane)
            {
                progressed = TryAdvanceLane(cancellationToken);
                if (!progressed)
                    progressed = TryAdvanceFrontier(budget, started, startStates, startResults, cancellationToken);
            }
            else
            {
                progressed = TryAdvanceFrontier(budget, started, startStates, startResults, cancellationToken);
                if (!progressed)
                    progressed = TryAdvanceLane(cancellationToken);
            }
            _preferLane = !_preferLane;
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

    private List<Lane> CreateLanes(PieceFlowAnalysis flow)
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
        var lanes = new List<Lane>();
        var maximumPlans = byDepth.Values.Max(static plans => plans.Length);
        for (var planIndex = 0; planIndex < maximumPlans; planIndex++)
        foreach (var depth in depths)
        {
            if (planIndex >= byDepth[depth].Length) continue;
            var plan = byDepth[depth][planIndex];
            var clears = new[] { 3, 2, 1 };
            Rotate(clears, (int)(Mix(RootSeed ^ (uint)depth ^ (uint)planIndex) % 3));
            foreach (var clear in clears)
                lanes.Add(new Lane(plan, clear, HashPlan(plan)));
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
                _frontiers.Enqueue(new Frontier(lane, selected, cursor));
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
            lane.Window ??= new SamplingWindow(_options.GoalReservoirSize);

            cancellationToken.ThrowIfCancellationRequested();
            var hasNext = lane.Enumerator.MoveNext();
            _goalSteps++;
            lane.Counters.Advances++;
            lane.Counters.States++;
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
                if (lane.Window.Consider(CreateSample(lane, goal, lane.RestartIndex)))
                    _reservoirReplacements++;
            }
            if (lane.Window.Steps >= _options.GoalLookaheadSteps)
                CompleteWindow(lane, sourceExhausted: false);
            return true;
        }
        return false;
    }

    private void CompleteWindow(Lane lane, bool sourceExhausted)
    {
        var window = lane.Window ?? throw new InvalidOperationException("Missing sampling window.");
        var restart = lane.RestartIndex++;
        _restartsStarted++;
        _restartWindowsCompleted++;
        var chosen = window.Ordered()
            .Take(_options.GoalsPerRestart)
            .Select(sample => new SelectedGoal(sample.Goal, restart))
            .ToArray();
        foreach (var selected in chosen) lane.Ready.Enqueue(selected);
        _goalsSelected += chosen.Length;
        _goalsNotSelected += Math.Max(0, window.GoalsSeen - chosen.Length);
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
        var stateAllowance = Math.Min(
            _options.FrontierStateQuantum,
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
        }

        _frontiers.Dequeue();
        frontier.Results += slice.Constructions.Count;
        _structuralResults += slice.Constructions.Count;
        frontier.Lane.Counters.Results += slice.Constructions.Count;
        foreach (var bound in slice.BoundConstructions)
        {
            foreach (var plan in bound.Binding.CompatiblePlans)
            {
                var goal = bound.Binding.FullGoal(plan);
                var key = new OrderedCandidateKey(
                    ExactGoalKey.From(goal),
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
                _pending.Enqueue(new PendingCandidate(
                    frontier.Lane,
                    frontier.Selected.RestartIndex,
                    goal,
                    bound.Construction));
            }
        }

        if (frontier.Cursor.IsComplete)
        {
            _structuralCompleted++;
            return true;
        }
        if (frontier.States >= _options.StructuralStatesPerRestart ||
            frontier.Results >= _options.StructuralResultsPerRestart)
        {
            DropFrontier(frontier);
            return true;
        }
        _frontiers.Enqueue(frontier);
        return true;
    }

    private void DropFrontier(Frontier frontier)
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
            _newPaths++;
            pending.Lane.Counters.NewPaths++;
            pathVerified(path);
        }
    }

    private GoalSample CreateSample(Lane lane, TSpinGoal goal, int restartIndex)
    {
        var key = ExactGoalKey.From(goal);
        var missing = (goal.RequiredOccupied & ~_request.InitialBoard.Occupancy).OccupiedCount;
        var compactness = goal.Envelope.Width * goal.Envelope.Height;
        var ticket = Mix(
            RootSeed ^
            lane.PlanHash ^
            StableGoalHash(key) ^
            unchecked((ulong)(uint)restartIndex * 0x9E3779B97F4A7C15UL));
        return new GoalSample(goal, key, missing, compactness, ticket);
    }

    private static ulong DeriveRootSeed(
        GoalDirectedSearchRequest request,
        ulong salt)
    {
        var hash = new StableHasher();
        hash.Add("TetrioParity.HeuristicPortfolio.v1");
        hash.Add(request.InitialBoard.Occupancy);
        hash.Add(request.PieceFlow.CurrentPiece);
        hash.Add(request.PieceFlow.NextQueue.Count);
        foreach (var piece in request.PieceFlow.NextQueue) hash.Add((int)piece);
        hash.Add((int)request.PieceFlow.HoldKnowledge);
        hash.Add(request.PieceFlow.HeldPiece);
        hash.Add(request.PieceFlow.HoldAvailable);
        hash.Add(request.MovementRules.Id);
        hash.Add(request.MovementRules.KickProvider.ProfileId);
        hash.Add(request.MovementRules.Allow180);
        hash.Add(request.MovementRules.SupportsTetrioSpinRecognition);
        hash.Add(TetrominoGeometry.SpawnX);
        hash.Add(TetrominoGeometry.SpawnY);
        foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
        foreach (var from in Enum.GetValues<RotationState>())
        foreach (var to in Enum.GetValues<RotationState>())
        {
            if (from == to) continue;
            hash.Add((int)piece);
            hash.Add((int)from);
            hash.Add((int)to);
            var attempts = request.MovementRules.KickProvider.GetKickAttempts(
                piece,
                from,
                to);
            if (attempts is null)
                throw new NotSupportedException("A kick provider returned a null table.");
            hash.Add(attempts.Count);
            foreach (var attempt in attempts)
            {
                hash.Add(attempt.Offset.X);
                hash.Add(attempt.Offset.Y);
                hash.Add(attempt.OverallAttemptIndex);
                hash.Add(attempt.DirectExcludedIndex);
            }
        }
        hash.Add(request.SpinRules.Id);
        hash.Add((int)request.SpinRules.RecognitionRule);
        hash.Add((int)request.SpinRules.MiniPolicy);
        var upgrades = request.SpinRules.UpgradeRules
            .Select(static rule => rule is null
                ? "<null>"
                : string.Join(
                    ":",
                    rule.MovementProfileId,
                    ((int)rule.Transition.From).ToString(CultureInfo.InvariantCulture),
                    ((int)rule.Transition.To).ToString(CultureInfo.InvariantCulture),
                    rule.DirectExcludedKickIndex.ToString(CultureInfo.InvariantCulture),
                    rule.RequiredOffset.X.ToString(CultureInfo.InvariantCulture),
                    rule.RequiredOffset.Y.ToString(CultureInfo.InvariantCulture)))
            .Order(StringComparer.Ordinal)
            .ToArray();
        hash.Add(upgrades.Length);
        foreach (var upgrade in upgrades) hash.Add(upgrade);
        hash.Add(request.SearchOptions.MaxTotalPieces);
        hash.Add(request.SearchOptions.ResultLimit);
        hash.Add(request.SearchOptions.AllowIntermediateLineClears);
        hash.Add(request.SearchOptions.RequireConstructionRelevance);
        hash.Add(request.SearchOptions.IncludeTSpinZeroAsTerminal);
        hash.Add(request.TopKOptions.ResultLimit);
        hash.Add(request.TopKOptions.AllowParityMaxTieSubsetStop);
        hash.Add(request.TopKOptions.EnableLayerBoundaryTopKCertification);
        hash.Add(request.StructuralBudget.MaxVisitedStates);
        hash.Add(request.StructuralBudget.MaxResults);
        hash.Add(request.StructuralBudget.MaxMemoEntries);
        hash.Add(request.StructuralBudget.EnableMemoization);
        hash.Add(request.KnownEventAxisColumn);
        hash.Add(request.TimeLimit?.Ticks);
        hash.Add((int)request.Objective);
        hash.Add(salt);
        return hash.Finish();
    }

    private static ulong HashPlan(PieceFlowPlan plan)
    {
        var hash = new StableHasher();
        hash.Add(plan.TerminalTurnIndex);
        hash.Add(plan.Turns.Count);
        foreach (var turn in plan.Turns)
        {
            hash.Add(turn.TurnIndex);
            hash.Add((int)turn.Piece);
            hash.Add((int)turn.HoldAction);
        }
        return hash.Finish();
    }

    private static string PlanIdentity(PieceFlowPlan plan) =>
        string.Join(
            ";",
            plan.Turns.Select(static turn => string.Join(
                ":",
                turn.TurnIndex.ToString(CultureInfo.InvariantCulture),
                ((int)turn.Piece).ToString(CultureInfo.InvariantCulture),
                ((int)turn.HoldAction).ToString(CultureInfo.InvariantCulture)))) +
        "|T=" + plan.TerminalTurnIndex.ToString(CultureInfo.InvariantCulture);

    private static ulong StableGoalHash(ExactGoalKey key)
    {
        var hash = new StableHasher();
        hash.Add((int)key.Terminal.Rotation);
        hash.Add(key.Terminal.OriginX);
        hash.Add(key.Terminal.OriginY);
        hash.Add(key.TargetRows);
        hash.Add(key.LineRequired);
        hash.Add(key.RequiredOccupied);
        hash.Add(key.RequiredEmpty);
        hash.Add(key.CornerMask);
        hash.Add(key.CoreMask);
        hash.Add(key.SetupPieces.Packed);
        hash.Add(key.Envelope.MinX);
        hash.Add(key.Envelope.MaxXExclusive);
        hash.Add(key.Envelope.MinY);
        hash.Add(key.Envelope.MaxYExclusive);
        hash.Add(key.MinLineFill);
        hash.Add(key.LowerAxis);
        return hash.Finish();
    }

    private static ulong Mix(ulong value)
    {
        value ^= value >> 30;
        value *= 0xBF58476D1CE4E5B9UL;
        value ^= value >> 27;
        value *= 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }

    private static void Rotate<T>(T[] values, int offset)
    {
        if (values.Length < 2 || offset % values.Length == 0) return;
        offset %= values.Length;
        Array.Reverse(values, 0, offset);
        Array.Reverse(values, offset, values.Length - offset);
        Array.Reverse(values);
    }

    private static long SaturatingAdd(long left, long right) =>
        right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;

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
        _lifetime.Dispose();
    }

    private sealed class Lane(
        PieceFlowPlan plan,
        int clearCount,
        ulong planHash)
    {
        public PieceFlowPlan Plan { get; } = plan;
        public int Depth => Plan.TotalPieceCount;
        public int ClearCount { get; } = clearCount;
        public ulong PlanHash { get; } = planHash;
        public IEnumerator<TSpinGoal?>? Enumerator { get; set; }
        public SamplingWindow? Window { get; set; }
        public Queue<SelectedGoal> Ready { get; } = [];
        public LaneCounters Counters { get; } = new();
        public int RestartIndex { get; set; }
        public long DroppedFrontiers { get; set; }
        public bool NoMoreSampling { get; set; }
        public bool IsFinished { get; set; }
        public long EstimatedMemoryBytes => 2048L +
            (Window?.EstimatedMemoryBytes ?? 0) + Ready.Count * 4096L;
    }

    private sealed class Frontier(
        Lane lane,
        SelectedGoal selected,
        GoalFamilySearchCursor cursor)
    {
        public Lane Lane { get; } = lane;
        public SelectedGoal Selected { get; } = selected;
        public GoalFamilySearchCursor Cursor { get; } = cursor;
        public long States { get; set; }
        public int Results { get; set; }
        public long OrderedScheduled { get; set; }
    }

    private sealed class SamplingWindow(int capacity)
    {
        private readonly List<GoalSample> _reservoir = new(capacity);
        private readonly HashSet<ExactGoalKey> _seen = [];
        public int Steps { get; set; }
        public long GoalsSeen { get; set; }
        public long EstimatedMemoryBytes => 1024L + _reservoir.Count * 4096L +
            _seen.Count * 768L;

        public bool Consider(GoalSample sample)
        {
            if (!_seen.Add(sample.Key)) return false;
            if (_reservoir.Count < capacity)
            {
                _reservoir.Add(sample);
                return false;
            }
            var worst = 0;
            for (var index = 1; index < _reservoir.Count; index++)
                if (GoalSampleComparer.Instance.Compare(
                    _reservoir[worst],
                    _reservoir[index]) < 0)
                    worst = index;
            if (GoalSampleComparer.Instance.Compare(sample, _reservoir[worst]) >= 0)
                return false;
            _reservoir[worst] = sample;
            return true;
        }

        public IEnumerable<GoalSample> Ordered() =>
            _reservoir.Order(GoalSampleComparer.Instance);
    }

    private sealed class GoalSampleComparer : IComparer<GoalSample>
    {
        public static GoalSampleComparer Instance { get; } = new();
        public int Compare(GoalSample? left, GoalSample? right)
        {
            if (ReferenceEquals(left, right)) return 0;
            if (left is null) return 1;
            if (right is null) return -1;
            var result = left.MissingRequired.CompareTo(right.MissingRequired);
            if (result != 0) return result;
            result = left.Compactness.CompareTo(right.Compactness);
            if (result != 0) return result;
            result = left.Ticket.CompareTo(right.Ticket);
            return result != 0 ? result : CompareGoalKeys(left.Key, right.Key);
        }
    }

    private static int CompareGoalKeys(ExactGoalKey left, ExactGoalKey right)
    {
        var result = ((int)left.Terminal.Rotation).CompareTo((int)right.Terminal.Rotation);
        if (result != 0) return result;
        result = left.Terminal.OriginX.CompareTo(right.Terminal.OriginX);
        if (result != 0) return result;
        result = left.Terminal.OriginY.CompareTo(right.Terminal.OriginY);
        if (result != 0) return result;
        result = left.TargetRows.CompareTo(right.TargetRows);
        if (result != 0) return result;
        foreach (var pair in new[]
        {
            (left.LineRequired, right.LineRequired),
            (left.RequiredOccupied, right.RequiredOccupied),
            (left.RequiredEmpty, right.RequiredEmpty),
            (left.CornerMask, right.CornerMask),
            (left.CoreMask, right.CoreMask),
        })
        {
            result = CompareBitboards(pair.Item1, pair.Item2);
            if (result != 0) return result;
        }
        result = left.SetupPieces.Packed.CompareTo(right.SetupPieces.Packed);
        if (result != 0) return result;
        result = left.Envelope.MinX.CompareTo(right.Envelope.MinX);
        if (result != 0) return result;
        result = left.Envelope.MaxXExclusive.CompareTo(right.Envelope.MaxXExclusive);
        if (result != 0) return result;
        result = left.Envelope.MinY.CompareTo(right.Envelope.MinY);
        if (result != 0) return result;
        result = left.Envelope.MaxYExclusive.CompareTo(right.Envelope.MaxYExclusive);
        if (result != 0) return result;
        result = left.MinLineFill.CompareTo(right.MinLineFill);
        return result != 0
            ? result
            : Nullable.Compare(left.LowerAxis, right.LowerAxis);
    }

    private static int CompareBitboards(
        SearchBitboard left,
        SearchBitboard right)
    {
        Span<ulong> leftWords = stackalloc ulong[SearchBitboard.WordCount];
        Span<ulong> rightWords = stackalloc ulong[SearchBitboard.WordCount];
        left.CopyWordsTo(leftWords);
        right.CopyWordsTo(rightWords);
        for (var index = SearchBitboard.WordCount - 1; index >= 0; index--)
        {
            var result = leftWords[index].CompareTo(rightWords[index]);
            if (result != 0) return result;
        }
        return 0;
    }

    private sealed record GoalSample(
        TSpinGoal Goal,
        ExactGoalKey Key,
        int MissingRequired,
        int Compactness,
        ulong Ticket);

    private sealed record SelectedGoal(TSpinGoal Goal, int RestartIndex);

    private sealed record PendingCandidate(
        Lane Lane,
        int RestartIndex,
        TSpinGoal Goal,
        StructuralConstruction Construction);

    private sealed class LaneCounters
    {
        public long Advances;
        public long States;
        public long Results;
        public long Ordered;
        public long NewPaths;
    }

    private readonly record struct OrderedCandidateKey(
        ExactGoalKey Goal,
        string Plan,
        string PlacementSet);

    private readonly record struct ExactGoalKey(
        TerminalPoseKey Terminal,
        ulong TargetRows,
        SearchBitboard LineRequired,
        SearchBitboard RequiredOccupied,
        SearchBitboard RequiredEmpty,
        SearchBitboard CornerMask,
        SearchBitboard CoreMask,
        PieceMultiset SetupPieces,
        AutoConstructionEnvelope Envelope,
        int MinLineFill,
        int? LowerAxis)
    {
        public static ExactGoalKey From(TSpinGoal goal) => new(
            TerminalPoseKey.From(goal.TerminalT),
            goal.TargetClearRows.Aggregate(
                0UL,
                static (rows, row) => rows | (1UL << row)),
            goal.Core.LineRequiredMask,
            goal.RequiredOccupied,
            goal.RequiredEmpty,
            goal.CornerMask,
            goal.CoreMask,
            PieceMultiset.FromPlan(goal.PieceFlowPlan),
            goal.Envelope,
            goal.MinLineFillPieces,
            goal.LowerBandAxisColumn);
    }

    private sealed class StableHasher
    {
        private const ulong Prime = 1099511628211UL;
        private ulong _value = 14695981039346656037UL;

        public void Add(bool value) => Add(value ? 1 : 0);
        public void Add(int value) => Add(unchecked((uint)value));
        public void Add(int? value)
        {
            Add(value.HasValue);
            if (value.HasValue) Add(value.GetValueOrDefault());
        }
        public void Add(long value) => Add(unchecked((ulong)value));
        public void Add(long? value)
        {
            Add(value.HasValue);
            if (value.HasValue) Add(value.GetValueOrDefault());
        }
        public void Add(uint value)
        {
            for (var shift = 0; shift < 32; shift += 8)
                AddByte((byte)(value >> shift));
        }
        public void Add(ulong value)
        {
            for (var shift = 0; shift < 64; shift += 8)
                AddByte((byte)(value >> shift));
        }
        public void Add(CellKind? value)
        {
            Add(value.HasValue);
            if (value.HasValue) Add((int)value.GetValueOrDefault());
        }
        public void Add(string value)
        {
            ArgumentNullException.ThrowIfNull(value);
            var bytes = Encoding.UTF8.GetBytes(value);
            Add(bytes.Length);
            foreach (var item in bytes) AddByte(item);
        }
        public void Add(SearchBitboard value)
        {
            Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
            value.CopyWordsTo(words);
            foreach (var word in words) Add(word);
        }
        public ulong Finish() => Mix(_value);
        private void AddByte(byte value)
        {
            _value ^= value;
            _value *= Prime;
        }
    }
}
