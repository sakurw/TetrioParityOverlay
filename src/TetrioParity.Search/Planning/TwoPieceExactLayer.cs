using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Exhaustive known-flow scope: one arbitrary legal setup lock, then a clearing
/// T-spin. No structural relevance, goal sampling, envelope or beam pruning.
/// A Core BFS is atomic; a soft time slice may overrun by one finite BFS call.
/// Cancellation never advances the unfinished plan/lock cursor.
/// </summary>
public sealed class TwoPieceExactLayer
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly PieceFlowPlan[] _plans;
    private readonly SearchReachabilityCache _cache;
    private readonly ISearchReachableLockEnumerator _reachability;
    private readonly ILockedPlacementSimulator _simulator = new LockedPlacementSimulator();
    private readonly ITSpinRuleEvaluator _spinEvaluator = new TSpinRuleEvaluator();
    private readonly IOrderedParityEvaluator _parityEvaluator = new OrderedParityEvaluator();
    private readonly HashSet<string> _emittedKeys = new(StringComparer.Ordinal);
    private readonly HashSet<FirstMoveKey> _firstMoves = [];
    private ReachabilityEnumeration? _setupEnumeration;
    private ReachabilityEnumeration? _terminalEnumeration;
    private ReachableLockPose? _pendingSetup;
    private SearchBoard _beforeTerminal;
    private BoardSnapshot? _beforeTerminalSnapshot;
    private int _planIndex, _setupIndex, _terminalIndex;

    public TwoPieceExactLayer(GoalDirectedSearchRequest request)
        : this(request, new SearchReachabilityCache(8L * 1024 * 1024)) { }

    internal TwoPieceExactLayer(GoalDirectedSearchRequest request, SearchReachabilityCache sharedCache,
        ISearchReachableLockEnumerator? reachability = null)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        _cache = sharedCache ?? throw new ArgumentNullException(nameof(sharedCache));
        _reachability = reachability ?? new SearchBoardReachableLockEnumerator();
        if (!request.MovementRules.IsSupportedTetrioRecognitionProfile || !request.SpinRules.IsSupported)
            throw new ArgumentException("Two-piece exact scope requires supported movement and spin rules.", nameof(request));
        FlowAnalysis = new PieceFlowAnalyzer().Analyze(request.PieceFlow,
            Math.Min(2, request.SearchOptions.MaxTotalPieces));
        _plans = FlowAnalysis.Plans.Where(plan => plan.TotalPieceCount == 2 && plan.TerminalTurnIndex == 1).ToArray();
    }

    /// <summary>Exhaustion of KNOWN plans only; unknown flow scope is reported separately.</summary>
    public bool IsComplete => _planIndex == _plans.Length;
    public PieceFlowAnalysis FlowAnalysis { get; }
    public int PlanCount => _plans.Length;
    /// <summary>Completed BFS queries/setup-lock/terminal-lock work items, not BFS scalar poses.</summary>
    public long States { get; private set; }
    /// <summary>Actual cache-miss BFS attempts, including interrupted attempts.</summary>
    public long ReachabilityCalls { get; private set; }
    public long CacheHits { get; private set; }
    /// <summary>Scalar BFS states in successfully returned cache-miss enumerations.</summary>
    public long ReachableStates { get; private set; }
    public long SetupLocks { get; private set; }
    public long InvalidSetupPrunes { get; private set; }
    public long IntermediateClearPrunes { get; private set; }
    public long TerminalLocks { get; private set; }
    public long RotationEnded { get; private set; }
    public long SpinValid { get; private set; }
    public long SpinValidRoutes { get; private set; }
    public long ClearValid { get; private set; }
    public long ParityEvaluated { get; private set; }
    public long ExactParityCandidates { get; private set; }
    public long EmittedCandidates { get; private set; }
    public long CompletedPlans { get; private set; }
    /// <summary>Completed terminal reachability queries; consumes OrderedVerificationQuantum.</summary>
    public long OrderedVerifications { get; private set; }
    public int DistinctFirstMoves => _firstMoves.Count;
    public TimeSpan Elapsed { get; private set; }
    /// <summary>Conservative cursor/key storage estimate, excluding the shared reachability cache.</summary>
    public long EstimatedMemoryBytes => 4096L + _plans.Length * 256L + _firstMoves.Count * 64L +
        _emittedKeys.Sum(key => 80L + key.Length * 2L) + Estimate(_setupEnumeration) + Estimate(_terminalEnumeration);

    public void Advance(SearchSliceBudget budget, Action<RankedTerminalPath> onCandidate,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(budget);
        ArgumentNullException.ThrowIfNull(onCandidate);
        budget.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        if (IsComplete) return;
        var started = Stopwatch.GetTimestamp();
        var initialStates = States;
        var initialCandidates = EmittedCandidates;
        var initialOrdered = OrderedVerifications;
        try
        {
            while (!IsComplete && States - initialStates < budget.StructuralStateQuantum &&
                   EmittedCandidates - initialCandidates < budget.StructuralResultQuantum &&
                   OrderedVerifications - initialOrdered < budget.OrderedVerificationQuantum &&
                   Stopwatch.GetElapsedTime(started) < budget.TimeQuantum)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_setupEnumeration is null)
                    EnumerateSetup(cancellationToken);
                else if (_pendingSetup is null)
                    VisitSetup(cancellationToken);
                else if (_terminalEnumeration is null)
                    EnumerateTerminal(cancellationToken);
                else
                    VisitTerminal(onCandidate, cancellationToken);
            }
        }
        finally
        {
            Elapsed += Stopwatch.GetElapsedTime(started);
        }
    }

    private void EnumerateSetup(CancellationToken token)
    {
        var result = Enumerate(_request.InitialBoard, _plans[_planIndex].Turns[0].Piece, token);
        token.ThrowIfCancellationRequested();
        _setupEnumeration = result;
        _setupIndex = 0;
        States++;
        if (result.Locks.Count == 0) CompletePlan();
    }

    private void VisitSetup(CancellationToken token)
    {
        var setup = _setupEnumeration!.Locks[_setupIndex];
        var mask = SearchBitboard.Empty;
        foreach (var cell in setup.Pose.Cells) mask = mask.WithCell(cell.X, cell.Y);
        var nextBoard = new SearchBoard(_request.InitialBoard.Occupancy | mask);
        token.ThrowIfCancellationRequested();
        States++;
        SetupLocks++;
        if (setup.Pose.Piece != _plans[_planIndex].Turns[0].Piece ||
            _request.InitialBoard.Occupancy.Intersects(mask))
        {
            InvalidSetupPrunes++;
            CompleteSetup();
        }
        else if (nextBoard.HasFullRows)
        {
            // Even a setup T-spin is a one-piece result, never a two-piece prefix.
            IntermediateClearPrunes++;
            CompleteSetup();
        }
        else
        {
            _pendingSetup = setup;
            // Same exact no-clear rule as OrderedConstructionVerifier: Core BFS
            // has proved this placement, so add its cells and reject any full row.
            // LockedPlacementSimulator is deliberately reserved for terminal T.
            _beforeTerminal = nextBoard;
            _beforeTerminalSnapshot = nextBoard.ToBoardSnapshot();
        }
    }

    private void EnumerateTerminal(CancellationToken token)
    {
        if (!TerminalPrerequisiteRules.IsSatisfiedOnBoard(_plans[_planIndex], _beforeTerminal))
        { InvalidSetupPrunes++; States++; CompleteSetup(); return; }
        var result = Enumerate(_beforeTerminal, CellKind.T, token);
        token.ThrowIfCancellationRequested();
        _terminalEnumeration = result;
        _terminalIndex = 0;
        OrderedVerifications++;
        States++;
        if (result.Locks.Count == 0) CompleteSetup();
    }

    private void VisitTerminal(Action<RankedTerminalPath> onCandidate, CancellationToken token)
    {
        var terminal = _terminalEnumeration!.Locks[_terminalIndex];
        var evaluation = EvaluateTerminal(terminal, token);
        var path = evaluation.Path;
        token.ThrowIfCancellationRequested();
        if (path is not null && !_emittedKeys.Contains(path.GameplayPathKey))
        {
            // Commit the cursor only AFTER successful delivery. An interrupted
            // callback can retry this same verified candidate; it cannot lose it.
            onCandidate(path);
            _emittedKeys.Add(path.GameplayPathKey);
            _firstMoves.Add(path.FirstMove);
            EmittedCandidates++;
            if (path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine) ExactParityCandidates++;
        }
        // Stage counters describe committed terminal work, just like States and
        // TerminalLocks. Evaluation/callback cancellation must not double-count
        // a partially visited terminal when this same cursor is resumed.
        RotationEnded += evaluation.IsRotationEnded ? 1 : 0;
        SpinValid += evaluation.SpinRouteCount > 0 ? 1 : 0;
        SpinValidRoutes += evaluation.SpinRouteCount;
        ClearValid += evaluation.IsClearValid ? 1 : 0;
        ParityEvaluated += path is not null ? 1 : 0;
        States++;
        TerminalLocks++;
        if (++_terminalIndex == _terminalEnumeration.Locks.Count) CompleteSetup();
    }

    private TerminalEvaluation EvaluateTerminal(ReachableLockPose terminal, CancellationToken token)
    {
        if (terminal.Pose.Piece != CellKind.T || !terminal.CanEndWithRotation) return default;
        var routes = new List<OrderedTSpinRoute>();
        foreach (var edge in terminal.RotationEndEdges)
        {
            token.ThrowIfCancellationRequested();
            var spin = _spinEvaluator.Evaluate(new TSpinEvaluationRequest(_beforeTerminalSnapshot!,
                terminal.Pose, lastSuccessfulActionWasRotation: true, _request.SpinRules, edge.KickEvidence));
            if (spin.IsSpin) routes.Add(new OrderedTSpinRoute(edge, spin));
        }
        if (routes.Count == 0) return new(null, true, 0, false);
        var simulation = _simulator.Simulate(_beforeTerminalSnapshot!, CellKind.T,
            terminal.Pose.Cells.Select(static cell => (GridPoint)cell).ToArray());
        if (!simulation.IsValid || simulation.AfterBoard is null || simulation.ClearedRows.Count is < 1 or > 3)
            return new(null, true, routes.Count, false);
        token.ThrowIfCancellationRequested();
        var orderedRoutes = routes.OrderByDescending(route => route.SpinRuleResult.Classification)
            .ThenBy(route => route.FinalRotationEdge.Kind)
            .ThenBy(route => route.FinalRotationEdge.From.Rotation)
            .ThenBy(route => route.FinalRotationEdge.From.OriginY)
            .ThenBy(route => route.FinalRotationEdge.From.OriginX)
            .ThenBy(route => route.FinalRotationEdge.KickEvidence.OverallAttemptIndex);
        var construction = CreateConstruction(terminal.Pose, orderedRoutes, simulation);
        var path = _parityEvaluator.Evaluate(construction, _request.KnownEventAxisColumn)
            .WithProvenance(CandidateProvenance.TwoPieceExact);
        return new(path, true, routes.Count, true);
    }

    private readonly record struct TerminalEvaluation(RankedTerminalPath? Path,
        bool IsRotationEnded, int SpinRouteCount, bool IsClearValid);

    private VerifiedOrderedConstruction CreateConstruction(PlacementPoseEvidence terminal,
        IEnumerable<OrderedTSpinRoute> routes, LockedPlacementSimulationResult simulation)
    {
        var plan = _plans[_planIndex];
        var setup = _pendingSetup!.Pose;
        var template = new PlacedPieceTemplate(new PieceOccurrence(0, setup.Piece),
            setup.Rotation, setup.OriginX, setup.OriginY);
        var terminalMask = SearchBitboard.Empty;
        foreach (var cell in terminal.Cells) terminalMask = terminalMask.WithCell(cell.X, cell.Y);
        var lines = SearchBitboard.Empty;
        foreach (var row in simulation.ClearedRows)
        for (var x = 0; x < SearchBitboard.Width; x++) lines = lines.WithCell(x, row);
        // This is a description of an already verified physical construction,
        // not a generated structural hypothesis or a relevance assertion.
        var required = lines & _beforeTerminal.Occupancy;
        var core = new TSpinGoalCore(terminal, simulation.ClearedRows, required, required,
            terminalMask, SearchBitboard.Empty, lines | terminalMask);
        var envelope = new AutoConstructionEnvelope(0, SearchBitboard.Width,
            Math.Min(core.FillBottom, Math.Min(setup.Cells.Min(cell => cell.Y), terminal.Cells.Min(cell => cell.Y))),
            Math.Max(core.FillTopExclusive, Math.Max(setup.Cells.Max(cell => cell.Y), terminal.Cells.Max(cell => cell.Y)) + 1));
        var goal = new TSpinGoal(core, envelope, plan, 0, lowerBandAxisColumn: null);
        return new VerifiedOrderedConstruction(OrderedTerminalKind.PlannedGoal, goal,
            [new OrderedPlacementStep(0, plan.Turns[0].HoldAction, setup, template),
             new OrderedPlacementStep(1, plan.Turns[1].HoldAction, terminal, null)],
            _beforeTerminal, routes, simulation);
    }

    private ReachabilityEnumeration Enumerate(SearchBoard board, CellKind piece, CancellationToken token)
    {
        var misses = _cache.Misses;
        var hits = _cache.Hits;
        try
        {
            var result = _cache.GetOrEnumerate(board, piece, _request.MovementRules,
                _reachability, token, out var cacheHit);
            if (!cacheHit) ReachableStates += result.ReachableStateCount;
            return result;
        }
        finally
        {
            ReachabilityCalls += _cache.Misses - misses;
            CacheHits += _cache.Hits - hits;
        }
    }

    private void CompleteSetup()
    {
        _pendingSetup = null;
        _beforeTerminalSnapshot = null;
        _terminalEnumeration = null;
        _terminalIndex = 0;
        if (++_setupIndex == _setupEnumeration!.Locks.Count) CompletePlan();
    }

    private void CompletePlan()
    {
        _setupEnumeration = null;
        _setupIndex = 0;
        _pendingSetup = null;
        _beforeTerminalSnapshot = null;
        _terminalEnumeration = null;
        _terminalIndex = 0;
        _planIndex++;
        CompletedPlans++;
    }

    private static long Estimate(ReachabilityEnumeration? result) => result is null ? 0 :
        256L + result.Locks.Sum(item => 256L + item.RotationEndEdges.Count * 384L);
}
