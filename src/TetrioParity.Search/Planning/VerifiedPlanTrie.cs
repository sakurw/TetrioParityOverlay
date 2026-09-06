using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Exact positive prefix DAG. Setup locks enter canonical full-state nodes,
/// while every ordered witness keeps its own terminal suffix. Terminal clears
/// never become children; every reused suffix is reverified by the new root.
/// </summary>
public sealed class VerifiedPlanTrie
{
    private const long TrieInfrastructureBytes = 1_024;
    private const long NodeEstimatedBytes = 640;
    private const long EdgeEstimatedBytes = 224;
    private const long SuffixEstimatedBytes = 96;
    // Conservatively charge the retained construction, routes, parity and rank
    // graph, not just the reference shared with the bounded candidate pool.
    private const long PathEstimatedBytes = 65_536;

    private readonly GoalDirectedSearchRequest _request;
    private readonly CellKind[] _originalQueue;
    private readonly SearchRuleKey _rules;
    private readonly ConstructionPolicy _policy;
    private readonly Dictionary<VerifiedPlanStateKey, VerifiedPlanNode> _states = [];
    private readonly HashSet<string> _pathKeys = new(StringComparer.Ordinal);
    private long _edges, _sharedPrefixHits, _transpositionHits, _duplicatePaths, _suffixReferences;

    public VerifiedPlanTrie(GoalDirectedSearchRequest request, ConstructionPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!Enum.IsDefined(policy)) throw new ArgumentOutOfRangeException(nameof(policy));
        _request = request;
        _originalQueue = request.PieceFlow.NextQueue.ToArray();
        _rules = SearchRuleKey.Create(request.MovementRules, request.SpinRules);
        _policy = policy;
        var rootState = new VerifiedPlanStateKey(request.InitialBoard, EncodeQueue(_originalQueue),
            NextIndex: 0, request.PieceFlow.CurrentPiece, request.PieceFlow.HeldPiece,
            request.PieceFlow.HoldKnowledge, request.PieceFlow.HoldAvailable, LockedPieceCount: 0,
            request.SearchOptions, _rules, request.Objective, policy);
        Root = new VerifiedPlanNode(rootState);
        _states.Add(rootState, Root);
        EstimatedMemoryBytes = AddSaturated(TrieInfrastructureBytes + NodeEstimatedBytes,
            EstimateStringBytes(rootState.OriginalKnownQueue));
    }

    public VerifiedPlanNode Root { get; }
    public int NodeCount => _states.Count;
    public int PathCount => _pathKeys.Count;
    public long EstimatedMemoryBytes { get; private set; }
    public VerifiedPlanTrieMetrics Metrics => new(_states.Count, _edges, _sharedPrefixHits,
        _transpositionHits, _duplicatePaths, _pathKeys.Count, _suffixReferences);

    public void Add(RankedTerminalPath path)
    {
        ArgumentNullException.ThrowIfNull(path);
        if (_pathKeys.Contains(path.GameplayPathKey))
        { _duplicatePaths = AddSaturated(_duplicatePaths, 1); return; }

        // Validate every step before mutating the positive graph or its counters.
        var transitions = ValidatePath(path);
        _pathKeys.Add(path.GameplayPathKey);
        AddEstimate(PathEstimatedBytes);
        AddEstimate(EstimateStringBytes(path.GameplayPathKey));
        var node = Root;
        AddSuffix(node, path, consumedPlacements: 0);
        foreach (var transition in transitions)
        {
            var existingState = _states.TryGetValue(transition.State, out var child);
            if (!existingState)
            {
                child = new VerifiedPlanNode(transition.State);
                _states.Add(transition.State, child);
                AddEstimate(NodeEstimatedBytes);
            }

            if (node.AddChild(transition.Move, child!))
            {
                _edges = AddSaturated(_edges, 1);
                if (existingState) _transpositionHits = AddSaturated(_transpositionHits, 1);
                AddEstimate(EdgeEstimatedBytes);
            }
            else _sharedPrefixHits = AddSaturated(_sharedPrefixHits, 1);

            AddSuffix(child!, path, transition.ConsumedPlacements);
            node = child!;
        }
    }

    public SearchRootMatch? TryMatch(AuthoritativeSearchLock boundary,
        GoalDirectedSearchRequest nextRequest, ConstructionPolicy policy)
    {
        if (!ExactLockBoundaryMatcher.TryMatch(_request, _policy, boundary, nextRequest,
                policy, out var transition))
            return null;
        var state = Root.State.Advance(boundary.AfterBoard, transition.AfterFlow);
        if (!_states.TryGetValue(state, out var matchedNode)) return null;
        var suffixes = matchedNode.TerminalSuffixes
            .Where(static suffix => suffix.ConsumedPlacements >= 1).ToArray();
        if (suffixes.Length == 0) return null;
        var kind = IsExactRootChild(boundary, transition.HoldAction, matchedNode)
            ? SearchRootMatchKind.ExactChild : SearchRootMatchKind.ExactTransposition;
        return new SearchRootMatch(kind, Array.AsReadOnly(suffixes));
    }

    private PendingTransition[] ValidatePath(RankedTerminalPath path)
    {
        var construction = path.Construction;
        var steps = construction.Steps;
        if (steps.Count == 0 || steps[^1].Pose.Piece != CellKind.T ||
            construction.Routes.Any(route => !string.Equals(
                route.FinalRotationEdge.KickEvidence.MovementProfileId,
                _rules.MovementId, StringComparison.Ordinal)))
            throw new ArgumentException("The verified path does not use this trie's movement context.", nameof(path));

        var plan = construction.PlannedGoal.PieceFlowPlan;
        if (Root.State.CurrentPiece is null && steps.Count == 1)
        {
            ValidateUnknownCurrentImmediateTerminal(path, plan);
            return [];
        }
        if (!TerminalPrerequisiteRules.ValidatePlan(_request.PieceFlow, plan))
            throw new ArgumentException("The verified plan does not match the known root flow.", nameof(path));

        var state = Root.State;
        var transitions = new List<PendingTransition>(steps.Count - 1);
        for (var index = 0; index < steps.Count; index++)
        {
            var step = steps[index];
            if (step.TurnIndex < 0 || step.TurnIndex >= plan.Turns.Count)
                throw new ArgumentException("The verified path is incompatible with the original piece flow.", nameof(path));
            var planned = plan.Turns[step.TurnIndex];
            if (step.TurnIndex != index || planned.TurnIndex != step.TurnIndex ||
                planned.Piece != step.Pose.Piece || planned.HoldAction != step.HoldAction ||
                !Enum.IsDefined(step.Pose.Rotation) ||
                !TryResolvePlacement(state, step.HoldAction, out var flow, out var placement) ||
                placement.Piece != step.Pose.Piece)
                throw new ArgumentException("The verified path is incompatible with the original piece flow.", nameof(path));

            if (index == steps.Count - 1)
            {
                if (state.Board != construction.BeforeTerminalBoard ||
                    index == plan.TerminalTurnIndex && !TerminalPrerequisiteRules.IsSatisfiedOnBoard(plan, state.Board))
                    throw new ArgumentException("The terminal prefix board differs from the verified path.", nameof(path));
                break;
            }

            if (step.Template is null || step.Template.Piece != step.Pose.Piece ||
                !ExactLockBoundaryMatcher.TryCreateMask(step.Pose, out var cells) ||
                cells != step.Template.Mask || state.Board.Occupancy.Intersects(cells))
                throw new ArgumentException("The verified setup step cannot be replayed exactly.", nameof(path));
            var nextBoard = new SearchBoard(state.Board.Occupancy | cells);
            if (nextBoard.HasFullRows)
                throw new ArgumentException("A verified setup step cannot contain an intermediate clear.", nameof(path));
            if (!PieceFlowTransitions.TryAdvanceAfterLock(flow, placement, _originalQueue, out var nextFlow))
            {
                var terminal = steps[^1];
                if (index != steps.Count - 2 ||
                    !TerminalPrerequisiteRules.AllowsQueueEndTransition(plan, index, flow, placement, _originalQueue) ||
                    nextBoard != construction.BeforeTerminalBoard ||
                    !TerminalPrerequisiteRules.IsSatisfiedOnBoard(plan, nextBoard) ||
                    terminal.TurnIndex != plan.TerminalTurnIndex || terminal.Pose.Piece != CellKind.T ||
                    terminal.HoldAction != PieceFlowHoldAction.SwapKnownPiece || terminal.Template is not null ||
                    !Enum.IsDefined(terminal.Pose.Rotation))
                    throw new ArgumentException("The queue-end terminal prerequisite was not exactly proved.", nameof(path));
                // Retain earlier fully known nodes, never invent a final unknown flow state.
                break;
            }
            state = state.Advance(nextBoard, nextFlow);
            transitions.Add(new(new(step.Pose.Piece, step.HoldAction, cells,
                step.Pose.Rotation, step.Pose.OriginX, step.Pose.OriginY),
                state, nextFlow.LockedPieceCount));
        }
        return transitions.ToArray();
    }

    private bool TryResolvePlacement(VerifiedPlanStateKey state, PieceFlowHoldAction action,
        out PieceFlowState flow, out PieceFlowTransitions.PlacementAction placement)
    {
        flow = default;
        placement = default;
        if (state.CurrentPiece is not { } current) return false;
        flow = new(current, state.NextIndex, state.HeldPiece, state.HoldKnowledge,
            state.HoldAvailable, state.LockedPieceCount);
        foreach (var candidate in PieceFlowTransitions.Expand(flow, _originalQueue).Actions)
        {
            if (candidate.HoldAction != action) continue;
            placement = candidate;
            return true;
        }
        return false;
    }

    private void ValidateUnknownCurrentImmediateTerminal(RankedTerminalPath path, PieceFlowPlan plan)
    {
        var construction = path.Construction;
        var step = construction.TerminalStep;
        var publishedActions = ImmediateTSpinLayer.Actions(_request.PieceFlow);
        if (construction.BeforeTerminalBoard != Root.State.Board || step.Template is not null ||
            step.TurnIndex != 0 || plan.Turns.Count != 1 || plan.TerminalTurnIndex != 0 ||
            plan.Turns[0].TurnIndex != 0 || plan.Turns[0].Piece != CellKind.T ||
            plan.Turns[0].HoldAction != step.HoldAction || step.Pose.Piece != CellKind.T ||
            !Enum.IsDefined(step.Pose.Rotation) || !publishedActions.Contains(step.HoldAction))
            throw new ArgumentException(
                "An unknown-CURRENT terminal is not an immediate published HOLD proof.", nameof(path));
    }

    private bool IsExactRootChild(AuthoritativeSearchLock boundary,
        PieceFlowHoldAction action, VerifiedPlanNode expectedChild)
    {
        foreach (var pair in Root.Children)
        {
            var move = pair.Key;
            if (!ReferenceEquals(pair.Value, expectedChild) || move.Piece != boundary.Piece ||
                move.HoldAction != action || move.PlacedCells != boundary.PlacedCells)
                continue;
            if (boundary.Pose is not { } pose || move.Rotation == pose.Rotation &&
                move.OriginX == pose.OriginX && move.OriginY == pose.OriginY)
                return true;
        }
        return false;
    }

    private void AddSuffix(VerifiedPlanNode node, RankedTerminalPath path, int consumedPlacements)
    {
        node.AddSuffix(new(path, consumedPlacements));
        _suffixReferences = AddSaturated(_suffixReferences, 1);
        AddEstimate(SuffixEstimatedBytes);
    }

    private static string EncodeQueue(IEnumerable<CellKind> queue) =>
        new(queue.Select(static piece => (char)piece).ToArray());
    private void AddEstimate(long bytes) => EstimatedMemoryBytes = AddSaturated(EstimatedMemoryBytes, bytes);
    private static long EstimateStringBytes(string value) => AddSaturated(64, MultiplySaturated(value.Length, sizeof(char)));
    private static long AddSaturated(long left, long right) => left > long.MaxValue - right ? long.MaxValue : left + right;
    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0 ? 0 : left > long.MaxValue / right ? long.MaxValue : left * right;
    private readonly record struct PendingTransition(VerifiedMoveKey Move,
        VerifiedPlanStateKey State, int ConsumedPlacements);
}
