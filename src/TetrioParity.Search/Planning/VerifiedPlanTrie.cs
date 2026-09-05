using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>A verified original-root path together with its consumed setup prefix.</summary>
public sealed record VerifiedTerminalSuffix
{
    public VerifiedTerminalSuffix(RankedTerminalPath path, int consumedPlacements)
    {
        Path = path ?? throw new ArgumentNullException(nameof(path));
        if (consumedPlacements < 0 ||
            consumedPlacements >= path.Construction.Steps.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(consumedPlacements));
        }

        Path = path;
        ConsumedPlacements = consumedPlacements;
    }

    public RankedTerminalPath Path { get; }

    public int ConsumedPlacements { get; }
}

/// <summary>One exact state shared by every verified prefix that reaches it.</summary>
public sealed class VerifiedPlanNode
{
    private readonly Dictionary<VerifiedMoveKey, VerifiedPlanNode> _children = [];
    private readonly List<VerifiedTerminalSuffix> _terminalSuffixes = [];
    private readonly ReadOnlyCollection<VerifiedTerminalSuffix> _terminalSuffixView;

    internal VerifiedPlanNode(VerifiedPlanStateKey state)
    {
        State = state;
        _terminalSuffixView = _terminalSuffixes.AsReadOnly();
    }

    public int ChildCount => _children.Count;

    public IReadOnlyList<VerifiedTerminalSuffix> TerminalSuffixes =>
        _terminalSuffixView;

    internal VerifiedPlanStateKey State { get; }

    internal IReadOnlyDictionary<VerifiedMoveKey, VerifiedPlanNode> Children =>
        _children;

    internal bool AddChild(VerifiedMoveKey move, VerifiedPlanNode child)
    {
        if (_children.TryGetValue(move, out var existing))
        {
            if (!ReferenceEquals(existing, child))
            {
                throw new InvalidOperationException(
                    "The same verified move reached two different exact states.");
            }

            return false;
        }

        _children.Add(move, child);
        return true;
    }

    internal void AddSuffix(VerifiedTerminalSuffix suffix) =>
        _terminalSuffixes.Add(suffix);
}

/// <summary>
/// Exact prefix trie with a full-state transposition index. Only setup locks
/// become child nodes; the line-clearing terminal T remains a suffix to be
/// rebound and reverified by the new root session.
/// </summary>
public sealed class VerifiedPlanTrie
{
    private const long TrieInfrastructureBytes = 1_024;
    private const long NodeEstimatedBytes = 640;
    private const long EdgeEstimatedBytes = 224;
    private const long SuffixEstimatedBytes = 96;
    // RankedTerminalPath retains the verified construction, routes, simulation,
    // parity evidence, and ranking graph. Charge the same conservative unit as
    // the bounded candidate pool instead of accounting only for this reference.
    private const long PathEstimatedBytes = 65_536;
    private const double MinimumBoundaryConfidence = 0.70;

    private readonly CellKind[] _originalQueue;
    private readonly TSpinSearchOptions _scope;
    private readonly SearchRuleKey _rules;
    private readonly SearchObjective _objective;
    private readonly ConstructionPolicy _policy;
    private readonly Dictionary<VerifiedPlanStateKey, VerifiedPlanNode> _states = [];
    private readonly HashSet<string> _pathKeys = new(StringComparer.Ordinal);

    public VerifiedPlanTrie(
        GoalDirectedSearchRequest request,
        ConstructionPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!Enum.IsDefined(policy))
        {
            throw new ArgumentOutOfRangeException(nameof(policy));
        }

        _originalQueue = request.PieceFlow.NextQueue.ToArray();
        _scope = request.SearchOptions;
        _rules = SearchRuleKey.Create(request.MovementRules, request.SpinRules);
        _objective = request.Objective;
        _policy = policy;
        var rootState = new VerifiedPlanStateKey(
            request.InitialBoard,
            EncodeQueue(_originalQueue),
            NextIndex: 0,
            request.PieceFlow.CurrentPiece,
            request.PieceFlow.HeldPiece,
            request.PieceFlow.HoldKnowledge,
            request.PieceFlow.HoldAvailable,
            _scope,
            _rules,
            _objective,
            _policy);
        Root = new VerifiedPlanNode(rootState);
        _states.Add(rootState, Root);
        EstimatedMemoryBytes = AddSaturated(
            TrieInfrastructureBytes + NodeEstimatedBytes,
            EstimateStringBytes(rootState.OriginalKnownQueue));
    }

    public VerifiedPlanNode Root { get; }

    public int NodeCount => _states.Count;

    public int PathCount => _pathKeys.Count;

    public long EstimatedMemoryBytes { get; private set; }

    public void Add(RankedTerminalPath path)
    {
        ArgumentNullException.ThrowIfNull(path);
        if (_pathKeys.Contains(path.GameplayPathKey))
        {
            return;
        }

        var transitions = ValidatePath(path);
        _pathKeys.Add(path.GameplayPathKey);
        AddEstimate(PathEstimatedBytes);
        AddEstimate(EstimateStringBytes(path.GameplayPathKey));

        var node = Root;
        node.AddSuffix(new VerifiedTerminalSuffix(path, consumedPlacements: 0));
        AddEstimate(SuffixEstimatedBytes);
        foreach (var transition in transitions)
        {
            if (!_states.TryGetValue(transition.State, out var child))
            {
                child = new VerifiedPlanNode(transition.State);
                _states.Add(transition.State, child);
                AddEstimate(NodeEstimatedBytes);
            }

            if (node.AddChild(transition.Move, child))
            {
                AddEstimate(EdgeEstimatedBytes);
            }

            child.AddSuffix(new VerifiedTerminalSuffix(
                path,
                transition.ConsumedPlacements));
            AddEstimate(SuffixEstimatedBytes);
            node = child;
        }
    }

    public SearchRootMatch? TryMatch(
        AuthoritativeSearchLock boundary,
        GoalDirectedSearchRequest nextRequest,
        ConstructionPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(boundary);
        ArgumentNullException.ThrowIfNull(nextRequest);
        if (!IsTrustedBoundary(boundary) ||
            !IsCompatibleContext(nextRequest, policy) ||
            Root.State.CurrentPiece is null ||
            Root.State.HoldKnowledge == HoldKnowledge.Unknown ||
            nextRequest.PieceFlow.CurrentPiece is null ||
            nextRequest.PieceFlow.HoldKnowledge == HoldKnowledge.Unknown ||
            boundary.BeforeBoard != Root.State.Board ||
            boundary.AfterBoard != nextRequest.InitialBoard ||
            !TryValidatePhysicalTransition(boundary))
        {
            return null;
        }

        var candidates = CompatibleActions(boundary, nextRequest);
        if (candidates.Count != 1)
        {
            // A missing HOLD action is usable only when every authoritative
            // flow fact proves exactly one action. Equal CURRENT/HOLD pieces
            // deliberately remain ambiguous here.
            return null;
        }

        var candidate = candidates[0];
        if (!_states.TryGetValue(candidate.State, out var matchedNode))
        {
            return null;
        }

        var suffixes = matchedNode.TerminalSuffixes
            .Where(static suffix => suffix.ConsumedPlacements >= 1)
            .ToArray();
        if (suffixes.Length == 0)
        {
            return null;
        }

        var kind = IsExactRootChild(boundary, candidate.Action, matchedNode)
            ? SearchRootMatchKind.ExactChild
            : SearchRootMatchKind.ExactTransposition;
        return new SearchRootMatch(kind, Array.AsReadOnly(suffixes));
    }

    private PendingTransition[] ValidatePath(RankedTerminalPath path)
    {
        var construction = path.Construction;
        var steps = construction.Steps;
        if (steps.Count == 0 || steps[^1].Pose.Piece != CellKind.T ||
            construction.Routes.Any(route => !string.Equals(
                route.FinalRotationEdge.KickEvidence.MovementProfileId,
                _rules.MovementId,
                StringComparison.Ordinal)))
        {
            throw new ArgumentException(
                "The verified path does not use this trie's movement context.",
                nameof(path));
        }

        var plan = construction.PlannedGoal.PieceFlowPlan;
        if (Root.State.CurrentPiece is null && steps.Count == 1)
        {
            ValidateUnknownCurrentImmediateTerminal(path, plan);
            return [];
        }

        var state = Root.State;
        var transitions = new List<PendingTransition>(steps.Count - 1);
        for (var index = 0; index < steps.Count; index++)
        {
            var step = steps[index];
            if (step.TurnIndex < 0 || step.TurnIndex >= plan.Turns.Count)
            {
                throw new ArgumentException(
                    "The verified path is incompatible with the original piece flow.",
                    nameof(path));
            }

            var planned = plan.Turns[step.TurnIndex];
            if (step.TurnIndex != index ||
                planned.TurnIndex != step.TurnIndex ||
                planned.Piece != step.Pose.Piece ||
                planned.HoldAction != step.HoldAction ||
                !Enum.IsDefined(step.Pose.Rotation) ||
                !TryResolvePlacement(state, step.HoldAction, out var placement) ||
                placement.Piece != step.Pose.Piece)
            {
                throw new ArgumentException(
                    "The verified path is incompatible with the original piece flow.",
                    nameof(path));
            }

            if (index == steps.Count - 1)
            {
                if (state.Board != construction.BeforeTerminalBoard)
                {
                    throw new ArgumentException(
                        "The terminal prefix board differs from the verified path.",
                        nameof(path));
                }

                break;
            }

            if (step.Template is null ||
                step.Template.Piece != step.Pose.Piece ||
                !TryCreateMask(step.Pose, out var cells) ||
                cells != step.Template.Mask ||
                state.Board.Occupancy.Intersects(cells) ||
                !TryAdvanceFlow(placement, out var nextFlow))
            {
                throw new ArgumentException(
                    "The verified setup step cannot be replayed exactly.",
                    nameof(path));
            }

            var nextBoard = new SearchBoard(state.Board.Occupancy | cells);
            if (nextBoard.HasFullRows)
            {
                throw new ArgumentException(
                    "A verified setup step cannot contain an intermediate clear.",
                    nameof(path));
            }

            state = state with
            {
                Board = nextBoard,
                NextIndex = nextFlow.NextIndex,
                CurrentPiece = nextFlow.CurrentPiece,
                HeldPiece = nextFlow.HeldPiece,
                HoldKnowledge = nextFlow.HoldKnowledge,
                HoldAvailable = nextFlow.HoldAvailable,
            };
            transitions.Add(new PendingTransition(
                new VerifiedMoveKey(
                    step.Pose.Piece,
                    step.HoldAction,
                    cells,
                    step.Pose.Rotation,
                    step.Pose.OriginX,
                    step.Pose.OriginY),
                state,
                ConsumedPlacements: index + 1));
        }

        return transitions.ToArray();
    }

    private void ValidateUnknownCurrentImmediateTerminal(
        RankedTerminalPath path,
        PieceFlowPlan plan)
    {
        var construction = path.Construction;
        var step = construction.TerminalStep;
        var rootFlow = new PieceFlowInput(
            Root.State.CurrentPiece,
            _originalQueue,
            Root.State.HoldKnowledge,
            Root.State.HeldPiece,
            Root.State.HoldAvailable);
        var publishedActions = ImmediateTSpinLayer.Actions(rootFlow);
        if (construction.BeforeTerminalBoard != Root.State.Board ||
            step.Template is not null ||
            step.TurnIndex != 0 ||
            plan.Turns.Count != 1 ||
            plan.TerminalTurnIndex != 0 ||
            plan.Turns[0].TurnIndex != 0 ||
            plan.Turns[0].Piece != CellKind.T ||
            plan.Turns[0].HoldAction != step.HoldAction ||
            step.Pose.Piece != CellKind.T ||
            !Enum.IsDefined(step.Pose.Rotation) ||
            !publishedActions.Contains(step.HoldAction))
        {
            throw new ArgumentException(
                "An unknown-CURRENT terminal is not an immediate published HOLD proof.",
                nameof(path));
        }
    }

    private bool IsCompatibleContext(
        GoalDirectedSearchRequest nextRequest,
        ConstructionPolicy policy) =>
        Enum.IsDefined(policy) &&
        policy == _policy &&
        nextRequest.SearchOptions == _scope &&
        nextRequest.Objective == _objective &&
        SearchRuleKey.Create(
            nextRequest.MovementRules,
            nextRequest.SpinRules) == _rules;

    private static bool IsTrustedBoundary(AuthoritativeSearchLock boundary) =>
        boundary.IsAuthoritative &&
        boundary.HiddenCellsKnown &&
        boundary.ClearedRowCount == 0 &&
        boundary.GarbageRowsAdded == 0 &&
        boundary.PlacementCount == 1 &&
        TetrominoGeometry.IsTetromino(boundary.Piece) &&
        boundary.PlacedCells.OccupiedCount == 4 &&
        (boundary.Confidence is not { } confidence ||
         double.IsFinite(confidence) &&
         confidence is >= MinimumBoundaryConfidence and <= 1);

    private static bool TryValidatePhysicalTransition(
        AuthoritativeSearchLock boundary)
    {
        if (boundary.BeforeBoard.Occupancy.Intersects(boundary.PlacedCells))
        {
            return false;
        }

        var expectedAfter = new SearchBoard(
            boundary.BeforeBoard.Occupancy | boundary.PlacedCells);
        if (expectedAfter != boundary.AfterBoard || expectedAfter.HasFullRows)
        {
            return false;
        }

        if (boundary.Pose is { } supplied)
        {
            return supplied.Piece == boundary.Piece &&
                   Enum.IsDefined(supplied.Rotation) &&
                   PoseMetadataMatchesGeometry(supplied) &&
                   TryCreateMask(supplied, out var poseCells) &&
                   poseCells == boundary.PlacedCells;
        }

        var cells = boundary.PlacedCells.GetOccupiedCells()
            .Select(static cell => new GameplayGridPoint(cell.X, cell.Y))
            .ToArray();
        return TetrominoGeometry.TryResolvePose(
            boundary.Piece,
            cells,
            EvidenceConfidence.GeometryDerived,
            out _);
    }

    private static bool PoseMetadataMatchesGeometry(PlacementPoseEvidence pose)
    {
        var expected = TetrominoGeometry.GetAbsoluteCells(
            pose.Piece,
            pose.Rotation,
            pose.OriginX,
            pose.OriginY);
        return expected.Length == pose.Cells.Count &&
               expected.ToHashSet().SetEquals(pose.Cells);
    }

    private List<ActionCandidate> CompatibleActions(
        AuthoritativeSearchLock boundary,
        GoalDirectedSearchRequest nextRequest)
    {
        IEnumerable<PieceFlowHoldAction> actions;
        if (boundary.HoldAction is { } explicitAction)
        {
            if (!Enum.IsDefined(explicitAction))
            {
                return [];
            }

            actions = [explicitAction];
        }
        else
        {
            actions = Enum.GetValues<PieceFlowHoldAction>();
        }

        var compatible = new List<ActionCandidate>(capacity: 2);
        foreach (var action in actions)
        {
            if (!TryResolvePlacement(Root.State, action, out var placement) ||
                placement.Piece != boundary.Piece ||
                !TryAdvanceFlow(placement, out var nextFlow) ||
                !MatchesNextFlow(nextFlow, nextRequest.PieceFlow))
            {
                continue;
            }

            compatible.Add(new ActionCandidate(
                action,
                Root.State with
                {
                    Board = boundary.AfterBoard,
                    NextIndex = nextFlow.NextIndex,
                    CurrentPiece = nextFlow.CurrentPiece,
                    HeldPiece = nextFlow.HeldPiece,
                    HoldKnowledge = nextFlow.HoldKnowledge,
                    HoldAvailable = nextFlow.HoldAvailable,
                }));
        }

        return compatible;
    }

    private bool MatchesNextFlow(
        FlowAfterLock expected,
        PieceFlowInput actual)
    {
        if (actual.CurrentPiece != expected.CurrentPiece ||
            actual.HeldPiece != expected.HeldPiece ||
            actual.HoldKnowledge != expected.HoldKnowledge ||
            actual.HoldAvailable != expected.HoldAvailable ||
            expected.NextIndex < 0 ||
            expected.NextIndex > _originalQueue.Length)
        {
            return false;
        }

        var remainingKnown = _originalQueue.Length - expected.NextIndex;
        if (actual.NextQueue.Count < remainingKnown)
        {
            return false;
        }

        for (var index = 0; index < remainingKnown; index++)
        {
            if (actual.NextQueue[index] != _originalQueue[expected.NextIndex + index])
            {
                return false;
            }
        }

        // Any cells after the complete old prefix are a trusted newly observed
        // suffix. Existing knowledge is never truncated or overwritten.
        return true;
    }

    private bool IsExactRootChild(
        AuthoritativeSearchLock boundary,
        PieceFlowHoldAction action,
        VerifiedPlanNode expectedChild)
    {
        foreach (var pair in Root.Children)
        {
            var move = pair.Key;
            if (!ReferenceEquals(pair.Value, expectedChild) ||
                move.Piece != boundary.Piece ||
                move.HoldAction != action ||
                move.PlacedCells != boundary.PlacedCells)
            {
                continue;
            }

            if (boundary.Pose is not { } pose ||
                move.Rotation == pose.Rotation &&
                move.OriginX == pose.OriginX &&
                move.OriginY == pose.OriginY)
            {
                return true;
            }
        }

        return false;
    }

    private bool TryAdvanceFlow(
        ResolvedPlacement placement,
        out FlowAfterLock next)
    {
        if ((uint)placement.NextIndexAfterHold >= (uint)_originalQueue.Length)
        {
            next = default;
            return false;
        }

        next = new FlowAfterLock(
            _originalQueue[placement.NextIndexAfterHold],
            placement.NextIndexAfterHold + 1,
            placement.HeldPieceAfter,
            placement.HoldKnowledgeAfter,
            HoldAvailable: true);
        return true;
    }

    private static bool TryResolvePlacementCore(
        VerifiedPlanStateKey state,
        PieceFlowHoldAction action,
        out ResolvedPlacement placement)
    {
        if (state.CurrentPiece is not { } current)
        {
            placement = default;
            return false;
        }

        switch (action)
        {
            case PieceFlowHoldAction.None:
                placement = new ResolvedPlacement(
                    current,
                    state.NextIndex,
                    state.HeldPiece,
                    state.HoldKnowledge);
                return true;

            case PieceFlowHoldAction.SwapKnownPiece
                when state.HoldAvailable &&
                     state.HoldKnowledge == HoldKnowledge.KnownPiece &&
                     state.HeldPiece is { } held:
                placement = new ResolvedPlacement(
                    held,
                    state.NextIndex,
                    current,
                    HoldKnowledge.KnownPiece);
                return true;

            case PieceFlowHoldAction.StoreCurrentAndTakeNext
                when state.HoldAvailable &&
                     state.HoldKnowledge == HoldKnowledge.KnownEmpty:
                // The queue lookup is performed by the caller because it owns
                // the immutable original prefix.
                placement = new ResolvedPlacement(
                    Piece: default,
                    NextIndexAfterHold: state.NextIndex + 1,
                    HeldPieceAfter: current,
                    HoldKnowledgeAfter: HoldKnowledge.KnownPiece);
                return true;

            default:
                placement = default;
                return false;
        }
    }

    private bool TryResolvePlacement(
        VerifiedPlanStateKey state,
        PieceFlowHoldAction action,
        out ResolvedPlacement placement)
    {
        if (!TryResolvePlacementCore(state, action, out placement))
        {
            return false;
        }

        if (action != PieceFlowHoldAction.StoreCurrentAndTakeNext)
        {
            return true;
        }

        if ((uint)state.NextIndex >= (uint)_originalQueue.Length)
        {
            placement = default;
            return false;
        }

        placement = placement with { Piece = _originalQueue[state.NextIndex] };
        return true;
    }

    private static bool TryCreateMask(
        PlacementPoseEvidence pose,
        out SearchBitboard mask)
    {
        mask = SearchBitboard.Empty;
        if (pose.Cells.Count != 4 || pose.Cells.Distinct().Count() != 4)
        {
            return false;
        }

        foreach (var cell in pose.Cells)
        {
            if ((uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height)
            {
                mask = default;
                return false;
            }

            mask = mask.WithCell(cell.X, cell.Y);
        }

        return mask.OccupiedCount == 4;
    }

    private static string EncodeQueue(IEnumerable<CellKind> queue) =>
        new(queue.Select(static piece => (char)piece).ToArray());

    private void AddEstimate(long bytes) =>
        EstimatedMemoryBytes = AddSaturated(EstimatedMemoryBytes, bytes);

    private static long EstimateStringBytes(string value) =>
        AddSaturated(64, MultiplySaturated(value.Length, sizeof(char)));

    private static long AddSaturated(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0 ? 0 :
        left > long.MaxValue / right ? long.MaxValue : left * right;

    private readonly record struct PendingTransition(
        VerifiedMoveKey Move,
        VerifiedPlanStateKey State,
        int ConsumedPlacements);

    private readonly record struct ActionCandidate(
        PieceFlowHoldAction Action,
        VerifiedPlanStateKey State);

    private readonly record struct ResolvedPlacement(
        CellKind Piece,
        int NextIndexAfterHold,
        CellKind? HeldPieceAfter,
        HoldKnowledge HoldKnowledgeAfter);

    private readonly record struct FlowAfterLock(
        CellKind CurrentPiece,
        int NextIndex,
        CellKind? HeldPiece,
        HoldKnowledge HoldKnowledge,
        bool HoldAvailable);
}

internal readonly record struct VerifiedPlanStateKey(
    SearchBoard Board,
    string OriginalKnownQueue,
    int NextIndex,
    CellKind? CurrentPiece,
    CellKind? HeldPiece,
    HoldKnowledge HoldKnowledge,
    bool HoldAvailable,
    TSpinSearchOptions Scope,
    SearchRuleKey Rules,
    SearchObjective Objective,
    ConstructionPolicy Policy);

internal readonly record struct VerifiedMoveKey(
    CellKind Piece,
    PieceFlowHoldAction HoldAction,
    SearchBitboard PlacedCells,
    RotationState Rotation,
    int OriginX,
    int OriginY);
