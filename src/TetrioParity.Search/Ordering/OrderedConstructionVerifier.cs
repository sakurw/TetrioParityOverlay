using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Ordering;

/// <summary>
/// Exhaustively orders one phase-5 placement set under its exact piece-flow
/// plan, then proves every lock with the shared movement and spin rules.
/// </summary>
public sealed class OrderedConstructionVerifier : IOrderedConstructionVerifier
{
    private readonly ISearchReachableLockEnumerator _reachability;
    private readonly ITSpinRuleEvaluator _spinRuleEvaluator;
    private readonly ILockedPlacementSimulator _placementSimulator;

    internal bool UsesDefaultReachability { get; }

    public OrderedConstructionVerifier(
        ISearchReachableLockEnumerator? reachability = null,
        ITSpinRuleEvaluator? spinRuleEvaluator = null,
        ILockedPlacementSimulator? placementSimulator = null)
    {
        UsesDefaultReachability = reachability is null;
        _reachability = reachability ?? new SearchBoardReachableLockEnumerator();
        _spinRuleEvaluator = spinRuleEvaluator ?? new TSpinRuleEvaluator();
        _placementSimulator = placementSimulator ?? new LockedPlacementSimulator();
    }

    public OrderedConstructionResult Verify(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan pieceFlowPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        CancellationToken cancellationToken = default) =>
        VerifyWithOptions(
            initialBoard,
            goal,
            selectedPlacements,
            pieceFlowPlan,
            movementRules,
            spinRules,
            OrderedVerificationOptions.Strict,
            cancellationToken);

    public OrderedConstructionResult VerifyWithOptions(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan pieceFlowPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        OrderedVerificationOptions options,
        CancellationToken cancellationToken = default) =>
        VerifyCore(
            initialBoard,
            goal,
            selectedPlacements,
            pieceFlowPlan,
            movementRules,
            spinRules,
            options,
            sharedReachabilityCache: null,
            cancellationToken);

    internal OrderedConstructionResult Verify(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan pieceFlowPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        SearchReachabilityCache sharedReachabilityCache,
        CancellationToken cancellationToken = default) =>
        VerifyCore(
            initialBoard,
            goal,
            selectedPlacements,
            pieceFlowPlan,
            movementRules,
            spinRules,
            OrderedVerificationOptions.Strict,
            sharedReachabilityCache,
            cancellationToken);

    internal OrderedConstructionResult VerifyWithOptions(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan pieceFlowPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        OrderedVerificationOptions options,
        SearchReachabilityCache sharedReachabilityCache,
        CancellationToken cancellationToken = default) =>
        VerifyCore(
            initialBoard,
            goal,
            selectedPlacements,
            pieceFlowPlan,
            movementRules,
            spinRules,
            options,
            sharedReachabilityCache,
            cancellationToken);

    private OrderedConstructionResult VerifyCore(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan pieceFlowPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        OrderedVerificationOptions options,
        SearchReachabilityCache? sharedReachabilityCache,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(goal);
        ArgumentNullException.ThrowIfNull(selectedPlacements);
        ArgumentNullException.ThrowIfNull(pieceFlowPlan);
        ArgumentNullException.ThrowIfNull(movementRules);
        ArgumentNullException.ThrowIfNull(spinRules);
        ArgumentNullException.ThrowIfNull(options);
        var parkingOccurrenceIds = ValidateInputs(
            goal,
            selectedPlacements,
            pieceFlowPlan,
            options);

        var templates = selectedPlacements
            .OrderBy(static placement => placement.Occurrence.Index)
            .ThenBy(static placement => PracticalRotationOrder.Priority(placement.Rotation))
            .ThenBy(static placement => placement.PlacementKey, StringComparer.Ordinal)
            .ToArray();
        var context = new VerificationContext(
            _reachability,
            _spinRuleEvaluator,
            _placementSimulator,
            movementRules,
            spinRules,
            sharedReachabilityCache,
            cancellationToken);
        var accepted = new Dictionary<string, VerifiedOrderedConstruction>(StringComparer.Ordinal);

        if (initialBoard.HasFullRows)
        {
            context.IntermediateLineClearPrunes++;
            return Result(accepted, context);
        }

        // A preparation T may fire before an impossible later setup; preserve
        // that existing EarlyTerminal contract by leaving those plans fail-open.
        if (templates.All(template => template.Piece != CellKind.T))
        {
            var support = SetupOrderFeasibility.CheckSupport(initialBoard,
                templates.Select(template => template.Mask).ToArray(), cancellationToken);
            context.SupportChecks++;
            context.FeasibilityInconclusive += support.Status == SafeFeasibilityStatus.Inconclusive ? 1 : 0;
            if (support.CanPrune) { context.SupportPrunes++; return Result(accepted, context); }
            var order = SetupOrderFeasibility.CheckPlanSupport(initialBoard, templates, pieceFlowPlan, cancellationToken);
            context.PlanOrderChecks++;
            context.FeasibilityInconclusive += order.Status == SafeFeasibilityStatus.Inconclusive ? 1 : 0;
            if (order.CanPrune) { context.PlanOrderPrunes++; return Result(accepted, context); }
        }

        var frontier = new Dictionary<OrderedStateKey, PrefixState>
        {
            [new OrderedStateKey(0, initialBoard, null)] = new PrefixState([], 1),
        };

        for (var turnIndex = 0; turnIndex < goal.SetupPieceCount && frontier.Count != 0; turnIndex++)
        {
            context.ThrowIfCancellationRequested();
            var turn = pieceFlowPlan.Turns[turnIndex];
            var next = new Dictionary<OrderedStateKey, PrefixState>();
            foreach (var entry in Ordered(frontier))
            {
                context.ThrowIfCancellationRequested();
                context.VisitedStates++;
                var state = entry.Value;
                var reachable = context.Enumerate(entry.Key.Board, turn.Piece);

                for (var templateIndex = 0; templateIndex < templates.Length; templateIndex++)
                {
                    var bit = 1UL << templateIndex;
                    var template = templates[templateIndex];
                    if ((entry.Key.PlacedSubset & bit) != 0 || template.Piece != turn.Piece)
                    {
                        continue;
                    }

                    var matchingLocks = reachable.Locks
                        .Where(item => PoseMask(item.Pose) == template.Mask)
                        .ToArray();
                    if (matchingLocks.Length == 0)
                    {
                        context.UnreachablePlacementPrunes++;
                        continue;
                    }

                    // Only merge AFTER the full SRS reachability proof. Non-T
                    // poses occupying the same four cells leave the same board
                    // and piece flow; their rotation labels need not create
                    // separate first-move frontiers. T retains every pose and
                    // final-rotation edge for early/terminal spin evaluation.
                    var equivalentPoseCount = turn.Piece == CellKind.T ? 1 : matchingLocks.Length;
                    if (equivalentPoseCount > 1)
                    {
                        // Select one representative in place. Do not allocate
                        // sorting pipelines for every (usually empty/single)
                        // template match in the hottest ordering loop.
                        for (var index = 1; index < matchingLocks.Length; index++)
                        {
                            if (ComparePracticalPose(matchingLocks[index].Pose, matchingLocks[0].Pose) < 0)
                                (matchingLocks[0], matchingLocks[index]) = (matchingLocks[index], matchingLocks[0]);
                        }
                    }
                    var representativeCount = matchingLocks.Length / equivalentPoseCount;
                    for (var lockIndex = 0; lockIndex < representativeCount; lockIndex++)
                    {
                        var reachableLock = matchingLocks[lockIndex];
                        context.ThrowIfCancellationRequested();
                        context.PlacementAttempts++;
                        if (entry.Key.Board.Occupancy.Intersects(template.Mask))
                        {
                            continue;
                        }

                        var step = new OrderedPlacementStep(
                            turnIndex,
                            turn.HoldAction,
                            reachableLock.Pose,
                            template)
                        {
                            IsParking = parkingOccurrenceIds.Contains(template.Occurrence.Index),
                        };
                        var nextBoard = new SearchBoard(entry.Key.Board.Occupancy | template.Mask);
                        if (nextBoard.HasFullRows)
                        {
                            context.IntermediateLineClearPrunes++;
                            if (turn.Piece == CellKind.T)
                            {
                                TryAddEarlyTerminal(
                                    initialBoard,
                                    goal,
                                    pieceFlowPlan,
                                    state,
                                    step,
                                    entry.Key.Board,
                                    reachableLock,
                                    accepted,
                                    options.RequireConstructionRelevance,
                                    context);
                            }

                            // Setup clears are never collapsed and continued.
                            continue;
                        }

                        var steps = Append(state.Steps, step);
                        var firstMove = entry.Key.FirstMove ?? ToFirstMove(step);
                        var key = new OrderedStateKey(
                            entry.Key.PlacedSubset | bit,
                            nextBoard,
                            firstMove);
                        AddOrMerge(next, key, new PrefixState(
                            steps, SaturatingMultiply(state.PathMultiplicity, equivalentPoseCount)), context);
                    }
                }
            }

            frontier = next;
        }

        var terminalTurn = pieceFlowPlan.Turns[pieceFlowPlan.TerminalTurnIndex];
        foreach (var entry in Ordered(frontier))
        {
            context.ThrowIfCancellationRequested();
            context.VisitedStates++;
            // A queue-end HOLD plan must survive every possible fresh spawn on
            // this actual setup board before the known held T can be released.
            if (!TerminalPrerequisiteRules.IsSatisfiedOnBoard(pieceFlowPlan, entry.Key.Board))
            { context.UnreachablePlacementPrunes++; continue; }
            var reachable = context.Enumerate(entry.Key.Board, CellKind.T);
            foreach (var reachableLock in reachable.Locks.Where(item =>
                         SamePose(item.Pose, goal.TerminalT)))
            {
                context.TerminalPoseChecks++;
                var terminal = EvaluateTerminal(
                    entry.Key.Board,
                    reachableLock,
                    goal.TargetClearRows,
                    context);
                if (terminal is null)
                {
                    continue;
                }

                context.ReachableTerminalTs++;
                var terminalStep = new OrderedPlacementStep(
                    pieceFlowPlan.TerminalTurnIndex,
                    terminalTurn.HoldAction,
                    reachableLock.Pose,
                    Template: null);
                var steps = Append(entry.Value.Steps, terminalStep);
                if (options.RequireConstructionRelevance &&
                    !IsExactlyRelevant(
                        initialBoard,
                        goal,
                        pieceFlowPlan,
                        OrderedTerminalKind.PlannedGoal,
                        steps,
                        terminal,
                        context))
                {
                    context.RelevancePrunes++;
                    continue;
                }

                AddOutcome(
                    accepted,
                    new VerifiedOrderedConstruction(
                        OrderedTerminalKind.PlannedGoal,
                        goal,
                        steps,
                        entry.Key.Board,
                        terminal.Routes,
                        terminal.Simulation,
                        entry.Value.PathMultiplicity));
            }
        }

        return Result(accepted, context);
    }

    /// <summary>
    /// Phase-5 convenience boundary which also checks that its cached setup
    /// board is exactly the union of the initial board and selected masks.
    /// </summary>
    public OrderedConstructionResult Verify(
        SearchBoard initialBoard,
        TSpinGoal goal,
        StructuralConstruction construction,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(construction);
        var occupied = initialBoard.Occupancy;
        foreach (var placement in construction.Placements)
        {
            occupied |= placement.Mask;
        }

        if (new SearchBoard(occupied) != construction.SetupBoard)
        {
            throw new ArgumentException(
                "The structural setup board does not equal the exact placement union.",
                nameof(construction));
        }

        return Verify(
            initialBoard,
            goal,
            construction.Placements,
            goal.PieceFlowPlan,
            movementRules,
            spinRules,
            cancellationToken);
    }

    private static IEnumerable<KeyValuePair<OrderedStateKey, PrefixState>> Ordered(
        IReadOnlyDictionary<OrderedStateKey, PrefixState> states) => states
        .OrderBy(static entry => entry.Key.FirstMove is { } first
            ? PracticalRotationOrder.Priority(first.Rotation) : -1)
        .ThenBy(static entry => entry.Key.PlacedSubset)
        .ThenBy(static entry => entry.Key.Board.StableHash64)
        .ThenBy(static entry => entry.Key.FirstMove?.UsesHoldBeforePlacement)
        .ThenBy(static entry => entry.Key.FirstMove?.Piece)
        .ThenBy(static entry => entry.Key.FirstMove?.OriginY)
        .ThenBy(static entry => entry.Key.FirstMove?.OriginX);

    private static void TryAddEarlyTerminal(
        SearchBoard initialBoard,
        TSpinGoal goal,
        PieceFlowPlan plan,
        PrefixState state,
        OrderedPlacementStep terminalStep,
        SearchBoard beforeTerminalBoard,
        ReachableLockPose reachableLock,
        IDictionary<string, VerifiedOrderedConstruction> accepted,
        bool requireConstructionRelevance,
        VerificationContext context)
    {
        var terminal = EvaluateTerminal(
            beforeTerminalBoard,
            reachableLock,
            expectedRows: null,
            context);
        if (terminal is null)
        {
            return;
        }

        context.ReachableTerminalTs++;
        var steps = Append(state.Steps, terminalStep);
        if (requireConstructionRelevance &&
            !IsExactlyRelevant(
                initialBoard,
                goal,
                plan,
                OrderedTerminalKind.EarlySetupTSpin,
                steps,
                terminal,
                context))
        {
            context.RelevancePrunes++;
            return;
        }

        var outcome = new VerifiedOrderedConstruction(
            OrderedTerminalKind.EarlySetupTSpin,
            goal,
            steps,
            beforeTerminalBoard,
            terminal.Routes,
            terminal.Simulation,
            state.PathMultiplicity);
        var wasNew = !accepted.ContainsKey(outcome.StableKey);
        AddOutcome(accepted, outcome);
        if (wasNew)
        {
            context.EarlyTerminalCandidates++;
        }
    }

    private static TerminalEvaluation? EvaluateTerminal(
        SearchBoard beforeBoard,
        ReachableLockPose reachableLock,
        IReadOnlyList<int>? expectedRows,
        VerificationContext context)
    {
        if (reachableLock.Pose.Piece != CellKind.T || !reachableLock.CanEndWithRotation)
        {
            return null;
        }

        var placedCells = reachableLock.Pose.Cells
            .Select(static point => new GridPoint(point.X, point.Y))
            .ToArray();
        var simulation = context.Simulate(beforeBoard, placedCells);
        if (!simulation.IsValid || simulation.AfterBoard is null ||
            simulation.ClearedRows.Count is < 1 or > 3)
        {
            return null;
        }

        if (expectedRows is not null &&
            !simulation.ClearedRows.SequenceEqual(expectedRows))
        {
            return null;
        }

        var beforeSnapshot = beforeBoard.ToBoardSnapshot();
        var routes = reachableLock.RotationEndEdges
            .Where(edge =>
                edge.To.Rotation == reachableLock.Pose.Rotation &&
                edge.To.OriginX == reachableLock.Pose.OriginX &&
                edge.To.OriginY == reachableLock.Pose.OriginY)
            .Select(edge => new OrderedTSpinRoute(
                edge,
                context.EvaluateSpin(beforeSnapshot, reachableLock.Pose, edge)))
            .Where(static route => route.SpinRuleResult.IsSpin)
            .Distinct()
            .OrderByDescending(static route => route.SpinRuleResult.Classification)
            .ThenBy(static route => route.FinalRotationEdge.Kind)
            .ThenBy(static route => route.FinalRotationEdge.From.Rotation)
            .ThenBy(static route => route.FinalRotationEdge.From.OriginY)
            .ThenBy(static route => route.FinalRotationEdge.From.OriginX)
            .ThenBy(static route => route.FinalRotationEdge.KickEvidence.OverallAttemptIndex)
            .ToArray();
        return routes.Length == 0
            ? null
            : new TerminalEvaluation(reachableLock.Pose, routes, simulation);
    }

    /// <summary>
    /// Exact construction-minimality pass. A setup template is parking if it
    /// can be omitted from the construction while its turn locks elsewhere,
    /// the remaining templates still have a legal order, and the same terminal
    /// pose still produces an accepted spin with the same actual rows.
    /// </summary>
    private static bool IsExactlyRelevant(
        SearchBoard initialBoard,
        TSpinGoal goal,
        PieceFlowPlan plan,
        OrderedTerminalKind terminalKind,
        IReadOnlyList<OrderedPlacementStep> steps,
        TerminalEvaluation terminal,
        VerificationContext context)
    {
        var terminalStep = steps[^1];
        var setupSteps = steps.Take(steps.Count - 1).ToArray();
        foreach (var removed in setupSteps)
        {
            context.ThrowIfCancellationRequested();
            if (removed.IsParking)
            {
                continue;
            }

            context.RelevanceChecks++;
            var remainingTemplates = setupSteps
                .Where(step => !ReferenceEquals(step, removed))
                .Select(static step => step.Template!)
                .ToArray();

            var reducedBoard = initialBoard;
            var malformedOverlap = false;
            foreach (var template in remainingTemplates)
            {
                if (reducedBoard.Occupancy.Intersects(template.Mask))
                {
                    // Malformed structural input cannot prove redundancy.
                    malformedOverlap = true;
                    break;
                }

                reducedBoard = new SearchBoard(reducedBoard.Occupancy | template.Mask);
            }

            if (malformedOverlap || reducedBoard.HasFullRows)
            {
                continue;
            }

            var expectedRows = terminalKind == OrderedTerminalKind.PlannedGoal
                ? goal.TargetClearRows
                : terminal.Simulation.ClearedRows;
            var reducedTerminal = FindExactTerminal(
                reducedBoard,
                terminalStep.Pose,
                expectedRows,
                context);
            if (reducedTerminal is null)
            {
                continue;
            }

            // Do not require goal.RequiredOccupied here. It contains one
            // generator-selected corner subset; the shared spin evaluator is
            // authoritative if a different valid three-corner set remains.
            var terminalTurnIndex = terminalStep.TurnIndex;
            var canOrderRemaining = false;
            for (var parkedTurn = 0; parkedTurn < terminalTurnIndex; parkedTurn++)
            {
                if (plan.Turns[parkedTurn].Piece != removed.Pose.Piece)
                {
                    continue;
                }

                if (CanOrderWithParkedTurn(
                        initialBoard,
                        remainingTemplates,
                        plan,
                        terminalTurnIndex,
                        parkedTurn,
                        context))
                {
                    canOrderRemaining = true;
                    break;
                }
            }

            if (canOrderRemaining)
            {
                return false;
            }
        }

        return true;
    }

    private static TerminalEvaluation? FindExactTerminal(
        SearchBoard beforeBoard,
        PlacementPoseEvidence terminalPose,
        IReadOnlyList<int> expectedRows,
        VerificationContext context)
    {
        var reachable = context.Enumerate(beforeBoard, CellKind.T);
        foreach (var reachableLock in reachable.Locks.Where(item =>
                     SamePose(item.Pose, terminalPose)))
        {
            var terminal = EvaluateTerminal(beforeBoard, reachableLock, expectedRows, context);
            if (terminal is not null)
            {
                return terminal;
            }
        }

        return null;
    }

    private static bool CanOrderWithParkedTurn(
        SearchBoard initialBoard,
        IReadOnlyList<PlacedPieceTemplate> remainingTemplates,
        PieceFlowPlan plan,
        int terminalTurnIndex,
        int parkedTurn,
        VerificationContext context)
    {
        var templates = remainingTemplates
            .OrderBy(static placement => placement.Occurrence.Index)
            .ThenBy(static placement => placement.PlacementKey, StringComparer.Ordinal)
            .ToArray();
        var frontier = new HashSet<RemovalState> { new(0, initialBoard) };

        for (var turnIndex = 0; turnIndex < terminalTurnIndex && frontier.Count != 0; turnIndex++)
        {
            context.ThrowIfCancellationRequested();
            if (turnIndex == parkedTurn)
            {
                continue;
            }

            var turn = plan.Turns[turnIndex];
            var next = new HashSet<RemovalState>();
            foreach (var state in frontier
                         .OrderBy(static item => item.PlacedSubset)
                         .ThenBy(static item => item.Board.StableHash64))
            {
                var reachable = context.Enumerate(state.Board, turn.Piece);
                for (var templateIndex = 0; templateIndex < templates.Length; templateIndex++)
                {
                    var bit = 1UL << templateIndex;
                    var template = templates[templateIndex];
                    if ((state.PlacedSubset & bit) != 0 || template.Piece != turn.Piece)
                    {
                        continue;
                    }

                    if (!reachable.Locks.Any(item => PoseMask(item.Pose) == template.Mask) ||
                        state.Board.Occupancy.Intersects(template.Mask))
                    {
                        continue;
                    }

                    var nextBoard = new SearchBoard(state.Board.Occupancy | template.Mask);
                    if (!nextBoard.HasFullRows)
                    {
                        next.Add(new RemovalState(state.PlacedSubset | bit, nextBoard));
                    }
                }
            }

            frontier = next;
        }

        var allPlaced = templates.Length == 0 ? 0UL : (1UL << templates.Length) - 1;
        return frontier.Any(state => state.PlacedSubset == allPlaced);
    }

    private static void AddOrMerge(
        IDictionary<OrderedStateKey, PrefixState> target,
        OrderedStateKey key,
        PrefixState incoming,
        VerificationContext context)
    {
        if (!target.TryGetValue(key, out var existing))
        {
            target.Add(key, incoming);
            return;
        }

        context.TranspositionHits++;
        var count = SaturatingAdd(existing.PathMultiplicity, incoming.PathMultiplicity);
        var preferred = string.CompareOrdinal(existing.StableKey, incoming.StableKey) <= 0
            ? existing
            : incoming;
        target[key] = new PrefixState(preferred.Steps, count);
    }

    private static void AddOutcome(
        IDictionary<string, VerifiedOrderedConstruction> accepted,
        VerifiedOrderedConstruction incoming)
    {
        if (!accepted.TryGetValue(incoming.StableKey, out var existing))
        {
            accepted.Add(incoming.StableKey, incoming);
            return;
        }

        var routes = existing.Routes
            .Concat(incoming.Routes)
            .Distinct()
            .OrderByDescending(static route => route.SpinRuleResult.Classification)
            .ThenBy(static route => route.FinalRotationEdge.Kind)
            .ThenBy(static route => route.FinalRotationEdge.From.Rotation)
            .ThenBy(static route => route.FinalRotationEdge.From.OriginY)
            .ThenBy(static route => route.FinalRotationEdge.From.OriginX)
            .ThenBy(static route => route.FinalRotationEdge.KickEvidence.OverallAttemptIndex)
            .ToArray();
        accepted[incoming.StableKey] = new VerifiedOrderedConstruction(
            existing.TerminalKind,
            existing.PlannedGoal,
            existing.Steps,
            existing.BeforeTerminalBoard,
            routes,
            existing.Simulation,
            SaturatingAdd(existing.EquivalentPathCount, incoming.EquivalentPathCount));
    }

    private static OrderedPlacementStep[] Append(
        IReadOnlyList<OrderedPlacementStep> source,
        OrderedPlacementStep value)
    {
        var result = new OrderedPlacementStep[source.Count + 1];
        for (var index = 0; index < source.Count; index++)
        {
            result[index] = source[index];
        }

        result[^1] = value;
        return result;
    }

    private static FirstMoveKey ToFirstMove(OrderedPlacementStep step) => new(
        step.UsesHold,
        step.Pose.Piece,
        step.Pose.Rotation,
        step.Pose.OriginX,
        step.Pose.OriginY);

    private static SearchBitboard PoseMask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in pose.Cells)
        {
            if ((uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height)
            {
                return SearchBitboard.Empty;
            }

            result = result.WithCell(cell.X, cell.Y);
        }

        return result;
    }

    private static bool SamePose(
        PlacementPoseEvidence left,
        PlacementPoseEvidence right) =>
        left.Piece == right.Piece &&
        left.Rotation == right.Rotation &&
        left.OriginX == right.OriginX &&
        left.OriginY == right.OriginY &&
        PoseMask(left) == PoseMask(right);

    private static long SaturatingAdd(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long SaturatingMultiply(long value, int factor) =>
        value > long.MaxValue / factor ? long.MaxValue : value * factor;

    private static int ComparePracticalPose(PlacementPoseEvidence left, PlacementPoseEvidence right)
    {
        var rotation = PracticalRotationOrder.Priority(left.Rotation)
            .CompareTo(PracticalRotationOrder.Priority(right.Rotation));
        if (rotation != 0) return rotation;
        var row = left.OriginY.CompareTo(right.OriginY);
        return row != 0 ? row : left.OriginX.CompareTo(right.OriginX);
    }

    private static OrderedConstructionResult Result(
        IReadOnlyDictionary<string, VerifiedOrderedConstruction> accepted,
        VerificationContext context) => new(
            accepted.Values,
            context.CreateDiagnostics());

    private static IReadOnlySet<int> ValidateInputs(
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan plan,
        OrderedVerificationOptions options)
    {
        if (plan.TerminalTurnIndex != plan.TotalPieceCount - 1 ||
            plan.Turns[^1].Piece != CellKind.T)
        {
            throw new ArgumentException("The ordered plan must end at its terminal T.", nameof(plan));
        }

        if (goal.SetupPieceCount is < 0 or > 6 ||
            selectedPlacements.Count != goal.SetupPieceCount ||
            plan.TerminalTurnIndex != selectedPlacements.Count)
        {
            throw new ArgumentException(
                "The selected placement count must exactly match the plan's setup turns.",
                nameof(selectedPlacements));
        }

        if (goal.PieceFlowPlan.TerminalTurnIndex != plan.TerminalTurnIndex ||
            goal.PieceFlowPlan.TerminalPrerequisite != plan.TerminalPrerequisite ||
            !goal.PieceFlowPlan.Turns.SequenceEqual(plan.Turns))
        {
            throw new ArgumentException("The supplied plan does not match the goal's plan.", nameof(plan));
        }

        for (var index = 0; index < plan.Turns.Count; index++)
        {
            var turn = plan.Turns[index];
            if (turn.TurnIndex != index ||
                !TetrominoGeometry.IsTetromino(turn.Piece) ||
                !Enum.IsDefined(turn.HoldAction))
            {
                throw new ArgumentException("The piece-flow plan contains a malformed turn.", nameof(plan));
            }
        }

        if (selectedPlacements
                .Select(static placement => placement.Occurrence.Index)
                .Distinct()
                .Count() != selectedPlacements.Count)
        {
            throw new ArgumentException("Setup occurrence identities must be unique.", nameof(selectedPlacements));
        }

        var expectedPieces = plan.Turns
            .Take(plan.TerminalTurnIndex)
            .GroupBy(static turn => turn.Piece)
            .ToDictionary(static group => group.Key, static group => group.Count());
        var actualPieces = selectedPlacements
            .GroupBy(static placement => placement.Piece)
            .ToDictionary(static group => group.Key, static group => group.Count());
        if (expectedPieces.Count != actualPieces.Count ||
            expectedPieces.Any(pair =>
                !actualPieces.TryGetValue(pair.Key, out var count) || count != pair.Value))
        {
            throw new ArgumentException(
                "The structural placement multiset does not match the setup piece-flow multiset.",
                nameof(selectedPlacements));
        }

        var suppliedParkingIds = options.ParkingOccurrenceIds?.ToArray() ?? [];
        var parkingIds = suppliedParkingIds.ToHashSet();
        if (parkingIds.Count != suppliedParkingIds.Length || parkingIds.Count > 2)
        {
            throw new ArgumentException(
                "Parking occurrence identities must be unique and contain at most two setup pieces.",
                nameof(options));
        }

        var selectedIds = selectedPlacements
            .Select(static placement => placement.Occurrence.Index)
            .ToHashSet();
        if (parkingIds.Any(id => id < 0 || id >= plan.TerminalTurnIndex || !selectedIds.Contains(id)))
        {
            throw new ArgumentException(
                "Every parking occurrence identity must name a selected setup template.",
                nameof(options));
        }

        return parkingIds;
    }

    private readonly record struct OrderedStateKey(
        ulong PlacedSubset,
        SearchBoard Board,
        FirstMoveKey? FirstMove);

    private readonly record struct RemovalState(ulong PlacedSubset, SearchBoard Board);

    private sealed class PrefixState
    {
        public PrefixState(IReadOnlyList<OrderedPlacementStep> steps, long pathMultiplicity)
        {
            Steps = steps;
            PathMultiplicity = pathMultiplicity;
            StableKey = string.Join(
                '>',
                steps.Select(static step =>
                    $"{step.TurnIndex}:{step.Pose.Piece}:{step.Pose.Rotation}:" +
                    $"{step.Pose.OriginX}:{step.Pose.OriginY}"));
        }

        public IReadOnlyList<OrderedPlacementStep> Steps { get; }

        public long PathMultiplicity { get; }

        public string StableKey { get; }
    }

    private sealed record TerminalEvaluation(
        PlacementPoseEvidence Pose,
        IReadOnlyList<OrderedTSpinRoute> Routes,
        LockedPlacementSimulationResult Simulation);

    private sealed class VerificationContext
    {
        private readonly ISearchReachableLockEnumerator _reachability;
        private readonly ITSpinRuleEvaluator _spinRuleEvaluator;
        private readonly ILockedPlacementSimulator _placementSimulator;
        private readonly MovementRuleProfile _movementRules;
        private readonly SpinRuleProfile _spinRules;
        private readonly SearchReachabilityCache? _sharedReachabilityCache;
        private readonly CancellationToken _cancellationToken;
        private readonly Dictionary<ReachabilityCacheKey, ReachabilityEnumeration> _reachabilityCache = [];

        public VerificationContext(
            ISearchReachableLockEnumerator reachability,
            ITSpinRuleEvaluator spinRuleEvaluator,
            ILockedPlacementSimulator placementSimulator,
            MovementRuleProfile movementRules,
            SpinRuleProfile spinRules,
            SearchReachabilityCache? sharedReachabilityCache,
            CancellationToken cancellationToken)
        {
            _reachability = reachability;
            _spinRuleEvaluator = spinRuleEvaluator;
            _placementSimulator = placementSimulator;
            _movementRules = movementRules;
            _spinRules = spinRules;
            _sharedReachabilityCache = sharedReachabilityCache;
            _cancellationToken = cancellationToken;
        }

        public long VisitedStates { get; set; }

        public long TranspositionHits { get; set; }

        public long ReachabilityEnumerations { get; private set; }

        public long ReachabilityCacheHits { get; private set; }

        public long PlacementAttempts { get; set; }

        public long UnreachablePlacementPrunes { get; set; }

        public long IntermediateLineClearPrunes { get; set; }

        public long TerminalPoseChecks { get; set; }

        public long ReachableTerminalTs { get; set; }

        public long EarlyTerminalCandidates { get; set; }

        public long RelevanceChecks { get; set; }

        public long RelevancePrunes { get; set; }
        public long SupportChecks, SupportPrunes, PlanOrderChecks, PlanOrderPrunes, FeasibilityInconclusive;

        public void ThrowIfCancellationRequested() =>
            _cancellationToken.ThrowIfCancellationRequested();

        public ReachabilityEnumeration Enumerate(SearchBoard board, CellKind piece)
        {
            ThrowIfCancellationRequested();
            var key = new ReachabilityCacheKey(board, piece);
            if (_reachabilityCache.TryGetValue(key, out var cached))
            {
                ReachabilityCacheHits++;
                return cached;
            }

            if (_sharedReachabilityCache is not null)
            {
                var shared = _sharedReachabilityCache.GetOrEnumerate(
                    board,
                    piece,
                    _movementRules,
                    _reachability,
                    _cancellationToken,
                    out var sharedCacheHit);
                _reachabilityCache.Add(key, shared);
                if (sharedCacheHit)
                {
                    ReachabilityCacheHits++;
                }
                else
                {
                    ReachabilityEnumerations++;
                }

                return shared;
            }

            var result = _reachability.Enumerate(
                board,
                piece,
                _movementRules,
                _cancellationToken);
            _reachabilityCache.Add(key, result);
            ReachabilityEnumerations++;
            return result;
        }

        public LockedPlacementSimulationResult Simulate(
            SearchBoard beforeBoard,
            IReadOnlyList<GridPoint> placedCells) =>
            _placementSimulator.Simulate(
                beforeBoard.ToBoardSnapshot(),
                CellKind.T,
                placedCells);

        public TSpinRuleResult EvaluateSpin(
            BoardSnapshot beforeBoard,
            PlacementPoseEvidence pose,
            RotationEndEdge edge) =>
            _spinRuleEvaluator.Evaluate(new TSpinEvaluationRequest(
                beforeBoard,
                pose,
                lastSuccessfulActionWasRotation: true,
                _spinRules,
                edge.KickEvidence));

        public OrderedVerificationDiagnostics CreateDiagnostics() => new(
            VisitedStates,
            TranspositionHits,
            ReachabilityEnumerations,
            ReachabilityCacheHits,
            PlacementAttempts,
            UnreachablePlacementPrunes,
            IntermediateLineClearPrunes,
            TerminalPoseChecks,
            ReachableTerminalTs,
            EarlyTerminalCandidates,
            RelevanceChecks,
            RelevancePrunes)
            { Pruning = new(Inconclusive: FeasibilityInconclusive, SupportChecks: SupportChecks,
                SupportPrunes: SupportPrunes, PieceFlowChecks: PlanOrderChecks, PieceFlowPrunes: PlanOrderPrunes,
                IntermediateClearPrunes: IntermediateLineClearPrunes, RedundancyPrunes: RelevancePrunes) };

        private readonly record struct ReachabilityCacheKey(SearchBoard Board, CellKind Piece);
    }
}
