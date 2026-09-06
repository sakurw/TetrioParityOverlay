using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.PieceFlow;

/// <summary>
/// Terminal-only queue boundary. It never invents an unknown CURRENT state,
/// performs a lock, or proves a spin. Consumers must separately verify all
/// ordered locks and call IsSatisfiedOnBoard on the ACTUAL terminal frontier.
/// </summary>
internal static class TerminalPrerequisiteRules
{
    private static readonly CellKind[] Kinds =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];
    private static readonly (SearchBitboard Mask, bool InBounds) AllSpawnCells = CreateSpawnCells();

    /// <summary>
    /// After this legal known placement action is locked, HOLD re-enables and
    /// contains T, but the fresh next CURRENT is beyond the complete known queue.
    /// Action membership is checked; a caller cannot forge the held-T result.
    /// </summary>
    internal static bool CanAppendAfterLock(PieceFlowState beforeLock,
        PieceFlowTransitions.PlacementAction action, IReadOnlyList<CellKind> queue)
    {
        ArgumentNullException.ThrowIfNull(queue);
        if (!WellFormed(beforeLock, queue.Count) || !TetrominoGeometry.IsTetromino(action.Piece) ||
            action.NextIndexAfterHold != queue.Count ||
            action.HoldKnowledgeAfter != HoldKnowledge.KnownPiece || action.HeldPieceAfter != CellKind.T)
            return false;
        return PieceFlowTransitions.Expand(beforeLock, queue).Actions.Contains(action);
    }

    /// <summary>
    /// Allows ONLY the failed advance after the final setup of an explicitly
    /// guarded plan. No earlier missing CURRENT or extra unknown lock is allowed.
    /// The caller's state must have been reached by replaying the known prefix.
    /// </summary>
    internal static bool AllowsQueueEndTransition(PieceFlowPlan plan, int setupTurnIndex,
        PieceFlowState beforeLock, PieceFlowTransitions.PlacementAction action, IReadOnlyList<CellKind> queue)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(queue);
        if (plan.TerminalPrerequisite != PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT ||
            setupTurnIndex < 0 || setupTurnIndex != plan.TerminalTurnIndex - 1 ||
            plan.TerminalTurnIndex != plan.TotalPieceCount - 1 ||
            beforeLock.LockedPieceCount != setupTurnIndex)
            return false;
        var setup = plan.Turns[setupTurnIndex];
        var terminal = plan.Turns[plan.TerminalTurnIndex];
        return setup.TurnIndex == setupTurnIndex && setup.Piece == action.Piece && setup.HoldAction == action.HoldAction &&
            terminal.TurnIndex == plan.TerminalTurnIndex && terminal.Piece == CellKind.T &&
            terminal.HoldAction == PieceFlowHoldAction.SwapKnownPiece &&
            CanAppendAfterLock(beforeLock, action, queue);
    }

    /// <summary>
    /// Validates the complete known lock trace and its precise queue-end
    /// prerequisite. Initial unknown CURRENT is never authorized here.
    /// If new NEXT information makes CURRENT known, rebind to an ordinary plan
    /// instead of silently retaining an obsolete unknown-spawn prerequisite.
    /// </summary>
    internal static bool ValidatePlan(PieceFlowInput input, PieceFlowPlan plan)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(plan);
        if (input.CurrentPiece is not { } current || plan.TerminalTurnIndex != plan.TotalPieceCount - 1 ||
            plan.Turns.Where((turn, index) => turn.TurnIndex != index ||
                !TetrominoGeometry.IsTetromino(turn.Piece) || !Enum.IsDefined(turn.HoldAction)).Any())
            return false;
        var state = new PieceFlowState(current, 0, input.HeldPiece, input.HoldKnowledge, input.HoldAvailable, 0);
        if (!WellFormed(state, input.NextQueue.Count)) return false;
        for (var index = 0; index < plan.TotalPieceCount; index++)
        {
            var turn = plan.Turns[index];
            var actions = PieceFlowTransitions.Expand(state, input.NextQueue).Actions;
            var found = false;
            var selected = default(PieceFlowTransitions.PlacementAction);
            foreach (var action in actions)
                if (action.Piece == turn.Piece && action.HoldAction == turn.HoldAction)
                { selected = action; found = true; break; }
            if (!found) return false;
            if (index == plan.TerminalTurnIndex)
                return turn.Piece == CellKind.T && plan.TerminalPrerequisite == PieceFlowTerminalPrerequisite.None;
            if (!PieceFlowTransitions.TryAdvanceAfterLock(state, selected, input.NextQueue, out var next))
                return AllowsQueueEndTransition(plan, index, state, selected, input.NextQueue);
            state = next;
        }
        return false;
    }

    /// <summary>
    /// Universal fresh-spawn check using exactly Core's spawn geometry,
    /// board bounds and occupancy rule. A held T fitting is NOT sufficient:
    /// every possible unseen kind must survive its own spawn before HOLD.
    /// No input-timing, lock or clear authority is inferred from this predicate.
    /// </summary>
    internal static bool AllFreshSpawnsLegal(SearchBoard beforeTerminal) =>
        AllSpawnCells.InBounds && !beforeTerminal.Occupancy.Intersects(AllSpawnCells.Mask);

    internal static bool IsSatisfiedOnBoard(PieceFlowPlan plan, SearchBoard beforeTerminal)
    {
        ArgumentNullException.ThrowIfNull(plan);
        return plan.TerminalPrerequisite switch
        {
            PieceFlowTerminalPrerequisite.None => true,
            PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT => AllFreshSpawnsLegal(beforeTerminal),
            _ => false,
        };
    }

    private static bool WellFormed(PieceFlowState state, int queueCount) =>
        TetrominoGeometry.IsTetromino(state.Current) && state.NextIndex >= 0 &&
        state.NextIndex <= queueCount && state.LockedPieceCount >= 0 &&
        (state.HoldKnowledge switch
        {
            HoldKnowledge.KnownEmpty or HoldKnowledge.Unknown => state.HeldPiece is null,
            HoldKnowledge.KnownPiece => state.HeldPiece is { } held && TetrominoGeometry.IsTetromino(held),
            _ => false,
        });

    private static (SearchBitboard, bool) CreateSpawnCells()
    {
        var result = SearchBitboard.Empty;
        foreach (var piece in Kinds)
        foreach (var cell in TetrominoGeometry.GetAbsoluteCells(piece, RotationState.Spawn,
            TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY))
        {
            if ((uint)cell.X >= SearchBitboard.Width || (uint)cell.Y >= SearchBitboard.Height) return (default, false);
            result = result.WithCell(cell.X, cell.Y);
        }
        return (result, true);
    }
}
