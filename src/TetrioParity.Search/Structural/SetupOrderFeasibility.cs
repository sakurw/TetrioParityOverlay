using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Structural;

/// <summary>
/// Necessary static lock-order tests for at most six fixed setup placements.
/// They do not prove SRS movement, a terminal spin, or line-clear legality.
/// </summary>
public static class SetupOrderFeasibility
{
    public static SafeFeasibilityResult CheckSupport(SearchBoard initialBoard,
        IReadOnlyList<SearchBitboard> placementMasks, CancellationToken cancellationToken = default,
        long maxStates = 64) => CheckOrder(initialBoard, placementMasks, null, null, cancellationToken, maxStates);

    /// <summary>
    /// Uses an already validated/generated exact plan. HOLD legality itself needs
    /// the initial flow and must be checked with CheckPieceFlow, not guessed here.
    /// Equal-kind occurrence identities remain exchangeable between their turns.
    /// </summary>
    public static SafeFeasibilityResult CheckPlanSupport(SearchBoard initialBoard,
        IReadOnlyList<PlacedPieceTemplate> placements, PieceFlowPlan plan,
        CancellationToken cancellationToken = default, long maxStates = 64)
    {
        ArgumentNullException.ThrowIfNull(placements);
        ArgumentNullException.ThrowIfNull(plan);
        cancellationToken.ThrowIfCancellationRequested();
        if (maxStates < 0) throw new ArgumentOutOfRangeException(nameof(maxStates));
        if (!ValidTemplates(placements) || !ValidPlanShape(plan, placements.Count))
            return new(SafeFeasibilityStatus.Inconclusive, 0);
        return CheckOrder(initialBoard, placements.Select(placement => placement.Mask).ToArray(),
            placements.Select(placement => placement.Piece).ToArray(), plan.Turns,
            cancellationToken, maxStates);
    }

    /// <summary>
    /// DP key includes placed subset and the complete existing PieceFlowState
    /// (CURRENT, NEXT index, HOLD knowledge/content/availability, locked count).
    /// Missing CURRENT/HOLD/NEXT alternatives or resource exhaustion fail open.
    /// </summary>
    public static SafeFeasibilityResult CheckPieceFlow(SearchBoard initialBoard,
        IReadOnlyList<PlacedPieceTemplate> placements, PieceFlowInput input,
        PieceFlowPlan? requiredPlan = null, CancellationToken cancellationToken = default,
        long maxStates = 4096)
    {
        ArgumentNullException.ThrowIfNull(placements);
        ArgumentNullException.ThrowIfNull(input);
        cancellationToken.ThrowIfCancellationRequested();
        var work = new FeasibilityWork(maxStates, cancellationToken);
        if (maxStates == 0 || !ValidTemplates(placements) || input.CurrentPiece is null ||
            requiredPlan is not null && !ValidPlanShape(requiredPlan, placements.Count))
            return work.Result(SafeFeasibilityStatus.Inconclusive);
        var prepared = Prepare(initialBoard, placements.Select(placement => placement.Mask).ToArray(),
            cancellationToken, out var support);
        if (prepared != SafeFeasibilityStatus.Possible) return work.Result(prepared);

        var initial = new FlowSubset(0, new PieceFlowState(input.CurrentPiece.Value, 0,
            input.HeldPiece, input.HoldKnowledge, input.HoldAvailable, 0));
        var frontier = new Queue<FlowSubset>();
        var seen = new HashSet<FlowSubset> { initial };
        frontier.Enqueue(initial);
        var allPlaced = (1 << placements.Count) - 1;
        var unknownAlternative = false;
        while (frontier.Count != 0)
        {
            if (!work.TryVisit()) return work.Result(SafeFeasibilityStatus.Inconclusive);
            var state = frontier.Dequeue();
            var expansion = PieceFlowTransitions.Expand(state.Flow, input.NextQueue);
            unknownAlternative |= expansion.HoldUnknown || expansion.QueueSuffixMissing;
            foreach (var action in expansion.Actions)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (requiredPlan is not null)
                {
                    var turn = requiredPlan.Turns[state.Flow.LockedPieceCount];
                    if (action.Piece != turn.Piece || action.HoldAction != turn.HoldAction) continue;
                }
                if (state.Placed == allPlaced)
                {
                    if (action.Piece == CellKind.T) return work.Result(SafeFeasibilityStatus.Possible);
                    continue;
                }
                for (var index = 0; index < placements.Count; index++)
                {
                    var bit = 1 << index;
                    if ((state.Placed & bit) != 0 || placements[index].Piece != action.Piece ||
                        !support!.CanPlace(index, state.Placed)) continue;
                    if (!PieceFlowTransitions.TryAdvanceAfterLock(state.Flow, action, input.NextQueue, out var nextFlow))
                    {
                        unknownAlternative = true;
                        continue;
                    }
                    var next = new FlowSubset(state.Placed | bit, nextFlow);
                    if (seen.Add(next)) frontier.Enqueue(next);
                }
            }
        }
        return work.Result(unknownAlternative ? SafeFeasibilityStatus.Inconclusive : SafeFeasibilityStatus.Impossible);
    }

    /// <summary>
    /// No intermediate collapse is allowed: a full row in occupied plus cells
    /// guaranteed before the terminal is unavoidable. Nine cells are not a proof.
    /// Do not include the terminal T footprint in unavoidableBeforeTerminal.
    /// </summary>
    public static bool HasForcedIntermediateFullRow(SearchBitboard occupied,
        SearchBitboard unavoidableBeforeTerminal) => new SearchBoard(occupied | unavoidableBeforeTerminal).HasFullRows;

    private static SafeFeasibilityResult CheckOrder(SearchBoard initialBoard,
        IReadOnlyList<SearchBitboard> masks, IReadOnlyList<CellKind>? pieces, IReadOnlyList<PieceTurn>? turns,
        CancellationToken cancellationToken, long maxStates)
    {
        ArgumentNullException.ThrowIfNull(masks);
        cancellationToken.ThrowIfCancellationRequested();
        var work = new FeasibilityWork(maxStates, cancellationToken);
        if (maxStates == 0) return work.Result(SafeFeasibilityStatus.Inconclusive);
        var prepared = Prepare(initialBoard, masks, cancellationToken, out var support);
        if (prepared != SafeFeasibilityStatus.Possible) return work.Result(prepared);
        var allPlaced = (1 << masks.Count) - 1;
        var reachable = new bool[allPlaced + 1];
        reachable[0] = true;
        for (var subset = 0; subset <= allPlaced; subset++)
        {
            if (!reachable[subset]) continue;
            if (!work.TryVisit()) return work.Result(SafeFeasibilityStatus.Inconclusive);
            if (subset == allPlaced) return work.Result(SafeFeasibilityStatus.Possible);
            var turnIndex = BitOperations.PopCount((uint)subset);
            for (var index = 0; index < masks.Count; index++)
            {
                var bit = 1 << index;
                if ((subset & bit) != 0 || !support!.CanPlace(index, subset) ||
                    turns is not null && pieces![index] != turns[turnIndex].Piece) continue;
                reachable[subset | bit] = true;
            }
        }
        return work.Result(SafeFeasibilityStatus.Impossible);
    }

    private static SafeFeasibilityStatus Prepare(SearchBoard initialBoard, IReadOnlyList<SearchBitboard> masks,
        CancellationToken cancellationToken, out SupportGraph? support)
    {
        support = null;
        if (masks.Count > 6 || masks.Any(mask => mask.OccupiedCount != 4)) return SafeFeasibilityStatus.Inconclusive;
        var occupied = initialBoard.Occupancy;
        foreach (var mask in masks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (occupied.Intersects(mask)) return SafeFeasibilityStatus.Impossible;
            occupied |= mask;
        }
        var initial = new bool[masks.Count];
        var dependencies = new int[masks.Count];
        for (var index = 0; index < masks.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var below = SearchBitboard.Empty;
            foreach (var cell in masks[index].GetOccupiedCells())
            {
                initial[index] |= cell.Y == 0;
                if (cell.Y > 0 && !masks[index].IsOccupied(cell.X, cell.Y - 1))
                    below = below.WithCell(cell.X, cell.Y - 1);
            }
            initial[index] |= below.Intersects(initialBoard.Occupancy);
            for (var other = 0; other < masks.Count; other++)
                if (other != index && below.Intersects(masks[other])) dependencies[index] |= 1 << other;
        }
        support = new(initial, dependencies);
        return SafeFeasibilityStatus.Possible;
    }

    private static bool ValidTemplates(IReadOnlyList<PlacedPieceTemplate> placements) => placements.Count <= 6 &&
        placements.All(placement => placement is not null && TetrominoGeometry.IsTetromino(placement.Piece)) &&
        placements.Select(placement => placement.Occurrence.Index).Distinct().Count() == placements.Count;

    private static bool ValidPlanShape(PieceFlowPlan plan, int setupCount) =>
        plan.TerminalTurnIndex == setupCount && plan.TotalPieceCount == setupCount + 1 &&
        plan.Turns.Select((turn, index) => turn.TurnIndex == index && TetrominoGeometry.IsTetromino(turn.Piece) &&
            Enum.IsDefined(turn.HoldAction)).All(valid => valid);

    private sealed class SupportGraph(bool[] initial, int[] dependencies)
    {
        public bool CanPlace(int index, int subset) => initial[index] || (dependencies[index] & subset) != 0;
    }

    private readonly record struct FlowSubset(int Placed, PieceFlowState Flow);
}
