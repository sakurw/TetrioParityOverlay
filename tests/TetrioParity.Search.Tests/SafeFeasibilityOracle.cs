using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

/// <summary>
/// Tiny finite references: Cartesian placement products, literal permutations,
/// and an independent CURRENT/NEXT/HOLD replay. No production feasibility/flow
/// transition, max-flow, SRS or memoization implementation is called here.
/// </summary>
internal static class SafeFeasibilityOracle
{
    internal static bool ExactCoverage(SearchBitboard required, SearchBitboard occupied,
        IReadOnlyList<PieceCoverageDomain> domains)
    {
        return Cover(0, occupied);

        bool Cover(int index, SearchBitboard board)
        {
            if (index == domains.Count) return board.ContainsAll(required);
            foreach (var mask in domains[index].CandidateMasks)
                if (!board.Intersects(mask) && Cover(index + 1, board | mask)) return true;
            return false;
        }
    }

    internal static bool RelaxedCoverage(SearchBitboard required, SearchBitboard occupied,
        IReadOnlyList<PieceCoverageDomain> domains)
    {
        var cells = (required & ~occupied).GetOccupiedCells();
        var allowed = domains.Select(domain => domain.CandidateMasks.Where(mask => !mask.Intersects(occupied)).ToArray()).ToArray();
        var remaining = allowed.Select(masks => masks.Select(mask => cells.Count(cell => mask.IsOccupied(cell.X, cell.Y)))
            .DefaultIfEmpty(0).Max()).ToArray();
        return Assign(0);

        bool Assign(int cellIndex)
        {
            if (cellIndex == cells.Count) return true;
            var cell = cells[cellIndex];
            for (var piece = 0; piece < domains.Count; piece++)
            {
                if (remaining[piece] == 0 || !allowed[piece].Any(mask => mask.IsOccupied(cell.X, cell.Y))) continue;
                remaining[piece]--;
                if (Assign(cellIndex + 1)) return true;
                remaining[piece]++;
            }
            return false;
        }
    }

    internal static bool SupportOrder(SearchBoard initial, IReadOnlyList<SearchBitboard> masks,
        IReadOnlyList<CellKind>? pieces = null, IReadOnlyList<PieceTurn>? turns = null)
    {
        var used = new bool[masks.Count];
        return Place(initial.Occupancy, 0);

        bool Place(SearchBitboard board, int turn)
        {
            if (turn == masks.Count) return true;
            for (var index = 0; index < masks.Count; index++)
            {
                if (used[index] || board.Intersects(masks[index]) ||
                    turns is not null && pieces![index] != turns[turn].Piece) continue;
                var grounded = masks[index].GetOccupiedCells().Any(cell =>
                    cell.Y == 0 || board.IsOccupied(cell.X, cell.Y - 1));
                if (!grounded) continue;
                used[index] = true;
                if (Place(board | masks[index], turn + 1)) return true;
                used[index] = false;
            }
            return false;
        }
    }

    internal static IReadOnlyList<PieceFlowPlan> KnownPlans(PieceFlowInput input, int totalPieces)
    {
        var plans = new List<PieceFlowPlan>();
        if (input.CurrentPiece is null) return plans;
        Visit(input.CurrentPiece.Value, 0, input.HoldKnowledge, input.HeldPiece, input.HoldAvailable, []);
        return plans;

        void Visit(CellKind current, int queueIndex, HoldKnowledge holdKnowledge, CellKind? held,
            bool holdAvailable, PieceTurn[] turns)
        {
            Take(current, PieceFlowHoldAction.None, queueIndex, holdKnowledge, held);
            if (!holdAvailable) return;
            if (holdKnowledge == HoldKnowledge.KnownPiece)
                Take(held!.Value, PieceFlowHoldAction.SwapKnownPiece, queueIndex, HoldKnowledge.KnownPiece, current);
            else if (holdKnowledge == HoldKnowledge.KnownEmpty && queueIndex < input.NextQueue.Count)
                Take(input.NextQueue[queueIndex], PieceFlowHoldAction.StoreCurrentAndTakeNext,
                    queueIndex + 1, HoldKnowledge.KnownPiece, current);

            void Take(CellKind piece, PieceFlowHoldAction holdAction, int afterHoldIndex,
                HoldKnowledge afterHoldKnowledge, CellKind? afterHeld)
            {
                var nextTurns = turns.Append(new PieceTurn(turns.Length, piece, holdAction)).ToArray();
                if (nextTurns.Length == totalPieces)
                {
                    if (piece == CellKind.T) plans.Add(new(nextTurns, totalPieces - 1));
                    return;
                }
                if (afterHoldIndex < input.NextQueue.Count)
                    Visit(input.NextQueue[afterHoldIndex], afterHoldIndex + 1, afterHoldKnowledge,
                        afterHeld, true, nextTurns);
            }
        }
    }

    internal static bool AnyFullRow(SearchBitboard initial, SearchBitboard forced)
    {
        for (var y = 0; y < SearchBitboard.Height; y++)
        {
            var full = true;
            for (var x = 0; x < SearchBitboard.Width; x++)
                full &= initial.IsOccupied(x, y) || forced.IsOccupied(x, y);
            if (full) return true;
        }
        return false;
    }

    internal static string PlanKey(PieceFlowPlan plan) => string.Join(">",
        plan.Turns.Select(turn => $"{turn.TurnIndex}:{turn.Piece}:{turn.HoldAction}"));
}
