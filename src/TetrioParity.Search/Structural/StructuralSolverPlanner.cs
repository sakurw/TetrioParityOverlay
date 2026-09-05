using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Structural;

public enum StructuralSolverKind { IndexedDfs, MeetInTheMiddle }

public sealed record StructuralSolverDecision(StructuralSolverKind Kind, string Reason,
    long EstimatedLeftHalves, long EstimatedRightHalves, long EstimatedHalfBytes,
    int? MinimumRequiredCellChoices);

/// <summary>Selection affects work order/cost only; both backends have the same exact scope.</summary>
public sealed class StructuralSolverPlanner
{
    public StructuralSolverDecision Choose(StructuralSearchRequest request, bool enableMitm = true,
        long maxEstimatedHalfBytes = 16L * 1024 * 1024, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (maxEstimatedHalfBytes < 0) throw new ArgumentOutOfRangeException(nameof(maxEstimatedHalfBytes));
        cancellationToken.ThrowIfCancellationRequested();
        if (!enableMitm || request.Goal.SetupPieceCount < 4)
            return new(StructuralSolverKind.IndexedDfs, enableMitm ? "Setup count is zero through three." : "MITM is disabled.", 0, 0, 0, null);
        var context = new StructuralSearchContext(request.Budget, cancellationToken);
        var catalog = new CanonicalPlacementCatalog(request.Board, request.Goal.Envelope,
            request.Goal.RequiredEmpty, context, request.CatalogCache);
        var pieces = request.Goal.Geometry.SetupPieceMultiset;
        var leftRemaining = pieces.Count / 2;
        long left = 1, right = 1;
        foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
        {
            var count = pieces.Get(piece);
            if (count == 0) continue;
            var available = catalog.Get(piece).Count;
            var leftCount = Math.Min(count, leftRemaining);
            leftRemaining -= leftCount;
            left = Multiply(left, ChooseCount(available, leftCount));
            right = Multiply(right, ChooseCount(available, count - leftCount));
        }
        var bytes = Multiply(Add(left, right), 4096);
        int? smallest = null;
        foreach (var cell in (request.Goal.RequiredOccupied & ~request.Board.Occupancy).GetOccupiedCells())
        {
            cancellationToken.ThrowIfCancellationRequested();
            var choices = 0;
            foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
                if (pieces.Get(piece) > 0) choices += catalog.GetCovering(piece, cell.X, cell.Y).Count;
            smallest = Math.Min(smallest ?? int.MaxValue, choices);
        }
        if (smallest is <= 1)
            return new(StructuralSolverKind.IndexedDfs, "A mandatory cell has a forced or empty indexed domain.", left, right, bytes, smallest);
        if (bytes > maxEstimatedHalfBytes)
            return new(StructuralSolverKind.IndexedDfs, "Unpruned half-storage estimate exceeds the frontier allowance.", left, right, bytes, smallest);
        return new(StructuralSolverKind.MeetInTheMiddle, "Four through six setup pieces fit the half-storage allowance.", left, right, bytes, smallest);
    }

    private static long ChooseCount(int available, int count)
    {
        if (count == 0) return 1;
        if (available < count) return 0;
        long result = 1;
        for (var index = 1; index <= count; index++) result = Multiply(result, available - index + 1) / index;
        return result;
    }
    private static long Add(long left, long right) => left > long.MaxValue - right ? long.MaxValue : left + right;
    private static long Multiply(long left, long right) => left == 0 || right == 0 ? 0 :
        left > long.MaxValue / right ? long.MaxValue : left * right;
}
