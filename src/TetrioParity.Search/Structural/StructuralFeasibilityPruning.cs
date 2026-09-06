using System.Numerics;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Structural;

/// <summary>
/// One safety boundary reused by recursive, resumable and MITM structure search.
/// Structural leaves may still receive parking locks: do not require presently
/// missing support / earlier-kick blockers there. The final Core BFS proves them.
/// </summary>
internal static class StructuralFeasibilityPruning
{
    internal static BigInteger InitialRotations(TSpinGoal goal) => goal.Core.FinalRotationAlternatives?.AllBits ?? BigInteger.MinusOne;

    internal static BigInteger SurvivingRotations(TSpinGoal goal, SearchBitboard occupied,
        BigInteger previous, StructuralSearchContext context, bool finalBoard = false)
    {
        if (goal.Core.FinalRotationAlternatives is not { } alternatives) return BigInteger.MinusOne;
        var next = alternatives.SurvivingBits(occupied, previous, finalBoard);
        context.RecordRotationPruning(next.IsZero, Count(previous & ~next));
        return next;
    }

    internal static bool HasCapacity(SearchBitboard required, SearchBitboard occupied,
        StructuralPieceCounts remaining, CanonicalPlacementCatalog catalog, StructuralSearchContext context)
    {
        if ((required & ~occupied).OccupiedCount == 0) return true;
        context.CheckCancellation();
        var result = RequiredCellCapacityFeasibility.Check(required, occupied, remaining, catalog, context.CancellationToken);
        context.RecordCapacityPruning(result);
        return !result.CanPrune;
    }

    private static int Count(BigInteger bits)
    {
        var count = 0;
        while (bits > BigInteger.Zero) { bits &= bits - 1; count++; }
        return count;
    }
}
