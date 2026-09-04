using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Goals;

public interface IAutoConstructionEnvelopeBuilder
{
    AutoConstructionEnvelope Build(
        SearchBoard board,
        TSpinGoalCore core,
        int setupPieceCount);
}

public sealed class AutoConstructionEnvelopeBuilder : IAutoConstructionEnvelopeBuilder
{
    public AutoConstructionEnvelope Build(
        SearchBoard board,
        TSpinGoalCore core,
        int setupPieceCount)
    {
        ArgumentNullException.ThrowIfNull(core);
        if (setupPieceCount is < 0 or > 6)
        {
            throw new ArgumentOutOfRangeException(nameof(setupPieceCount));
        }

        _ = board.Occupancy;
        var coreCells = core.CoreMask.GetOccupiedCells();
        if (coreCells.Count == 0)
        {
            throw new ArgumentException("The goal core cannot be empty.", nameof(core));
        }

        var coreMinY = coreCells.Min(static cell => cell.Y);
        var coreMaxYExclusive = coreCells.Max(static cell => cell.Y) + 1;
        return new AutoConstructionEnvelope(
            MinX: 0,
            MaxXExclusive: SearchBitboard.Width,
            MinY: Math.Max(0, coreMinY - (4 * setupPieceCount)),
            MaxYExclusive: Math.Min(
                SearchBitboard.Height,
                coreMaxYExclusive + (4 * setupPieceCount)));
    }
}
