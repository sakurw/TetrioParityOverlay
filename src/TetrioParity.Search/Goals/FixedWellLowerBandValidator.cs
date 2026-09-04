using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Goals;

public enum FixedWellLowerBandStatus
{
    Valid,
    EmptyBand,
    RowIsNotNineFilled,
    HoleAxisMismatch,
}

public readonly record struct FixedWellLowerBandResult(
    FixedWellLowerBandStatus Status,
    int? AxisColumn,
    int? FailingRow)
{
    public bool IsValid => Status is
        FixedWellLowerBandStatus.Valid or FixedWellLowerBandStatus.EmptyBand;
}

public interface IFixedWellLowerBandValidator
{
    FixedWellLowerBandResult Validate(SearchBoard board, int fillBottom);
}

/// <summary>
/// Validates that every row strictly below the T-spin fill band contains nine
/// occupied cells with one shared hole column.
/// </summary>
public sealed class FixedWellLowerBandValidator : IFixedWellLowerBandValidator
{
    private const ushort FullRow = (1 << SearchBitboard.Width) - 1;

    public FixedWellLowerBandResult Validate(SearchBoard board, int fillBottom)
    {
        if (fillBottom is < 0 or > SearchBitboard.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(fillBottom));
        }

        if (fillBottom == 0)
        {
            return new FixedWellLowerBandResult(
                FixedWellLowerBandStatus.EmptyBand,
                AxisColumn: null,
                FailingRow: null);
        }

        int? axis = null;
        for (var row = 0; row < fillBottom; row++)
        {
            var occupied = board.GetRowMask(row);
            var holes = (ushort)(FullRow & ~occupied);
            if (System.Numerics.BitOperations.PopCount((uint)holes) != 1)
            {
                return new FixedWellLowerBandResult(
                    FixedWellLowerBandStatus.RowIsNotNineFilled,
                    axis,
                    row);
            }

            var holeColumn = System.Numerics.BitOperations.TrailingZeroCount((uint)holes);
            if (axis is null)
            {
                axis = holeColumn;
            }
            else if (axis != holeColumn)
            {
                return new FixedWellLowerBandResult(
                    FixedWellLowerBandStatus.HoleAxisMismatch,
                    axis,
                    row);
            }
        }

        return new FixedWellLowerBandResult(
            FixedWellLowerBandStatus.Valid,
            axis,
            FailingRow: null);
    }
}
