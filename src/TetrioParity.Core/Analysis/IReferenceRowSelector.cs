using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Analysis;

public interface IReferenceRowSelector
{
    int? Select(BoardSnapshot board, int axisColumn);
}

/// <summary>
/// Locates the lower clear row of a pending downward TSD from the highest occupied
/// pair immediately beside the axis, then selects the first row above both TSD
/// clear rows as the parity reference.
/// </summary>
public sealed class AdjacentColumnsReferenceRowSelector : IReferenceRowSelector
{
    private const int DownwardTsdClearRowCount = 2;

    public int? Select(BoardSnapshot board, int axisColumn)
    {
        ArgumentNullException.ThrowIfNull(board);
        if (axisColumn < 0 || axisColumn >= board.Width)
        {
            throw new ArgumentOutOfRangeException(nameof(axisColumn));
        }

        if (axisColumn == 0 || axisColumn == board.Width - 1)
        {
            return null;
        }

        for (var y = board.Height - 1; y >= 0; y--)
        {
            if (board.IsOccupied(axisColumn - 1, y) &&
                board.IsOccupied(axisColumn + 1, y))
            {
                var referenceRow = y + DownwardTsdClearRowCount;
                return referenceRow < board.Height ? referenceRow : null;
            }
        }

        return null;
    }
}
