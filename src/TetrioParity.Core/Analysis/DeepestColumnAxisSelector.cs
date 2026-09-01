using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Analysis;

/// <summary>
/// Selects the lowest surface. Iterating left-to-right makes the leftmost column
/// the deterministic winner when depths are equal.
/// </summary>
public sealed class DeepestColumnAxisSelector : IAxisSelector
{
    public int Select(BoardSnapshot board)
    {
        ArgumentNullException.ThrowIfNull(board);

        var selectedColumn = 0;
        var lowestSurface = board.GetSurfaceHeight(0);

        for (var x = 1; x < board.Width; x++)
        {
            var surface = board.GetSurfaceHeight(x);
            if (surface < lowestSurface)
            {
                lowestSurface = surface;
                selectedColumn = x;
            }
        }

        return selectedColumn;
    }
}
