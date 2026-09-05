using TetrioParity.Core.Domain;

namespace TetrioParity.Search.Ranking;

/// <summary>
/// SFinder spin/output/Formatter.getNumOfHoles semantics: count occupied cells
/// shifted down one row which are empty in the original field. This counts
/// ceiling-adjacent empty cells, including side-open holes, not buried volume
/// or connected cavities. The caller supplies the field AFTER line collapse.
/// </summary>
public static class PostSpinHoleCounter
{
    public static int Count(BoardSnapshot afterBoard)
    {
        ArgumentNullException.ThrowIfNull(afterBoard);
        var holes = 0;
        for (var y = 1; y < afterBoard.Height; y++)
        for (var x = 0; x < afterBoard.Width; x++)
            if (afterBoard.IsOccupied(x, y) && !afterBoard.IsOccupied(x, y - 1)) holes++;
        return holes;
    }
}
