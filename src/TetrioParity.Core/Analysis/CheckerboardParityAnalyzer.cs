using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Analysis;

/// <summary>
/// Directly recounts both regions around the selected well. At the reference row,
/// the two outside playfield edges are fixed to the positive (sky) colour.
/// The signed difference modulo four maps to alpha, beta, gamma and delta.
/// </summary>
public sealed class CheckerboardParityAnalyzer
{
    private readonly IAxisSelector _axisSelector;
    private readonly IReferenceRowSelector _referenceRowSelector;

    public CheckerboardParityAnalyzer(
        IAxisSelector? axisSelector = null,
        IReferenceRowSelector? referenceRowSelector = null)
    {
        _axisSelector = axisSelector ?? new DeepestColumnAxisSelector();
        _referenceRowSelector = referenceRowSelector ?? new AdjacentColumnsReferenceRowSelector();
    }

    public ParityEvaluation Evaluate(BoardSnapshot board)
    {
        ArgumentNullException.ThrowIfNull(board);

        var axis = _axisSelector.Select(board);
        var axisSurfaceHeight = board.GetSurfaceHeight(axis);
        var referenceRow = _referenceRowSelector.Select(board, axis);
        if (referenceRow is not { } row)
        {
            return new ParityEvaluation(axis, axisSurfaceHeight, null, null);
        }

        var left = AnalyzeSide(board, BoardSide.Left, 0, axis - 1, row);
        var right = AnalyzeSide(board, BoardSide.Right, axis + 1, board.Width - 1, row);
        var parity = new ParityAnalysis(
            axis,
            axisSurfaceHeight,
            row,
            left,
            right);
        return new ParityEvaluation(axis, axisSurfaceHeight, row, parity);
    }

    public ParityAnalysis? Analyze(BoardSnapshot board) => Evaluate(board).Parity;

    private static SideParity AnalyzeSide(
        BoardSnapshot board,
        BoardSide side,
        int firstColumn,
        int lastColumn,
        int referenceRow)
    {
        var sky = 0;
        var yellow = 0;
        var width = Math.Max(0, lastColumn - firstColumn + 1);

        for (var x = firstColumn; x <= lastColumn; x++)
        {
            for (var y = referenceRow; y < board.Height; y++)
            {
                if (!board.IsOccupied(x, y))
                {
                    continue;
                }

                var horizontalDistance = side == BoardSide.Left
                    ? x
                    : (board.Width - 1) - x;
                var isSky = (horizontalDistance + (y - referenceRow)) % 2 == 0;
                if (isSky)
                {
                    sky++;
                }
                else
                {
                    yellow++;
                }
            }
        }

        var difference = sky - yellow;
        var residue = ((difference % 4) + 4) % 4;
        return new SideParity(
            side,
            width,
            sky,
            yellow,
            difference,
            residue,
            (ParityType)residue);
    }
}
