using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.ParityTracking;

/// <summary>Immutable output from locking a piece and collapsing full rows.</summary>
public sealed record LockedPlacementSimulationResult
{
    /// <summary>Creates a simulation result.</summary>
    public LockedPlacementSimulationResult(
        bool isValid,
        BoardSnapshot? preClearBoard,
        BoardSnapshot? afterBoard,
        IReadOnlyList<int> clearedRows,
        string? diagnostic)
    {
        IsValid = isValid;
        PreClearBoard = preClearBoard;
        AfterBoard = afterBoard;
        ArgumentNullException.ThrowIfNull(clearedRows);
        ClearedRows = new ReadOnlyCollection<int>(clearedRows.ToArray());
        Diagnostic = diagnostic;
    }

    /// <summary>Gets whether geometry and occupancy evidence were valid.</summary>
    public bool IsValid { get; }
    /// <summary>Gets the board after lock and before row collapse.</summary>
    public BoardSnapshot? PreClearBoard { get; }
    /// <summary>Gets the board after every detected full row was collapsed.</summary>
    public BoardSnapshot? AfterBoard { get; }
    /// <summary>Gets actual full-row indices in ascending pre-collapse order.</summary>
    public IReadOnlyList<int> ClearedRows { get; }
    /// <summary>Gets an invalid-input explanation.</summary>
    public string? Diagnostic { get; }
}

/// <summary>Places a locked tetromino and derives the actual line clear.</summary>
public interface ILockedPlacementSimulator
{
    /// <summary>Validates and simulates one placement.</summary>
    LockedPlacementSimulationResult Simulate(
        BoardSnapshot beforeBoard,
        CellKind piece,
        IReadOnlyList<GridPoint> placedCells);
}

/// <summary>
/// Exact locked-T simulator. It accepts any of the four translated T
/// orientations, rejects overlaps, detects all full rows, and collapses them.
/// </summary>
public sealed class LockedPlacementSimulator : ILockedPlacementSimulator
{
    /// <inheritdoc />
    public LockedPlacementSimulationResult Simulate(
        BoardSnapshot beforeBoard,
        CellKind piece,
        IReadOnlyList<GridPoint> placedCells)
    {
        ArgumentNullException.ThrowIfNull(beforeBoard);
        ArgumentNullException.ThrowIfNull(placedCells);

        if (piece != CellKind.T)
        {
            return Invalid("The unified T-spin engine accepts only a locked T piece.");
        }

        for (var y = 0; y < beforeBoard.Height; y++)
        {
            if (IsFullRow(beforeBoard, y))
            {
                return Invalid(
                    $"The before-board already contains full row {y}; locked-field evidence is stale.");
            }
        }

        if (placedCells.Count != 4)
        {
            return Invalid("A T tetromino must contain exactly four cells.");
        }

        var unique = new HashSet<GridPoint>(placedCells);
        if (unique.Count != 4)
        {
            return Invalid("Placed T cells must be unique.");
        }

        foreach (var cell in unique)
        {
            if (cell.X < 0 || cell.X >= beforeBoard.Width ||
                cell.Y < 0 || cell.Y >= beforeBoard.Height)
            {
                return Invalid($"Placed T cell ({cell.X},{cell.Y}) is outside the board.");
            }

            if (beforeBoard.IsOccupied(cell.X, cell.Y))
            {
                return Invalid($"Placed T cell ({cell.X},{cell.Y}) overlaps the locked field.");
            }
        }

        if (!IsTGeometry(unique))
        {
            return Invalid("The four placed cells do not form a translated cardinal T tetromino.");
        }

        var preClearCells = SnapshotCells(beforeBoard);
        foreach (var cell in unique)
        {
            preClearCells[(cell.Y * beforeBoard.Width) + cell.X] = CellKind.T;
        }

        var preClearBoard = BoardSnapshot.FromOwnedCells(
            beforeBoard.Width,
            beforeBoard.Height,
            preClearCells);
        var clearedRows = DetectFullRows(preClearBoard);
        var afterBoard = Collapse(preClearBoard, clearedRows);
        return new LockedPlacementSimulationResult(
            true,
            preClearBoard,
            afterBoard,
            clearedRows,
            null);
    }

    private static bool IsTGeometry(IReadOnlySet<GridPoint> cells)
    {
        foreach (var candidateCenter in cells)
        {
            var adjacent = 0;
            foreach (var other in cells)
            {
                if (other != candidateCenter &&
                    Math.Abs(other.X - candidateCenter.X) +
                    Math.Abs(other.Y - candidateCenter.Y) == 1)
                {
                    adjacent++;
                }
            }

            if (adjacent == 3)
            {
                return true;
            }
        }

        return false;
    }

    private static CellKind[] SnapshotCells(BoardSnapshot board)
    {
        var cells = new CellKind[checked(board.Width * board.Height)];
        for (var y = 0; y < board.Height; y++)
        {
            for (var x = 0; x < board.Width; x++)
            {
                cells[(y * board.Width) + x] = board[x, y];
            }
        }

        return cells;
    }

    private static IReadOnlyList<int> DetectFullRows(BoardSnapshot board)
    {
        var result = new List<int>();
        for (var y = 0; y < board.Height; y++)
        {
            if (IsFullRow(board, y))
            {
                result.Add(y);
            }
        }

        return result;
    }

    private static bool IsFullRow(BoardSnapshot board, int row)
    {
        for (var x = 0; x < board.Width; x++)
        {
            if (!board.IsOccupied(x, row))
            {
                return false;
            }
        }

        return true;
    }

    private static BoardSnapshot Collapse(
        BoardSnapshot board,
        IReadOnlyList<int> clearedRows)
    {
        var cleared = new HashSet<int>(clearedRows);
        var result = new CellKind[checked(board.Width * board.Height)];
        var destinationY = 0;
        for (var sourceY = 0; sourceY < board.Height; sourceY++)
        {
            if (cleared.Contains(sourceY))
            {
                continue;
            }

            for (var x = 0; x < board.Width; x++)
            {
                result[(destinationY * board.Width) + x] = board[x, sourceY];
            }

            destinationY++;
        }

        return BoardSnapshot.FromOwnedCells(board.Width, board.Height, result);
    }

    private static LockedPlacementSimulationResult Invalid(string diagnostic) =>
        new(false, null, null, Array.Empty<int>(), diagnostic);
}
