namespace TetrioParity.Core.Domain;

/// <summary>
/// Immutable board snapshot. Coordinates are zero based, with y=0 at the floor.
/// Hidden rows are deliberately retained so a future board recognizer can recover
/// from garbage rises and top-of-board ambiguity without changing the domain model.
/// </summary>
public sealed class BoardSnapshot
{
    public const int StandardWidth = 10;
    public const int StandardHeight = 40;

    private readonly CellKind[] _cells;

    public BoardSnapshot(int width = StandardWidth, int height = StandardHeight)
        : this(width, height, new CellKind[width * height])
    {
    }

    private BoardSnapshot(int width, int height, CellKind[] cells)
    {
        if (width <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width));
        }

        if (height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(height));
        }

        Width = width;
        Height = height;
        _cells = cells;
    }

    /// <summary>
    /// Creates a snapshot around an array whose ownership is transferred to
    /// this instance. Callers must never retain or mutate the array.
    /// </summary>
    internal static BoardSnapshot FromOwnedCells(
        int width,
        int height,
        CellKind[] cells)
    {
        ArgumentNullException.ThrowIfNull(cells);
        if (width <= 0 || height <= 0 || cells.Length != checked(width * height))
        {
            throw new ArgumentException(
                "The supplied cells must exactly match the board dimensions.",
                nameof(cells));
        }

        return new BoardSnapshot(width, height, cells);
    }

    public int Width { get; }

    public int Height { get; }

    public CellKind this[int x, int y]
    {
        get
        {
            ValidateCoordinates(x, y);
            return _cells[(y * Width) + x];
        }
    }

    public bool IsOccupied(int x, int y) => this[x, y] != CellKind.Empty;

    public BoardSnapshot WithCell(int x, int y, CellKind kind)
    {
        ValidateCoordinates(x, y);
        var copy = (CellKind[])_cells.Clone();
        copy[(y * Width) + x] = kind;
        return new BoardSnapshot(Width, Height, copy);
    }

    public BoardSnapshot Clear() => new(Width, Height);

    /// <summary>
    /// Returns the top surface as a row count. Empty columns return 0.
    /// Internal holes do not change the surface height.
    /// </summary>
    public int GetSurfaceHeight(int column)
    {
        if (column < 0 || column >= Width)
        {
            throw new ArgumentOutOfRangeException(nameof(column));
        }

        for (var y = Height - 1; y >= 0; y--)
        {
            if (IsOccupied(column, y))
            {
                return y + 1;
            }
        }

        return 0;
    }

    public static BoardSnapshot FromBottomRows(params string[] rows)
    {
        if (rows.Length > StandardHeight)
        {
            throw new ArgumentException($"At most {StandardHeight} rows are supported.", nameof(rows));
        }

        var cells = new CellKind[StandardWidth * StandardHeight];
        for (var y = 0; y < rows.Length; y++)
        {
            if (rows[y].Length != StandardWidth)
            {
                throw new ArgumentException(
                    $"Row {y} has width {rows[y].Length}; expected {StandardWidth}.",
                    nameof(rows));
            }

            for (var x = 0; x < StandardWidth; x++)
            {
                cells[(y * StandardWidth) + x] = ParseCell(rows[y][x]);
            }
        }

        return FromOwnedCells(StandardWidth, StandardHeight, cells);
    }

    private static CellKind ParseCell(char value) => char.ToUpperInvariant(value) switch
    {
        '.' or ' ' => CellKind.Empty,
        '#' or 'G' => CellKind.Garbage,
        'I' => CellKind.I,
        'J' => CellKind.J,
        'L' => CellKind.L,
        'O' => CellKind.O,
        'S' => CellKind.S,
        'T' => CellKind.T,
        'Z' => CellKind.Z,
        _ => throw new ArgumentException($"Unsupported board character '{value}'."),
    };

    private void ValidateCoordinates(int x, int y)
    {
        if (x < 0 || x >= Width)
        {
            throw new ArgumentOutOfRangeException(nameof(x));
        }

        if (y < 0 || y >= Height)
        {
            throw new ArgumentOutOfRangeException(nameof(y));
        }
    }
}
