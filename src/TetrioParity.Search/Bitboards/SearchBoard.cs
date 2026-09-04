using System.Numerics;
using TetrioParity.Core.Domain;

namespace TetrioParity.Search.Bitboards;

/// <summary>
/// Immutable search board with cached full rows and column surface heights.
/// It stores occupancy only; piece identity remains in the authoritative board.
/// </summary>
public readonly struct SearchBoard : IEquatable<SearchBoard>
{
    private const ulong HeightSlotMask = 0x3FUL;

    private readonly SearchBitboard _occupancy;
    private readonly ulong _fullRowsMask;
    private readonly ulong _packedSurfaceHeights;

    public SearchBoard(SearchBitboard occupancy)
    {
        _occupancy = occupancy;
        _fullRowsMask = CalculateFullRows(occupancy);
        _packedSurfaceHeights = CalculateSurfaceHeights(occupancy);
    }

    public static SearchBoard Empty => default;

    public SearchBitboard Occupancy => _occupancy;

    public int OccupiedCount => _occupancy.OccupiedCount;

    public ulong FullRowsMask => _fullRowsMask;

    public int FullRowCount => BitOperations.PopCount(_fullRowsMask);

    public bool HasFullRows => _fullRowsMask != 0;

    public ulong StableHash64 => _occupancy.StableHash64;

    public bool IsOccupied(int x, int y) => _occupancy.IsOccupied(x, y);

    public ushort GetRowMask(int y) => _occupancy.GetRowMask(y);

    public bool IsRowFull(int y) => (_fullRowsMask & (1UL << ValidateRow(y))) != 0;

    public int GetSurfaceHeight(int column)
    {
        if ((uint)column >= SearchBitboard.Width)
        {
            throw new ArgumentOutOfRangeException(nameof(column));
        }

        return (int)((_packedSurfaceHeights >> (column * 6)) & HeightSlotMask);
    }

    public SearchBoard WithCell(int x, int y, bool occupied = true)
    {
        var updated = _occupancy.WithCell(x, y, occupied);
        return updated == _occupancy ? this : new SearchBoard(updated);
    }

    public IReadOnlyList<SearchCell> GetOccupiedCells() => _occupancy.GetOccupiedCells();

    public static SearchBoard FromBoardSnapshot(BoardSnapshot board)
    {
        ArgumentNullException.ThrowIfNull(board);
        if (board.Width != SearchBitboard.Width || board.Height != SearchBitboard.Height)
        {
            throw new ArgumentException(
                $"Search boards require exactly {SearchBitboard.Width}x{SearchBitboard.Height} cells.",
                nameof(board));
        }

        var occupancy = SearchBitboard.Empty;
        for (var y = 0; y < SearchBitboard.Height; y++)
        {
            for (var x = 0; x < SearchBitboard.Width; x++)
            {
                if (board.IsOccupied(x, y))
                {
                    occupancy = occupancy.WithCell(x, y);
                }
            }
        }

        return new SearchBoard(occupancy);
    }

    public BoardSnapshot ToBoardSnapshot(CellKind occupiedKind = CellKind.Garbage)
    {
        if (occupiedKind == CellKind.Empty)
        {
            throw new ArgumentException("Occupied search cells require a non-empty kind.", nameof(occupiedKind));
        }

        var board = new BoardSnapshot();
        foreach (var cell in _occupancy.GetOccupiedCells())
        {
            board = board.WithCell(cell.X, cell.Y, occupiedKind);
        }

        return board;
    }

    public bool Equals(SearchBoard other) => _occupancy.Equals(other._occupancy);

    public override bool Equals(object? obj) => obj is SearchBoard other && Equals(other);

    public override int GetHashCode() => _occupancy.GetHashCode();

    public static bool operator ==(SearchBoard left, SearchBoard right) => left.Equals(right);

    public static bool operator !=(SearchBoard left, SearchBoard right) => !left.Equals(right);

    private static ulong CalculateFullRows(SearchBitboard occupancy)
    {
        var result = 0UL;
        for (var y = 0; y < SearchBitboard.Height; y++)
        {
            if (occupancy.IsRowFull(y))
            {
                result |= 1UL << y;
            }
        }

        return result;
    }

    private static ulong CalculateSurfaceHeights(SearchBitboard occupancy)
    {
        var result = 0UL;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            var height = 0;
            for (var y = SearchBitboard.Height - 1; y >= 0; y--)
            {
                if (!occupancy.IsOccupied(x, y))
                {
                    continue;
                }

                height = y + 1;
                break;
            }

            result |= (ulong)height << (x * 6);
        }

        return result;
    }

    private static int ValidateRow(int row)
    {
        if ((uint)row >= SearchBitboard.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(row));
        }

        return row;
    }
}
