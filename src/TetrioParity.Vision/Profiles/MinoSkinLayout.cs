using System.Collections.ObjectModel;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Vision.Profiles;

/// <summary>A rectangular, tile-aligned group belonging to one tetromino.</summary>
public readonly record struct SkinGroupRegion
{
    public SkinGroupRegion(
        TetrominoKind kind,
        int tileX,
        int tileY,
        int tileWidth = 3,
        int tileHeight = 4)
    {
        if (!kind.IsPlayable())
        {
            throw new ArgumentOutOfRangeException(nameof(kind));
        }

        if (tileX < 0 || tileY < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(tileX));
        }

        if (tileWidth <= 0 || tileHeight <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(tileWidth));
        }

        Kind = kind;
        TileX = tileX;
        TileY = tileY;
        TileWidth = tileWidth;
        TileHeight = tileHeight;
    }

    public TetrominoKind Kind { get; }

    public int TileX { get; }

    public int TileY { get; }

    public int TileWidth { get; }

    public int TileHeight { get; }
}

/// <summary>Describes where piece-colored tile groups live in a decoded skin atlas.</summary>
public sealed class MinoSkinLayout
{
    private readonly SkinGroupRegion[] _groups;
    private readonly ReadOnlyCollection<SkinGroupRegion> _readOnlyGroups;

    public MinoSkinLayout(int tileSize, IEnumerable<SkinGroupRegion> groups)
    {
        ArgumentNullException.ThrowIfNull(groups);

        if (tileSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(tileSize));
        }

        _groups = groups.ToArray();
        if (_groups.Length != 7)
        {
            throw new ArgumentException("A skin layout must define all seven tetrominoes exactly once.", nameof(groups));
        }

        Span<bool> seen = stackalloc bool[7];
        foreach (var group in _groups)
        {
            var index = group.Kind.ToProfileIndex();
            if (seen[index])
            {
                throw new ArgumentException($"The layout contains {group.Kind} more than once.", nameof(groups));
            }

            seen[index] = true;
        }

        TileSize = tileSize;
        _readOnlyGroups = Array.AsReadOnly(_groups);
    }

    public int TileSize { get; }

    public IReadOnlyList<SkinGroupRegion> Groups => _readOnlyGroups;

    /// <summary>
    /// TETR.IO's 1024-square connected atlas: Z/L/O/S on the first band and
    /// I/J/T on the second band. Each piece occupies three columns by four
    /// representative connected-tile rows; the separating/special rows are ignored.
    /// </summary>
    public static MinoSkinLayout StandardConnected1024 { get; } = new(
        64,
        [
            new(TetrominoKind.Z, 0, 0),
            new(TetrominoKind.L, 3, 0),
            new(TetrominoKind.O, 6, 0),
            new(TetrominoKind.S, 9, 0),
            new(TetrominoKind.I, 0, 5),
            new(TetrominoKind.J, 3, 5),
            new(TetrominoKind.T, 6, 5),
        ]);

    public PixelRect ToPixelRect(SkinGroupRegion group) => new(
        checked(group.TileX * TileSize),
        checked(group.TileY * TileSize),
        checked(group.TileWidth * TileSize),
        checked(group.TileHeight * TileSize));
}
