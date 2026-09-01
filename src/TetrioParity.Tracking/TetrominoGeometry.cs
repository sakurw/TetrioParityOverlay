using TetrioParity.Core.Domain;

namespace TetrioParity.Tracking;

internal static class TetrominoGeometry
{
    public const int SpawnX = 3;
    public const int SpawnY = 20;

    private static readonly IReadOnlyDictionary<CellKind, GridPoint[]> SpawnShapes =
        new Dictionary<CellKind, GridPoint[]>
        {
            [CellKind.I] = [(0, 2), (1, 2), (2, 2), (3, 2)],
            [CellKind.J] = [(0, 2), (0, 1), (1, 1), (2, 1)],
            [CellKind.L] = [(2, 2), (0, 1), (1, 1), (2, 1)],
            [CellKind.O] = [(1, 2), (2, 2), (1, 1), (2, 1)],
            [CellKind.S] = [(1, 2), (2, 2), (0, 1), (1, 1)],
            [CellKind.T] = [(1, 2), (0, 1), (1, 1), (2, 1)],
            [CellKind.Z] = [(0, 2), (1, 2), (1, 1), (2, 1)],
        };

    public static bool IsTetromino(CellKind kind) => SpawnShapes.ContainsKey(kind);

    public static GridPoint[] GetLocalCells(CellKind kind, RotationState rotation)
    {
        if (!SpawnShapes.TryGetValue(kind, out var spawn))
        {
            throw new ArgumentOutOfRangeException(nameof(kind), kind, "Expected a tetromino kind.");
        }

        if (kind == CellKind.O || rotation == RotationState.Spawn)
        {
            return (GridPoint[])spawn.Clone();
        }

        var turns = (int)rotation;
        var result = new GridPoint[spawn.Length];
        for (var index = 0; index < spawn.Length; index++)
        {
            var point = spawn[index];
            for (var turn = 0; turn < turns; turn++)
            {
                point = kind == CellKind.I
                    ? new GridPoint(point.Y, 3 - point.X)
                    : new GridPoint(point.Y, 2 - point.X);
            }

            result[index] = point;
        }

        return result;
    }
}
