using TetrioParity.Core.Domain;
using ParityGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

namespace TetrioParity.Core.Gameplay;

/// <summary>Shared SRS-box tetromino geometry in bottom-up board coordinates.</summary>
public static class TetrominoGeometry
{
    public const int SpawnX = 3;
    public const int SpawnY = 20;

    private static readonly IReadOnlyDictionary<CellKind, GameplayGridPoint[]> SpawnShapes =
        new Dictionary<CellKind, GameplayGridPoint[]>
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

    public static GameplayGridPoint[] GetLocalCells(CellKind kind, RotationState rotation)
    {
        if (!SpawnShapes.TryGetValue(kind, out var spawn))
        {
            throw new ArgumentOutOfRangeException(nameof(kind), kind, "Expected a tetromino kind.");
        }

        if (kind == CellKind.O || rotation == RotationState.Spawn)
        {
            return (GameplayGridPoint[])spawn.Clone();
        }

        var result = new GameplayGridPoint[spawn.Length];
        for (var index = 0; index < spawn.Length; index++)
        {
            var point = spawn[index];
            for (var turn = 0; turn < (int)rotation; turn++)
            {
                point = kind == CellKind.I
                    ? new GameplayGridPoint(point.Y, 3 - point.X)
                    : new GameplayGridPoint(point.Y, 2 - point.X);
            }

            result[index] = point;
        }

        return result;
    }

    public static GameplayGridPoint[] GetAbsoluteCells(
        CellKind kind,
        RotationState rotation,
        int originX,
        int originY) =>
        GetLocalCells(kind, rotation)
            .Select(point => new GameplayGridPoint(point.X + originX, point.Y + originY))
            .ToArray();

    public static PlacementPoseEvidence CreatePose(
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY,
        EvidenceConfidence confidence = EvidenceConfidence.GeometryDerived) =>
        new(
            piece,
            rotation,
            originX,
            originY,
            new GameplayGridPoint(originX + 1, originY + 1),
            confidence);

    public static bool TryResolveTPose(
        IReadOnlyCollection<GameplayGridPoint> finalCells,
        EvidenceConfidence confidence,
        out PlacementPoseEvidence? pose) =>
        TryResolvePose(CellKind.T, finalCells, confidence, out pose);

    public static bool TryResolveTPose(
        IReadOnlyCollection<ParityGridPoint> finalCells,
        EvidenceConfidence confidence,
        out PlacementPoseEvidence? pose) =>
        TryResolvePose(
            CellKind.T,
            finalCells.Select(point => (GameplayGridPoint)point).ToArray(),
            confidence,
            out pose);

    public static bool TryResolvePose(
        CellKind piece,
        IReadOnlyCollection<ParityGridPoint> finalCells,
        EvidenceConfidence confidence,
        out PlacementPoseEvidence? pose) =>
        TryResolvePose(
            piece,
            finalCells.Select(point => (GameplayGridPoint)point).ToArray(),
            confidence,
            out pose);

    public static bool TryResolvePose(
        CellKind piece,
        IReadOnlyCollection<GameplayGridPoint> finalCells,
        EvidenceConfidence confidence,
        out PlacementPoseEvidence? pose)
    {
        ArgumentNullException.ThrowIfNull(finalCells);
        pose = null;
        if (!IsTetromino(piece) || finalCells.Count != 4 || finalCells.Distinct().Count() != 4)
        {
            return false;
        }

        var target = finalCells.ToHashSet();
        var rotations = piece == CellKind.O
            ? [RotationState.Spawn]
            : Enum.GetValues<RotationState>();

        foreach (var rotation in rotations)
        {
            var localCells = GetLocalCells(piece, rotation);
            foreach (var targetCell in target)
            {
                foreach (var localCell in localCells)
                {
                    var originX = targetCell.X - localCell.X;
                    var originY = targetCell.Y - localCell.Y;
                    var candidate = GetAbsoluteCells(piece, rotation, originX, originY);
                    if (!target.SetEquals(candidate))
                    {
                        continue;
                    }

                    pose = CreatePose(piece, rotation, originX, originY, confidence);
                    return true;
                }
            }
        }

        return false;
    }
}
