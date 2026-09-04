using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using ParityGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

namespace TetrioParity.Core.Gameplay;

/// <summary>Clockwise quarter-turn orientation from the spawn state.</summary>
public enum RotationState : byte
{
    Spawn = 0,
    Right = 1,
    Reverse = 2,
    Left = 3,
}

/// <summary>A zero-based board coordinate with y increasing from the floor.</summary>
public readonly record struct GameplayGridPoint(int X, int Y)
{
    public static implicit operator GameplayGridPoint((int X, int Y) value) =>
        new(value.X, value.Y);

    public static implicit operator GameplayGridPoint(ParityGridPoint value) =>
        new(value.X, value.Y);

    public static implicit operator ParityGridPoint(GameplayGridPoint value) =>
        new(value.X, value.Y);

    public static GameplayGridPoint operator +(GameplayGridPoint point, GameplayGridPoint offset) =>
        new(point.X + offset.X, point.Y + offset.Y);

    public static GameplayGridPoint operator -(GameplayGridPoint point, GameplayGridPoint offset) =>
        new(point.X - offset.X, point.Y - offset.Y);
}

/// <summary>Provenance strength for a reconstructed final placement pose.</summary>
public enum EvidenceConfidence : byte
{
    Unknown,
    GeometryDerived,
    VisualExact,
    InputReconciled,
    ReplayMetadata,
}

/// <summary>
/// Immutable pose reconstructed from a final four-cell footprint. The integer
/// pivot is exact for T/J/L/S/Z pieces; T-spin consumers use T poses only.
/// </summary>
public sealed record PlacementPoseEvidence
{
    public PlacementPoseEvidence(
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY,
        GameplayGridPoint pivot,
        EvidenceConfidence confidence)
    {
        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentOutOfRangeException(nameof(piece), piece, "Expected a tetromino kind.");
        }

        Piece = piece;
        Rotation = rotation;
        OriginX = originX;
        OriginY = originY;
        Pivot = pivot;
        Confidence = confidence;
        Cells = new ReadOnlyCollection<GameplayGridPoint>(
            TetrominoGeometry.GetAbsoluteCells(piece, rotation, originX, originY));
    }

    /// <summary>Compatibility constructor for the T-only recognition pipeline.</summary>
    public PlacementPoseEvidence(
        RotationState rotation,
        int originX,
        int originY,
        GameplayGridPoint pivot,
        EvidenceConfidence confidence)
        : this(CellKind.T, rotation, originX, originY, pivot, confidence)
    {
    }

    public CellKind Piece { get; }

    public RotationState Rotation { get; }

    public int OriginX { get; }

    public int OriginY { get; }

    public GameplayGridPoint Origin => new(OriginX, OriginY);

    public GameplayGridPoint Pivot { get; }

    public EvidenceConfidence Confidence { get; }

    public IReadOnlyList<GameplayGridPoint> Cells { get; }
}
