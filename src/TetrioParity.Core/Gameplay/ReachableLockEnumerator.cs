using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Gameplay;

/// <summary>One directed input edge in the finite scalar-pose graph.</summary>
public enum ReachabilityEdgeKind : byte
{
    MoveLeft,
    MoveRight,
    SoftDrop,
    RotateClockwise,
    RotateCounterClockwise,
    Rotate180,
}

/// <summary>A scalar SRS-box pose used as a movement-search state.</summary>
public readonly record struct ReachabilityPose(
    RotationState Rotation,
    int OriginX,
    int OriginY);

/// <summary>
/// A successful incoming rotation edge from a spawn-reachable predecessor.
/// The kick is the first legal test for that exact rotation input.
/// </summary>
public sealed record RotationEndEdge(
    ReachabilityPose From,
    ReachabilityPose To,
    ReachabilityEdgeKind Kind,
    RotationKickEvidence KickEvidence);

/// <summary>One grounded, spawn-reachable lock pose and its final-rotation proofs.</summary>
public sealed class ReachableLockPose
{
    private readonly IReadOnlyList<RotationEndEdge> _rotationEndEdges;

    public ReachableLockPose(
        PlacementPoseEvidence pose,
        IEnumerable<RotationEndEdge> rotationEndEdges)
    {
        Pose = pose ?? throw new ArgumentNullException(nameof(pose));
        ArgumentNullException.ThrowIfNull(rotationEndEdges);
        _rotationEndEdges = new ReadOnlyCollection<RotationEndEdge>(
            rotationEndEdges.ToArray());
    }

    public PlacementPoseEvidence Pose { get; }

    public IReadOnlyList<RotationEndEdge> RotationEndEdges => _rotationEndEdges;

    public bool CanEndWithRotation => _rotationEndEdges.Count != 0;
}

/// <summary>Complete finite-state result for one board, piece, and movement profile.</summary>
public sealed class ReachabilityEnumeration
{
    private readonly IReadOnlyList<ReachableLockPose> _locks;

    public ReachabilityEnumeration(
        CellKind piece,
        IEnumerable<ReachableLockPose> locks,
        int reachableStateCount)
    {
        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentOutOfRangeException(nameof(piece), piece, "Expected a tetromino kind.");
        }

        ArgumentNullException.ThrowIfNull(locks);
        if (reachableStateCount < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(reachableStateCount));
        }

        Piece = piece;
        _locks = new ReadOnlyCollection<ReachableLockPose>(locks.ToArray());
        ReachableStateCount = reachableStateCount;
    }

    public CellKind Piece { get; }

    public IReadOnlyList<ReachableLockPose> Locks => _locks;

    public int ReachableStateCount { get; }
}

public interface IReachableLockEnumerator
{
    ReachabilityEnumeration Enumerate(
        BoardSnapshot board,
        CellKind piece,
        MovementRuleProfile movementRules,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Exhaustive spawn-to-lock scalar BFS. State identity is pose only; labelled
/// incoming rotation edges are accumulated separately so deduplication cannot
/// erase proof that a lock can end with rotation.
/// </summary>
public sealed class ReachableLockEnumerator : IReachableLockEnumerator
{
    private static readonly ReachabilityEdgeKind[] QuarterTurnKinds =
    [
        ReachabilityEdgeKind.RotateClockwise,
        ReachabilityEdgeKind.RotateCounterClockwise,
    ];

    public ReachabilityEnumeration Enumerate(
        BoardSnapshot board,
        CellKind piece,
        MovementRuleProfile movementRules,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(board);
        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentOutOfRangeException(nameof(piece), piece, "Expected a tetromino kind.");
        }

        ArgumentNullException.ThrowIfNull(movementRules);
        var spawn = new ReachabilityPose(
            RotationState.Spawn,
            TetrominoGeometry.SpawnX,
            TetrominoGeometry.SpawnY);
        if (!IsLegal(board, piece, spawn))
        {
            return new ReachabilityEnumeration(piece, [], reachableStateCount: 0);
        }

        var visited = new HashSet<ReachabilityPose> { spawn };
        var queue = new Queue<ReachabilityPose>();
        var incomingRotations = new Dictionary<ReachabilityPose, List<RotationEndEdge>>();
        queue.Enqueue(spawn);

        while (queue.Count != 0)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var current = queue.Dequeue();

            EnqueueTranslation(current, -1, 0, board, piece, visited, queue);
            EnqueueTranslation(current, 1, 0, board, piece, visited, queue);
            EnqueueTranslation(current, 0, -1, board, piece, visited, queue);

            foreach (var kind in QuarterTurnKinds)
            {
                TryRotate(
                    current,
                    kind,
                    board,
                    piece,
                    movementRules,
                    visited,
                    queue,
                    incomingRotations);
            }

            if (movementRules.Allow180)
            {
                TryRotate(
                    current,
                    ReachabilityEdgeKind.Rotate180,
                    board,
                    piece,
                    movementRules,
                    visited,
                    queue,
                    incomingRotations);
            }
        }

        var locks = visited
            .Where(pose => IsGrounded(board, piece, pose))
            .OrderBy(static pose => pose.Rotation)
            .ThenBy(static pose => pose.OriginY)
            .ThenBy(static pose => pose.OriginX)
            .Select(pose => new ReachableLockPose(
                TetrominoGeometry.CreatePose(
                    piece,
                    pose.Rotation,
                    pose.OriginX,
                    pose.OriginY,
                    EvidenceConfidence.GeometryDerived),
                GetOrderedRotationEdges(pose, incomingRotations)))
            .ToArray();

        return new ReachabilityEnumeration(piece, locks, visited.Count);
    }

    private static void EnqueueTranslation(
        ReachabilityPose current,
        int deltaX,
        int deltaY,
        BoardSnapshot board,
        CellKind piece,
        HashSet<ReachabilityPose> visited,
        Queue<ReachabilityPose> queue)
    {
        var target = current with
        {
            OriginX = current.OriginX + deltaX,
            OriginY = current.OriginY + deltaY,
        };
        if (IsLegal(board, piece, target) && visited.Add(target))
        {
            queue.Enqueue(target);
        }
    }

    private static void TryRotate(
        ReachabilityPose current,
        ReachabilityEdgeKind kind,
        BoardSnapshot board,
        CellKind piece,
        MovementRuleProfile movementRules,
        HashSet<ReachabilityPose> visited,
        Queue<ReachabilityPose> queue,
        Dictionary<ReachabilityPose, List<RotationEndEdge>> incomingRotations)
    {
        var targetRotation = kind switch
        {
            ReachabilityEdgeKind.RotateClockwise => Rotate(current.Rotation, 1),
            ReachabilityEdgeKind.RotateCounterClockwise => Rotate(current.Rotation, -1),
            ReachabilityEdgeKind.Rotate180 => Rotate(current.Rotation, 2),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        var transition = new RotationTransition(current.Rotation, targetRotation);

        // SRS accepts exactly the first legal test for one rotation input.
        foreach (var attempt in movementRules.KickProvider.GetKickAttempts(
                     piece,
                     current.Rotation,
                     targetRotation))
        {
            var target = new ReachabilityPose(
                targetRotation,
                current.OriginX + attempt.Offset.X,
                current.OriginY + attempt.Offset.Y);
            if (!IsLegal(board, piece, target))
            {
                continue;
            }

            var edge = new RotationEndEdge(
                current,
                target,
                kind,
                new RotationKickEvidence(
                    movementRules.KickProvider.ProfileId,
                    transition,
                    attempt));
            if (!incomingRotations.TryGetValue(target, out var edges))
            {
                edges = [];
                incomingRotations.Add(target, edges);
            }

            if (!edges.Contains(edge))
            {
                edges.Add(edge);
            }

            if (visited.Add(target))
            {
                queue.Enqueue(target);
            }

            break;
        }
    }

    private static IReadOnlyList<RotationEndEdge> GetOrderedRotationEdges(
        ReachabilityPose pose,
        IReadOnlyDictionary<ReachabilityPose, List<RotationEndEdge>> incomingRotations) =>
        incomingRotations.TryGetValue(pose, out var edges)
            ? edges
                .OrderBy(static edge => edge.Kind)
                .ThenBy(static edge => edge.From.Rotation)
                .ThenBy(static edge => edge.From.OriginY)
                .ThenBy(static edge => edge.From.OriginX)
                .ThenBy(static edge => edge.KickEvidence.OverallAttemptIndex)
                .ToArray()
            : [];

    private static bool IsGrounded(
        BoardSnapshot board,
        CellKind piece,
        ReachabilityPose pose) =>
        !IsLegal(board, piece, pose with { OriginY = pose.OriginY - 1 });

    private static bool IsLegal(
        BoardSnapshot board,
        CellKind piece,
        ReachabilityPose pose)
    {
        foreach (var cell in TetrominoGeometry.GetAbsoluteCells(
                     piece,
                     pose.Rotation,
                     pose.OriginX,
                     pose.OriginY))
        {
            if ((uint)cell.X >= (uint)board.Width ||
                (uint)cell.Y >= (uint)board.Height ||
                board.IsOccupied(cell.X, cell.Y))
            {
                return false;
            }
        }

        return true;
    }

    private static RotationState Rotate(RotationState source, int turns) =>
        (RotationState)(((int)source + turns + 4) % 4);
}
