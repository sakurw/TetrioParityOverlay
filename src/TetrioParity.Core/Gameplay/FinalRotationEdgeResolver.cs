using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Gameplay;

/// <summary>
/// A legal incoming rotation edge whose earlier kick tests all failed. This is
/// local final-action reachability, not proof of a path from the spawn state.
/// </summary>
public sealed record FinalRotationEdge(
    PlacementPoseEvidence BeforeRotation,
    PlacementPoseEvidence FinalPose,
    RotationKickEvidence KickEvidence);

public interface IFinalRotationEdgeResolver
{
    IReadOnlyList<FinalRotationEdge> FindIncomingEdges(
        BoardSnapshot board,
        PlacementPoseEvidence finalPose,
        MovementRuleProfile movementRules);

    bool HasReachableFinalRotationEdge(
        BoardSnapshot board,
        PlacementPoseEvidence finalPose,
        MovementRuleProfile movementRules);
}

/// <summary>Checks whether the supplied pose can be the result of one legal final rotation.</summary>
public sealed class FinalRotationEdgeResolver : IFinalRotationEdgeResolver
{
    public IReadOnlyList<FinalRotationEdge> FindIncomingEdges(
        BoardSnapshot board,
        PlacementPoseEvidence finalPose,
        MovementRuleProfile movementRules)
    {
        ArgumentNullException.ThrowIfNull(board);
        ArgumentNullException.ThrowIfNull(finalPose);
        ArgumentNullException.ThrowIfNull(movementRules);

        if (!TSpinRuleEvaluator.IsLegal(board, finalPose.Cells))
        {
            return Array.Empty<FinalRotationEdge>();
        }

        var result = new List<FinalRotationEdge>();
        foreach (var from in Enum.GetValues<RotationState>())
        {
            var transition = new RotationTransition(from, finalPose.Rotation);
            if (from == finalPose.Rotation ||
                (transition.IsHalfTurn && !movementRules.Allow180))
            {
                continue;
            }

            var attempts = movementRules.KickProvider.GetKickAttempts(
                finalPose.Piece,
                from,
                finalPose.Rotation);

            foreach (var attempt in attempts)
            {
                var oldOriginX = finalPose.OriginX - attempt.Offset.X;
                var oldOriginY = finalPose.OriginY - attempt.Offset.Y;
                var beforeRotation = TetrominoGeometry.CreatePose(
                    finalPose.Piece,
                    from,
                    oldOriginX,
                    oldOriginY,
                    EvidenceConfidence.GeometryDerived);

                if (!TSpinRuleEvaluator.IsLegal(board, beforeRotation.Cells) ||
                    EarlierAttemptSucceeds(board, finalPose.Piece, finalPose.Rotation,
                        oldOriginX, oldOriginY, attempts, attempt.OverallAttemptIndex))
                {
                    continue;
                }

                result.Add(new FinalRotationEdge(
                    beforeRotation,
                    finalPose,
                    new RotationKickEvidence(
                        movementRules.KickProvider.ProfileId,
                        transition,
                        attempt)));
            }
        }

        return new ReadOnlyCollection<FinalRotationEdge>(result);
    }

    public bool HasReachableFinalRotationEdge(
        BoardSnapshot board,
        PlacementPoseEvidence finalPose,
        MovementRuleProfile movementRules) =>
        FindIncomingEdges(board, finalPose, movementRules).Count > 0;

    private static bool EarlierAttemptSucceeds(
        BoardSnapshot board,
        CellKind piece,
        RotationState targetRotation,
        int oldOriginX,
        int oldOriginY,
        IReadOnlyList<RotationKickAttempt> attempts,
        int selectedOverallIndex)
    {
        for (var index = 0; index < selectedOverallIndex; index++)
        {
            var earlier = attempts[index];
            var cells = TetrominoGeometry.GetAbsoluteCells(
                piece,
                targetRotation,
                oldOriginX + earlier.Offset.X,
                oldOriginY + earlier.Offset.Y);
            if (TSpinRuleEvaluator.IsLegal(board, cells))
            {
                return true;
            }
        }

        return false;
    }
}
