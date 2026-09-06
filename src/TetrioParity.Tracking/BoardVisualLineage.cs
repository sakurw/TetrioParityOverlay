using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking;

/// <summary>Pure validation and ordering of visual revisions; it owns no committed board.</summary>
internal static class BoardVisualLineage
{
    internal static VisualLineageStatus GetLineageStatus(long committedRevision, BoardObservation observation)
    {
        if (!HasVisualLineage(observation) || committedRevision <= 0)
        {
            return VisualLineageStatus.Unspecified;
        }

        var visualRevisionSpan = observation.Evidence == BoardEvidenceKind.GarbageRise
            ? observation.PlacementCount == 0 ? 1 : 0
            : observation.PlacementCount;
        if (visualRevisionSpan <= 0 ||
            observation.BoardRevision - observation.ParentBoardRevision != visualRevisionSpan)
        {
            return VisualLineageStatus.Invalid;
        }

        if (observation.BoardRevision <= committedRevision ||
            observation.ParentBoardRevision < committedRevision)
        {
            return VisualLineageStatus.Stale;
        }

        if (observation.ParentBoardRevision > committedRevision ||
            observation.BoardRevision != committedRevision + visualRevisionSpan)
        {
            return VisualLineageStatus.Gap;
        }

        return VisualLineageStatus.Next;
    }

    internal static bool HasVisualLineage(BoardObservation observation) =>
        observation.ParentBoardRevision >= 0 && observation.BoardRevision > 0;

    internal static int CompareObservationOrder(BoardObservation left, BoardObservation right)
    {
        if (left.BoardRevision > 0 &&
            right.BoardRevision > 0 &&
            left.BoardRevision != right.BoardRevision)
        {
            return left.BoardRevision.CompareTo(right.BoardRevision);
        }

        if (left.QueueEpoch > 0 &&
            right.QueueEpoch > 0 &&
            left.QueueEpoch != right.QueueEpoch)
        {
            return left.QueueEpoch.CompareTo(right.QueueEpoch);
        }

        return left.TimestampTicks.CompareTo(right.TimestampTicks);
    }

}

internal enum VisualLineageStatus
{
    Unspecified,
    Next,
    Stale,
    Gap,
    Invalid,
}
