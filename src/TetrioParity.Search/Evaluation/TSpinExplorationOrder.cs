using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Evaluation;

/// <summary>Scheduling only. This never replaces the parity/hole ranking comparer.</summary>
internal static class TSpinExplorationOrder
{
    internal static int CountCompletedRows(SearchBoard board, PlacementPoseEvidence pose)
    {
        var count = board.FullRowCount;
        for (var index = 0; index < pose.Cells.Count; index++)
        {
            var row = pose.Cells[index].Y;
            var alreadyVisited = false;
            for (var previous = 0; previous < index; previous++)
                if (pose.Cells[previous].Y == row) alreadyVisited = true;
            if (alreadyVisited) continue;
            var original = board.GetRowMask(row);
            var filled = (int)original;
            foreach (var cell in pose.Cells)
                if (cell.Y == row) filled |= 1 << cell.X;
            if (original != 1023 && filled == 1023) count++;
        }
        return count;
    }
}
