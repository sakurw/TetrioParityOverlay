using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;

namespace TetrioParity.Desktop.Diagnostics;

internal static class BoardObservationDiagnostic
{
    internal static string Describe(BoardObservation observation)
    {
        var board = observation.Board;
        var rows = new StringBuilder(board.Width * Math.Min(board.Height, BoardSnapshot.StandardHeight));
        var occupied = 0;
        var topVisibleRow = Math.Min(board.Height, BoardSnapshot.StandardHeight) - 1;
        for (var y = topVisibleRow; y >= 0; y--)
        {
            for (var x = 0; x < board.Width; x++)
            {
                var kind = board[x, y];
                if (kind != CellKind.Empty)
                {
                    occupied++;
                }

                rows.Append(CellCode(kind));
            }
        }

        var candidates = observation.PlacementCandidates.Count == 0
            ? "-"
            : string.Join(
                ';',
                observation.PlacementCandidates.Select(candidate =>
                    $"{candidate.Piece}@{string.Join(',', candidate.PlacedCells.Select(
                        cell => $"{cell.X}:{cell.Y}"))}"));
        return
            $"BOARD_OBSERVATION source={observation.SourceId} evidence={observation.Evidence} " +
            $"session={observation.SessionId} queue={observation.QueueEpoch} " +
            $"revision={observation.ParentBoardRevision}->{observation.BoardRevision} " +
            $"placements={observation.PlacementCount} garbage={observation.GarbageRowsAdded} " +
            $"confidence={observation.Confidence:F4} occupied={occupied} " +
            $"candidates={candidates} rows20_top_down={rows}";
    }

    private static char CellCode(CellKind kind) => kind switch
    {
        CellKind.Empty => '.',
        CellKind.Garbage => 'G',
        CellKind.I => 'I',
        CellKind.J => 'J',
        CellKind.L => 'L',
        CellKind.O => 'O',
        CellKind.S => 'S',
        CellKind.T => 'T',
        CellKind.Z => 'Z',
        _ => '?',
    };
}
