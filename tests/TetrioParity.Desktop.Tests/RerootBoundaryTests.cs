using System.Reflection;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Desktop;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Planning;
using TetrioParity.Tracking;
using CoreGeometry = TetrioParity.Core.Gameplay.TetrominoGeometry;
using CoreRotation = TetrioParity.Core.Gameplay.RotationState;
using CorePoint = TetrioParity.Core.ParityTracking.GridPoint;

namespace TetrioParity.Desktop.Tests;

internal static class RerootBoundaryTests
{
    public static void Run()
    {
        var before = new BoardSnapshot();
        var pose = CoreGeometry.CreatePose(CellKind.L, CoreRotation.Spawn, 0, -1);
        var after = before;
        foreach (var cell in pose.Cells) after = after.WithCell(cell.X, cell.Y, CellKind.L);
        var transition = new LockedPlacementTransition(before, after, CellKind.L,
            pose.Cells.Select(cell => new CorePoint(cell.X, cell.Y)).ToArray(), [], poseEvidence: pose);
        var commit = new BoardCommitResult(BoardCommitOutcome.ConfirmedPrediction, true, after, [], 2,
            "authoritative test fixture", transition, CellKind.L)
        {
            SessionId = 7, ParentBoardRevision = 10, BoardRevision = 11, VisualTimestampTicks = 200,
            PlacementCount = 1, PlacementTransitions = [transition],
        };
        var boundary = Convert(commit) ?? throw new InvalidOperationException("Exact single-lock boundary was not exposed.");
        Require(boundary.BeforeBoard == SearchBoard.Empty && boundary.AfterBoard == SearchBoard.FromBoardSnapshot(after) &&
            boundary.PlacedCells.OccupiedCount == 4 && boundary.HoldAction is null,
            "Boundary converter changed authoritative geometry or guessed a HOLD action.");
        foreach (var rejected in new[]
        {
            commit with { IsCommitted = false }, commit with { Outcome = BoardCommitOutcome.InitialSeed },
            commit with { Outcome = BoardCommitOutcome.HistoryLost }, commit with { PlacementCount = 0 },
            commit with { PlacementCount = 2 }, commit with { GarbageRowsAdded = 1 },
            commit with { ClearedRowsBeforeCollapse = new[] { 0 } },
        }) Require(Convert(rejected) is null, "A non-single/no-clear authoritative boundary was exposed.");

        var hiddenUnknown = new BoardSnapshot(height: 20);
        var shortTransition = new LockedPlacementTransition(hiddenUnknown, hiddenUnknown, CellKind.L,
            transition.PlacedCells, [], poseEvidence: pose);
        Require(Convert(commit with { PlacementTransition = shortTransition, PlacementTransitions = [shortTransition] }) is null,
            "Missing hidden rows were padded into reroot evidence.");
        Require(Convert(commit with { PlacementTransitions = [transition, shortTransition] }) is null,
            "A hidden-unknown alternative was allowed to contribute evidence.");

        var other = new LockedPlacementTransition(before, after.WithCell(9, 39, CellKind.Garbage), CellKind.L,
            transition.PlacedCells, [], poseEvidence: pose);
        Require(Convert(commit with { PlacementTransitions = [transition, other] }) is null,
            "Ambiguous after-board alternatives were resolved by selecting the first.");
        Console.WriteLine("PASS authoritative reroot boundary rejects seed clear garbage ambiguity and hidden loss");
    }

    private static AuthoritativeSearchLock? Convert(BoardCommitResult commit) =>
        (AuthoritativeSearchLock?)typeof(MainWindow).GetMethod("CreateDecisionLockBoundary",
            BindingFlags.NonPublic | BindingFlags.Static)!.Invoke(null, [commit]);

    private static void Require(bool value, string message)
    {
        if (!value) throw new InvalidOperationException(message);
    }
}
