using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Models;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Tests;

internal static class BoardPlacementCandidateTransportTests
{
    internal static void RunAll()
    {
        EveryVisualCandidateIsCopiedWithBottomOriginCoordinates();
        InvalidCandidatePoisonsTheWholeAdvertisedSet();
        MultiPlacementAndGarbageTransitionsPublishNoCandidates();
        Console.WriteLine("PASS board placement candidate transport (3 scenarios)");
    }

    private static void EveryVisualCandidateIsCopiedWithBottomOriginCoordinates()
    {
        var before = new CellKind[200];
        before[(2 * 10) + 3] = CellKind.Garbage;
        var after = (CellKind[])before.Clone();
        var placed = new[]
        {
            new VisualPlacementCell(4, 2),
            new VisualPlacementCell(5, 2),
            new VisualPlacementCell(6, 2),
            new VisualPlacementCell(5, 3),
        };
        foreach (var cell in placed)
        {
            after[(cell.Y * 10) + cell.X] = CellKind.T;
        }

        var t = Provenance(TetrominoKind.T, placed, before, after, [2]);
        var i = Provenance(TetrominoKind.I, placed, before, after, [2]);
        var result = Result([i, t]);
        var candidates = TetrioBoardRecognizer.ToBoardPlacementCandidates(result);

        Equal(2, candidates.Count);
        SetEqual(
            new[] { CellKind.I, CellKind.T },
            candidates.Select(static candidate => candidate.Piece));
        foreach (var candidate in candidates)
        {
            True(candidate.BeforeBoard[3, 2] == CellKind.Garbage);
            True(candidate.BeforeBoard[3, 17] == CellKind.Empty);
            SetEqual(
                placed.Select(static cell => (cell.X, cell.Y)),
                candidate.PlacedCells.Select(static cell => (cell.X, cell.Y)));
            SequenceEqual(new[] { 2 }, candidate.ClearedRowsBeforeCollapse);
        }

        var tCandidate = candidates.Single(static candidate => candidate.Piece == CellKind.T);
        var pose = NotNull(tCandidate.PoseEvidence);
        Equal(RotationState.Spawn, pose.Rotation);
        Equal(4, pose.OriginX);
        Equal(1, pose.OriginY);
        Equal(new GameplayGridPoint(5, 2), pose.Pivot);
        Equal(EvidenceConfidence.VisualExact, pose.Confidence);

        // Provenance advertises origin (4,2), but the final cells prove (4,1).
        // Non-matching advertised geometry stays usable for board sync with no pose.
        True(candidates.Single(static candidate => candidate.Piece == CellKind.I)
            .PoseEvidence is null);

        // The converted contract owns the lists and boards supplied by provenance.
        before[(2 * 10) + 3] = CellKind.Empty;
        after[(2 * 10) + 4] = CellKind.Empty;
        placed[0] = new VisualPlacementCell(0, 0);
        True(candidates[0].BeforeBoard[3, 2] == CellKind.Garbage);
        True(candidates[0].AfterBoard[4, 2] == CellKind.T);
        True(candidates[0].PlacedCells.Any(cell => cell.X == 4 && cell.Y == 2));
    }

    private static void InvalidCandidatePoisonsTheWholeAdvertisedSet()
    {
        var before = new CellKind[200];
        var after = new CellKind[200];
        VisualPlacementCell[] placed =
        [
            new(4, 2),
            new(5, 2),
            new(6, 2),
            new(5, 3),
        ];
        var valid = Provenance(TetrominoKind.T, placed, before, after, [2]);
        var invalid = new VisualPlacementProvenance(
            TetrominoKind.I,
            orientationIndex: 0,
            originX: 4,
            originY: 2,
            placed,
            before,
            after,
            [2],
            garbageRowsAdded: 1);

        var candidates = TetrioBoardRecognizer.ToBoardPlacementCandidates(
            Result([valid, invalid]));
        Equal(0, candidates.Count);
    }

    private static void MultiPlacementAndGarbageTransitionsPublishNoCandidates()
    {
        var before = new CellKind[200];
        var after = new CellKind[200];
        VisualPlacementCell[] placed =
        [
            new(4, 2),
            new(5, 2),
            new(6, 2),
            new(5, 3),
        ];
        var visual = Provenance(TetrominoKind.T, placed, before, after, [2]);

        Equal(0, TetrioBoardRecognizer.ToBoardPlacementCandidates(
            Result([visual], placementCount: 2)).Count);
        Equal(0, TetrioBoardRecognizer.ToBoardPlacementCandidates(
            Result([visual], garbageRowsAdded: 1)).Count);
    }

    private static VisualPlacementProvenance Provenance(
        TetrominoKind piece,
        IReadOnlyList<VisualPlacementCell> placed,
        IReadOnlyList<CellKind> before,
        IReadOnlyList<CellKind> after,
        IReadOnlyList<int> clears) =>
        new(
            piece,
            orientationIndex: 0,
            originX: 4,
            originY: 2,
            placed,
            before,
            after,
            clears,
            garbageRowsAdded: 0);

    private static TemporalBoardResult Result(
        IReadOnlyList<VisualPlacementProvenance> candidates,
        int placementCount = 1,
        int garbageRowsAdded = 0) =>
        new(
            new CellKind[200],
            1,
            "placement-reconciled",
            [2],
            ParentBoardRevision: 1,
            BoardRevision: 2,
            placementCount,
            ObservedAtTicks: 10,
            garbageRowsAdded)
        {
            PlacementCandidates = candidates,
        };

    private static void True(bool condition)
    {
        if (!condition)
        {
            throw new InvalidOperationException("Expected true.");
        }
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"Expected [{string.Join(",", expected)}]; actual [{string.Join(",", actual)}].");
        }
    }

    private static void SetEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.ToHashSet().SetEquals(actual))
        {
            throw new InvalidOperationException(
                $"Expected set [{string.Join(",", expected)}]; actual [{string.Join(",", actual)}].");
        }
    }

    private static T NotNull<T>(T? value) where T : class =>
        value ?? throw new InvalidOperationException("Expected a non-null value.");
}
