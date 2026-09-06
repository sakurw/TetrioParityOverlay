using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalBootstrapTests
{
    internal static void InitialConsensusRejectsMovingActivePiece()
    {
        var tracker = new TemporalBoardTracker();
        var settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);

        var first = (CellKind[])settled.Clone();
        AddT(first, 2, 12, CellKind.T);
        var second = (CellKind[])settled.Clone();
        AddT(second, 5, 9, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        Assert(tracker.Observe(first, queue, 1) is null, "Initial frame must only seed consensus.");
        var result = tracker.Observe(second, queue, 1);
        Assert(result is not null, "Second initial frame must produce a board.");
        Assert(result!.Mode == "initial-consensus", "Initial mode is incorrect.");
        Assert(result!.Cells.AsSpan().SequenceEqual(settled), "Moving active cells entered initial board.");
        Assert(result.PlacementCandidates.Count == 0,
            "Initial consensus exposed placement provenance.");
    }

    internal static void ExactActiveGhostPublishesCurrentWithoutQueueShift()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var current = tracker.Observe(raw, queue, 1);

        Assert(current?.Mode == "current-piece-observed",
            "An exact active/ghost pair was not published before the first NEXT shift.");
        Assert(current!.CurrentPieceKind == TetrominoKind.T,
            "Exact active/ghost evidence reported the wrong CURRENT kind.");
        Assert(current.ParentBoardRevision == current.BoardRevision &&
               current.PlacementCount == 0,
            "CURRENT-only evidence invented a board transition.");
        Same(settled, current.Cells,
            "CURRENT-only evidence changed the structural board.");
        Assert(tracker.Observe(raw, queue, 1) is null,
            "Unchanged CURRENT evidence was published on every capture frame.");
    }

    internal static void QueueEpochChangeRepublishesUnchangedCurrent()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        Assert(tracker.Observe(raw, queue, 1)?.Mode == "current-piece-observed",
            "Initial exact CURRENT was not published.");
        var newEpoch = tracker.Observe(raw, queue, 2);

        Assert(newEpoch?.Mode == "current-piece-observed" &&
               newEpoch.CurrentPieceKind == TetrominoKind.T,
            "A new NEXT epoch suppressed unchanged exact CURRENT evidence.");
        Assert(Math.Abs(newEpoch!.Confidence - 0.96) < 0.000001,
            "Exact active/ghost structural evidence changed confidence class.");
        Same(settled, newEpoch.Cells,
            "Epoch-only CURRENT publication changed the structural board.");
    }

    internal static void CollapsedFloorPieceWaitsForMotion()
    {
        var tracker = new TemporalBoardTracker();
        var collapsed = Empty();
        AddO(collapsed, 4, bottomY: 0);
        var queue = Queue(TetrominoKind.I, TetrominoKind.T, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        for (var frame = 0; frame < 4; frame++)
        {
            Assert(tracker.Observe(collapsed, queue, 1) is null,
                "A stationary active==ghost O was committed as locked terrain.");
        }
    }

    internal static void MovingCollapsedPieceSeedsOnlyStructuralBoard()
    {
        var tracker = new TemporalBoardTracker();
        var first = Empty();
        AddO(first, 2, bottomY: 0);
        var second = Empty();
        AddO(second, 6, bottomY: 0);
        var queue = Queue(TetrominoKind.I, TetrominoKind.T, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        Assert(tracker.Observe(first, queue, 1) is null,
            "Collapsed CURRENT committed on its first frame.");
        var resolved = tracker.Observe(second, queue, 1);
        Assert(resolved?.Mode == "initial-consensus" &&
               resolved.CurrentPieceKind == TetrominoKind.O,
            "A moving collapsed CURRENT did not resolve its structural board.");
        Same(Empty(), resolved!.Cells,
            "A moving collapsed CURRENT entered the structural board.");
    }

    internal static void StackConnectedCollapsedPieceWaitsDuringHistoryReseed()
    {
        var structural = Empty();
        for (var x = 3; x <= 8; x++)
        {
            Set(structural, x, 0, CellKind.Garbage);
        }

        var collapsed = (CellKind[])structural.Clone();
        AddO(collapsed, 4, bottomY: 1);
        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: collapsed);

        for (var frame = 0; frame < 4; frame++)
        {
            Assert(tracker.Observe(collapsed, [], 0) is null,
                "A stationary stack-connected active==ghost O entered history terrain.");
        }

        var moved = (CellKind[])structural.Clone();
        AddO(moved, 7, bottomY: 1);
        var resolved = tracker.Observe(moved, [], 0);
        Assert(resolved?.Mode == "history-resync-consensus" &&
               resolved.CurrentPieceKind == TetrominoKind.O,
            "Moved stack-connected CURRENT did not finish history reseed.");
        Same(structural, resolved!.Cells,
            "History reseed retained the moved collapsed CURRENT.");
    }

    internal static void LockBoundaryKeepsFormerCollapsedPieceAsTerrain()
    {
        var locked = Empty();
        AddO(locked, 0, bottomY: 0);
        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: locked);
        var beforeQueue = Queue(TetrominoKind.O, TetrominoKind.T,
            TetrominoKind.I, TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(locked, beforeQueue, 1) is null,
            "Collapsed pre-lock board resolved without causal evidence.");

        CellKind[] WithNextT(int activeBottomY)
        {
            var frame = (CellKind[])locked.Clone();
            AddT(frame, 4, 0, CellKind.T);
            AddT(frame, 4, activeBottomY, CellKind.T);
            return frame;
        }

        var afterQueue = Queue(TetrominoKind.T, TetrominoKind.I,
            TetrominoKind.S, TetrominoKind.Z, TetrominoKind.J);
        Assert(tracker.Observe(
            WithNextT(10),
            afterQueue,
            2,
            [new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 100)],
            frameTimestampTicks: 101) is null,
            "Post-lock history accepted before temporal proof.");
        Assert(tracker.Observe(
            WithNextT(9),
            afterQueue,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 102) is null,
            "Post-lock history accepted with fewer than three frames.");
        var resolved = tracker.Observe(
            WithNextT(8),
            afterQueue,
            2,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 103);
        Assert(resolved?.Mode == "history-resync-consensus",
            "A causal lock did not resolve the former collapsed piece as terrain.");
        Same(locked, resolved!.Cells,
            "A causal lock incorrectly removed the former collapsed piece.");
    }

    internal static void HoldBoundaryRepublishesSameKindCurrent()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(raw, queue, 1)?.Mode == "current-piece-observed",
            "Initial exact CURRENT was not published.");
        Assert(tracker.Observe(raw, queue, 1) is null,
            "CURRENT dedup did not suppress an identical frame.");

        var afterHold = tracker.Observe(
            raw,
            queue,
            1,
            [new VisualBoundaryEvent(2, VisualBoundaryHint.Hold, 200)],
            frameTimestampTicks: 201);
        Assert(afterHold?.Mode == "current-piece-observed" &&
               afterHold.CurrentPieceKind == TetrominoKind.T,
            "A same-kind occupied HOLD could not republish post-boundary CURRENT.");
    }

    internal static void InitialConsensusUsesEmptyRowProofWithoutMotion()
    {
        var tracker = new TemporalBoardTracker();
        var settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 0, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        Assert(tracker.Observe(raw, queue, 1) is null,
            "Initial active/ghost frame committed before consensus.");
        var initial = tracker.Observe(raw, queue, 1);

        Assert(initial?.Mode == "initial-consensus" &&
               initial.CurrentPieceKind == TetrominoKind.T,
            "An empty row below the upper pose did not prove transient pixels without movement.");
        Same(settled, initial!.Cells,
            "A motion-proven initial active/ghost pair entered the locked board.");
    }

    internal static void MisalignedGhostDoesNotPublishCurrent()
    {
        var tracker = SeedTracker(out var settled);
        var raw = (CellKind[])settled.Clone();
        AddT(raw, 5, 1, CellKind.T);
        AddT(raw, 5, 12, CellKind.T);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);

        var current = tracker.Observe(raw, queue, 1);

        Assert(current is null ||
               current.CurrentPieceKind == TetrominoKind.Unknown,
            "A one-row-wrong ghost was promoted to CURRENT evidence.");
    }

    internal static void SameColorConsecutiveLockKeepsCanonicalActiveGhostPairOutOfBoard()
    {
        var tracker = SeedTracker(out var settled);
        var locked = (CellKind[])settled.Clone();
        AddT(locked, 3, 0, CellKind.T);

        var raw = (CellKind[])locked.Clone();
        AddT(raw, 0, 2, CellKind.T);
        AddT(raw, 0, 12, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);

        Assert(result is not null,
            "A complete same-colour active/ghost pair prevented the real lock from committing.");
        Assert(result!.PlacementCount == 1,
            "Same-colour active/ghost pixels invented extra lock boundaries.");
        Same(locked, result.Cells,
            "A same-colour ghost was selected as the committed T instead of the floor lock.");
    }

    internal static void UnsupportedWrongGhostDoesNotBlockTerrain()
    {
        var tracker = SeedTracker(out var settled);
        var locked = (CellKind[])settled.Clone();
        AddT(locked, 3, 0, CellKind.T);

        var raw = (CellKind[])locked.Clone();
        AddT(raw, 0, 3, CellKind.T); // correct hard-drop projection is y=2
        AddT(raw, 0, 12, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);
        Assert(result is not null, "Unsupported ghost pixels blocked a provable locked board.");
        Same(locked, result!.Cells, "An unsupported wrong ghost entered the locked board.");
        Assert(result.CurrentPieceKind == TetrominoKind.Unknown,
            "The row-support guard invented a CURRENT identity from a wrong ghost.");
    }

    internal static void StationarySeparatedShapesRecoverWithoutMovement()
    {
        var stacked = Empty();
        AddO(stacked, 4, bottomY: 0);
        AddO(stacked, 4, bottomY: 4);
        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: stacked);

        Assert(tracker.Observe(stacked, [], 0) is null,
            "Stable same-colour locks committed before temporal consensus.");
        var result = tracker.Observe(stacked, [], 0);
        Assert(result?.Mode == "history-resync-consensus",
            "A proven empty-row gap still required soft drop/rotation to recover.");
        Same(Empty(), result!.Cells, "Unsupported active and exact floor ghost entered the board.");
    }

    internal static void TrustedCurrentHintResolvesStationaryHistory()
    {
        var settled = Empty();
        AddO(settled, 2, bottomY: 0);
        var raw = (CellKind[])settled.Clone();
        Set(raw, 3, 12, CellKind.L);
        Set(raw, 4, 13, CellKind.L); // Partial upper render; not a complete tetromino.
        var unknown = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: raw);
        for (var frame = 0; frame < 12; frame++)
            Assert(unknown.Observe(raw, [], 0) is null, "Unknown colour fixture was not genuinely ambiguous.");
        var known = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: raw);
        TemporalBoardResult? recovered = null;
        for (var frame = 1; frame <= 3 && recovered is null; frame++)
            recovered = known.Observe(raw, [], 0, Array.Empty<VisualBoundaryEvent>(), frame, TetrominoKind.L);
        Assert(recovered?.Mode == "history-resync-consensus", "Trusted CURRENT did not remove impossible O-ghost hypotheses.");
        Same(settled, recovered!.Cells, "CURRENT hint removed fixed O terrain.");
        var wrong = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: raw);
        for (var frame = 1; frame <= 4; frame++)
            Assert(wrong.Observe(raw, [], 0, Array.Empty<VisualBoundaryEvent>(), frame, TetrominoKind.I) is null,
                "Mismatching current-colour pixels were trusted.");
    }

    internal static void UnsupportedRowsRejectFragmentedCurrentWithoutLosingHistory()
    {
        var tracker = SeedTracker(out var settled);
        var queue = Queue(TetrominoKind.L, TetrominoKind.T, TetrominoKind.I, TetrominoKind.O, TetrominoKind.S);
        for (var frame = 0; frame < 120; frame++)
        {
            var raw = (CellKind[])settled.Clone();
            Set(raw, 3, 7 + frame % 8, CellKind.Z);
            Set(raw, 4, 7 + frame % 8, CellKind.T);
            Set(raw, 4, 8 + frame % 8, CellKind.L);
            var result = tracker.Observe(raw, queue, 1);
            Assert(result is null || result.Mode != "history-lost", "Floating colour fragments lost proven history.");
            if (result is not null) Same(settled, result.Cells, "A floating fragment was committed.");
        }
        var recoveryRaw = (CellKind[])settled.Clone();
        Set(recoveryRaw, 3, 12, CellKind.Z);
        Set(recoveryRaw, 5, 13, CellKind.L);
        var recovery = new TemporalBoardTracker(startsInHistoryRebootstrap: true, historyRebootstrapSeed: recoveryRaw);
        Assert(recovery.Observe(recoveryRaw, [], 0) is null, "Recovery bypassed frame consensus.");
        var restored = recovery.Observe(recoveryRaw, [], 0);
        Assert(restored is not null, "Fragmented stationary CURRENT prevented recovery.");
        Same(settled, restored!.Cells, "Unsupported fragments entered the recovered terrain.");

        // A missing captured support row must not erase the old proven cells.
        var damaged = (CellKind[])settled.Clone();
        Array.Clear(damaged, (Rows - 1) * Columns, Columns);
        var damagedResult = tracker.Observe(damaged, queue, 1);
        Assert(damagedResult is null || damagedResult.Mode == "history-lost",
            "Missing fixed terrain was silently accepted after filtering.");
    }

    internal static void NonTetrominoExtrasRespectWholeRowSupport()
    {
        var tracker = SeedTracker(out var settled);
        var locked = AddStandardLPlacement(settled);
        var raw = (CellKind[])locked.Clone();
        Set(raw, 0, 12, CellKind.T);
        Set(raw, 2, 12, CellKind.T);
        Set(raw, 4, 12, CellKind.T);
        Set(raw, 6, 12, CellKind.T);
        var shifted = Queue(TetrominoKind.I, TetrominoKind.O, TetrominoKind.S,
            TetrominoKind.Z, TetrominoKind.J);

        var result = tracker.Observe(raw, shifted, 2);
        Assert(result is not null, "Unsupported partial pixels blocked a proven lock.");
        Same(locked, result!.Cells, "Unsupported partial pixels entered a proven lock.");
        var supportedTracker = SeedTracker(out _);
        var supportedNoise = (CellKind[])locked.Clone();
        foreach (var x in new[] { 0, 2, 4, 6 }) Set(supportedNoise, x, 2, CellKind.T);
        Assert(supportedTracker.Observe(supportedNoise, shifted, 2) is null,
            "The whole-row guard stripped extras with no empty row beneath them.");
    }

}
