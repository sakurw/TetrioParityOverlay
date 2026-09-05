using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Tests;

internal static class VisionSessionResetTests
{
    internal static void Run()
    {
        var state = new TetrioVisionSessionState();
        var firstSession = state.GetSessionId();
        var queue = new[]
        {
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
        };

        var firstRevision = state.AcceptQueue(queue);
        Assert(firstRevision == 1, "The first queue epoch is incorrect.");
        Assert(state.AcceptQueue(queue) == firstRevision,
            "An unchanged NEXT refresh advanced the semantic queue epoch.");
        state.PublishKnownCurrent(CellKind.T, 100, firstSession);
        Assert(state.GetKnownCurrent(99, firstSession) == TetrominoKind.Unknown &&
               state.GetKnownCurrent(100, firstSession) == TetrominoKind.T,
            "CURRENT knowledge crossed a future frame boundary.");
        state.PublishKnownCurrent(CellKind.I, 90, firstSession);
        Assert(state.GetKnownCurrent(110, firstSession) == TetrominoKind.T,
            "A delayed CURRENT update rolled back newer knowledge.");
        state.PublishKnownCurrent(null, 120, firstSession);
        Assert(state.GetKnownCurrent(120, firstSession) == TetrominoKind.Unknown,
            "Unknown CURRENT did not invalidate the old colour hint.");
        state.PublishKnownCurrent(CellKind.L, 130, firstSession);
        var beforeReset = state.GetQueueState();
        Assert(beforeReset.SessionId == firstSession, "The initial session changed unexpectedly.");
        Assert(beforeReset.Queue.AsSpan().SequenceEqual(queue), "The queue was not stored.");

        var secondSession = state.Reset();
        Assert(secondSession > firstSession, "Reset did not advance the vision session.");
        state.PublishKnownCurrent(CellKind.T, 150, firstSession);
        Assert(state.GetKnownCurrent(160, secondSession) == TetrominoKind.Unknown,
            "A CURRENT hint crossed the Retry session boundary.");
        var afterReset = state.GetQueueState();
        Assert(afterReset.SessionId == secondSession, "Reset returned the wrong session.");
        Assert(afterReset.Revision == 0 && afterReset.Queue.Length == 0,
            "Queue history crossed the Retry boundary.");

        Assert(!state.TryAcceptQueue(queue, firstSession, out _),
            "An observation from the old session was accepted after Retry.");
        Assert(state.TryAcceptQueue(queue, secondSession, out var currentRevision),
            "The new session did not accept its first queue.");
        Assert(currentRevision == 1, "The new session did not restart queue epochs.");

        var retrySession = state.ResetForRetry(1_000);
        var bootstrap = state.GetBootstrapState(retrySession);
        Assert(bootstrap.IsCurrentSession && bootstrap.RestartPending &&
               !bootstrap.FirstLockPending && bootstrap.KnownEmptyBoard &&
               bootstrap.RestartAtTicks == 1_000,
            "Retry bootstrap metadata is incorrect.");
        Assert(!state.TryAcceptQueue(queue, retrySession, out _),
            "An animation-frame NEXT queue was accepted during Retry bootstrap.");

        Assert(!state.ObserveInput(new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                1_001)),
            "A Hard Drop before visual readiness was accepted during Retry animation.");
        Assert(state.TakeBoundaryEvents(1_001, retrySession).Length == 0,
            "An ignored Retry-animation Hard Drop entered the boundary queue.");
        Assert(!state.TryUpdateRestartInputReadiness(true, 1_002, retrySession),
            "One ready-looking frame incorrectly enabled post-Retry input.");
        Assert(state.TryUpdateRestartInputReadiness(true, 1_003, retrySession),
            "Two consecutive fresh frames did not enable post-Retry input.");
        Assert(state.ObserveInput(new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                1_004)),
            "A Hard Drop after visual readiness was rejected.");
        bootstrap = state.GetBootstrapState(retrySession);
        Assert(bootstrap.RestartPending && bootstrap.FirstLockPending,
            "The first post-Retry lock did not enter legal-placement recovery.");
        Assert(state.TakeBoundaryEvents(1_003, retrySession).Length == 0,
            "A future Hard Drop was attached to an already captured frame.");
        Assert(!state.TryCompleteRestartBootstrap(retrySession),
            "A clean-frame completion raced past a buffered first lock.");

        var firstLock = state.TakeBoundaryEvents(1_004, retrySession);
        Assert(firstLock.Length == 1 &&
               firstLock[0].Hint == VisualBoundaryHint.Lock &&
               firstLock[0].TimestampTicks == 1_004 &&
               firstLock[0].Id > 0,
            "The first post-Retry lock was not retained with identity and time.");
        Assert(state.TryCompleteRestartBootstrapAfterPlacement(retrySession),
            "The first legal placement could not complete Retry bootstrap.");
        Assert(state.TryAcceptQueue(queue, retrySession, out var retryRevision) &&
               retryRevision == 1,
            "The first post-placement NEXT queue was not accepted as epoch one.");

        state.ObserveInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 2_000));
        state.ObserveInput(new InputSignal(GameAction.Hold, KeyTransition.Down, 2_001));
        var ordered = state.TakeBoundaryEvents(2_001, retrySession);
        Assert(ordered.Select(static item => item.Hint)
                .SequenceEqual([VisualBoundaryHint.Lock, VisualBoundaryHint.Hold]),
            "Hard Drop followed by HOLD was collapsed or reordered.");
        Assert(ordered[0].Id < ordered[1].Id,
            "Boundary identifiers are not monotonic.");

        state.ObserveInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 3_000));
        state.ObserveInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 3_001));
        var twoLocks = state.TakeBoundaryEvents(3_001, retrySession);
        Assert(twoLocks.Select(static item => item.Hint)
                .SequenceEqual([VisualBoundaryHint.Lock, VisualBoundaryHint.Lock]),
            "Two Hard Drops in one frame lost a placement boundary.");

        state.ObserveInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 4_050));
        Assert(state.TakeBoundaryEvents(4_000, retrySession).Length == 0,
            "The removed +50 ms look-ahead still consumes future input.");
        Assert(state.TakeBoundaryEvents(4_050, retrySession).Length == 1,
            "A causally eligible boundary was not delivered on the next frame.");

        Assert(TetrioBoardRecognizer.IsKnownEmptyRestartFrame(new CellKind[200]),
            "A truly empty restart frame was rejected.");
        var lowLockedO = new CellKind[200];
        SetScreen(lowLockedO, 4, 18, CellKind.O);
        SetScreen(lowLockedO, 5, 18, CellKind.O);
        SetScreen(lowLockedO, 4, 19, CellKind.O);
        SetScreen(lowLockedO, 5, 19, CellKind.O);
        Assert(!TetrioBoardRecognizer.IsKnownEmptyRestartFrame(lowLockedO),
            "A low locked tetromino was misclassified as an empty-board frame.");

        var activeAndGhost = (CellKind[])lowLockedO.Clone();
        SetScreen(activeAndGhost, 4, 1, CellKind.O);
        SetScreen(activeAndGhost, 5, 1, CellKind.O);
        SetScreen(activeAndGhost, 4, 2, CellKind.O);
        SetScreen(activeAndGhost, 5, 2, CellKind.O);
        Assert(TetrioBoardRecognizer.IsKnownEmptyRestartFrame(activeAndGhost),
            "A valid spawned active piece plus ghost was rejected.");
        var freshnessState = new TetrioVisionSessionState();
        var beforeFreshnessRetry = freshnessState.GetSessionId();
        Assert(freshnessState.TryRecordBoardFrameEvidence(
                activeAndGhost,
                0.95,
                400,
                405,
                beforeFreshnessRetry),
            "The pre-Retry visual fingerprint was not recorded.");
        var freshnessSession = freshnessState.ResetForRetry(500);
        Assert(!freshnessState.TryUpdateRestartInputReadiness(
                activeAndGhost,
                1.0,
                510,
                freshnessSession) &&
               !freshnessState.TryUpdateRestartInputReadiness(
                activeAndGhost,
                1.0,
                511,
                freshnessSession),
            "An unchanged pre-Retry active/ghost frame unlocked input as fresh gameplay.");
        Assert(!freshnessState.TryCompleteRestartBootstrap(freshnessSession),
            "A rejected pre-Retry fingerprint completed bootstrap through a side path.");
        Assert(!freshnessState.TryUpdateRestartInputReadiness(
                new CellKind[200],
                1.0,
                520,
                freshnessSession) &&
               freshnessState.TryUpdateRestartInputReadiness(
                new CellKind[200],
                1.0,
                521,
                freshnessSession),
            "Two genuinely empty post-Retry frames did not unlock input.");

        var arbitraryEight = new CellKind[200];
        for (var index = 0; index < 4; index++)
        {
            SetScreen(arbitraryEight, index, index, CellKind.T);
        }

        SetScreen(arbitraryEight, 4, 18, CellKind.T);
        SetScreen(arbitraryEight, 5, 18, CellKind.T);
        SetScreen(arbitraryEight, 4, 19, CellKind.T);
        SetScreen(arbitraryEight, 5, 19, CellKind.T);
        Assert(!TetrioBoardRecognizer.IsKnownEmptyRestartFrame(arbitraryEight),
            "Arbitrary equal-colour pixels passed the active/ghost geometry gate.");

        var misalignedActiveAndGhost = new CellKind[200];
        SetScreen(misalignedActiveAndGhost, 0, 1, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 1, 1, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 0, 2, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 1, 2, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 4, 18, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 5, 18, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 4, 19, CellKind.O);
        SetScreen(misalignedActiveAndGhost, 5, 19, CellKind.O);
        Assert(!TetrioBoardRecognizer.IsKnownEmptyRestartFrame(misalignedActiveAndGhost),
            "Horizontally misaligned active/ghost shapes passed the restart gate.");

        var transientState = new TetrioVisionSessionState();
        var transientSession = transientState.ResetForRetry(600);
        Assert(!transientState.TryUpdateRestartInputReadiness(
                new CellKind[200], 1.0, 610, transientSession) &&
               !transientState.TryUpdateRestartInputReadiness(
                arbitraryEight, 1.0, 611, transientSession) &&
               !transientState.TryUpdateRestartInputReadiness(
                new CellKind[200], 0.50, 612, transientSession),
            "A transient or low-confidence blank frame latched restart readiness.");

        var noCleanState = new TetrioVisionSessionState();
        var noCleanSession = noCleanState.ResetForRetry(5_000);
        Assert(!noCleanState.TryUpdateRestartInputReadiness(
                TetrioBoardRecognizer.IsKnownEmptyRestartFrame(activeAndGhost),
                5_005,
                noCleanSession) &&
               noCleanState.TryUpdateRestartInputReadiness(
                TetrioBoardRecognizer.IsKnownEmptyRestartFrame(activeAndGhost),
                5_006,
                noCleanSession),
            "Two active-plus-ghost frames did not enable no-clean first-lock recovery.");
        Assert(noCleanState.ObserveInput(new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                5_010)),
            "A visually enabled first Hard Drop was rejected.");
        var noCleanEvents = noCleanState.TakeBoundaryEvents(5_020, noCleanSession);
        var noCleanTracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var firstLockedBoard = new CellKind[200];
        SetScreen(firstLockedBoard, 2, 19, CellKind.L);
        SetScreen(firstLockedBoard, 3, 19, CellKind.L);
        SetScreen(firstLockedBoard, 4, 19, CellKind.L);
        SetScreen(firstLockedBoard, 4, 18, CellKind.L);
        var firstPlacement = noCleanTracker.Observe(
            firstLockedBoard,
            [],
            0,
            noCleanEvents,
            frameTimestampTicks: 5_020);
        Assert(firstPlacement?.PlacementCount == 1 &&
               firstPlacement.ParentBoardRevision == 1 &&
               firstPlacement.BoardRevision == 2,
            "The first lock could not recover from empty V1 without a clean frame.");
        Assert(noCleanState.TryCompleteRestartBootstrapAfterPlacement(noCleanSession) &&
               !noCleanState.IsRestartBootstrapPending(noCleanSession),
            "Legal first-lock recovery did not leave RestartPending.");
        var historyExitState = new TetrioVisionSessionState();
        var historyExitAt = Stopwatch.GetTimestamp();
        var historyExitSession = historyExitState.ResetForRetry(historyExitAt);
        Assert(!historyExitState.ObserveInput(new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                historyExitAt + 1)),
            "A no-ready-frame Hard Drop was incorrectly accepted.");
        Assert(historyExitState.TakeBoundaryEvents(
                historyExitAt + 2,
                historyExitSession).Length == 0,
            "A rejected no-ready-frame input entered the visual boundary queue.");
        var recoveryStep = Stopwatch.Frequency / 50;
        for (var frame = 1; frame < 4; frame++)
        {
            Assert(!historyExitState.ShouldExitRestartBootstrapForHistoryRecovery(
                    historyExitAt + (recoveryStep * frame),
                    historyExitSession),
                "Retry watchdog exited before its finite evidence window.");
        }

        Assert(historyExitState.ShouldExitRestartBootstrapForHistoryRecovery(
                historyExitAt + (recoveryStep * 4),
                historyExitSession),
            "A missed ready frame left Retry bootstrap permanently armed.");
        Assert(historyExitState.TryExitRestartBootstrapForHistoryRecovery(historyExitSession) &&
               !historyExitState.IsRestartBootstrapPending(historyExitSession),
            "Retry watchdog could not enter explicit HistoryLost recovery.");
        Assert(historyExitState.TryAcceptQueue(queue, historyExitSession, out _),
            "NEXT remained quarantined after Retry HistoryLost exit.");
        var evidenceState = new TetrioVisionSessionState();
        var evidenceSession = evidenceState.GetSessionId();
        var evidenceA = new CellKind[200];
        var evidenceB = new CellKind[200];
        SetScreen(evidenceA, 0, 19, CellKind.I);
        SetScreen(evidenceB, 1, 19, CellKind.J);
        Assert(evidenceState.TryRecordBoardFrameEvidence(
                evidenceA,
                0.91,
                100,
                105,
                evidenceSession) &&
               evidenceState.TryRecordBoardFrameEvidence(
                evidenceB,
                0.92,
                200,
                205,
                evidenceSession),
            "Capture-side board evidence was not retained.");
        var firstEvidenceBatch = evidenceState.TakeBoardFrameEvidence(150, evidenceSession);
        Assert(firstEvidenceBatch.Length == 1 &&
               firstEvidenceBatch[0].CaptureStartedAtTicks == 100 &&
               firstEvidenceBatch[0].Cells.AsSpan().SequenceEqual(evidenceA),
            "Board evidence did not drain in causal capture order.");
        var resetEvidenceSession = evidenceState.ResetForRetry(300);
        Assert(evidenceState.TakeBoardFrameEvidence(500, evidenceSession).Length == 0 &&
               evidenceState.TakeBoardFrameEvidence(500, resetEvidenceSession).Length == 0,
            "Board evidence crossed a Retry session boundary.");
        LayoutRevisionRejectsOldEvidence();
        SamplingGenerationRejectsOldRestartReadiness();
        IgnoredRetryInputOldAnimation();
        MovingGhostTerminates();
        FastFirstLock();
        Console.WriteLine("PASS vision session reset, causal boundaries, and strict bootstrap");
    }

    private static void LayoutRevisionRejectsOldEvidence()
    {
        var state = new TetrioVisionSessionState();
        var sessionId = state.GetSessionId();
        state.SetLayout(CreateLayout(900));
        var oldLayout = state.GetLayoutState();
        var boardOnlyEquivalent = CreateLayout(900) with
        {
            NextSlots = Array.Empty<PixelRect>(),
            Confidence = 0.72f,
        };
        Assert(state.TrySetLayout(
                boardOnlyEquivalent,
                sessionId,
                out var retainedFullLayout,
                out var equivalentRevision,
                out var equivalentChanged) &&
            !equivalentChanged &&
            equivalentRevision == oldLayout.Revision &&
            retainedFullLayout.NextSlots.Count == 5,
            "A board-only detection of the same field reset lineage or discarded NEXT.");

        var queueBeforeRefinement = new[]
        {
            TetrominoKind.T,
            TetrominoKind.I,
            TetrominoKind.O,
            TetrominoKind.S,
            TetrominoKind.Z,
        };
        var queueRevisionBeforeRefinement = state.AcceptQueue(queueBeforeRefinement);
        var preRefinementLayoutState = state.GetLayoutState();
        var preRefinementCells = new CellKind[200];
        SetScreen(preRefinementCells, 1, 19, CellKind.J);
        Assert(state.TryRecordBoardFrameEvidence(
                preRefinementCells,
                0.95,
                40,
                41,
                sessionId,
                preRefinementLayoutState.Revision,
                preRefinementLayoutState.SamplingGeometryRevision),
            "Pre-refinement board evidence could not be staged.");
        var jitteredSameBoard = CreateLayout(908) with
        {
            CellSize = 15.5f,
            Board = new PixelRect(908, 219, 155, 310),
        };
        for (var frame = 0; frame < 8; frame++)
        {
            var transient = oldLayout.Layout! with
            {
                Board = oldLayout.Layout!.Board with { Y = oldLayout.Layout.Board.Y + (frame % 2 == 0 ? 14 : -14) },
            };
            Assert(state.TrySetLayout(transient, sessionId, out var retained, out _, out _) &&
                retained.Board == oldLayout.Layout.Board &&
                state.GetLayoutState().SamplingGeometryRevision == preRefinementLayoutState.SamplingGeometryRevision,
                "An unstable internal-row detection displaced the sampled board or discarded frame evidence.");
        }
        for (var frame = 0; frame < 2; frame++)
        {
            Assert(state.TrySetLayout(jitteredSameBoard, sessionId, out var retained, out _, out _) &&
                retained.Board == oldLayout.Layout!.Board,
                "Sampling refinement was accepted before three consistent observations.");
        }
        Assert(state.TrySetLayout(
                jitteredSameBoard,
                sessionId,
                out var refinedLayout,
                out var refinementRevision,
                out var refinementChanged) &&
            !refinementChanged &&
            refinementRevision == oldLayout.Revision &&
            refinedLayout.Board == jitteredSameBoard.Board &&
            refinedLayout.NextSlots.Count == 5,
            "Sub-cell NEXT/grid refinement jitter created a false layout revision.");
        var queueAfterRefinement = state.GetQueueState();
        Assert(queueAfterRefinement.Revision == queueRevisionBeforeRefinement &&
               queueAfterRefinement.Queue.AsSpan().SequenceEqual(queueBeforeRefinement),
            "Equivalent layout refinement cleared the NEXT/CURRENT lineage.");
        var postRefinementLayoutState = state.GetLayoutState();
        Assert(postRefinementLayoutState.Revision == preRefinementLayoutState.Revision &&
               postRefinementLayoutState.SamplingGeometryRevision >
               preRefinementLayoutState.SamplingGeometryRevision,
            "Equivalent board refinement did not advance sampling geometry.");
        Assert(state.TakeBoardFrameEvidence(
                   100,
                   sessionId,
                   postRefinementLayoutState.Revision,
                   postRefinementLayoutState.SamplingGeometryRevision).Length == 0,
            "Cells sampled with old rectangles crossed a geometry refinement.");
        Assert(!state.TryRecordBoardFrameEvidence(
                preRefinementCells,
                0.95,
                42,
                43,
                sessionId,
                preRefinementLayoutState.Revision,
                preRefinementLayoutState.SamplingGeometryRevision),
            "A late old-geometry producer was accepted after refinement.");
        Assert(state.TryRecordBoardFrameEvidence(
                preRefinementCells,
                0.95,
                44,
                45,
                sessionId,
                postRefinementLayoutState.Revision,
                postRefinementLayoutState.SamplingGeometryRevision),
            "Current-geometry board evidence was rejected.");
        var postRefinementEvidence = state.TakeBoardFrameEvidence(
            100,
            sessionId,
            postRefinementLayoutState.Revision,
            postRefinementLayoutState.SamplingGeometryRevision);
        Assert(postRefinementEvidence.Length == 1 &&
               postRefinementEvidence[0].SamplingGeometryRevision ==
               postRefinementLayoutState.SamplingGeometryRevision,
            "Current-geometry board evidence did not retain its generation.");

        Assert(state.TryRecordBoardFrameEvidence(
                preRefinementCells,
                0.95,
                46,
                47,
                sessionId,
                postRefinementLayoutState.Revision,
                postRefinementLayoutState.SamplingGeometryRevision),
            "Metadata-only refinement control could not stage evidence.");
        var metadataOnlyRefinement = refinedLayout with
        {
            CellSize = refinedLayout.CellSize + 0.25f,
            NextSlots = refinedLayout.NextSlots
                .Select(static slot => slot with { X = slot.X + 1 })
                .ToArray(),
            Confidence = Math.Min(1.0f, refinedLayout.Confidence + 0.01f),
        };
        Assert(state.TrySetLayout(
                metadataOnlyRefinement,
                sessionId,
                out _,
                out _,
                out var metadataIdentityChanged) &&
               !metadataIdentityChanged,
            "NEXT/cell-size-only refinement changed board identity.");
        var metadataLayoutState = state.GetLayoutState();
        Assert(metadataLayoutState.SamplingGeometryRevision ==
               postRefinementLayoutState.SamplingGeometryRevision,
            "Board sampling generation changed without a board rectangle change.");
        Assert(state.TakeBoardFrameEvidence(
                   100,
                   sessionId,
                   metadataLayoutState.Revision,
                   metadataLayoutState.SamplingGeometryRevision).Length == 1,
            "NEXT/cell-size-only refinement discarded valid board evidence.");

        var weakJitter = CreateLayout(902) with
        {
            CellSize = 15.4f,
            Board = new PixelRect(902, 216, 154, 308),
            Confidence = 0.40f,
        };
        Assert(state.TrySetLayout(
                weakJitter,
                sessionId,
                out var retainedRefinement,
                out var weakRevision,
                out var weakChanged) &&
            !weakChanged &&
            weakRevision == oldLayout.Revision &&
            retainedRefinement.Board == jitteredSameBoard.Board,
            "A lower-confidence equivalent detection replaced proven sampling geometry.");

        var boardOnlyState = new TetrioVisionSessionState();
        var boardOnlySession = boardOnlyState.GetSessionId();
        boardOnlyState.SetLayout(boardOnlyEquivalent);
        var boardOnlyRevision = boardOnlyState.GetLayoutState().Revision;
        Assert(boardOnlyState.TrySetLayout(
                CreateLayout(900),
                boardOnlySession,
                out var upgradedLayout,
                out var upgradedRevision,
                out var upgradedChanged) &&
            !upgradedChanged &&
            upgradedRevision == boardOnlyRevision &&
            upgradedLayout.NextSlots.Count == 5,
            "Acquiring NEXT rectangles for the same board reset visual lineage.");

        var oldCells = new CellKind[200];
        SetScreen(oldCells, 2, 19, CellKind.T);
        Assert(state.TryRecordBoardFrameEvidence(
                oldCells,
                0.95,
                100,
                105,
                sessionId,
                oldLayout.Revision),
            "Old-layout evidence could not be staged for the revision test.");

        var distantLayout = CreateLayout(120);
        state.PublishKnownCurrent(CellKind.T, 90, sessionId);
        Assert(state.TrySetLayout(
                distantLayout,
                sessionId,
                out var firstPendingEffective,
                out var firstPendingRevision,
                out var firstPendingChanged) &&
            !firstPendingChanged &&
            firstPendingEffective.Board == jitteredSameBoard.Board &&
            firstPendingRevision == oldLayout.Revision,
            "One distant locator result immediately destroyed the active layout lineage.");
        Assert(state.TrySetLayout(
                distantLayout,
                sessionId,
                out var secondPendingEffective,
                out var secondPendingRevision,
                out var secondPendingChanged) &&
            !secondPendingChanged &&
            secondPendingEffective.Board == jitteredSameBoard.Board &&
            secondPendingRevision == oldLayout.Revision,
            "Two distant locator results prematurely destroyed the active layout lineage.");
        Assert(state.TrySetLayout(
                distantLayout,
                sessionId,
                out var effective,
                out var newRevision,
                out var changed) &&
            changed && effective.Board.X == 120 && newRevision > oldLayout.Revision,
            "Three consistent observations of a different board did not create a new layout revision.");
        Assert(state.GetKnownCurrent(110, sessionId) == TetrominoKind.Unknown,
            "The previous player's CURRENT hint survived a layout identity change.");
        Assert(!state.TryRecordBoardFrameEvidence(
                oldCells,
                0.95,
                110,
                115,
                sessionId,
                oldLayout.Revision),
            "An observer racing with layout replacement inserted stale evidence.");
        Assert(state.TakeBoardFrameEvidence(1_000, sessionId, oldLayout.Revision).Length == 0,
            "Old-layout evidence remained consumable after layout replacement.");

        var newCells = new CellKind[200];
        SetScreen(newCells, 7, 19, CellKind.I);
        Assert(state.TryRecordBoardFrameEvidence(
                newCells,
                0.96,
                120,
                125,
                sessionId,
                newRevision),
            "Current-layout evidence was rejected.");
        var current = state.TakeBoardFrameEvidence(1_000, sessionId, newRevision);
        Assert(current.Length == 1 &&
            current[0].LayoutRevision == newRevision &&
            current[0].Cells.AsSpan().SequenceEqual(newCells),
            "Current-layout evidence was not isolated from the old revision.");

        _ = state.ResetForRetry(2_000);
        Assert(state.GetLayoutState().Layout is null,
            "Retry retained a cached layout instead of forcing a fresh leftmost search.");

        static TetrioScreenLayout CreateLayout(int boardLeft)
        {
            var slots = Enumerable.Range(0, 5)
                .Select(index => new PixelRect(boardLeft + 180, 220 + (index * 42), 70, 36))
                .ToArray();
            return new TetrioScreenLayout(
                1600,
                720,
                14,
                new PixelRect(boardLeft, 212, 140, 280),
                slots,
                0.95f);
        }
    }

    private static void SamplingGenerationRejectsOldRestartReadiness()
    {
        var state = new TetrioVisionSessionState();
        var sessionId = state.ResetForRetry(100);
        state.SetLayout(new TetrioScreenLayout(
            1600,
            720,
            14,
            new PixelRect(900, 212, 140, 280),
            Enumerable.Range(0, 5)
                .Select(index => new PixelRect(1080, 220 + (index * 42), 70, 36))
                .ToArray(),
            0.95f));
        var oldGeometry = state.GetLayoutState();
        for (var frame = 0; frame < 2; frame++)
        {
            state.TrySetLayout(oldGeometry.Layout! with
            {
                Board = new PixelRect(908, 219, 155, 310),
                CellSize = 15.5f,
                Confidence = 0.96f,
            }, sessionId, out _, out _, out _);
        }
        Assert(state.TrySetLayout(
                oldGeometry.Layout! with
                {
                    Board = new PixelRect(908, 219, 155, 310),
                    CellSize = 15.5f,
                    Confidence = 0.96f,
                },
                sessionId,
                out _,
                out _,
                out var identityChanged) &&
               !identityChanged,
            "Equivalent Retry layout refinement unexpectedly changed identity.");
        var currentGeometry = state.GetLayoutState();
        Assert(currentGeometry.SamplingGeometryRevision >
               oldGeometry.SamplingGeometryRevision,
            "Retry geometry refinement did not advance sampling generation.");

        var empty = new CellKind[200];
        Assert(!state.TryUpdateRestartInputReadiness(
                empty,
                1.0,
                101,
                sessionId,
                oldGeometry.SamplingGeometryRevision) &&
               !state.TryUpdateRestartInputReadiness(
                empty,
                1.0,
                102,
                sessionId,
                oldGeometry.SamplingGeometryRevision),
            "Old-geometry frames advanced Retry input readiness.");
        Assert(!state.TryUpdateRestartInputReadiness(
                empty,
                1.0,
                103,
                sessionId,
                currentGeometry.SamplingGeometryRevision) &&
               state.TryUpdateRestartInputReadiness(
                empty,
                1.0,
                104,
                sessionId,
                currentGeometry.SamplingGeometryRevision),
            "Current-geometry readiness did not require two fresh frames.");
    }

    private static void IgnoredRetryInputOldAnimation()
    {
        var state = new TetrioVisionSessionState();
        var oldSession = state.GetSessionId();
        var oldBoard = new CellKind[200];
        SetScreen(oldBoard, 4, 1, CellKind.O);
        SetScreen(oldBoard, 5, 1, CellKind.O);
        SetScreen(oldBoard, 4, 2, CellKind.O);
        SetScreen(oldBoard, 5, 2, CellKind.O);
        SetScreen(oldBoard, 4, 18, CellKind.O);
        SetScreen(oldBoard, 5, 18, CellKind.O);
        SetScreen(oldBoard, 4, 19, CellKind.O);
        SetScreen(oldBoard, 5, 19, CellKind.O);
        Assert(state.TryRecordBoardFrameEvidence(
                oldBoard,
                1.0,
                100,
                101,
                oldSession),
            "The old-board fingerprint could not be recorded.");

        var retryAt = Stopwatch.GetTimestamp();
        var retrySession = state.ResetForRetry(retryAt);
        Assert(!state.ObserveInput(new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                retryAt + 1)),
            "A Retry-animation input was accepted before visual readiness.");

        var partialOldAnimation = new CellKind[200];
        SetScreen(partialOldAnimation, 4, 18, CellKind.O);
        SetScreen(partialOldAnimation, 5, 18, CellKind.O);
        SetScreen(partialOldAnimation, 4, 19, CellKind.O);
        SetScreen(partialOldAnimation, 5, 19, CellKind.O);
        Assert(!state.TryPromoteTentativeRestartBoundaries(
                partialOldAnimation,
                1.0,
                retryAt + 2,
                retrySession),
            "A partial pre-Retry animation was promoted as a fresh first lock.");

        var step = Stopwatch.Frequency / 50;
        for (var frame = 1; frame < 4; frame++)
        {
            Assert(!state.ShouldExitRestartBootstrapForHistoryRecovery(
                    retryAt + (step * frame),
                    retrySession),
                "The Retry watchdog exited before its bounded window.");
        }

        Assert(state.ShouldExitRestartBootstrapForHistoryRecovery(
                retryAt + (step * 4),
                retrySession) &&
               state.TryExitRestartBootstrapForHistoryRecovery(retrySession),
            "Ignored Retry input did not terminate in explicit HistoryLost.");
        Assert(state.TakeBoundaryEvents(
                retryAt + (step * 4),
                retrySession).Length == 0,
            "An ignored pre-Retry input survived as a lock boundary.");
        Assert(state.ShouldQuarantinePostRestartBoard(
                partialOldAnimation,
                retrySession) &&
               state.ShouldQuarantinePostRestartBoard(oldBoard, retrySession),
            "Exact or partial old animation escaped post-Retry quarantine.");
        Assert(!state.ShouldQuarantinePostRestartBoard(
                new CellKind[200],
                retrySession),
            "A genuinely empty board did not release post-Retry quarantine.");
    }

    private static void MovingGhostTerminates()
    {
        var state = new TetrioVisionSessionState();
        var retryAt = Stopwatch.GetTimestamp();
        var retrySession = state.ResetForRetry(retryAt);
        Assert(!state.ObserveInput(new InputSignal(
                GameAction.Hold,
                KeyTransition.Down,
                retryAt + 1)),
            "A tentative HOLD was accepted during Retry animation.");

        var step = Stopwatch.Frequency / 50;
        for (var frame = 1; frame <= 4; frame++)
        {
            var movingGhost = new CellKind[200];
            var x = frame;
            SetScreen(movingGhost, x, 18, CellKind.O);
            SetScreen(movingGhost, x + 1, 18, CellKind.O);
            SetScreen(movingGhost, x, 19, CellKind.O);
            SetScreen(movingGhost, x + 1, 19, CellKind.O);
            var frameAt = retryAt + (step * frame);
            Assert(!state.TryUpdateRestartInputReadiness(
                    movingGhost,
                    1.0,
                    frameAt,
                    retrySession),
                "A floor-only moving ghost passed the clean-board gate.");
            Assert(!state.TryPromoteTentativeRestartBoundaries(
                    movingGhost,
                    1.0,
                    frameAt,
                    retrySession),
                "A tentative HOLD was incorrectly promoted as a lock.");

            var shouldExit = state.ShouldExitRestartBootstrapForHistoryRecovery(
                frameAt,
                retrySession);
            Assert(shouldExit == (frame == 4),
                "Changing ghost pixels altered the finite Retry watchdog deadline.");
        }

        Assert(state.TryExitRestartBootstrapForHistoryRecovery(retrySession) &&
               !state.IsRestartBootstrapPending(retrySession),
            "A moving ghost left Retry bootstrap permanently armed.");
    }

    private static void FastFirstLock()
    {
        var state = new TetrioVisionSessionState();
        var retryAt = Stopwatch.GetTimestamp();
        var retrySession = state.ResetForRetry(retryAt);
        Assert(!state.ObserveInput(new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                retryAt + 1)) &&
               !state.ObserveInput(new InputSignal(
                   GameAction.HardDrop,
                   KeyTransition.Down,
                   retryAt + 2)),
            "Pre-ready Hard Drops bypassed tentative Retry handling.");

        var firstLockedBoard = new CellKind[200];
        SetScreen(firstLockedBoard, 2, 19, CellKind.L);
        SetScreen(firstLockedBoard, 3, 19, CellKind.L);
        SetScreen(firstLockedBoard, 4, 19, CellKind.L);
        SetScreen(firstLockedBoard, 4, 18, CellKind.L);
        Assert(state.TryPromoteTentativeRestartBoundaries(
                firstLockedBoard,
                1.0,
                retryAt + 3,
                retrySession),
            "Fresh first-lock pixels did not promote a tentative Hard Drop.");

        var boundaries = state.TakeBoundaryEvents(retryAt + 3, retrySession);
        Assert(boundaries.Length == 1 &&
               boundaries[0].Hint == VisualBoundaryHint.Lock &&
               boundaries[0].TimestampTicks == retryAt + 2,
            "Ignored Retry input became an extra lock or the newest lock was lost.");
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var placement = tracker.Observe(
            firstLockedBoard,
            [],
            0,
            boundaries,
            retryAt + 3);
        Assert(placement?.PlacementCount == 1 &&
               placement.ParentBoardRevision == 1 &&
               placement.BoardRevision == 2,
            "The tentative first lock was not legally reconciled from empty V1.");
        Assert(state.TryCompleteRestartBootstrapAfterPlacement(retrySession) &&
               !state.IsRestartBootstrapPending(retrySession),
            "A legal fast first lock did not complete Retry bootstrap.");
    }
    private static void SetScreen(
        CellKind[] cells,
        int x,
        int screenY,
        CellKind kind) =>
        cells[(screenY * 10) + x] = kind;
    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
