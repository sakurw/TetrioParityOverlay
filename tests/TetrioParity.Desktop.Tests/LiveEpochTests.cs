using TetrioParity.Core.Domain;
using TetrioParity.Desktop;
using TetrioParity.Desktop.Live;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop.Tests;

internal static class LiveEpochTests
{
    internal static void Run()
    {
        SceneBoundariesDiscardOldIntentAndImages();
        ScenePresenceStartsFreshGameBeforeNextPublication();
        FrameProcessedSceneReentryStartsFreshKnownEmptyHold();
        BootstrapHoldIsIntentAndRetryNeedsImages();
        RetryResidualHoldIsQuarantinedUntilBootstrapCompletes();
        SameLayoutInitialConsensusStartsFreshGame();
        LayoutChangeInitialConsensusStartsFreshGame();
        LayoutChangeInitialConsensusAcrossFramesStartsFreshGame();
        InitialVisualCurrentStartsSearchBeforeFirstLock();
        CurrentOnlyNoChangeUpdatesCanonicalFlow();
        StableHoldRefreshDoesNotRepublish();
        SearchAndDisplayRespectCertainty();
        LockActionRequiresExactAuthoritativeIdentity();
        Console.WriteLine("PASS live epochs: scene/retry isolation, HOLD intent, refresh and exact lock actions");
    }

    private static void FrameProcessedSceneReentryStartsFreshKnownEmptyHold()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var oldSession = runtime.LiveVisionSessionId;

        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(5, oldSession, 0)));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.S, 1, 6, "old-game", 0, oldSession)));
        var oldBoard = new BoardObservation(new BoardSnapshot(), 1, 10, "old-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: oldSession, PlacementCount: 0) { VisualCurrentPiece = CellKind.T };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, oldBoard, null, 10, TimeSpan.Zero));
        Require(history.Snapshot.Held == CellKind.S && history.Snapshot.EpochPhase == GameEpochPhase.Playing,
            "FrameProcessed fixture did not establish an occupied previous-game HOLD.");

        var sceneEvents = 0;
        fixture.Controller.Observations.SceneObserved += _ => sceneEvents++;
        for (var time = 20; time < 44; time++)
        {
            fixture.Vision.ReportSceneFrame(time, oldSession, hasGameplayLayout: false);
            fixture.Controller.Observations.ObserveFrame(fixture.Host, new(time, time));
        }
        Require(history.Snapshot.EpochPhase == GameEpochPhase.OutsideGame && sceneEvents >= 2,
            "FrameProcessed scene absence did not reach the application epoch coordinator.");
        var outsideEpoch = history.Snapshot.GameEpoch;

        fixture.Vision.ReportSceneFrame(44, oldSession, hasGameplayLayout: true);
        fixture.Controller.Observations.ObserveFrame(fixture.Host, new(44, 44));

        var fresh = history.Snapshot;
        var newSession = runtime.LiveVisionSessionId;
        Require(newSession != oldSession && fresh.GameEpoch > outsideEpoch &&
            fresh.SessionId == newSession && fresh.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
            fresh.Held is null && !fresh.HoldUnknown && fresh.HoldKnowledge == PieceFlowHoldKnowledge.Empty &&
            fresh.UnresolvedHoldTransactions.Count == 0,
            "FrameProcessed gameplay re-entry retained or unresolved the previous game's HOLD.");

        var beforeNewSessionEvent = sceneEvents;
        fixture.Vision.ReportSceneFrame(45, newSession, hasGameplayLayout: true);
        fixture.Controller.Observations.ObserveFrame(fixture.Host, new(45, 45));
        Require(sceneEvents == beforeNewSessionEvent + 1,
            "Scene notification deduplication suppressed the first visible frame of the fresh vision session.");
    }

    private static void ScenePresenceStartsFreshGameBeforeNextPublication()
    {
        foreach (var reappearingLayout in new long[] { 1, 2 })
        {
            using var fixture = new Fixture();
            var runtime = fixture.Runtime;
            var history = runtime.PieceFlowHistory!;
            var oldSession = runtime.LiveVisionSessionId;

            fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(5, oldSession, 1)));
            fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
                new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, 6, "old-game", 1, oldSession)));
            var oldBoard = new BoardObservation(new BoardSnapshot(), 1, 10, "old-game-initial",
                Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
                SessionId: oldSession, PlacementCount: 0) { VisualCurrentPiece = CellKind.I };
            fixture.Controller.BoardObservations.ApplyLiveObservation(
                new RealtimeAnalysisUpdate(runtime.Snapshot!, oldBoard, null, 10, TimeSpan.Zero));
            Require(history.Snapshot.EpochPhase == GameEpochPhase.Playing && history.Snapshot.Held == CellKind.Z,
                "Scene-reentry fixture did not establish the previous game's HOLD.");

            fixture.Controller.Epochs.ObserveScene(new(oldSession, 1, 20, false, 24));
            Require(history.Snapshot.EpochPhase == GameEpochPhase.OutsideGame,
                "A proven scene exit did not enter OutsideGame.");
            var outsideEpoch = history.Snapshot.GameEpoch;

            // This is the FrameProcessed presence signal.  No NextObservation has
            // been published for the reappearing capture yet; a changed layout is
            // also valid because OutsideGame no longer owns the old layout identity.
            fixture.Controller.Epochs.ObserveScene(new(oldSession, reappearingLayout, 30, true, 0));

            var fresh = history.Snapshot;
            Require(runtime.LiveVisionSessionId != oldSession && fresh.GameEpoch > outsideEpoch &&
                fresh.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
                fresh.SessionId == runtime.LiveVisionSessionId &&
                fresh.Held is null && !fresh.HoldUnknown &&
                fresh.HoldKnowledge == PieceFlowHoldKnowledge.Empty &&
                fresh.UnresolvedHoldTransactions.Count == 0 && runtime.LiveNextQueue.Count == 0,
                $"Gameplay scene re-entry without NEXT did not start a clean known-empty HOLD epoch (layout {reappearingLayout}).");
            Require(!history.ObserveHold(new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, 31,
                    "stale-old-game", 1, oldSession)),
                "Previous-game HOLD crossed the scene-created vision session boundary.");
        }
    }

    private static void SceneBoundariesDiscardOldIntentAndImages()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var firstEpoch = history.Snapshot.GameEpoch;
        Require(history.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
            history.Snapshot.Current is null && history.Snapshot.HoldUnknown,
            "Connecting invented initial piece facts.");
        history.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 10, 501));
        fixture.Controller.Epochs.ObserveScene(new(runtime.LiveVisionSessionId, 0, 20, false, 23));
        Require(history.Snapshot.GameEpoch == firstEpoch, "A brief scene gap started a new epoch.");
        fixture.Controller.Epochs.ObserveScene(new(runtime.LiveVisionSessionId + 1, 0, 21, false, 24));
        Require(history.Snapshot.GameEpoch == firstEpoch, "Foreign scene evidence reset the epoch.");
        fixture.Controller.Epochs.ObserveScene(new(runtime.LiveVisionSessionId, 0, 30, false, 24));
        Require(history.Snapshot.EpochPhase == GameEpochPhase.OutsideGame &&
            history.Snapshot.UnresolvedHoldTransactions.Count == 0 && runtime.LiveNextQueue.Count == 0,
            "Leaving the tracked game retained an old HOLD intent or NEXT strip.");
        var outsideEpoch = history.Snapshot.GameEpoch;
        var oldSession = runtime.LiveVisionSessionId;
        Require(!fixture.Controller.Epochs.PrepareObservation(fixture.Update(Next(40, oldSession, 1))),
            "The first reappearing image crossed the new capture boundary.");
        Require(runtime.LiveVisionSessionId != oldSession && history.Snapshot.GameEpoch > outsideEpoch &&
            history.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState,
            "A scene reappearance did not create a fresh game epoch and vision session.");
        Require(!history.ObserveHold(new(HoldVisualState.Piece, CellKind.Z, 1, 41, "epoch", 1, oldSession)),
            "Old-session HOLD initialized the new game.");
        var session = runtime.LiveVisionSessionId;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(50, session, 2)));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.L, 1, 51, "epoch", 2, session)));
        Require(history.Snapshot.Held == CellKind.L && history.Snapshot.Current is null,
            "The first HOLD/NEXT frame guessed CURRENT.");
        history.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 55, 502));
        var layoutEpoch = history.Snapshot.GameEpoch;
        Require(!fixture.Controller.Epochs.PrepareObservation(fixture.Update(Next(60, session, 3))),
            "A layout-changing frame was used to seed the new epoch.");
        Require(history.Snapshot.GameEpoch > layoutEpoch && history.Snapshot.Current is null &&
            history.Snapshot.HoldUnknown && history.Snapshot.UnresolvedHoldTransactions.Count == 0,
            "A layout/player change carried another player's flow or intent.");
        Require(!history.ObserveHold(new(HoldVisualState.Piece, CellKind.L, 1, 61, "epoch", 2, session)),
            "An old-layout HOLD entered the replacement epoch.");
    }

    private static void BootstrapHoldIsIntentAndRetryNeedsImages()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        fixture.Controller.BoardObservations.ApplyLiveInput(new(
            new(GameAction.Hold, KeyTransition.Down, 10, 601), false, false, 0));
        Require(history.Snapshot.RecentHoldTransactions.Count == 1 &&
            history.Snapshot.RecentHoldTransactions[0].IsPreSpawn && history.Snapshot.Current is null,
            "Vision bootstrap rejection discarded IRS intent or accepted it without images.");
        fixture.Controller.BoardObservations.ApplyLiveInput(new(
            new(GameAction.Hold, KeyTransition.Down, 11, 601, true), false, true, 0));
        Require(history.Snapshot.RecentHoldTransactions.Count == 1,
            "A repeat keydown created a second HOLD transaction.");
        var oldEpoch = history.Snapshot.GameEpoch;
        fixture.Controller.Recovery.ResetLiveAnalysis(new(GameAction.Retry, KeyTransition.Down, 20), 0);
        Require(history.Snapshot.GameEpoch > oldEpoch && history.Snapshot.Held is null &&
            !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty &&
            history.Snapshot.Current is null && history.Snapshot.UnresolvedHoldTransactions.Count == 0 &&
            history.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
            history.Snapshot.Freshness.InitialVisualAtTicks == long.MinValue,
            "Retry did not start from a known-empty HOLD while still waiting for fresh CURRENT/NEXT pixels.");
    }

    private static void RetryResidualHoldIsQuarantinedUntilBootstrapCompletes()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var oldSession = runtime.LiveVisionSessionId;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, 10,
                "old-game-hold", 0, oldSession)));
        Require(history.Snapshot.Held == CellKind.Z,
            "Retry residual fixture did not establish the previous game's HOLD.");

        fixture.Controller.BoardObservations.ApplyLiveInput(new(
            new(GameAction.Retry, KeyTransition.Down, 20), true, true, 0));
        var retrySession = runtime.LiveVisionSessionId;
        Require(retrySession != oldSession && fixture.Vision.IsRestartBootstrapPending(retrySession) &&
            history.Snapshot.Held is null && !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty,
            "Retry did not establish a fresh known-empty HOLD/session before residual pixels arrived.");

        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, 20,
                "retry-residual-old-hold", runtime.LiveLayoutRevision, retrySession)));
        Require(history.Snapshot.Held is null && !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty,
            "Residual pre-Retry HOLD pixels re-entered the new session during restart bootstrap.");

        Require(!fixture.Vision.TryUpdateRestartInputReadiness(true, 22, retrySession) &&
            fixture.Vision.TryUpdateRestartInputReadiness(true, 23, retrySession) &&
            fixture.Vision.TryCompleteRestartBootstrap(retrySession),
            "Retry residual fixture could not complete the visual bootstrap.");
        var retryInitial = new BoardObservation(new BoardSnapshot(), 1, 20,
            "retry-initial-same-source-time", Evidence: BoardEvidenceKind.InitialConsensus,
            ParentBoardRevision: 0, BoardRevision: 1, SessionId: retrySession, PlacementCount: 0)
        {
            VisualCurrentPiece = CellKind.T,
        };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, retryInitial, null, 20, TimeSpan.Zero));
        Require(history.Snapshot.Held is null && !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty,
            "A HOLD image quarantined during Retry was replayed from the same-frame cache after bootstrap.");

        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.I, 1, 24,
                "post-retry-hold", runtime.LiveLayoutRevision, retrySession)));
        Require(history.Snapshot.Held == CellKind.I && !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Piece,
            "A genuine post-Retry HOLD was still blocked after restart bootstrap completed.");
    }

    private static void SameLayoutInitialConsensusStartsFreshGame()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var session = runtime.LiveVisionSessionId;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(5, session, 1)));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.T, 1, 6, "old-game", 1, session)));
        var firstSeed = new BoardObservation(new BoardSnapshot(), 1, 10, "old-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.I };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, firstSeed, null, firstSeed.TimestampTicks, TimeSpan.Zero));
        Require(history.Snapshot.EpochPhase == GameEpochPhase.Playing && history.Snapshot.Held == CellKind.T,
            "Old-game fixture did not establish the HOLD value to isolate.");

        var oldEpoch = history.Snapshot.GameEpoch;
        const long newFrameAt = 30;
        var newNext = Next(newFrameAt, session, 1);
        var newHold = new HoldObservation(
            HoldVisualState.Piece, CellKind.J, 1, newFrameAt,
            "new-game-hold", 1, session);
        // The realtime host publishes NEXT and HOLD before BOARD for one capture.
        // Temporal board consensus is allowed to refer to an older source time.
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, null, newNext, newFrameAt, TimeSpan.Zero));
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, null, null, newFrameAt, TimeSpan.Zero, newHold));
        var secondSeed = new BoardObservation(new BoardSnapshot(), 1, 20, "new-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.L };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, secondSeed, null, newFrameAt, TimeSpan.Zero));

        var fresh = history.Snapshot;
        Require(fresh.GameEpoch > oldEpoch && fresh.EpochPhase == GameEpochPhase.Playing &&
            fresh.Current == CellKind.L && fresh.Held is null && !fresh.HoldUnknown &&
            fresh.HoldKnowledge == PieceFlowHoldKnowledge.Empty &&
            fresh.UnresolvedHoldTransactions.Count == 0 && runtime.LiveNextQueue.SequenceEqual(newNext.Pieces) &&
            fresh.Freshness.InitialVisualAtTicks == secondSeed.TimestampTicks,
            "Fresh GameStart did not retain NEXT/CURRENT while isolating the previous game's HOLD residue.");

        runtime.HistoryReseedPending = true;
        runtime.Snapshot = runtime.Snapshot! with { SyncState = SyncState.Recovering };
        var recoveringEpoch = history.Snapshot.GameEpoch;
        var thirdSeed = new BoardObservation(new BoardSnapshot(), 1, 30, "next-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.S };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, thirdSeed, null, thirdSeed.TimestampTicks, TimeSpan.Zero));
        var recoveredFresh = history.Snapshot;
        Require(recoveredFresh.GameEpoch > recoveringEpoch && recoveredFresh.Current == CellKind.S &&
            recoveredFresh.Held is null && !recoveredFresh.HoldUnknown &&
            recoveredFresh.HoldKnowledge == PieceFlowHoldKnowledge.Empty,
            "Fresh initial consensus was ignored or failed to establish a known-empty HOLD while recovery state was still latched.");
    }

    private static void LayoutChangeInitialConsensusStartsFreshGame()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var session = runtime.LiveVisionSessionId;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(5, session, 1)));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, 6, "old-game", 1, session)));
        var firstSeed = new BoardObservation(new BoardSnapshot(), 1, 10, "old-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.I };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, firstSeed, null, firstSeed.TimestampTicks, TimeSpan.Zero));
        Require(history.Snapshot.Held == CellKind.Z && runtime.LiveLayoutRevision == 1,
            "Layout-change fixture did not establish the previous game's HOLD/layout.");

        var oldEpoch = history.Snapshot.GameEpoch;
        var secondSeed = new BoardObservation(new BoardSnapshot(), 1, 20, "new-layout-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.L };
        var next = Next(secondSeed.TimestampTicks, session, 2);
        var newLayoutHold = new HoldObservation(
            HoldVisualState.Piece, CellKind.J, 1, secondSeed.TimestampTicks,
            "new-layout-hold", 2, session);
        // Match RealtimeAnalysisHost: NEXT establishes the new layout first,
        // HOLD follows, then BOARD publishes the fresh InitialConsensus.
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, null, next, secondSeed.TimestampTicks,
                TimeSpan.Zero));
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, null, null, secondSeed.TimestampTicks,
                TimeSpan.Zero, newLayoutHold));
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, secondSeed, null, secondSeed.TimestampTicks,
                TimeSpan.Zero));

        var fresh = history.Snapshot;
        Require(fresh.GameEpoch > oldEpoch && fresh.EpochPhase == GameEpochPhase.Playing &&
            runtime.LiveLayoutRevision == 2 && fresh.Current == CellKind.L &&
            fresh.Held is null && !fresh.HoldUnknown &&
            fresh.HoldKnowledge == PieceFlowHoldKnowledge.Empty &&
            fresh.UnresolvedHoldTransactions.Count == 0 && runtime.LiveNextQueue.SequenceEqual(next.Pieces),
            "Layout-changing GameStart did not retain NEXT/CURRENT while isolating the previous game's HOLD residue.");
    }

    private static void LayoutChangeInitialConsensusAcrossFramesStartsFreshGame()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var session = runtime.LiveVisionSessionId;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(5, session, 1)));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, 6, "old-game", 1, session)));
        var firstSeed = new BoardObservation(new BoardSnapshot(), 1, 10, "old-game-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.I };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, firstSeed, null, 10, TimeSpan.Zero));
        Require(history.Snapshot.Held == CellKind.Z && runtime.LiveLayoutRevision == 1,
            "Cross-frame layout fixture did not establish the previous game's HOLD/layout.");

        var oldEpoch = history.Snapshot.GameEpoch;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(Next(20, session, 2)));
        Require(history.Snapshot.GameEpoch > oldEpoch && runtime.LiveLayoutRevision == 2 &&
            history.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
            history.Snapshot.HoldUnknown,
            "Layout boundary did not isolate the old game while waiting for BOARD classification.");

        // In the real host, a changed-layout NEXT can be observed one capture before
        // temporal BOARD bootstrap is ready.  The later capture publishes NEXT/HOLD
        // before BOARD again.  Its HOLD can still be residual pixels from the old game
        // and must not seed the pending layout epoch.
        const long boardFrameAt = 30;
        var freshNext = Next(boardFrameAt, session, 2);
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(freshNext));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.Z, 1, boardFrameAt,
                "old-game-residual", 2, session)));
        var secondSeed = new BoardObservation(new BoardSnapshot(), 1, 25, "new-layout-delayed-initial",
            Evidence: BoardEvidenceKind.InitialConsensus, ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0) { VisualCurrentPiece = CellKind.L };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, secondSeed, null, boardFrameAt, TimeSpan.Zero));

        var fresh = history.Snapshot;
        Require(fresh.GameEpoch > oldEpoch + 1 && fresh.EpochPhase == GameEpochPhase.Playing &&
            runtime.LiveLayoutRevision == 2 && fresh.Current == CellKind.L &&
            fresh.Held is null && !fresh.HoldUnknown &&
            fresh.HoldKnowledge == PieceFlowHoldKnowledge.Empty &&
            fresh.UnresolvedHoldTransactions.Count == 0 && runtime.LiveNextQueue.SequenceEqual(freshNext.Pieces),
            "A delayed InitialConsensus failed to upgrade the pending layout boundary to a clean GameStart.");

        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.S, 1, 31,
                "stale-old-layout", 1, session)));
        Require(history.Snapshot.Held is null && !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty && runtime.LiveLayoutRevision == 2,
            "A stale old-layout HOLD changed the fresh game's layout or known-empty HOLD.");

        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.J, 1, 32,
                "new-game-hold", 2, session)));
        Require(history.Snapshot.Held == CellKind.J && !history.Snapshot.HoldUnknown &&
            history.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Piece,
            "A current-layout post-boundary HOLD was not accepted after the clean GameStart.");
    }

    private static void StableHoldRefreshDoesNotRepublish()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var hold = new HoldObservation(HoldVisualState.Piece, CellKind.J, 1, 10, "epoch", 0,
            runtime.LiveVisionSessionId);
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(hold));
        var publications = fixture.Publications;
        var before = runtime.Snapshot;
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new HoldObservation(HoldVisualState.Piece, CellKind.J, 1, 20, "epoch", 0, runtime.LiveVisionSessionId)));
        Require(runtime.PieceFlowHistory!.Snapshot.Freshness.HoldAtTicks == 20 &&
            fixture.Publications == publications && ReferenceEquals(before, runtime.Snapshot),
            "An unchanged HOLD refresh repainted or resubmitted a search context.");
    }

    private static void InitialVisualCurrentStartsSearchBeforeFirstLock()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var session = runtime.LiveVisionSessionId;
        var board = new BoardObservation(
            new BoardSnapshot(),
            1,
            10,
            "initial-visual-current",
            Evidence: BoardEvidenceKind.InitialConsensus,
            ParentBoardRevision: 0,
            BoardRevision: 1,
            SessionId: session,
            PlacementCount: 0)
        {
            VisualCurrentPiece = CellKind.T,
        };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, board, null, board.TimestampTicks, TimeSpan.Zero));

        var flow = history.Snapshot;
        Require(flow.Current == CellKind.T && flow.EpochPhase == GameEpochPhase.Playing &&
            flow.LastLockAtTicks == long.MinValue,
            "Initial visual CURRENT did not enter canonical PieceFlow before the first lock.");
        var request = LiveDecisionSearchBridge.CreateRequest(
            board.Board,
            runtime.BoardTracker!.Snapshot,
            flow,
            new LiveDecisionContext(PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview),
                7, board.BoardRevision, 0, null, board.TimestampTicks, null, session));
        Require(request.CurrentPiece == CellKind.T &&
            request.HoldKnowledge == DecisionHoldKnowledge.Unknown &&
            request.HeldPiece is null && !request.HoldAvailable,
            "Move-1 search was suppressed or invented HOLD facts after initial CURRENT recognition.");
    }

    private static void CurrentOnlyNoChangeUpdatesCanonicalFlow()
    {
        using var fixture = new Fixture();
        var runtime = fixture.Runtime;
        var history = runtime.PieceFlowHistory!;
        var session = runtime.LiveVisionSessionId;
        var board = new BoardObservation(
            new BoardSnapshot(), 1, 10, "visual-current-seed",
            Evidence: BoardEvidenceKind.InitialConsensus,
            ParentBoardRevision: 0, BoardRevision: 1,
            SessionId: session, PlacementCount: 0)
        {
            VisualCurrentPiece = CellKind.T,
        };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, board, null, 10, TimeSpan.Zero));
        fixture.Controller.BoardObservations.ApplyLiveObservation(fixture.Update(
            new NextObservation([CellKind.I, CellKind.O, CellKind.J, CellKind.L, CellKind.S],
                1, 11, "visual-current", SessionId: session, LayoutRevision: 1)));
        history.ObserveInput(new(GameAction.HardDrop, KeyTransition.Down, 20, 700));
        Require(history.Snapshot.Current is null && history.Snapshot.AwaitingNext,
            "HardDrop intent fixture unexpectedly proved CURRENT.");

        var currentOnly = board with
        {
            TimestampTicks = 21,
            SourceId = "current-piece-observed",
            Evidence = BoardEvidenceKind.StableConsensus,
            ParentBoardRevision = 1,
            BoardRevision = 1,
            VisualCurrentPiece = CellKind.I,
        };
        fixture.Controller.BoardObservations.ApplyLiveObservation(
            new RealtimeAnalysisUpdate(runtime.Snapshot!, currentOnly, null, 21, TimeSpan.Zero));

        Require(runtime.BoardCommitGate!.CommittedVisualRevision == 1 &&
            runtime.BoardPipeline == "確定済み" &&
            history.Snapshot.Current == CellKind.I && history.Snapshot.AwaitingNext,
            "A NoChange current-only frame failed to update canonical CURRENT or incorrectly proved the lock.");
    }

    private static void SearchAndDisplayRespectCertainty()
    {
        var known = Flow();
        var tracker = new DeterministicBoardTracker().Snapshot;
        var context = new LiveDecisionContext(PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview),
            7, 2, 0, null, 30, null, 7);
        DecisionAnalysisRequest Request(CausalPieceFlowSnapshot flow) =>
            LiveDecisionSearchBridge.CreateRequest(new BoardSnapshot(), tracker, flow, context);
        Require(Request(known).CurrentPiece == CellKind.T, "Confirmed flow was not exposed to search.");
        var unknownAvailability = Request(known with { HoldAvailabilityKnown = false });
        Require(unknownAvailability.CurrentPiece == CellKind.T &&
            unknownAvailability.HoldKnowledge == DecisionHoldKnowledge.KnownPiece &&
            unknownAvailability.HeldPiece == CellKind.I && !unknownAvailability.HoldAvailable,
            "Unknown HOLD availability suppressed CURRENT or invented availability.");
        var unknownHold = Request(known with
        {
            HoldUnknown = true,
            HoldKnowledge = PieceFlowHoldKnowledge.Unknown,
            HoldAvailabilityKnown = false,
        });
        Require(unknownHold.CurrentPiece == CellKind.T &&
            unknownHold.HoldKnowledge == DecisionHoldKnowledge.Unknown &&
            unknownHold.HeldPiece is null && !unknownHold.HoldAvailable,
            "Unknown HOLD suppressed CURRENT or leaked guessed HOLD facts into search.");
        foreach (var blocked in new[]
        {
            known with { AwaitingNext = true },
            known with { EpochPhase = GameEpochPhase.Recovering },
            known with { EpochPhase = GameEpochPhase.OutsideGame },
        }) Require(Request(blocked).CurrentPiece is null, "Unconfirmed flow started a search.");
        Require(PieceFlowDisplay.From(known with { HoldAvailabilityKnown = false }).HoldAvailable is null,
            "Unknown HOLD availability was rendered as available/used.");
        var refreshed = known with { LastNextAtTicks = 100, TimestampTicks = 100,
            Freshness = new(100, 99, 30, 10) };
        Require(!LiveAnalysisStateReducer.HasDecisionFlowChanged(known, refreshed),
            "Freshness-only changes invalidated decision work.");
        Require(LiveAnalysisStateReducer.HasDecisionFlowChanged(known,
            known with { HoldAvailabilityKnown = false }), "A certainty change failed to invalidate decision work.");
    }

    private static void LockActionRequiresExactAuthoritativeIdentity()
    {
        var boundary = new AuthoritativeSearchLock(SearchBoard.Empty, SearchBoard.Empty,
            CellKind.T, SearchBitboard.Empty, null, null, 7, 1, 2, 1, 30);
        var known = Flow();
        foreach (var (actual, expected) in new[]
        {
            (ConfirmedHoldAction.None, PieceFlowHoldAction.None),
            (ConfirmedHoldAction.StoreCurrentAndTakeNext, PieceFlowHoldAction.StoreCurrentAndTakeNext),
            (ConfirmedHoldAction.SwapKnownPiece, PieceFlowHoldAction.SwapKnownPiece),
        }) Require(LiveDecisionSearchBridge.ReconcileLockAction(boundary,
            known with { LastLockHoldAction = actual })?.HoldAction == expected,
            "A confirmed authoritative HOLD action was not mapped exactly.");
        foreach (var unknown in new[]
        {
            known with { SessionId = 8 }, known with { LastAuthoritativeLockRevision = 3 },
            known with { LastAuthoritativeLockAtTicks = 31 }, known with { LastLockHoldAction = null },
            known with { HoldUnknown = true }, known with { HoldAvailabilityKnown = false },
        }) Require(LiveDecisionSearchBridge.ReconcileLockAction(boundary, unknown)?.HoldAction is null,
            "A mismatched/unknown action was guessed at the reroot boundary.");
    }

    private static CausalPieceFlowSnapshot Flow() => new(CellKind.T, CellKind.I, false, true,
        new[] { CellKind.O, CellKind.S }, false, 30, 30, 1, 0, 30)
    {
        GameEpoch = 1, TurnId = 2, SessionId = 7, EpochPhase = GameEpochPhase.Playing,
        HoldAvailabilityKnown = true, HoldKnowledge = PieceFlowHoldKnowledge.Piece,
        LastLockHoldAction = ConfirmedHoldAction.None, LastAuthoritativeLockRevision = 2,
        LastAuthoritativeLockAtTicks = 30, Certainty = PieceFlowCertainty.Confirmed,
    };

    private static NextObservation Next(long timestamp, long session, long layout) =>
        new([CellKind.T, CellKind.I, CellKind.O, CellKind.J, CellKind.L], 1, timestamp, "epoch",
            SessionId: session, LayoutRevision: layout);

    private static void Require(bool value, string message)
    {
        if (!value) throw new InvalidOperationException(message);
    }

    private sealed class Fixture : IDisposable
    {
        private readonly LatestDecisionAnalysisCoordinator _decisions = new();
        internal object Host { get; } = new();
        internal TetrioVisionSessionState Vision { get; } = new();
        internal LiveAnalysisRuntime Runtime { get; } = new();
        internal LiveAnalysisController Controller { get; }
        internal int Publications { get; private set; }
        internal Fixture()
        {
            Controller = new(() => new(Host, null, _decisions, Vision,
                Runtime.LiveVisionSessionId, Runtime.LiveResetAtTicks, true), action => action(), Runtime,
                () => new(7, PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview)));
            Controller.ViewChanged += _ => Publications++;
            Controller.Recovery.Initialize(Vision, _decisions);
        }
        internal RealtimeAnalysisUpdate Update(NextObservation next) =>
            new(Runtime.Snapshot!, null, next, next.TimestampTicks, TimeSpan.Zero);
        internal RealtimeAnalysisUpdate Update(HoldObservation hold) =>
            new(Runtime.Snapshot!, null, null, hold.TimestampTicks, TimeSpan.Zero, hold);
        public void Dispose() => _decisions.DisposeAsync().AsTask().GetAwaiter().GetResult();
    }
}
