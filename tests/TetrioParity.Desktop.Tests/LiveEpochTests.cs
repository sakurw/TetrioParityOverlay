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
        BootstrapHoldIsIntentAndRetryNeedsImages();
        StableHoldRefreshDoesNotRepublish();
        SearchAndDisplayRespectCertainty();
        LockActionRequiresExactAuthoritativeIdentity();
        Console.WriteLine("PASS live epochs: scene/retry isolation, HOLD intent, refresh and exact lock actions");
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
        Require(history.Snapshot.GameEpoch > oldEpoch && history.Snapshot.HoldUnknown &&
            history.Snapshot.Current is null && history.Snapshot.UnresolvedHoldTransactions.Count == 0 &&
            history.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState &&
            history.Snapshot.Freshness.InitialVisualAtTicks == long.MinValue,
            "The Retry key proved visual HOLD/initial state or retained the previous transaction.");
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

    private static void SearchAndDisplayRespectCertainty()
    {
        var known = Flow();
        var tracker = new DeterministicBoardTracker().Snapshot;
        var context = new LiveDecisionContext(PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview),
            7, 2, 0, null, 30, null, 7);
        DecisionAnalysisRequest Request(CausalPieceFlowSnapshot flow) =>
            LiveDecisionSearchBridge.CreateRequest(new BoardSnapshot(), tracker, flow, context);
        Require(Request(known).CurrentPiece == CellKind.T, "Confirmed flow was not exposed to search.");
        foreach (var blocked in new[]
        {
            known with { HoldAvailabilityKnown = false },
            known with { HoldUnknown = true, HoldKnowledge = PieceFlowHoldKnowledge.Unknown },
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
        internal LiveAnalysisRuntime Runtime { get; } = new();
        internal LiveAnalysisController Controller { get; }
        internal int Publications { get; private set; }
        internal Fixture()
        {
            Controller = new(() => new(null, null, _decisions, Runtime.VisionSessionState,
                Runtime.LiveVisionSessionId, Runtime.LiveResetAtTicks, true), action => action(), Runtime,
                () => new(7, PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview)));
            Controller.ViewChanged += _ => Publications++;
            Controller.Recovery.Initialize(new TetrioVisionSessionState(), _decisions);
        }
        internal RealtimeAnalysisUpdate Update(NextObservation next) =>
            new(Runtime.Snapshot!, null, next, next.TimestampTicks, TimeSpan.Zero);
        internal RealtimeAnalysisUpdate Update(HoldObservation hold) =>
            new(Runtime.Snapshot!, null, null, hold.TimestampTicks, TimeSpan.Zero, hold);
        public void Dispose() => _decisions.DisposeAsync().AsTask().GetAwaiter().GetResult();
    }
}
