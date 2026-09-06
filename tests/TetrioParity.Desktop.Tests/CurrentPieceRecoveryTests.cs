using System.Reflection;
using System.Windows;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop.Tests;

internal static class CurrentPieceRecoveryTests
{
    internal static void Run()
    {
        var window = new MainWindow
        {
            ShowInTaskbar = false,
            WindowStartupLocation = WindowStartupLocation.Manual,
            Left = -20000,
            Top = -20000,
        };

        try
        {
            var gate = new AuthoritativeBoardCommitGate();
            var tracker = new DeterministicBoardTracker();
            SetPrivateField(window, "_boardCommitGate", gate);
            SetPrivateField(window, "_parityAnalyzer", new CheckerboardParityAnalyzer());
            SetPrivateField(window, "_boardTracker", tracker);
            SetPrivateField(window, "_liveVisionSessionId", 7L);
            SetPrivateField(window, "_lastGameEpochBoundaryAtTicks", 1L);

            CellKind[] firstQueue =
                [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O];
            CellKind[] shiftedQueue =
                [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S];
            CellKind[] secondShiftQueue =
                [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z];
            tracker.ResetForRetry(new InputSignal(
                GameAction.Retry,
                KeyTransition.Down,
                1));
            tracker.SeedBoard(new BoardSnapshot(), 2);
            tracker.ApplyNext(new NextObservation(
                firstQueue,
                1,
                3,
                "desktop-current",
                QueueEpoch: 1,
                SessionId: 7));
            tracker.ApplyInput(new InputSignal(
                GameAction.Hold,
                KeyTransition.Down,
                4));
            tracker.ApplyNext(new NextObservation(
                shiftedQueue,
                1,
                5,
                "desktop-current",
                QueueEpoch: 2,
                SessionId: 7));
            var provenLockShift = tracker.ApplyNext(new NextObservation(
                secondShiftQueue,
                1,
                6,
                "desktop-current",
                QueueEpoch: 3,
                SessionId: 7));
            Assert(tracker.Snapshot.SyncState == TrackerSyncState.Recovering &&
                   !tracker.Snapshot.HasAuthoritativeBoard &&
                   tracker.Snapshot.CurrentPieceKind == CellKind.I &&
                   provenLockShift.Snapshot.RecoveryProvenance ==
                       TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift,
                "A lock-only NEXT shift did not enter board recovery with proven CURRENT.");
            SetPrivateField(window, "_liveNextQueue", secondShiftQueue);
            // The application now consumes only canonical evidence. The pose
            // tracker above remains a disposable characterization fixture.
            var canonical = new CausalPieceFlowHistory();
            canonical.Reset(1, true, 7);
            canonical.ConfirmInitialVisualState(2, 7);
            canonical.ObserveNext(new(firstQueue, 1, 3, "desktop-canonical", SessionId: 7));
            canonical.ObserveLock(new(4, 7, 0, 1));
            canonical.ObserveNext(new(shiftedQueue, 1, 5, "desktop-canonical", SessionId: 7));
            canonical.ObserveNext(new(secondShiftQueue, 1, 6, "desktop-canonical", SessionId: 7));
            Assert(canonical.Snapshot.Current == CellKind.I, "Canonical lock evidence did not establish CURRENT.");
            SetPrivateField(window, "_pieceFlowHistory", canonical);

            var recoverable = new BoardObservation(
                new BoardSnapshot().WithCell(0, 0, CellKind.Garbage),
                1,
                7,
                "tetrio-grid-lineage-v6:history-lost",
                Evidence: BoardEvidenceKind.HistoryLost,
                QueueEpoch: 3,
                ParentBoardRevision: 1,
                BoardRevision: 1,
                SessionId: 7,
                PlacementCount: 0);
            InvokePrivate(window, "EnterHistoryRecovery", recoverable);
            Assert(tracker.Snapshot.CurrentPieceKind == CellKind.I &&
                   tracker.Snapshot.NextQueue.SequenceEqual(secondShiftQueue) &&
                   !tracker.Snapshot.HasAuthoritativeBoard &&
                   tracker.Snapshot.SyncState == TrackerSyncState.Recovering,
                "History recovery did not retain proven piece flow while suspending stale-board authority.");

            var reseed = gate.Observe(
                recoverable with
                {
                    Evidence = BoardEvidenceKind.InitialConsensus,
                    ParentBoardRevision = 0,
                    BoardRevision = 1,
                },
                allowRecovery: false);
            Assert(reseed.IsCommitted, "CURRENT recovery fixture did not reseed the board.");
            InvokePrivate(window, "PublishCommittedBoard", reseed);
            Assert(tracker.Snapshot.CurrentPieceKind == CellKind.I &&
                   tracker.Snapshot.NextQueue.SequenceEqual(secondShiftQueue),
                "Completed history reseed erased proven CURRENT/NEXT lineage.");

            var identityChange = recoverable with
            {
                TimestampTicks = 8,
                SourceId = "tetrio-grid-lineage-v6:layout-changed-history-lost",
            };
            InvokePrivate(window, "EnterHistoryRecovery", identityChange);
            Assert(tracker.Snapshot.CurrentPieceKind is null &&
                   tracker.Snapshot.NextQueue.Count == 0,
                "A true visual-player identity change retained foreign piece flow.");

            var ordinaryTracker = new DeterministicBoardTracker();
            var ordinaryBoard = new BoardSnapshot()
                .WithCell(2, 0, CellKind.Garbage);
            ordinaryTracker.SeedBoard(
                ordinaryBoard,
                20,
                new BoardResyncOptions(
                    PreserveActivePiece: false,
                    ResetPieceFlow: true));
            ordinaryTracker.ApplyNext(new NextObservation(
                firstQueue,
                1,
                21,
                "desktop-current",
                QueueEpoch: 10,
                SessionId: 7));
            SetPrivateField(window, "_boardTracker", ordinaryTracker);
            SetPrivateField(window, "_liveNextQueue", firstQueue);
            var sameBoardHistory = recoverable with
            {
                Board = ordinaryBoard,
                TimestampTicks = 23,
                QueueEpoch = 10,
            };
            InvokePrivate(window, "EnterHistoryRecovery", sameBoardHistory);
            Assert(ordinaryTracker.Snapshot.CurrentPieceKind is null &&
                   ordinaryTracker.Snapshot.NextQueue.Count == 0,
                "Generic HistoryLost preserved piece flow from a self-compared old board.");

            var changedBoardHistory = sameBoardHistory with
            {
                Board = ordinaryBoard.WithCell(3, 0, CellKind.Garbage),
                TimestampTicks = 24,
            };
            InvokePrivate(window, "EnterHistoryRecovery", changedBoardHistory);
            Assert(ordinaryTracker.Snapshot.CurrentPieceKind is null &&
                   ordinaryTracker.Snapshot.NextQueue.Count == 0,
                "Same NEXT preserved piece flow across a changed authoritative board.");

            Assert(typeof(MainWindow).GetMethod(
                       "ApplyVisualCurrentPiece",
                       BindingFlags.Instance | BindingFlags.NonPublic) is null,
                "Desktop still exposes a direct visual active-piece CURRENT path.");

            var deterministicTracker = new DeterministicBoardTracker();
            deterministicTracker.ResetForRetry(new InputSignal(
                GameAction.Retry,
                KeyTransition.Down,
                30));
            deterministicTracker.SeedBoard(new BoardSnapshot(), 31);
            deterministicTracker.ApplyNext(new NextObservation(
                firstQueue,
                1,
                32,
                "desktop-current",
                QueueEpoch: 20,
                SessionId: 7));
            deterministicTracker.ApplyInput(new InputSignal(
                GameAction.Hold,
                KeyTransition.Down,
                33));
            deterministicTracker.ApplyNext(new NextObservation(
                shiftedQueue,
                1,
                34,
                "desktop-current",
                QueueEpoch: 21,
                SessionId: 7));
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.T &&
                   deterministicTracker.Snapshot.CurrentPieceIsDeterministic &&
                   deterministicTracker.Snapshot.RecoveryProvenance ==
                       TrackerRecoveryProvenance.None,
                "NEXT/HOLD fixture did not establish independent CURRENT lineage.");
            SetPrivateField(window, "_boardTracker", deterministicTracker);
            SetPrivateField(window, "_liveNextQueue", shiftedQueue);
            canonical = new CausalPieceFlowHistory();
            canonical.Reset(30, true, 7);
            canonical.ConfirmInitialVisualState(31, 7);
            canonical.ObserveNext(new(firstQueue, 1, 32, "desktop-canonical", SessionId: 7));
            canonical.ObserveLock(new(33, 7, 0, 1));
            canonical.ObserveNext(new(shiftedQueue, 1, 34, "desktop-canonical", SessionId: 7));
            SetPrivateField(window, "_pieceFlowHistory", canonical);
            var ordinaryHistoryWithKnownFlow = new BoardObservation(
                new BoardSnapshot(),
                0.96,
                35,
                "tetrio-grid-lineage-v6:history-lost",
                Evidence: BoardEvidenceKind.HistoryLost,
                QueueEpoch: 21,
                ParentBoardRevision: 1,
                BoardRevision: 1,
                SessionId: 7,
                PlacementCount: 0);
            InvokePrivate(window, "EnterHistoryRecovery", ordinaryHistoryWithKnownFlow);
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.T &&
                   deterministicTracker.Snapshot.NextQueue.SequenceEqual(shiftedQueue),
                "Ordinary board-history recovery erased independent NEXT/HOLD CURRENT lineage.");

            // A drop callback commonly precedes the NEXT image. The pose
            // prediction may advance, but it cannot prove public CURRENT.
            deterministicTracker.ApplyInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 36));
            canonical.ObserveInput(new(GameAction.HardDrop, KeyTransition.Down, 36));
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.I &&
                deterministicTracker.Snapshot.AwaitingQueueRefresh,
                "Pending NEXT acknowledgement fixture did not promote CURRENT.");
            Assert(canonical.Snapshot.Current != CellKind.I && canonical.Snapshot.AwaitingNext,
                "A HardDrop intent alone promoted public CURRENT.");
            InvokePrivate(window, "EnterHistoryRecovery", ordinaryHistoryWithKnownFlow with { TimestampTicks = 37 });
            Assert(canonical.Snapshot.Current is null && deterministicTracker.Snapshot.CurrentPieceKind is null,
                "A new recovery epoch retained an unconfirmed drop prediction.");
            // Fresh NEXT plus a real lock re-establish flow while board reseed
            // is pending; a latched reset must not erase these newer facts.
            InvokePrivate(window, "ApplyLiveNextObservation", new NextObservation(
                shiftedQueue, 1, 38, "recovery-next", SessionId: 7));
            canonical.ObserveLock(new(39, 7, 0, 3));
            InvokePrivate(window, "ApplyLiveNextObservation", new NextObservation(
                secondShiftQueue, 1, 40, "recovery-next", SessionId: 7));
            var recoveryGate = GetPrivateField<AuthoritativeBoardCommitGate>(window, "_boardCommitGate");
            var recoveryCommit = recoveryGate.Observe(new BoardObservation(
                new BoardSnapshot(), 1, 41, "history-resync-consensus",
                Evidence: BoardEvidenceKind.InitialConsensus,
                ParentBoardRevision: 0, BoardRevision: 4, SessionId: 7), false);
            Assert(recoveryCommit.IsCommitted, "Recovery seed was not accepted.");
            InvokePrivate(window, "PublishCommittedBoard", recoveryCommit);
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.I &&
                canonical.Snapshot.Current == CellKind.I && !canonical.Snapshot.AwaitingNext,
                "An old recovery-reset flag erased independently re-established piece flow.");
            InvokePrivate(window, "ApplyLiveNextObservation", new NextObservation(
                firstQueue, 1, 32, "late-pre-drop-next", QueueEpoch: 20, SessionId: 7));
            Assert(GetPrivateField<IReadOnlyList<CellKind>>(window, "_liveNextQueue").SequenceEqual(secondShiftQueue) &&
                deterministicTracker.Snapshot.CurrentPieceKind == CellKind.I,
                "A rejected stale NEXT frame rolled back displayed queue or recovery lineage.");

            var heldResolver = typeof(MainWindow).GetMethod(
                "ResolveDecisionHeldPiece",
                BindingFlags.Static | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException(
                    "ResolveDecisionHeldPiece was not found.");
            Assert(heldResolver.Invoke(
                       null,
                       [DecisionHoldKnowledge.Unknown, CellKind.J]) is null,
                "Unknown HOLD leaked a nominal held piece into DecisionAnalysisRequest.");
            Assert(Equals(
                    heldResolver.Invoke(
                        null,
                        [DecisionHoldKnowledge.KnownPiece, CellKind.J]),
                    CellKind.J),
                "Known HOLD discarded its proven held piece.");

            var pendingGate = new AuthoritativeBoardCommitGate();
            var pendingSeed = pendingGate.Observe(
                new BoardObservation(
                    new BoardSnapshot(),
                    1,
                    30,
                    "desktop-pending-seed",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    ParentBoardRevision: 0,
                    BoardRevision: 1),
                allowRecovery: false);
            Assert(pendingSeed.IsCommitted,
                "Pending-search fixture could not seed its commit gate.");
            var pendingTracker = new DeterministicBoardTracker();
            pendingTracker.SeedBoard(new BoardSnapshot(), 30);
            var pendingSignal = new InputSignal(
                GameAction.HardDrop,
                KeyTransition.Down,
                31);
            Assert(pendingGate.BeginLock(pendingSignal) is not null &&
                   pendingGate.PendingCount == 1,
                "Pending-search fixture did not arm a lock generation.");
            var coordinator = new LatestDecisionAnalysisCoordinator();
            try
            {
                SetPrivateField(window, "_boardCommitGate", pendingGate);
                SetPrivateField(window, "_boardTracker", pendingTracker);
                SetPrivateField(window, "_pieceFlowHistory", null); // This case isolates the board-commit guard.
                SetPrivateField(window, "_decisionCoordinator", coordinator);
                SetPrivateField(window, "_snapshot", new AnalysisSnapshot(
                    null,
                    Array.Empty<CellKind>(),
                    1,
                    SyncState.Tracking,
                    pendingSignal,
                    31));
                InvokePrivate(window, "ScheduleDecisionAnalysis");
                var pendingSnapshot =
                    GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
                Assert(pendingSnapshot.CurrentDecisionAnalysis?.State ==
                           DecisionAnalysisState.Unavailable &&
                       pendingSnapshot.CurrentDecisionAnalysis.Reason!.Contains(
                           "盤面履歴",
                           StringComparison.Ordinal),
                    "NEXT refresh scheduled search against a pre-lock committed board.");
            }
            finally
            {
                coordinator.DisposeAsync().AsTask().GetAwaiter().GetResult();
                SetPrivateField(window, "_decisionCoordinator", null);
            }

            Console.WriteLine(
                "PASS CURRENT survives same-lineage reseed, rejects identity changes, and has no visual active-piece path");
        }
        finally
        {
            window.Close();
        }
    }
    private static void SetPrivateField(object target, string name, object? value) => LiveTestAccess.Set(target, name, value);
    private static T GetPrivateField<T>(object target, string name) => LiveTestAccess.Get(target, name) is T value
        ? value : throw new InvalidOperationException($"{name} did not contain {typeof(T).Name}.");
    private static void InvokePrivate(object target, string name, params object?[] arguments) =>
        LiveTestAccess.Method(target, name).Invoke(target, arguments);
    private static void Assert(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
