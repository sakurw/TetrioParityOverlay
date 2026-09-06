using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Interop;
using System.Windows.Media;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

namespace TetrioParity.Desktop.Tests;

internal static class Program
{
    private const int ExpectedColumns = BoardSnapshot.StandardWidth;
    private const int ExpectedRows = BoardSnapshot.StandardHeight;
    private const double Epsilon = 0.5;

    [STAThread]
    private static void Main()
    {
        var app = new App
        {
            ShutdownMode = ShutdownMode.OnExplicitShutdown,
        };
        app.InitializeComponent();

        var window = new MainWindow
        {
            Width = 1120,
            Height = 760,
            Left = -20000,
            Top = -20000,
            WindowStartupLocation = WindowStartupLocation.Manual,
            ShowInTaskbar = false,
        };

        try
        {
            window.Show();
            Phase8Tests.Run(window);
            LiveControllerTests.Run();
            MainLayoutUiTests.Run(window);
            PatternDatabaseUiTests.Run();
            AssertLayout(window, 760);
            AssertMainWindowReferenceRow(window);
            AssertLayout(window, 900);
            AssertLivePublicationTransitions();
            AssertCurrentPieceRecovery();
            AssertCommittedTerrainTransitionPublication();
            AssertTSpinDiagnosticReasons();
            AssertUnifiedTransitionKinds();
            AssertHiddenRowLossRequiresRetry();
            AssertPendingOverlaySeparatesAxisFromParity();
            AssertOverlayPlacementAvoidsTarget();
            AssertOverlayCaptureContract();
        }
        finally
        {
            window.Close();
            app.Shutdown();
        }
    }

    private static void AssertCommittedTerrainTransitionPublication()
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

            var transition = CreateExactTstTransition();
            var committed = CreateCommit(transition);
            InvokePrivate(window, "PublishCommittedBoard", committed);

            var snapshot = PromoteCurrentSnapshotToConfirmedSpin(window);
            var published = snapshot.CommittedTerrainTransition;
            Assert(published is not null,
                "A committed exact T-spin did not publish transition telemetry.");
            AssertUnifiedTransitionDisplays(window, snapshot, published!);

            var rejected = committed with
            {
                Outcome = BoardCommitOutcome.RejectedUncorroborated,
                IsCommitted = false,
            };
            InvokePrivate(window, "PublishCommittedBoard", rejected);
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(ReferenceEquals(published, snapshot.CommittedTerrainTransition),
                "An uncommitted observation replaced committed transition telemetry.");

            CellKind[] nextQueue =
                [CellKind.I, CellKind.O, CellKind.S, CellKind.Z, CellKind.J];
            SetPrivateField(window, "_liveNextQueue", nextQueue);
            var nextUpdate = tracker.ApplyNext(new NextObservation(
                nextQueue,
                1,
                snapshot.TimestampTicks + 1,
                "desktop-transition-next"));
            InvokePrivate(window, "RefreshNextDisplay", nextUpdate);
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(ReferenceEquals(published, snapshot.CommittedTerrainTransition),
                "A NEXT-only update discarded the last committed transition telemetry.");

            var pending = new PendingBoardCommit(
                1,
                snapshot.TimestampTicks + 2,
                transition.AfterBoard,
                null,
                CellKind.I,
                Array.Empty<int>());
            InvokePrivate(
                window,
                "MarkLockPending",
                pending,
                new InputSignal(GameAction.HardDrop, KeyTransition.Down, pending.InputTimestampTicks));
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(ReferenceEquals(published, snapshot.CommittedTerrainTransition),
                "A pending non-T lock discarded the last T-spin telemetry.");

            InvokePrivate(
                window,
                "MarkLockPending",
                pending with { LockedPiece = CellKind.T },
                new InputSignal(
                    GameAction.HardDrop,
                    KeyTransition.Down,
                    pending.InputTimestampTicks + 1));
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.CommittedTerrainTransition is null,
                "A pending T lock retained the preceding T-spin telemetry.");

            InvokePrivate(window, "PublishCommittedBoard", committed);
            Assert(
                GetPrivateField<AnalysisSnapshot>(window, "_snapshot")
                    .CommittedTerrainTransition is not null,
                "The exact fixture could not restore committed transition telemetry.");

            var nonTTransition = CreateNonTTransition();
            InvokePrivate(window, "PublishCommittedBoard", CreateCommit(nonTTransition));
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.CommittedTerrainTransition is not null,
                "A committed non-T placement discarded the last T-spin telemetry.");

            var ordinaryT = new LockedPlacementTransition(
                transition.BeforeBoard,
                transition.AfterBoard,
                transition.Piece,
                transition.PlacedCells,
                transition.ClearedRows,
                new SpinEvidence
                {
                    LastSuccessfulActionWasRotation = false,
                    FinalRotationQuarterTurns = 1,
                });
            InvokePrivate(window, "PublishCommittedBoard", CreateCommit(ordinaryT));
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.CommittedTerrainTransition is null,
                "A committed ordinary T clear retained preceding T-spin telemetry.");
            Assert(snapshot.CurrentSpinRecognition?.Consensus ==
                   SpinRecognitionConsensus.NotSpin,
                "Explicit LastSuccessfulAction=false did not remain a non-spin recognition.");

            InvokePrivate(window, "PublishCommittedBoard", committed);
            InvokePrivate(
                window,
                "EnterHistoryRecovery",
                new BoardObservation(
                    transition.AfterBoard,
                    1,
                    snapshot.TimestampTicks + 3,
                    "desktop-transition-history-lost",
                    Evidence: BoardEvidenceKind.HistoryLost,
                    BoardRevision: 2,
                    PlacementCount: 0));
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.CommittedTerrainTransition is null,
                "History recovery retained stale committed transition telemetry.");

            InvokePrivate(window, "PublishCommittedBoard", committed);
            InvokePrivate(
                window,
                "ResetLiveAnalysis",
                new InputSignal(
                    GameAction.Retry,
                    KeyTransition.Down,
                    snapshot.TimestampTicks + 4),
                0L);
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.CommittedTerrainTransition is null,
                "Retry retained stale committed transition telemetry.");

            InvokePrivate(window, "PublishCommittedBoard", committed);
            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            var suspended = InvokePrivateResult<AnalysisSnapshot>(
                window,
                "CreateSuspendedSnapshot",
                snapshot,
                snapshot.TimestampTicks + 1);
            Assert(suspended.SyncState == SyncState.Suspended &&
                   suspended.Parity is null &&
                   suspended.NextQueue.Count == 0 &&
                   suspended.CommittedTerrainTransition is null,
                "Live stop did not create a fail-closed suspended snapshot.");

            AssertHistoryReseedDropsPlacementCandidates(window, transition);
            Console.WriteLine(
                "PASS unified transition UI is post-commit, NEXT-stable, and fail-closed");
        }
        finally
        {
            window.Close();
        }
    }

    private static void AssertTSpinDiagnosticReasons()
    {
        var exact = CreateExactTstTransition();
        var visualOnly = new LockedPlacementTransition(
            exact.BeforeBoard,
            exact.AfterBoard,
            exact.Piece,
            exact.PlacedCells,
            exact.ClearedRows);
        var diagnostic = InvokePrivateStaticResult<ValueTuple<string, string>>(
            typeof(MainWindow),
            "DescribeLegacyTSpinDiagnostic",
            CreateCommit(visualOnly),
            null);

        Assert(diagnostic.Item1 == "PoseResolved",
            "Replay false-negative diagnostic stopped at the wrong stage.");
        Assert(diagnostic.Item2 == "MissingRotationEvidence",
            "Replay false-negative diagnostic lost its reason code.");
        Console.WriteLine(
            "PASS phase-0 T-spin false-negative stage/reason characterization");
    }

    private static void AssertHiddenRowLossRequiresRetry()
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
            SetPrivateField(window, "_boardCommitGate", new AuthoritativeBoardCommitGate());
            SetPrivateField(window, "_parityAnalyzer", new CheckerboardParityAnalyzer());
            SetPrivateField(window, "_boardTracker", new DeterministicBoardTracker());

            var observation = new BoardObservation(
                BoardSnapshot.FromBottomRows("####.#####"),
                1,
                40,
                "tetrio-grid-lineage-v6:history-lost-hidden-rows",
                Evidence: BoardEvidenceKind.HistoryLost,
                ParentBoardRevision: 2,
                BoardRevision: 2,
                PlacementCount: 0);
            InvokePrivate(window, "EnterHistoryRecovery", observation);

            var snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.SyncState == SyncState.Recovering,
                "Hidden-row loss did not keep parity in fail-closed recovery.");
            Assert(snapshot.Parity is null && snapshot.AxisColumn is null,
                "Hidden-row loss exposed stale parity or axis.");
            Assert(
                RequireElement<TextBlock>(window, "BoardPipelineText").Text ==
                    "上端へ押し出し / Retry必要",
                "Hidden-row loss did not state that Retry is required.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "Retry待ち",
                "Hidden-row loss looks like an automatic rebootstrap.");
            Console.WriteLine("PASS hidden-row loss explicitly requires Retry");
        }
        finally
        {
            window.Close();
        }
    }

    private static void AssertUnifiedTransitionKinds()
    {
        var window = new MainWindow
        {
            ShowInTaskbar = false,
            WindowStartupLocation = WindowStartupLocation.Manual,
            Left = -20000,
            Top = -20000,
        };
        var overlay = new OverlayWindow();

        try
        {
            SetPrivateField(window, "_boardCommitGate", new AuthoritativeBoardCommitGate());
            SetPrivateField(window, "_parityAnalyzer", new CheckerboardParityAnalyzer());
            SetPrivateField(window, "_boardTracker", new DeterministicBoardTracker());

            foreach (var (clearCount, expectedLabel) in new[]
            {
                (1, "TSS"),
                (2, "TSD"),
                (3, "TST"),
            })
            {
                InvokePrivate(
                    window,
                    "PublishCommittedBoard",
                    CreateCommit(CreateExactTSpinTransition(clearCount)));
                var snapshot = PromoteCurrentSnapshotToConfirmedSpin(window);
                var mainClear =
                    RequireElement<TextBlock>(window, "TransitionClearText").Text;
                Assert(mainClear == expectedLabel,
                    $"Main UI mapped {clearCount} actual clears to '{mainClear}'.");

                overlay.Present(snapshot);
                var overlayClear =
                    ((TextBlock)overlay.FindName("OverlayTransitionClear")).Text;
                Assert(overlayClear == expectedLabel,
                    $"Overlay mapped {clearCount} actual clears to '{overlayClear}'.");
            }

            Console.WriteLine(
                "PASS unified transition UI maps actual 1/2/3 clears to TSS/TSD/TST");
        }
        finally
        {
            overlay.Close();
            window.Close();
        }
    }

    private static void AssertUnifiedTransitionDisplays(
        MainWindow window,
        AnalysisSnapshot snapshot,
        TerrainTransitionTelemetry telemetry)
    {
        Assert(telemetry.CanonicalFrame is not null,
            "Exact TST telemetry did not expose a canonical frame.");
        var frame = telemetry.CanonicalFrame!.Value;
        var targets = telemetry.Results.SelectMany(result => result.Targets).ToArray();
        Assert(targets.Length > 0 && targets.All(target => target.TargetParity is not null),
            "Exact TST telemetry did not expose target recounts.");
        var targetParity = targets[0].TargetParity!;
        Assert(targets.All(target =>
                target.TargetParity!.Left.Type == targetParity.Left.Type &&
                target.TargetParity.Right.Type == targetParity.Right.Type),
            "Exact TST fixture did not provide one displayable physical parity.");

        var expectedClasses = string.Join(
            "/",
            telemetry.Results
                .Select(result => result.EventClass!.Value.ToString())
                .Distinct(StringComparer.Ordinal)
                .Order(StringComparer.Ordinal));
        Assert(RequireElement<TextBlock>(window, "TransitionClearText").Text == "TST",
            "Main UI omitted the actual triple clear.");
        Assert(RequireElement<TextBlock>(window, "TransitionClassText").Text == expectedClasses,
            "Main UI omitted one or more event classes.");
        Assert(RequireElement<TextBlock>(window, "TransitionResultText").Text
                .EndsWith("確定", StringComparison.Ordinal),
            "Main UI omitted the confirmed consensus.");
        Assert(RequireElement<TextBlock>(window, "TransitionFrameText").Text ==
               $"軸{frame.AxisColumn + 1} / 段{frame.ReferenceRow + 1}",
            "Main UI omitted the canonical event frame.");
        Assert(RequireElement<TextBlock>(window, "TransitionCandidateText").Text ==
               $"候補{telemetry.PlacementTransitions.Count}",
            "Main UI omitted the retained candidate count.");
        Assert(RequireElement<TextBlock>(window, "LeftHeadingText").Text == "LEFT / T発火後",
            "Main UI retained the legacy pre-fire LEFT heading.");
        Assert(RequireElement<TextBlock>(window, "RightHeadingText").Text == "RIGHT / T発火後",
            "Main UI retained the legacy pre-fire RIGHT heading.");
        Assert(RequireElement<TextBlock>(window, "LeftTypeText").Text == targetParity.Left.Type.Symbol(),
            "Main UI did not use the unified direct recount for LEFT.");
        Assert(RequireElement<TextBlock>(window, "RightTypeText").Text == targetParity.Right.Type.Symbol(),
            "Main UI did not use the unified direct recount for RIGHT.");
        Assert(RequireElement<TextBlock>(window, "AxisText").Text == (frame.AxisColumn + 1).ToString(),
            "Main UI did not show the unified event axis.");
        Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text ==
               (frame.ReferenceRow + 1).ToString(),
            "Main UI did not show the unified event reference row.");
        Assert(RequireElement<TextBlock>(window, "StatusText").Text == "TST / 遷移確定",
            "Main UI did not identify the unified TST result as confirmed.");

        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(((TextBlock)overlay.FindName("OverlayTransitionClear")).Text == "TST",
                "Overlay omitted the actual triple clear.");
            Assert(((TextBlock)overlay.FindName("OverlayTransitionClass")).Text ==
                   expectedClasses,
                "Overlay omitted one or more event classes.");
            Assert(((TextBlock)overlay.FindName("OverlayTransitionResult")).Text ==
                   RequireElement<TextBlock>(window, "TransitionResultText").Text,
                "Main UI and overlay used different consensus states.");
            Assert(((TextBlock)overlay.FindName("OverlayTransitionFrame")).Text ==
                   $"軸{frame.AxisColumn + 1} / 段{frame.ReferenceRow + 1}",
                "Overlay omitted the canonical event frame.");
            Assert(((TextBlock)overlay.FindName("OverlayTransitionCandidate")).Text ==
                   $"候補{telemetry.PlacementTransitions.Count}",
                "Overlay omitted the retained candidate count.");
            Assert(((TextBlock)overlay.FindName("OverlayLeftHeading")).Text == "LEFT / 発火後",
                "Overlay retained the legacy pre-fire LEFT heading.");
            Assert(((TextBlock)overlay.FindName("OverlayRightHeading")).Text == "RIGHT / 発火後",
                "Overlay retained the legacy pre-fire RIGHT heading.");
            Assert(((TextBlock)overlay.FindName("OverlayLeftType")).Text ==
                   targetParity.Left.Type.Symbol(),
                "Overlay did not use the unified direct recount for LEFT.");
            Assert(((TextBlock)overlay.FindName("OverlayRightType")).Text ==
                   targetParity.Right.Type.Symbol(),
                "Overlay did not use the unified direct recount for RIGHT.");
            Assert(((TextBlock)overlay.FindName("OverlayAxis")).Text ==
                   (frame.AxisColumn + 1).ToString(),
                "Overlay did not show the unified event axis.");
            Assert(((TextBlock)overlay.FindName("OverlayStatus")).Text == "TST / 遷移確定",
                "Overlay did not identify the unified TST result as confirmed.");

            var unknown = snapshot with
            {
                CommittedTerrainTransition = new TerrainTransitionTelemetry(
                    telemetry.PlacementTransitions,
                    telemetry.Results,
                    new TransitionConsensus(
                        TransitionConsensusStatus.Unknown,
                        null,
                        null,
                        null,
                        "fixture ambiguity"),
                    telemetry.CanonicalFrame),
            };
            overlay.Present(unknown);
            Assert(((TextBlock)overlay.FindName("OverlayLeftType")).Text == "—" &&
                   ((TextBlock)overlay.FindName("OverlayRightType")).Text == "—",
                "Unknown unified consensus leaked a candidate roof into the overlay.");
            Assert(((TextBlock)overlay.FindName("OverlayStatus")).Text == "TST / 判定不能",
                "Unknown unified consensus did not fail closed in the overlay.");
            Assert(((TextBlock)overlay.FindName("OverlayTransitionResult")).Text == "不明",
                "Unknown unified consensus was not visible in the overlay state field.");
            Assert(((TextBlock)overlay.FindName("OverlayTransitionClass")).Text == "CLASS —",
                "Unknown unified consensus leaked an unverified event class.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertMainWindowReferenceRow(MainWindow window)
    {
        var referenceRow = RequireElement<TextBlock>(window, "ReferenceRowText");
        var bounds = referenceRow.TransformToAncestor(window).TransformBounds(
            new Rect(0, 0, referenceRow.ActualWidth, referenceRow.ActualHeight));
        var transitionSummary =
            RequireElement<TextBlock>(window, "TransitionSummaryText");
        var transitionFields = new[]
        {
            RequireElement<TextBlock>(window, "TransitionClearText"),
            RequireElement<TextBlock>(window, "TransitionClassText"),
            RequireElement<TextBlock>(window, "TransitionResultText"),
            RequireElement<TextBlock>(window, "TransitionFrameText"),
            RequireElement<TextBlock>(window, "TransitionCandidateText"),
            transitionSummary,
        };
        Assert(referenceRow.Text == "7", $"Expected initial reference row 7, got {referenceRow.Text}.");
        Assert(
            referenceRow.ActualWidth > 0 &&
            referenceRow.ActualHeight > 0 &&
            bounds.Top >= -Epsilon &&
            bounds.Bottom <= window.ActualHeight + Epsilon,
            $"Reference row is clipped at minimum height: {bounds}.");
        foreach (var field in transitionFields)
        {
            var fieldBounds = field.TransformToAncestor(window).TransformBounds(
                new Rect(0, 0, field.ActualWidth, field.ActualHeight));
            Assert(
                field.ActualWidth > 0 &&
                field.ActualHeight > 0 &&
                fieldBounds.Top >= -Epsilon &&
                fieldBounds.Bottom <= window.ActualHeight + Epsilon,
                $"Unified transition field is clipped at minimum height: {fieldBounds}.");
        }
        Console.WriteLine("PASS main application displays visible one-based reference row");
    }

    private static void AssertLivePublicationTransitions()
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
            var parityAnalyzer = new CheckerboardParityAnalyzer();
            var boardTracker = new DeterministicBoardTracker();
            SetPrivateField(window, "_boardCommitGate", gate);
            SetPrivateField(window, "_parityAnalyzer", parityAnalyzer);
            SetPrivateField(window, "_boardTracker", boardTracker);

            var firstBoard = BoardSnapshot.FromBottomRows("####.#####");
            var firstCommit = gate.Observe(
                new BoardObservation(
                    firstBoard,
                    1,
                    10,
                    "desktop-transition-first",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    BoardRevision: 0,
                    PlacementCount: 0),
                allowRecovery: false);
            Assert(firstCommit.IsCommitted, "Initial fixture board was not committed.");
            InvokePrivate(window, "PublishCommittedBoard", firstCommit);

            var snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is not null, "Known reference did not publish parity.");
            Assert(snapshot.AxisColumnNumber == 5, "Initial confirmed axis is incorrect.");
            Assert(snapshot.ReferenceRowNumber == 3, "Initial known reference row is incorrect.");
            Assert(snapshot.SyncState == SyncState.Tracking, "Initial commit is not tracking.");

            var hardDrop = new InputSignal(GameAction.HardDrop, KeyTransition.Down, 20);
            var pending = gate.BeginLock(hardDrop);
            Assert(pending is not null, "Hard Drop did not create a pending generation.");
            InvokePrivate(window, "MarkLockPending", pending!, hardDrop);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "Pending lock exposed stale parity.");
            Assert(snapshot.AxisColumnNumber == 5, "Pending lock lost the last confirmed axis.");
            Assert(snapshot.ReferenceRowNumber == 3, "Pending lock lost the known reference row.");
            Assert(RequireElement<TextBlock>(window, "LeftTypeText").Text == "—", "Pending lock exposed LEFT parity.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "5", "Pending lock hid the confirmed axis.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "3", "Pending lock hid the known reference row.");

            var reseedBoard = BoardSnapshot.FromBottomRows("#######.##");
            var historyLost = new BoardObservation(
                reseedBoard,
                1,
                30,
                "desktop-transition-history-lost",
                Evidence: BoardEvidenceKind.HistoryLost,
                BoardRevision: 0,
                PlacementCount: 0);
            InvokePrivate(window, "EnterHistoryRecovery", historyLost);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "HistoryLost retained stale parity.");
            Assert(snapshot.AxisColumn is null, "HistoryLost retained the old axis.");
            Assert(snapshot.ReferenceRow is null, "HistoryLost retained the old reference row.");
            Assert(snapshot.SyncState == SyncState.Recovering, "HistoryLost did not enter recovery.");

            var reseedCommit = gate.Observe(
                historyLost with { Evidence = BoardEvidenceKind.InitialConsensus },
                allowRecovery: false);
            Assert(reseedCommit.IsCommitted, "History recovery board was not re-seeded.");
            InvokePrivate(window, "PublishCommittedBoard", reseedCommit);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is not null, "Valid re-seed did not restore parity immediately.");
            Assert(snapshot.AxisColumnNumber == 8, "Re-seed did not publish the new confirmed axis.");
            Assert(snapshot.ReferenceRowNumber == 3, "Re-seed did not derive reference row 3.");
            Assert(snapshot.SyncState == SyncState.Tracking, "Valid re-seed did not resume tracking.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "8", "Main UI hid the re-seeded axis.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "3", "Main UI hid the re-seeded reference row.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "認識中",
                "Valid BoardRevision-zero re-seed did not resume tracking display.");

            gate.Reset();
            var noPairCommit = gate.Observe(
                new BoardObservation(
                    BoardSnapshot.FromBottomRows("####..####"),
                    1,
                    35,
                    "desktop-transition-no-pair",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    BoardRevision: 0,
                    PlacementCount: 0),
                allowRecovery: false);
            Assert(noPairCommit.IsCommitted, "No-pair fixture board was not committed.");
            InvokePrivate(window, "PublishCommittedBoard", noPairCommit);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "No-pair board invented parity.");
            Assert(snapshot.AxisColumnNumber == 5, "No-pair board lost its authoritative axis.");
            Assert(snapshot.ReferenceRow is null, "No-pair board invented a reference row.");
            Assert(snapshot.SyncState == SyncState.Tracking, "No-pair authoritative board is not tracking.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "5", "No-pair axis was hidden.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "—", "No-pair reference was not cleared.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "盤面確定 / 基準段なし",
                "No-pair authoritative board has the wrong status.");

            var retry = new InputSignal(GameAction.Retry, KeyTransition.Down, 40);
            InvokePrivate(window, "ResetLiveAnalysis", retry, 0L);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "Retry empty board invented parity.");
            Assert(snapshot.AxisColumnNumber == 1, "Retry did not replace the old axis with empty-board axis 1.");
            Assert(snapshot.ReferenceRow is null, "Retry empty board invented a reference row.");
            Assert(snapshot.SyncState == SyncState.Tracking, "Retry known-empty board is not tracking.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "1", "Retry empty-board axis was hidden.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "—", "Retry empty-board reference was not cleared.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "盤面確定 / 基準段なし",
                "Retry empty board did not show reference-unavailable status.");

            var firstPieceDrop = new InputSignal(GameAction.HardDrop, KeyTransition.Down, 50);
            var emptyBoardPending = gate.BeginLock(firstPieceDrop);
            Assert(emptyBoardPending is not null, "Empty-board Hard Drop did not create a pending generation.");
            InvokePrivate(window, "MarkLockPending", emptyBoardPending!, firstPieceDrop);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.SyncState == SyncState.Recovering, "Empty-board Hard Drop is not pending.");
            Assert(snapshot.AxisColumnNumber == 1, "Empty-board pending state lost the confirmed axis.");
            Assert(snapshot.ReferenceRow is null, "Empty-board pending state invented a reference row.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "盤面確定待ち",
                "Empty-board pending state was confused with a confirmed no-reference board.");
            Console.WriteLine("PASS live publication transitions keep axis and reference states independent");
        }
        finally
        {
            window.Close();
        }
    }

    private static void AssertCurrentPieceRecovery()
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

            // At 3-4 PPS the drop callback commonly precedes the NEXT image.
            // A T-spin clear can lose a frame in precisely this acknowledgement
            // window. The internal queue is a consumed suffix, not conflicting
            // lineage, and must survive a repeated recovery + board reseed.
            deterministicTracker.ApplyInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 36));
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.I &&
                deterministicTracker.Snapshot.AwaitingQueueRefresh,
                "Pending NEXT acknowledgement fixture did not promote CURRENT.");
            InvokePrivate(window, "EnterHistoryRecovery", ordinaryHistoryWithKnownFlow with { TimestampTicks = 37 });
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.I,
                "A post-drop board gap erased CURRENT while NEXT acknowledgement was pending.");
            var recoveryGate = GetPrivateField<AuthoritativeBoardCommitGate>(window, "_boardCommitGate");
            var recoveryCommit = recoveryGate.Observe(new BoardObservation(
                new BoardSnapshot(), 1, 38, "history-resync-consensus",
                Evidence: BoardEvidenceKind.InitialConsensus,
                ParentBoardRevision: 0, BoardRevision: 4, SessionId: 7), false);
            Assert(recoveryCommit.IsCommitted, "Recovery seed was not accepted.");
            InvokePrivate(window, "PublishCommittedBoard", recoveryCommit);
            Assert(deterministicTracker.Snapshot.CurrentPieceKind == CellKind.I &&
                deterministicTracker.Snapshot.AwaitingQueueRefresh,
                "An old recovery-reset flag erased independently re-established piece flow.");
            InvokePrivate(window, "ApplyLiveNextObservation", new NextObservation(
                firstQueue, 1, 32, "late-pre-drop-next", QueueEpoch: 20, SessionId: 7));
            Assert(GetPrivateField<IReadOnlyList<CellKind>>(window, "_liveNextQueue").SequenceEqual(shiftedQueue) &&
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
    private static void AssertPendingOverlaySeparatesAxisFromParity()
    {
        var overlay = new OverlayWindow();
        var noBoardContext = new AnalysisSnapshot(
            null,
            Array.Empty<CellKind>(),
            0.8,
            SyncState.Recovering,
            null,
            10);
        overlay.Present(noBoardContext);

        Assert(((TextBlock)overlay.FindName("OverlayLeftType")).Text == "—", "Pending LEFT parity was not cleared.");
        Assert(((TextBlock)overlay.FindName("OverlayRightType")).Text == "—", "Pending RIGHT parity was not cleared.");
        Assert(((TextBlock)overlay.FindName("OverlayAxis")).Text == "—", "Axis was shown without a confirmed board.");
        Assert(((TextBlock)overlay.FindName("OverlayStatus")).Text == "判定保留", "Pending status is incorrect.");
        foreach (var fieldName in new[]
        {
            "OverlayTransitionClear",
            "OverlayTransitionClass",
            "OverlayTransitionResult",
            "OverlayTransitionFrame",
            "OverlayTransitionCandidate",
        })
        {
            Assert(((TextBlock)overlay.FindName(fieldName)).Text == "—",
                $"Pending overlay transition field {fieldName} was not cleared.");
        }

        var axisOnly = noBoardContext with { BoardAxisColumn = 4 };
        overlay.Present(axisOnly);

        Assert(axisOnly.AxisColumnNumber == 5, "One-based axis projection is incorrect.");
        Assert(((TextBlock)overlay.FindName("OverlayLeftType")).Text == "—", "Axis-only state exposed LEFT parity.");
        Assert(((TextBlock)overlay.FindName("OverlayRightType")).Text == "—", "Axis-only state exposed RIGHT parity.");
        Assert(((TextBlock)overlay.FindName("OverlayAxis")).Text == "5", "Confirmed axis was hidden with parity pending.");
        var overlayLabels = Descendants(overlay)
            .OfType<TextBlock>()
            .Select(text => text.Text);
        Assert(
            !overlayLabels.Any(text =>
                text.Contains("基準段", StringComparison.Ordinal) ||
                text.Contains("REFERENCE", StringComparison.OrdinalIgnoreCase)),
            "Reference row must not be added to the overlay.");
        overlay.Close();
        Console.WriteLine("PASS pending display keeps confirmed axis independent from parity");
    }

    private static void AssertOverlayCaptureContract()
    {
        const uint wdaNone = 0;
        const uint wsExToolWindow = 0x00000080;
        const uint wsExLayered = 0x00080000;
        const int gwlExStyle = -20;
        const uint gaRoot = 2;
        const uint gwOwner = 4;

        var workArea = SystemParameters.WorkArea;
        var overlay = new OverlayWindow
        {
            Left = workArea.Left + 24,
            Top = workArea.Top + 24,
            WindowStartupLocation = WindowStartupLocation.Manual,
        };

        try
        {
            overlay.Show();
            overlay.UpdateLayout();
            var handle = new WindowInteropHelper(overlay).Handle;
            var transitionFields = new[]
            {
                (TextBlock)overlay.FindName("OverlayTransitionClear"),
                (TextBlock)overlay.FindName("OverlayTransitionClass"),
                (TextBlock)overlay.FindName("OverlayTransitionResult"),
                (TextBlock)overlay.FindName("OverlayTransitionFrame"),
                (TextBlock)overlay.FindName("OverlayTransitionCandidate"),
                (TextBlock)overlay.FindName("OverlaySpinEventStatus"),
            };

            Assert(handle != 0, "Overlay did not create a Win32 window handle.");
            Assert(overlay.Title == "TETR.IO Parity Overlay", $"Overlay title is not stable: {overlay.Title}.");
            Assert(overlay.ShowInTaskbar, "OBS capture window must not be a taskbar-hidden tool window.");
            Assert(!overlay.AllowsTransparency, "OBS capture window must not use a layered WPF transparency window.");
            Assert(
                overlay.Background is SolidColorBrush { Color.A: byte.MaxValue },
                "OBS capture window background must be opaque.");
            Assert(overlay.IsCaptureAllowed, $"Overlay did not allow capture ({overlay.CaptureAffinityErrorCode}).");
            Assert(overlay.CaptureAffinityErrorCode == 0, "Successful capture affinity setup retained an error code.");

            Assert(
                GetWindowDisplayAffinity(handle, out var affinity),
                $"GetWindowDisplayAffinity failed with Win32 error {Marshal.GetLastWin32Error()}.");
            Assert(affinity == wdaNone, $"Expected WDA_NONE, got 0x{affinity:X8}.");
            Assert(IsWindowVisible(handle), "Overlay HWND is not visible.");
            Assert(!IsIconic(handle), "Overlay HWND is minimized.");
            Assert(GetAncestor(handle, gaRoot) == handle, "Overlay HWND is not a root top-level window.");
            Assert(GetWindow(handle, gwOwner) == 0, "Overlay HWND unexpectedly has an owner.");

            var exStyle = unchecked((uint)GetWindowLong(handle, gwlExStyle));
            Assert((exStyle & wsExToolWindow) == 0, "Overlay HWND has WS_EX_TOOLWINDOW and may be hidden from capture lists.");
            Assert((exStyle & wsExLayered) == 0, "Overlay HWND has WS_EX_LAYERED and is not capture-method neutral.");
            foreach (var field in transitionFields)
            {
                var fieldBounds = field.TransformToAncestor(overlay).TransformBounds(
                    new Rect(0, 0, field.ActualWidth, field.ActualHeight));
                Assert(
                    field.ActualWidth > 0 &&
                    field.ActualHeight > 0 &&
                    fieldBounds.Top >= -Epsilon &&
                    fieldBounds.Bottom <= overlay.ActualHeight + Epsilon,
                    $"Unified overlay transition field is clipped: {fieldBounds}.");
            }

            var enumerated = false;
            _ = EnumWindows((candidate, _) =>
            {
                if (candidate != handle)
                {
                    return true;
                }

                enumerated = true;
                return false;
            }, 0);
            Assert(enumerated, "Overlay HWND was not returned by EnumWindows.");

            var title = new StringBuilder(128);
            _ = GetWindowText(handle, title, title.Capacity);
            Assert(title.ToString() == "TETR.IO Parity Overlay", $"Win32 title is not stable: {title}.");
            Console.WriteLine($"PASS overlay capture contract affinity=0x{affinity:X8} exStyle=0x{exStyle:X8}");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertOverlayPlacementAvoidsTarget()
    {
        var overlaySize = new Size(960, 360);
        var roomyWorkArea = new Rect(0, 0, 2560, 1440);
        var target = new Rect(0, 0, 1280, 720);
        var adjacent = InvokePrivateStaticResult<Point>(
            typeof(OverlayWindow),
            "ChooseOverlayPosition",
            target,
            overlaySize,
            new[] { roomyWorkArea });
        var adjacentBounds = new Rect(adjacent, overlaySize);
        Assert(
            !adjacentBounds.IntersectsWith(target) &&
            roomyWorkArea.Contains(adjacentBounds),
            "Overlay was not placed fully outside the target when same-monitor space existed.");

        var primary = new Rect(0, 0, 1920, 1080);
        var secondary = new Rect(1920, 0, 1920, 1080);
        var secondMonitor = InvokePrivateStaticResult<Point>(
            typeof(OverlayWindow),
            "ChooseOverlayPosition",
            primary,
            overlaySize,
            new[] { primary, secondary });
        var secondBounds = new Rect(secondMonitor, overlaySize);
        Assert(
            !secondBounds.IntersectsWith(primary) &&
            secondary.Contains(secondBounds),
            "Fullscreen target did not move the overlay onto an available second monitor.");

        var leftMonitor = new Rect(-1920, 0, 1920, 1080);
        var negativeCoordinates = InvokePrivateStaticResult<Point>(
            typeof(OverlayWindow),
            "ChooseOverlayPosition",
            primary,
            overlaySize,
            new[] { primary, leftMonitor });
        var negativeBounds = new Rect(negativeCoordinates, overlaySize);
        Assert(
            !negativeBounds.IntersectsWith(primary) &&
            leftMonitor.Contains(negativeBounds),
            "Negative-coordinate monitor placement was not kept in physical-pixel space.");

        var offscreen = InvokePrivateStaticResult<Point>(
            typeof(OverlayWindow),
            "ChooseOverlayPosition",
            primary,
            overlaySize,
            new[] { primary });
        Assert(
            !new Rect(offscreen, overlaySize).IntersectsWith(primary),
            "Single-monitor fullscreen fallback still overlapped the captured target.");
        Console.WriteLine("PASS overlay placement never intersects the captured client");
    }

    private static LockedPlacementTransition CreateExactTstTransition() =>
        CreateExactTSpinTransition(3);

    private static LockedPlacementTransition CreateExactTSpinTransition(int clearCount)
    {
        const int axis = 4;
        const int referenceRow = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        CoreGridPoint[] placedCells;
        switch (clearCount)
        {
            case 1:
                placedCells =
                [
                    new(4, referenceRow),
                    new(5, referenceRow),
                    new(6, referenceRow),
                    new(5, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, 4, 5, 6);
                before = before
                    .WithCell(4, referenceRow + 1, CellKind.Garbage)
                    .WithCell(6, referenceRow + 1, CellKind.Garbage);
                break;
            case 2:
                placedCells =
                [
                    new(5, referenceRow),
                    new(5, referenceRow + 1),
                    new(5, referenceRow + 2),
                    new(6, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, 5);
                before = FillAllExcept(before, referenceRow + 1, 5, 6);
                before = before.WithCell(
                    4,
                    referenceRow + 2,
                    CellKind.Garbage);
                break;
            case 3:
                placedCells =
                [
                    new(axis, referenceRow),
                    new(axis, referenceRow + 1),
                    new(axis + 1, referenceRow + 1),
                    new(axis, referenceRow + 2),
                ];
                before = FillAllExcept(before, referenceRow, axis);
                before = FillAllExcept(before, referenceRow + 1, axis, axis + 1);
                before = FillAllExcept(before, referenceRow + 2, axis);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(clearCount));
        }

        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        Assert(simulation.IsValid && simulation.AfterBoard is not null,
            $"Unified UI fixture with {clearCount} clears is not a legal placement.");
        Assert(simulation.ClearedRows.SequenceEqual(
                Enumerable.Range(referenceRow, clearCount)),
            $"Unified UI fixture with {clearCount} clears has unexpected rows.");
        return new LockedPlacementTransition(
            before,
            simulation.AfterBoard!,
            CellKind.T,
            placedCells,
            simulation.ClearedRows,
            new SpinEvidence
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = clearCount == 1 ? 0 : 1,
                KickIndex = clearCount == 2 ? 4 : 0,
            });
    }

    private static AnalysisSnapshot PromoteCurrentSnapshotToConfirmedSpin(
        MainWindow window)
    {
        var snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
        var transition = snapshot.CommittedTerrainTransition;
        Assert(transition is not null &&
               transition.PlacementTransitions.Count == transition.Results.Count &&
               transition.Results.Count > 0,
            "Confirmed UI fixture requires matching transition candidates.");
        var candidates = transition!.PlacementTransitions
            .Select((placement, index) => new CandidateSpinRecognition(
                placement,
                SpinRecognitionStatus.ConfirmedFull,
                SpinEvidenceSource.InputReconciled,
                null,
                IsReachable: true,
                RuleResult: null,
                ParityTransition: transition.Results[index],
                Diagnostic: "confirmed UI fixture"))
            .ToArray();
        snapshot = snapshot with
        {
            CurrentSpinRecognition = new TSpinRecognitionTelemetry(
                contextId: 1,
                candidates,
                SpinRecognitionConsensus.ConfirmedFull,
                SpinRecognitionStage.TerrainTransitionEvaluated,
                [SpinRecognitionFailureReason.None],
                "confirmed UI fixture"),
        };
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");
        return snapshot;
    }

    private static LockedPlacementTransition CreateNonTTransition()
    {
        var before = new BoardSnapshot();
        CoreGridPoint[] placedCells =
        [
            new(2, 0),
            new(3, 0),
            new(4, 0),
            new(4, 1),
        ];
        var after = before;
        foreach (var cell in placedCells)
        {
            after = after.WithCell(cell.X, cell.Y, CellKind.L);
        }

        return new LockedPlacementTransition(
            before,
            after,
            CellKind.L,
            placedCells,
            Array.Empty<int>());
    }

    private static BoardCommitResult CreateCommit(
        LockedPlacementTransition transition) =>
        new(
            BoardCommitOutcome.AcceptedLegalRecovery,
            IsCommitted: true,
            transition.AfterBoard,
            transition.ClearedRows,
            Generation: 1,
            "desktop-transition-fixture",
            transition)
        {
            PlacementTransitions = [transition],
        };

    private static void AssertHistoryReseedDropsPlacementCandidates(
        MainWindow window,
        LockedPlacementTransition transition)
    {
        var candidate = new BoardPlacementCandidate(
            transition.BeforeBoard,
            transition.AfterBoard,
            transition.Piece,
            transition.PlacedCells,
            transition.ClearedRows);
        var staleObservation = new BoardObservation(
            transition.AfterBoard,
            1,
            100,
            "desktop-history-reseed",
            transition.ClearedRows,
            BoardEvidenceKind.HistoryLost,
            ParentBoardRevision: 9,
            BoardRevision: 12,
            PlacementCount: 1,
            GarbageRowsAdded: 3)
        {
            PlacementCandidates = [candidate],
        };

        var reseed = InvokePrivateResult<BoardObservation>(
            window,
            "CreateHistoryReseedObservation",
            staleObservation);
        Assert(reseed.Evidence == BoardEvidenceKind.InitialConsensus,
            "History re-seed did not replace lost-history evidence.");
        Assert(reseed.ParentBoardRevision == 0 && reseed.PlacementCount == 0,
            "History re-seed retained stale transition lineage.");
        Assert(reseed.GarbageRowsAdded == 0,
            "History re-seed retained stale garbage evidence.");
        Assert(reseed.ClearedRowsBeforeCollapse is { Count: 0 },
            "History re-seed retained stale clear rows.");
        Assert(reseed.PlacementCandidates.Count == 0,
            "History re-seed retained stale visual placement candidates.");
    }

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot board,
        int row,
        params int[] emptyColumns)
    {
        var empty = emptyColumns.ToHashSet();
        for (var x = 0; x < board.Width; x++)
        {
            if (!empty.Contains(x))
            {
                board = board.WithCell(x, row, CellKind.Garbage);
            }
        }

        return board;
    }

    private static void AssertLayout(MainWindow window, double height)
    {
        window.Height = height;
        window.UpdateLayout();

        var viewport = RequireElement<Viewbox>(window, "BoardViewport");
        var board = RequireElement<UniformGrid>(window, "BoardGrid");
        var expectedCellCount = ExpectedColumns * ExpectedRows;

        Assert(board.Columns == ExpectedColumns, $"Expected {ExpectedColumns} columns, got {board.Columns}.");
        Assert(board.Rows == ExpectedRows, $"Expected {ExpectedRows} rows, got {board.Rows}.");
        Assert(board.Children.Count == expectedCellCount, $"Expected {expectedCellCount} cells, got {board.Children.Count}.");
        Assert(viewport.ActualWidth > 0 && viewport.ActualHeight > 0, "Board viewport was not arranged.");

        var viewportBounds = new Rect(0, 0, viewport.ActualWidth, viewport.ActualHeight);
        var transformedCellWidth = 0.0;
        var transformedCellHeight = 0.0;
        for (var index = 0; index < board.Children.Count; index++)
        {
            var cell = (FrameworkElement)board.Children[index];
            Assert(cell.ActualWidth > 0 && cell.ActualHeight > 0, $"Cell {index} has no rendered size.");

            var bounds = cell.TransformToAncestor(viewport).TransformBounds(
                new Rect(0, 0, cell.ActualWidth, cell.ActualHeight));
            transformedCellWidth = bounds.Width;
            transformedCellHeight = bounds.Height;
            Assert(
                bounds.Left >= viewportBounds.Left - Epsilon &&
                bounds.Top >= viewportBounds.Top - Epsilon &&
                bounds.Right <= viewportBounds.Right + Epsilon &&
                bounds.Bottom <= viewportBounds.Bottom + Epsilon,
                $"Cell {index} overflows viewport at height {height}: {bounds} vs {viewportBounds}.");
        }

        Assert(
            Math.Abs(transformedCellWidth - transformedCellHeight) <= Epsilon,
            $"Cells are not square at height {height}: {transformedCellWidth:F2}x{transformedCellHeight:F2}.");

        Console.WriteLine(
            $"PASS desktop-layout height={height:F0} cells={board.Children.Count} " +
            $"cell={transformedCellWidth:F1}x{transformedCellHeight:F1} " +
            $"viewport={viewport.ActualWidth:F1}x{viewport.ActualHeight:F1}");
    }

    private static void SetPrivateField(object target, string name, object? value)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private field {name} was not found.");
        field.SetValue(target, value);
    }

    private static T GetPrivateField<T>(object target, string name)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private field {name} was not found.");
        return field.GetValue(target) is T value
            ? value
            : throw new InvalidOperationException($"Private field {name} did not contain {typeof(T).Name}.");
    }

    private static void InvokePrivate(object target, string name, params object?[] arguments)
    {
        var method = target.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private method {name} was not found.");
        _ = method.Invoke(target, arguments);
    }

    private static T InvokePrivateResult<T>(
        object target,
        string name,
        params object?[] arguments)
    {
        var method = target.GetType().GetMethod(
            name,
            BindingFlags.Instance | BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private method {name} was not found.");
        return method.Invoke(target, arguments) is T result
            ? result
            : throw new InvalidOperationException(
                $"Private method {name} did not return {typeof(T).Name}.");
    }

    private static T InvokePrivateStaticResult<T>(
        Type targetType,
        string name,
        params object?[] arguments)
    {
        var method = targetType.GetMethod(
            name,
            BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException(
                $"Private static method {name} was not found.");
        return method.Invoke(null, arguments) is T result
            ? result
            : throw new InvalidOperationException(
                $"Private static method {name} did not return {typeof(T).Name}.");
    }

    private static IEnumerable<DependencyObject> Descendants(DependencyObject root)
    {
        foreach (var child in LogicalTreeHelper.GetChildren(root).OfType<DependencyObject>())
        {
            yield return child;
            foreach (var descendant in Descendants(child))
            {
                yield return descendant;
            }
        }
    }

    private static T RequireElement<T>(MainWindow window, string name)
        where T : FrameworkElement =>
        window.FindName(name) as T ?? throw new InvalidOperationException($"{name} was not found.");

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private delegate bool EnumWindowsProc(nint window, nint parameter);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowDisplayAffinity(nint window, out uint affinity);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool IsWindowVisible(nint window);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool IsIconic(nint window);

    [DllImport("user32.dll")]
    private static extern nint GetAncestor(nint window, uint flags);

    [DllImport("user32.dll")]
    private static extern nint GetWindow(nint window, uint command);

    [DllImport("user32.dll", EntryPoint = "GetWindowLongW")]
    private static extern int GetWindowLong(nint window, int index);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumWindows(EnumWindowsProc callback, nint parameter);

    [DllImport("user32.dll", EntryPoint = "GetWindowTextW", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(nint window, StringBuilder text, int maximumCount);
}
