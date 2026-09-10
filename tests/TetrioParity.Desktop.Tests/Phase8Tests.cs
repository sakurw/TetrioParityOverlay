using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using GameplayKickOffset = TetrioParity.Core.Gameplay.KickOffset;
using TrackingBoardCommitOutcome = TetrioParity.Tracking.BoardCommitOutcome;
using TrackingBoardCommitResult = TetrioParity.Tracking.BoardCommitResult;

namespace TetrioParity.Desktop.Tests;

internal static class Phase8Tests
{
    public static void Run(MainWindow window)
    {
        ArgumentNullException.ThrowIfNull(window);
        var originalBoard = GetPrivateField<BoardSnapshot>(window, "_board");
        var originalSnapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
        try
        {
            AssertDefaultBindingsAndLiveEdits(window);
            CalibrationTests.Run(window);
            NextSearchGuardTests.Run(window);
            AssertKnownPrefixLabels();
            AssertAnytimeCoverageLabels();
            RerootBoundaryTests.Run();
            AssertIndependentFlowSurvivesRecovery(window);
            AssertMaxTotalPiecesSetting(window);
            AssertReadableMainLayout(window);
            AssertCurrentDecisionGuideAndDetail(window);
            AssertCurrentBoardWinsWhileSearching(window);
            AssertDecisionPublicationsAreCoalesced(window);
            AssertExplicitReasonWinsWithoutCurrentBoard(window);
            AssertSpinRecognitionDiagnosticsAreDetailOnly(window);
            AssertSpinTerminalDistinctions(window);
            AssertConfirmedSpinEventSurvivesDecisionLifecycle(window);
            AssertStructuredSpinCommitLog();
            AssertNoPreviousOrIndependentNextMoveFields(window);
            AssertPersistentSearchUi(window);
            Console.WriteLine("PASS phase8 Guide/Detail and OBS latest-decision presentation");
        }
        finally
        {
            SetPrivateField(window, "_board", originalBoard);
            SetPrivateField(window, "_snapshot", originalSnapshot);
            InvokePrivate(window, "RenderAll");
        }
    }

    private static void AssertAnytimeCoverageLabels()
    {
        var presentation = typeof(MainWindow).Assembly.GetType("TetrioParity.Desktop.DecisionAnalysisPresentation")!;
        string Format(SearchCoverageStatus status) => InvokePrivateStaticResult<string>(presentation, "FormatCoverage", status, 7);
        Assert(Format(SearchCoverageStatus.BestFound) == "発見済み最善 / 未証明", "Discovery best was presented as certified.");
        Assert(Format(SearchCoverageStatus.HighQualitySet).Contains("未証明", StringComparison.Ordinal), "A good set was presented as a complete Top 5.");
        Assert(Format(SearchCoverageStatus.Searching).Contains("探索継続中", StringComparison.Ordinal), "Continuing search lost its active label.");
        Assert(Format(SearchCoverageStatus.CertifiedBest).Contains("Top 5は未確定", StringComparison.Ordinal), "Best-only proof certified all five.");
    }

    private static void AssertKnownPrefixLabels()
    {
        var format = typeof(MainWindow).Assembly.GetType("TetrioParity.Desktop.DecisionAnalysisPresentation")!
            .GetMethod("FormatCompleteness", BindingFlags.Static | BindingFlags.Public)!;
        Assert((string)format.Invoke(null, [SearchCompleteness.UnknownHold, 7])! == "既知手のみ探索（HOLD未取得）" &&
               (string)format.Invoke(null, [SearchCompleteness.UnknownQueueSuffix, 7])! == "既知NEXTまで探索（続き未取得）",
            "Unknown suffix/hold was presented as distrust of the recognized NEXT prefix.");
    }

    private static void AssertIndependentFlowSurvivesRecovery(MainWindow window)
    {
        var names = new[] { "_board", "_snapshot", "_boardTracker", "_pieceFlowHistory", "_boardCommitGate", "_parityAnalyzer", "_lastCommittedBoardAtTicks",
            "_historyReseedPending", "_historyReseedResetsPieceFlow", "_liveNextQueue", "_liveVisionSessionId",
            "_liveBoardConfidence", "_liveNextConfidence", "_decisionCoordinator", "_liveLayoutRevision",
            "_lastGameEpochBoundaryAtTicks", "_liveResetAtTicks" };
        var saved = names.ToDictionary(name => name, name => LiveTestAccess.Get(window, name));
        var coordinator = new LatestDecisionAnalysisCoordinator();
        try
        {
            var history = new TetrioParity.Tracking.CausalPieceFlowHistory();
            history.Reset(0, true, 1);
            NextObservation Next(string text, long time) => new(text.Select(letter =>
                Enum.Parse<CellKind>(letter.ToString())).ToArray(), 1, time, "journal-ui", 0, 1);
            InputSignal Down(GameAction action, long time) => new(action, KeyTransition.Down, time, PhysicalPressId: time);
            history.ObserveNext(Next("TILJS", 10));
            history.ObserveInput(Down(GameAction.HardDrop, 20));
            history.ObserveNext(Next("ILJSO", 30));
            history.ObserveInput(Down(GameAction.Hold, 40));
            history.ObserveNext(Next("LJSOZ", 50));
            history.ObserveHold(new HoldObservation(HoldVisualState.Piece, CellKind.T, 1, 51, "journal-ui", 0, 1));
            var tracker = new TetrioParity.Tracking.DeterministicBoardTracker();
            tracker.SeedBoard(new BoardSnapshot(), 60);
            tracker.BeginBoardRecovery(60, resetPieceFlow: true);
            var gate = new TetrioParity.Tracking.AuthoritativeBoardCommitGate();
            gate.Observe(new BoardObservation(new BoardSnapshot(), 1, 60, "seed",
                Evidence: BoardEvidenceKind.InitialConsensus, BoardRevision: 1, SessionId: 1), false);
            SetPrivateField(window, "_boardTracker", tracker);
            SetPrivateField(window, "_parityAnalyzer", new TetrioParity.Core.Analysis.CheckerboardParityAnalyzer());
            SetPrivateField(window, "_lastCommittedBoardAtTicks", 60L);
            SetPrivateField(window, "_pieceFlowHistory", history);
            SetPrivateField(window, "_boardCommitGate", gate);
            SetPrivateField(window, "_historyReseedPending", false);
            SetPrivateField(window, "_liveVisionSessionId", 1L);
            SetPrivateField(window, "_liveLayoutRevision", 0L);
            SetPrivateField(window, "_lastGameEpochBoundaryAtTicks", 0L);
            SetPrivateField(window, "_liveResetAtTicks", 0L);
            SetPrivateField(window, "_liveNextQueue", Next("LJSOZ", 50).Pieces);
            SetPrivateField(window, "_decisionCoordinator", coordinator);
            SetPrivateField(window, "_snapshot", new AnalysisSnapshot(null, history.Snapshot.Next,
                1, SyncState.Recovering, null, 60));
            var requestMethod = LiveTestAccess.Method(window, "CreateDecisionAnalysisRequest");
            DecisionAnalysisRequest Request() => (DecisionAnalysisRequest)requestMethod.Invoke(window,
                [new BoardSnapshot(), tracker.Snapshot])!;
            Assert(Request().CurrentPiece == CellKind.I && Request().HeldPiece == CellKind.T &&
                   Request().HoldKnowledge == DecisionHoldKnowledge.KnownPiece,
                "Legacy pose uncertainty overrode independently proven CURRENT/HOLD.");
            InvokePrivate(window, "ScheduleDecisionAnalysis");
            Assert(GetPrivateField<AnalysisSnapshot>(window, "_snapshot").CurrentDecisionAnalysis?.State == DecisionAnalysisState.Searching,
                "Legacy pose recovery blocked a current committed board and proven flow.");

            var lost = new BoardObservation(new BoardSnapshot(), 1, 70, "tetrio-grid-lineage-v6:history-lost",
                Evidence: BoardEvidenceKind.HistoryLost, BoardRevision: 1, SessionId: 1);
            InvokePrivate(window, "EnterHistoryRecovery", lost);
            Assert(history.Snapshot.Current == CellKind.I && history.Snapshot.Held == CellKind.T,
                "Board-only loss erased independent flow.");
            history.ObserveInput(Down(GameAction.HardDrop, 80));
            InvokePrivate(window, "ApplyLiveNextObservation", Next("JSOZT", 90));
            var seed = gate.Observe(new BoardObservation(new BoardSnapshot(), 1, 100, "history-resync-consensus",
                Evidence: BoardEvidenceKind.InitialConsensus, BoardRevision: 1, SessionId: 1), false);
            Assert(seed.IsCommitted, "Recovery seed was rejected.");
            InvokePrivate(window, "PublishCommittedBoard", seed);
            Assert(Request().CurrentPiece == CellKind.L && Request().HeldPiece == CellKind.T,
                "History reseed reverted to stale pose-tracker CURRENT/HOLD.");
            var beforeRefresh = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            InvokePrivate(window, "ApplyLiveNextObservation", Next("JSOZT", 110));
            Assert(history.Snapshot.LastNextAtTicks == 110 &&
                ReferenceEquals(beforeRefresh, GetPrivateField<AnalysisSnapshot>(window, "_snapshot")),
                "Unchanged NEXT refresh unnecessarily repainted or resubmitted the decision context.");
            InvokePrivate(window, "ApplyLiveNextObservation", Next("LJSOZ", 75));
            Assert(GetPrivateField<IReadOnlyList<CellKind>>(window, "_liveNextQueue").SequenceEqual(Next("JSOZT", 90).Pieces),
                "Late journal evidence rolled back the visible NEXT strip.");
            history.ObserveInput(Down(GameAction.HardDrop, 120));
            gate.Observe(new BoardObservation(new BoardSnapshot(), 1, 125, "old-terrain-no-change",
                Evidence: BoardEvidenceKind.StableConsensus, BoardRevision: 1, SessionId: 1), false);
            InvokePrivate(window, "ScheduleDecisionAnalysis");
            Assert(GetPrivateField<AnalysisSnapshot>(window, "_snapshot").CurrentDecisionAnalysis?.State == DecisionAnalysisState.Unavailable,
                "A new CURRENT was recommended against the board before its lock.");
            InvokePrivate(window, "EnterHistoryRecovery", lost with
                { SourceId = "tetrio-grid-lineage-v6:layout-changed-history-lost", TimestampTicks = 130 });
            Assert(history.Snapshot.Current is null && history.Snapshot.HoldUnknown && history.Snapshot.Next.Count == 0,
                "Different player identity retained foreign NEXT/HOLD history.");
        }
        finally
        {
            coordinator.DisposeAsync().AsTask().GetAwaiter().GetResult();
            foreach (var pair in saved) SetPrivateField(window, pair.Key, pair.Value);
        }
    }

    private static void AssertDefaultBindingsAndLiveEdits(MainWindow window)
    {
        var expected = new Dictionary<GameAction, System.Windows.Input.Key>
        {
            [GameAction.MoveLeft] = System.Windows.Input.Key.Left,
            [GameAction.MoveRight] = System.Windows.Input.Key.Right,
            [GameAction.SoftDrop] = System.Windows.Input.Key.V,
            [GameAction.HardDrop] = System.Windows.Input.Key.Space,
            [GameAction.RotateClockwise] = System.Windows.Input.Key.C,
            [GameAction.RotateCounterClockwise] = System.Windows.Input.Key.X,
            [GameAction.Rotate180] = System.Windows.Input.Key.Up,
            [GameAction.Hold] = System.Windows.Input.Key.Down,
            [GameAction.Retry] = System.Windows.Input.Key.S,
        };
        var bindings = GetPrivateField<Dictionary<GameAction, System.Windows.Input.Key>>(window, "_bindings");
        Assert(expected.All(pair => bindings[pair.Key] == pair.Value), "Defaults differ from the user's logged key configuration.");
        InvokePrivate(window, "SetBinding", GameAction.Hold, System.Windows.Input.Key.C);
        Assert(bindings[GameAction.Hold] == System.Windows.Input.Key.C &&
               bindings[GameAction.RotateClockwise] == System.Windows.Input.Key.Down &&
               bindings.Values.Distinct().Count() == bindings.Count, "Editing keys did not atomically swap conflicts.");
        InvokePrivate(window, "SeedBindings");
        var fields = RequireElement<Grid>(window, "KeyBindingsGrid").Children.OfType<TextBox>().ToArray();
        Assert(fields.Length == 9 && fields.Single(field => (string)field.Tag == "SoftDrop").Text == "V" &&
               fields.Single(field => (string)field.Tag == "RotateClockwise").Text == "C", "Displayed defaults disagree with the active key map.");
    }

    private static void AssertMaxTotalPiecesSetting(MainWindow window)
    {
        var combo = RequireElement<ComboBox>(window, "MaxTotalPiecesCombo");
        Assert(combo.Items.Cast<int>().SequenceEqual(Enumerable.Range(1, 7)),
            "MaxTotalPieces setting was not exactly 1..7.");
        Assert(combo.SelectedItem is 7,
            "MaxTotalPieces did not default to the complete seven-piece horizon.");
        Assert(BrushColor(combo.Foreground) == Color.FromRgb(0xF4, 0xF7, 0xFB),
            "MaxTotalPieces closed control did not use a readable light foreground.");
        Assert(BrushColor(combo.Background) == Color.FromRgb(0x15, 0x1B, 0x27),
            "MaxTotalPieces closed control did not use the intended dark background.");
        Assert(combo.FontSize >= 16 &&
               ReferenceEquals(
                   combo.Style,
                   Application.Current.FindResource("DarkComboBoxStyle")),
            "MaxTotalPieces did not use the explicit readable closed-selection template.");
        combo.ApplyTemplate();
        Assert(combo.Template.FindName("DropDownToggle", combo) is ToggleButton,
            "MaxTotalPieces fell back to the OS light ComboBox selection chrome.");

        var itemSetters = combo.ItemContainerStyle.Setters
            .OfType<Setter>()
            .ToDictionary(setter => setter.Property, setter => setter.Value);
        Assert(itemSetters.TryGetValue(Control.ForegroundProperty, out var itemForeground) &&
               itemForeground is Brush foreground &&
               BrushColor(foreground) == Color.FromRgb(0xF4, 0xF7, 0xFB),
            "MaxTotalPieces dropdown items did not use a readable light foreground.");
        Assert(itemSetters.TryGetValue(Control.BackgroundProperty, out var itemBackground) &&
               itemBackground is Brush background &&
               BrushColor(background) == Color.FromRgb(0x15, 0x1B, 0x27),
            "MaxTotalPieces dropdown items retained the unreadable light background.");
    }

    private static void AssertReadableMainLayout(MainWindow window)
    {
        Assert(RequireElement<TextBlock>(window, "LeftHeadingText").FontSize >= 12 &&
               RequireElement<TextBlock>(window, "DecisionMoveText").FontSize >= 20 &&
               RequireElement<TextBlock>(window, "DecisionDetailText").FontSize >= 11,
            "One or more key MainWindow text surfaces retained the previous small typography.");
        Assert(
            RequireElement<ScrollViewer>(window, "ResultRailScrollViewer")
                .VerticalScrollBarVisibility == ScrollBarVisibility.Auto,
            "The enlarged result rail is unreachable at the minimum window height.");

        var detail = RequireElement<Expander>(window, "ParityDetailExpander");
        var ranking = RequireElement<Border>(window, "DecisionRankingPanel");
        var candidates = RequireElement<ItemsControl>(window, "DecisionCandidatesItems");
        Assert(!Descendants(detail).Contains(ranking) &&
               !Descendants(detail).Contains(candidates),
            "The evaluation ranking is still nested inside the collapsible detail region.");
        Assert(Ancestors(ranking).OfType<ScrollViewer>().Any(),
            "The always-on evaluation ranking left the right-side scrolling region.");
        detail.IsExpanded = false;
        Assert(ranking.Visibility == Visibility.Visible &&
               candidates.Visibility == Visibility.Visible,
            "Collapsing ParityDetail also hid the always-on evaluation ranking.");
    }

    private static void AssertPersistentSearchUi(MainWindow window)
    {
        var previousSnapshot = GetPrivateField<AnalysisSnapshot?>(window, "_snapshot");
        var profileCombo = RequireElement<ComboBox>(window, "SearchProfileCombo");
        var previousProfile = (SearchExecutionProfile)profileCombo.SelectedItem;
        var startupOptions = (PersistentSearchOptions)typeof(MainWindow)
            .GetMethod("BuildDecisionSearchOptions", BindingFlags.Instance | BindingFlags.NonPublic)!
            .Invoke(window, null)!;
        Assert(previousProfile == SearchExecutionProfile.ReviewUnlimited &&
            startupOptions.Profile == SearchExecutionProfile.ReviewUnlimited &&
            startupOptions.ConstructionPolicy == ConstructionPolicy.ExactOneParking &&
            startupOptions.HasUnlimitedCumulativeWork,
            "MainWindow did not start with the maximum exact/certifiable search defaults.");
        var overlay = new OverlayWindow();
        try
        {
            var settings = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
            {
                Slice = new(TimeSpan.FromMilliseconds(17), 211, 7, 9),
                ConstructionPolicy = ConstructionPolicy.HeuristicTwoParking,
                EnableMitm = false, EnablePatternDatabase = true, EnableHeuristicPortfolio = true,
            };
            var metrics = new SearchSessionMetrics(9, TimeSpan.FromMilliseconds(730), null,
                1280, 18, 22, 2_000_000, 3_000_000, 4_000_000, 17, 5, 2, 8, [],
                [new(new(7,3), 4,4,128,1,1,1,1,false,false,0,5)])
            {
                Candidates = new(8,64,5,5,2,3,2,1,7,2,3)
                { GeneratorSources = [new(CandidateGeneratorKind.PatternDatabase,3), new(CandidateGeneratorKind.HeuristicPortfolio,2)] },
                Reuse = new(1,1,0,3,0,SearchRerootStatus.ExactChild,null,3),
                Cursors = new(7,20,4), Solvers = new(5,2,10,11,16,2),
                Sharing = new(7,8,9,10,2,1,4096),
                Parking = new(20,8,500,3,5,2,true),
                Patterns = new("Loaded",DatabaseTemplates:30,PatternScopeComplete:true,MatchedEmbeddings:4,NewVerifiedPaths:2),
                Heuristics = new(0x7b,1,0,5,4,2,2,0,1,0,0,0,1,10,2,0,0,1,1,0,1,1,4096,false),
                Generators = [new(7,3,CandidateGeneratorKind.HeuristicPortfolio,2,10,2,1,1)],
                GeneratorSchedule = [new(CandidateGeneratorKind.PatternDatabase,2,TimeSpan.FromMilliseconds(5),7,2,1,1)],
            };
            var telemetry = CreateRecommendation(SearchCompleteness.TimeLimitReached, 5, SearchCoverageStatus.HighQualitySet,
                new(CandidateGeneratorKind.HeuristicPortfolio, ConstructionPolicy.HeuristicTwoParking, 123, 2, "fixture-pattern")) with
            { State = DecisionAnalysisState.Searching, SessionMetrics = metrics, ExecutionOptions = settings };
            var snapshot = CreateSnapshot(CreateParity(1,2), telemetry);
            SetPrivateField(window, "_snapshot", snapshot);
            InvokePrivate(window, "RenderAll");
            var status = Text(window,"DecisionCompletenessText");
            Assert(status.Contains("引継ぎ",StringComparison.Ordinal) && status.Contains("未証明",StringComparison.Ordinal) &&
                status.Contains("探索継続中",StringComparison.Ordinal), "Active rerooted candidates lost their continuation/provisional status.");
            Assert(Text(window,"DecisionMoveText") == "Oを2列・上向き" && Text(window,"DecisionTotalPiecesText") == "残り2ミノ後" &&
                Text(window,"DecisionTotalPiecesHeadingText") == "残り使用ミノ数", "Reroot did not show the new current move and remaining pieces.");
            var clearRanking = RequireElement<ItemsControl>(window,"DecisionCandidatesItems");
            Assert(clearRanking.Items.Count == 5, "Main Guide lost CLEAR Top 5 while search continues.");
            var decisionTabs = RequireElement<TabControl>(window,"DecisionTabs");
            Assert(decisionTabs.Items.OfType<TabItem>().Count(tab => tab.Header?.ToString() == "CLEAR TOP 5") == 1 &&
                window.FindName("DecisionLineClearFirstCandidatesItems") is null,
                "Main Guide retained a duplicate ranking instead of the sole CLEAR Top 5.");
            var detail = Text(window,"DecisionDetailText");
            foreach (var token in new[] { "coverage: HighQualitySet", "verification: FullyVerified", "generator=HeuristicPortfolio",
                "policy=HeuristicTwoParking", "restart=2", "pattern=fixture-pattern", "slices=9", "cpu=—", "resident estimate=",
                "TST=2", "TSD=3", "TSS=2", "TSM=1", "ExactAffine=2", "sources may overlap", "suffixes=3", "resumed=20",
                "N7/C3", "beamPrunes=3", "offlineScopeComplete=True", "provisional=True", "ReviewDeep", "slice=17ms/211 states/7 results/9 ordered",
                "cumulative CPU=", "raw parity:" })
                Assert(detail.Contains(token,StringComparison.Ordinal), $"Persistent detail omitted {token}.");
            var guide = string.Join(' ', Text(window,"DecisionMoveText"), Text(window,"DecisionQualityText"), status);
            Assert(!guide.Contains("raw parity",StringComparison.Ordinal) && !guide.Contains("PT transform",StringComparison.Ordinal), "Guide leaked raw PT diagnostics.");
            overlay.Present(snapshot);
            Assert(OverlayText(overlay,"OverlayTopCandidates").Contains("+2",StringComparison.Ordinal) &&
                RequireOverlayElement<TextBlock>(overlay,"OverlayTopCandidates").Inlines.OfType<Run>().Count() == 3,
                "Compact overlay did not show exactly Top 3 and remaining +2.");
            Assert(OverlayText(overlay,"OverlayTopCandidates").Contains("TSD",StringComparison.Ordinal) &&
                overlay.FindName("OverlayLineClearFirstText") is null,
                "Overlay retained a duplicate ranking instead of the sole CLEAR Top 3.");
            Assert(OverlayText(overlay,"OverlaySearchBudget").Contains("ReviewDeep 17ms",StringComparison.Ordinal) &&
                OverlayText(overlay,"OverlaySearchBudget").Contains("211",StringComparison.Ordinal), "Overlay showed duplicated default budgets instead of actual settings.");
            Assert(OverlayText(overlay,"OverlaySearchState").Contains("未証明",StringComparison.Ordinal) &&
                OverlayText(overlay,"OverlaySearchState").Contains("探索継続中",StringComparison.Ordinal), "Overlay promoted provisional coverage or hid continuation.");
            var bestFound = telemetry with { Result = CreateRecommendation(SearchCompleteness.TimeLimitReached, 5, SearchCoverageStatus.BestFound).Result };
            overlay.Present(CreateSnapshot(CreateParity(1,2),bestFound));
            Assert(OverlayText(overlay,"OverlaySearchState").Contains("探索継続中",StringComparison.Ordinal), "BestFound compact label hid active continuation.");
            overlay.Present(CreateSnapshot(CreateParity(1,2),telemetry with { State = DecisionAnalysisState.Completed }));
            Assert(!OverlayText(overlay,"OverlaySearchState").Contains("探索継続中",StringComparison.Ordinal), "Completed provisional data was shown as still running.");

            foreach (var profile in Enum.GetValues<SearchExecutionProfile>())
            {
                profileCombo.SelectedItem = profile;
                var actual = (PersistentSearchOptions)typeof(MainWindow).GetMethod("BuildDecisionSearchOptions", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(window,null)!;
                Assert(actual == PersistentSearchOptions.ForProfile(profile), "Profile control did not resolve its real defaults.");
            }
            var unlimitedOptions = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewUnlimited);
            Assert(unlimitedOptions.HasUnlimitedCumulativeWork &&
                Text(window, "EffectiveSearchSettingsText").Contains("無制限", StringComparison.Ordinal) &&
                SearchDiagnosticsPresentation.FormatExecutionOptions(unlimitedOptions).Contains("unlimited", StringComparison.Ordinal) &&
                SearchDiagnosticsPresentation.FormatExecutionOptions(unlimitedOptions).Contains("resident limit still enforced", StringComparison.Ordinal),
                "ReviewUnlimited did not disclose its unlimited cumulative work policy and remaining memory stop.");
            profileCombo.SelectedItem = SearchExecutionProfile.ReviewDeep;
            RequireElement<CheckBox>(window,"EnablePatternDatabaseCheckBox").IsChecked = true;
            var changed = (PersistentSearchOptions)typeof(MainWindow).GetMethod("BuildDecisionSearchOptions", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(window,null)!;
            Assert(changed.EnablePatternDatabase && changed.Profile == SearchExecutionProfile.ReviewDeep,
                "Feature control did not reach the execution options.");
            SetPrivateField(window,"_snapshot",CreateSnapshot(CreateParity(1,2), CreateRecommendation(SearchCompleteness.CompleteAutoScope)));
            InvokePrivate(window,"RenderAll");
            Assert(Text(window,"DecisionDetailText").Contains("session metrics: unavailable (legacy one-shot)",StringComparison.Ordinal),
                "Legacy telemetry invented unavailable session measurements.");
        }
        finally
        {
            InvokePrivate(window,"ApplySearchProfile",previousProfile,false);
            SetPrivateField(window,"_snapshot",previousSnapshot);
            overlay.Close();
        }
    }

    private static void AssertCurrentDecisionGuideAndDetail(MainWindow window)
    {
        var currentParity = CreateParity(1, 2);
        var decision = CreateRecommendation(SearchCompleteness.CertifiedParityMax5);
        var snapshot = CreateSnapshot(currentParity, decision);
        SetPrivateField(window, "_board", new BoardSnapshot());
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        Assert(Text(window, "DecisionSearchStateText") == "候補あり",
            "Guide did not identify a current recommendation.");
        Assert(Text(window, "DecisionMoveText") == "Oを2列・上向き",
            "Guide did not show the current best placement in plain language.");
        Assert(Text(window, "DecisionTerminalText") == "TSDを評価",
            "Guide did not show the terminal clear kind.");
        Assert(Text(window, "DecisionTotalPiecesText") == "合計2ミノ後",
            "Guide did not show total consumed pieces including T.");
        Assert(Text(window, "DecisionQualityText") == "△ → ◎ 改善",
            "Guide did not show the current-to-post quality transition.");
        Assert(Text(window, "DecisionCompletenessText").Contains("未証明", StringComparison.Ordinal) &&
               !Text(window, "DecisionCompletenessText").Contains("確定", StringComparison.Ordinal),
            "Legacy CertifiedParityMax5 was presented as a current coverage proof.");
        var presentationType = typeof(MainWindow).Assembly.GetType(
            "TetrioParity.Desktop.DecisionAnalysisPresentation",
            throwOnError: true)!;
        Assert(
            InvokePrivateStaticResult<string>(
                presentationType,
                "FormatCompleteness",
                SearchCompleteness.CertifiedBest,
                3) == "最善手を確定（Top 5は未確定）",
            "CertifiedBest was not distinguished from a complete TOP 5 ranking.");
        Assert(Text(window, "DecisionCountsText") == "OBS 2 / SAME 0 / FIRST 1 / PATH 3 / GOAL 7",
            "ParityDetail lost one or more required telemetry counts.");

        var guide = string.Join(' ', new[]
        {
            Text(window, "DecisionMoveText"),
            Text(window, "DecisionTerminalText"),
            Text(window, "DecisionTotalPiecesText"),
            Text(window, "DecisionQualityText"),
            Text(window, "DecisionCompletenessText"),
        });
        foreach (var expertToken in new[] { "R1", "q=", "kick=", "16-state", "projection=" })
        {
            Assert(!guide.Contains(expertToken, StringComparison.Ordinal),
                $"Guide leaked expert-only token {expertToken}.");
        }

        var detail = Text(window, "DecisionDetailText");
        foreach (var required in new[]
        {
            "auto region / envelope",
            "post-spin hole:",
            "piece-flow plan",
            "setup/order",
            "T pose",
            "source/target frame",
            "raw parity",
            "16-state=",
            "PT transform",
            "R/F=R1",
            "input cost=—",
            "frontier upper bound",
            "pruned=—",
            "frontier=—",
            "stop reason",
            "diagnostic",
        })
        {
            Assert(detail.Contains(required, StringComparison.Ordinal),
                $"ParityDetail omitted '{required}'.");
        }

        Assert(Text(window, "StatusText") == "PARITY BEST",
            "A retained historical transition or current parity hid PARITY BEST.");
        Assert(Text(window, "TransitionClearText") == "TSD",
            "Primary display did not use the recommendation's terminal clear.");
        Assert(Text(window, "TransitionFrameText") == "合計2ミノ",
            "Primary display did not use the recommendation's total pieces.");
        Assert(Text(window, "LeftTypeText") == "α" && Text(window, "RightTypeText") == "α",
            "Primary display showed current-board parity instead of recommended post parity.");

        var complete = CreateSnapshot(
            currentParity,
            CreateRecommendation(SearchCompleteness.CompleteAutoScope));
        SetPrivateField(window, "_snapshot", complete);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "DecisionCompletenessText") == "自動範囲を完全探索",
            "CompleteAutoScope was not distinguished from certified top-five output.");

        AssertRecommendationOverlay(snapshot);
    }

    private static void AssertDecisionPublicationsAreCoalesced(MainWindow window)
    {
        var coordinator = new LatestDecisionAnalysisCoordinator();
        var postedOperations = 0;
        System.Windows.Threading.DispatcherHookEventHandler posted =
            (_, _) => postedOperations++;
        try
        {
            SetPrivateField(window, "_decisionCoordinator", coordinator);
            window.Dispatcher.Hooks.OperationPosted += posted;
            var template = CreateRecommendation(SearchCompleteness.CertifiedBest);
            const int publicationCount = 256;
            for (var index = 0; index < publicationCount; index++)
            {
                InvokePrivate(
                    window,
                    "DecisionCoordinator_Updated",
                    coordinator,
                    template with { ContextId = 10_000 + index });
            }

            var pending = GetPrivateField<DecisionAnalysisTelemetry>(
                window,
                "_pendingDecisionPublication");
            Assert(postedOperations == 1,
                $"Decision result burst posted {postedOperations} Dispatcher closures instead of one.");
            Assert(pending.ContextId == 10_000 + publicationCount - 1,
                "Decision result coalescing did not retain the newest generation.");
            Assert(GetPrivateField<bool>(window, "_decisionDispatchScheduled"),
                "Decision result coalescing lost its pending-dispatch marker.");
        }
        finally
        {
            window.Dispatcher.Hooks.OperationPosted -= posted;
            SetPrivateField(window, "_decisionCoordinator", null);
            InvokePrivate(window, "ClearPendingDecisionPublication");
            coordinator.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    private static void AssertRecommendationOverlay(AnalysisSnapshot snapshot)
    {
        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(OverlayText(overlay, "OverlayLeftHeading") == "LEFT 屋根" &&
                   OverlayText(overlay, "OverlayRightHeading") == "RIGHT 屋根" &&
                   OverlayText(overlay, "OverlayLeftType") == snapshot.Parity!.Left.Type.Symbol() &&
                   OverlayText(overlay, "OverlayRightType") == snapshot.Parity!.Right.Type.Symbol(),
                "OBS overlay replaced current roofs with a move or its predicted post parity.");
            Assert(OverlayText(overlay, "OverlayAxisHeading") == "AXIS" &&
                   OverlayText(overlay, "OverlayAxis") == snapshot.Parity!.AxisColumnNumber.ToString(),
                "OBS overlay replaced the current axis with total pieces.");
            Assert(OverlayText(overlay, "OverlayTransitionClearHeading") == "CLEAR / 予測" &&
                   OverlayText(overlay, "OverlayTransitionClear") == "TSD",
                "OBS overlay omitted terminal T-spin kind.");
            Assert(OverlayText(overlay, "OverlayTransitionClassHeading") == "CLASS" &&
                   OverlayText(overlay, "OverlayTransitionClass") == "R1" &&
                   OverlayText(overlay, "OverlayTransitionResult") == "αα",
                "OBS overlay omitted the predicted event class or post state.");
            var frame = snapshot.CurrentDecisionAnalysis!.Result!.TopCandidates[0].BestPath.Parity.Transition.EventFrame!.Value;
            Assert(OverlayText(overlay, "OverlayTransitionFrameHeading") == "FRAME" &&
                   OverlayText(overlay, "OverlayTransitionFrame") == $"軸{frame.AxisColumn + 1} / 段{frame.ReferenceRow + 1}",
                "OBS overlay did not use the selected event axis/reference row.");
            Assert(OverlayText(overlay, "OverlayRankingSummary").Contains("△ → ◎ 改善", StringComparison.Ordinal) &&
                   OverlayText(overlay, "OverlayRankingSummary").Contains("未証明", StringComparison.Ordinal) &&
                   !OverlayText(overlay, "OverlayRankingSummary").Contains("確定", StringComparison.Ordinal),
                "OBS ranking omitted quality or presented provisional coverage as certified.");
            Assert(OverlayText(overlay, "OverlayTransitionCandidate") == "TOP 1/1" &&
                   RequireOverlayElement<TextBlock>(overlay, "OverlayTransitionCandidate").ToolTip!.ToString()!.Contains("PATH 3", StringComparison.Ordinal),
                "OBS overlay omitted candidate count or diagnostic tooltip.");
            Assert(overlay.Width >= 960 && overlay.Height >= 360 &&
                   overlay.MinWidth >= 960 && overlay.MinHeight >= 360,
                "OBS overlay did not expand to the information-dense readable layout.");
            Assert(RequireOverlayElement<TextBlock>(overlay, "OverlayTopCandidates").Inlines.OfType<Run>().First().FontSize >
                   RequireOverlayElement<TextBlock>(overlay, "OverlayLeftType").FontSize &&
                   RequireOverlayElement<TextBlock>(overlay, "OverlaySpinEventStatus").FontSize >= 15,
                "OBS overlay did not prioritize the first recommendation's typography.");

            var searchState = OverlayText(overlay, "OverlaySearchState");
            foreach (var token in new[] { "候補あり", "最大3ミノ", "未証明" })
            {
                Assert(searchState.Contains(token, StringComparison.Ordinal),
                    $"OBS overlay search state omitted '{token}'.");
            }

            var searchDetail = RequireOverlayElement<TextBlock>(overlay, "OverlaySearchState").ToolTip!.ToString()!;
            Assert(searchDetail.Contains("rev 13", StringComparison.Ordinal) && searchDetail.Contains("5.0ms", StringComparison.Ordinal),
                "OBS overlay lost revision/timing diagnostics when simplifying its search status.");

            var budget = OverlayText(overlay, "OverlaySearchBudget");
            foreach (var token in new[] { "100ms", "states 1,500", "results 40", "memo 100" })
            {
                Assert(budget.Contains(token, StringComparison.Ordinal),
                    $"OBS overlay operational budget omitted '{token}'.");
            }

            var candidates = OverlayText(overlay, "OverlayTopCandidates");
            foreach (var token in new[] { "1.", "Oを2列・上向き", "TSD", "合計2ミノ" })
            {
                Assert(candidates.Contains(token, StringComparison.Ordinal),
                    $"OBS overlay top-candidate list omitted '{token}'.");
            }

            AssertOverlayTopThreeFits(overlay);

            overlay.Present(snapshot with { CurrentDecisionAnalysis = null });
            Assert(OverlayText(overlay, "OverlaySearchState") == "探索 待機" &&
                   RequireOverlayElement<TextBlock>(overlay, "OverlaySearchState").ToolTip is null,
                "OBS overlay retained stale search state or reason after reset.");
        }
        finally
        {
            overlay.Close();
        }

    }

    private static void AssertCurrentBoardWinsWhileSearching(MainWindow window)
    {
        var currentParity = CreateParity(1, 2);
        var searching = new DecisionAnalysisTelemetry(
            92,
            DecisionAnalysisState.Searching,
            3,
            14,
            200,
            4,
            null,
            null,
            TimeSpan.Zero);
        var snapshot = CreateSnapshot(currentParity, searching);
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        Assert(Text(window, "DecisionMoveText") == "最新盤面を探索中",
            "Searching did not remain visible in Guide.");
        Assert(Text(window, "LeftHeadingText") == "LEFT 屋根" &&
               Text(window, "LeftTypeText") == currentParity.Left.Type.Symbol(),
            "Current board parity was hidden while the current decision was searching.");
        Assert(Text(window, "TransitionClearText") == "—" && Text(window, "StatusText") == "探索中",
            "Retained historical T-spin fields hid the current search boundary.");

        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(OverlayText(overlay, "OverlayLeftHeading") == "LEFT 屋根" &&
                   OverlayText(overlay, "OverlayLeftType") == currentParity.Left.Type.Symbol(),
                "OBS overlay hid current parity while searching.");
            Assert(OverlayText(overlay, "OverlayTransitionClearHeading") == "CLEAR" &&
                   OverlayText(overlay, "OverlayTransitionClear") == "—",
                "OBS overlay exposed a retained historical T-spin while searching.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertExplicitReasonWinsWithoutCurrentBoard(MainWindow window)
    {
        const string reason = "CURRENT/HOLD/NEXT未確定（推測なし）";
        var unavailable = DecisionAnalysisTelemetry.Unavailable(93, 3, 15, 201, reason);
        var snapshot = CreateSnapshot(null, unavailable);
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        Assert(Text(window, "DecisionMoveText") == reason,
            "Guide omitted the explicit fail-closed reason.");
        Assert(Text(window, "LeftTypeText") == "—" && Text(window, "TransitionClearText") == "—",
            "Unknown inputs guessed parity or exposed a retained T-spin.");

        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(OverlayText(overlay, "OverlayStatus") == reason,
                "OBS overlay omitted the explicit fail-closed reason.");
            Assert(OverlayText(overlay, "OverlayLeftType") == "—" &&
                   OverlayText(overlay, "OverlayTransitionClear") == "—",
                "OBS overlay guessed unknown parity or terminal data.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertNoPreviousOrIndependentNextMoveFields(MainWindow window)
    {
        var labels = Descendants(window)
            .SelectMany(item => item switch
            {
                TextBlock text => new[] { text.Text },
                ContentControl { Content: string content } => new[] { content },
                _ => Array.Empty<string>(),
            })
            .Where(static value => !string.IsNullOrWhiteSpace(value))
            .ToArray();
        Assert(!labels.Any(label => label.Contains("前回結果", StringComparison.Ordinal)),
            "A forbidden previous-result field was added.");
        Assert(!labels.Any(label => string.Equals(label, "次の一手", StringComparison.Ordinal)),
            "A separate next-move field was added outside PARITY BEST.");
    }

    private static void AssertSpinRecognitionDiagnosticsAreDetailOnly(MainWindow window)
    {
        var before = new BoardSnapshot();
        var after = new BoardSnapshot();
        var placement = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            [(4, 0), (3, 1), (4, 1), (5, 1)],
            [0]);
        var candidate = new CandidateSpinRecognition(
            placement,
            SpinRecognitionStatus.RotationEndReachable,
            SpinEvidenceSource.GeometryAndReachability,
            null,
            IsReachable: true,
            RuleResult: null,
            ParityTransition: null,
            Diagnostic: "candidate fixture");
        var recognition = new TSpinRecognitionTelemetry(
            contextId: 94,
            candidates: [candidate],
            consensus: SpinRecognitionConsensus.RotationEndReachable,
            lastCompletedStage: SpinRecognitionStage.RotationEvidenceReconciled,
            reasons: [SpinRecognitionFailureReason.MissingRotationEvidence],
            diagnostic: "recognition fixture",
            movementRuleProfileId: SrsKickProvider.TetrioSrsPlusProfileId,
            spinRuleProfileId: SpinRuleProfile.TetrioAllMiniPlus.Id);
        var transition = new TerrainTransitionTelemetry(
            [placement],
            [new TerrainTransitionResult(
                1,
                SpinClearDisplayKind.Single,
                null,
                null,
                null,
                null,
                null,
                null,
                null,
                [],
                [0],
                TransitionScopeStatus.Ambiguous,
                "transition fixture")],
            new TransitionConsensus(
                TransitionConsensusStatus.Conditional,
                null,
                null,
                null,
                "quality fixture",
                TransitionQualityConsensusStatus.QualityConfirmed,
                TransitionTerrainQuality.Balanced),
            null);
        var snapshot = new AnalysisSnapshot(
            null,
            [CellKind.T, CellKind.I],
            0.91,
            SyncState.Tracking,
            null,
            5678)
        {
            CurrentSpinRecognition = recognition,
            CommittedTerrainTransition = transition,
            CurrentDecisionAnalysis = null,
        };

        SetPrivateField(window, "_board", before);
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        var detail = Text(window, "DecisionDetailText");
        foreach (var required in new[]
        {
            "T-SPIN検知診断",
            "consensus=RotationEndReachable",
            "stage=RotationEvidenceReconciled",
            "reason=MissingRotationEvidence",
            $"movement={SrsKickProvider.TetrioSrsPlusProfileId}",
            $"spin={SpinRuleProfile.TetrioAllMiniPlus.Id}",
            "候補#1: status=RotationEndReachable",
            "evidence=GeometryAndReachability",
            "reachable=yes",
            "qualityStatus=QualityConfirmed",
            "confirmedQuality=Balanced",
        })
        {
            Assert(detail.Contains(required, StringComparison.Ordinal),
                $"ParityDetail omitted spin diagnostic '{required}'.");
        }

        var guide = string.Join(' ', new[]
        {
            Text(window, "DecisionMoveText"),
            Text(window, "DecisionTerminalText"),
            Text(window, "DecisionTotalPiecesText"),
            Text(window, "DecisionQualityText"),
            Text(window, "DecisionCompletenessText"),
        });
        Assert(!guide.Contains("RotationEndReachable", StringComparison.Ordinal) &&
               !guide.Contains("MissingRotationEvidence", StringComparison.Ordinal),
            "Guide leaked expert-only spin recognition diagnostics.");
        Assert(Text(window, "TransitionClearText") == "TSS候補" &&
               Text(window, "TransitionResultText") == "回転終端到達" &&
               Text(window, "TransitionClassText") == "CLASS —" &&
               Text(window, "StatusText") == "TSS候補 / 回転終端到達",
            "Rotation-end reachability was presented as a confirmed TSS.");
        Assert(Text(window, "LeftHeadingText") == "LEFT / 候補盤面" &&
               Text(window, "LeftTypeText") == "—",
            "An unconfirmed spin exposed confirmed post-spin parity.");

        var recognitionOnly = snapshot with { CommittedTerrainTransition = null };
        SetPrivateField(window, "_snapshot", recognitionOnly);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "SpinEventStatusText") ==
               "検知 T-SPIN候補（回転終端到達） · 地形— · 候補1",
            "A recognized T boundary disappeared when terrain evaluation was unavailable.");

        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");
        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            var overlayText = string.Join(' ', Descendants(overlay)
                .OfType<TextBlock>()
                .Select(static text => text.Text));
            Assert(!overlayText.Contains("RotationEndReachable", StringComparison.Ordinal) &&
                   !overlayText.Contains("MissingRotationEvidence", StringComparison.Ordinal) &&
                   !overlayText.Contains("QualityConfirmed", StringComparison.Ordinal),
                "OBS overlay leaked expert-only spin recognition diagnostics.");
            Assert(OverlayText(overlay, "OverlayTransitionClear") == "TSS候補" &&
                   OverlayText(overlay, "OverlayTransitionResult") == "回転終端到達" &&
                   OverlayText(overlay, "OverlayTransitionClass") == "CLASS —" &&
                   OverlayText(overlay, "OverlayStatus") == "TSS候補 / 回転終端到達",
                "OBS overlay presented rotation-end reachability as a confirmed TSS.");

            var geometryCandidate = candidate with
            {
                Status = SpinRecognitionStatus.GeometryOnly,
                EvidenceSource = SpinEvidenceSource.GeometryOnly,
                IsReachable = false,
            };
            var geometryOnly = snapshot with
            {
                CurrentSpinRecognition = new TSpinRecognitionTelemetry(
                    contextId: 95,
                    candidates: [geometryCandidate],
                    consensus: SpinRecognitionConsensus.GeometryOnly,
                    lastCompletedStage: SpinRecognitionStage.PoseResolved,
                    reasons: [SpinRecognitionFailureReason.MissingRotationEvidence],
                    diagnostic: "geometry fixture"),
            };
            overlay.Present(geometryOnly);
            Assert(OverlayText(overlay, "OverlayTransitionClear") == "T消し1ライン" &&
                   OverlayText(overlay, "OverlayTransitionResult") == "形状のみ・未確定" &&
                   OverlayText(overlay, "OverlayStatus") ==
                       "T消し1ライン / 形状のみ・T-spin未確定",
                "OBS overlay presented geometry-only evidence as a confirmed T-spin.");

            var conditional = geometryOnly with
            {
                CurrentSpinRecognition = new TSpinRecognitionTelemetry(
                    contextId: 96,
                    candidates: [geometryCandidate with
                    {
                        Status = SpinRecognitionStatus.Ambiguous,
                        EvidenceSource = SpinEvidenceSource.Missing,
                    }],
                    consensus: SpinRecognitionConsensus.Conditional,
                    lastCompletedStage: SpinRecognitionStage.PoseResolved,
                    reasons: [SpinRecognitionFailureReason.MixedCandidateSpinStatus],
                    diagnostic: "conditional fixture"),
            };
            overlay.Present(conditional);
            Assert(OverlayText(overlay, "OverlayTransitionClear") == "T消し1ライン" &&
                   OverlayText(overlay, "OverlayTransitionResult") ==
                       "候補条件分岐・未確定" &&
                   OverlayText(overlay, "OverlayStatus") ==
                       "T消し1ライン / T-spin未確定",
                "OBS overlay presented conditional recognition as a confirmed T-spin.");

            var allCandidatesConfirmed = conditional with
            {
                CurrentSpinRecognition = new TSpinRecognitionTelemetry(
                    contextId: 97,
                    candidates:
                    [
                        candidate with { Status = SpinRecognitionStatus.ConfirmedFull },
                        candidate with { Status = SpinRecognitionStatus.ConfirmedMini },
                    ],
                    consensus: SpinRecognitionConsensus.SpinConfirmedClassificationConditional,
                    lastCompletedStage: SpinRecognitionStage.SpinRuleEvaluated,
                    reasons: [SpinRecognitionFailureReason.MixedCandidateSpinStatus],
                    diagnostic: "classification-only conditional fixture"),
            };
            overlay.Present(allCandidatesConfirmed);
            Assert(OverlayText(overlay, "OverlayTransitionClear") == "TSS/TSM" &&
                   OverlayText(overlay, "OverlayStatus") == "TSS/TSM / 条件分岐" &&
                   OverlayText(overlay, "OverlayTransitionCandidate") == "認識2/地形1",
                "Mixed Full/Mini evidence was incorrectly collapsed to TSS.");

            var miniOnly = conditional with
            {
                CurrentSpinRecognition = new TSpinRecognitionTelemetry(99,
                    [candidate with { Status = SpinRecognitionStatus.ConfirmedMini }],
                    SpinRecognitionConsensus.ConfirmedMini, SpinRecognitionStage.SpinRuleEvaluated, [], null),
            };
            overlay.Present(miniOnly);
            Assert(OverlayText(overlay, "OverlayTransitionClear") == "TSM" &&
                   OverlayText(overlay, "OverlaySpinEventStatus").Contains("TSM", StringComparison.Ordinal),
                "Mini recognition still displayed TSS.");
            var terminalFormatter = typeof(MainWindow).Assembly.GetType("TetrioParity.Desktop.DecisionAnalysisPresentation")!
                .GetMethod("FormatTerminal", BindingFlags.Public | BindingFlags.Static)!;
            string TerminalLabel(int count, TSpinClassification classification) =>
                (string)terminalFormatter.Invoke(null, [count, classification])!;
            Assert(TerminalLabel(1, TSpinClassification.Mini) == "TSM" &&
                   TerminalLabel(1, TSpinClassification.Full) == "TSS" &&
                   TerminalLabel(2, TSpinClassification.Mini) == "TSM 2",
                "Ranked terminal labels ignore Mini classification or actual clears.");

            var inconsistentAggregate = geometryOnly with
            {
                CurrentSpinRecognition = new TSpinRecognitionTelemetry(
                    contextId: 98,
                    candidates: [geometryCandidate],
                    consensus: SpinRecognitionConsensus.ConfirmedFull,
                    lastCompletedStage: SpinRecognitionStage.SpinRuleEvaluated,
                    reasons: [SpinRecognitionFailureReason.PoseEvidenceMismatch],
                    diagnostic: "inconsistent aggregate fixture"),
            };
            overlay.Present(inconsistentAggregate);
            Assert(OverlayText(overlay, "OverlayTransitionClear") == "T消し1ライン" &&
                   OverlayText(overlay, "OverlayTransitionResult") == "T-spin未確定" &&
                   OverlayText(overlay, "OverlayStatus") ==
                       "T消し1ライン / T-spin判定不能",
                "A confirmed aggregate with a non-confirmed candidate failed open.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertSpinTerminalDistinctions(MainWindow window)
    {
        var seed = CreateSnapshot(
            CreateParity(1, 2),
            new DecisionAnalysisTelemetry(
                119,
                DecisionAnalysisState.Searching,
                3,
                20,
                399,
                1,
                null,
                null,
                TimeSpan.Zero)) with
        {
            CurrentDecisionAnalysis = null,
        };
        var fixture = CreateConfirmedTstFixture(seed);
        var placement = fixture.Snapshot.CommittedTerrainTransition!.PlacementTransitions[0];
        var baseCandidate = fixture.Snapshot.CurrentSpinRecognition!.Candidates[0];
        var frame = new ParityFrame(4, 1);

        var zeroResult = CreateDiagnosticTransitionResult(0, TransitionScopeStatus.DirectRecountOnly, frame);
        var zeroCandidate = baseCandidate with { ParityTransition = zeroResult };
        var zeroSnapshot = CreateDiagnosticSnapshot(
            fixture.Snapshot,
            placement,
            zeroResult,
            zeroCandidate,
            SpinRecognitionConsensus.ConfirmedFull,
            SpinRecognitionFailureReason.None);
        SetPrivateField(window, "_snapshot", zeroSnapshot);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "TransitionClearText") == "T-SPIN 0" &&
               Text(window, "DecisionDetailText").Contains("clear=0", StringComparison.Ordinal) &&
               Text(window, "DecisionDetailText").Contains(
                   "terminal=outside-default-search",
                   StringComparison.Ordinal),
            "T-Spin Zero was not distinguished from a non-spin or search terminal.");

        var singleResult = CreateDiagnosticTransitionResult(1, TransitionScopeStatus.DirectRecountOnly, frame);
        var nonSpinCandidate = baseCandidate with
        {
            Status = SpinRecognitionStatus.NotSpin,
            RuleResult = baseCandidate.RuleResult! with
            {
                Classification = TSpinClassification.NotSpin,
            },
            ParityTransition = singleResult,
        };
        var nonSpinSnapshot = CreateDiagnosticSnapshot(
            fixture.Snapshot,
            placement,
            singleResult,
            nonSpinCandidate,
            SpinRecognitionConsensus.NotSpin,
            SpinRecognitionFailureReason.None);
        SetPrivateField(window, "_snapshot", nonSpinSnapshot);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "TransitionClearText") == "T消し1ライン" &&
               Text(window, "DecisionDetailText").Contains(
                   "terminal=not-spin",
                   StringComparison.Ordinal),
            "An ordinary T clear was not kept distinct from T-Spin Zero.");

        var exactResult = CreateDiagnosticTransitionResult(1, TransitionScopeStatus.ExactAffine, frame);
        var reachableExact = baseCandidate with
        {
            Status = SpinRecognitionStatus.RotationEndReachable,
            EvidenceSource = SpinEvidenceSource.GeometryAndReachability,
            ParityTransition = exactResult,
        };
        var reachableExactSnapshot = CreateDiagnosticSnapshot(
            fixture.Snapshot,
            placement,
            exactResult,
            reachableExact,
            SpinRecognitionConsensus.RotationEndReachable,
            SpinRecognitionFailureReason.MissingRotationEvidence);
        SetPrivateField(window, "_snapshot", reachableExactSnapshot);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "TransitionClearText") == "TSS候補" &&
               Text(window, "DecisionDetailText").Contains(
                   "parity=ExactAffine",
                   StringComparison.Ordinal),
            "Rotation-end reachability and exact parity were not displayed as separate guarantees.");
    }

    private static AnalysisSnapshot CreateDiagnosticSnapshot(
        AnalysisSnapshot source,
        LockedPlacementTransition placement,
        TerrainTransitionResult transition,
        CandidateSpinRecognition candidate,
        SpinRecognitionConsensus consensus,
        SpinRecognitionFailureReason reason) => source with
    {
        CurrentDecisionAnalysis = null,
        CurrentSpinRecognition = new TSpinRecognitionTelemetry(
            contextId: 702,
            [candidate],
            consensus,
            SpinRecognitionStage.TerrainTransitionEvaluated,
            [reason],
            "terminal distinction fixture"),
        CommittedTerrainTransition = new TerrainTransitionTelemetry(
            [placement],
            [transition],
            new TransitionConsensus(
                TransitionConsensusStatus.Unknown,
                null,
                null,
                null,
                "terminal distinction fixture"),
            transition.EventFrame),
    };

    private static TerrainTransitionResult CreateDiagnosticTransitionResult(
        int clearCount,
        TransitionScopeStatus scope,
        ParityFrame frame) => new(
            clearCount,
            clearCount switch
            {
                1 => SpinClearDisplayKind.Single,
                2 => SpinClearDisplayKind.Double,
                3 => SpinClearDisplayKind.Triple,
                _ => SpinClearDisplayKind.Other,
            },
            frame,
            null,
            null,
            null,
            null,
            null,
            null,
            scope == TransitionScopeStatus.ExactAffine
                ? [new TargetTerrainTransition(
                    frame,
                    null,
                    null,
                    null,
                    null,
                    null,
                    scope,
                    "terminal distinction fixture")]
                : [],
            Enumerable.Range(0, clearCount).ToArray(),
            scope,
            "terminal distinction fixture");

    private static void AssertConfirmedSpinEventSurvivesDecisionLifecycle(MainWindow window)
    {
        var currentParity = CreateParity(1, 2);
        var searching = new DecisionAnalysisTelemetry(
            120,
            DecisionAnalysisState.Searching,
            3,
            21,
            400,
            3,
            null,
            null,
            TimeSpan.Zero);
        var fixture = CreateConfirmedTstFixture(CreateSnapshot(currentParity, searching));

        SetPrivateField(window, "_snapshot", fixture.Snapshot);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "DecisionSearchStateText") == "探索中" &&
               Text(window, "LeftHeadingText") == "LEFT 屋根",
            "A latched T event replaced the current search/current-board presentation.");
        Assert(Text(window, "SpinEventStatusText").Contains("TST / 遷移確定", StringComparison.Ordinal),
            "The confirmed TST disappeared when the next decision search began.");
        foreach (var required in new[] { "R0", "確定", "軸5 / 段4", "候補1" })
        {
            Assert(Text(window, "SpinEventStatusText").Contains(required, StringComparison.Ordinal),
                $"The event latch omitted '{required}'.");
        }

        var completed = fixture.Snapshot with
        {
            CurrentDecisionAnalysis = CreateRecommendation(SearchCompleteness.CompleteAutoScope),
            TimestampTicks = fixture.Snapshot.TimestampTicks + 1,
        };
        SetPrivateField(window, "_snapshot", completed);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "StatusText") == "PARITY BEST",
            "The confirmed-event latch hid the current PARITY BEST result.");
        Assert(Text(window, "SpinEventStatusText").Contains("TST / 遷移確定", StringComparison.Ordinal),
            "The confirmed TST disappeared when the decision search completed.");

        var afterNonTLock = completed with { TimestampTicks = completed.TimestampTicks + 1 };
        SetPrivateField(window, "_snapshot", afterNonTLock);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "SpinEventStatusText").Contains("TST / 遷移確定", StringComparison.Ordinal),
            "A following non-T boundary removed the readable TST result.");

        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(fixture.Snapshot);
            Assert(OverlayText(overlay, "OverlaySpinEventStatus")
                    .Contains("TST / 遷移確定", StringComparison.Ordinal),
                "OBS lost the confirmed TST while decision analysis was searching.");
            Assert(OverlayText(overlay, "OverlayDetectionDetail").Contains(
                       "R0", StringComparison.Ordinal) &&
                   OverlayText(overlay, "OverlayDetectionDetail").Contains(
                       "軸5 / 段4", StringComparison.Ordinal),
                "OBS event latch omitted R/F or event axis/reference row.");
            overlay.Present(completed);
            Assert(OverlayText(overlay, "OverlayTopCandidates").Contains("1.", StringComparison.Ordinal) &&
                   OverlayText(overlay, "OverlaySpinEventStatus")
                       .Contains("TST / 遷移確定", StringComparison.Ordinal),
                "OBS could not show PARITY BEST and the confirmed T event together.");

            var nextTBoundary = completed with
            {
                CommittedTerrainTransition = null,
                CurrentSpinRecognition = null,
                TimestampTicks = completed.TimestampTicks + 2,
            };
            overlay.Present(nextTBoundary);
            Assert(OverlayText(overlay, "OverlaySpinEventStatus") == "検知 —",
                "A new T/reset boundary retained an obsolete confirmed T event.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertStructuredSpinCommitLog()
    {
        var fixture = CreateConfirmedTstFixture(CreateSnapshot(
            CreateParity(1, 2),
            new DecisionAnalysisTelemetry(
                121,
                DecisionAnalysisState.Searching,
                3,
                22,
                401,
                1,
                null,
                null,
                TimeSpan.Zero)));
        var transition = fixture.Snapshot.CommittedTerrainTransition!;
        var recognition = fixture.Snapshot.CurrentSpinRecognition!;
        var placement = transition.PlacementTransitions[0];
        var commit = fixture.Commit with
        {
            Detail = "RAWKEY:Space/Z/A",
            PlacementTransitions = [placement],
        };
        var log = InvokePrivateStaticResult<string>(
            typeof(MainWindow),
            "DescribeTSpinCommit",
            commit,
            transition,
            recognition,
            false);

        foreach (var required in new[]
        {
            "session=17",
            "context=701",
            "parentRevision=41",
            "boardRevision=42",
            "generation=9",
            "timestampTicks=123456",
            "placementCount=1",
            "garbageRows=0",
            "candidateCount=1",
            "candidatesByPiece={T:1}",
            "poseCount=1",
            "movement=tetrio:SRS+",
            "spinProfile=all-mini+",
            "consensus=ConfirmedFull",
            "stage=TerrainTransitionEvaluated",
            "terrainCandidates=1",
            "terrainConsensus=Confirmed",
            "qualityStatus=QualityConfirmed",
            "candidate[0]={status=ConfirmedFull / piece=T",
            "status=ConfirmedFull",
            "evidence=InputReconciled",
            "reachable=yes",
            "pose=T:Right@3,0;pivot=4,1;confidence=VisualExact",
            "kick=Spawn>Right@0,0;attempt=0;ordinal=direct;profile=tetrio:SRS+",
            "rule=Full;grounded=True;immobile=True;corners=4;front=2;kickUpgrade=False",
            "clear=3",
            "parity=DirectRecountOnly",
            "eventFrame=4,3",
            "targetFrames=4,3:DirectRecountOnly",
        })
        {
            Assert(log.Contains(required, StringComparison.Ordinal),
                $"Structured T-spin log omitted '{required}'.");
        }

        Assert(!log.Contains("RAWKEY", StringComparison.Ordinal) &&
               !log.Contains("Space/Z/A", StringComparison.Ordinal),
            "Structured T-spin logging exposed free-form input key text.");

        var trustedCandidate = recognition.Candidates[0];
        var claimedContext = new SpinEvidenceContext(17, 40, 42, 9, 123456);
        var expectedContext = new SpinEvidenceContext(17, 41, 42, 9, 123456);
        var rejectedPlacement = new LockedPlacementTransition(
            placement.BeforeBoard,
            placement.AfterBoard,
            placement.Piece,
            placement.PlacedCells,
            placement.ClearedRows,
            spinEvidence: null,
            trustedCandidate.Pose)
        {
            RejectedSpinEvidence =
            [
                new RejectedSpinEvidence(
                    placement.SpinEvidence!,
                    SpinEvidenceRejectionReason.ContextMismatch,
                    claimedContext,
                    expectedContext),
            ],
        };
        var rejectedRecognition = new TSpinRecognitionTelemetry(
            contextId: 702,
            [trustedCandidate with
            {
                Placement = rejectedPlacement,
                Status = SpinRecognitionStatus.Ambiguous,
                EvidenceSource = SpinEvidenceSource.Missing,
                RuleResult = null,
            }],
            SpinRecognitionConsensus.Ambiguous,
            SpinRecognitionStage.RotationEvidenceReconciled,
            [SpinRecognitionFailureReason.EvidenceContextMismatch],
            "RAWKEY:Space/Z/A");
        var rejectedLog = InvokePrivateStaticResult<string>(
            typeof(MainWindow),
            "DescribeTSpinCommit",
            commit with
            {
                PlacementTransition = rejectedPlacement,
                PlacementTransitions = [rejectedPlacement],
            },
            null,
            rejectedRecognition,
            false);
        Assert(rejectedLog.Contains(
                   "rejected=ContextMismatch:",
                   StringComparison.Ordinal) &&
               rejectedLog.Contains(
                   "claimed=17,40,42,9,123456;expected=17,41,42,9,123456",
                   StringComparison.Ordinal),
            "Structured diagnostics lost claimed/expected evidence context.");
        Assert(!rejectedLog.Contains("RAWKEY", StringComparison.Ordinal),
            "Rejected-evidence diagnostics exposed free-form input key text.");
    }

    private static ConfirmedTstFixture CreateConfirmedTstFixture(AnalysisSnapshot snapshot)
    {
        var pose = new PlacementPoseEvidence(
            CellKind.T,
            RotationState.Right,
            originX: 3,
            originY: 0,
            new GameplayGridPoint(4, 1),
            EvidenceConfidence.VisualExact);
        var kick = new RotationKickEvidence(
            SrsKickProvider.TetrioSrsPlusProfileId,
            new RotationTransition(RotationState.Spawn, RotationState.Right),
            new RotationKickAttempt(GameplayKickOffset.Zero, 0, null));
        var evidence = new SpinEvidence
        {
            Provenance = SpinEvidenceProvenance.Input,
            LastSuccessfulActionWasRotation = true,
            FinalRotationQuarterTurns = (int)RotationState.Right,
            FinalOrigin = pose.Origin,
            FromRotationQuarterTurns = (int)RotationState.Spawn,
            RotationEndOrigin = pose.Origin,
            KickIndex = 0,
            RotationKickOffset = GameplayKickOffset.Zero,
            DirectExcludedKickIndex = null,
            MovementRuleProfileId = SrsKickProvider.TetrioSrsPlusProfileId,
            FinalRotationKick = kick,
        };
        var placedCells = pose.Cells
            .Select(static point => new GridPoint(point.X, point.Y))
            .ToArray();
        var before = new BoardSnapshot();
        var after = placedCells.Aggregate(
            before,
            static (board, point) => board.WithCell(point.X, point.Y, CellKind.T));
        var placement = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            placedCells,
            [0, 1, 2],
            evidence,
            pose);
        var frame = new ParityFrame(4, 3);
        var targetParity = snapshot.Parity ?? CreateParity(0, 0);
        var transitionResult = new TerrainTransitionResult(
            3,
            SpinClearDisplayKind.Triple,
            frame,
            targetParity,
            targetParity,
            null,
            null,
            null,
            ProjectedTransitionClass.R0,
            [new TargetTerrainTransition(
                frame,
                targetParity,
                null,
                null,
                null,
                null,
                TransitionScopeStatus.DirectRecountOnly,
                "fixture")],
            [0, 1, 2],
            TransitionScopeStatus.DirectRecountOnly,
            "fixture",
            evidence);
        var terrain = new TerrainTransitionTelemetry(
            [placement],
            [transitionResult],
            new TransitionConsensus(
                TransitionConsensusStatus.Confirmed,
                new PtVector(0, 0),
                null,
                null,
                "fixture",
                TransitionQualityConsensusStatus.QualityConfirmed,
                TransitionTerrainQuality.Balanced),
            frame);
        var rule = new TSpinRuleResult(
            TSpinClassification.Full,
            IsGrounded: true,
            IsImmobile: true,
            OccupiedCornerCount: 4,
            OccupiedFrontCornerCount: 2,
            UpgradedByKick: false,
            "fixture");
        var candidate = new CandidateSpinRecognition(
            placement,
            SpinRecognitionStatus.ConfirmedFull,
            SpinEvidenceSource.InputReconciled,
            pose,
            IsReachable: true,
            rule,
            transitionResult,
            "RAWKEY:Space/Z/A");
        var recognition = new TSpinRecognitionTelemetry(
            contextId: 701,
            [candidate],
            SpinRecognitionConsensus.ConfirmedFull,
            SpinRecognitionStage.TerrainTransitionEvaluated,
            [SpinRecognitionFailureReason.None],
            "RAWKEY:Space/Z/A",
            SrsKickProvider.TetrioSrsPlusProfileId,
            SpinRuleProfile.TetrioAllMiniPlus.Id);
        var confirmedSnapshot = snapshot with
        {
            CommittedTerrainTransition = terrain,
            CurrentSpinRecognition = recognition,
        };
        var commit = new TrackingBoardCommitResult(
            TrackingBoardCommitOutcome.ConfirmedPrediction,
            IsCommitted: true,
            after,
            [0, 1, 2],
            Generation: 9,
            "RAWKEY:Space/Z/A",
            placement,
            CellKind.T)
        {
            PlacementTransitions = [placement],
            SessionId = 17,
            ParentBoardRevision = 41,
            BoardRevision = 42,
            VisualTimestampTicks = 123456,
            PlacementCount = 1,
            GarbageRowsAdded = 0,
        };
        return new ConfirmedTstFixture(confirmedSnapshot, commit);
    }

    private static AnalysisSnapshot CreateSnapshot(
        ParityAnalysis? parity,
        DecisionAnalysisTelemetry decision) =>
        new(
            parity,
            [CellKind.I, CellKind.T, CellKind.O],
            0.98,
            SyncState.Tracking,
            null,
            1234)
        {
            BoardAxisColumn = parity?.AxisColumn,
            BoardReferenceRow = parity?.ReferenceRow,
            CurrentDecisionAnalysis = decision,
            CommittedTerrainTransition = new TerrainTransitionTelemetry(
                [],
                [],
                new TransitionConsensus(
                    TransitionConsensusStatus.Unknown,
                    null,
                    null,
                    null,
                    "retained historical fixture"),
                null),
        };

    internal static DecisionAnalysisTelemetry CreateRecommendation(
        SearchCompleteness completeness,
        int candidateCount = 1,
        SearchCoverageStatus? coverageStatus = null,
        CandidateProvenance? provenance = null,
        ParityEvaluationCertainty certainty =
            ParityEvaluationCertainty.QualityConfirmed,
        PieceFlowTerminalPrerequisite terminalPrerequisite = PieceFlowTerminalPrerequisite.None)
    {
        if (candidateCount is < 1 or > 5)
            throw new ArgumentOutOfRangeException(nameof(candidateCount));
        var sourceParity = CreateParity(1, 2);
        var targetParity = CreateParity(0, 0);
        var frame = new ParityFrame(4, 2);
        var frameResolution = new PostSpinFrameResolution(
            PostSpinFrameResolutionStatus.Resolved,
            4,
            2,
            frame,
            null);
        var transition = new TerrainTransitionResult(
            2,
            SpinClearDisplayKind.Double,
            frame,
            sourceParity,
            targetParity,
            null,
            null,
            null,
            ProjectedTransitionClass.R1,
            [new TargetTerrainTransition(
                frame,
                targetParity,
                null,
                null,
                null,
                null,
                TransitionScopeStatus.DirectRecountOnly,
                "fixture direct recount")],
            [0, 1],
            TransitionScopeStatus.DirectRecountOnly,
            "fixture transition");
        var parityAssessment = new PostSpinParityAssessment(
            transition,
            frameResolution,
            targetParity,
            TerrainQuality.Balanced,
            certainty,
            "fixture parity");

        var terminalPose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Right, 4, 1);
        var plan = new PieceFlowPlan(
            [
                new PieceTurn(0, CellKind.O, PieceFlowHoldAction.None),
                new PieceTurn(1, CellKind.T, terminalPrerequisite == PieceFlowTerminalPrerequisite.None
                    ? PieceFlowHoldAction.None : PieceFlowHoldAction.SwapKnownPiece),
            ],
            terminalTurnIndex: 1, terminalPrerequisite);
        var goal = new TSpinGoal(
            new TSpinGoalCore(
                terminalPose,
                [0, 1],
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty),
            new AutoConstructionEnvelope(0, 10, 0, 5),
            plan,
            minLineFillPieces: 0,
            lowerBandAxisColumn: 4);
        var kick = new RotationKickEvidence(
            SrsKickProvider.TetrioSrsPlusProfileId,
            new RotationTransition(RotationState.Spawn, RotationState.Right),
            new RotationKickAttempt(KickOffset.Zero, 0, null));
        var route = new OrderedTSpinRoute(
            new RotationEndEdge(
                new ReachabilityPose(RotationState.Spawn, 4, 1),
                new ReachabilityPose(RotationState.Right, 4, 1),
                ReachabilityEdgeKind.RotateClockwise,
                kick),
            new TSpinRuleResult(
                TSpinClassification.Full,
                IsGrounded: true,
                IsImmobile: false,
                OccupiedCornerCount: 3,
                OccupiedFrontCornerCount: 2,
                UpgradedByKick: false,
                Diagnostic: null));
        var emptyBoard = new BoardSnapshot();
        var firstMoves = new List<RankedFirstMove>(candidateCount);
        for (var index = 0; index < candidateCount; index++)
        {
            var firstPose = TetrominoGeometry.CreatePose(
                CellKind.O,
                RotationState.Spawn,
                1 + index,
                0);
            var steps = new[]
            {
                new OrderedPlacementStep(0, PieceFlowHoldAction.None, firstPose, null),
                new OrderedPlacementStep(1, plan.Turns[1].HoldAction, terminalPose, null),
            };
            var construction = new VerifiedOrderedConstruction(
                OrderedTerminalKind.PlannedGoal,
                goal,
                steps,
                SearchBoard.Empty,
                [route],
                new LockedPlacementSimulationResult(
                    true,
                    emptyBoard,
                    emptyBoard,
                    [0, 1],
                    null),
                equivalentPathCount: 3);
            var path = new RankedTerminalPath(
                construction,
                parityAssessment,
                provenance: provenance);
            firstMoves.Add(new RankedFirstMove(
                construction.FirstMove,
                path,
                totalPathCount: 3,
                terminalCandidateCount: 1));
        }
        var metrics = new SearchLayerMetrics(
            TotalPieceCount: 2,
            PieceFlowPlans: 1,
            GeneratedGoals: 7,
            GoalsPrunedByBounds: null,
            LineFillStates: 11,
            RoofStates: 5,
            StructuralCandidates: 3,
            OrderedCandidates: 2,
            ReachableTerminalTs: 1,
            ExactParityCandidates: candidateCount,
            DistinctFirstMoves: candidateCount,
            TranspositionHits: 4,
            PeakFrontier: null,
            AllocatedBytes: 1234,
            Elapsed: TimeSpan.FromMilliseconds(4),
            Completed: true);
        var result = new GoalDirectedTSpinSearchResult(
            completeness,
            new FirstMoveAggregationResult(firstMoves),
            [metrics],
            maxTotalPieces: 3,
            new DirectTerrainAssessment(
                frameResolution,
                sourceParity,
                TerrainQuality.OneSideDisturbed),
            new SameCurrentTSpinSearchResult([], 0, 0, 0),
            new PieceFlowAnalysis([plan], PieceFlowAnalysisStatus.Complete),
            "phase8 fixture",
            new ParityRank(true, TerrainQuality.Balanced, 3),
            coverageStatus);
        return new DecisionAnalysisTelemetry(
            91,
            DecisionAnalysisState.Completed,
            3,
            13,
            199,
            2,
            result,
            result.Diagnostic,
            TimeSpan.FromMilliseconds(5));
    }

    private static ParityAnalysis CreateParity(int evenResidue, int oddResidue) =>
        new(
            AxisColumn: 4,
            AxisSurfaceHeight: 2,
            ReferenceRow: 2,
            new SideParity(
                BoardSide.Left,
                Width: 4,
                SkyCount: evenResidue,
                YellowCount: 0,
                Difference: evenResidue,
                Residue: evenResidue,
                (ParityType)evenResidue),
            new SideParity(
                BoardSide.Right,
                Width: 5,
                SkyCount: oddResidue,
                YellowCount: 0,
                Difference: oddResidue,
                Residue: oddResidue,
                (ParityType)oddResidue));

    private sealed record ConfirmedTstFixture(
        AnalysisSnapshot Snapshot,
        TrackingBoardCommitResult Commit);

    private static string Text(MainWindow window, string name) =>
        RequireElement<TextBlock>(window, name).Text;

    private static string OverlayText(OverlayWindow window, string name) =>
        window.FindName(name) is TextBlock text
            ? new TextRange(text.ContentStart, text.ContentEnd).Text.TrimEnd('\r', '\n')
            : throw new InvalidOperationException($"{name} was not found on the overlay.");

    private static T RequireOverlayElement<T>(OverlayWindow window, string name)
        where T : FrameworkElement =>
        window.FindName(name) as T ??
        throw new InvalidOperationException($"{name} was not found on the overlay.");

    private static void AssertOverlayTopThreeFits(OverlayWindow overlay)
    {
        var candidates = RequireOverlayElement<TextBlock>(overlay, "OverlayTopCandidates");
        candidates.Inlines.Clear();
        candidates.Inlines.Add(new Run("1. HOLD後 Tを10列・下向き · TST · hole 200 · ◎ 良好 · 合計7ミノ")
            { FontSize = 26, FontWeight = FontWeights.Bold });
        candidates.Inlines.Add(new LineBreak());
        candidates.Inlines.Add(new Run("2. Iを5列・右向き · TST · ◎ 良好 · 合計3ミノ"));
        candidates.Inlines.Add(new LineBreak());
        candidates.Inlines.Add(new Run("3. Tを7列・左向き · TSS · ○ 継続可 · 合計4ミノ"));
        var content = overlay.Content as FrameworkElement ??
            throw new InvalidOperationException("Overlay content root was not found.");
        content.Measure(new Size(overlay.Width, overlay.Height));
        content.Arrange(new Rect(0, 0, overlay.Width, overlay.Height));
        content.UpdateLayout();

        var bounds = candidates.TransformToAncestor(content).TransformBounds(
            new Rect(0, 0, candidates.ActualWidth, candidates.ActualHeight));
        Assert(candidates.ActualHeight >= candidates.LineHeight * 3 &&
               bounds.Bottom <= content.ActualHeight + 0.5,
            "The overlay clipped one or more TOP 3 candidate lines.");
        foreach (var run in candidates.Inlines.OfType<Run>())
        {
            var measured = new FormattedText(run.Text, System.Globalization.CultureInfo.CurrentUICulture,
                FlowDirection.LeftToRight, new Typeface(candidates.FontFamily, run.FontStyle,
                    run.FontWeight, run.FontStretch), run.FontSize, candidates.Foreground, 1);
            Assert(measured.Width <= candidates.ActualWidth,
                "A long HOLD/column-10 recommendation does not fit at minimum overlay width.");
        }

        Rect Bounds(string name)
        {
            var element = RequireOverlayElement<FrameworkElement>(overlay, name);
            return element.TransformToAncestor(content).TransformBounds(new Rect(element.RenderSize));
        }
        var sections = new[] { "OverlayRankingSection", "OverlayEventSection", "OverlayStatusSection", "OverlayRoofSection" }
            .Select(Bounds).ToArray();
        for (var index = 1; index < sections.Length; index++)
            Assert(sections[index - 1].Bottom <= sections[index].Top + 0.5,
                "Overlay ranking/event/status/roof sections overlap or are out of order.");
        Assert(sections[^1].Bottom <= content.ActualHeight + 0.5, "Roof row is clipped.");
        var detection = Bounds("OverlaySpinEventStatus");
        var search = Bounds("OverlaySearchState");
        Assert(Math.Abs(detection.Top - search.Top) < 1 && detection.Right < search.Left,
            "Detection and search are not side by side.");
        var fields = new[] { "OverlayTransitionClearHeading", "OverlayTransitionClassHeading", "OverlayTransitionResultHeading",
            "OverlayTransitionFrameHeading", "OverlayTransitionCandidateHeading" }.Select(Bounds).ToArray();
        Assert(fields.All(field => Math.Abs(field.Top - fields[0].Top) < 1),
            "CLEAR/CLASS/STATE/FRAME/CAND are not on one row.");

        var bitmap = new RenderTargetBitmap((int)overlay.Width, (int)overlay.Height, 96, 96, PixelFormats.Pbgra32);
        bitmap.Render(content);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bitmap));
        using var file = System.IO.File.Create(System.IO.Path.Combine(AppContext.BaseDirectory, "overlay-layout.png"));
        encoder.Save(file);
    }

    private static T RequireElement<T>(MainWindow window, string name)
        where T : FrameworkElement =>
        window.FindName(name) as T ??
        throw new InvalidOperationException($"{name} was not found.");

    private static void SetPrivateField(object target, string name, object? value)
    {
        var field = LiveTestAccess.Field(target, name);
        field.SetValue(target, value);
    }

    private static T GetPrivateField<T>(object target, string name)
    {
        var field = LiveTestAccess.Field(target, name);
        return field.GetValue(target) is T value
            ? value
            : throw new InvalidOperationException($"Private field {name} did not contain {typeof(T).Name}.");
    }

    private static void InvokePrivate(
        object target,
        string name,
        params object?[] arguments)
    {
        var method = LiveTestAccess.Method(target, name);
        _ = method.Invoke(target, arguments);
    }

    private static T InvokePrivateStaticResult<T>(
        Type targetType,
        string name,
        params object?[] arguments)
    {
        var method = LiveTestAccess.StaticMethod(targetType, name);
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

    private static IEnumerable<DependencyObject> Ancestors(DependencyObject child)
    {
        for (var current = LogicalTreeHelper.GetParent(child);
             current is not null;
             current = LogicalTreeHelper.GetParent(current))
        {
            yield return current;
        }
    }

    private static Color BrushColor(Brush brush) =>
        brush is SolidColorBrush solid
            ? solid.Color
            : throw new InvalidOperationException("Expected a solid color brush.");

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
