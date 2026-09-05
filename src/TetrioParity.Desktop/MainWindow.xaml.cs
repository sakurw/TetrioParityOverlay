using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.Mock;
using TetrioParity.Desktop.Diagnostics;
using TetrioParity.Engine;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Input.Windows;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Desktop;

public partial class MainWindow : Window
{
    private const int VisibleRows = BoardSnapshot.StandardHeight;

    private static readonly IReadOnlyDictionary<CellKind, Color> PieceColors =
        new Dictionary<CellKind, Color>
        {
            [CellKind.Empty] = Color.FromRgb(10, 13, 20),
            [CellKind.Garbage] = Color.FromRgb(112, 124, 143),
            [CellKind.I] = Color.FromRgb(43, 207, 235),
            [CellKind.J] = Color.FromRgb(86, 102, 239),
            [CellKind.L] = Color.FromRgb(255, 159, 28),
            [CellKind.O] = Color.FromRgb(255, 216, 61),
            [CellKind.S] = Color.FromRgb(82, 211, 105),
            [CellKind.T] = Color.FromRgb(181, 92, 255),
            [CellKind.Z] = Color.FromRgb(255, 77, 109),
        };

    private readonly IReadOnlyList<MockScenario> _scenarios = MockScenarioFactory.CreateDefaultSet();
    private readonly AnalysisReducer _reducer = new();
    private readonly ICommittedTerrainTransitionAnalyzer _committedTerrainTransitionAnalyzer =
        new CommittedTerrainTransitionAnalyzer();
    private readonly DispatcherTimer _demoTimer;
    private readonly Dictionary<GameAction, Key> _bindings = new();
    private readonly Queue<string> _eventLines = new();

    private BoardSnapshot _board = new();
    private AnalysisSnapshot? _snapshot;
    private OverlayWindow? _overlay;
    private int _scenarioIndex;
    private bool _isAutoDemoRunning;
    private CancellationTokenSource? _liveCancellation;
    private RealtimeAnalysisHost? _liveHost;
    private ForegroundWindowKeyboardInputSource? _liveInputSource;
    private Task? _liveTask;
    private Task? _liveInputTask;
    private DeterministicBoardTracker? _boardTracker;
    private CausalPieceFlowHistory? _pieceFlowHistory;
    private long _lastCommittedBoardAtTicks = long.MinValue;
    private CheckerboardParityAnalyzer? _parityAnalyzer;
    private AuthoritativeBoardCommitGate? _boardCommitGate;
    private TetrioVisionSessionState? _visionSessionState;
    private long _liveVisionSessionId;
    private long _liveResetAtTicks = long.MinValue;
    private double _liveBoardConfidence;
    private double _liveNextConfidence;
    private IReadOnlyList<CellKind> _liveNextQueue = Array.Empty<CellKind>();
    private long _lastAcceptedNextForDecisionTicks = long.MinValue;
    private bool _liveUseConfirmed;
    private bool _historyReseedPending;
    private bool _historyReseedResetsPieceFlow = true;
    private readonly object _decisionDispatchGate = new();
    private LatestDecisionAnalysisCoordinator? _decisionCoordinator;
    private AuthoritativeSearchLock? _lastDecisionLockBoundary;
    private object? _pendingDecisionPublicationSender;
    private DecisionAnalysisTelemetry? _pendingDecisionPublication;
    private bool _decisionDispatchScheduled;
    private int _maxTotalPieces = 7;
    private SearchExecutionProfile _searchExecutionProfile =
        SearchExecutionProfile.LivePreview;
    private ConstructionPolicy _searchConstructionPolicy =
        ConstructionPolicy.StrictRelevant;
    private bool _enableSearchMitm;
    private bool _enablePatternDatabase;
    private bool _enableHeuristicPortfolio;
    private bool _updatingSearchSettings;

    public MainWindow()
    {
        InitializeComponent();

        _demoTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(2.2) };
        _demoTimer.Tick += (_, _) => SelectScenario((_scenarioIndex + 1) % _scenarios.Count);

        ScenarioCombo.ItemsSource = _scenarios.Select(scenario => scenario.Name);
        PaintPieceCombo.ItemsSource = Enum.GetValues<CellKind>().Where(kind => kind != CellKind.Empty);
        PaintPieceCombo.SelectedItem = CellKind.Garbage;
        MaxTotalPiecesCombo.ItemsSource = Enumerable.Range(1, 7);
        MaxTotalPiecesCombo.SelectedItem = _maxTotalPieces;
        SearchProfileCombo.ItemsSource =
            Enum.GetValues<SearchExecutionProfile>();
        ConstructionPolicyCombo.ItemsSource =
            Enum.GetValues<ConstructionPolicy>();
        ApplySearchProfile(
            SearchExecutionProfile.LivePreview,
            restartSearch: false);

        SeedBindings();
        BuildColumnHeaders();
        BuildBoardCells();
        ScenarioCombo.SelectedIndex = 0;
    }

    protected override void OnClosed(EventArgs e)
    {
        _demoTimer.Stop();
        _liveCancellation?.Cancel();
        if (_decisionCoordinator is { } coordinator)
        {
            coordinator.Updated -= DecisionCoordinator_Updated;
            _decisionCoordinator = null;
            ClearPendingDecisionPublication();
            _ = coordinator.DisposeAsync().AsTask();
        }
        _overlay?.Close();
        base.OnClosed(e);
    }

    private void SeedBindings()
    {
        _bindings[GameAction.MoveLeft] = Key.Left;
        _bindings[GameAction.MoveRight] = Key.Right;
        _bindings[GameAction.SoftDrop] = Key.V;
        _bindings[GameAction.HardDrop] = Key.Space;
        _bindings[GameAction.RotateClockwise] = Key.C;
        _bindings[GameAction.RotateCounterClockwise] = Key.X;
        _bindings[GameAction.Rotate180] = Key.Up;
        _bindings[GameAction.Hold] = Key.Down;
        _bindings[GameAction.Retry] = Key.S;
        RefreshBindingLabels();
    }

    private void BuildColumnHeaders()
    {
        ColumnHeaderGrid.Children.Clear();
        for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
        {
            ColumnHeaderGrid.Children.Add(new TextBlock
            {
                Text = (x + 1).ToString(),
                FontFamily = new FontFamily("Cascadia Mono"),
                FontSize = 20,
                Foreground = new SolidColorBrush(Color.FromRgb(112, 125, 145)),
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
            });
        }
    }

    private void BuildBoardCells()
    {
        BoardGrid.Children.Clear();
        for (var displayRow = 0; displayRow < VisibleRows; displayRow++)
        {
            var y = VisibleRows - 1 - displayRow;
            for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
            {
                var cell = new Border
                {
                    Tag = new CellCoordinate(x, y),
                    Margin = new Thickness(0.75),
                    BorderThickness = new Thickness(1),
                    CornerRadius = new CornerRadius(2),
                    Cursor = Cursors.Hand,
                    ToolTip = $"{x + 1}列 / {y + 1}段",
                };
                cell.MouseLeftButtonDown += BoardCell_MouseLeftButtonDown;
                BoardGrid.Children.Add(cell);
            }
        }
    }

    private void SelectScenario(int index)
    {
        if (index < 0 || index >= _scenarios.Count)
        {
            return;
        }

        _scenarioIndex = index;
        if (ScenarioCombo.SelectedIndex != index)
        {
            ScenarioCombo.SelectedIndex = index;
            return;
        }

        var scenario = _scenarios[index];
        _board = scenario.Board;

        var now = Stopwatch.GetTimestamp();
        _snapshot = _reducer.Reduce(new BoardObserved(
            new BoardObservation(_board, scenario.BoardConfidence, now, "mock-board-v1")));
        _snapshot = _reducer.Reduce(new NextObserved(
            new NextObservation(scenario.NextQueue, scenario.NextConfidence, now + 1, "standard-fixture")));

        ScenarioNameText.Text = scenario.Name;
        ScenarioDescriptionText.Text = scenario.Description;
        NextConfidenceText.Text = $"{scenario.NextConfidence:P1}";
        AddEvent($"BOARD   scenario={scenario.Name}  confidence={scenario.BoardConfidence:P1}");
        RenderAll();
    }

    private void AnalyzeEditedBoard()
    {
        var scenario = _scenarios[_scenarioIndex];
        var now = Stopwatch.GetTimestamp();
        _snapshot = _reducer.Reduce(new BoardObserved(
            new BoardObservation(_board, 1.0, now, "interactive-board")));
        AddEvent("BOARD   interactive recount");
        RenderAll();
    }

    private void RenderAll()
    {
        RenderBoard();
        RenderNextQueue();
        RenderAnalysis();
    }

    private void RenderBoard()
    {
        var axisColumn =
            _snapshot?.CommittedTerrainTransition?.CanonicalFrame?.AxisColumn ??
            _snapshot?.AxisColumn ??
            -1;
        var selectedMove = _snapshot?.CurrentDecisionAnalysis is { } decision
            ? DecisionAnalysisPresentation.Create(decision).SelectedFirstMove
            : null;
        var selectedCells = selectedMove is { } move
            ? TetrominoGeometry.GetAbsoluteCells(
                    move.Piece,
                    move.Rotation,
                    move.OriginX,
                    move.OriginY)
                .Select(static point => (point.X, point.Y))
                .ToHashSet()
            : [];

        foreach (var child in BoardGrid.Children)
        {
            if (child is not Border cell || cell.Tag is not CellCoordinate coordinate)
            {
                continue;
            }

            var kind = _board[coordinate.X, coordinate.Y];
            var isAxis = coordinate.X == axisColumn;
            var isSuggested = kind == CellKind.Empty &&
                              selectedCells.Contains((coordinate.X, coordinate.Y));
            var baseColor = PieceColors[kind];

            if (kind == CellKind.Empty)
            {
                baseColor = isAxis
                    ? Color.FromRgb(15, 47, 43)
                    : ((coordinate.X + coordinate.Y) % 2 == 0
                        ? Color.FromRgb(11, 14, 21)
                        : Color.FromRgb(14, 17, 25));
            }

            if (isSuggested && selectedMove is { } suggestion)
            {
                baseColor = Mix(baseColor, PieceColors[suggestion.Piece], 0.58);
            }

            cell.Background = new SolidColorBrush(baseColor);
            cell.BorderBrush = new SolidColorBrush(isSuggested
                ? Lighten(PieceColors[selectedMove!.Value.Piece], 0.25)
                : isAxis
                ? Color.FromRgb(64, 179, 148)
                : kind == CellKind.Empty
                    ? Color.FromRgb(28, 34, 47)
                    : Lighten(baseColor, 0.20));
        }

        for (var index = 0; index < ColumnHeaderGrid.Children.Count; index++)
        {
            if (ColumnHeaderGrid.Children[index] is TextBlock label)
            {
                label.Foreground = new SolidColorBrush(index == axisColumn
                    ? Color.FromRgb(110, 242, 198)
                    : Color.FromRgb(112, 125, 145));
                label.FontWeight = index == axisColumn ? FontWeights.Bold : FontWeights.Normal;
            }
        }
    }

    private void RenderNextQueue()
    {
        NextQueuePanel.Children.Clear();
        if (_snapshot is null)
        {
            return;
        }

        for (var index = 0; index < _snapshot.NextQueue.Count; index++)
        {
            var piece = _snapshot.NextQueue[index];
            var tile = new Border
            {
                Height = index == 0 ? 52 : 38,
                Margin = new Thickness(0, 0, 0, 7),
                CornerRadius = new CornerRadius(8),
                Background = new SolidColorBrush(Color.FromRgb(10, 13, 20)),
                BorderBrush = new SolidColorBrush(index == 0
                    ? PieceColors[piece]
                    : Color.FromRgb(38, 46, 63)),
                BorderThickness = new Thickness(index == 0 ? 2 : 1),
            };

            var grid = new Grid { Margin = new Thickness(12, 0, 12, 0) };
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            grid.ColumnDefinitions.Add(new ColumnDefinition());
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            var marker = new Border
            {
                Width = index == 0 ? 28 : 22,
                Height = index == 0 ? 28 : 22,
                CornerRadius = new CornerRadius(6),
                Background = new SolidColorBrush(PieceColors[piece]),
                Child = new TextBlock
                {
                    Text = piece.ToString(),
                    Foreground = Brushes.White,
                    FontFamily = new FontFamily("Segoe UI Black"),
                    FontSize = index == 0 ? 16 : 13,
                    HorizontalAlignment = HorizontalAlignment.Center,
                    VerticalAlignment = VerticalAlignment.Center,
                },
            };
            Grid.SetColumn(marker, 0);
            grid.Children.Add(marker);

            var label = new TextBlock
            {
                Text = index == 0 ? "NEXT / detected" : $"+{index}",
                Margin = new Thickness(10, 0, 0, 0),
                VerticalAlignment = VerticalAlignment.Center,
                FontSize = index == 0 ? 13 : 12,
                Foreground = new SolidColorBrush(Color.FromRgb(155, 168, 186)),
            };
            Grid.SetColumn(label, 1);
            grid.Children.Add(label);

            if (index == 0)
            {
                var confidence = new TextBlock
                {
                    Text = NextConfidenceText.Text,
                    FontFamily = new FontFamily("Cascadia Mono"),
                    FontSize = 12,
                    Foreground = new SolidColorBrush(Color.FromRgb(110, 242, 198)),
                    VerticalAlignment = VerticalAlignment.Center,
                };
                Grid.SetColumn(confidence, 2);
                grid.Children.Add(confidence);
            }

            tile.Child = grid;
            NextQueuePanel.Children.Add(tile);
        }
    }

    private void RenderAnalysis()
    {
        SpinEventStatusText.Text =
            SpinRecognitionDiagnosticPresentation.CreateEventStatus(_snapshot);
        var decision = RenderDecisionGuide();
        if (decision?.HasRecommendation == true)
        {
            RenderDecisionPrimary(decision);
            _overlay?.Present(_snapshot!);
            return;
        }

        if (_snapshot is not null &&
            _snapshot.CurrentDecisionAnalysis is null &&
            TerrainTransitionPresentation.Create(_snapshot) is { } transition)
        {
            RenderTerrainTransition(transition);
            _overlay?.Present(_snapshot);
            return;
        }

        LeftHeadingText.Text = "LEFT 屋根";
        RightHeadingText.Text = "RIGHT 屋根";
        AxisHeadingText.Text = "AXIS / 基準列";
        ReferenceHeadingText.Text = "REFERENCE / 基準段";
        StateLabelText.Text = "偶→奇 state";
        TransitionSummaryText.Text = "T配置確定待ち";
        TransitionClearText.Text = "—";
        TransitionClassText.Text = "—";
        TransitionResultText.Text = "—";
        TransitionFrameText.Text = "—";
        TransitionCandidateText.Text = "—";
        if (_snapshot?.Parity is not { } parity)
        {
            var referenceUnavailable =
                _snapshot?.SyncState is SyncState.Mock or SyncState.Tracking &&
                _snapshot?.AxisColumn is not null &&
                _snapshot.ReferenceRow is null;
            LeftTypeText.Text = "—";
            RightTypeText.Text = "—";
            LeftRoleText.Text = referenceUnavailable ? "基準段なし" : "確定待ち";
            RightRoleText.Text = referenceUnavailable ? "基準段なし" : "確定待ち";
            AxisText.Text = _snapshot?.AxisColumnNumber?.ToString() ?? "—";
            ReferenceRowText.Text = _snapshot?.ReferenceRowNumber?.ToString() ?? "—";
            StateNameText.Text = "—";
            ConfidenceText.Text = _snapshot is null ? "—" : $"{_snapshot.Confidence:P1}";
            StatusText.Text = decision?.CompletenessText ?? (referenceUnavailable
                ? "盤面確定 / 基準段なし"
                : _snapshot?.SyncState == SyncState.Recovering
                    ? "盤面確定待ち"
                    : "判定保留");
            if (_snapshot is not null)
            {
                _overlay?.Present(_snapshot);
            }

            return;
        }

        LeftTypeText.Text = parity.Left.Type.Symbol();
        RightTypeText.Text = parity.Right.Type.Symbol();
        LeftRoleText.Text = parity.Left.HasEvenWidth ? "偶数列側" : "奇数列側";
        RightRoleText.Text = parity.Right.HasEvenWidth ? "偶数列側" : "奇数列側";
        AxisText.Text = (_snapshot.AxisColumnNumber ?? parity.AxisColumnNumber).ToString();
        ReferenceRowText.Text = (_snapshot.ReferenceRowNumber ?? (parity.ReferenceRow + 1)).ToString();
        StateNameText.Text = parity.StateName;
        ConfidenceText.Text = $"{_snapshot.Confidence:P1}";
        StatusText.Text = decision?.CompletenessText ?? (_snapshot.SyncState switch
        {
            SyncState.Mock => "MOCK / 同期",
            SyncState.Tracking => "認識中",
            SyncState.Recovering => "再同期中",
            SyncState.Unsynced => "判定保留",
            SyncState.Suspended => "停止中",
            _ => "待機",
        });

        _overlay?.Present(_snapshot);
    }

    private DecisionAnalysisPresentation? RenderDecisionGuide()
    {
        var spinDiagnostic = SpinRecognitionDiagnosticPresentation.Create(_snapshot);
        if (_snapshot?.CurrentDecisionAnalysis is not { } telemetry)
        {
            DecisionSearchStateText.Text = "待機";
            DecisionMoveText.Text = "探索開始待ち";
            DecisionTerminalText.Text = "—";
            DecisionTotalPiecesHeadingText.Text = "総使用ミノ数";
            DecisionTotalPiecesText.Text = "—";
            DecisionQualityText.Text = "品質 —";
            DecisionCompletenessText.Text = "探索結果待ち";
            DecisionCountsText.Text = "OBS — / SAME — / FIRST — / PATH — / GOAL —";
            DecisionCandidatesItems.ItemsSource = null;
            DecisionDetailText.Text = AppendDecisionDetail(
                "auto region / stage metrics / stop reason",
                spinDiagnostic);
            return null;
        }

        var presentation = DecisionAnalysisPresentation.Create(telemetry);
        DecisionSearchStateText.Text = telemetry.State switch
        {
            DecisionAnalysisState.Searching => "探索中",
            DecisionAnalysisState.Completed when presentation.HasRecommendation => "候補あり",
            DecisionAnalysisState.Completed => "探索完了",
            DecisionAnalysisState.Unavailable => "条件未確定",
            DecisionAnalysisState.Failed => "探索エラー",
            _ => "待機",
        };
        DecisionMoveText.Text = presentation.MoveText;
        DecisionTerminalText.Text = presentation.TerminalText;
        DecisionTotalPiecesHeadingText.Text = presentation.IsRerooted
            ? "残り使用ミノ数"
            : "総使用ミノ数";
        DecisionTotalPiecesText.Text = presentation.TotalPiecesText;
        DecisionQualityText.Text = presentation.QualityText;
        DecisionCompletenessText.Text = presentation.CompletenessText;
        DecisionCountsText.Text = presentation.CountsText;
        DecisionCandidatesItems.ItemsSource = presentation.Candidates;
        DecisionDetailText.Text = AppendDecisionDetail(
            presentation.DetailText,
            spinDiagnostic);
        return presentation;
    }

    private static string AppendDecisionDetail(string searchDetail, string? spinDiagnostic) =>
        string.IsNullOrWhiteSpace(spinDiagnostic)
            ? searchDetail
            : $"{searchDetail}{Environment.NewLine}{Environment.NewLine}{spinDiagnostic}";

    private void RenderDecisionPrimary(DecisionAnalysisPresentation decision)
    {
        var candidate = decision.Candidates[0];
        var parity = decision.SelectedPostParity;
        LeftHeadingText.Text = "LEFT / 最善発火後";
        RightHeadingText.Text = "RIGHT / 最善発火後";
        AxisHeadingText.Text = "BEST TARGET AXIS / 基準列";
        ReferenceHeadingText.Text = "BEST TARGET REFERENCE / 基準段";
        StateLabelText.Text = "最善発火後 state";
        TransitionSummaryText.Text = $"{decision.MoveText} · {candidate.Terminal} · {decision.CompletenessText}";
        TransitionClearText.Text = candidate.Terminal;
        TransitionClassText.Text = candidate.EventClass;
        TransitionResultText.Text = candidate.PostState;
        TransitionFrameText.Text = candidate.TotalPieces;
        TransitionCandidateText.Text = $"TOP表示 {decision.Candidates.Count}";
        TransitionCandidateText.ToolTip = decision.CountsText;
        ConfidenceText.Text = _snapshot is null ? "—" : $"{_snapshot.Confidence:P1}";
        StatusText.Text = "PARITY BEST";

        if (parity is null)
        {
            LeftTypeText.Text = "—";
            RightTypeText.Text = "—";
            LeftRoleText.Text = "品質のみ確定";
            RightRoleText.Text = decision.QualityText;
            AxisText.Text = "—";
            ReferenceRowText.Text = "—";
            StateNameText.Text = "—";
            return;
        }

        LeftTypeText.Text = parity.Left.Type.Symbol();
        RightTypeText.Text = parity.Right.Type.Symbol();
        LeftRoleText.Text = parity.Left.HasEvenWidth ? "偶数列側" : "奇数列側";
        RightRoleText.Text = parity.Right.HasEvenWidth ? "偶数列側" : "奇数列側";
        AxisText.Text = parity.AxisColumnNumber.ToString();
        ReferenceRowText.Text = (parity.ReferenceRow + 1).ToString();
        StateNameText.Text = parity.StateName;
    }

    private void RenderTerrainTransition(TerrainTransitionPresentation transition)
    {
        LeftHeadingText.Text = transition.IsSpinConfirmed
            ? "LEFT / T発火後"
            : "LEFT / 候補盤面";
        RightHeadingText.Text = transition.IsSpinConfirmed
            ? "RIGHT / T発火後"
            : "RIGHT / 候補盤面";
        AxisHeadingText.Text = "EVENT AXIS / 基準列";
        ReferenceHeadingText.Text = "EVENT REFERENCE / 基準段";
        StateLabelText.Text = "発火後 偶→奇 state";
        AxisText.Text = transition.AxisText;
        ReferenceRowText.Text = transition.ReferenceRowText;
        TransitionSummaryText.Text = transition.SummaryText;
        TransitionClearText.Text = transition.ClearLabel;
        TransitionClassText.Text = transition.EventClassLabel;
        TransitionResultText.Text = transition.ResultLabel;
        TransitionFrameText.Text = transition.FrameLabel;
        TransitionCandidateText.Text = transition.CandidateLabel;
        ConfidenceText.Text = _snapshot is null ? "—" : $"{_snapshot.Confidence:P1}";
        StatusText.Text = transition.StatusLabel;

        if (transition.ConfirmedParity is not { } parity)
        {
            LeftTypeText.Text = "—";
            RightTypeText.Text = "—";
            LeftRoleText.Text = "候補合意なし";
            RightRoleText.Text = transition.ResultLabel;
            StateNameText.Text = "—";
            return;
        }

        LeftTypeText.Text = parity.Left.Type.Symbol();
        RightTypeText.Text = parity.Right.Type.Symbol();
        LeftRoleText.Text = parity.Left.HasEvenWidth ? "偶数列側" : "奇数列側";
        RightRoleText.Text = parity.Right.HasEvenWidth ? "偶数列側" : "奇数列側";
        StateNameText.Text = parity.StateName;
    }

    private void BoardCell_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (sender is not Border { Tag: CellCoordinate coordinate })
        {
            return;
        }

        var current = _board[coordinate.X, coordinate.Y];
        var paintKind = PaintPieceCombo.SelectedItem is CellKind selected
            ? selected
            : CellKind.Garbage;
        _board = _board.WithCell(
            coordinate.X,
            coordinate.Y,
            current == CellKind.Empty ? paintKind : CellKind.Empty);
        AnalyzeEditedBoard();
        e.Handled = true;
    }

    private void ScenarioCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (ScenarioCombo.SelectedIndex >= 0)
        {
            SelectScenario(ScenarioCombo.SelectedIndex);
        }
    }

    private void ResetButton_Click(object sender, RoutedEventArgs e) => SelectScenario(_scenarioIndex);

    private void ClearButton_Click(object sender, RoutedEventArgs e)
    {
        _board = _board.Clear();
        AnalyzeEditedBoard();
    }

    private async void LiveButton_Click(object sender, RoutedEventArgs e)
    {
        if (_liveHost is not null)
        {
            await StopLiveAsync();
            return;
        }

        if (!_liveUseConfirmed)
        {
            var answer = MessageBox.Show(
                "この実時間機能は、許可されたソロ／リプレイ研究用途だけで使用してください。\n" +
                "TETR.IOの現行ルールでは、対戦中に利益を与える補助ツールは禁止されています。\n\n" +
                "許可用途でのみ接続しますか？",
                "使用範囲の確認",
                MessageBoxButton.OKCancel,
                MessageBoxImage.Warning);
            if (answer != MessageBoxResult.OK)
            {
                return;
            }

            _liveUseConfirmed = true;
        }

        var currentProcessId = unchecked((uint)Environment.ProcessId);
        var target = WindowCatalog.FindVisible("TETR.IO")
            .FirstOrDefault(candidate => candidate.ProcessId != currentProcessId);
        if (target is null)
        {
            MessageBox.Show(
                "表示中のTETR.IOウィンドウを検出できませんでした。TETR.IOを開いてから再試行してください。",
                "TETR.IO未検出",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
            AddEvent("CAPTURE TETR.IO window not found");
            return;
        }

        LiveButton.IsEnabled = false;
        StatusText.Text = "初期化中";
        AddEvent($"CAPTURE target={target.Title} ({target.ClientWidth}x{target.ClientHeight})");

        RealtimeAnalysisHost? startingHost = null;
        ForegroundWindowKeyboardInputSource? startingInputSource = null;
        CancellationTokenSource? startingCancellation = null;
        LatestDecisionAnalysisCoordinator? startingDecisionCoordinator = null;
        try
        {
            var skinPath = Path.Combine(AppContext.BaseDirectory, "assets", "skins", "mino_skin.png");
            if (!File.Exists(skinPath))
            {
                throw new FileNotFoundException("スキン画像が出力先にありません。", skinPath);
            }

            var classifier = await Task.Run(() =>
            {
                var profile = SkinProfileLoader.Load(skinPath);
                var colorClassifier = new ColorPieceClassifier(profile);
                colorClassifier.WarmPixelLookup();
                return colorClassifier;
            });

            var state = new TetrioVisionSessionState();
            if (_manualBoardRegion is not null) state.SetManualBoardRegion(_manualBoardRegion);
            var nextRecognizer = new TetrioNextQueueRecognizer(classifier, state);
            var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
            var calibrationCapture = new BoardCalibrationCapture(boardRecognizer);
            calibrationCapture.SizeChanged += CalibrationFrameSizeChanged;
            var source = new GdiWindowFrameSource(
                target.Handle,
                targetFramesPerSecond: 60,
                captureObserver: calibrationCapture);
            var host = startingHost = new RealtimeAnalysisHost(
                source,
                nextRecognizer,
                boardRecognizer,
                new AnalysisReducer());
            var cancellation = startingCancellation = new CancellationTokenSource();
            var keyBindings = _bindings.Select(binding => new GameKeyBinding(
                binding.Key,
                KeyInterop.VirtualKeyFromKey(binding.Value)));
            var inputSource = startingInputSource = await ForegroundWindowKeyboardInputSource.StartAsync(
                target,
                keyBindings,
                cancellation.Token);
            var decisionCoordinator = startingDecisionCoordinator =
                new LatestDecisionAnalysisCoordinator();

            host.Updated += LiveHost_Updated;
            decisionCoordinator.Updated += DecisionCoordinator_Updated;
            _boardTracker = new DeterministicBoardTracker();
            _pieceFlowHistory = new CausalPieceFlowHistory();
            _lastCommittedBoardAtTicks = long.MinValue;
            _parityAnalyzer = new CheckerboardParityAnalyzer();
            _historyReseedPending = true;
            _boardCommitGate = new AuthoritativeBoardCommitGate();
            _visionSessionState = state;
            _liveVisionSessionId = state.GetSessionId();
            _liveResetAtTicks = long.MinValue;
            _liveBoardConfidence = 0;
            _liveNextConfidence = 0;
            _liveNextQueue = Array.Empty<CellKind>();
            _board = new BoardSnapshot();
            _decisionCoordinator = decisionCoordinator;
            var initialTimestamp = Stopwatch.GetTimestamp();
            _snapshot = new AnalysisSnapshot(
                null,
                _liveNextQueue,
                0,
                SyncState.Unsynced,
                null,
                initialTimestamp)
            {
                CurrentDecisionAnalysis = decisionCoordinator.Invalidate(
                    _maxTotalPieces,
                    0,
                    initialTimestamp,
                    "CURRENTと確定盤面を待機中"),
            };
            RenderAll();
            _liveCancellation = cancellation;
            _liveHost = host;
            _calibrationCapture = calibrationCapture;
            RefreshCalibrationDisplay();
            _liveInputSource = inputSource;
            var inputTask = ConsumeLiveInputsAsync(inputSource, cancellation.Token);
            _liveInputTask = inputTask;
            var runTask = host.RunAsync(cancellation.Token);
            _liveTask = ObserveLiveTaskAsync(
                host,
                inputSource,
                decisionCoordinator,
                cancellation,
                runTask,
                inputTask);

            _demoTimer.Stop();
            _isAutoDemoRunning = false;
            AutoDemoButton.Content = "▶ 自動デモ";
            LiveButton.Content = "■ 実時間停止";
            LiveButton.IsEnabled = true;
            ScenarioCombo.IsEnabled = false;
            BoardPipelineText.Text = "GDI 60 Hz / latest";
            NextPipelineText.Text = "Skin OKLab + LUT";
            InputPipelineText.Text = "対象限定 / FIFO";
            ScenarioNameText.Text = "実時間キャプチャ";
            ScenarioDescriptionText.Text = target.Title;
            StatusText.Text = "自動検出中";
            AddEvent("VISION  color LUT warmed; no artificial delay");
            ShowOverlay(activate: false, target);
            WindowState = WindowState.Minimized;
        }
        catch (Exception exception)
        {
            DiagnosticLog.Error("live-start-failed", exception);
            if (_liveHost is not null)
            {
                _liveCancellation?.Cancel();
            }
            else
            {
                startingCancellation?.Cancel();
                if (startingInputSource is not null)
                {
                    await startingInputSource.DisposeAsync();
                }

                if (startingHost is not null)
                {
                    await startingHost.DisposeAsync();
                }

                if (startingDecisionCoordinator is not null)
                {
                    startingDecisionCoordinator.Updated -= DecisionCoordinator_Updated;
                    await startingDecisionCoordinator.DisposeAsync();
                    if (ReferenceEquals(_decisionCoordinator, startingDecisionCoordinator))
                    {
                        _decisionCoordinator = null;
                    }
                }

                startingCancellation?.Dispose();
            }

            LiveButton.IsEnabled = true;
            StatusText.Text = "接続失敗";
            AddEvent($"ERROR   {exception.Message}");
            MessageBox.Show(
                exception.Message,
                "実時間接続に失敗しました",
                MessageBoxButton.OK,
                MessageBoxImage.Error);
        }
    }

    private void LiveHost_Updated(object? sender, RealtimeAnalysisUpdate update)
    {
        // Do not wait for the dispatcher or for board-history reconstruction.
        // The host publishes NEXT before it starts expensive board recognition.
        if (ReferenceEquals(sender, _liveHost) && update.Next is { } observedNext &&
            update.SourceTimestampTicks >= Interlocked.Read(ref _liveResetAtTicks) &&
            (observedNext.SessionId == 0 || observedNext.SessionId == Interlocked.Read(ref _liveVisionSessionId)))
            _decisionCoordinator?.ObserveNext(observedNext);
        _ = Dispatcher.BeginInvoke(
            DispatcherPriority.Normal,
            () =>
            {
                if (!ReferenceEquals(sender, _liveHost) ||
                    _boardTracker is null ||
                    _parityAnalyzer is null ||
                    _boardCommitGate is null ||
                    update.SourceTimestampTicks < _liveResetAtTicks ||
                    (update.Next is { SessionId: > 0 } nextSession &&
                     nextSession.SessionId != _liveVisionSessionId) ||
                    (update.Board is { SessionId: > 0 } boardSession &&
                     boardSession.SessionId != _liveVisionSessionId))
                {
                    return;
                }

                if (update.Next is { } next && ApplyLiveNextObservation(next))
                {
                    if (StatusText.Text == "新ゲーム初期化中" &&
                        !(_visionSessionState?.IsRestartBootstrapPending(
                            _liveVisionSessionId) ?? false))
                    {
                        StatusText.Text = "追跡中";
                        ScenarioDescriptionText.Text = "Retry / 空盤面・NEXT確定";
                    }

                    var queue = string.Concat(next.Pieces.Select(piece => piece.ToString()));
                    AddEvent($"NEXT    {queue}  confidence={next.Confidence:P1}");
                }

                if (update.Board is not { } board)
                {
                    return;
                }

                DiagnosticLog.Info(DescribeBoardObservation(board));
                if (board.Evidence == BoardEvidenceKind.HistoryLost)
                {
                    EnterHistoryRecovery(board);
                    return;
                }

                _liveBoardConfidence = board.Confidence;
                var allowRecovery = !_boardTracker.Snapshot.HasAuthoritativeBoard;
                var commit = _boardCommitGate.Observe(board, allowRecovery);
                if (commit.Outcome == BoardCommitOutcome.HistoryLost)
                {
                    EnterHistoryRecovery(board);
                    var reseed = _boardCommitGate.Observe(
                        CreateHistoryReseedObservation(board),
                        allowRecovery: false);
                    PublishCommittedBoard(reseed);
                    BoardPipelineText.Text = "履歴欠落 / 最新盤面再取得";
                    AddEvent(
                        $"HISTORY commit-gate lineage gap at V{board.BoardRevision}; " +
                        "latest legal board re-seeded");
                    return;
                }

                if (commit.IsCommitted)
                {
                    var latestCommit = PublishCommittedChain(commit);
                    BoardPipelineText.Text = latestCommit.Outcome == BoardCommitOutcome.InitialSeed
                        ? $"初期確定 {board.Confidence:P0}"
                        : latestCommit.Generation > 0
                            ? $"確定 G{latestCommit.Generation} {board.Confidence:P0}"
                            : $"画像確定 V{_boardCommitGate.CommittedVisualRevision} {board.Confidence:P0}";
                }
                else
                {
                    BoardPipelineText.Text = commit.Outcome switch
                    {
                        BoardCommitOutcome.AwaitingPostLockPixels => "描画確定待ち",
                        BoardCommitOutcome.RejectedOutOfOrder => "旧フレーム破棄",
                        BoardCommitOutcome.BufferedForOrdering => "履歴接続待ち",
                        BoardCommitOutcome.NoChange => "確定済み",
                        _ => "合法配置待ち",
                    };
                }

                AddEvent(
                    $"BOARD   {board.SourceId.Split(':')[^1]}  {commit.Outcome}  " +
                    $"S{board.SessionId} Q{board.QueueEpoch} " +
                    $"V{board.ParentBoardRevision}->{board.BoardRevision}x{board.PlacementCount} " +
                    $"P{_boardCommitGate.PendingCount}/B{_boardCommitGate.BufferedObservationCount}  " +
                    $"latency={update.CaptureToPublishLatency.TotalMilliseconds:F1}ms");
            });
    }

    private static BoardObservation CreateHistoryReseedObservation(
        BoardObservation observation) =>
        observation with
        {
            ClearedRowsBeforeCollapse = Array.Empty<int>(),
            Evidence = BoardEvidenceKind.InitialConsensus,
            ParentBoardRevision = 0,
            PlacementCount = 0,
            GarbageRowsAdded = 0,
            PlacementCandidates = Array.Empty<BoardPlacementCandidate>(),
        };

    private bool ApplyLiveNextObservation(NextObservation observation)
    {
        if (_boardTracker is null) return false;
        var beforeFlow = _pieceFlowHistory?.Snapshot;
        if (_pieceFlowHistory is { } history)
        {
            if (!history.ObserveNext(observation)) return false;
            PublishKnownCurrentHint();
            if (observation.TimestampTicks < history.Snapshot.LastNextAtTicks)
            {
                // Late evidence may refine the replay, but cannot roll the
                // visible NEXT strip back to an older capture.
                ScheduleDecisionAnalysis();
                RenderAll();
                return false;
            }
        }
        var update = _boardTracker.ApplyNext(observation);
        if (update.Kind == TrackingEventKind.Ignored && _pieceFlowHistory is null)
        {
            // The tracker rejected an older frame/session. Do not let that same
            // frame roll back the UI queue or the recovery lineage comparison.
            DiagnosticLog.Info($"NEXT ignored timestamp={observation.TimestampTicks} reason={update.Detail}");
            return false;
        }
        _liveNextConfidence = observation.Confidence;
        _lastAcceptedNextForDecisionTicks = observation.TimestampTicks;
        var afterFlow = _pieceFlowHistory?.Snapshot;
        var unchangedRefresh = beforeFlow is not null && afterFlow is not null &&
            _liveNextQueue.SequenceEqual(observation.Pieces) &&
            beforeFlow.Current == afterFlow.Current && beforeFlow.Held == afterFlow.Held &&
            beforeFlow.HoldUnknown == afterFlow.HoldUnknown && beforeFlow.HoldAvailable == afterFlow.HoldAvailable &&
            beforeFlow.AwaitingNext == afterFlow.AwaitingNext && beforeFlow.LastLockAtTicks == afterFlow.LastLockAtTicks &&
            beforeFlow.Next.SequenceEqual(afterFlow.Next);
        if (unchangedRefresh) return false; // Refresh knowledge without repainting/logging/re-submitting at 20 Hz.
        _liveNextQueue = observation.Pieces.ToArray();
        NextConfidenceText.Text = $"{observation.Confidence:P1}";
        RefreshNextDisplay(update);
        return true;
    }

    private void EnterHistoryRecovery(BoardObservation observation)
    {
        if (_boardCommitGate is null ||
            _boardTracker is null ||
            _parityAnalyzer is null)
        {
            return;
        }

        var hiddenRowsWereLost = observation.SourceId.EndsWith(
            ":history-lost-hidden-rows",
            StringComparison.Ordinal);
        var identityChanged = observation.SourceId.EndsWith(
            ":layout-changed-history-lost",
            StringComparison.Ordinal);
        var retryBootstrapFailed = observation.SourceId.EndsWith(
            ":retry-readiness-history-lost",
            StringComparison.Ordinal);
        if (identityChanged || retryBootstrapFailed)
        {
            _pieceFlowHistory?.Reset(observation.TimestampTicks, knownEmptyHold: false, _liveVisionSessionId);
            PublishKnownCurrentHint();
        }
        var trackerBeforeRecovery = _boardTracker.Snapshot;
        var queueLineageMatches = trackerBeforeRecovery.HasMatchingNextLineage(_liveNextQueue);
        var hasProvenBoardOnlyGap =
            trackerBeforeRecovery.RecoveryProvenance ==
            TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift;
        var hasIndependentPieceFlow =
            trackerBeforeRecovery.CurrentPieceKind is not null &&
            trackerBeforeRecovery.CurrentPieceIsDeterministic &&
            trackerBeforeRecovery.NextQueue.Count > 0;
        var preservePieceFlow =
            !hiddenRowsWereLost &&
            !identityChanged &&
            !retryBootstrapFailed &&
            queueLineageMatches &&
            (hasProvenBoardOnlyGap || hasIndependentPieceFlow);

        // A generic HistoryLost observation deliberately carries the previous
        // accepted board while the raw recovery candidate is still unproven.
        // Comparing those old cells to the deterministic board would therefore
        // be a self-comparison, not continuity evidence. Preserve piece flow
        // whenever CURRENT/NEXT are independently known from the input/NEXT
        // state machine. Moving active-piece pixels are not a piece-flow source.

        var recoveryWasAlreadyPending = _historyReseedPending;
        _boardCommitGate.Reset();
        _historyReseedPending = true;
        _historyReseedResetsPieceFlow =
            (recoveryWasAlreadyPending && _historyReseedResetsPieceFlow) ||
            !preservePieceFlow;
        _liveBoardConfidence = 0;
        _board = observation.Board;
        _ = _boardTracker.BeginBoardRecovery(
            observation.TimestampTicks,
            resetPieceFlow: !preservePieceFlow);
        _snapshot = WithLiveAnalysisContext(new AnalysisSnapshot(
            null,
            _liveNextQueue,
            CombinedLiveConfidence(),
            SyncState.Recovering,
            _boardTracker.Snapshot.LastInput,
            observation.TimestampTicks));
        InvalidateDecisionAnalysis(
            observation.SourceId.EndsWith(":history-lost-hidden-rows", StringComparison.Ordinal)
                ? "非表示行の履歴を証明できません。Retryが必要です"
                : "盤面履歴を再取得中",
            observation.TimestampTicks);
        if (hiddenRowsWereLost)
        {
            BoardPipelineText.Text = "上端へ押し出し / Retry必要";
            ScenarioDescriptionText.Text =
                "可視20段外の盤面を証明できません（Retryで再開）";
            StatusText.Text = "Retry待ち";
            AddEvent(
                $"HISTORY hidden rows lost at V{observation.BoardRevision}; Retry required");
        }
        else
        {
            BoardPipelineText.Text = "履歴欠落 / 盤面再取得中";
            ScenarioDescriptionText.Text = "配置履歴を再取得中（判定保留）";
            StatusText.Text = "再同期中";
            AddEvent(
                $"HISTORY lost at V{observation.BoardRevision}; visual rebootstrap started");
        }
        RenderAll();
        if (hiddenRowsWereLost)
        {
            // RenderAnalysis maps every Recovering snapshot to the ordinary
            // automatic-recovery label. Hidden rows are intentionally latched,
            // so restore the actionable terminal status after that generic render.
            StatusText.Text = "Retry待ち";
        }
    }
    private void RefreshNextDisplay(TrackingUpdate update)
    {
        var confidence = CombinedLiveConfidence();
        _snapshot = _snapshot is null
            ? new AnalysisSnapshot(
                null,
                _liveNextQueue,
                confidence,
                SyncState.Unsynced,
                update.Snapshot.LastInput,
                update.Snapshot.TimestampTicks)
            : _snapshot with
            {
                NextQueue = _liveNextQueue,
                Confidence = confidence,
                TimestampTicks = Math.Max(_snapshot.TimestampTicks, update.Snapshot.TimestampTicks),
            };
        ScheduleDecisionAnalysis();
        RenderAll();
    }

    private void PublishKnownCurrentHint()
    {
        if (_pieceFlowHistory?.Snapshot is { } flow)
            _visionSessionState?.PublishKnownCurrent(flow.Current, flow.TimestampTicks, _liveVisionSessionId);
    }

    private void PublishCommittedBoard(BoardCommitResult commit)
    {
        if (!commit.IsCommitted ||
            commit.Board is null ||
            _boardTracker is null ||
            _parityAnalyzer is null ||
            _boardCommitGate is null)
        {
            return;
        }

        var trackerTimestamp = Math.Max(
            _boardCommitGate.CommittedAtTicks,
            _boardTracker.Snapshot.TimestampTicks);
        // A NoChange raw frame may refresh the gate's observation clock, but
        // must never acknowledge a new lock against the previous board.
        _lastCommittedBoardAtTicks = commit.VisualTimestampTicks;
        var isHistoryReseed = _historyReseedPending &&
                              commit.Outcome == BoardCommitOutcome.InitialSeed;
        // BeginBoardRecovery already invalidated unsafe flow at the boundary.
        // Fresh NEXT/input evidence acquired while waiting must not be erased
        // again by a latched reset request when the board finally commits.
        var currentFlow = _boardTracker.Snapshot;
        var resetPieceFlow = isHistoryReseed && _historyReseedResetsPieceFlow &&
            !(currentFlow.CurrentPieceIsDeterministic &&
              currentFlow.HasMatchingNextLineage(_liveNextQueue));
        _historyReseedPending = false;
        _historyReseedResetsPieceFlow = true;
        var boardUpdate = _boardTracker.SeedBoard(
            commit.Board,
            trackerTimestamp,
            isHistoryReseed
                ? new BoardResyncOptions(
                    PreserveActivePiece: !resetPieceFlow,
                    ResetPieceFlow: resetPieceFlow)
                : null);
        if (resetPieceFlow && _liveNextQueue.Count > 0)
        {
            boardUpdate = _boardTracker.ApplyNext(new NextObservation(
                _liveNextQueue,
                CombinedLiveConfidence(),
                trackerTimestamp,
                "history-resync",
                SessionId: _liveVisionSessionId));
        }

        var parityEvaluation = _parityAnalyzer.Evaluate(commit.Board);
        var placementAnalysis = _committedTerrainTransitionAnalyzer.AnalyzeDetailed(
            commit,
            _snapshot?.BoardAxisColumn ?? _snapshot?.Parity?.AxisColumn);
        var analyzedTerrainTransition = placementAnalysis.TerrainTransition;
        var committedTerrainTransition = analyzedTerrainTransition;
        var currentSpinRecognition = placementAnalysis.SpinRecognition;
        var retainedLastTSpin = false;
        if (committedTerrainTransition is null &&
            ShouldRetainLastTSpin(commit))
        {
            committedTerrainTransition =
                _snapshot?.CommittedTerrainTransition;
            currentSpinRecognition =
                _snapshot?.CurrentSpinRecognition ?? currentSpinRecognition;
            retainedLastTSpin = committedTerrainTransition is not null;
        }

        if (commit.LockedPiece == CellKind.T ||
            commit.PlacementTransitions.Any(static transition =>
                transition.Piece == CellKind.T) ||
            analyzedTerrainTransition is not null)
        {
            DiagnosticLog.Info(DescribeTSpinCommit(
                commit,
                analyzedTerrainTransition,
                placementAnalysis.SpinRecognition,
                retainedLastTSpin));
        }

        _board = commit.Board;
        _snapshot = WithLiveAnalysisContext(new AnalysisSnapshot(
            parityEvaluation.Parity,
            _liveNextQueue,
            CombinedLiveConfidence(),
            SyncState.Tracking,
            boardUpdate.Snapshot.LastInput,
            trackerTimestamp)
        {
            CommittedTerrainTransition = committedTerrainTransition,
            CurrentSpinRecognition = currentSpinRecognition,
        }, parityEvaluation);
        _lastDecisionLockBoundary = CreateDecisionLockBoundary(commit);
        ScheduleDecisionAnalysis();
        var boundaryLabel = commit.Generation > 0
            ? $"G{commit.Generation}"
            : $"V{_boardCommitGate.CommittedVisualRevision}";
        ScenarioDescriptionText.Text = parityEvaluation.ReferenceRow is { } referenceRow
            ? $"確定盤面 {boundaryLabel} / 基準段 {referenceRow + 1}"
            : $"確定盤面 {boundaryLabel} / 基準段なし";
        StatusText.Text = parityEvaluation.Parity is not null
            ? "盤面確定"
            : "盤面確定 / 基準段なし";
        RenderAll();
    }

    private BoardCommitResult PublishCommittedChain(BoardCommitResult first)
    {
        var current = first;
        while (true)
        {
            PublishCommittedBoard(current);
            if (_boardCommitGate?.TryCommitBuffered() is not { IsCommitted: true } next)
            {
                return current;
            }

            current = next;
        }
    }

    private void MarkLockPending(PendingBoardCommit pending, InputSignal signal)
    {
        var retainedTerrainTransition = pending.LockedPiece == CellKind.T
            ? null
            : _snapshot?.CommittedTerrainTransition;
        var retainedSpinRecognition = pending.LockedPiece == CellKind.T
            ? null
            : _snapshot?.CurrentSpinRecognition;
        _snapshot = WithLiveAnalysisContext(new AnalysisSnapshot(
            null,
            _liveNextQueue,
            CombinedLiveConfidence(),
            SyncState.Recovering,
            signal,
            signal.TimestampTicks)
        {
            CommittedTerrainTransition = retainedTerrainTransition,
            CurrentSpinRecognition = retainedSpinRecognition,
        });
        InvalidateDecisionAnalysis("配置後の盤面確定待ち", signal.TimestampTicks, preserveForReroot: true);
        if (pending.LockedPiece == CellKind.T)
        {
            DiagnosticLog.Info(
                $"TSPIN pending=G{pending.Generation} " +
                $"rotation={pending.SpinEvidence?.LastSuccessfulActionWasRotation.ToString() ?? "missing"} " +
                $"kick={pending.SpinEvidence?.KickIndex?.ToString() ?? "missing"}");
        }
        ScenarioDescriptionText.Text = $"固定世代 G{pending.Generation} / 画像確定待ち";
        BoardPipelineText.Text = $"G{pending.Generation} 確定待ち";
        RenderAll();
    }

    private static bool ShouldRetainLastTSpin(BoardCommitResult commit) =>
        commit.Outcome != BoardCommitOutcome.InitialSeed &&
        commit.Outcome != BoardCommitOutcome.HistoryLost &&
        commit.LockedPiece != CellKind.T &&
        !commit.PlacementTransitions.Any(static transition =>
            transition.Piece == CellKind.T);

    private static string DescribeTSpinCommit(
        BoardCommitResult commit,
        TerrainTransitionTelemetry? analyzed,
        TSpinRecognitionTelemetry recognition,
        bool retainedLast) =>
        SpinRecognitionDiagnosticPresentation.CreateCommitLog(
            commit,
            analyzed,
            recognition,
            retainedLast);

    private static (string Stage, string Reasons) DescribeLegacyTSpinDiagnostic(
        BoardCommitResult commit,
        TerrainTransitionTelemetry? analyzed)
    {
        if (analyzed is not null)
        {
            return ("TerrainTransitionEvaluated", "None");
        }

        if (commit.PlacementTransitions.Count == 0)
        {
            return ("LockBoundaryObserved", "NoPlacementProvenance");
        }

        if (commit.PlacementTransitions.Any(static placement =>
                placement.Piece != CellKind.T))
        {
            return ("PlacementReconstructed", "MixedCandidateKinds");
        }

        if (commit.PlacementTransitions.Any(static placement =>
                placement.SpinEvidence?.LastSuccessfulActionWasRotation != true))
        {
            return ("PoseResolved", "MissingRotationEvidence");
        }

        if (commit.PlacementTransitions.Any(static placement =>
                placement.SpinEvidence?.FinalRotationQuarterTurns is null))
        {
            return ("RotationEvidenceReconciled", "PoseEvidenceMismatch");
        }

        return ("SpinRuleEvaluated", "MixedCandidateSpinStatus");
    }

    private void ResetLiveAnalysis(InputSignal signal, long resetSessionId)
    {
        _liveResetAtTicks = signal.TimestampTicks;
        if (_visionSessionState is not null)
        {
            _liveVisionSessionId = resetSessionId > 0
                ? resetSessionId
                : _visionSessionState.ResetForRetry(signal.TimestampTicks);
        }

        _boardTracker?.ResetForRetry(signal);
        _pieceFlowHistory?.Reset(signal.TimestampTicks, knownEmptyHold: true, _liveVisionSessionId);
        PublishKnownCurrentHint();
        _lastCommittedBoardAtTicks = signal.TimestampTicks;
        _boardCommitGate?.Reset();
        _historyReseedPending = false;
        _historyReseedResetsPieceFlow = true;
        _liveBoardConfidence = 1;
        _liveNextConfidence = 0;
        _liveNextQueue = Array.Empty<CellKind>();
        _board = new BoardSnapshot();

        if (_boardCommitGate is not null &&
            _boardTracker is not null &&
            _parityAnalyzer is not null)
        {
            var seed = _boardCommitGate.Observe(
                new BoardObservation(
                    _board,
                    1.0,
                    signal.TimestampTicks,
                    "retry-known-empty",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    QueueEpoch: 0,
                    ParentBoardRevision: 0,
                    BoardRevision: 1,
                    SessionId: _liveVisionSessionId,
                    PlacementCount: 0),
                allowRecovery: false);
            PublishCommittedBoard(seed);
        }
        else
        {
            _snapshot = new AnalysisSnapshot(
                null,
                _liveNextQueue,
                0,
                SyncState.Unsynced,
                signal,
                signal.TimestampTicks);
        }

        BoardPipelineText.Text = "Retry / 空盤面確定";
        ScenarioDescriptionText.Text = "Retry / 描画完了待ち";
        StatusText.Text = "新ゲーム初期化中";
        AddEvent($"RESET   S{_liveVisionSessionId} empty V1 committed");
        RenderAll();
    }
    private double CombinedLiveConfidence() =>
        _liveBoardConfidence > 0 && _liveNextConfidence > 0
            ? Math.Min(_liveBoardConfidence, _liveNextConfidence)
            : Math.Max(_liveBoardConfidence, _liveNextConfidence);

    private AnalysisSnapshot WithLiveAnalysisContext(
        AnalysisSnapshot snapshot,
        ParityEvaluation? knownEvaluation = null)
    {
        var committedBoard = _boardCommitGate?.CommittedBoard;
        var evaluation = committedBoard is not null && _parityAnalyzer is not null
            ? knownEvaluation ?? _parityAnalyzer.Evaluate(committedBoard)
            : null;

        return snapshot with
        {
            BoardAxisColumn = evaluation?.AxisColumn,
            BoardReferenceRow = evaluation?.ReferenceRow,
        };
    }

    private void ScheduleDecisionAnalysis()
    {
        if (_decisionCoordinator is not { } coordinator ||
            _snapshot is null ||
            _boardTracker is null ||
            _boardCommitGate?.CommittedBoard is not { } committedBoard)
        {
            return;
        }

        var tracker = _boardTracker.Snapshot;
        var flow = _pieceFlowHistory?.Snapshot;
        if (_boardCommitGate.PendingCount > 0 ||
            _historyReseedPending ||
            (flow is not null ? flow.LastLockAtTicks > _lastCommittedBoardAtTicks :
                _snapshot.SyncState == SyncState.Recovering ||
                !tracker.HasAuthoritativeBoard || tracker.SyncState == TrackerSyncState.Recovering))
        {
            InvalidateDecisionAnalysis("確定した盤面履歴を待機中", tracker.TimestampTicks,
                preserveForReroot: !_historyReseedPending);
            return;
        }

        var request = CreateDecisionAnalysisRequest(committedBoard, tracker);
        var pending = coordinator.Submit(request);
        _snapshot = _snapshot with { CurrentDecisionAnalysis = pending };
        DiagnosticLog.Info(
            $"DECISION queued context={pending.ContextId} revision={tracker.Revision} " +
            $"current={request.CurrentPiece?.ToString() ?? "unknown"} " +
            $"hold={request.HoldKnowledge} next={string.Concat(request.NextQueue)} " +
            $"max={_maxTotalPieces} flowHypotheses={flow?.HypothesisCount.ToString() ?? "legacy"}");
    }

    private DecisionAnalysisRequest CreateDecisionAnalysisRequest(BoardSnapshot committedBoard, BoardTrackerSnapshot tracker)
    {
        var flow = _pieceFlowHistory?.Snapshot;
        var executionOptions = BuildDecisionSearchOptions();
        var held = flow is null ? tracker.HeldPiece : flow.Held;
        var holdUnknown = flow?.HoldUnknown ?? tracker.HoldContainsUnknownPiece;
        var holdKnowledge = holdUnknown
            ? DecisionHoldKnowledge.Unknown
            : held is null
                ? DecisionHoldKnowledge.KnownEmpty
                : DecisionHoldKnowledge.KnownPiece;
        return new DecisionAnalysisRequest(
            committedBoard,
            flow is null ? tracker.CurrentPieceKind : flow.Current,
            flow?.Next ?? tracker.NextQueue,
            holdKnowledge,
            ResolveDecisionHeldPiece(holdKnowledge, held),
            flow?.HoldAvailable ?? tracker.HoldAvailable,
            _maxTotalPieces,
            Math.Max(0, _boardCommitGate?.CommittedVisualRevision ?? 0),
            Math.Max(tracker.TimestampTicks, flow?.LastNextAtTicks ?? long.MinValue),
            _snapshot?.CurrentSpinRecognition?.Candidates.Count ?? 0,
            knownEventAxisColumn: _snapshot?.AxisColumn,
            timeLimit: executionOptions.Slice.TimeQuantum,
            structuralBudget: DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget with
            {
                MaxVisitedStates =
                    executionOptions.Slice.StructuralStateQuantum,
                MaxResults =
                    executionOptions.Slice.StructuralResultQuantum,
            },
            sourceNextTimestampTicks: _lastAcceptedNextForDecisionTicks,
            persistentSearchOptions: executionOptions,
            authoritativeLock: _lastDecisionLockBoundary,
            sourceSessionId: _liveVisionSessionId);
    }

    private static AuthoritativeSearchLock? CreateDecisionLockBoundary(BoardCommitResult commit)
    {
        if (!commit.IsCommitted || commit.Board is null || commit.Outcome is not
            (BoardCommitOutcome.ConfirmedPrediction or BoardCommitOutcome.AcceptedLegalRecovery) ||
            commit.PlacementCount != 1 || commit.GarbageRowsAdded != 0 || commit.ClearedRowsBeforeCollapse.Count != 0)
            return null;
        var transitions = commit.PlacementTransitions.Count > 0 ? commit.PlacementTransitions :
            commit.PlacementTransition is { } only ? new[] { only } : [];
        if (transitions.Count == 0) return null;
        var first = transitions[0];
        if (first.BeforeBoard.Width != SearchBitboard.Width || first.BeforeBoard.Height != SearchBitboard.Height ||
            first.AfterBoard.Width != SearchBitboard.Width || first.AfterBoard.Height != SearchBitboard.Height)
            return null; // An absent hidden band is never padded into reroot evidence.
        var cells = SearchBitboard.Empty;
        foreach (var cell in first.PlacedCells)
        {
            if ((uint)cell.X >= SearchBitboard.Width || (uint)cell.Y >= SearchBitboard.Height) return null;
            cells = cells.WithCell(cell.X, cell.Y);
        }
        if (cells.OccupiedCount != 4) return null;
        var before = SearchBoard.FromBoardSnapshot(first.BeforeBoard);
        var after = SearchBoard.FromBoardSnapshot(first.AfterBoard);
        if (commit.Board.Width != SearchBitboard.Width || commit.Board.Height != SearchBitboard.Height ||
            after != SearchBoard.FromBoardSnapshot(commit.Board) || transitions.Any(transition =>
            transition.Piece != first.Piece || transition.ClearedRows.Count != 0 ||
            transition.BeforeBoard.Width != SearchBitboard.Width || transition.BeforeBoard.Height != SearchBitboard.Height ||
            transition.AfterBoard.Width != SearchBitboard.Width || transition.AfterBoard.Height != SearchBitboard.Height ||
            SearchBoard.FromBoardSnapshot(transition.BeforeBoard) != before ||
            SearchBoard.FromBoardSnapshot(transition.AfterBoard) != after ||
            !transition.PlacedCells.ToHashSet().SetEquals(first.PlacedCells))) return null;
        var pose = first.PoseEvidence;
        if (transitions.Any(transition => transition.PoseEvidence is not { } other || pose is null ||
            other.Rotation != pose.Rotation || other.OriginX != pose.OriginX || other.OriginY != pose.OriginY)) pose = null;
        return new AuthoritativeSearchLock(before, after, first.Piece, cells, HoldAction: null, pose,
            commit.SessionId, commit.ParentBoardRevision, commit.BoardRevision, commit.Generation,
            commit.VisualTimestampTicks);
    }

    private static CellKind? ResolveDecisionHeldPiece(
        DecisionHoldKnowledge holdKnowledge,
        CellKind? heldPiece) =>
        holdKnowledge == DecisionHoldKnowledge.KnownPiece
            ? heldPiece
            : null;

    private void InvalidateDecisionAnalysis(string reason, long timestampTicks, bool preserveForReroot = false)
    {
        if (_decisionCoordinator is not { } coordinator || _snapshot is null)
        {
            return;
        }

        var revision = Math.Max(0, _boardCommitGate?.CommittedVisualRevision ?? 0);
        var unavailable = coordinator.Invalidate(
            _maxTotalPieces,
            revision,
            timestampTicks,
            reason,
            preserveForReroot);
        _snapshot = _snapshot with { CurrentDecisionAnalysis = unavailable };
    }

    private void DecisionCoordinator_Updated(
        object? sender,
        DecisionAnalysisTelemetry telemetry)
    {
        lock (_decisionDispatchGate)
        {
            if (!ReferenceEquals(sender, _decisionCoordinator))
            {
                return;
            }

            if (_pendingDecisionPublication is { } pending &&
                pending.ContextId > telemetry.ContextId)
            {
                return;
            }

            _pendingDecisionPublicationSender = sender;
            _pendingDecisionPublication = telemetry;
            if (_decisionDispatchScheduled)
            {
                return;
            }

            _decisionDispatchScheduled = true;
        }

        _ = Dispatcher.BeginInvoke(
            DispatcherPriority.Background,
            DrainDecisionPublication);
    }

    private void DrainDecisionPublication()
    {
        object? sender;
        DecisionAnalysisTelemetry? telemetry;
        lock (_decisionDispatchGate)
        {
            sender = _pendingDecisionPublicationSender;
            telemetry = _pendingDecisionPublication;
            _pendingDecisionPublicationSender = null;
            _pendingDecisionPublication = null;
            _decisionDispatchScheduled = false;
        }

        if (telemetry is null ||
            !ReferenceEquals(sender, _decisionCoordinator) ||
            telemetry.ContextId != _decisionCoordinator?.LatestContextId ||
            _snapshot?.CurrentDecisionAnalysis?.ContextId != telemetry.ContextId)
        {
            return;
        }

        _snapshot = _snapshot with { CurrentDecisionAnalysis = telemetry };
        var result = telemetry.Result;
        DiagnosticLog.Info(
            $"DECISION published context={telemetry.ContextId} " +
            $"state={telemetry.State} completion={result?.Completeness.ToString() ?? "none"} " +
            $"same={result?.SameCurrentTSpinCount.ToString() ?? "-"} " +
            $"first={result?.DistinctFirstMoveCount.ToString() ?? "-"} " +
            $"paths={result?.TotalTerminalPathCount.ToString() ?? "-"} " +
            $"elapsed={telemetry.Elapsed.TotalMilliseconds:F1}ms");
        if (result is not null)
        {
            for (var index = 0; index < result.TopCandidates.Count; index++)
            {
                var path = result.TopCandidates[index].BestPath;
                DiagnosticLog.Info($"DECISION candidate context={telemetry.ContextId} rank={index + 1} " +
                    $"clear={path.Rank.LineClearCount} mini={path.Rank.IsMini} pieces={path.Rank.TotalPieceCount} " +
                    $"quality={path.Rank.Quality} certainty={path.Parity.Certainty} hole={path.Rank.PostSpinHoleCount} " +
                    $"frameBasis={path.Parity.FrameResolution.Status} frame={path.Parity.FrameResolution.Frame?.ToString() ?? "none"} " +
                    $"transition={path.Parity.Transition.ScopeStatus} diagnostic={path.Parity.Diagnostic ?? "none"}");
            }
        }
        RenderAll();
    }

    private void ClearPendingDecisionPublication()
    {
        lock (_decisionDispatchGate)
        {
            _pendingDecisionPublicationSender = null;
            _pendingDecisionPublication = null;
            _decisionDispatchScheduled = false;
        }
    }

    private void MaxTotalPiecesCombo_SelectionChanged(
        object sender,
        SelectionChangedEventArgs e)
    {
        _ = sender;
        _ = e;
        if (MaxTotalPiecesCombo.SelectedItem is not int selected ||
            selected is < 1 or > 7 ||
            selected == _maxTotalPieces)
        {
            return;
        }

        _maxTotalPieces = selected;
        if (_decisionCoordinator is not null)
        {
            ScheduleDecisionAnalysis();
            RenderAll();
        }
    }

    private void SearchProfileCombo_SelectionChanged(
        object sender,
        SelectionChangedEventArgs e)
    {
        _ = sender;
        _ = e;
        if (_updatingSearchSettings ||
            SearchProfileCombo.SelectedItem is not SearchExecutionProfile profile ||
            profile == _searchExecutionProfile)
            return;
        ApplySearchProfile(profile, restartSearch: true);
    }

    private void SearchFeatures_Changed(
        object sender,
        RoutedEventArgs e)
    {
        _ = sender;
        _ = e;
        if (_updatingSearchSettings ||
            ConstructionPolicyCombo.SelectedItem is not ConstructionPolicy policy)
            return;
        _searchConstructionPolicy = policy;
        _enableSearchMitm = EnableMitmCheckBox.IsChecked == true;
        _enablePatternDatabase =
            EnablePatternDatabaseCheckBox.IsChecked == true;
        _enableHeuristicPortfolio =
            EnableHeuristicPortfolioCheckBox.IsChecked == true;
        RefreshEffectiveSearchSettingsText();
        RestartDecisionSearchForSettings();
    }

    private void ApplySearchProfile(
        SearchExecutionProfile profile,
        bool restartSearch)
    {
        var defaults = PersistentSearchOptions.ForProfile(profile);
        _updatingSearchSettings = true;
        try
        {
            _searchExecutionProfile = profile;
            _searchConstructionPolicy = defaults.ConstructionPolicy;
            _enableSearchMitm = defaults.EnableMitm;
            _enablePatternDatabase = defaults.EnablePatternDatabase;
            _enableHeuristicPortfolio =
                defaults.EnableHeuristicPortfolio;
            SearchProfileCombo.SelectedItem = profile;
            ConstructionPolicyCombo.SelectedItem =
                _searchConstructionPolicy;
            EnableMitmCheckBox.IsChecked = _enableSearchMitm;
            EnablePatternDatabaseCheckBox.IsChecked =
                _enablePatternDatabase;
            EnableHeuristicPortfolioCheckBox.IsChecked =
                _enableHeuristicPortfolio;
            RefreshEffectiveSearchSettingsText();
        }
        finally
        {
            _updatingSearchSettings = false;
        }
        if (restartSearch) RestartDecisionSearchForSettings();
    }

    private PersistentSearchOptions BuildDecisionSearchOptions() =>
        (PersistentSearchOptions.ForProfile(_searchExecutionProfile) with
        {
            ConstructionPolicy = _searchConstructionPolicy,
            EnableMitm = _enableSearchMitm,
            EnablePatternDatabase = _enablePatternDatabase,
            EnableHeuristicPortfolio = _enableHeuristicPortfolio,
        }).Validate();

    private void RefreshEffectiveSearchSettingsText()
    {
        var options = BuildDecisionSearchOptions();
        EffectiveSearchSettingsText.Text =
            $"{options.Profile} / {options.ConstructionPolicy} / " +
            $"MITM {(options.EnableMitm ? "ON" : "OFF")} / " +
            $"DB {(options.EnablePatternDatabase ? "ON" : "OFF")} / " +
            $"Heuristic {(options.EnableHeuristicPortfolio ? "ON" : "OFF")}";
        EffectiveSearchSettingsText.ToolTip =
            $"slice {options.Slice.TimeQuantum.TotalMilliseconds:F0}ms · " +
            $"states {options.Slice.StructuralStateQuantum:N0} · " +
            $"results {options.Slice.StructuralResultQuantum:N0} · " +
            $"ordered {options.Slice.OrderedVerificationQuantum:N0}";
    }

    private void RestartDecisionSearchForSettings()
    {
        if (_decisionCoordinator is null) return;
        ScheduleDecisionAnalysis();
        RenderAll();
    }

    private async Task StopLiveAsync()
    {
        var cancellation = _liveCancellation;
        var task = _liveTask;
        cancellation?.Cancel();
        if (task is not null)
        {
            await task;
        }
    }

    private async Task ConsumeLiveInputsAsync(
        ForegroundWindowKeyboardInputSource inputSource,
        CancellationToken cancellationToken)
    {
        try
        {
            await foreach (var signal in inputSource.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                var isRetry = signal.Action == GameAction.Retry &&
                              signal.Transition == KeyTransition.Down;
                var retrySessionId = isRetry
                    ? _visionSessionState?.ResetForRetry(signal.TimestampTicks) ?? 0
                    : 0;
                var inputAccepted = !isRetry &&
                    (_visionSessionState?.ObserveInput(signal) ?? true);

                _ = Dispatcher.BeginInvoke(
                    DispatcherPriority.Normal,
                    () =>
                    {
                        if (!ReferenceEquals(_liveInputSource, inputSource) ||
                            signal.TimestampTicks < _liveResetAtTicks ||
                            _boardTracker is null ||
                            _boardCommitGate is null)
                        {
                            return;
                        }

                        if (isRetry)
                        {
                            ResetLiveAnalysis(signal, retrySessionId);
                        }
                        else if (inputAccepted)
                        {
                            _pieceFlowHistory?.ObserveInput(signal);
                            PublishKnownCurrentHint();
                            var trackingUpdate = _boardTracker.ApplyInput(signal);
                            if (signal.Action == GameAction.Hold &&
                                signal.Transition == KeyTransition.Down)
                            {
                                ScheduleDecisionAnalysis();
                                RenderAll();
                            }
                            if (signal.Action == GameAction.HardDrop &&
                                signal.Transition == KeyTransition.Down &&
                                _boardCommitGate.BeginLock(signal, trackingUpdate) is { } pending)
                            {
                                var bufferedCommit = _boardCommitGate.TryCommitBuffered();
                                if (bufferedCommit is { IsCommitted: true })
                                {
                                    var latestCommit = PublishCommittedChain(bufferedCommit);
                                    BoardPipelineText.Text = $"確定 G{latestCommit.Generation}";
                                }
                                else
                                {
                                    MarkLockPending(pending, signal);
                                }
                            }
                            else if (signal.Action == GameAction.HardDrop && signal.Transition == KeyTransition.Down)
                            {
                                // A delayed input may acknowledge an already
                                // committed visual lock. Replay changed flow,
                                // not the board, and refresh that decision too.
                                ScheduleDecisionAnalysis();
                                RenderAll();
                            }
                        }
                        else if (signal.Transition == KeyTransition.Down)
                        {
                            AddEvent($"INPUT   {signal.Action} ignored during Retry bootstrap");
                        }

                        InputPipelineText.Text = inputAccepted || isRetry
                            ? $"{signal.Action} {signal.Transition}"
                            : $"{signal.Action} 初期化中のため無視";
                        if (signal.Transition == KeyTransition.Down &&
                            (inputAccepted || isRetry))
                        {
                            AddEvent($"INPUT   {signal.Action} down");
                        }
                    });
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
    }
    private async Task ObserveLiveTaskAsync(
        RealtimeAnalysisHost host,
        ForegroundWindowKeyboardInputSource inputSource,
        LatestDecisionAnalysisCoordinator decisionCoordinator,
        CancellationTokenSource cancellation,
        Task runTask,
        Task inputTask)
    {
        Exception? failure = null;
        var completionSource = "unknown";
        try
        {
            var completed = await Task.WhenAny(runTask, inputTask).ConfigureAwait(false);
            completionSource = ReferenceEquals(completed, inputTask)
                ? "keyboard-input"
                : "capture-recognition";
            if (ReferenceEquals(completed, inputTask) && !cancellation.IsCancellationRequested)
            {
                await inputTask.ConfigureAwait(false);
                throw new InvalidOperationException("対象限定キーボード入力が予期せず終了しました。");
            }

            await runTask.ConfigureAwait(false);
            if (!cancellation.IsCancellationRequested)
            {
                throw new InvalidOperationException(
                    "画面キャプチャまたは認識処理が予期せず終了しました。");
            }
        }
        catch (Exception exception)
        {
            failure = exception;
            DiagnosticLog.Error(
                $"live-pipeline-failed component={completionSource}",
                exception);
        }
        finally
        {
            cancellation.Cancel();
            host.Updated -= LiveHost_Updated;
            decisionCoordinator.Updated -= DecisionCoordinator_Updated;
            ClearPendingDecisionPublication();
            try
            {
                await inputTask.ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
            {
            }
            catch (Exception exception)
            {
                failure ??= exception;
                DiagnosticLog.Error("live-input-stop-failed", exception);
            }

            try
            {
                await inputSource.DisposeAsync().ConfigureAwait(false);
            }
            catch (Exception exception)
            {
                failure ??= exception;
                DiagnosticLog.Error("live-input-dispose-failed", exception);
            }

            try
            {
                await host.DisposeAsync().ConfigureAwait(false);
            }
            catch (Exception exception)
            {
                failure ??= exception;
                DiagnosticLog.Error("live-host-dispose-failed", exception);
            }

            try
            {
                await decisionCoordinator.DisposeAsync().ConfigureAwait(false);
            }
            catch (Exception exception)
            {
                failure ??= exception;
                DiagnosticLog.Error("decision-search-dispose-failed", exception);
            }

            cancellation.Dispose();
        }

        if (Dispatcher.HasShutdownStarted)
        {
            return;
        }

        await Dispatcher.InvokeAsync(() =>
        {
            if (!ReferenceEquals(_liveHost, host))
            {
                return;
            }

            _liveCancellation = null;
            _liveHost = null;
            _liveInputSource = null;
            _liveTask = null;
            _liveInputTask = null;
            if (ReferenceEquals(_decisionCoordinator, decisionCoordinator))
            {
                _decisionCoordinator = null;
            }
            _boardTracker = null;
            _pieceFlowHistory = null;
            _lastCommittedBoardAtTicks = long.MinValue;
            _parityAnalyzer = null;
            _historyReseedPending = false;
            _historyReseedResetsPieceFlow = true;
            _boardCommitGate = null;
            _visionSessionState = null;
            _calibrationCapture?.CancelPending();
            _calibrationCapture = null;
            RefreshCalibrationDisplay();
            _liveVisionSessionId = 0;
            _liveResetAtTicks = long.MinValue;
            _liveBoardConfidence = 0;
            _liveNextConfidence = 0;
            _liveNextQueue = Array.Empty<CellKind>();
            _snapshot = CreateSuspendedSnapshot(
                _snapshot,
                Stopwatch.GetTimestamp());
            RenderAll();
            LiveButton.Content = "● 実時間接続";
            LiveButton.IsEnabled = true;
            ScenarioCombo.IsEnabled = true;
            BoardPipelineText.Text = failure is null ? "停止" : "エラー";
            InputPipelineText.Text = "未接続";
            StatusText.Text = failure is null ? "停止中" : "接続エラー";
            AddEvent(failure is null ? "CAPTURE stopped" : $"ERROR   {failure.Message}");
            if (WindowState == WindowState.Minimized)
            {
                WindowState = WindowState.Normal;
                Activate();
            }
        });
    }

    private static AnalysisSnapshot CreateSuspendedSnapshot(
        AnalysisSnapshot? previous,
        long timestampTicks) =>
        new(
            null,
            Array.Empty<CellKind>(),
            0,
            SyncState.Suspended,
            previous?.LastInput,
            Math.Max(previous?.TimestampTicks ?? long.MinValue, timestampTicks))
        {
            CommittedTerrainTransition = null,
            CurrentSpinRecognition = null,
            CurrentDecisionAnalysis = null,
        };

    private void AutoDemoButton_Click(object sender, RoutedEventArgs e)
    {
        _isAutoDemoRunning = !_isAutoDemoRunning;
        if (_isAutoDemoRunning)
        {
            _demoTimer.Start();
            AutoDemoButton.Content = "■ デモ停止";
            AddEvent("DEMO    automatic scenario cycle started");
        }
        else
        {
            _demoTimer.Stop();
            AutoDemoButton.Content = "▶ 自動デモ";
            AddEvent("DEMO    stopped");
        }
    }

    private void OverlayButton_Click(object sender, RoutedEventArgs e) => ShowOverlay(activate: true);

    private void ShowOverlay(bool activate, WindowTarget? target = null)
    {
        if (_overlay is { IsVisible: true })
        {
            if (target is not null)
            {
                _ = _overlay.PlaceOutsideTarget(target);
            }

            if (activate)
            {
                _overlay.Activate();
            }

            return;
        }

        _overlay = new OverlayWindow();
        if (target is not null)
        {
            // Avoid one contaminated capture frame while the native physical-
            // pixel placement is calculated after HWND creation.
            _overlay.PrepareForTargetPlacement();
        }

        _overlay.Closed += (_, _) => _overlay = null;
        _overlay.Show();
        var placementSucceeded = target is null || _overlay.PlaceOutsideTarget(target);
        if (activate)
        {
            _overlay.Activate();
        }

        if (_snapshot is not null)
        {
            _overlay.Present(_snapshot);
        }

        AddEvent(_overlay.IsCaptureAllowed
            ? placementSucceeded
                ? "OVERLAY shown outside target / OBS capture enabled"
                : "OVERLAY shown off target / placement API failed"
            : $"OVERLAY shown / capture affinity error ({_overlay.CaptureAffinityErrorCode})");
    }

    private void BindingTextBox_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (sender is not TextBox { Tag: string actionName } textBox ||
            !Enum.TryParse<GameAction>(actionName, out var action))
        {
            return;
        }

        var key = e.Key == Key.System ? e.SystemKey : e.Key;
        if (key is Key.Tab or Key.Escape)
        {
            return;
        }

        SetBinding(action, key);
        Keyboard.ClearFocus();
        e.Handled = true;
    }

    private void SetBinding(GameAction action, Key key)
    {
        var previous = _bindings[action];
        var conflict = _bindings.Where(pair => pair.Key != action && pair.Value == key).ToArray();
        foreach (var pair in conflict)
        {
            _bindings[pair.Key] = previous;
            AddEvent($"BIND    {pair.Key} = {KeyLabel(previous)} (swap)");
        }
        _bindings[action] = key;
        RefreshBindingLabels();
        if (previous != key && _liveInputSource is not null)
        {
            _pieceFlowHistory?.Reset(Stopwatch.GetTimestamp(), knownEmptyHold: false, _liveVisionSessionId);
            PublishKnownCurrentHint();
        }
        try
        {
            _liveInputSource?.UpdateBindings(_bindings.Select(binding => new GameKeyBinding(
                binding.Key, KeyInterop.VirtualKeyFromKey(binding.Value))));
        }
        catch (ObjectDisposedException)
        {
            // Capture was concurrently stopped; its next start uses this map.
        }
        AddEvent($"BIND    {action} = {KeyLabel(key)}");
    }

    private void RefreshBindingLabels()
    {
        foreach (var field in KeyBindingsGrid.Children.OfType<TextBox>())
            if (field.Tag is string name && Enum.TryParse<GameAction>(name, out var action))
                field.Text = KeyLabel(_bindings[action]);
    }

    private void Window_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (Keyboard.FocusedElement is TextBox)
        {
            return;
        }

        var key = e.Key == Key.System ? e.SystemKey : e.Key;
        var match = _bindings.FirstOrDefault(pair => pair.Value == key);
        if (!_bindings.ContainsKey(match.Key) || match.Value != key)
        {
            return;
        }

        var signal = new InputSignal(match.Key, KeyTransition.Down, Stopwatch.GetTimestamp());
        _snapshot = _reducer.Reduce(new InputObserved(signal));
        AddEvent($"INPUT   {match.Key}  down");
        RenderAnalysis();
        e.Handled = true;
    }

    private void AddEvent(string message)
    {
        DiagnosticLog.Info(message);
        _eventLines.Enqueue($"{DateTime.Now:HH:mm:ss}  {message}");
        while (_eventLines.Count > 7)
        {
            _eventLines.Dequeue();
        }

        EventLogText.Text = string.Join(Environment.NewLine, _eventLines.Reverse());
    }

    private static string DescribeBoardObservation(BoardObservation observation)
    {
        var board = observation.Board;
        var rows = new StringBuilder(board.Width * Math.Min(board.Height, VisibleRows));
        var occupied = 0;
        var topVisibleRow = Math.Min(board.Height, VisibleRows) - 1;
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

    private static string KeyLabel(Key key) => key switch
    {
        Key.Space => "Space",
        Key.Left => "Left",
        Key.Right => "Right",
        Key.Down => "Down",
        Key.Up => "Up",
        _ => key.ToString(),
    };

    private static Color Lighten(Color color, double amount)
    {
        byte Blend(byte channel) => (byte)Math.Clamp(channel + ((255 - channel) * amount), 0, 255);
        return Color.FromRgb(Blend(color.R), Blend(color.G), Blend(color.B));
    }

    private static Color Mix(Color background, Color foreground, double foregroundWeight)
    {
        foregroundWeight = Math.Clamp(foregroundWeight, 0, 1);
        byte Channel(byte back, byte front) => (byte)Math.Clamp(
            (back * (1 - foregroundWeight)) + (front * foregroundWeight),
            0,
            255);
        return Color.FromRgb(
            Channel(background.R, foreground.R),
            Channel(background.G, foreground.G),
            Channel(background.B, foreground.B));
    }

    private sealed record CellCoordinate(int X, int Y);
}
