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
using TetrioParity.Desktop.Live;
using TetrioParity.Engine;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Input.Windows;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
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
    private readonly DispatcherTimer _demoTimer;
    private readonly Dictionary<GameAction, Key> _bindings = new();
    private readonly Queue<string> _eventLines = new();
    private readonly LiveAnalysisController _liveController;
    private readonly LiveAnalysisRuntime _liveRuntime = new();

    private OverlayWindow? _overlay;
    private int _scenarioIndex;
    private bool _isAutoDemoRunning;
    private RealtimeAnalysisHost? _liveHost => _liveRuntime.LiveHost;
    private ForegroundWindowKeyboardInputSource? _liveInputSource => _liveRuntime.LiveInputSource as ForegroundWindowKeyboardInputSource;
    private Task? _liveViewTask;
    private long _liveViewSessionId;
    private bool _viewClosed;
    private bool _liveUseConfirmed;
    private readonly object _decisionDispatchGate = new();
    private object? _pendingDecisionPublicationSender;
    private DecisionAnalysisTelemetry? _pendingDecisionPublication;
    private bool _decisionDispatchScheduled;
    private int _maxTotalPieces = 7;
    private int _minimumLineClearCount = 0;
    private SearchExecutionProfile _searchExecutionProfile =
        SearchExecutionProfile.ReviewUnlimited;
    private ConstructionPolicy _searchConstructionPolicy =
        ConstructionPolicy.ExactOneParking;
    private bool _enableSearchMitm;
    private bool _enablePatternDatabase;
    private string? _patternDatabasePath;
    private bool _enableHeuristicPortfolio;
    private bool _updatingSearchSettings;

    public MainWindow()
    {
        InitializeComponent();

        _liveController = new LiveAnalysisController(
            () => new(_liveRuntime.LiveHost, _liveRuntime.LiveInputSource, _liveRuntime.DecisionCoordinator, _liveRuntime.VisionSessionState,
                Interlocked.Read(ref _liveRuntime.LiveVisionSessionId), Interlocked.Read(ref _liveRuntime.LiveResetAtTicks),
                !_viewClosed && _liveRuntime.BoardTracker is not null && _liveRuntime.BoardCommitGate is not null && _liveRuntime.ParityAnalyzer is not null),
            action => { if (!_viewClosed && !Dispatcher.HasShutdownStarted) _ = Dispatcher.BeginInvoke(DispatcherPriority.Normal, action); },
            _liveRuntime, () => new(_maxTotalPieces, BuildDecisionSearchOptions(), _minimumLineClearCount),
            async action =>
            {
                if (_viewClosed || Dispatcher.HasShutdownStarted) action();
                else
                {
                    try { await Dispatcher.InvokeAsync(action); }
                    catch (OperationCanceledException) when (_viewClosed || Dispatcher.HasShutdownStarted) { action(); }
                }
            });
        _liveController.ViewChanged += ApplyLiveView;
        _liveController.Logged += AddEvent;

        _demoTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(2.2) };
        _demoTimer.Tick += (_, _) => SelectScenario((_scenarioIndex + 1) % _scenarios.Count);

        ScenarioCombo.ItemsSource = _scenarios.Select(scenario => scenario.Name);
        PaintPieceCombo.ItemsSource = Enum.GetValues<CellKind>().Where(kind => kind != CellKind.Empty);
        PaintPieceCombo.SelectedItem = CellKind.Garbage;
        MaxTotalPiecesCombo.ItemsSource = Enumerable.Range(1, 7);
        MaxTotalPiecesCombo.SelectedItem = _maxTotalPieces;
        MinLineClearCombo.ItemsSource = Enumerable.Range(0, 4);
        MinLineClearCombo.SelectedItem = _minimumLineClearCount;
        SearchProfileCombo.ItemsSource =
            Enum.GetValues<SearchExecutionProfile>();
        ConstructionPolicyCombo.ItemsSource =
            Enum.GetValues<ConstructionPolicy>();
        ApplySearchProfile(
            SearchExecutionProfile.ReviewUnlimited,
            restartSearch: false);

        SeedBindings();
        BuildColumnHeaders();
        BuildBoardCells();
        ScenarioCombo.SelectedIndex = 0;
    }

    protected override void OnClosed(EventArgs e)
    {
        _demoTimer.Stop();
        _viewClosed = true;
        _liveController.ViewChanged -= ApplyLiveView;
        _liveController.Logged -= AddEvent;
        _ = _liveController.CloseAsync(DecisionCoordinator_Updated, ClearPendingDecisionPublication);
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
        _liveRuntime.Board = scenario.Board;

        var now = Stopwatch.GetTimestamp();
        _liveRuntime.Snapshot = _reducer.Reduce(new BoardObserved(
            new BoardObservation(_liveRuntime.Board, scenario.BoardConfidence, now, "mock-board-v1")));
        _liveRuntime.Snapshot = _reducer.Reduce(new NextObserved(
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
        _liveRuntime.Snapshot = _reducer.Reduce(new BoardObserved(
            new BoardObservation(_liveRuntime.Board, 1.0, now, "interactive-board")));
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
            _liveRuntime.Snapshot?.CommittedTerrainTransition?.CanonicalFrame?.AxisColumn ??
            _liveRuntime.Snapshot?.AxisColumn ??
            -1;
        var selectedMoves = _liveRuntime.Snapshot?.CurrentDecisionAnalysis is { } decision
            ? DecisionAnalysisPresentation.Create(decision).SelectedFirstMoves
            : Array.Empty<FirstMoveKey>();
        var selectedCells = new Dictionary<(int X, int Y), CellKind>();
        foreach (var move in selectedMoves)
        {
            foreach (var point in TetrominoGeometry.GetAbsoluteCells(
                         move.Piece,
                         move.Rotation,
                         move.OriginX,
                         move.OriginY))
            {
                selectedCells.TryAdd((point.X, point.Y), move.Piece);
            }
        }

        foreach (var child in BoardGrid.Children)
        {
            if (child is not Border cell || cell.Tag is not CellCoordinate coordinate)
            {
                continue;
            }

            var kind = _liveRuntime.Board[coordinate.X, coordinate.Y];
            var isAxis = coordinate.X == axisColumn;
            var hasSuggested = selectedCells.TryGetValue(
                (coordinate.X, coordinate.Y), out var suggestedPiece);
            var isSuggested = kind == CellKind.Empty && hasSuggested;
            var baseColor = PieceColors[kind];

            if (kind == CellKind.Empty)
            {
                baseColor = isAxis
                    ? Color.FromRgb(15, 47, 43)
                    : ((coordinate.X + coordinate.Y) % 2 == 0
                        ? Color.FromRgb(11, 14, 21)
                        : Color.FromRgb(14, 17, 25));
            }

            if (isSuggested)
            {
                baseColor = Mix(baseColor, PieceColors[suggestedPiece], 0.58);
            }

            cell.Background = new SolidColorBrush(baseColor);
            cell.BorderBrush = new SolidColorBrush(isSuggested
                ? Lighten(PieceColors[suggestedPiece], 0.25)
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

    private void RenderNextQueue() => RenderPieceFlow();

    private void RenderAnalysis()
    {
        SpinEventStatusText.Text =
            SpinRecognitionDiagnosticPresentation.CreateEventStatus(_liveRuntime.Snapshot);
        var decision = RenderDecisionGuide();
        if (decision?.HasRecommendation == true)
        {
            RenderDecisionPrimary(decision);
            _overlay?.Present(_liveRuntime.Snapshot!);
            return;
        }

        if (_liveRuntime.Snapshot is not null &&
            _liveRuntime.Snapshot.CurrentDecisionAnalysis is null &&
            TerrainTransitionPresentation.Create(_liveRuntime.Snapshot) is { } transition)
        {
            RenderTerrainTransition(transition);
            _overlay?.Present(_liveRuntime.Snapshot);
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
        if (_liveRuntime.Snapshot?.Parity is not { } parity)
        {
            var referenceUnavailable =
                _liveRuntime.Snapshot?.SyncState is SyncState.Mock or SyncState.Tracking &&
                _liveRuntime.Snapshot?.AxisColumn is not null &&
                _liveRuntime.Snapshot.ReferenceRow is null;
            LeftTypeText.Text = "—";
            RightTypeText.Text = "—";
            LeftRoleText.Text = referenceUnavailable ? "基準段なし" : "確定待ち";
            RightRoleText.Text = referenceUnavailable ? "基準段なし" : "確定待ち";
            AxisText.Text = _liveRuntime.Snapshot?.AxisColumnNumber?.ToString() ?? "—";
            ReferenceRowText.Text = _liveRuntime.Snapshot?.ReferenceRowNumber?.ToString() ?? "—";
            StateNameText.Text = "—";
            ConfidenceText.Text = _liveRuntime.Snapshot is null ? "—" : $"{_liveRuntime.Snapshot.Confidence:P1}";
            StatusText.Text = decision?.CompletenessText ?? (referenceUnavailable
                ? "盤面確定 / 基準段なし"
                : _liveRuntime.Snapshot?.SyncState == SyncState.Recovering
                    ? "盤面確定待ち"
                    : "判定保留");
            if (_liveRuntime.Snapshot is not null)
            {
                _overlay?.Present(_liveRuntime.Snapshot);
            }

            return;
        }

        LeftTypeText.Text = parity.Left.Type.Symbol();
        RightTypeText.Text = parity.Right.Type.Symbol();
        LeftRoleText.Text = parity.Left.HasEvenWidth ? "偶数列側" : "奇数列側";
        RightRoleText.Text = parity.Right.HasEvenWidth ? "偶数列側" : "奇数列側";
        AxisText.Text = (_liveRuntime.Snapshot.AxisColumnNumber ?? parity.AxisColumnNumber).ToString();
        ReferenceRowText.Text = (_liveRuntime.Snapshot.ReferenceRowNumber ?? (parity.ReferenceRow + 1)).ToString();
        StateNameText.Text = parity.StateName;
        ConfidenceText.Text = $"{_liveRuntime.Snapshot.Confidence:P1}";
        StatusText.Text = decision?.CompletenessText ?? (_liveRuntime.Snapshot.SyncState switch
        {
            SyncState.Mock => "MOCK / 同期",
            SyncState.Tracking => "認識中",
            SyncState.Recovering => "再同期中",
            SyncState.Unsynced => "判定保留",
            SyncState.Suspended => "停止中",
            _ => "待機",
        });

        _overlay?.Present(_liveRuntime.Snapshot);
    }

    private DecisionAnalysisPresentation? RenderDecisionGuide()
    {
        var spinDiagnostic = SpinRecognitionDiagnosticPresentation.Create(_liveRuntime.Snapshot);
        if (_liveRuntime.Snapshot?.CurrentDecisionAnalysis is not { } telemetry)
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
        ConfidenceText.Text = _liveRuntime.Snapshot is null ? "—" : $"{_liveRuntime.Snapshot.Confidence:P1}";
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
        ConfidenceText.Text = _liveRuntime.Snapshot is null ? "—" : $"{_liveRuntime.Snapshot.Confidence:P1}";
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

        var current = _liveRuntime.Board[coordinate.X, coordinate.Y];
        var paintKind = PaintPieceCombo.SelectedItem is CellKind selected
            ? selected
            : CellKind.Garbage;
        _liveRuntime.Board = _liveRuntime.Board.WithCell(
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
        _liveRuntime.Board = _liveRuntime.Board.Clear();
        AnalyzeEditedBoard();
    }


    private async void LiveButton_Click(object sender, RoutedEventArgs e)
    {
        if (_liveController.IsActive || _liveHost is not null)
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
                "使用範囲の確認", MessageBoxButton.OKCancel, MessageBoxImage.Warning);
            if (answer != MessageBoxResult.OK) return;
            _liveUseConfirmed = true;
        }

        var currentProcessId = unchecked((uint)Environment.ProcessId);
        var target = WindowCatalog.FindVisible("TETR.IO")
            .FirstOrDefault(candidate => candidate.ProcessId != currentProcessId);
        if (target is null)
        {
            MessageBox.Show("表示中のTETR.IOウィンドウを検出できませんでした。TETR.IOを開いてから再試行してください。",
                "TETR.IO未検出", MessageBoxButton.OK, MessageBoxImage.Information);
            AddEvent("CAPTURE TETR.IO window not found");
            return;
        }

        LiveButton.IsEnabled = false;
        StatusText.Text = "初期化中";
        AddEvent($"CAPTURE target={target.Title} ({target.ClientWidth}x{target.ClientHeight})");
        var manualRegion = _manualBoardRegion;
        var keyBindings = _bindings.Select(binding => new GameKeyBinding(
            binding.Key, KeyInterop.VirtualKeyFromKey(binding.Value))).ToArray();
        BoardCalibrationCapture? startingPreview = null;
        try
        {
            // View-specific bitmap loading stays in this factory. Resource
            // acquisition order, rollback and disposal belong to the controller.
            var started = await _liveController.StartAsync(new(
                async cancellationToken =>
                {
                    var skinPath = Path.Combine(AppContext.BaseDirectory, "assets", "skins", "mino_skin.png");
                    if (!File.Exists(skinPath)) throw new FileNotFoundException("スキン画像が出力先にありません。", skinPath);
                    var classifier = await Task.Run(() =>
                    {
                        var profile = SkinProfileLoader.Load(skinPath);
                        var value = new ColorPieceClassifier(profile);
                        value.WarmPixelLookup();
                        return value;
                    }, cancellationToken);
                    cancellationToken.ThrowIfCancellationRequested();
                    var vision = new TetrioVisionSessionState();
                    if (manualRegion is not null) vision.SetManualBoardRegion(manualRegion);
                    var next = new TetrioNextQueueRecognizer(classifier, vision);
                    var hold = new TetrioHoldRecognizer(classifier.Profile, vision);
                    var board = new TetrioBoardRecognizer(classifier, vision);
                    startingPreview = new BoardCalibrationCapture(board);
                    startingPreview.SizeChanged += CalibrationFrameSizeChanged;
                    var source = new GdiWindowFrameSource(target.Handle, targetFramesPerSecond: 60,
                        captureObserver: startingPreview);
                    return new LiveSessionCapture(new RealtimeAnalysisHost(source, next, board, new AnalysisReducer(), hold), vision);
                },
                async cancellationToken => await ForegroundWindowKeyboardInputSource.StartAsync(target, keyBindings, cancellationToken),
                () => new LatestDecisionAnalysisCoordinator(), DecisionCoordinator_Updated, ClearPendingDecisionPublication));
            if (_viewClosed)
            {
                await _liveController.StopAsync();
                startingPreview?.CancelPending();
                if (startingPreview is not null) startingPreview.SizeChanged -= CalibrationFrameSizeChanged;
                return;
            }
            _liveViewSessionId = started.Id;
            _calibrationCapture = startingPreview;
            RefreshCalibrationDisplay();
            _liveViewTask = ObserveLiveTaskAsync(started);
            _demoTimer.Stop();
            _isAutoDemoRunning = false;
            AutoDemoButton.Content = "▶ 自動デモ";
            LiveButton.Content = "■ 実時間停止";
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
        catch (OperationCanceledException)
        {
            startingPreview?.CancelPending();
            if (startingPreview is not null) startingPreview.SizeChanged -= CalibrationFrameSizeChanged;
            if (!_viewClosed) StatusText.Text = "停止中";
        }
        catch (Exception exception)
        {
            await _liveController.StopAsync();
            startingPreview?.CancelPending();
            if (startingPreview is not null) startingPreview.SizeChanged -= CalibrationFrameSizeChanged;
            DiagnosticLog.Error("live-start-failed", exception);
            if (!_viewClosed)
            {
                StatusText.Text = "接続失敗";
                AddEvent($"ERROR   {exception.Message}");
                MessageBox.Show(exception.Message, "実時間接続に失敗しました", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }
        finally { if (!_viewClosed) LiveButton.IsEnabled = true; }
    }

    private void LiveHost_Updated(object? sender, RealtimeAnalysisUpdate update) =>
        _liveController.Observations.Observe(sender, update);
















    private static AuthoritativeSearchLock? CreateDecisionLockBoundary(BoardCommitResult commit) =>
        LiveDecisionSearchBridge.CreateLockBoundary(commit);

    private static CellKind? ResolveDecisionHeldPiece(
        DecisionHoldKnowledge holdKnowledge,
        CellKind? heldPiece) =>
        holdKnowledge == DecisionHoldKnowledge.KnownPiece
            ? heldPiece
            : null;


    private void DecisionCoordinator_Updated(
        object? sender,
        DecisionAnalysisTelemetry telemetry)
    {
        lock (_decisionDispatchGate)
        {
            if (!ReferenceEquals(sender, _liveRuntime.DecisionCoordinator))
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
            !ReferenceEquals(sender, _liveRuntime.DecisionCoordinator) ||
            telemetry.ContextId != _liveRuntime.DecisionCoordinator?.LatestContextId ||
            _liveRuntime.Snapshot?.CurrentDecisionAnalysis?.ContextId != telemetry.ContextId)
        {
            return;
        }

        _liveRuntime.Snapshot = _liveRuntime.Snapshot with { CurrentDecisionAnalysis = telemetry };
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
            DiagnosticLog.Info($"DECISION immediate context={telemetry.ContextId} complete={result.Immediate.IsComplete} " +
                result.Immediate.Describe());
            if (result.TwoPiece is { } two)
                DiagnosticLog.Info($"DECISION two-piece context={telemetry.ContextId} " +
                    $"plans={two.CompletedPlans}/{two.Plans} complete={two.IsComplete} setup={two.SetupLocks} " +
                    $"intermediate-clear={two.IntermediateClearPrunes} rotation={two.RotationEnded} " +
                    $"spin={two.SpinValid} clear={two.ClearValid} parity={two.ParityEvaluated} emitted={two.EmittedCandidates}");
            for (var index = 0; index < result.RecommendationCandidates.Count; index++)
            {
                var path = result.RecommendationCandidates[index].BestPath;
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
        if (_liveRuntime.DecisionCoordinator is not null)
        {
            _liveController.Search.ScheduleDecisionAnalysis();
            RenderAll();
        }
    }

    private void MinLineClearCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        _ = sender;
        _ = e;
        if (MinLineClearCombo.SelectedItem is not int selected || selected == _minimumLineClearCount)
            return;
        _minimumLineClearCount = selected;
        RestartDecisionSearchForSettings();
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
            PatternDatabasePath = _patternDatabasePath,
            EnableHeuristicPortfolio = _enableHeuristicPortfolio,
        }).Validate();

    private void RefreshEffectiveSearchSettingsText()
    {
        var options = BuildDecisionSearchOptions();
        EffectiveSearchSettingsText.Text =
            $"{options.Profile} / {options.ConstructionPolicy} / " +
            $"MITM {(options.EnableMitm ? "ON" : "OFF")} / " +
            $"DB {(options.EnablePatternDatabase ? "ON" : "OFF")} / " +
            $"Heuristic {(options.EnableHeuristicPortfolio ? "ON" : "OFF")}" +
            (options.HasUnlimitedCumulativeWork ? " / 累積CPU・探索量 無制限" : string.Empty);
        EffectiveSearchSettingsText.ToolTip =
            $"slice {options.Slice.TimeQuantum.TotalMilliseconds:F0}ms · " +
            $"states {options.Slice.StructuralStateQuantum:N0} · " +
            $"results {options.Slice.StructuralResultQuantum:N0} · " +
            $"ordered {options.Slice.OrderedVerificationQuantum:N0}" +
            (options.HasUnlimitedCumulativeWork
                ? $" · cumulative CPU/states/ordered unlimited · resident {options.MaxEstimatedResidentBytes / (1024 * 1024)} MiB cap remains"
                : string.Empty);
        PatternDatabaseSelectionText.Text = _patternDatabasePath is null
            ? "使用DB: 内蔵DB" : $"使用DB: {Path.GetFileName(_patternDatabasePath)}";
        PatternDatabaseSelectionText.ToolTip = _patternDatabasePath ?? "内蔵DB（TFDB検証済みパターンを含む）";
    }

    private void RestartDecisionSearchForSettings()
    {
        if (_liveRuntime.DecisionCoordinator is null) return;
        _liveController.Search.ScheduleDecisionAnalysis();
        RenderAll();
    }

    private async Task StopLiveAsync()
    {
        await _liveController.StopAsync();
        if (_liveViewTask is { } task) await task;
    }

    private async Task ObserveLiveTaskAsync(LiveStartedSession session)
    {
        var completion = await session.Completion.ConfigureAwait(false);
        var failure = completion.Failure;
        if (failure is not null) DiagnosticLog.Error($"live-pipeline-failed component={completion.Component}", failure);

        if (_viewClosed || Dispatcher.HasShutdownStarted)
        {
            return;
        }

        await Dispatcher.InvokeAsync(() =>
        {
            if (_viewClosed || _liveViewSessionId != session.Id)
            {
                return;
            }

            _liveViewTask = null;
            _calibrationCapture?.CancelPending();
            if (_calibrationCapture is not null) _calibrationCapture.SizeChanged -= CalibrationFrameSizeChanged;
            _calibrationCapture = null;
            RefreshCalibrationDisplay();
            // Domain state was cleared by the controller before view teardown.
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

        if (_liveRuntime.Snapshot is not null)
        {
            _overlay.Present(_liveRuntime.Snapshot);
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
            _liveController.Recovery.InputBindingsChanged(Stopwatch.GetTimestamp());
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
        _liveRuntime.Snapshot = _reducer.Reduce(new InputObserved(signal));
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
