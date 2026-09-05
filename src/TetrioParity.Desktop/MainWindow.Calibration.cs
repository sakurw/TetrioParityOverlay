using System.Diagnostics;
using System.Windows;
using System.Windows.Threading;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;

namespace TetrioParity.Desktop;

public partial class MainWindow
{
    private ManualBoardRegion? _manualBoardRegion;
    private BoardCalibrationCapture? _calibrationCapture;
    private bool _calibrationBusy;
    private bool _manualSizeInvalidated;

    private async void BoardCalibrationButton_Click(object sender, RoutedEventArgs e)
    {
        if (_calibrationCapture is not { } capture || _liveHost is null || _calibrationBusy) return;
        _calibrationBusy = true; RefreshCalibrationDisplay();
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(3));
            var image = await capture.RequestImageAsync(timeout.Token);
            if (!ReferenceEquals(capture, _calibrationCapture)) return;
            var layout = _visionSessionState?.GetLayout();
            var dialog = new BoardCalibrationWindow(image,
                layout?.MatchesFrame(image.PixelWidth, image.PixelHeight) == true ? layout.Board : null) { Owner = this };
            if (dialog.ShowDialog() != true || dialog.Selection is not { } selected) return;
            if (!ReferenceEquals(capture, _calibrationCapture)) return;
            if (capture.Size is not { } size || !selected.MatchesFrame(size.Width, size.Height))
            {
                MessageBox.Show(this, "指定中に対象サイズが変わりました。もう一度画像を取得してください。", "再指定が必要です");
                return;
            }
            ApplyBoardCalibration(selected, "盤面を手動指定 / 新しい画像履歴を取得中");
        }
        catch (OperationCanceledException)
        { MessageBox.Show(this, "画像を取得できませんでした。TETR.IOを表示して接続を確認してください。", "盤面指定"); }
        catch (Exception exception)
        { MessageBox.Show(this, exception.Message, "盤面指定エラー"); }
        finally { _calibrationBusy = false; RefreshCalibrationDisplay(); }
    }

    private void AutoBoardCalibrationButton_Click(object sender, RoutedEventArgs e) =>
        ApplyBoardCalibration(null, "自動検出へ復帰 / 最も左の盤面を取得中");

    private void CalibrationFrameSizeChanged(BoardCalibrationCapture sender, CaptureImageSize size)
    {
        if (Dispatcher.HasShutdownStarted) return;
        _ = Dispatcher.BeginInvoke(DispatcherPriority.Normal, () =>
        {
            if (!ReferenceEquals(sender, _calibrationCapture) || _manualBoardRegion is not { } region) return;
            var mismatch = !region.MatchesFrame(size.Width, size.Height);
            if (mismatch != _manualSizeInvalidated)
            {
                ApplyBoardCalibration(region, mismatch
                    ? "対象サイズが変わりました。盤面を再指定するか自動に戻してください"
                    : "指定時のサイズに復帰 / 盤面履歴を再取得中");
                _manualSizeInvalidated = mismatch;
            }
            RefreshCalibrationDisplay();
        });
    }

    private void ApplyBoardCalibration(ManualBoardRegion? region, string reason)
    {
        region?.Validate();
        _manualBoardRegion = region; _manualSizeInvalidated = false;
        if (_visionSessionState is { } state && _liveHost is not null)
        {
            var now = Stopwatch.GetTimestamp();
            _liveVisionSessionId = state.SetManualBoardRegion(region, now);
            _liveResetAtTicks = now;
            _pieceFlowHistory = new CausalPieceFlowHistory();
            _pieceFlowHistory.Reset(now, knownEmptyHold: false, _liveVisionSessionId);
            _boardTracker = new DeterministicBoardTracker();
            _boardCommitGate = new AuthoritativeBoardCommitGate();
            _lastCommittedBoardAtTicks = long.MinValue;
            _historyReseedPending = true; _historyReseedResetsPieceFlow = true;
            _liveBoardConfidence = 0; _liveNextConfidence = 0; _liveNextQueue = [];
            _board = new BoardSnapshot();
            _snapshot = new AnalysisSnapshot(null, [], 0, SyncState.Unsynced, null, now);
            InvalidateDecisionAnalysis(reason, now);
            BoardPipelineText.Text = "範囲変更 / 再取得";
            AddEvent(region is null ? "CALIBRATION automatic-leftmost" :
                $"CALIBRATION manual board={region.Board.X},{region.Board.Y},{region.Board.Width}x{region.Board.Height} frame={region.FrameWidth}x{region.FrameHeight}");
            RenderAll();
        }
        RefreshCalibrationDisplay();
    }

    private void RefreshCalibrationDisplay()
    {
        BoardCalibrationButton.IsEnabled = _calibrationCapture is not null && _liveHost is not null && !_calibrationBusy;
        AutoBoardCalibrationButton.IsEnabled = _manualBoardRegion is not null && !_calibrationBusy;
        BoardCalibrationText.Text = _manualBoardRegion is { } region
            ? (_manualSizeInvalidated ? "サイズ変更 / 再指定が必要\n" : "手動固定 / ") +
                $"{region.Board.Width}×{region.Board.Height}px（画像 {region.FrameWidth}×{region.FrameHeight}）"
            : "自動検出 / 最も左の盤面";
    }
}
