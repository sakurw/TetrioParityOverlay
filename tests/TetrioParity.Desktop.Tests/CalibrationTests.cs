using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Tracking;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Desktop.Tests;

internal static class CalibrationTests
{
    public static void Run(MainWindow window)
    {
        CaptureIsOnDemandAndOwned();
        SelectionGridAndCoordinates();
        PinAndResizeInvalidateOldDecisions(window);
        Console.WriteLine("PASS manual calibration UI, borrowed-frame copy, cancel, session reset and resize guards");
    }

    private static Type DesktopType(string name) => typeof(MainWindow).Assembly.GetType("TetrioParity.Desktop." + name)!;

    private static void CaptureIsOnDemandAndOwned()
    {
        var counter = new Observer();
        var type = DesktopType("BoardCalibrationCapture");
        var instance = Activator.CreateInstance(type, counter)!;
        var observer = (IFrameCaptureObserver)instance;
        var pixels = new byte[40 * 80 * 4]; pixels[0] = 99;
        using var frame = new CapturedFrame(pixels, 40, 80, 160, 1);
        observer.ObserveCapturedFrame(frame);
        Task<BitmapSource> Request(CancellationToken token) => (Task<BitmapSource>)type.GetMethod("RequestImageAsync")!.Invoke(instance, [token])!;
        var request = Request(CancellationToken.None);
        Assert(!request.IsCompleted, "Preview reused an old frame rather than waiting for the next capture.");
        observer.ObserveCapturedFrame(frame);
        var image = request.GetAwaiter().GetResult();
        pixels[0] = 12;
        var copied = new byte[pixels.Length]; image.CopyPixels(copied, 160, 0);
        Assert(image.IsFrozen && copied[0] == 99 && counter.Count == 2,
            "Calibration kept borrowed frame memory or bypassed normal board observation.");
        using var cancelled = new CancellationTokenSource();
        var pending = Request(cancelled.Token); cancelled.Cancel();
        try { pending.GetAwaiter().GetResult(); throw new InvalidOperationException("Preview cancellation was ignored."); }
        catch (OperationCanceledException) { }
        var next = Request(CancellationToken.None);
        observer.ObserveCapturedFrame(frame);
        Assert(next.GetAwaiter().GetResult().PixelWidth == 40, "Cancelled preview permanently occupied the request slot.");
    }

    private static void SelectionGridAndCoordinates()
    {
        const int width = 800, height = 600;
        var image = BitmapSource.Create(width, height, 96, 96, PixelFormats.Bgra32, null, new byte[width * height * 4], width * 4);
        image.Freeze();
        var type = DesktopType("BoardCalibrationWindow");
        var dialog = (Window)Activator.CreateInstance(type, image, new PixelRect(200, 100, 140, 280))!;
        try
        {
            ManualBoardRegion? Selected() => (ManualBoardRegion?)type.GetProperty("Selection")!.GetValue(dialog);
            Assert(Selected()?.Board == new PixelRect(200, 100, 140, 280), "Initial ROI was not in client-image pixels.");
            var update = type.GetMethod("UpdateSelection", BindingFlags.Instance | BindingFlags.NonPublic)!;
            update.Invoke(dialog, [new Point(450, 540), new Point(310, 260)]);
            Assert(Selected()?.Board == new PixelRect(310, 260, 140, 280), "Reverse drag changed the 10x20 pixel rectangle.");
            var surface = (Canvas)type.GetField("_surface", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(dialog)!;
            Assert(surface.Children.Count == 33, "Calibration omitted one of the 11 vertical / 21 horizontal grid boundaries.");
            var content = (FrameworkElement)dialog.Content;
            content.Measure(new Size(900, 600)); content.Arrange(new Rect(0, 0, 900, 600)); content.UpdateLayout();
            var bmp = new RenderTargetBitmap(900, 600, 96, 96, PixelFormats.Pbgra32); bmp.Render(content);
            var encoder = new PngBitmapEncoder(); encoder.Frames.Add(BitmapFrame.Create(bmp));
            using (var output = System.IO.File.Create(System.IO.Path.Combine(AppContext.BaseDirectory, "board-calibration-layout.png"))) encoder.Save(output);
            update.Invoke(dialog, [new Point(100, 100), new Point(240, 240)]);
            var accept = (Button)type.GetField("_accept", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(dialog)!;
            Assert(Selected() is null && !accept.IsEnabled, "Square or incomplete ROI could be confirmed as 20 rows.");
        }
        finally { dialog.Close(); }
    }

    private static void PinAndResizeInvalidateOldDecisions(MainWindow window)
    {
        var names = new[] { "_manualBoardRegion", "_manualSizeInvalidated", "_visionSessionState", "_liveVisionSessionId",
            "_liveResetAtTicks", "_pieceFlowHistory", "_boardTracker", "_boardCommitGate", "_lastCommittedBoardAtTicks",
            "_historyReseedPending", "_historyReseedResetsPieceFlow", "_liveBoardConfidence", "_liveNextConfidence",
            "_liveNextQueue", "_board", "_snapshot", "_liveHost", "_decisionCoordinator", "_calibrationCapture",
            "_liveLayoutRevision", "_lastGameEpochBoundaryAtTicks" };
        LiveTestAccess.FieldAccess Field(string name) => LiveTestAccess.Field(window, name);
        var saved = names.ToDictionary(name => name, name => Field(name).GetValue(window));
        var host = new RealtimeAnalysisHost(new NoFrames(), new NoNext());
        var coordinator = new LatestDecisionAnalysisCoordinator();
        try
        {
            var state = new TetrioVisionSessionState();
            Field("_visionSessionState").SetValue(window, state);
            Field("_liveHost").SetValue(window, host);
            Field("_decisionCoordinator").SetValue(window, coordinator);
            var capture = Activator.CreateInstance(DesktopType("BoardCalibrationCapture"), new Observer())!;
            Field("_calibrationCapture").SetValue(window, capture);
            var region = new ManualBoardRegion(1600, 720, new PixelRect(200, 100, 140, 280));
            var apply = typeof(MainWindow).GetMethod("ApplyBoardCalibration", BindingFlags.Instance | BindingFlags.NonPublic)!;
            apply.Invoke(window, [region, "calibration-test"]);
            Assert(state.GetLayout()?.Board == region.Board &&
                ((AnalysisSnapshot)Field("_snapshot").GetValue(window)!).CurrentDecisionAnalysis?.State == DecisionAnalysisState.Unavailable &&
                ((AuthoritativeBoardCommitGate)Field("_boardCommitGate").GetValue(window)!).CommittedBoard is null &&
                ((CausalPieceFlowHistory)Field("_pieceFlowHistory").GetValue(window)!).Snapshot.Current is null,
                "New ROI retained a decision, board, or CURRENT from the previous geometry.");
            var onSize = typeof(MainWindow).GetMethod("CalibrationFrameSizeChanged", BindingFlags.Instance | BindingFlags.NonPublic)!;
            onSize.Invoke(window, [capture, Activator.CreateInstance(DesktopType("CaptureImageSize"), 1600, 900)!]);
            Pump(window);
            Assert((bool)Field("_manualSizeInvalidated").GetValue(window)!, "Resize left the old pin active without warning.");
            var unavailable = ((AnalysisSnapshot)Field("_snapshot").GetValue(window)!).CurrentDecisionAnalysis;
            Assert(unavailable?.Reason?.Contains("再指定") == true, "Resize kept an old recommendation instead of an actionable reason.");
            onSize.Invoke(window, [capture, Activator.CreateInstance(DesktopType("CaptureImageSize"), 1600, 720)!]);
            Pump(window);
            Assert(!(bool)Field("_manualSizeInvalidated").GetValue(window)!, "Returning to the calibrated size retained a stale mismatch flag.");
            apply.Invoke(window, [null, "automatic-test"]);
            Assert(state.GetManualBoardRegion() is null && state.GetLayout() is null, "Auto button did not discard the pin.");
        }
        finally
        {
            coordinator.DisposeAsync().AsTask().GetAwaiter().GetResult(); host.DisposeAsync().AsTask().GetAwaiter().GetResult();
            foreach (var item in saved) Field(item.Key).SetValue(window, item.Value);
            typeof(MainWindow).GetMethod("RefreshCalibrationDisplay", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(window, null);
            typeof(MainWindow).GetMethod("RenderAll", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(window, null);
        }
    }

    private static void Pump(MainWindow window)
    {
        var frame = new DispatcherFrame();
        window.Dispatcher.BeginInvoke(DispatcherPriority.Background, new Action(() => frame.Continue = false));
        Dispatcher.PushFrame(frame);
    }
    private static void Assert(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private sealed class Observer : IFrameCaptureObserver
    { public int Count { get; private set; } public void ObserveCapturedFrame(CapturedFrame frame) => Count++; }
    private sealed class NoFrames : IFrameSource
    {
        public IAsyncEnumerable<CapturedFrame> ReadAllAsync(CancellationToken token) => throw new NotSupportedException();
        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
    private sealed class NoNext : IPieceClassifier
    { public ValueTask<NextObservation?> ClassifyNextAsync(CapturedFrame frame, CancellationToken token) => ValueTask.FromResult<NextObservation?>(null); }
}
