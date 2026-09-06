using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;
using IOPath = System.IO.Path;

namespace TetrioParity.Realtime.Tests;

internal static partial class Program
{
    private const int FixtureWidth = 1280;
    private const int FixtureHeight = 720;
    private const int BoardLeft = 540;
    private const int BoardTop = 134;
    private const int CellSize = 20;
    private const int BoardColumns = 10;
    private const int BoardRows = 20;
    private const string FixtureTitle = "TETR.IO Realtime E2E Fixture";

    private static readonly TetrominoKind[] ExpectedQueue =
        [TetrominoKind.I, TetrominoKind.L, TetrominoKind.J, TetrominoKind.T, TetrominoKind.S];

    private static readonly int[] ExpectedHeights = [4, 3, 5, 2, 1, 4, 3, 2, 5, 4];

    private static readonly IReadOnlyDictionary<TetrominoKind, (int X, int Y)[]> Shapes =
        new Dictionary<TetrominoKind, (int X, int Y)[]>
        {
            [TetrominoKind.I] = [(0, 0), (1, 0), (2, 0), (3, 0)],
            [TetrominoKind.O] = [(0, 0), (1, 0), (0, 1), (1, 1)],
            [TetrominoKind.T] = [(1, 0), (0, 1), (1, 1), (2, 1)],
            [TetrominoKind.S] = [(1, 0), (2, 0), (0, 1), (1, 1)],
            [TetrominoKind.Z] = [(0, 0), (1, 0), (1, 1), (2, 1)],
            [TetrominoKind.J] = [(0, 0), (0, 1), (1, 1), (2, 1)],
            [TetrominoKind.L] = [(2, 0), (0, 1), (1, 1), (2, 1)],
        };

    [STAThread]
    private static int Main()
    {
        Window? window = null;
        try
        {
            AssertHostPublishesNextBeforeBoardAsync().GetAwaiter().GetResult();
            HoldHostTests.Run().GetAwaiter().GetResult();
            AssertPhase8LatestDecisionAnalysisAsync().GetAwaiter().GetResult();
            var atlas = DecodeSkin(IOPath.Combine(
                AppContext.BaseDirectory,
                "assets",
                "skins",
                "mino_skin.png"));
            var profile = MinoSkinProfileBuilder.Build(
                atlas.AsFrame(),
                MinoSkinLayout.StandardConnected1024,
                new MinoSkinProfileBuilderOptions { ProfileId = "realtime-e2e-mino_skin" });
            var colors = TetrominoKindExtensions.All.ToArray().ToDictionary(
                static kind => kind,
                kind => AtlasColor(atlas.AsFrame(), kind));

            window = BuildFixture(colors);
            window.Show();
            window.Activate();
            window.UpdateLayout();

            // Test setup only: give WPF one render pass before desktop capture begins.
            // The real-time recognition path below contains no fixed 100 ms delay.
            PumpDispatcherUntilRendered(window, TimeSpan.FromSeconds(2));

            var handle = new WindowInteropHelper(window).Handle;
            Assert(handle != 0, "The fixture window handle was not created.");
            Assert(
                WindowCatalog.FindVisible(FixtureTitle).Any(target => target.Handle == handle),
                "WindowCatalog did not find the visible fixture.");

            var pipelineTask = RunBurstPipelineAsync(handle, profile, window, colors);
            PumpDispatcherUntilCompleted(pipelineTask, TimeSpan.FromSeconds(10));
            var result = pipelineTask.GetAwaiter().GetResult();
            Console.WriteLine($"TRACE nextLatency={result.NextLatency.TotalMilliseconds:F2}ms boardLatency={result.BoardLatency.TotalMilliseconds:F2}ms updates={result.UpdateCount}");
            AssertQueue(result.Next);
            AssertBoard(result.Board);
            Assert(
                result.NextLatency < TimeSpan.FromMilliseconds(100),
                $"NEXT capture-to-publish latency was {result.NextLatency.TotalMilliseconds:F2} ms; expected < 100 ms.");
            Assert(
                result.BoardLatency < TimeSpan.FromMilliseconds(100),
                $"Board capture-to-publish latency was {result.BoardLatency.TotalMilliseconds:F2} ms; expected < 100 ms.");

            var occupied = CountOccupied(result.Board.Board);
            Console.WriteLine(
                $"PASS realtime-e2e queue={string.Join(string.Empty, result.Next.Pieces)} " +
                $"boardCells={occupied} nextLatency={result.NextLatency.TotalMilliseconds:F2}ms " +
                $"boardLatency={result.BoardLatency.TotalMilliseconds:F2}ms updates={result.UpdateCount}");
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"FAIL {exception}");
            return 1;
        }
        finally
        {
            window?.Close();
        }
    }

    private static async Task<PipelineResult> RunPipelineAsync(
        nint handle,
        MinoColorProfile profile)
    {
        var classifier = new ColorPieceClassifier(profile);
        classifier.WarmPixelLookup();
        var state = new TetrioVisionSessionState();
        var nextRecognizer = new TetrioNextQueueRecognizer(classifier, state);
        var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
        var source = new GdiWindowFrameSource(handle, targetFramesPerSecond: 60);
        await using var host = new RealtimeAnalysisHost(source, nextRecognizer, boardRecognizer);

        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(8));
        var completion = new TaskCompletionSource<PipelineResult>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        NextObservation? acceptedNext = null;
        BoardObservation? acceptedBoard = null;
        var nextLatency = TimeSpan.Zero;
        var boardLatency = TimeSpan.Zero;
        var updateCount = 0;

        host.Updated += OnUpdated;
        var runTask = host.RunAsync(timeout.Token);
        try
        {
            return await completion.Task.WaitAsync(timeout.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (timeout.IsCancellationRequested)
        {
            throw new TimeoutException(
                $"The real-time pipeline did not publish both observations within 8 seconds " +
                $"(NEXT={acceptedNext is not null}, board={acceptedBoard is not null}, updates={updateCount}).");
        }
        finally
        {
            host.Updated -= OnUpdated;
            timeout.Cancel();
            await runTask.ConfigureAwait(false);
        }

        void OnUpdated(object? sender, RealtimeAnalysisUpdate update)
        {
            _ = sender;
            Interlocked.Increment(ref updateCount);
            if (update.Next is not null)
            {
                acceptedNext = update.Next;
                nextLatency = update.CaptureToPublishLatency;
            }

            if (update.Board is not null)
            {
                acceptedBoard = update.Board;
                boardLatency = update.CaptureToPublishLatency;
            }

            if (acceptedNext is not null && acceptedBoard is not null)
            {
                completion.TrySetResult(new PipelineResult(
                    acceptedNext,
                    acceptedBoard,
                    nextLatency,
                    boardLatency,
                    Volatile.Read(ref updateCount)));
            }
        }
    }

    private static Window BuildFixture(
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var canvas = new Canvas
        {
            Width = FixtureWidth,
            Height = FixtureHeight,
            Background = Brush(Color.FromRgb(17, 23, 29)),
            SnapsToDevicePixels = true,
            UseLayoutRounding = true,
        };

        AddRectangle(canvas, BoardLeft, BoardTop, 200, 400, Color.FromRgb(10, 10, 12));

        var kinds = TetrominoKindExtensions.All.ToArray();
        for (var column = 0; column < ExpectedHeights.Length; column++)
        {
            for (var y = 0; y < ExpectedHeights[column]; y++)
            {
                var kind = kinds[(column + (y * 3)) % kinds.Length];
                var color = colors[kind];
                AddRectangle(
                    canvas,
                    BoardLeft + (column * CellSize),
                    BoardTop + ((BoardRows - 1 - y) * CellSize),
                    CellSize,
                    CellSize,
                    ToMediaColor(color));
            }
        }

        var gridColor = Color.FromRgb(45, 50, 59);
        for (var boundary = 0; boundary <= BoardColumns; boundary++)
        {
            AddRectangle(
                canvas,
                BoardLeft + (boundary * CellSize),
                BoardTop,
                1,
                BoardRows * CellSize,
                gridColor);
        }

        for (var boundary = 0; boundary <= BoardRows; boundary++)
        {
            AddRectangle(
                canvas,
                BoardLeft,
                BoardTop + (boundary * CellSize),
                BoardColumns * CellSize,
                1,
                gridColor);
        }

        AddRectangle(
            canvas,
            BoardLeft - 2,
            BoardTop + (BoardRows * CellSize) - 1,
            (BoardColumns * CellSize) + 4,
            2,
            Color.FromRgb(220, 220, 220));

        for (var index = 0; index < ExpectedQueue.Length; index++)
        {
            DrawNextPiece(canvas, ExpectedQueue[index], colors[ExpectedQueue[index]], index);
        }

        var window = new Window
        {
            Title = FixtureTitle,
            Width = FixtureWidth,
            Height = FixtureHeight,
            Content = canvas,
            Background = canvas.Background,
            Topmost = true,
            WindowStyle = WindowStyle.None,
            ResizeMode = ResizeMode.NoResize,
            ShowInTaskbar = false,
            WindowStartupLocation = WindowStartupLocation.CenterScreen,
            SnapsToDevicePixels = true,
            UseLayoutRounding = true,
        };
        RenderOptions.SetEdgeMode(canvas, EdgeMode.Aliased);
        return window;
    }

    private static void DrawNextPiece(
        Canvas canvas,
        TetrominoKind kind,
        Bgra32 color,
        int index)
    {
        var shape = Shapes[kind];
        var columns = shape.Max(static point => point.X) + 1;
        var rows = shape.Max(static point => point.Y) + 1;
        var left = 800 - ((columns * CellSize) / 2);
        var top = 190 + (index * 59) - ((rows * CellSize) / 2);
        foreach (var point in shape)
        {
            AddRectangle(
                canvas,
                left + (point.X * CellSize),
                top + (point.Y * CellSize),
                CellSize,
                CellSize,
                ToMediaColor(color));
        }
    }

    private static void AddRectangle(
        Canvas canvas,
        double left,
        double top,
        double width,
        double height,
        Color color)
    {
        var rectangle = new Rectangle
        {
            Width = width,
            Height = height,
            Fill = Brush(color),
            SnapsToDevicePixels = true,
        };
        Canvas.SetLeft(rectangle, left);
        Canvas.SetTop(rectangle, top);
        canvas.Children.Add(rectangle);
    }

    private static SolidColorBrush Brush(Color color)
    {
        var brush = new SolidColorBrush(color);
        brush.Freeze();
        return brush;
    }

    private static Color ToMediaColor(Bgra32 color) =>
        Color.FromArgb(color.A, color.R, color.G, color.B);

    private static void PumpDispatcherUntilRendered(Window window, TimeSpan timeout)
    {
        var frame = new DispatcherFrame();
        var completed = false;
        EventHandler? rendered = null;
        rendered = (_, _) =>
        {
            if (completed)
            {
                return;
            }

            completed = true;
            CompositionTarget.Rendering -= rendered;
            frame.Continue = false;
        };

        var timer = new DispatcherTimer(DispatcherPriority.Send)
        {
            Interval = timeout,
        };
        timer.Tick += (_, _) =>
        {
            timer.Stop();
            if (!completed)
            {
                CompositionTarget.Rendering -= rendered;
                frame.Continue = false;
            }
        };

        CompositionTarget.Rendering += rendered;
        timer.Start();
        window.InvalidateVisual();
        Dispatcher.PushFrame(frame);
        timer.Stop();
        Assert(completed, "The WPF fixture did not complete a render pass.");
    }

    private static void AssertQueue(NextObservation observation)
    {
        var expected = ExpectedQueue.Select(ToCellKind).ToArray();
        Assert(
            observation.Pieces.SequenceEqual(expected),
            $"Expected NEXT {string.Join(string.Empty, expected)} but got " +
            $"{string.Join(string.Empty, observation.Pieces)}.");
        Assert(observation.Confidence >= 0.62, "NEXT confidence was below the acceptance threshold.");
    }

    private static void AssertBoard(BoardObservation observation)
    {
        Assert(CountOccupied(observation.Board) == ExpectedHeights.Sum(),
            $"Expected {ExpectedHeights.Sum()} occupied board cells but got {CountOccupied(observation.Board)}.");
        for (var column = 0; column < ExpectedHeights.Length; column++)
        {
            Assert(
                observation.Board.GetSurfaceHeight(column) == ExpectedHeights[column],
                $"Column {column + 1} height was {observation.Board.GetSurfaceHeight(column)}; " +
                $"expected {ExpectedHeights[column]}.");

            for (var y = 0; y < BoardRows; y++)
            {
                var expected = y < ExpectedHeights[column]
                    ? ToCellKind(TetrominoKindExtensions.All[(column + (y * 3)) % 7])
                    : CellKind.Empty;
                Assert(
                    observation.Board[column, y] == expected,
                    $"Board cell ({column + 1}, {y + 1}) was {observation.Board[column, y]}; " +
                    $"expected {expected}.");
            }
        }

        Assert(observation.Confidence >= 0.75, "Board observation confidence was unexpectedly low.");
    }

    private static int CountOccupied(BoardSnapshot board)
    {
        var count = 0;
        for (var y = 0; y < BoardRows; y++)
        {
            for (var x = 0; x < BoardColumns; x++)
            {
                count += board.IsOccupied(x, y) ? 1 : 0;
            }
        }

        return count;
    }

    private static CellKind ToCellKind(TetrominoKind kind) => kind switch
    {
        TetrominoKind.I => CellKind.I,
        TetrominoKind.J => CellKind.J,
        TetrominoKind.L => CellKind.L,
        TetrominoKind.O => CellKind.O,
        TetrominoKind.S => CellKind.S,
        TetrominoKind.T => CellKind.T,
        TetrominoKind.Z => CellKind.Z,
        _ => CellKind.Empty,
    };

    private static Bgra32 AtlasColor(BgraFrame atlas, TetrominoKind kind)
    {
        var (tileX, tileY) = kind switch
        {
            TetrominoKind.Z => (1, 0),
            TetrominoKind.L => (4, 0),
            TetrominoKind.O => (7, 0),
            TetrominoKind.S => (10, 0),
            TetrominoKind.I => (1, 5),
            TetrominoKind.J => (4, 5),
            TetrominoKind.T => (7, 5),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        return atlas.GetPixel((tileX * 64) + 32, (tileY * 64) + 32);
    }

    private static DecodedBgra DecodeSkin(string path)
    {
        using var stream = File.OpenRead(path);
        var decoder = BitmapDecoder.Create(
            stream,
            BitmapCreateOptions.PreservePixelFormat,
            BitmapCacheOption.OnLoad);
        BitmapSource source = decoder.Frames[0];
        if (source.Format != PixelFormats.Bgra32)
        {
            source = new FormatConvertedBitmap(source, PixelFormats.Bgra32, null, 0);
        }

        var stride = checked(source.PixelWidth * 4);
        var pixels = GC.AllocateUninitializedArray<byte>(checked(stride * source.PixelHeight));
        source.CopyPixels(pixels, stride, 0);
        return new DecodedBgra(pixels, source.PixelWidth, source.PixelHeight, stride);
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private sealed record PipelineResult(
        NextObservation Next,
        BoardObservation Board,
        TimeSpan NextLatency,
        TimeSpan BoardLatency,
        int UpdateCount);

    private sealed record DecodedBgra(byte[] Pixels, int Width, int Height, int Stride)
    {
        internal BgraFrame AsFrame() => new(Pixels, Width, Height, Stride);
    }
}
