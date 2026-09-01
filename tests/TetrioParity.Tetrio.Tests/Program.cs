using System.Diagnostics;
using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Tests;

internal static class Program
{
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
    private static int Main(string[] args)
    {
        try
        {
            FastBoardSamplingTests.Run();
            VisionSessionResetTests.Run();
            LockGenerationContractTests.RunAll();
            TemporalBoardTrackerTests.RunAll();

            var atlas = Decode(Path.Combine(AppContext.BaseDirectory, "assets", "skins", "mino_skin.png"));
            var atlasFrame = atlas.AsFrame();
            var profile = MinoSkinProfileBuilder.Build(atlasFrame, MinoSkinLayout.StandardConnected1024);
            var classifier = new ColorPieceClassifier(profile);
            classifier.WarmPixelLookup();
            var locator = new TetrioLayoutLocator(classifier);

            var synthetic = BuildSynthetic(atlasFrame);
            AssertLocate(locator, synthetic.AsFrame(), 19f, 21f, "synthetic");
            BenchmarkBoardCaptureObserver(classifier, locator, synthetic);
            AssertQueue(classifier, synthetic, [CellKind.S, CellKind.O, CellKind.Z, CellKind.I, CellKind.T], "synthetic");

            if (args.Length > 0)
            {
                var actual = Decode(args[0]);
                AssertLocate(locator, actual.AsFrame(), 14f, 28f, "reference");
                var expectedActual = args.Length > 1 ? ParseQueue(args[1]) : [CellKind.S, CellKind.O, CellKind.Z, CellKind.I, CellKind.T];
                AssertQueue(classifier, actual, expectedActual, "reference");
                AssertBoard(classifier, actual, "reference");
            }

            Console.WriteLine("PASS Tetrio layout locator");
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"FAIL {exception}");
            return 1;
        }
    }

    private static void AssertLocate(
        TetrioLayoutLocator locator,
        BgraFrame frame,
        float minimumCell,
        float maximumCell,
        string name)
    {
        if (!locator.TryLocate(frame, out var layout) || layout is null)
        {
            throw new InvalidOperationException($"Could not locate {name} layout.");
        }
        Assert(layout.NextSlots.Count == 5, $"{name}: NEXT slot count is not five.");
        Assert(layout.CellSize >= minimumCell && layout.CellSize <= maximumCell,
            $"{name}: unexpected cell size {layout.CellSize:F2}.");
        Assert(Math.Abs((layout.Board.X + (layout.Board.Width / 2.0)) - (frame.Width / 2.0)) < layout.CellSize * 2,
            $"{name}: board is not centered.");
        Assert(layout.Board.Width >= layout.CellSize * 9.4f && layout.Board.Height >= layout.CellSize * 18.5f,
            $"{name}: board rectangle is too small.");
        Console.WriteLine(
            $"{name}: cell={layout.CellSize:F2} board={layout.Board.X},{layout.Board.Y},{layout.Board.Width}x{layout.Board.Height} confidence={layout.Confidence:P1}");
    }

    private static void BenchmarkBoardCaptureObserver(
        ColorPieceClassifier classifier,
        TetrioLayoutLocator locator,
        DecodedBgra image)
    {
        if (!locator.TryLocate(image.AsFrame(), out var layout) || layout is null)
        {
            throw new InvalidOperationException("Capture observer benchmark could not locate layout.");
        }

        const int iterations = 200;
        var state = new TetrioVisionSessionState();
        state.SetLayout(layout);
        var recognizer = new TetrioBoardRecognizer(classifier, state);
        var frame = new CapturedFrame(
            image.Pixels,
            image.Width,
            image.Height,
            image.Stride,
            TimestampTicks: 1,
            CaptureCompletedAtTicks: 2);
        recognizer.ObserveCapturedFrame(frame);
        var started = Stopwatch.GetTimestamp();
        for (var index = 0; index < iterations; index++)
        {
            recognizer.ObserveCapturedFrame(frame with
            {
                TimestampTicks = index + 10,
                CaptureCompletedAtTicks = index + 11,
            });
        }

        var elapsed = Stopwatch.GetElapsedTime(started);
        var meanMicroseconds = elapsed.TotalMicroseconds / iterations;
        Assert(meanMicroseconds < 8_000,
            $"Capture-side 10x20 sampling exceeded half the 60 Hz frame budget: {meanMicroseconds:F1} us.");
        Console.WriteLine(
            $"capture-side board sampling mean={meanMicroseconds:F1} us ({iterations} iterations)");
    }
    private static void AssertBoard(ColorPieceClassifier classifier, DecodedBgra image, string name)
    {
        var state = new TetrioVisionSessionState();
        var nextRecognizer = new TetrioNextQueueRecognizer(classifier, state);
        var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
        BoardObservation? observation = null;
        for (var index = 0; index < 4 && observation is null; index++)
        {
            var frame = new CapturedFrame(image.Pixels, image.Width, image.Height, image.Stride, index + 1);
            _ = nextRecognizer.ClassifyNextAsync(frame, CancellationToken.None).Result;
            observation = boardRecognizer.RecognizeAsync(frame, CancellationToken.None).Result;
        }

        if (observation is null)
        {
            throw new InvalidOperationException($"{name}: board was not accepted.");
        }

        var occupied = 0;
        for (var y = 0; y < 20; y++)
        {
            for (var x = 0; x < 10; x++)
            {
                occupied += observation.Board.IsOccupied(x, y) ? 1 : 0;
            }
        }

        Assert(occupied > 0, $"{name}: board contains no locked cells.");
        var evaluation = new CheckerboardParityAnalyzer().Evaluate(observation.Board);
        var heights = Enumerable.Range(0, 10).Select(observation.Board.GetSurfaceHeight);
        var paritySummary = evaluation.Parity is { } parity
            ? $"reference={evaluation.ReferenceRowNumber} left={parity.Left.Type} right={parity.Right.Type}"
            : "reference=n/a parity=n/a";
        Console.WriteLine($"{name}: boardCells={occupied} heights={string.Join(',', heights)} axis={evaluation.AxisColumnNumber} {paritySummary} confidence={observation.Confidence:P1}");
        PrintBoard(observation.Board);
    }

    private static void PrintBoard(BoardSnapshot board)
    {
        var row = new char[10];
        for (var y = 19; y >= 0; y--)
        {
            for (var x = 0; x < 10; x++)
            {
                row[x] = board[x, y] switch
                {
                    CellKind.Empty => '.',
                    CellKind.Garbage => '#',
                    var kind => kind.ToString()[0],
                };
            }

            Console.WriteLine($"{y + 1,2}|{new string(row)}|");
        }
    }
    private static CellKind[] ParseQueue(string text)
    {
        return text.Select(character => char.ToUpperInvariant(character) switch
        {
            'I' => CellKind.I,
            'J' => CellKind.J,
            'L' => CellKind.L,
            'O' => CellKind.O,
            'S' => CellKind.S,
            'T' => CellKind.T,
            'Z' => CellKind.Z,
            _ => throw new ArgumentException($"Unknown queue character {character}.", nameof(text)),
        }).ToArray();
    }

    private static void AssertQueue(
        ColorPieceClassifier classifier,
        DecodedBgra image,
        CellKind[] expected,
        string name)
    {
        var state = new TetrioVisionSessionState();
        var recognizer = new TetrioNextQueueRecognizer(classifier, state);
        var frame = new CapturedFrame(image.Pixels, image.Width, image.Height, image.Stride, 1);
        var observation = recognizer.ClassifyNextAsync(frame, CancellationToken.None).Result;
        observation ??= recognizer.ClassifyNextAsync(frame with { TimestampTicks = 2 }, CancellationToken.None).Result;
        if (observation is null)
        {
            var layout = state.GetLayout();
            if (layout is not null)
            {
                var pixels = image.AsFrame();
                foreach (var slot in layout.NextSlots)
                {
                    var raw = classifier.ClassifyRoi(pixels, slot);
                    Console.WriteLine($"{name}: raw={raw.Kind}/{raw.Candidate} confidence={raw.Confidence:P1} evidence={raw.EvidenceSamples}");
                }
            }

            throw new InvalidOperationException($"{name}: NEXT queue was not accepted.");
        }
        Assert(observation.Pieces.SequenceEqual(expected),
            $"{name}: expected {string.Join(',', expected)} but got {string.Join(',', observation.Pieces)}.");
        Console.WriteLine($"{name}: next={string.Join("", observation.Pieces)} confidence={observation.Confidence:P1}");
    }

    private static DecodedBgra BuildSynthetic(BgraFrame atlas)
    {
        const int width = 1280;
        const int height = 720;
        const int stride = width * 4;
        const int cell = 20;
        var pixels = new byte[stride * height];
        Fill(pixels, width, height, stride, 0, 0, width, height, new Bgra32(29, 23, 17));
        Fill(pixels, width, height, stride, 540, 134, 200, 400, new Bgra32(10, 10, 12));
        Fill(pixels, width, height, stride, 538, 533, 204, 2, new Bgra32(220, 220, 220));

        var queue = new[]
        {
            TetrominoKind.S,
            TetrominoKind.O,
            TetrominoKind.Z,
            TetrominoKind.I,
            TetrominoKind.T,
        };

        for (var index = 0; index < queue.Length; index++)
        {
            var kind = queue[index];
            var shape = Shapes[kind];
            var columns = shape.Max(point => point.X) + 1;
            var rows = shape.Max(point => point.Y) + 1;
            var left = 800 - ((columns * cell) / 2);
            var top = 190 + (index * 59) - ((rows * cell) / 2);
            var color = AtlasColor(atlas, kind);
            foreach (var point in shape)
            {
                Fill(pixels, width, height, stride,
                    left + (point.X * cell), top + (point.Y * cell), cell, cell, color);
            }
        }

        return new DecodedBgra(pixels, width, height, stride);
    }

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

    private static void Fill(
        byte[] pixels,
        int frameWidth,
        int frameHeight,
        int stride,
        int x,
        int y,
        int width,
        int height,
        Bgra32 color)
    {
        for (var row = Math.Max(0, y); row < Math.Min(frameHeight, y + height); row++)
        {
            for (var column = Math.Max(0, x); column < Math.Min(frameWidth, x + width); column++)
            {
                var offset = (row * stride) + (column * 4);
                pixels[offset] = color.B;
                pixels[offset + 1] = color.G;
                pixels[offset + 2] = color.R;
                pixels[offset + 3] = byte.MaxValue;
            }
        }
    }

    private static DecodedBgra Decode(string path)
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
        var pixels = new byte[checked(stride * source.PixelHeight)];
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

    private sealed record DecodedBgra(byte[] Pixels, int Width, int Height, int Stride)
    {
        internal BgraFrame AsFrame() => new(Pixels, Width, Height, Stride);
    }
}
