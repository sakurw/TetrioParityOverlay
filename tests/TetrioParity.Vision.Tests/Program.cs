using System.Diagnostics;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;
using TetrioParity.Vision.Temporal;

var suite = new TestSuite();
var profile = SyntheticImages.BuildProfile();
var classifier = new ColorPieceClassifier(profile);

suite.Run("profile builder learns all atlas groups", () =>
{
    Assert.Equal(7, profile.Models.Count);
    Assert.True(profile.MinimumSeparation > 0.025f);

    foreach (var kind in TestKinds.All)
    {
        var model = profile.GetModel(kind);
        Assert.Equal(kind, model.Kind);
        Assert.Equal(3, model.Prototypes.Count);
        Assert.True(model.SourceSampleCount > 1_000);
        Assert.True(model.Dispersion >= 0.012f);
    }
});

suite.Run("ROI color recognition handles every piece, scale and effects", () =>
{
    foreach (var kind in TestKinds.All)
    {
        foreach (var brightness in new[] { 0.76f, 1.08f })
        {
            var pixels = SyntheticImages.CreateNextFrame(kind, brightness, 173, 117, out var roi);
            var frame = new BgraFrame(pixels, 173, 117, 173 * 4);
            var result = classifier.ClassifyRoi(frame, roi);

            Assert.Equal(kind, result.Kind, $"{kind} at brightness {brightness}");
            Assert.True(result.Confidence >= 0.72f, $"Low confidence {result.Confidence} for {kind}.");
            Assert.True(result.EvidenceSamples >= 8);
        }
    }
});

suite.Run("normalized points work with padded BGRA stride", () =>
{
    const int width = 37;
    const int height = 23;
    const int stride = 160;
    var roi = new PixelRect(5, 4, 27, 15);
    var pixels = SyntheticImages.CreatePaddedPointFrame(
        TetrominoKind.T,
        width,
        height,
        stride,
        roi);
    var frame = new BgraFrame(pixels, width, height, stride);
    NormalizedSamplePoint[] points =
    [
        new(0.30f, 0.30f),
        new(0.50f, 0.30f),
        new(0.70f, 0.30f),
        new(0.50f, 0.55f),
    ];

    var result = classifier.ClassifyRoi(frame, roi, points);
    Assert.Equal(TetrominoKind.T, result.Kind);
    Assert.True(result.Confidence >= 0.75f);
});

suite.Run("background produces Unknown instead of a forced piece", () =>
{
    var pixels = SyntheticImages.CreateSolidFrame(80, 60, Bgra32.FromRgba(17, 20, 25));
    var frame = new BgraFrame(pixels, 80, 60, 80 * 4);
    var result = classifier.ClassifyRoi(frame, new PixelRect(10, 10, 50, 35));

    Assert.Equal(TetrominoKind.Unknown, result.Kind);
    Assert.Equal(0, result.EvidenceSamples);
});

suite.Run("exact and RGB555 pixel palette APIs agree", () =>
{
    classifier.WarmPixelLookup();
    foreach (var kind in TestKinds.All)
    {
        var pixel = SyntheticImages.ColorForTest(kind);
        var exact = classifier.ClassifyPixel(pixel);
        var fast = classifier.ClassifyPixelFast(pixel);

        Assert.Equal(kind, exact.Kind);
        Assert.Equal(kind, fast.Kind);
        Assert.True(MathF.Abs(exact.Confidence - fast.Confidence) < 0.12f);
    }

    var background = classifier.ClassifyPixelFast(Bgra32.FromRgba(17, 20, 25));
    Assert.Equal(TetrominoKind.Unknown, background.Kind);
});

suite.Run("mixed colors remain Unknown when the winner margin is ambiguous", () =>
{
    var pixels = SyntheticImages.CreateMixedFrame(
        TetrominoKind.Z,
        TetrominoKind.L,
        120,
        80,
        out var roi);
    var frame = new BgraFrame(pixels, 120, 80, 120 * 4);
    var result = classifier.ClassifyRoi(frame, roi);

    Assert.Equal(TetrominoKind.Unknown, result.Kind);
    Assert.True(result.ScoreMargin < 0.20f);
    Assert.True(result.Candidate.IsPlayable());
});

suite.Run("high-confidence 100 ms NEXT change is emitted on its first frame", () =>
{
    var stabilizer = new ImmediateMinoStabilizer();
    var first = stabilizer.Update(
        ColorClassification.Accepted(TetrominoKind.Z, 0.94f),
        TimeSpan.Zero);
    var changed = stabilizer.Update(
        ColorClassification.Accepted(TetrominoKind.I, 0.91f),
        TimeSpan.FromMilliseconds(100));

    Assert.Equal(TetrominoKind.Z, first.Kind);
    Assert.Equal(TetrominoKind.I, changed.Kind);
    Assert.True(changed.Changed);
    Assert.False(changed.RetainedPrevious);
});

suite.Run("one ambiguous challenger frame does not flicker", () =>
{
    var stabilizer = new ImmediateMinoStabilizer();
    stabilizer.Update(
        ColorClassification.Accepted(TetrominoKind.O, 0.96f),
        TimeSpan.Zero);
    var noisyFrame = stabilizer.Update(
        ColorClassification.Accepted(TetrominoKind.J, 0.64f),
        TimeSpan.FromMilliseconds(20));

    Assert.Equal(TetrominoKind.O, noisyFrame.Kind);
    Assert.False(noisyFrame.Changed);
    Assert.True(noisyFrame.RetainedPrevious);
});

suite.Run("stale state becomes Unknown without permanent latching", () =>
{
    var stabilizer = new ImmediateMinoStabilizer();
    stabilizer.Update(
        ColorClassification.Accepted(TetrominoKind.S, 0.95f),
        TimeSpan.Zero);
    var stale = stabilizer.Update(default, TimeSpan.FromMilliseconds(400));

    Assert.Equal(TetrominoKind.Unknown, stale.Kind);
    Assert.True(stale.Changed);
});

suite.Run("seven-bag constraint accepts a boundary double but rejects a triple", () =>
{
    var constraint = new SevenBagSequenceConstraint();
    Assert.True(constraint.TryObserve(TetrominoKind.T));
    Assert.True(constraint.TryObserve(TetrominoKind.T));
    Assert.False(constraint.TryObserve(TetrominoKind.T));
    Assert.False(constraint.IsAllowed(TetrominoKind.T));
    Assert.True(constraint.IsAllowed(TetrominoKind.I));
});

suite.Run("invalid BGRA dimensions fail before reading memory", () =>
{
    Assert.Throws<ArgumentOutOfRangeException>(() =>
    {
        _ = new BgraFrame(new byte[16], 2, 2, 7);
    });

    Assert.Throws<ArgumentException>(() =>
    {
        _ = new BgraFrame(new byte[31], 4, 2, 16);
    });
});

suite.Run("classifier is comfortably faster than the 10 Hz requirement", () =>
{
    const int iterations = 5_000;
    var pixels = SyntheticImages.CreateNextFrame(
        TetrominoKind.J,
        0.93f,
        173,
        117,
        out var roi);
    var frame = new BgraFrame(pixels, 173, 117, 173 * 4);

    for (var warmup = 0; warmup < 100; warmup++)
    {
        _ = classifier.ClassifyRoi(frame, roi);
    }

    var allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
    var stopwatch = Stopwatch.StartNew();
    var checksum = 0;
    for (var iteration = 0; iteration < iterations; iteration++)
    {
        checksum += (int)classifier.ClassifyRoi(frame, roi).Candidate;
    }

    stopwatch.Stop();
    var allocated = GC.GetAllocatedBytesForCurrentThread() - allocatedBefore;
    var classificationsPerSecond = iterations / stopwatch.Elapsed.TotalSeconds;
    Console.WriteLine(
        $"      BENCH {classificationsPerSecond:N0} classifications/s, " +
        $"{allocated:N0} B allocated, checksum={checksum}");
    Assert.True(classificationsPerSecond > 10d);

    const int pixelIterations = 2_000_000;
    var testPixel = SyntheticImages.ColorForTest(TetrominoKind.J);
    stopwatch.Restart();
    for (var iteration = 0; iteration < pixelIterations; iteration++)
    {
        var variation = iteration & 7;
        var varyingPixel = new Bgra32(
            (byte)(testPixel.B - variation),
            (byte)(testPixel.G + variation),
            (byte)(testPixel.R + variation),
            byte.MaxValue);
        checksum += (int)classifier.ClassifyPixelFast(varyingPixel).Kind;
    }

    stopwatch.Stop();
    var pixelsPerSecond = pixelIterations / stopwatch.Elapsed.TotalSeconds;
    Console.WriteLine(
        $"      LUT   {pixelsPerSecond:N0} pixels/s, checksum={checksum}");
    Assert.True(pixelsPerSecond > 1_000_000d);
});

suite.Complete();

internal static class TestKinds
{
    public static readonly TetrominoKind[] All =
    [
        TetrominoKind.Z,
        TetrominoKind.L,
        TetrominoKind.O,
        TetrominoKind.S,
        TetrominoKind.I,
        TetrominoKind.J,
        TetrominoKind.T,
    ];
}

internal static class SyntheticImages
{
    public static MinoColorProfile BuildProfile()
    {
        const int width = 1024;
        const int height = 1024;
        var atlas = new byte[width * height * 4];
        var layout = MinoSkinLayout.StandardConnected1024;

        foreach (var group in layout.Groups)
        {
            var baseColor = ColorFor(group.Kind);
            for (var tileY = 0; tileY < group.TileHeight; tileY++)
            {
                for (var tileX = 0; tileX < group.TileWidth; tileX++)
                {
                    var left = (group.TileX + tileX) * layout.TileSize;
                    var top = (group.TileY + tileY) * layout.TileSize;
                    for (var localY = 0; localY < layout.TileSize; localY++)
                    {
                        for (var localX = 0; localX < layout.TileSize; localX++)
                        {
                            if (localX < 2 || localY < 2 ||
                                localX >= layout.TileSize - 2 || localY >= layout.TileSize - 2)
                            {
                                continue;
                            }

                            var lightSweep = 0.72f + (0.32f * localX / (layout.TileSize - 1f));
                            var tileVariation = 0.96f + (0.02f * ((tileX + tileY) % 3));
                            var color = Scale(baseColor, lightSweep * tileVariation);

                            // Sparse highlight/particle contamination exercises robust trimming.
                            if (((localX * 31) + (localY * 17) + (tileX * 11)) % 181 == 0)
                            {
                                color = Bgra32.FromRgba(245, 245, 245);
                            }

                            SetPixel(atlas, width * 4, left + localX, top + localY, color);
                        }
                    }
                }
            }
        }

        var frame = new BgraFrame(atlas, width, height, width * 4);
        return MinoSkinProfileBuilder.Build(frame, layout);
    }

    public static byte[] CreateNextFrame(
        TetrominoKind kind,
        float brightness,
        int width,
        int height,
        out PixelRect roi)
    {
        var background = Bgra32.FromRgba(17, 20, 25);
        var pixels = CreateSolidFrame(width, height, background);
        roi = new PixelRect(width / 6, height / 7, width * 2 / 3, height * 5 / 7);
        var pieceColor = Scale(ColorFor(kind), brightness);

        var left = roi.X + (roi.Width / 5);
        var right = roi.Right - (roi.Width / 5);
        var top = roi.Y + (roi.Height / 4);
        var bottom = roi.Bottom - (roi.Height / 4);
        for (var y = top; y < bottom; y++)
        {
            for (var x = left; x < right; x++)
            {
                var wave = 0.94f + (0.08f * ((x + (2 * y)) % 13) / 12f);
                var color = Scale(pieceColor, wave);

                if ((x + y) % 47 == 0)
                {
                    color = Bgra32.FromRgba(250, 250, 250); // transient white effect
                }
                else if ((x * 7 + y * 3) % 71 == 0)
                {
                    color = background; // tiny particle hole
                }

                SetPixel(pixels, width * 4, x, y, color);
            }
        }

        return pixels;
    }

    public static byte[] CreatePaddedPointFrame(
        TetrominoKind kind,
        int width,
        int height,
        int stride,
        PixelRect roi)
    {
        var pixels = new byte[stride * height];
        Fill(pixels, width, height, stride, Bgra32.FromRgba(12, 14, 19));
        var color = Scale(ColorFor(kind), 0.91f);

        for (var y = roi.Y + 3; y < roi.Bottom - 3; y++)
        {
            for (var x = roi.X + 4; x < roi.Right - 4; x++)
            {
                SetPixel(pixels, stride, x, y, color);
            }
        }

        return pixels;
    }

    public static byte[] CreateMixedFrame(
        TetrominoKind first,
        TetrominoKind second,
        int width,
        int height,
        out PixelRect roi)
    {
        var pixels = CreateSolidFrame(width, height, Bgra32.FromRgba(15, 18, 23));
        roi = new PixelRect(10, 10, width - 20, height - 20);
        var middle = roi.X + (roi.Width / 2);

        for (var y = roi.Y; y < roi.Bottom; y++)
        {
            for (var x = roi.X; x < roi.Right; x++)
            {
                SetPixel(pixels, width * 4, x, y, ColorFor(x < middle ? first : second));
            }
        }

        return pixels;
    }

    public static byte[] CreateSolidFrame(int width, int height, Bgra32 color)
    {
        var pixels = new byte[width * height * 4];
        Fill(pixels, width, height, width * 4, color);
        return pixels;
    }

    private static void Fill(byte[] pixels, int width, int height, int stride, Bgra32 color)
    {
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                SetPixel(pixels, stride, x, y, color);
            }
        }
    }

    private static void SetPixel(byte[] pixels, int stride, int x, int y, Bgra32 color)
    {
        var offset = (y * stride) + (x * 4);
        pixels[offset] = color.B;
        pixels[offset + 1] = color.G;
        pixels[offset + 2] = color.R;
        pixels[offset + 3] = color.A;
    }

    private static Bgra32 ColorFor(TetrominoKind kind) => kind switch
    {
        TetrominoKind.Z => Bgra32.FromRgba(215, 62, 72),
        TetrominoKind.L => Bgra32.FromRgba(220, 126, 48),
        TetrominoKind.O => Bgra32.FromRgba(228, 190, 48),
        TetrominoKind.S => Bgra32.FromRgba(91, 196, 73),
        TetrominoKind.I => Bgra32.FromRgba(58, 202, 215),
        TetrominoKind.J => Bgra32.FromRgba(80, 89, 211),
        TetrominoKind.T => Bgra32.FromRgba(179, 68, 181),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    public static Bgra32 ColorForTest(TetrominoKind kind) => ColorFor(kind);

    private static Bgra32 Scale(Bgra32 color, float factor) => Bgra32.FromRgba(
        ClampToByte(color.R * factor),
        ClampToByte(color.G * factor),
        ClampToByte(color.B * factor),
        color.A);

    private static byte ClampToByte(float value) =>
        (byte)Math.Clamp((int)MathF.Round(value), 0, byte.MaxValue);
}

internal sealed class TestSuite
{
    private int _passed;
    private int _failed;

    public void Run(string name, Action test)
    {
        try
        {
            test();
            _passed++;
            Console.WriteLine($"PASS  {name}");
        }
        catch (Exception exception)
        {
            _failed++;
            Console.WriteLine($"FAIL  {name}");
            Console.WriteLine($"      {exception.Message}");
        }
    }

    public void Complete()
    {
        Console.WriteLine();
        Console.WriteLine($"{_passed} passed, {_failed} failed");
        Environment.ExitCode = _failed == 0 ? 0 : 1;
    }
}

internal static class Assert
{
    public static void Equal<T>(T expected, T actual, string? context = null)
        where T : notnull
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException(
                $"Expected {expected}, got {actual}." + (context is null ? string.Empty : $" ({context})"));
        }
    }

    public static void True(bool value, string? message = null)
    {
        if (!value)
        {
            throw new InvalidOperationException(message ?? "Expected true, got false.");
        }
    }

    public static void False(bool value) => True(!value, "Expected false, got true.");

    public static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }
}
