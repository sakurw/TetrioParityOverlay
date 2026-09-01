using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Tests;

internal static class FastBoardSamplingTests
{
    internal static void Run()
    {
        Span<PixelSamplePoint> points = stackalloc PixelSamplePoint[25];
        for (var width = 1; width <= 7; width++)
        {
            for (var height = 1; height <= 7; height++)
            {
                var roi = new PixelRect(13, 17, width, height);
                var count = TetrioBoardRecognizer.FillFastSamplePoints(roi, points);
                var expectedCount = Math.Min(5, width) * Math.Min(5, height);
                Assert(count == expectedCount, $"{width}x{height}: expected {expectedCount} samples, got {count}.");

                var unique = new HashSet<(int X, int Y)>();
                for (var index = 0; index < count; index++)
                {
                    var point = points[index];
                    Assert(
                        point.X >= roi.X && point.X < roi.Right &&
                        point.Y >= roi.Y && point.Y < roi.Bottom,
                        $"{width}x{height}: sample ({point.X},{point.Y}) is outside the ROI.");
                    Assert(
                        unique.Add((point.X, point.Y)),
                        $"{width}x{height}: duplicate sample ({point.X},{point.Y}).");
                }
            }
        }

        Console.WriteLine("PASS fast board samples are unique for 1..7 px ROIs");
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
