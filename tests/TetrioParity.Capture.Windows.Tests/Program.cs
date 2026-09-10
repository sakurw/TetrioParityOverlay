using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Capture.Windows.Tests;

internal static class Program
{
    [STAThread]
    private static int Main()
    {
        AssertCaptureFailureRetryPolicy();
        var window = new Window
        {
            Title = "Parity Capture Smoke Fixture",
            Width = 640,
            Height = 480,
            Topmost = true,
            WindowStartupLocation = WindowStartupLocation.CenterScreen,
            Background = new SolidColorBrush(Color.FromRgb(14, 24, 38)),
            Content = new System.Windows.Controls.Border
            {
                Margin = new Thickness(80),
                Background = new SolidColorBrush(Color.FromRgb(24, 210, 142)),
            },
        };
        Window? occluder = null;

        try
        {
            window.Show();
            window.Activate();
            window.UpdateLayout();
            PumpDispatcher(TimeSpan.FromMilliseconds(200));
            var handle = new WindowInteropHelper(window).Handle;

            var listed = WindowCatalog.FindVisible("Parity Capture Smoke Fixture");
            Assert(listed.Any(candidate => candidate.Handle == handle), "Window catalog did not find the fixture.");
            var target = listed.Single(candidate => candidate.Handle == handle);

            occluder = new Window
            {
                Title = "Parity Capture Occluder",
                Width = window.ActualWidth + 120,
                Height = window.ActualHeight + 120,
                Left = window.Left - 60,
                Top = window.Top - 60,
                Topmost = true,
                ShowInTaskbar = false,
                WindowStyle = WindowStyle.None,
                ResizeMode = ResizeMode.NoResize,
                Background = new SolidColorBrush(Color.FromRgb(230, 30, 45)),
            };
            occluder.Show();
            occluder.Activate();
            occluder.UpdateLayout();
            PumpDispatcher(TimeSpan.FromMilliseconds(200));

            var observer = new RecordingCaptureObserver();
            using var captured = CaptureOneAsync(handle, observer).GetAwaiter().GetResult();
            Assert(captured.Width >= 600 && captured.Height >= 400, "Unexpected client dimensions.");
            Assert(captured.Stride == captured.Width * 4, "Frame is not tightly packed BGRA32.");
            Assert(captured.Bgra32.Length >= captured.Stride * captured.Height, "Frame buffer is truncated.");
            Assert(captured.CaptureCompletedAtTicks >= captured.TimestampTicks &&
                   captured.CaptureCompletedAtTicks > 0,
                "Capture start/completion timestamps are invalid.");
            Assert(observer.Contains(captured.TimestampTicks),
                "The capture observer did not see the frame before delivery.");

            var pixels = captured.Bgra32.Span;
            var greenDominant = 0;
            var redDominant = 0;
            for (var offset = 0; offset < pixels.Length; offset += 4 * 97)
            {
                var blue = pixels[offset];
                var green = pixels[offset + 1];
                var red = pixels[offset + 2];
                if (green > red + 40 && green > blue + 40)
                {
                    greenDominant++;
                }

                if (red > green + 40 && red > blue + 40)
                {
                    redDominant++;
                }
            }

            Assert(greenDominant > 10, "Captured pixels do not contain the rendered fixture color.");
            Assert(redDominant < 10, "Capture contains pixels from the window covering the target.");
            occluder.Close();
            occluder = null;
            PumpDispatcher(TimeSpan.FromMilliseconds(100));
            Console.WriteLine(
                $"PASS capture={captured.Width}x{captured.Height} stride={captured.Stride} " +
                $"greenSamples={greenDominant} occluderRedSamples={redDominant}");
            WindowCaptureAffinityTests.Run(window, handle, target);
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"FAIL {exception}");
            return 1;
        }
        finally
        {
            occluder?.Close();
            window.Close();
        }
    }

    private static void AssertCaptureFailureRetryPolicy()
    {
        Assert(
            GdiWindowFrameSource.ShouldRetryCaptureFailure(
                1,
                windowExists: true,
                windowIsMinimized: false),
            "A first transient capture failure was not retried.");
        Assert(
            GdiWindowFrameSource.ShouldRetryCaptureFailure(
                GdiWindowFrameSource.MaxConsecutiveCaptureFailures - 1,
                windowExists: true,
                windowIsMinimized: false),
            "The bounded retry window ended one attempt too early.");
        Assert(
            !GdiWindowFrameSource.ShouldRetryCaptureFailure(
                GdiWindowFrameSource.MaxConsecutiveCaptureFailures,
                windowExists: true,
                windowIsMinimized: false),
            "Persistent capture failure retried without a bound.");
        Assert(
            !GdiWindowFrameSource.ShouldRetryCaptureFailure(
                1,
                windowExists: false,
                windowIsMinimized: false),
            "A destroyed target window entered transient retry.");
        Assert(
            !GdiWindowFrameSource.ShouldRetryCaptureFailure(
                1,
                windowExists: true,
                windowIsMinimized: true),
            "A minimized target window entered transient retry.");
        Console.WriteLine(
            $"PASS capture transient retry policy max=" +
            $"{GdiWindowFrameSource.MaxConsecutiveCaptureFailures}");
    }

    private static void PumpDispatcher(TimeSpan duration)
    {
        var frame = new DispatcherFrame();
        var timer = new DispatcherTimer(DispatcherPriority.ApplicationIdle)
        {
            Interval = duration,
        };
        timer.Tick += (_, _) =>
        {
            timer.Stop();
            frame.Continue = false;
        };
        timer.Start();
        Dispatcher.PushFrame(frame);
    }
    private static async Task<CapturedFrame> CaptureOneAsync(
        nint handle,
        IFrameCaptureObserver observer)
    {
        await using var source = new GdiWindowFrameSource(handle, 60, observer);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(3));
        await foreach (var frame in source.ReadAllAsync(timeout.Token))
        {
            return frame;
        }

        throw new InvalidOperationException("The capture source completed without a frame.");
    }

    private sealed class RecordingCaptureObserver : IFrameCaptureObserver
    {
        private readonly object _gate = new();
        private readonly HashSet<long> _timestamps = [];

        public void ObserveCapturedFrame(CapturedFrame frame)
        {
            lock (_gate)
            {
                _timestamps.Add(frame.TimestampTicks);
            }
        }

        internal bool Contains(long timestampTicks)
        {
            lock (_gate)
            {
                return _timestamps.Contains(timestampTicks);
            }
        }
    }
    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
