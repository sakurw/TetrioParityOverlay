using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Capture.Windows.Tests;

internal static class WindowCaptureAffinityTests
{
    internal static void Run(Window targetWindow, nint targetHandle, WindowTarget target)
    {
        var transform = PresentationSource.FromVisual(targetWindow)?.CompositionTarget?.TransformFromDevice
            ?? Matrix.Identity;
        var clientOrigin = transform.Transform(new Point(target.ClientScreenX, target.ClientScreenY));
        var overlay = new Window
        {
            Title = "Parity Capturable HUD Fixture",
            Width = 200,
            Height = 140,
            Left = clientOrigin.X + 190,
            Top = clientOrigin.Y + 140,
            WindowStartupLocation = WindowStartupLocation.Manual,
            WindowStyle = WindowStyle.None,
            AllowsTransparency = false,
            Background = new SolidColorBrush(Color.FromRgb(230, 0, 122)),
            Topmost = true,
            ShowInTaskbar = true,
            Content = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(230, 0, 122)),
            },
        };

        try
        {
            overlay.Show();
            overlay.Activate();
            overlay.UpdateLayout();
            PumpDispatcher(TimeSpan.FromMilliseconds(120));

            var overlayHandle = new WindowInteropHelper(overlay).Handle;
            Assert(
                WindowCaptureAffinity.TryAllow(overlayHandle, out var allowErrorCode),
                $"Setting WDA_NONE failed with Win32 error {allowErrorCode}.");
            Assert(
                WindowCaptureAffinity.TryGet(overlayHandle, out var affinity, out var getErrorCode),
                $"GetWindowDisplayAffinity failed with Win32 error {getErrorCode}.");
            Assert(affinity == 0, $"Expected WDA_NONE, got 0x{affinity:X8}.");
            PumpDispatcher(TimeSpan.FromMilliseconds(120));

            var samplePoint = overlay.PointToScreen(new Point(overlay.ActualWidth / 2, overlay.ActualHeight / 2));
            var sampleX = Math.Clamp(
                (int)Math.Round(samplePoint.X) - target.ClientScreenX,
                0,
                target.ClientWidth - 1);
            var sampleY = Math.Clamp(
                (int)Math.Round(samplePoint.Y) - target.ClientScreenY,
                0,
                target.ClientHeight - 1);

            using var captured = CaptureOneAsync(targetHandle).GetAwaiter().GetResult();
            var pixel = ReadPixel(captured, sampleX, sampleY);
            Assert(
                pixel.G > pixel.R + 40 && pixel.G > pixel.B + 40,
                $"Target-window capture was polluted by the capturable HUD; got {pixel}.");
            Console.WriteLine(
                $"PASS capture-affinity WDA_NONE sample={sampleX},{sampleY} targetIsolated={pixel}");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static async Task<CapturedFrame> CaptureOneAsync(nint handle)
    {
        await using var source = new GdiWindowFrameSource(handle, 60);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(3));
        await foreach (var frame in source.ReadAllAsync(timeout.Token))
        {
            return frame;
        }

        throw new InvalidOperationException("The capture source completed without a frame.");
    }

    private static CapturedPixel ReadPixel(CapturedFrame frame, int x, int y)
    {
        var offset = (y * frame.Stride) + (x * 4);
        var pixels = frame.Bgra32.Span;
        return new CapturedPixel(
            pixels[offset + 2],
            pixels[offset + 1],
            pixels[offset]);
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

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private readonly record struct CapturedPixel(byte R, byte G, byte B);
}
