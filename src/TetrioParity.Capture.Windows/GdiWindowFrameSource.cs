using System.Buffers;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Channels;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Capture.Windows;

/// <summary>
/// Captures the visible client area of a selected window into top-down BGRA32 frames.
/// The producer runs independently at the requested rate; a capacity-one channel drops
/// stale frames so recognition always receives the newest available image.
/// </summary>
public sealed class GdiWindowFrameSource : IFrameSource
{
    internal const int MaxConsecutiveCaptureFailures = 120;
    private readonly nint _window;
    private readonly int _targetFramesPerSecond;
    private readonly IFrameCaptureObserver? _captureObserver;
    private readonly CancellationTokenSource _disposeCancellation = new();
    private int _readerStarted;

    public GdiWindowFrameSource(
        nint window,
        int targetFramesPerSecond = 60,
        IFrameCaptureObserver? captureObserver = null)
    {
        if (window == 0 || !NativeMethods.IsWindow(window))
        {
            throw new ArgumentException("A valid top-level window handle is required.", nameof(window));
        }

        if (targetFramesPerSecond is < 15 or > 240)
        {
            throw new ArgumentOutOfRangeException(
                nameof(targetFramesPerSecond),
                "Capture rate must be between 15 and 240 fps.");
        }

        _window = window;
        _targetFramesPerSecond = targetFramesPerSecond;
        _captureObserver = captureObserver;
    }

    public async IAsyncEnumerable<CapturedFrame> ReadAllAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        if (Interlocked.Exchange(ref _readerStarted, 1) != 0)
        {
            throw new InvalidOperationException("A frame source supports one active reader.");
        }

        using var linkedCancellation = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken,
            _disposeCancellation.Token);
        var token = linkedCancellation.Token;
        var channel = Channel.CreateBounded<CapturedFrame>(
            new BoundedChannelOptions(1)
            {
                SingleReader = true,
                SingleWriter = true,
                AllowSynchronousContinuations = false,
                FullMode = BoundedChannelFullMode.DropOldest,
            },
            static droppedFrame => droppedFrame.Dispose());

        var producer = Task.Run(
            () => ProduceAsync(channel.Writer, token),
            CancellationToken.None);

        try
        {
            await foreach (var frame in channel.Reader.ReadAllAsync(token).ConfigureAwait(false))
            {
                yield return frame;
            }
        }
        finally
        {
            linkedCancellation.Cancel();
            try
            {
                await producer.ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
            }

            while (channel.Reader.TryRead(out var remainingFrame))
            {
                remainingFrame.Dispose();
            }

            Interlocked.Exchange(ref _readerStarted, 0);
        }
    }

    public ValueTask DisposeAsync()
    {
        _disposeCancellation.Cancel();
        _disposeCancellation.Dispose();
        return ValueTask.CompletedTask;
    }

    private async Task ProduceAsync(
        ChannelWriter<CapturedFrame> writer,
        CancellationToken cancellationToken)
    {
        Exception? completionError = null;
        try
        {
            using var surface = new GdiCaptureSurface();
            var intervalTicks = Math.Max(1L, Stopwatch.Frequency / _targetFramesPerSecond);
            var nextCaptureAt = Stopwatch.GetTimestamp();
            var consecutiveCaptureFailures = 0;

            while (!cancellationToken.IsCancellationRequested)
            {
                if (!NativeMethods.IsWindow(_window))
                {
                    throw new InvalidOperationException("The selected capture window no longer exists.");
                }

                if (NativeMethods.IsIconic(_window))
                {
                    throw new InvalidOperationException("The selected capture window is minimized.");
                }

                CapturedFrame frame;
                try
                {
                    frame = surface.Capture(_window);
                    consecutiveCaptureFailures = 0;
                }
                catch (Win32Exception exception)
                    when (!cancellationToken.IsCancellationRequested)
                {
                    consecutiveCaptureFailures++;
                    var windowExists = NativeMethods.IsWindow(_window);
                    var windowIsMinimized =
                        windowExists && NativeMethods.IsIconic(_window);
                    if (!ShouldRetryCaptureFailure(
                            consecutiveCaptureFailures,
                            windowExists,
                            windowIsMinimized))
                    {
                        if (!windowExists)
                        {
                            throw new InvalidOperationException(
                                "The selected capture window no longer exists.",
                                exception);
                        }

                        if (windowIsMinimized)
                        {
                            throw new InvalidOperationException(
                                "The selected capture window is minimized.",
                                exception);
                        }

                        throw new InvalidOperationException(
                            $"GDI capture failed {consecutiveCaptureFailures} consecutive times " +
                            $"(native error {exception.NativeErrorCode}).",
                            exception);
                    }

                    // BitBlt can transiently return false while the desktop compositor
                    // changes state without setting a meaningful Win32 error. Drop only
                    // that frame, recreate every cached GDI handle, and retry at the next
                    // normal capture interval.
                    surface.Reset();
                    nextCaptureAt = Stopwatch.GetTimestamp() + intervalTicks;
                    await Task.Delay(
                        TimeSpan.FromSeconds((double)intervalTicks / Stopwatch.Frequency),
                        cancellationToken).ConfigureAwait(false);
                    continue;
                }

                try
                {
                    _captureObserver?.ObserveCapturedFrame(frame);
                    if (!writer.TryWrite(frame))
                    {
                        frame.Dispose();
                    }
                }
                catch
                {
                    frame.Dispose();
                    throw;
                }

                nextCaptureAt += intervalTicks;
                var remainingTicks = nextCaptureAt - Stopwatch.GetTimestamp();
                if (remainingTicks <= 0)
                {
                    nextCaptureAt = Stopwatch.GetTimestamp();
                    continue;
                }

                await Task.Delay(
                    TimeSpan.FromSeconds((double)remainingTicks / Stopwatch.Frequency),
                    cancellationToken).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
        catch (Exception exception)
        {
            completionError = exception;
        }
        finally
        {
            writer.TryComplete(completionError);
        }
    }

    internal static bool ShouldRetryCaptureFailure(
        int consecutiveFailures,
        bool windowExists,
        bool windowIsMinimized) =>
        consecutiveFailures > 0 &&
        consecutiveFailures < MaxConsecutiveCaptureFailures &&
        windowExists &&
        !windowIsMinimized;

    private sealed class PooledFrameLease : IDisposable
    {
        private byte[]? _buffer;

        internal PooledFrameLease(int minimumLength) =>
            _buffer = ArrayPool<byte>.Shared.Rent(minimumLength);

        internal byte[] Buffer => _buffer ?? throw new ObjectDisposedException(nameof(PooledFrameLease));

        public void Dispose()
        {
            var buffer = Interlocked.Exchange(ref _buffer, null);
            if (buffer is not null)
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }
        }
    }
    private sealed class GdiCaptureSurface : IDisposable
    {
        private nint _desktopDc;
        private nint _memoryDc;
        private nint _bitmap;
        private nint _previousBitmap;
        private nint _bits;
        private int _width;
        private int _height;

        internal CapturedFrame Capture(nint window)
        {
            if (!NativeMethods.GetClientRect(window, out var client) ||
                client.Width <= 0 || client.Height <= 0)
            {
                throw new InvalidOperationException("The capture window has no drawable client area.");
            }

            var origin = new NativeMethods.NativePoint();
            if (!NativeMethods.ClientToScreen(window, ref origin))
            {
                throw new Win32Exception(
                    Marshal.GetLastWin32Error(),
                    "BitBlt failed while copying the target window.");
            }

            EnsureSize(client.Width, client.Height);
            // The causal timestamp is taken before BitBlt. An input arriving while
            // pixels are being copied cannot be proven visible in this frame and
            // is therefore deferred to the next capture.
            var captureStartedAtTicks = Stopwatch.GetTimestamp();
            if (!NativeMethods.BitBlt(
                    _memoryDc,
                    0,
                    0,
                    _width,
                    _height,
                    _desktopDc,
                    origin.X,
                    origin.Y,
                    NativeMethods.Srccopy | NativeMethods.Captureblt))
            {
                throw new Win32Exception();
            }

            // Capture completion is retained for diagnostics and end-to-end latency.
            // Boundary attribution uses the conservative capture-start timestamp.
            var captureCompletedAtTicks = Stopwatch.GetTimestamp();
            var stride = checked(_width * 4);
            var length = checked(stride * _height);
            var lease = new PooledFrameLease(length);
            try
            {
                Marshal.Copy(_bits, lease.Buffer, 0, length);
                return new CapturedFrame(
                    lease.Buffer.AsMemory(0, length),
                    _width,
                    _height,
                    stride,
                    captureStartedAtTicks,
                    captureCompletedAtTicks,
                    lease);
            }
            catch
            {
                lease.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            Reset();
        }

        internal void Reset()
        {
            ReleaseSizeDependentResources();
            if (_memoryDc != 0)
            {
                _ = NativeMethods.DeleteDC(_memoryDc);
                _memoryDc = 0;
            }

            if (_desktopDc != 0)
            {
                _ = NativeMethods.ReleaseDC(0, _desktopDc);
                _desktopDc = 0;
            }
        }

        private void EnsureSize(int width, int height)
        {
            if (_bitmap != 0 && width == _width && height == _height)
            {
                return;
            }

            ReleaseSizeDependentResources();
            _desktopDc = _desktopDc == 0 ? NativeMethods.GetDC(0) : _desktopDc;
            if (_desktopDc == 0)
            {
                throw new Win32Exception();
            }

            _memoryDc = _memoryDc == 0
                ? NativeMethods.CreateCompatibleDC(_desktopDc)
                : _memoryDc;
            if (_memoryDc == 0)
            {
                throw new Win32Exception();
            }

            var stride = checked(width * 4);
            var bitmapInfo = new NativeMethods.BitmapInfo
            {
                Header = new NativeMethods.BitmapInfoHeader
                {
                    Size = (uint)Marshal.SizeOf<NativeMethods.BitmapInfoHeader>(),
                    Width = width,
                    Height = -height,
                    Planes = 1,
                    BitCount = 32,
                    Compression = NativeMethods.BiRgb,
                    SizeImage = (uint)checked(stride * height),
                },
            };

            _bitmap = NativeMethods.CreateDIBSection(
                _desktopDc,
                in bitmapInfo,
                NativeMethods.DibRgbColors,
                out _bits,
                0,
                0);
            if (_bitmap == 0 || _bits == 0)
            {
                throw new Win32Exception();
            }

            _previousBitmap = NativeMethods.SelectObject(_memoryDc, _bitmap);
            if (_previousBitmap == 0 || _previousBitmap == -1)
            {
                throw new Win32Exception();
            }

            _width = width;
            _height = height;
        }

        private void ReleaseSizeDependentResources()
        {
            if (_memoryDc != 0 && _previousBitmap != 0 && _previousBitmap != -1)
            {
                _ = NativeMethods.SelectObject(_memoryDc, _previousBitmap);
            }

            if (_bitmap != 0)
            {
                _ = NativeMethods.DeleteObject(_bitmap);
            }

            _bitmap = 0;
            _previousBitmap = 0;
            _bits = 0;
            _width = 0;
            _height = 0;
        }
    }
}
