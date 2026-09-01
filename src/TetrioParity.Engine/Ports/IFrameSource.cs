namespace TetrioParity.Engine.Ports;

/// <summary>
/// Transport-neutral BGRA frame. Native D3D/OpenCV objects must stay inside adapters.
/// </summary>
public sealed record CapturedFrame(
    ReadOnlyMemory<byte> Bgra32,
    int Width,
    int Height,
    int Stride,
    long TimestampTicks,
    long CaptureCompletedAtTicks = 0) : IDisposable
{
    private IDisposable? _lease;

    public CapturedFrame(
        ReadOnlyMemory<byte> bgra32,
        int width,
        int height,
        int stride,
        long timestampTicks,
        IDisposable lease)
        : this(bgra32, width, height, stride, timestampTicks)
    {
        _lease = lease ?? throw new ArgumentNullException(nameof(lease));
    }

    public CapturedFrame(
        ReadOnlyMemory<byte> bgra32,
        int width,
        int height,
        int stride,
        long captureStartedAtTicks,
        long captureCompletedAtTicks,
        IDisposable lease)
        : this(
            bgra32,
            width,
            height,
            stride,
            captureStartedAtTicks,
            captureCompletedAtTicks)
    {
        _lease = lease ?? throw new ArgumentNullException(nameof(lease));
    }

    public void Dispose() => Interlocked.Exchange(ref _lease, null)?.Dispose();
}

public interface IFrameSource : IAsyncDisposable
{
    IAsyncEnumerable<CapturedFrame> ReadAllAsync(CancellationToken cancellationToken);
}
/// <summary>
/// Receives a borrowed frame synchronously before the latest-frame queue can drop it.
/// Implementations must not retain the pixel memory after the call returns.
/// </summary>
public interface IFrameCaptureObserver
{
    void ObserveCapturedFrame(CapturedFrame frame);
}