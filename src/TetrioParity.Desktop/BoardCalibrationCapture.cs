using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Desktop;

internal sealed record CaptureImageSize(int Width, int Height);

/// <summary>Copies one borrowed frame only on an explicit calibration request.</summary>
internal sealed class BoardCalibrationCapture(IFrameCaptureObserver boardObserver) : IFrameCaptureObserver
{
    private TaskCompletionSource<BitmapSource>? _pending;
    private volatile CaptureImageSize? _size;
    public CaptureImageSize? Size => _size;
    public event Action<BoardCalibrationCapture, CaptureImageSize>? SizeChanged;

    public async Task<BitmapSource> RequestImageAsync(CancellationToken cancellationToken)
    {
        var pending = new TaskCompletionSource<BitmapSource>(TaskCreationOptions.RunContinuationsAsynchronously);
        if (Interlocked.CompareExchange(ref _pending, pending, null) is not null)
            throw new InvalidOperationException("盤面指定用の画像を取得中です。");
        try { return await pending.Task.WaitAsync(cancellationToken).ConfigureAwait(false); }
        finally { Interlocked.CompareExchange(ref _pending, null, pending); }
    }

    public void CancelPending() => Interlocked.Exchange(ref _pending, null)?.TrySetCanceled();

    public void ObserveCapturedFrame(CapturedFrame frame)
    {
        boardObserver.ObserveCapturedFrame(frame);
        if (_size is not { } size || size.Width != frame.Width || size.Height != frame.Height)
        {
            _size = new(frame.Width, frame.Height);
            SizeChanged?.Invoke(this, _size);
        }
        var pending = Interlocked.Exchange(ref _pending, null);
        if (pending is null) return;
        try
        {
            var image = BitmapSource.Create(frame.Width, frame.Height, 96, 96, PixelFormats.Bgra32,
                null, frame.Bgra32.ToArray(), frame.Stride);
            image.Freeze(); // Never retain the capture pool's borrowed byte buffer.
            pending.TrySetResult(image);
        }
        catch (Exception exception) { pending.TrySetException(exception); }
    }
}
