using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using TetrioParity.Engine.Ports;

/// <summary>
/// Benchmark arrival workload, not a recognizer delay. The paced mode really
/// produces frames through a capacity-one DropOldest channel at nominal 60 Hz.
/// Reuses immutable pixels; no screen capture, rendering or pixel copy is timed.
/// </summary>
internal sealed class HoldVisionFrameSource : IFrameSource
{
    internal static readonly TimeSpan ArrivalPeriod = TimeSpan.FromSeconds(1d / 60);
    private readonly HoldVisionFixture _fixture;
    private readonly IFrameCaptureObserver _observer;
    private readonly int _frameCount;
    private readonly bool _paced;
    private readonly CancellationTokenSource _dispose = new();
    private int _started, _produced, _dropped, _released, _abandoned;

    internal HoldVisionFrameSource(HoldVisionFixture fixture, IFrameCaptureObserver observer, int frameCount, bool paced)
    {
        _fixture = fixture; _observer = observer; _frameCount = frameCount; _paced = paced;
        ArrivalTicks = new long[frameCount]; CaptureObserverTicks = new long[frameCount];
    }
    internal long LastDequeuedAtTicks { get; private set; }
    internal long[] ArrivalTicks { get; }
    internal long[] CaptureObserverTicks { get; }
    internal int Produced => Volatile.Read(ref _produced);
    internal int Dropped => Volatile.Read(ref _dropped);
    internal int Released => Volatile.Read(ref _released);
    internal int AbandonedOnStop => Volatile.Read(ref _abandoned);

    public async IAsyncEnumerable<CapturedFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken cancellationToken)
    {
        if (Interlocked.Exchange(ref _started, 1) != 0) throw new InvalidOperationException("Frame source is single-use.");
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _dispose.Token);
        var token = linked.Token;
        if (!_paced)
        {
            for (var index = 0; index < _frameCount; index++)
            {
                token.ThrowIfCancellationRequested();
                var frame = CreateFrame(index);
                LastDequeuedAtTicks = Stopwatch.GetTimestamp();
                yield return frame;
            }
            yield break;
        }
        var channel = Channel.CreateBounded<CapturedFrame>(new BoundedChannelOptions(1)
        {
            SingleReader = true, SingleWriter = true, AllowSynchronousContinuations = false,
            FullMode = BoundedChannelFullMode.DropOldest,
        }, frame => { Interlocked.Increment(ref _dropped); frame.Dispose(); });
        var producer = Task.Run(async () =>
        {
            Exception? failure = null;
            try
            {
                // PeriodicTimer rounds a constant 16.666 ms period to integral
                // milliseconds on this runtime. Follow absolute monotonic 60 Hz
                // deadlines instead, so that rounding does not accumulate.
                var origin = Stopwatch.GetTimestamp();
                long ordinal = 1;
                using var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(1));
                for (var index = 0; index < _frameCount; index++)
                {
                    var deadline = origin + (long)Math.Round(ordinal * (double)Stopwatch.Frequency / 60);
                    while (true)
                    {
                        token.ThrowIfCancellationRequested();
                        var remaining = deadline - Stopwatch.GetTimestamp();
                        if (remaining <= 0) break;
                        // Every early wake awaits another timer tick: no busy
                        // spin and no wait inside the host or recognizers.
                        timer.Period = TimeSpan.FromMilliseconds(Math.Max(1,
                            Math.Ceiling(remaining * 1000d / Stopwatch.Frequency)));
                        if (!await timer.WaitForNextTickAsync(token).ConfigureAwait(false)) return;
                    }
                    token.ThrowIfCancellationRequested();
                    var frame = CreateFrame(index);
                    if (!channel.Writer.TryWrite(frame))
                    { Interlocked.Increment(ref _abandoned); frame.Dispose(); }
                    // A late producer skips expired arrival deadlines. It does
                    // not invent catch-up frames or count missing timer slots
                    // as queue drops; only actual channel evictions are drops.
                    var elapsed = Stopwatch.GetTimestamp() - origin;
                    ordinal = Math.Max(ordinal + 1, (long)Math.Floor(elapsed * 60d / Stopwatch.Frequency) + 1);
                }
            }
            catch (Exception exception) { failure = exception; throw; }
            finally { channel.Writer.TryComplete(failure); }
        }, CancellationToken.None);
        try
        {
            await foreach (var frame in channel.Reader.ReadAllAsync(token).ConfigureAwait(false))
            {
                LastDequeuedAtTicks = Stopwatch.GetTimestamp();
                yield return frame;
            }
        }
        finally
        {
            linked.Cancel();
            try { await producer.ConfigureAwait(false); }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            while (channel.Reader.TryRead(out var abandoned))
            { Interlocked.Increment(ref _abandoned); abandoned.Dispose(); }
        }
    }

    private CapturedFrame CreateFrame(int index)
    {
        var arrival = Stopwatch.GetTimestamp();
        ArrivalTicks[index] = arrival;
        Interlocked.Increment(ref _produced);
        var frame = new CapturedFrame(_fixture.Pixels, HoldVisionFixture.Width, HoldVisionFixture.Height,
            HoldVisionFixture.Width * 4, arrival, arrival, new FrameLease(this));
        var started = Stopwatch.GetTimestamp();
        try
        {
            // Same pre-queue board-history observer used by the real GDI source.
            _observer.ObserveCapturedFrame(frame);
            CaptureObserverTicks[index] = Stopwatch.GetTimestamp() - started;
            return frame;
        }
        catch { frame.Dispose(); throw; }
    }
    public ValueTask DisposeAsync()
    { _dispose.Cancel(); _dispose.Dispose(); return ValueTask.CompletedTask; }
    private sealed class FrameLease(HoldVisionFrameSource owner) : IDisposable
    {
        private int _disposed;
        public void Dispose()
        { if (Interlocked.Exchange(ref _disposed, 1) == 0) Interlocked.Increment(ref owner._released); }
    }
}
