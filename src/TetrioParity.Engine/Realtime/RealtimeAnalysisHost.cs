using System.Diagnostics;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Engine.Realtime;

/// <summary>
/// Connects a latest-frame source to independent recognizers. There is no debounce
/// timer or artificial delay: uncertain frames return null and the next captured
/// frame is evaluated immediately.
/// </summary>
public sealed class RealtimeAnalysisHost : IAsyncDisposable
{
    private readonly IFrameSource _frameSource;
    private readonly IPieceClassifier _pieceClassifier;
    private readonly IBoardRecognizer? _boardRecognizer;
    private readonly IHoldRecognizer? _holdRecognizer;
    private readonly AnalysisReducer _reducer;
    private readonly CancellationTokenSource _stopCancellation = new();
    private int _running;
    private long _frames, _nextCalls, _nextTicks, _holdCalls, _holdTicks, _boardCalls, _boardTicks, _rejectedContext;
    public RealtimeRecognitionDiagnostics Diagnostics => new(Interlocked.Read(ref _frames),
        Interlocked.Read(ref _nextCalls), Interlocked.Read(ref _nextTicks), Interlocked.Read(ref _holdCalls),
        Interlocked.Read(ref _holdTicks), Interlocked.Read(ref _boardCalls), Interlocked.Read(ref _boardTicks),
        Interlocked.Read(ref _rejectedContext));

    public RealtimeAnalysisHost(
        IFrameSource frameSource,
        IPieceClassifier pieceClassifier,
        IBoardRecognizer? boardRecognizer = null,
        AnalysisReducer? reducer = null,
        IHoldRecognizer? holdRecognizer = null)
    {
        _frameSource = frameSource ?? throw new ArgumentNullException(nameof(frameSource));
        _pieceClassifier = pieceClassifier ?? throw new ArgumentNullException(nameof(pieceClassifier));
        _boardRecognizer = boardRecognizer;
        _holdRecognizer = holdRecognizer;
        _reducer = reducer ?? new AnalysisReducer();
    }

    public event EventHandler<RealtimeAnalysisUpdate>? Updated;
    public event EventHandler<RealtimeFrameProcessed>? FrameProcessed;

    public async Task RunAsync(CancellationToken cancellationToken = default)
    {
        if (Interlocked.Exchange(ref _running, 1) != 0)
        {
            throw new InvalidOperationException("The real-time host is already running.");
        }

        using var linkedCancellation = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken,
            _stopCancellation.Token);
        var token = linkedCancellation.Token;

        try
        {
            await foreach (var frame in _frameSource.ReadAllAsync(token).ConfigureAwait(false))
            {
                using (frame)
                {
                    token.ThrowIfCancellationRequested();
                    Interlocked.Increment(ref _frames);
                    var started = Stopwatch.GetTimestamp();
                    var next = await _pieceClassifier
                        .ClassifyNextAsync(frame, token)
                        .ConfigureAwait(false);
                    Interlocked.Increment(ref _nextCalls);
                    Interlocked.Add(ref _nextTicks, Stopwatch.GetTimestamp() - started);
                    token.ThrowIfCancellationRequested();
                    if (next is not null && next.TimestampTicks != frame.TimestampTicks)
                    { RejectContext(); next = null; }
                    if (next is not null)
                    {
                        Publish(frame, board: null, next);
                    }

                    HoldObservation? hold = null;
                    if (_holdRecognizer is not null)
                    {
                        token.ThrowIfCancellationRequested();
                        started = Stopwatch.GetTimestamp();
                        hold = await _holdRecognizer.RecognizeHoldAsync(frame, token).ConfigureAwait(false);
                        Interlocked.Increment(ref _holdCalls);
                        Interlocked.Add(ref _holdTicks, Stopwatch.GetTimestamp() - started);
                        token.ThrowIfCancellationRequested();
                        if (hold is not null && (hold.TimestampTicks != frame.TimestampTicks ||
                            next is not null && (Foreign(next.SessionId, hold.SessionId) ||
                                Foreign(next.LayoutRevision, hold.LayoutRevision))))
                        { RejectContext(); hold = null; }
                        if (hold is not null) Publish(frame, board: null, next: null, hold);
                    }

                    if (_boardRecognizer is null)
                    {
                        token.ThrowIfCancellationRequested();
                        FrameProcessed?.Invoke(this, new(frame.TimestampTicks, frame.CaptureCompletedAtTicks));
                        continue;
                    }
                    token.ThrowIfCancellationRequested();
                    started = Stopwatch.GetTimestamp();
                    var board = await _boardRecognizer
                        .RecognizeAsync(frame, token)
                        .ConfigureAwait(false);
                    Interlocked.Increment(ref _boardCalls);
                    Interlocked.Add(ref _boardTicks, Stopwatch.GetTimestamp() - started);
                    token.ThrowIfCancellationRequested();
                    // Temporal board history may publish an older source time;
                    // it must still belong to this capture's known session.
                    if (board is not null && (next is not null && Foreign(next.SessionId, board.SessionId) ||
                        hold is not null && Foreign(hold.SessionId, board.SessionId)))
                    { RejectContext(); board = null; }
                    if (board is not null)
                    {
                        Publish(frame, board, next: null);
                    }
                    token.ThrowIfCancellationRequested();
                    FrameProcessed?.Invoke(this, new(frame.TimestampTicks, frame.CaptureCompletedAtTicks));
                }
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
        }
        finally
        {
            Interlocked.Exchange(ref _running, 0);
        }
    }

    private void Publish(
        CapturedFrame frame,
        BoardObservation? board,
        NextObservation? next,
        HoldObservation? hold = null)
    {
        AnalysisSnapshot? snapshot = board is not null
            ? _reducer.Reduce(new BoardObserved(board))
            : next is not null
                ? _reducer.Reduce(new NextObserved(next))
                : hold is not null ? _reducer.Reduce(new HoldObserved(hold)) : null;
        if (snapshot is null)
        {
            return;
        }

        if (snapshot.SyncState == SyncState.Mock)
        {
            snapshot = snapshot with { SyncState = SyncState.Tracking };
        }

        var publishedAt = Stopwatch.GetTimestamp();
        Updated?.Invoke(this, new RealtimeAnalysisUpdate(
            snapshot,
            board,
            next,
            frame.TimestampTicks,
            Stopwatch.GetElapsedTime(frame.TimestampTicks, publishedAt), hold));
    }

    private static bool Foreign(long left, long right) => left != 0 && right != 0 && left != right;
    private void RejectContext() => Interlocked.Increment(ref _rejectedContext);

    public async ValueTask DisposeAsync()
    {
        _stopCancellation.Cancel();
        await _frameSource.DisposeAsync().ConfigureAwait(false);
        _stopCancellation.Dispose();
    }
}
