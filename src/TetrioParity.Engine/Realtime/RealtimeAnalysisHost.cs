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
    private readonly AnalysisReducer _reducer;
    private readonly CancellationTokenSource _stopCancellation = new();
    private int _running;

    public RealtimeAnalysisHost(
        IFrameSource frameSource,
        IPieceClassifier pieceClassifier,
        IBoardRecognizer? boardRecognizer = null,
        AnalysisReducer? reducer = null)
    {
        _frameSource = frameSource ?? throw new ArgumentNullException(nameof(frameSource));
        _pieceClassifier = pieceClassifier ?? throw new ArgumentNullException(nameof(pieceClassifier));
        _boardRecognizer = boardRecognizer;
        _reducer = reducer ?? new AnalysisReducer();
    }

    public event EventHandler<RealtimeAnalysisUpdate>? Updated;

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

                    var next = await _pieceClassifier
                        .ClassifyNextAsync(frame, token)
                        .ConfigureAwait(false);
                    if (next is not null)
                    {
                        Publish(frame, board: null, next);
                    }

                    if (_boardRecognizer is null)
                    {
                        continue;
                    }

                    var board = await _boardRecognizer
                        .RecognizeAsync(frame, token)
                        .ConfigureAwait(false);
                    if (board is not null)
                    {
                        Publish(frame, board, next: null);
                    }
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
        NextObservation? next)
    {
        AnalysisSnapshot? snapshot = board is not null
            ? _reducer.Reduce(new BoardObserved(board))
            : next is not null
                ? _reducer.Reduce(new NextObserved(next))
                : null;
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
            Stopwatch.GetElapsedTime(frame.TimestampTicks, publishedAt)));
    }

    public async ValueTask DisposeAsync()
    {
        _stopCancellation.Cancel();
        await _frameSource.DisposeAsync().ConfigureAwait(false);
        _stopCancellation.Dispose();
    }
}
