using System.Diagnostics;
using System.Runtime.CompilerServices;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Realtime.Tests;

internal static partial class Program
{
    private static async Task AssertHostPublishesNextBeforeBoardAsync()
    {
        var board = new GateBoardRecognizer();
        await using var host = new RealtimeAnalysisHost(
            new SingleFrameSource(),
            new ImmediateNextClassifier(),
            board);
        var nextPublished = new TaskCompletionSource<bool>(
            TaskCreationOptions.RunContinuationsAsynchronously);

        host.Updated += (_, update) =>
        {
            if (update.Next is not null)
            {
                nextPublished.TrySetResult(!board.HasEntered);
            }
        };

        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(2));
        var runTask = host.RunAsync(timeout.Token);
        var publishedBeforeBoard = await nextPublished.Task
            .WaitAsync(timeout.Token)
            .ConfigureAwait(false);
        Assert(publishedBeforeBoard, "The board recognizer was called before NEXT was published.");
        await board.Entered.WaitAsync(timeout.Token).ConfigureAwait(false);
        board.Release();
        await runTask.WaitAsync(timeout.Token).ConfigureAwait(false);
        Console.WriteLine("PASS host publishes NEXT before entering gated board recognition");
    }

    private sealed class SingleFrameSource : IFrameSource
    {
        public async IAsyncEnumerable<CapturedFrame> ReadAllAsync(
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            yield return new CapturedFrame(
                new byte[4],
                1,
                1,
                4,
                Stopwatch.GetTimestamp());
            await Task.CompletedTask;
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class ImmediateNextClassifier : IPieceClassifier
    {
        public ValueTask<NextObservation?> ClassifyNextAsync(
            CapturedFrame frame,
            CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return ValueTask.FromResult<NextObservation?>(new NextObservation(
                [CellKind.I],
                1.0,
                frame.TimestampTicks,
                "ordering-test"));
        }
    }

    private sealed class GateBoardRecognizer : IBoardRecognizer
    {
        private readonly TaskCompletionSource _entered = new(
            TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly TaskCompletionSource _release = new(
            TaskCreationOptions.RunContinuationsAsynchronously);
        private int _hasEntered;

        internal bool HasEntered => Volatile.Read(ref _hasEntered) != 0;

        internal Task Entered => _entered.Task;

        internal void Release() => _release.TrySetResult();

        public async ValueTask<BoardObservation?> RecognizeAsync(
            CapturedFrame frame,
            CancellationToken cancellationToken)
        {
            _ = frame;
            Interlocked.Exchange(ref _hasEntered, 1);
            _entered.TrySetResult();
            await _release.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            return null;
        }
    }
}
