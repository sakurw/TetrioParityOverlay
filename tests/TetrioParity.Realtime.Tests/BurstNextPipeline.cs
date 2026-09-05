using System.Diagnostics;
using System.Windows;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Realtime.Tests;

internal static partial class Program
{
    private static readonly TetrominoKind[][] BurstQueues =
    [
        [TetrominoKind.S, TetrominoKind.O, TetrominoKind.Z, TetrominoKind.I, TetrominoKind.L],
        [TetrominoKind.O, TetrominoKind.Z, TetrominoKind.I, TetrominoKind.L, TetrominoKind.J],
        [TetrominoKind.Z, TetrominoKind.I, TetrominoKind.L, TetrominoKind.J, TetrominoKind.T],
        [TetrominoKind.I, TetrominoKind.L, TetrominoKind.J, TetrominoKind.T, TetrominoKind.S],
    ];

    private static async Task<PipelineResult> RunBurstPipelineAsync(
        nint handle,
        MinoColorProfile profile,
        Window window,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        SetFixtureQueue(window, InitialQueue, colors);
        PumpDispatcherUntilRendered(window, TimeSpan.FromSeconds(2));

        var classifier = new ColorPieceClassifier(profile);
        classifier.WarmPixelLookup();
        var state = new TetrioVisionSessionState();
        var nextRecognizer = new TetrioNextQueueRecognizer(classifier, state);
        var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
        var source = new GdiWindowFrameSource(handle, targetFramesPerSecond: 60);
        await using var host = new RealtimeAnalysisHost(source, nextRecognizer, boardRecognizer);

        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(8));
        var initialized = new TaskCompletionSource<bool>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        var boardTimestamps = new HashSet<long>();
        BoardObservation? board = null;
        TimeSpan boardLatency = TimeSpan.Zero;
        var initialQueueSeen = false;
        var activeTransition = -1;
        var completedTransitions = 0;
        var updateCount = 0;
        var changedAt = 0L;
        TaskCompletionSource<NextTransition>? transitionCompletion = null;

        host.Updated += OnUpdated;
        var runTask = host.RunAsync(timeout.Token);
        try
        {
            await initialized.Task.WaitAsync(timeout.Token).ConfigureAwait(false);
            NextTransition? lastTransition = null;
            for (var index = 0; index < BurstQueues.Length; index++)
            {
                var stepCompletion = new TaskCompletionSource<NextTransition>(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                var stepChangedAt = 0L;

                await window.Dispatcher.InvokeAsync(
                    () =>
                    {
                        stepChangedAt = Stopwatch.GetTimestamp();
                        Volatile.Write(ref changedAt, stepChangedAt);
                        Volatile.Write(ref transitionCompletion, stepCompletion);
                        Volatile.Write(ref activeTransition, index);
                        SetFixtureQueue(window, BurstQueues[index], colors);
                        window.UpdateLayout();
                        window.InvalidateVisual();
                    },
                    DispatcherPriority.Render).Task.ConfigureAwait(false);

                lastTransition = await stepCompletion.Task
                    .WaitAsync(timeout.Token)
                    .ConfigureAwait(false);
                Volatile.Write(ref transitionCompletion, null);

                if (index < BurstQueues.Length - 1)
                {
                    // Test stimulus only: keep draw starts roughly 100 ms apart.
                    // The production capture/recognition path has no fixed delay.
                    var remaining = TimeSpan.FromMilliseconds(100) -
                        Stopwatch.GetElapsedTime(stepChangedAt, Stopwatch.GetTimestamp());
                    if (remaining > TimeSpan.Zero)
                    {
                        await Task.Delay(remaining, timeout.Token).ConfigureAwait(false);
                    }
                }
            }

            if (lastTransition is null || board is null)
            {
                throw new InvalidOperationException("The burst pipeline did not retain its final observations.");
            }

            return new PipelineResult(
                lastTransition.Observation,
                board,
                lastTransition.CaptureToPublish,
                boardLatency,
                Volatile.Read(ref updateCount));
        }
        catch (OperationCanceledException) when (timeout.IsCancellationRequested)
        {
            throw new TimeoutException(
                $"The 100 ms NEXT burst did not finish within 8 seconds " +
                $"(initialNEXT={initialQueueSeen}, board={board is not null}, " +
                $"transitions={completedTransitions}/{BurstQueues.Length}, updates={updateCount}).");
        }
        finally
        {
            host.Updated -= OnUpdated;
            timeout.Cancel();
            await runTask.ConfigureAwait(false);
        }

        void OnUpdated(object? sender, RealtimeAnalysisUpdate update)
        {
            _ = sender;
            Interlocked.Increment(ref updateCount);
            if (update.Board is not null)
            {
                boardTimestamps.Add(update.SourceTimestampTicks);
                if (update.Board.Evidence != BoardEvidenceKind.HistoryLost)
                {
                    board = update.Board;
                    boardLatency = update.CaptureToPublishLatency;
                }
            }

            var transitionIndex = Volatile.Read(ref activeTransition);
            if (transitionIndex < 0)
            {
                if (update.Next is not null && QueueMatches(update.Next, InitialQueue))
                {
                    initialQueueSeen = true;
                }

                if (initialQueueSeen && board is not null)
                {
                    initialized.TrySetResult(true);
                }

                return;
            }

            var completion = Volatile.Read(ref transitionCompletion);
            if (completion is null || completion.Task.IsCompleted ||
                update.Next is null || !QueueMatches(update.Next, BurstQueues[transitionIndex]))
            {
                return;
            }

            Assert(update.Board is null, "Changed NEXT must be a separate early publication.");
            Assert(
                !boardTimestamps.Contains(update.SourceTimestampTicks),
                "Board recognition was published before NEXT for the same captured frame.");
            var changeToPublish = Stopwatch.GetElapsedTime(
                Volatile.Read(ref changedAt),
                Stopwatch.GetTimestamp());
            Assert(
                changeToPublish < TimeSpan.FromMilliseconds(100),
                $"NEXT burst transition {transitionIndex + 1} change-to-publish was " +
                $"{changeToPublish.TotalMilliseconds:F2} ms; expected < 100 ms. " +
                $"Capture-to-publish={update.CaptureToPublishLatency.TotalMilliseconds:F2} ms; " +
                $"capture-start offset={(changeToPublish - update.CaptureToPublishLatency).TotalMilliseconds:F2} ms; " +
                $"last board={boardLatency.TotalMilliseconds:F2} ms; updates={updateCount}.");
            Assert(
                update.CaptureToPublishLatency < TimeSpan.FromMilliseconds(100),
                $"NEXT burst transition {transitionIndex + 1} capture-to-publish was " +
                $"{update.CaptureToPublishLatency.TotalMilliseconds:F2} ms; expected < 100 ms.");

            if (completion.TrySetResult(new NextTransition(
                    update.Next,
                    update.CaptureToPublishLatency,
                    changeToPublish)))
            {
                Interlocked.Increment(ref completedTransitions);
                Console.WriteLine(
                    $"TRACE burst={transitionIndex + 1}/{BurstQueues.Length} " +
                    $"queue={string.Join(string.Empty, update.Next.Pieces)} " +
                    $"captureToPublish={update.CaptureToPublishLatency.TotalMilliseconds:F2}ms " +
                    $"changeToPublish={changeToPublish.TotalMilliseconds:F2}ms");
            }
        }
    }

    private sealed record NextTransition(
        NextObservation Observation,
        TimeSpan CaptureToPublish,
        TimeSpan ChangeToPublish);
}
