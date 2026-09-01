using System.Diagnostics;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Core.Domain;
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
    private static readonly TetrominoKind[] InitialQueue =
        [TetrominoKind.T, TetrominoKind.S, TetrominoKind.O, TetrominoKind.Z, TetrominoKind.I];

    private static async Task<PipelineResult> RunSteadyStatePipelineAsync(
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
        var completed = new TaskCompletionSource<PipelineResult>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        BoardObservation? board = null;
        TimeSpan boardLatency = TimeSpan.Zero;
        var initialQueueSeen = false;
        var transitioned = 0;
        var updateCount = 0;
        var changedAt = 0L;

        host.Updated += OnUpdated;
        var runTask = host.RunAsync(timeout.Token);
        try
        {
            await initialized.Task.WaitAsync(timeout.Token).ConfigureAwait(false);
            changedAt = Stopwatch.GetTimestamp();
            Volatile.Write(ref transitioned, 1);
            await window.Dispatcher.InvokeAsync(
                () =>
                {
                    SetFixtureQueue(window, ExpectedQueue, colors);
                    window.UpdateLayout();
                    window.InvalidateVisual();
                },
                DispatcherPriority.Render).Task.ConfigureAwait(false);

            return await completed.Task.WaitAsync(timeout.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (timeout.IsCancellationRequested)
        {
            throw new TimeoutException(
                $"The steady-state real-time pipeline did not finish within 8 seconds " +
                $"(initialNEXT={initialQueueSeen}, board={board is not null}, updates={updateCount}).");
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
                board = update.Board;
                boardLatency = update.CaptureToPublishLatency;
            }

            if (Volatile.Read(ref transitioned) == 0)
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

            if (update.Next is null || !QueueMatches(update.Next, ExpectedQueue) || board is null)
            {
                return;
            }

            Assert(update.Board is null, "Changed NEXT must be published before board recognition completes.");
            var changeToPublish = Stopwatch.GetElapsedTime(changedAt, Stopwatch.GetTimestamp());
            Assert(
                changeToPublish < TimeSpan.FromMilliseconds(100),
                $"SOZIT change-to-publish latency was {changeToPublish.TotalMilliseconds:F2} ms; expected < 100 ms.");
            Console.WriteLine(
                $"TRACE steadyQueue=SOZIT captureToPublish={update.CaptureToPublishLatency.TotalMilliseconds:F2}ms " +
                $"changeToPublish={changeToPublish.TotalMilliseconds:F2}ms");
            completed.TrySetResult(new PipelineResult(
                update.Next,
                board,
                update.CaptureToPublishLatency,
                boardLatency,
                Volatile.Read(ref updateCount)));
        }
    }

    private static bool QueueMatches(
        NextObservation observation,
        IReadOnlyList<TetrominoKind> expected) =>
        observation.Pieces.SequenceEqual(expected.Select(ToCellKind));

    private static void SetFixtureQueue(
        Window window,
        IReadOnlyList<TetrominoKind> queue,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        if (window.Content is not Canvas canvas)
        {
            throw new InvalidOperationException("The fixture content is not a Canvas.");
        }

        var nextElements = canvas.Children
            .OfType<FrameworkElement>()
            .Where(element => Canvas.GetLeft(element) >= 750)
            .ToArray();
        foreach (var element in nextElements)
        {
            canvas.Children.Remove(element);
        }

        for (var index = 0; index < queue.Count; index++)
        {
            DrawNextPiece(canvas, queue[index], colors[queue[index]], index);
        }
    }

    private static void PumpDispatcherUntilCompleted(Task task, TimeSpan timeout)
    {
        if (task.IsCompleted)
        {
            return;
        }

        var frame = new DispatcherFrame();
        var timedOut = false;
        var timer = new DispatcherTimer(DispatcherPriority.Send)
        {
            Interval = timeout,
        };
        timer.Tick += (_, _) =>
        {
            timedOut = true;
            timer.Stop();
            frame.Continue = false;
        };
        timer.Start();

        var dispatcher = Dispatcher.CurrentDispatcher;
        _ = task.ContinueWith(
            _ => dispatcher.BeginInvoke(
                DispatcherPriority.Send,
                new Action(() => frame.Continue = false)),
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
        Dispatcher.PushFrame(frame);
        timer.Stop();
        if (timedOut && !task.IsCompleted)
        {
            throw new TimeoutException("The dispatcher-pumped E2E task exceeded its timeout.");
        }
    }
}
