using System.Runtime.CompilerServices;
using System.Threading.Channels;
using TetrioParity.Desktop.Live;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;

namespace TetrioParity.Desktop.Tests;

internal static class LiveLifecycleFailureTests
{
    internal static void Run()
    {
        FinallyFailuresDoNotSkipCleanupOrReset().GetAwaiter().GetResult();
        FinalNotificationFailureIsReportedAfterCleanup().GetAwaiter().GetResult();
        PublicStopPreservesCallbackFailure().GetAwaiter().GetResult();
        StartupStopPreservesCallbackFailureDuringRollback().GetAwaiter().GetResult();
        Console.WriteLine("PASS live lifecycle failures: cancellation/notifications/cleanup aggregation, public Stop and restart");
    }

    private static async Task FinallyFailuresDoNotSkipCleanupOrReset()
    {
        var lifecycle = new LiveSessionLifecycle();
        var fixture = new Fixture { ThrowOnInputDispose = true };
        using var cancellation = new CancellationTokenSource();
        using var registration = cancellation.Token.Register(() => throw new InvalidOperationException("cancel-callback"));
        var notified = new List<LiveSessionPhase>();
        Action<LiveAnalysisState> throwing = state =>
        {
            if (state.Phase == LiveSessionPhase.Stopping) throw new InvalidOperationException("stopping-subscriber");
            if (state.Phase == LiveSessionPhase.Faulted) throw new InvalidOperationException("final-subscriber");
        };
        lifecycle.Changed += throwing;
        lifecycle.Changed += state => notified.Add(state.Phase);
        var running = lifecycle.RunAsync(fixture.Host, fixture.Input, fixture.Decisions, cancellation,
            Consume, () => { fixture.BeforeRelease++; throw new InvalidOperationException("before-disposal"); });
        await fixture.WaitStarted();
        fixture.Input.Complete();
        var completion = await running.WaitAsync(TimeSpan.FromSeconds(3));
        foreach (var marker in new[] { "予期せず終了", "cancel-callback", "stopping-subscriber", "before-disposal", "dispose-input", "final-subscriber" })
            Require(completion.Failure?.ToString().Contains(marker, StringComparison.Ordinal) == true, $"Lost failure: {marker}");
        fixture.AssertDisposed();
        Require(notified.SequenceEqual(new[] { LiveSessionPhase.Running, LiveSessionPhase.Stopping, LiveSessionPhase.Faulted }),
            "A failing subscriber blocked another lifecycle notification.");

        lifecycle.Changed -= throwing;
        var second = new Fixture();
        var restarted = lifecycle.RunAsync(second.Host, second.Input, second.Decisions, new CancellationTokenSource(),
            Consume, () => second.BeforeRelease++);
        lifecycle.RequestStop();
        var restartedCompletion = await restarted.WaitAsync(TimeSpan.FromSeconds(3));
        Require(restartedCompletion.Failure is null, "Cleanup failure poisoned the lifecycle running flag or next failure result.");
        second.AssertDisposed();
    }

    private static async Task FinalNotificationFailureIsReportedAfterCleanup()
    {
        var lifecycle = new LiveSessionLifecycle();
        var fixture = new Fixture();
        lifecycle.Changed += state =>
        {
            if (state.Phase != LiveSessionPhase.Stopped) return;
            fixture.AssertDisposed();
            throw new InvalidOperationException("stopped-subscriber");
        };
        var running = lifecycle.RunAsync(fixture.Host, fixture.Input, fixture.Decisions, new CancellationTokenSource(),
            Consume, () => fixture.BeforeRelease++);
        lifecycle.RequestStop();
        var completion = await running.WaitAsync(TimeSpan.FromSeconds(3));
        Require(completion.Failure?.Message == "stopped-subscriber", "Final notification failure escaped or disappeared.");
        fixture.AssertDisposed();
    }

    private static async Task PublicStopPreservesCallbackFailure()
    {
        foreach (var startup in new[] { false, true })
        {
            var fixture = new Fixture();
            var controller = new LiveAnalysisController(() => new(fixture.Host, fixture.Input, fixture.Decisions, null, 1, 0, true),
                action => action());
            CancellationTokenRegistration registration = default;
            Task<LiveSessionCompletion> running;
            if (startup)
            {
                var started = await controller.StartAsync(new(_ => Task.FromResult(new LiveSessionCapture(fixture.Host, new())),
                    token =>
                    {
                        registration = token.Register(() => throw new InvalidOperationException("public-stop-callback"));
                        return Task.FromResult<IInputSource>(fixture.Input);
                    }, () => fixture.Decisions, BeforeRelease: () => fixture.BeforeRelease++));
                running = started.Completion;
            }
            else
            {
                var cancellation = new CancellationTokenSource();
                registration = cancellation.Token.Register(() => throw new InvalidOperationException("public-stop-callback"));
                running = controller.RunAsync(fixture.Host, fixture.Input, fixture.Decisions, cancellation, () => fixture.BeforeRelease++);
            }
            try
            {
                await fixture.WaitStarted();
                controller.RequestStop();
                await controller.StopAsync().WaitAsync(TimeSpan.FromSeconds(3));
                var completion = await running;
                Require(completion.Failure?.ToString().Contains("public-stop-callback", StringComparison.Ordinal) == true,
                    $"Public Stop lost its callback failure (startup={startup}).");
                fixture.AssertDisposed();
                Require(!controller.IsActive && controller.State.Phase == LiveSessionPhase.Faulted, "Public Stop left the session active.");
            }
            finally { registration.Dispose(); }
        }
    }

    private static async Task StartupStopPreservesCallbackFailureDuringRollback()
    {
        var fixture = new Fixture();
        var controller = new LiveAnalysisController(() => new(null, null, null, null, 1, 0, false), action => action());
        var inputAcquiring = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var starting = controller.StartAsync(new(_ => Task.FromResult(new LiveSessionCapture(fixture.Host, new())),
            async token =>
            {
                using var registration = token.Register(() => throw new InvalidOperationException("startup-stop-callback"));
                inputAcquiring.SetResult();
                await Task.Delay(Timeout.InfiniteTimeSpan, token);
                return fixture.Input;
            }, () => fixture.Decisions));
        await inputAcquiring.Task.WaitAsync(TimeSpan.FromSeconds(3));
        var stopping = controller.StopAsync();
        Exception? observed = null;
        try { await starting.WaitAsync(TimeSpan.FromSeconds(3)); }
        catch (Exception failure) { observed = failure; }
        await stopping.WaitAsync(TimeSpan.FromSeconds(3));
        Require(observed is AggregateException && observed.ToString().Contains("startup-stop-callback", StringComparison.Ordinal),
            "Startup cancellation swallowed its callback error or skipped rollback.");
        Require(fixture.Frames.Disposals == 1 && fixture.Input.Disposals == 0 && !controller.IsActive,
            "Partial startup cancellation released the wrong resources.");
        // These resources were never acquired by startup.
        await fixture.Input.DisposeAsync();
        await fixture.Decisions.DisposeAsync();
    }

    private static async Task Consume(IInputSource input, CancellationToken token)
    {
        await foreach (var _ in input.ReadAllAsync(token)) { }
    }
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }

    private sealed class Fixture
    {
        internal readonly Frames Frames = new();
        internal readonly Input Input = new();
        internal readonly LatestDecisionAnalysisCoordinator Decisions = new();
        internal readonly RealtimeAnalysisHost Host;
        internal int BeforeRelease;
        internal bool ThrowOnInputDispose { set => Input.ThrowOnDispose = value; }
        internal Fixture() => Host = new(Frames, new NoNext());
        internal async Task WaitStarted() => await Task.WhenAll(Frames.Started.Task, Input.Started.Task).WaitAsync(TimeSpan.FromSeconds(3));
        internal void AssertDisposed()
        {
            Require(Frames.Disposals == 1 && Input.Disposals == 1 && BeforeRelease == 1, "Cleanup leaked or double-disposed a resource.");
            try { Decisions.Invalidate(7, 0, 0, "disposed-check"); }
            catch (ObjectDisposedException) { return; }
            throw new InvalidOperationException("Decision cleanup was skipped.");
        }
    }

    private sealed class Frames : IFrameSource
    {
        internal TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal int Disposals;
        private bool _exited;
        public async IAsyncEnumerable<CapturedFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken token)
        {
            Started.TrySetResult();
            try { await Task.Delay(Timeout.InfiniteTimeSpan, token); }
            finally { _exited = true; }
            yield break;
        }
        public ValueTask DisposeAsync()
        {
            Require(!Started.Task.IsCompleted || _exited, "Capture disposal raced its consumer.");
            Disposals++; return ValueTask.CompletedTask;
        }
    }
    private sealed class Input : IInputSource
    {
        private readonly Channel<InputSignal> _events = Channel.CreateUnbounded<InputSignal>();
        internal TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal int Disposals;
        internal bool ThrowOnDispose;
        private bool _exited;
        internal void Complete() => _events.Writer.TryComplete();
        public async IAsyncEnumerable<InputSignal> ReadAllAsync([EnumeratorCancellation] CancellationToken token)
        {
            Started.TrySetResult();
            try { await foreach (var signal in _events.Reader.ReadAllAsync(token)) yield return signal; }
            finally { _exited = true; }
        }
        public ValueTask DisposeAsync()
        {
            Require(!Started.Task.IsCompleted || _exited, "Input disposal raced its consumer.");
            Disposals++;
            if (ThrowOnDispose) throw new InvalidOperationException("dispose-input");
            return ValueTask.CompletedTask;
        }
    }
    private sealed class NoNext : IPieceClassifier
    {
        public ValueTask<NextObservation?> ClassifyNextAsync(CapturedFrame frame, CancellationToken cancellationToken) =>
            ValueTask.FromResult<NextObservation?>(null);
    }
}
