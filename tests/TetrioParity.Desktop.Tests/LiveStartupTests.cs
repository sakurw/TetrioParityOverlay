using System.Runtime.CompilerServices;
using System.Threading.Channels;
using TetrioParity.Desktop.Live;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Planning;
using TetrioParity.Tetrio.Vision;

namespace TetrioParity.Desktop.Tests;

internal static class LiveStartupTests
{
    internal static void Run()
    {
        PartialFailuresRollbackInReverseOrder().GetAwaiter().GetResult();
        StopWaitsForLateCaptureAndPreventsFurtherAcquisition().GetAwaiter().GetResult();
        CancellationDuringInputRollsBackCapture().GetAwaiter().GetResult();
        SuccessfulHandoffHasOneDisposalOwner().GetAwaiter().GetResult();
        RollbackContinuesAfterDisposalFailure().GetAwaiter().GetResult();
        Console.WriteLine("PASS live startup: acquisition failure/cancellation rollback, stop during startup, single lifecycle disposal owner");
    }

    private static async Task PartialFailuresRollbackInReverseOrder()
    {
        foreach (var failure in new[] { "capture", "input", "decisions", "initialize" })
        {
            var harness = new Harness(failure);
            var caught = await Failure(harness.Controller.StartAsync(harness.Factories));
            Require(caught.ToString().Contains(failure, StringComparison.Ordinal), $"Original {failure} error was lost.");
            Require(!harness.Controller.IsActive && harness.Runtime.LiveHost is null && harness.Runtime.LiveInputSource is null &&
                harness.Runtime.DecisionCoordinator is null && harness.Runtime.BoardTracker is null,
                $"{failure} retained partially initialized application state.");
            Require(harness.Frames.Disposals == (failure == "capture" ? 0 : 1), $"{failure} capture ownership drifted.");
            Require(harness.Input.Disposals == (failure is "decisions" or "initialize" ? 1 : 0), $"{failure} input ownership drifted.");
            if (failure is "decisions" or "initialize")
                Require(harness.Events.IndexOf("dispose-input") < harness.Events.IndexOf("dispose-capture"), "Rollback did not reverse acquisition.");
            if (harness.Decisions is not null) RequireDisposed(harness.Decisions);
            Require(!harness.Frames.Started.Task.IsCompleted && !harness.Input.Started.Task.IsCompleted,
                "A consumer ran before startup successfully handed off ownership.");
            await harness.Controller.CloseAsync().WaitAsync(TimeSpan.FromSeconds(3));
        }
    }

    private static async Task StopWaitsForLateCaptureAndPreventsFurtherAcquisition()
    {
        var harness = new Harness();
        var captureStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnCapture = new TaskCompletionSource<LiveSessionCapture>(TaskCreationOptions.RunContinuationsAsynchronously);
        var factories = harness.Factories with { Capture = _ => { captureStarted.SetResult(); return returnCapture.Task; } };
        var starting = harness.Controller.StartAsync(factories);
        await captureStarted.Task;
        var closing = harness.Controller.CloseAsync();
        Require(!closing.IsCompleted && harness.Controller.IsActive, "Close abandoned an in-flight resource acquisition.");
        returnCapture.SetResult(harness.NewCapture());
        Require(await Failure(starting) is OperationCanceledException, "Startup stop was not cancellation.");
        await closing.WaitAsync(TimeSpan.FromSeconds(3));
        Require(harness.Frames.Disposals == 1 && !harness.Events.Contains("acquire-input") && harness.Input.Disposals == 0,
            "A late capture escaped rollback or input started after cancellation.");
        var second = new Harness();
        var restarted = await harness.Controller.StartAsync(second.Factories);
        await harness.Controller.StopAsync().WaitAsync(TimeSpan.FromSeconds(3));
        Require((await restarted.Completion).Failure is null && second.Frames.Disposals == 1 && second.Input.Disposals == 1,
            "A cancelled startup poisoned a later successful start.");
    }

    private static async Task CancellationDuringInputRollsBackCapture()
    {
        var harness = new Harness();
        var inputStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var factories = harness.Factories with { Input = async token =>
        {
            inputStarted.SetResult();
            await new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously).Task.WaitAsync(token);
            return harness.Input;
        } };
        var starting = harness.Controller.StartAsync(factories);
        await inputStarted.Task;
        harness.Controller.RequestStop();
        Require(await Failure(starting) is OperationCanceledException && harness.Frames.Disposals == 1 && harness.Input.Disposals == 0,
            "Cancellation during input acquisition leaked capture or disposed an unreturned input.");
        await harness.Controller.StopAsync().WaitAsync(TimeSpan.FromSeconds(3));
    }

    private static async Task SuccessfulHandoffHasOneDisposalOwner()
    {
        foreach (var failInput in new[] { false, true })
        {
            var harness = new Harness();
            var started = await harness.Controller.StartAsync(harness.Factories);
            Require(ReferenceEquals(harness.Runtime.LiveHost, started.Host) && ReferenceEquals(harness.Runtime.LiveInputSource, harness.Input) &&
                harness.Runtime.PieceFlowHistory is not null, "Application owner did not publish initialized resources.");
            if (failInput)
            {
                await harness.Input.Started.Task.WaitAsync(TimeSpan.FromSeconds(3));
                await harness.Frames.Started.Task.WaitAsync(TimeSpan.FromSeconds(3));
                harness.Input.Complete();
            }
            else { harness.Controller.RequestStop(); harness.Controller.RequestStop(); }
            var completion = await started.Completion.WaitAsync(TimeSpan.FromSeconds(3));
            Require((completion.Failure is not null) == failInput, "Running input failure was misclassified.");
            Require(harness.Frames.Disposals == 1 && harness.Input.Disposals == 1 && harness.BeforeRelease == 1,
                "Startup and lifecycle both disposed a transferred resource.");
            Require(harness.Runtime.LiveHost is null && harness.Runtime.LiveInputSource is null &&
                harness.Runtime.DecisionCoordinator is null && harness.Runtime.PieceFlowHistory is null &&
                harness.Runtime.Snapshot?.SyncState == SyncState.Suspended,
                "Completion was published before application state teardown.");
            RequireDisposed(harness.Decisions!);
            await harness.Controller.CloseAsync();
            Require(harness.Frames.Disposals == 1 && harness.Input.Disposals == 1, "Close disposed a finished session twice.");
        }
    }

    private static async Task RollbackContinuesAfterDisposalFailure()
    {
        var harness = new Harness("decisions"); harness.Input.ThrowOnDispose = true;
        var error = await Failure(harness.Controller.StartAsync(harness.Factories));
        Require(error is AggregateException aggregate && aggregate.InnerExceptions.Count == 2 &&
            error.ToString().Contains("decisions", StringComparison.Ordinal) && error.ToString().Contains("dispose-input-failed", StringComparison.Ordinal),
            "Rollback hid a startup or cleanup failure.");
        Require(harness.Input.Disposals == 1 && harness.Frames.Disposals == 1 && !harness.Controller.IsActive,
            "A failed input disposal prevented capture release.");
    }

    private static async Task<Exception> Failure(Task task)
    {
        try { await task.WaitAsync(TimeSpan.FromSeconds(3)); }
        catch (Exception failure) when (failure is not TimeoutException) { return failure; }
        throw new InvalidOperationException("Expected startup failure.");
    }
    private static void RequireDisposed(LatestDecisionAnalysisCoordinator decisions)
    {
        try { decisions.Invalidate(7, 0, 0, "after-disposal"); }
        catch (ObjectDisposedException) { return; }
        throw new InvalidOperationException("Decision coordinator was not disposed.");
    }
    private static void Require(bool value, string message) { if (!value) throw new InvalidOperationException(message); }

    private sealed class Harness
    {
        internal readonly List<string> Events = [];
        internal readonly LiveAnalysisRuntime Runtime = new();
        internal readonly Frames Frames;
        internal readonly Input Input;
        internal readonly LiveAnalysisController Controller;
        internal readonly LiveSessionFactories Factories;
        internal LatestDecisionAnalysisCoordinator? Decisions;
        internal int BeforeRelease;

        internal Harness(string? failure = null)
        {
            Frames = new(Events); Input = new(Events);
            var initializationFailure = failure == "initialize";
            Controller = new(() => new(Runtime.LiveHost, Runtime.LiveInputSource, Runtime.DecisionCoordinator,
                Runtime.VisionSessionState, Runtime.LiveVisionSessionId, Runtime.LiveResetAtTicks, Runtime.BoardTracker is not null),
                action => action(), Runtime, () => new(7, PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview)),
                action =>
                {
                    action();
                    if (initializationFailure) { initializationFailure = false; throw new InvalidOperationException("initialize"); }
                    return Task.CompletedTask;
                });
            Factories = new(_ =>
                {
                    Events.Add("acquire-capture");
                    if (failure == "capture") throw new InvalidOperationException("capture");
                    return Task.FromResult(NewCapture());
                }, _ =>
                {
                    Events.Add("acquire-input");
                    if (failure == "input") throw new InvalidOperationException("input");
                    return Task.FromResult<IInputSource>(Input);
                }, () =>
                {
                    Events.Add("acquire-decisions");
                    if (failure == "decisions") throw new InvalidOperationException("decisions");
                    return Decisions = new();
                }, BeforeRelease: () => BeforeRelease++);
        }
        internal LiveSessionCapture NewCapture() => new(new RealtimeAnalysisHost(Frames, new NoNext()), new TetrioVisionSessionState());
    }

    private sealed class Frames(List<string> events) : IFrameSource
    {
        internal TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal int Disposals;
        private bool _exited;
        public async IAsyncEnumerable<CapturedFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken token)
        {
            Started.TrySetResult();
            try { await new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously).Task.WaitAsync(token); }
            finally { _exited = true; }
            yield break;
        }
        public ValueTask DisposeAsync()
        {
            Require(!Started.Task.IsCompleted || _exited, "Capture disposed while its consumer was running.");
            Disposals++; events.Add("dispose-capture"); return ValueTask.CompletedTask;
        }
    }
    private sealed class Input(List<string> events) : IInputSource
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
            Require(!Started.Task.IsCompleted || _exited, "Input disposed while its consumer was running.");
            Disposals++; events.Add("dispose-input");
            if (ThrowOnDispose) throw new InvalidOperationException("dispose-input-failed");
            return ValueTask.CompletedTask;
        }
    }
    private sealed class NoNext : IPieceClassifier
    {
        public ValueTask<NextObservation?> ClassifyNextAsync(CapturedFrame frame, CancellationToken token) =>
            ValueTask.FromResult<NextObservation?>(null);
    }
}
