using System.Runtime.CompilerServices;
using System.Threading.Channels;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop.Live;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Desktop.Tests;

internal static class LiveControllerTests
{
    internal static void Run()
    {
        ObservationIdentityIsRecheckedAfterDispatch();
        HoldContextIsRecheckedAfterDispatch();
        StopAndFailureJoinAndDisposeBothPipelines().GetAwaiter().GetResult();
        LiveStartupTests.Run();
        LiveLifecycleFailureTests.Run();
        ControllerSurfaceDoesNotDependOnWpf();
        SearchDoesNotFallBackToPredictedFlow();
        LiveEpochTests.Run();
        Console.WriteLine("PASS live controller: late identity guards, immediate stop, input failure and resource ownership");
    }

    private static void ObservationIdentityIsRecheckedAfterDispatch()
    {
        var host = new object();
        var context = new LiveObservationContext(host, null, null, null, 1, 100, true);
        var callbacks = new Queue<Action>();
        var coordinator = new LiveObservationCoordinator(() => context, callbacks.Enqueue);
        var received = 0;
        coordinator.Observed += _ => received++;
        RealtimeAnalysisUpdate Update(long time, long session) => new(
            new AnalysisSnapshot(null, [], 1, SyncState.Tracking, null, time), null,
            new NextObservation([CellKind.T, CellKind.I], 1, time, "fixture", SessionId: session), time, TimeSpan.Zero);
        coordinator.Observe(host, Update(99, 1));
        coordinator.Observe(new object(), Update(110, 1));
        coordinator.Observe(host, Update(110, 9));
        Require(callbacks.Count == 0, "Foreign or stale observation was dispatched.");
        coordinator.Observe(host, Update(110, 1));
        context = context with { SessionId = 2 };
        callbacks.Dequeue()();
        Require(received == 0, "Queued previous-session callback crossed the session boundary.");
        coordinator.Observe(host, Update(120, 2));
        callbacks.Dequeue()();
        Require(received == 1, "Current valid observation was lost.");
    }

    private static async Task StopAndFailureJoinAndDisposeBothPipelines()
    {
        foreach (var failInput in new[] { false, false, true })
        {
            var frames = new ControlledFrames();
            var input = new ControlledInput();
            var host = new RealtimeAnalysisHost(frames, new NoNext());
            var decisions = new LatestDecisionAnalysisCoordinator();
            var context = new LiveObservationContext(host, input, decisions, null, 1, 0, true);
            var controller = new LiveAnalysisController(() => context, action => action());
            var disposalBoundary = 0;
            var task = controller.RunAsync(host, input, decisions, new CancellationTokenSource(), () => disposalBoundary++);
            if (failInput)
            {
                await input.Started.Task.WaitAsync(TimeSpan.FromSeconds(3));
                await frames.Started.Task.WaitAsync(TimeSpan.FromSeconds(3));
                input.Complete();
            }
            else
            {
                // Stop immediately, including before worker tasks get a turn.
                controller.RequestStop();
                controller.RequestStop();
            }
            var completion = await task.WaitAsync(TimeSpan.FromSeconds(3));
            Require((completion.Failure is not null) == failInput, "Lifecycle failure classification changed.");
            Require(controller.State.Phase == (failInput ? LiveSessionPhase.Faulted : LiveSessionPhase.Stopped),
                "Immutable final lifecycle state is wrong.");
            Require(input.Disposals == 1 && frames.Disposals == 1 && disposalBoundary == 1,
                "A pipeline resource was leaked or disposed twice.");
            Require(input.Exited && frames.Exited, "Resource disposal raced a running consumer.");
        }
    }

    private static void HoldContextIsRecheckedAfterDispatch()
    {
        var host = new object();
        var context = new LiveObservationContext(host, null, null, null, 1, 100, true);
        var callbacks = new Queue<Action>();
        var coordinator = new LiveObservationCoordinator(() => context, callbacks.Enqueue);
        var received = 0;
        coordinator.Observed += _ => received++;
        RealtimeAnalysisUpdate Update(long time, long session, long layout = 0) => new(
            new AnalysisSnapshot(null, [], 1, SyncState.Unsynced, null, time), null, null, time, TimeSpan.Zero,
            new HoldObservation(HoldVisualState.Empty, null, 1, time, "fixture", layout, session));
        coordinator.Observe(host, Update(99, 1));
        coordinator.Observe(host, Update(110, 9));
        Require(callbacks.Count == 0, "Stale or foreign-session HOLD was dispatched.");
        coordinator.Observe(host, Update(110, 1));
        context = context with { SessionId = 2 };
        callbacks.Dequeue()();
        Require(received == 0, "Queued HOLD crossed a session boundary.");
        context = context with { SessionId = 1, Vision = new TetrioParity.Tetrio.Vision.TetrioVisionSessionState() };
        coordinator.Observe(host, Update(120, 1, 999));
        Require(callbacks.Count == 0, "HOLD from a foreign layout was dispatched.");
        coordinator.Observe(host, new(new AnalysisSnapshot(null, [], 1, SyncState.Unsynced, null, 120),
            null, new NextObservation([CellKind.T, CellKind.I], 1, 120, "fixture",
                SessionId: 1, LayoutRevision: 999), 120, TimeSpan.Zero));
        Require(callbacks.Count == 0, "NEXT from a foreign layout was dispatched as a new epoch.");
    }

    private static void ControllerSurfaceDoesNotDependOnWpf()
    {
        foreach (var type in new[] { typeof(LiveAnalysisController), typeof(LiveObservationCoordinator),
            typeof(LiveSessionLifecycle), typeof(LiveDecisionSearchBridge), typeof(LiveAnalysisState),
            typeof(LiveBoardObservationCoordinator), typeof(LiveRecoveryCoordinator),
            typeof(LiveAnalysisStateReducer), typeof(LiveAnalysisRuntime), typeof(LiveViewState),
            typeof(LiveSessionStartup), typeof(LiveSessionFactories), typeof(LiveSessionCapture), typeof(LiveStartedSession) })
        {
            var fieldTypes = type.GetFields(System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                .Select(field => field.FieldType);
            var parameterTypes = type.GetMethods().SelectMany(method => method.GetParameters().Select(parameter => parameter.ParameterType));
            Require(!fieldTypes.Concat(parameterTypes).Any(memberType => memberType.Namespace?.StartsWith("System.Windows", StringComparison.Ordinal) == true),
                $"{type.Name} references a WPF control/dispatcher.");
        }
    }

    private static void SearchDoesNotFallBackToPredictedFlow()
    {
        var predicted = new TetrioParity.Tracking.DeterministicBoardTracker().Snapshot with
        {
            CurrentPieceKind = CellKind.T, CurrentPieceIsDeterministic = true,
            HeldPiece = CellKind.I, HoldContainsUnknownPiece = false, HoldAvailable = true,
            NextQueue = new[] { CellKind.O, CellKind.J, CellKind.L },
        };
        var options = TetrioParity.Search.Planning.PersistentSearchOptions.ForProfile(
            TetrioParity.Search.Planning.SearchExecutionProfile.LivePreview);
        var context = new LiveDecisionContext(options, 7, 1, 0, null, 10, null, 1);
        var request = LiveDecisionSearchBridge.CreateRequest(new BoardSnapshot(), predicted, null, context);
        Require(request.CurrentPiece is null && request.HoldKnowledge == DecisionHoldKnowledge.Unknown &&
            request.NextQueue.Count == 0 && !request.HoldAvailable,
            "Search used disposable prediction as a second CURRENT/HOLD/NEXT authority.");
    }

    private static void Require(bool value, string message)
    {
        if (!value) throw new InvalidOperationException(message);
    }

    private sealed class ControlledFrames : IFrameSource
    {
        public TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public int Disposals { get; private set; }
        public bool Exited { get; private set; }
        public async IAsyncEnumerable<CapturedFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken token)
        {
            Started.TrySetResult();
            try { await new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously).Task.WaitAsync(token); }
            finally { Exited = true; }
            yield break;
        }
        public ValueTask DisposeAsync() { Require(Exited, "Frames disposed before its consumer exited."); Disposals++; return ValueTask.CompletedTask; }
    }

    private sealed class ControlledInput : IInputSource
    {
        private readonly Channel<InputSignal> _events = Channel.CreateUnbounded<InputSignal>();
        public TaskCompletionSource Started { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public int Disposals { get; private set; }
        public bool Exited { get; private set; }
        public void Complete() => _events.Writer.TryComplete();
        public async IAsyncEnumerable<InputSignal> ReadAllAsync([EnumeratorCancellation] CancellationToken token)
        {
            Started.TrySetResult();
            try { await foreach (var signal in _events.Reader.ReadAllAsync(token)) yield return signal; }
            finally { Exited = true; }
        }
        public ValueTask DisposeAsync() { Require(Exited, "Input disposed before its consumer exited."); Disposals++; return ValueTask.CompletedTask; }
    }

    private sealed class NoNext : IPieceClassifier
    {
        public ValueTask<NextObservation?> ClassifyNextAsync(CapturedFrame frame, CancellationToken cancellationToken) =>
            ValueTask.FromResult<NextObservation?>(null);
    }
}
