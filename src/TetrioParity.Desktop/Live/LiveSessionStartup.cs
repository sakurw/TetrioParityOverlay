using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;
using TetrioParity.Tetrio.Vision;

namespace TetrioParity.Desktop.Live;

public sealed record LiveSessionCapture(RealtimeAnalysisHost Host, TetrioVisionSessionState Vision);

/// <summary>Composition factories transfer a resource only after returning it successfully.</summary>
public sealed record LiveSessionFactories(
    Func<CancellationToken, Task<LiveSessionCapture>> Capture,
    Func<CancellationToken, Task<IInputSource>> Input,
    Func<LatestDecisionAnalysisCoordinator> Decisions,
    EventHandler<DecisionAnalysisTelemetry>? DecisionUpdated = null,
    Action? BeforeRelease = null);

public sealed record LiveStartedSession(long Id, RealtimeAnalysisHost Host, Task<LiveSessionCompletion> Completion);

internal sealed record LiveAcquiredSession(RealtimeAnalysisHost Host, TetrioVisionSessionState Vision,
    IInputSource Input, LatestDecisionAnalysisCoordinator Decisions, LiveSessionCancellation Cancellation);

/// <summary>
/// Owns partial acquisition and rollback. Once Run returns, LiveSessionLifecycle
/// exclusively owns resource disposal; this owner only clears application state.
/// </summary>
internal sealed class LiveSessionStartup(
    Func<LiveAcquiredSession, Action, Task<LiveSessionCompletion>> run,
    Action<LiveAcquiredSession> initialize,
    Action<LiveAcquiredSession> finish,
    Func<Action, Task> applyState)
{
    private readonly object _gate = new();
    private LiveSessionCancellation? _cancellation;
    private Task<LiveStartedSession>? _starting;
    private Task<LiveSessionCompletion>? _completion;
    private long _nextId;

    internal bool IsActive
    {
        get { lock (_gate) return _starting is { IsCompleted: false } || _completion is { IsCompleted: false }; }
    }

    internal Task<LiveStartedSession> StartAsync(LiveSessionFactories factories)
    {
        ArgumentNullException.ThrowIfNull(factories);
        ArgumentNullException.ThrowIfNull(factories.Capture);
        ArgumentNullException.ThrowIfNull(factories.Input);
        ArgumentNullException.ThrowIfNull(factories.Decisions);
        TaskCompletionSource<LiveStartedSession> started;
        LiveSessionCancellation cancellation;
        long id;
        lock (_gate)
        {
            if (IsActive) throw new InvalidOperationException("Live session is already starting or running.");
            cancellation = _cancellation = new();
            started = new(TaskCreationOptions.RunContinuationsAsynchronously);
            _starting = started.Task;
            _completion = null;
            id = ++_nextId;
        }
        _ = AcquireAsync(factories, cancellation, started, id);
        return started.Task;
    }

    internal void RequestStop()
    {
        LiveSessionCancellation? cancellation;
        lock (_gate) cancellation = _cancellation;
        cancellation?.Cancel();
    }

    internal async Task WaitForStopAsync()
    {
        Task<LiveStartedSession>? starting;
        lock (_gate) starting = _starting;
        if (starting is not null)
        {
            try { await starting.ConfigureAwait(false); }
            catch (Exception) { /* StartAsync's caller observes its failure; rollback has completed. */ }
        }
        Task<LiveSessionCompletion>? completion;
        lock (_gate) completion = _completion;
        if (completion is not null) await completion.ConfigureAwait(false);
    }

    private async Task AcquireAsync(LiveSessionFactories factories, LiveSessionCancellation cancellation,
        TaskCompletionSource<LiveStartedSession> started, long id)
    {
        LiveSessionCapture? capture = null;
        IInputSource? input = null;
        LatestDecisionAnalysisCoordinator? decisions = null;
        LiveAcquiredSession? resources = null;
        var token = cancellation.Token;
        try
        {
            token.ThrowIfCancellationRequested();
            capture = await factories.Capture(token).ConfigureAwait(false)
                ?? throw new InvalidOperationException("Capture factory returned no resource.");
            ArgumentNullException.ThrowIfNull(capture.Host);
            ArgumentNullException.ThrowIfNull(capture.Vision);
            token.ThrowIfCancellationRequested();
            input = await factories.Input(token).ConfigureAwait(false)
                ?? throw new InvalidOperationException("Input factory returned no resource.");
            token.ThrowIfCancellationRequested();
            decisions = factories.Decisions() ?? throw new InvalidOperationException("Decision factory returned no resource.");
            decisions.Updated += factories.DecisionUpdated;
            resources = new(capture.Host, capture.Vision, input, decisions, cancellation);
            await applyState(() => { token.ThrowIfCancellationRequested(); initialize(resources); }).ConfigureAwait(false);
            token.ThrowIfCancellationRequested();

            // Synchronous Run failures are still owned by startup. After it
            // returns a task, the existing lifecycle joins and disposes once.
            var running = run(resources, () =>
            {
                decisions.Updated -= factories.DecisionUpdated;
                factories.BeforeRelease?.Invoke();
            });
            var completed = FinishAsync(running, resources);
            lock (_gate) _completion = completed;
            started.TrySetResult(new(id, resources.Host, completed));
        }
        catch (Exception failure)
        {
            var failures = new List<Exception> { failure };
            cancellation.Cancel();
            failures.AddRange(cancellation.Failures);
            if (decisions is not null)
            {
                decisions.Updated -= factories.DecisionUpdated;
                try { factories.BeforeRelease?.Invoke(); } catch (Exception error) { failures.Add(error); }
            }
            // Reverse successful acquisition, attempting every disposal even
            // when another resource's cleanup fails.
            foreach (var resource in new IAsyncDisposable?[] { decisions, input, capture?.Host })
                if (resource is not null)
                    try { await resource.DisposeAsync().ConfigureAwait(false); } catch (Exception error) { failures.Add(error); }
            if (resources is not null)
                try { await applyState(() => finish(resources)).ConfigureAwait(false); } catch (Exception error) { failures.Add(error); }
            lock (_gate) if (ReferenceEquals(_cancellation, cancellation)) _cancellation = null;
            cancellation.Dispose();
            if (failures.Count == 1 && failure is OperationCanceledException) started.TrySetCanceled(token);
            else started.TrySetException(failures.Count == 1 ? failure : new AggregateException("Live startup and rollback failed.", failures));
        }
    }

    private async Task<LiveSessionCompletion> FinishAsync(Task<LiveSessionCompletion> running, LiveAcquiredSession resources)
    {
        LiveSessionCompletion completion;
        try { completion = await running.ConfigureAwait(false); }
        catch (Exception failure) { completion = new(failure, "lifecycle"); }
        try { await applyState(() => finish(resources)).ConfigureAwait(false); }
        catch (Exception failure)
        {
            completion = new(completion.Failure is null ? failure :
                new AggregateException(completion.Failure, failure), "application-cleanup");
        }
        lock (_gate) if (ReferenceEquals(_cancellation, resources.Cancellation)) _cancellation = null;
        return completion;
    }
}
