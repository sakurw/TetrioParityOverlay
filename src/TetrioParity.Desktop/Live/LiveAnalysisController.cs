using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Desktop.Live;

/// <summary>Application composition for lifecycle and observation transport, independent of WPF.</summary>
public sealed class LiveAnalysisController
{
    private readonly LiveSessionLifecycle _lifecycle = new();
    private Task<LiveSessionCompletion>? _runTask;
    private readonly LiveSessionStartup _startup;
    private readonly Func<Action, Task> _applyState;
    private readonly LiveAnalysisRuntime? _runtime;
    public LiveObservationCoordinator Observations { get; }
    public LiveAnalysisState State { get; private set; } = new(LiveSessionPhase.Stopped, "none");
    public event Action<LiveAnalysisState>? Changed;
    internal event Action<LiveViewState>? ViewChanged;
    internal event Action<string>? Logged;
    private readonly LiveAnalysisStateReducer? _applicationReducer;
    private readonly LiveRecoveryCoordinator? _applicationRecovery;
    private readonly LiveBoardObservationCoordinator? _applicationObservations;
    private readonly LiveDecisionSearchBridge? _applicationSearch;
    private readonly LiveGameEpochCoordinator? _applicationEpochs;
    internal LiveGameEpochCoordinator Epochs => _applicationEpochs ?? throw new InvalidOperationException("Application state is not configured.");
    internal LiveAnalysisStateReducer Reducer => _applicationReducer ?? throw new InvalidOperationException("Application state is not configured.");
    internal LiveRecoveryCoordinator Recovery => _applicationRecovery ?? throw new InvalidOperationException("Application state is not configured.");
    internal LiveBoardObservationCoordinator BoardObservations => _applicationObservations ?? throw new InvalidOperationException("Application state is not configured.");
    internal LiveDecisionSearchBridge Search => _applicationSearch ?? throw new InvalidOperationException("Application state is not configured.");

    public LiveAnalysisController(Func<LiveObservationContext> context, Action<Action> dispatch,
        Func<Action, Task>? applyState = null)
    {
        _applyState = applyState ?? (action => { action(); return Task.CompletedTask; });
        _startup = new((session, beforeRelease) => RunAsync(session.Host, session.Input,
            session.Decisions, session.Cancellation, beforeRelease), InitializeSession, FinishSession, _applyState);
        Observations = new(context, dispatch);
        _lifecycle.Changed += state => { State = state; Changed?.Invoke(state); };
    }

    internal LiveAnalysisController(Func<LiveObservationContext> context, Action<Action> dispatch,
        LiveAnalysisRuntime runtime, Func<LiveSearchConfiguration> settings, Func<Action, Task>? applyState = null)
        : this(context, dispatch, applyState)
    {
        _runtime = runtime;
        void Publish() => ViewChanged?.Invoke(LiveViewState.From(runtime));
        void Log(string message) => Logged?.Invoke(message);
        _applicationSearch = new(runtime, settings, Publish);
        _applicationReducer = new(runtime, _applicationSearch, Publish);
        _applicationRecovery = new(runtime, _applicationReducer, _applicationSearch, Publish, Log);
        _applicationEpochs = new(runtime, _applicationRecovery);
        _applicationObservations = new(runtime, _applicationReducer, _applicationRecovery, _applicationSearch, _applicationEpochs, Publish, Log);
        Observations.Observed += _applicationObservations.ApplyLiveObservation;
        Observations.InputObserved += _applicationObservations.ApplyLiveInput;
        Observations.SceneObserved += _applicationEpochs.ObserveScene;
    }

    public Task<LiveSessionCompletion> RunAsync(RealtimeAnalysisHost host, IInputSource input,
        LatestDecisionAnalysisCoordinator decisions, CancellationTokenSource cancellation, Action beforeDisposal)
        => RunAsync(host, input, decisions, new LiveSessionCancellation(cancellation), beforeDisposal);

    private Task<LiveSessionCompletion> RunAsync(RealtimeAnalysisHost host, IInputSource input,
        LatestDecisionAnalysisCoordinator decisions, LiveSessionCancellation cancellation, Action beforeDisposal)
    {
        if (_runTask is { IsCompleted: false }) throw new InvalidOperationException("Controller is already running.");
        host.Updated += Observations.Observe;
        host.FrameProcessed += Observations.ObserveFrame;
        _runTask = _lifecycle.RunAsync(host, input, decisions, cancellation,
            Observations.ConsumeInputsAsync, () =>
            {
                host.Updated -= Observations.Observe;
                host.FrameProcessed -= Observations.ObserveFrame;
                beforeDisposal();
            });
        return _runTask;
    }

    public bool IsActive => _startup.IsActive || _runTask is { IsCompleted: false };

    public Task<LiveStartedSession> StartAsync(LiveSessionFactories factories)
    {
        if (_runTask is { IsCompleted: false }) throw new InvalidOperationException("Controller is already running.");
        return _startup.StartAsync(factories);
    }

    public void RequestStop() { _startup.RequestStop(); _lifecycle.RequestStop(); }

    public async Task StopAsync()
    {
        RequestStop();
        await _startup.WaitForStopAsync().ConfigureAwait(false);
        if (_runTask is { } task) await task.ConfigureAwait(false);
    }

    public async Task CloseAsync(EventHandler<DecisionAnalysisTelemetry>? detachedDecisionHandler = null,
        Action? clearPendingViewPublication = null)
    {
        await StopAsync().ConfigureAwait(false);
        LatestDecisionAnalysisCoordinator? detached = null;
        await _applyState(() =>
        {
            if (_runtime is null || _runtime.LiveHost is not null) return;
            detached = _runtime.DecisionCoordinator;
            _runtime.DecisionCoordinator = null;
            if (detached is not null) detached.Updated -= detachedDecisionHandler;
            clearPendingViewPublication?.Invoke();
        }).ConfigureAwait(false);
        if (detached is not null) await detached.DisposeAsync().ConfigureAwait(false);
    }

    private void InitializeSession(LiveAcquiredSession session)
    {
        if (_runtime is null) return;
        _runtime.LiveHost = session.Host;
        _runtime.LiveInputSource = session.Input;
        Recovery.Initialize(session.Vision, session.Decisions);
    }

    private void FinishSession(LiveAcquiredSession session)
    {
        if (_runtime is null || !ReferenceEquals(_runtime.LiveHost, session.Host)) return;
        _runtime.LiveHost = null;
        _runtime.LiveInputSource = null;
        Recovery.FinishSession();
    }
}
