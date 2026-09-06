using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Desktop.Live;

/// <summary>Application composition for lifecycle and observation transport, independent of WPF.</summary>
public sealed class LiveAnalysisController
{
    private readonly LiveSessionLifecycle _lifecycle = new();
    private Task<LiveSessionCompletion>? _runTask;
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

    public LiveAnalysisController(Func<LiveObservationContext> context, Action<Action> dispatch)
    {
        Observations = new(context, dispatch);
        _lifecycle.Changed += state => { State = state; Changed?.Invoke(state); };
    }

    internal LiveAnalysisController(Func<LiveObservationContext> context, Action<Action> dispatch,
        LiveAnalysisRuntime runtime, Func<LiveSearchConfiguration> settings) : this(context, dispatch)
    {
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

    public void RequestStop() => _lifecycle.RequestStop();

    public async Task StopAsync()
    {
        RequestStop();
        if (_runTask is { } task) await task.ConfigureAwait(false);
    }
}
