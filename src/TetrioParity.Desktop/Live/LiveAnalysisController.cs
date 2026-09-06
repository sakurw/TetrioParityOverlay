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

    public LiveAnalysisController(Func<LiveObservationContext> context, Action<Action> dispatch)
    {
        Observations = new(context, dispatch);
        _lifecycle.Changed += state => { State = state; Changed?.Invoke(state); };
    }

    public Task<LiveSessionCompletion> RunAsync(RealtimeAnalysisHost host, IInputSource input,
        LatestDecisionAnalysisCoordinator decisions, CancellationTokenSource cancellation, Action beforeDisposal)
    {
        if (_runTask is { IsCompleted: false }) throw new InvalidOperationException("Controller is already running.");
        host.Updated += Observations.Observe;
        _runTask = _lifecycle.RunAsync(host, input, decisions, cancellation,
            Observations.ConsumeInputsAsync, () =>
            {
                host.Updated -= Observations.Observe;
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
