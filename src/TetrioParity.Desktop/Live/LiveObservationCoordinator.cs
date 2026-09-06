using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Desktop.Live;

/// <summary>Event transport and identity/freshness guards. It neither classifies pixels nor commits flow.</summary>
public sealed class LiveObservationCoordinator(
    Func<LiveObservationContext> context,
    Action<Action> dispatch)
{
    public event Action<RealtimeAnalysisUpdate>? Observed;
    public event Action<LiveInputObservation>? InputObserved;

    public bool CanAccept(object? sender, RealtimeAnalysisUpdate update, bool requireReady = true)
    {
        var current = context();
        return ReferenceEquals(sender, current.Host) && current.Host is not null &&
            (!requireReady || current.Ready) && update.SourceTimestampTicks >= current.ResetAtTicks &&
            (update.Next is not { SessionId: > 0 } next || next.SessionId == current.SessionId) &&
            (update.Hold is not { } hold || hold.SessionId == current.SessionId &&
                (current.Vision?.IsCurrentObservationContext(hold.SessionId, hold.LayoutRevision, hold.TimestampTicks) ?? true)) &&
            (update.Board is not { SessionId: > 0 } board || board.SessionId == current.SessionId);
    }

    public void Observe(object? sender, RealtimeAnalysisUpdate update)
    {
        // Guard and cancel stale search on the recognition thread, even if the
        // view dispatcher is blocked. Recheck identity after dispatch as well.
        if (!CanAccept(sender, update, requireReady: false)) return;
        if (update.Next is { } next) context().Decisions?.ObserveNext(next);
        dispatch(() =>
        {
            if (CanAccept(sender, update)) Observed?.Invoke(update);
        });
    }

    public async Task ConsumeInputsAsync(IInputSource source, CancellationToken cancellationToken)
    {
        try
        {
            await foreach (var signal in source.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                var current = context();
                if (!ReferenceEquals(source, current.InputSource)) continue;
                var retry = signal.Action == GameAction.Retry && signal.Transition == KeyTransition.Down;
                var session = retry ? current.Vision?.ResetForRetry(signal.TimestampTicks) ?? 0 : 0;
                var accepted = !retry && (current.Vision?.ObserveInput(signal) ?? true);
                var observation = new LiveInputObservation(signal, retry, accepted, session);
                dispatch(() =>
                {
                    var latest = context();
                    if (ReferenceEquals(source, latest.InputSource) && latest.Ready &&
                        signal.TimestampTicks >= latest.ResetAtTicks)
                        InputObserved?.Invoke(observation);
                });
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested) { }
    }
}
