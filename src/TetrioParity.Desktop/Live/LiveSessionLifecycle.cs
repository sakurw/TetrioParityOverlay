using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Desktop.Live;

/// <summary>Owns the two live tasks and their resources; completion of either stops both.</summary>
public sealed class LiveSessionLifecycle
{
    private LiveSessionCancellation? _cancellation;
    private int _running;
    public event Action<LiveAnalysisState>? Changed;

    public void RequestStop()
    {
        Volatile.Read(ref _cancellation)?.Cancel();
    }

    public Task<LiveSessionCompletion> RunAsync(
        RealtimeAnalysisHost host, IInputSource input, LatestDecisionAnalysisCoordinator decisions,
        CancellationTokenSource cancellation, Func<IInputSource, CancellationToken, Task> consumeInput,
        Action beforeDisposal) => RunAsync(host, input, decisions, new LiveSessionCancellation(cancellation), consumeInput, beforeDisposal);

    internal async Task<LiveSessionCompletion> RunAsync(
        RealtimeAnalysisHost host, IInputSource input, LatestDecisionAnalysisCoordinator decisions,
        LiveSessionCancellation cancellation, Func<IInputSource, CancellationToken, Task> consumeInput,
        Action beforeDisposal)
    {
        if (Interlocked.Exchange(ref _running, 1) != 0) throw new InvalidOperationException("Live session already running.");
        _cancellation = cancellation;
        var failures = new List<Exception>();
        void Record(Exception failure) { if (!failures.Contains(failure)) failures.Add(failure); }
        Exception? Failure() => failures.Count switch { 0 => null, 1 => failures[0],
            _ => new AggregateException("Live session and cleanup failed.", failures) };
        void Notify(LiveAnalysisState state)
        {
            foreach (var callback in Changed?.GetInvocationList() ?? [])
                try { ((Action<LiveAnalysisState>)callback)(state); }
                catch (Exception failure) { Record(failure); }
        }
        var component = "starting";
        Task captureTask = Task.CompletedTask, inputTask = Task.CompletedTask;
        try
        {
            Changed?.Invoke(new(LiveSessionPhase.Running, "capture/input"));
            inputTask = Task.Run(() => consumeInput(input, cancellation.Token));
            captureTask = Task.Run(() => host.RunAsync(cancellation.Token));
            var completed = await Task.WhenAny(captureTask, inputTask).ConfigureAwait(false);
            component = ReferenceEquals(completed, inputTask) ? "keyboard-input" : "capture-recognition";
            await completed.ConfigureAwait(false);
            if (!cancellation.IsCancellationRequested)
                throw new InvalidOperationException(component == "keyboard-input"
                    ? "対象限定キーボード入力が予期せず終了しました。"
                    : "画面キャプチャまたは認識処理が予期せず終了しました。");
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { }
        catch (Exception exception) { Record(exception); }
        finally
        {
            cancellation.Cancel();
            foreach (var failure in cancellation.Failures) Record(failure);
            Notify(new(LiveSessionPhase.Stopping, component, Failure()?.Message));
            try { beforeDisposal(); }
            catch (Exception exception) { Record(exception); }
            // Join both consumers before releasing any borrowed frame/input resource.
            try { await Task.WhenAll(captureTask, inputTask).ConfigureAwait(false); }
            catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { }
            catch (Exception exception) { Record(exception); }
            foreach (var resource in new IAsyncDisposable[] { input, host, decisions })
            {
                try { await resource.DisposeAsync().ConfigureAwait(false); }
                catch (Exception exception) { Record(exception); }
            }
            _cancellation = null;
            try { cancellation.Dispose(); }
            catch (Exception exception) { Record(exception); }
            finally { Interlocked.Exchange(ref _running, 0); }
        }
        Notify(new(failures.Count == 0 ? LiveSessionPhase.Stopped : LiveSessionPhase.Faulted, component, Failure()?.Message));
        return new(Failure(), component);
    }
}
