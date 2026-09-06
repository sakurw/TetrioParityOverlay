using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Desktop.Live;

/// <summary>Owns the two live tasks and their resources; completion of either stops both.</summary>
public sealed class LiveSessionLifecycle
{
    private CancellationTokenSource? _cancellation;
    private int _running;
    public event Action<LiveAnalysisState>? Changed;

    public void RequestStop()
    {
        try { Volatile.Read(ref _cancellation)?.Cancel(); }
        catch (ObjectDisposedException) { /* Concurrent final disposal already completed stop. */ }
    }

    public async Task<LiveSessionCompletion> RunAsync(
        RealtimeAnalysisHost host, IInputSource input, LatestDecisionAnalysisCoordinator decisions,
        CancellationTokenSource cancellation, Func<IInputSource, CancellationToken, Task> consumeInput,
        Action beforeDisposal)
    {
        if (Interlocked.Exchange(ref _running, 1) != 0) throw new InvalidOperationException("Live session already running.");
        _cancellation = cancellation;
        Exception? failure = null;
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
        catch (Exception exception) { failure = exception; }
        finally
        {
            cancellation.Cancel();
            Changed?.Invoke(new(LiveSessionPhase.Stopping, component, failure?.Message));
            try { beforeDisposal(); }
            catch (Exception exception) { failure ??= exception; }
            // Join both consumers before releasing any borrowed frame/input resource.
            try { await Task.WhenAll(captureTask, inputTask).ConfigureAwait(false); }
            catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { }
            catch (Exception exception) { failure ??= exception; }
            foreach (var resource in new IAsyncDisposable[] { input, host, decisions })
            {
                try { await resource.DisposeAsync().ConfigureAwait(false); }
                catch (Exception exception) { failure ??= exception; }
            }
            _cancellation = null;
            cancellation.Dispose();
            Interlocked.Exchange(ref _running, 0);
        }
        Changed?.Invoke(new(failure is null ? LiveSessionPhase.Stopped : LiveSessionPhase.Faulted, component, failure?.Message));
        return new(failure, component);
    }
}
