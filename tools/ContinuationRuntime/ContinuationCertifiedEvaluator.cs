// Any root evaluator with its values moved into proven bounds (ContinuationProver).
using System.Diagnostics;

namespace TetrioParity.ContinuationRuntime;

public sealed record ContinuationCertifiedOptions
{
    /// <summary>Time for the proof. The inner evaluator runs at the same time, so the call takes the longer of the two.</summary>
    public ContinuationProofOptions Proof { get; init; } = new();

    /// <summary>How long after the time limit of the search a proof is still waited for: it corrects more than a wider search.</summary>
    public double ProofGraceMilliseconds { get; init; } = 12;

    /// <summary>Threads that go on with the position after Evaluate has returned, until the next Evaluate; 0 = none.</summary>
    public int PonderThreads { get; init; }

    /// <summary>Longest time to go on for one position.</summary>
    public TimeSpan PonderLimit { get; init; } = TimeSpan.FromSeconds(5);
}

/// <summary>
/// Mean, Min and Max of the inner result are clamped into [lo, hi] and made non-increasing in n; everything else is passed on. One
/// instance = one caller at a time. Does not dispose the inner evaluator or the prover. ContinuationSearchOptions.BudgetMilliseconds
/// limits the whole call, plus ProofGraceMilliseconds: a proof that is not ready by then (its own budget is shorter, but its threads may get no processor time) is
/// given up, and the inner result is returned as it is.
/// A shift of the shown value (ContinuationShownValue.Shift) comes last, after the bounds, and never above them; it is there without a proof too.
/// </summary>
public sealed class ContinuationCertifiedEvaluator(IContinuationRootEvaluator inner, ContinuationProver prover, ContinuationCertifiedOptions? options = null)
    : IContinuationRootEvaluator, IDisposable
{
    private readonly ContinuationCertifiedOptions _options = options ?? new ContinuationCertifiedOptions();
    private CancellationTokenSource? _ponder;
    private Task _pondering = Task.CompletedTask;
    private readonly Alarm _alarm = new();

    public IContinuationRootEvaluator Inner => inner;
    private readonly ContinuationShownValue? _shown = (inner as ContinuationQueueRootSearch)?.ShownValue;
    public string ModelId => inner.ModelId;
    public string RulesId => inner.RulesId;

    /// <summary>Bounds behind the last result. Null: the proof failed (LastError) and the result is the inner one.</summary>
    public ContinuationProof? LastProof { get; private set; }

    /// <summary>Why there is no LastProof (TimeoutException: not ready in time). A broken proof must not take the value of the inner evaluator away.</summary>
    public Exception? LastError { get; private set; }

    public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, CancellationToken cancellationToken) =>
        Evaluate(request, options, null, cancellationToken);

    /// <summary>unproven: called with the inner result as it is shown, when that is ready before the proof (LastProof is null then).</summary>
    public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, Action<ContinuationRootResult>? unproven,
        CancellationToken cancellationToken)
    {
        StopPondering();
        (LastProof, LastError) = (null, null);
        var end = options.BudgetMilliseconds > 0 ? Stopwatch.GetTimestamp() + (long)((options.BudgetMilliseconds + _options.ProofGraceMilliseconds) / 1000 * Stopwatch.Frequency) : long.MaxValue;
        var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var ready = new ManualResetEvent(false);
        ContinuationProof? found = null;
        Exception? failed = null;
        var proving = Task.Run(() =>
        {
            try { found = prover.Prove(request, _options.Proof, stop.Token); }
            catch (Exception e) { failed = e; }
            ready.Set();
        }, CancellationToken.None);
        ContinuationRootResult result;
        try
        {
            result = inner.Evaluate(request, options, cancellationToken);
            if (!ready.WaitOne(0))
            {
                unproven?.Invoke(Show(result, null));
                _alarm.Wait(end, ready, cancellationToken.WaitHandle);
                cancellationToken.ThrowIfCancellationRequested();
            }
        }
        finally
        {
            // also ends a proof that nobody waits for any more
            stop.Cancel();
            proving.ContinueWith(_ => { stop.Dispose(); ready.Dispose(); }, TaskScheduler.Default);
        }
        if (failed is OperationCanceledException && cancellationToken.IsCancellationRequested) throw failed;
        if (found is not { } proof)
        {
            LastError = failed is null or OperationCanceledException ? new TimeoutException("the proof was not ready in time") : failed;
            return Show(result, null);
        }
        LastProof = proof;
        if (_options.PonderThreads > 0)
        {
            var token = (_ponder = new CancellationTokenSource(_options.PonderLimit)).Token;
            _pondering = Task.Run(() => prover.Ponder(request, _options.PonderThreads, token), CancellationToken.None);
        }
        return Show(result with
        {
            Mean = proof.Clamp(result.Mean),
            Min = ContinuationProof.Clamp(result.Min, proof.Min),
            Max = ContinuationProof.Clamp(result.Max, proof.Max),
            Elapsed = result.Elapsed > proof.Elapsed ? result.Elapsed : proof.Elapsed,
        }, proof);

        ContinuationRootResult Show(ContinuationRootResult r, ContinuationProof? p) => _shown is null ? r : _shown.Show(request, r, options, p);
    }

    /// <summary>Ends the work after the last Evaluate (for example when the game ends).</summary>
    public void StopPondering()
    {
        if (_ponder is null) return;
        _ponder.Cancel();
        try { _pondering.Wait(); }
        finally
        {
            _ponder.Dispose();
            _ponder = null;
            _pondering = Task.CompletedTask;
        }
    }

    public void Dispose()
    {
        StopPondering();
        _alarm.Dispose();
    }
}
