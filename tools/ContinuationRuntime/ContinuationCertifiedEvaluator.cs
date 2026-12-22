// Any root evaluator with its values moved into proven bounds (ContinuationProver).
namespace TetrioParity.ContinuationRuntime;

public sealed record ContinuationCertifiedOptions
{
    /// <summary>Time for the proof. The inner evaluator runs at the same time, so the call takes the longer of the two.</summary>
    public ContinuationProofOptions Proof { get; init; } = new();

    /// <summary>Threads that go on with the position after Evaluate has returned, until the next Evaluate; 0 = none.</summary>
    public int PonderThreads { get; init; }

    /// <summary>Longest time to go on for one position.</summary>
    public TimeSpan PonderLimit { get; init; } = TimeSpan.FromSeconds(5);
}

/// <summary>
/// Mean, Min and Max of the inner result are clamped into [lo, hi] and made non-increasing in n; everything else is passed on. One
/// instance = one caller at a time. Does not dispose the inner evaluator or the prover.
/// </summary>
public sealed class ContinuationCertifiedEvaluator(IContinuationRootEvaluator inner, ContinuationProver prover, ContinuationCertifiedOptions? options = null)
    : IContinuationRootEvaluator, IDisposable
{
    private readonly ContinuationCertifiedOptions _options = options ?? new ContinuationCertifiedOptions();
    private CancellationTokenSource? _ponder;
    private Task _pondering = Task.CompletedTask;

    public IContinuationRootEvaluator Inner => inner;
    public string ModelId => inner.ModelId;
    public string RulesId => inner.RulesId;

    /// <summary>Bounds behind the last result. Null: the proof failed (LastError) and the result is the inner one.</summary>
    public ContinuationProof? LastProof { get; private set; }

    /// <summary>Why there is no LastProof. A broken proof must not take the value of the inner evaluator away.</summary>
    public Exception? LastError { get; private set; }

    public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, CancellationToken cancellationToken) =>
        Evaluate(request, options, null, cancellationToken);

    /// <summary>unproven: called with the inner result as it is, when that is ready before the proof (LastProof is null then).</summary>
    public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, Action<ContinuationRootResult>? unproven,
        CancellationToken cancellationToken)
    {
        StopPondering();
        (LastProof, LastError) = (null, null);
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var proving = Task.Run(() => prover.Prove(request, _options.Proof, stop.Token), CancellationToken.None);
        ContinuationRootResult result;
        try
        {
            result = inner.Evaluate(request, options, cancellationToken);
            if (!proving.IsCompleted) unproven?.Invoke(result);
        }
        catch
        {
            stop.Cancel();
            try { proving.Wait(CancellationToken.None); } catch (AggregateException) { }
            throw;
        }
        ContinuationProof proof;
        try { proof = proving.GetAwaiter().GetResult(); }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            LastError = e;
            return result;
        }
        LastProof = proof;
        if (_options.PonderThreads > 0)
        {
            var token = (_ponder = new CancellationTokenSource(_options.PonderLimit)).Token;
            _pondering = Task.Run(() => prover.Ponder(request, _options.PonderThreads, token), CancellationToken.None);
        }
        return result with
        {
            Mean = proof.Clamp(result.Mean),
            Min = ContinuationProof.Clamp(result.Min, proof.Min),
            Max = ContinuationProof.Clamp(result.Max, proof.Max),
            Elapsed = result.Elapsed > proof.Elapsed ? result.Elapsed : proof.Elapsed,
        };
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

    public void Dispose() => StopPondering();
}
