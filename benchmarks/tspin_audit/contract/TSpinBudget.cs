namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// How many workers of the T-spin core may run. Full: normally. Reduced: while something runs that must not wait (P_n's first value, the reading of a picture); several of them
/// can overlap. A worker over the number sleeps on an event, it does not spin.
/// </summary>
public sealed class TSpinBudget : ITSpinBudget, IDisposable
{
    private readonly ManualResetEventSlim _raised = new(true);
    private readonly object _gate = new();
    private readonly int _full, _reduced;
    private int _urgent, _workers;

    public TSpinBudget(int full, int reduced) => (_full, _workers, _reduced) = (full, full, Math.Min(full, reduced));

    public int Workers => Volatile.Read(ref _workers);

    /// <summary>Until the result is disposed (once or more often) the core keeps to `reduced` workers.</summary>
    public IDisposable Urgent()
    {
        lock (_gate)
            if (_urgent++ == 0)
            {
                _raised.Reset();
                Volatile.Write(ref _workers, _reduced);
            }
        return new Release(this);
    }

    public void WaitForChange(CancellationToken token)
    {
        try { _raised.Wait(token); } catch (OperationCanceledException) { }
    }

    public void Dispose() => _raised.Dispose();

    private sealed class Release(TSpinBudget owner) : IDisposable
    {
        private int _done;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _done, 1) != 0) return;
            lock (owner._gate)
                if (--owner._urgent == 0)
                {
                    Volatile.Write(ref owner._workers, owner._full);
                    owner._raised.Set();
                }
        }
    }
}
