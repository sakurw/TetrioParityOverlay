namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// How many workers of the T-spin core may run. Full: for the first `burst` of a position, that is where nearly everything is found. Lasting: after it, as long as the position
/// stays, so that the fall of a piece does not cost many cores beside the game. Reduced: while something runs that must not wait (P_n's first value); several can overlap.
/// </summary>
public sealed class TSpinBudget : ITSpinBudget, IDisposable
{
    private readonly int _full, _reduced, _lasting;
    private readonly TimeSpan _burst;
    private readonly object _gate = new();
    private readonly Timer _timer;
    private int _urgent, _workers;
    private bool _long;
    private long _began;

    /// <summary>lasting: null = like full.</summary>
    public TSpinBudget(int full, int reduced, int? lasting = null, TimeSpan burst = default)
    {
        (_full, _workers, _reduced, _lasting, _burst) = (full, full, Math.Min(full, reduced), Math.Min(full, lasting ?? full), burst);
        _timer = new Timer(_ =>
        {
            lock (_gate)
            {
                // a call that was on its way when a new position began is not about that one
                var left = _burst - System.Diagnostics.Stopwatch.GetElapsedTime(_began);
                if (left > TimeSpan.FromMilliseconds(2)) return;
                _long = true;
                Update();
            }
        });
    }

    public int Workers => Volatile.Read(ref _workers);

    /// <summary>A new position: the burst begins again.</summary>
    public void Begin()
    {
        lock (_gate)
        {
            _long = false;
            _began = System.Diagnostics.Stopwatch.GetTimestamp();
            if (_lasting < _full) _timer.Change(_burst, Timeout.InfiniteTimeSpan);
            Update();
        }
    }

    /// <summary>Until the result is disposed (once or more often) the core keeps to `reduced` workers.</summary>
    public IDisposable Urgent()
    {
        lock (_gate)
        {
            _urgent++;
            Update();
        }
        return new Release(this);
    }

    private void Update()
    {
        var workers = _urgent > 0 ? _reduced : _long ? _lasting : _full;
        if (workers == _workers) return;
        Volatile.Write(ref _workers, workers);
        Monitor.PulseAll(_gate);
    }

    /// <summary>Sleeps until the number changes, at most 20 ms: the number can have changed just before the call.</summary>
    public void WaitForChange(CancellationToken token)
    {
        using var _ = token.UnsafeRegister(static s => { lock (s!) Monitor.PulseAll(s); }, _gate);
        lock (_gate)
            if (!token.IsCancellationRequested) Monitor.Wait(_gate, 20);
    }

    public void Dispose() => _timer.Dispose();

    private sealed class Release(TSpinBudget owner) : IDisposable
    {
        private int _done;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _done, 1) != 0) return;
            lock (owner._gate)
            {
                owner._urgent--;
                owner.Update();
            }
        }
    }
}
