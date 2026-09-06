namespace TetrioParity.Desktop.Live;

/// <summary>Shared startup/lifecycle cancellation owner; callback errors never interrupt cleanup.</summary>
internal sealed class LiveSessionCancellation : IDisposable
{
    private readonly object _gate = new();
    private readonly CancellationTokenSource _source;
    private readonly List<Exception> _failures = [];
    private bool _disposed;

    internal LiveSessionCancellation(CancellationTokenSource? source = null)
    {
        _source = source ?? new();
        Token = _source.Token;
    }

    internal CancellationToken Token { get; }
    internal bool IsCancellationRequested => Token.IsCancellationRequested;
    internal IReadOnlyList<Exception> Failures { get { lock (_gate) return _failures.ToArray(); } }

    internal void Cancel()
    {
        // Serialize concurrent Stop/finally calls, including callback completion,
        // so the final result cannot race an as-yet-unrecorded callback failure.
        lock (_gate)
        {
            if (_disposed) return;
            try { _source.Cancel(); }
            catch (Exception failure) { _failures.Add(failure); }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _source.Dispose();
        }
    }
}
