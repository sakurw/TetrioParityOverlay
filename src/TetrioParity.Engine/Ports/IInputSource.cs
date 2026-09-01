using TetrioParity.Engine.Models;

namespace TetrioParity.Engine.Ports;

public interface IInputSource : IAsyncDisposable
{
    IAsyncEnumerable<InputSignal> ReadAllAsync(CancellationToken cancellationToken);
}
