using System.Runtime.CompilerServices;
using System.Threading.Channels;
using TetrioParity.Engine.Models;

namespace TetrioParity.Input.Windows;

/// <summary>
/// An unbounded, FIFO signal handoff. TryWrite never waits for the consumer and
/// accepted input is not coalesced or dropped.
/// </summary>
internal sealed class OrderedInputSignalChannel
{
    private readonly Channel<InputSignal> _channel = Channel.CreateUnbounded<InputSignal>(
        new UnboundedChannelOptions
        {
            SingleReader = true,
            SingleWriter = true,
            AllowSynchronousContinuations = false,
        });

    internal bool TryWrite(InputSignal signal) => _channel.Writer.TryWrite(signal);

    internal void Complete(Exception? error = null) => _channel.Writer.TryComplete(error);

    internal async IAsyncEnumerable<InputSignal> ReadAllAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (var signal in _channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            yield return signal;
        }
    }
}
