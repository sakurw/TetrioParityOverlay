using TetrioParity.Engine.Models;

namespace TetrioParity.Engine.Ports;

/// <summary>Recognizes only the HOLD slot, never active/current/ghost pixels.</summary>
public interface IHoldRecognizer
{
    ValueTask<HoldObservation?> RecognizeHoldAsync(CapturedFrame frame, CancellationToken cancellationToken);
}
