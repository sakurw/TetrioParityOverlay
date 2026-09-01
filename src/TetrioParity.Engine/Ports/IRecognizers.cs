using TetrioParity.Engine.Models;

namespace TetrioParity.Engine.Ports;

public interface IPieceClassifier
{
    ValueTask<NextObservation?> ClassifyNextAsync(
        CapturedFrame frame,
        CancellationToken cancellationToken);
}

public interface IBoardRecognizer
{
    ValueTask<BoardObservation?> RecognizeAsync(
        CapturedFrame frame,
        CancellationToken cancellationToken);
}

public interface IVisualProfileProvider
{
    string ActiveProfileId { get; }
}
