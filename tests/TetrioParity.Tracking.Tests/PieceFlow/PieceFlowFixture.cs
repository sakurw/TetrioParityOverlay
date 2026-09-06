using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;

internal static class PieceFlowFixture
{
    internal static NextObservation Next(string pieces, long ticks, long session = 1) =>
        new(pieces.Select(letter => Enum.Parse<CellKind>(letter.ToString())).ToArray(), 1, ticks, "fixture", 1, session);

    internal static InputSignal Key(GameAction action, long ticks, KeyTransition transition = KeyTransition.Down) =>
        new(action, transition, ticks);

    internal static CausalPieceFlowHistory CurrentT()
    {
        var history = new CausalPieceFlowHistory();
        history.Reset(0, knownEmptyHold: true, sessionId: 1);
        history.ObserveNext(Next("TILJS", 10));
        history.ObserveNext(Next("ILJSO", 30));
        return history;
    }

    internal static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
