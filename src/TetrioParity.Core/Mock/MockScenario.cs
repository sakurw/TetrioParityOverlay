using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Mock;

public sealed record MockScenario(
    string Name,
    string Description,
    BoardSnapshot Board,
    IReadOnlyList<CellKind> NextQueue,
    double BoardConfidence,
    double NextConfidence);
