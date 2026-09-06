using TetrioParity.Core.Domain;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;

/// <summary>Additional live-horizon corpus, separate from the unchanged historical paired corpus.</summary>
internal static class Hold7SearchCorpus
{
    internal static IReadOnlyList<AnytimeScenario> Create() => ProductionPatternCorpus.Create()
        .Where(seed => seed.Id is "tsd-seven/d00/s3f/strict" or "tst-seven/d00/s3f/strict")
        .Select(seed => new AnytimeScenario("next5-" + seed.Id.Split('/')[0],
            "Six known setup locks plus a terminal held T, all seven fresh spawns checked; no extra NEXT is supplied",
            seed.Board, new PieceFlowInput(seed.Placements[0].Piece, seed.Placements.Skip(1).Select(piece => piece.Piece),
                HoldKnowledge.KnownPiece, CellKind.T), 7)).ToArray();
}
