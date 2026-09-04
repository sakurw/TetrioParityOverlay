using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

internal sealed record SearchBenchmarkScenario(
    string Id,
    string Description,
    SearchBoard Board,
    PieceFlowInput PieceFlow);

internal static class BenchmarkCorpus
{
    public static IReadOnlyList<SearchBenchmarkScenario> Create() =>
    [
        new(
            "prepared-current-t",
            "Low TSS-ready fixture with CURRENT=T; exercises SAME and the one-piece layer.",
            CreatePreparedCurrentTBoard(),
            new PieceFlowInput(
                CellKind.T,
                [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S,
                    CellKind.Z, CellKind.I, CellKind.J, CellKind.L, CellKind.O])),
        new(
            "three-row-fixed-well-held-t",
            "Three nine-filled lower rows on one fixed axis with a known HOLD T.",
            CreateFixedWellBoard(),
            new PieceFlowInput(
                CellKind.L,
                [CellKind.I, CellKind.O, CellKind.S, CellKind.Z, CellKind.J,
                    CellKind.L, CellKind.I, CellKind.O, CellKind.S, CellKind.Z],
                HoldKnowledge.KnownPiece,
                heldPiece: CellKind.T)),
        new(
            "shallow-late-t",
            "Shallow asymmetric field whose first known queue T occurs late in the bounded prefix.",
            CreateShallowAsymmetricBoard(),
            new PieceFlowInput(
                CellKind.I,
                [CellKind.O, CellKind.J, CellKind.L, CellKind.S, CellKind.Z,
                    CellKind.T, CellKind.I, CellKind.O, CellKind.J, CellKind.L])),
    ];

    private static SearchBoard CreatePreparedCurrentTBoard()
    {
        var board = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (x is not (4 or 5 or 6))
            {
                board = board.WithCell(x, 0);
            }
        }

        return board
            .WithCell(3, 1)
            .WithCell(6, 1);
    }

    private static SearchBoard CreateFixedWellBoard()
    {
        var board = SearchBoard.Empty;
        for (var y = 0; y < 3; y++)
        {
            for (var x = 0; x < SearchBitboard.Width; x++)
            {
                if (x != 4)
                {
                    board = board.WithCell(x, y);
                }
            }
        }

        return board;
    }

    private static SearchBoard CreateShallowAsymmetricBoard()
    {
        var board = SearchBoard.Empty;
        foreach (var cell in new (int X, int Y)[]
                 {
                     (0, 0), (1, 0), (2, 0), (6, 0), (7, 0), (8, 0), (9, 0),
                     (0, 1), (1, 1), (8, 1), (9, 1),
                     (0, 2), (9, 2),
                 })
        {
            board = board.WithCell(cell.X, cell.Y);
        }

        return board;
    }
}
