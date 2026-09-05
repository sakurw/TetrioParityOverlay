using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

// This file deliberately uses only baseline APIs. It is copied unchanged into
// the detached baseline harness; no new search implementation is backported.
internal sealed record AnytimeScenario(string Id, string Purpose, SearchBoard Board, PieceFlowInput Flow,
    int MaxTotalPieces = 7, string Policy = "strict", bool Allow180 = true, WitnessSpec? Witness = null);
internal sealed record WitnessPlacement(CellKind Piece, IReadOnlyList<GameplayGridPoint> Cells);
internal sealed record WitnessSpec(IReadOnlyList<WitnessPlacement> Setup, RotationState Rotation,
    int OriginX, int OriginY, int ClearCount);

internal static class AnytimeBenchmarkCorpus
{
    internal static IReadOnlyList<AnytimeScenario> Create()
    {
        var ready = Rows("OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z...");
        var well = Rows("####.#####", "####.#####", "####.#####");
        var tss = Rows("####...###", "...#..#...");
        var tst = TripleWell(4, 4).WithCell(4, 8).WithCell(4, 9);
        var deepSetup = new[]
        {
            Cells(CellKind.I, (3,0), (4,0), (5,0), (6,0)),
            Cells(CellKind.O, (0,0), (1,0), (0,1), (1,1)),
            Cells(CellKind.L, (2,0), (2,1), (3,1), (4,1)),
            Cells(CellKind.Z, (5,1), (5,2), (6,2), (6,3)),
            Cells(CellKind.J, (8,0), (9,0), (9,1), (9,2)),
        };
        var deepSeven = new[]
        {
            Cells(CellKind.I, (0,1), (1,1), (2,1), (3,1)),
            Cells(CellKind.L, (1,2), (2,2), (3,2), (3,3)),
            Cells(CellKind.I, (6,0), (7,0), (8,0), (9,0)),
            Cells(CellKind.I, (6,1), (7,1), (8,1), (9,1)),
            Cells(CellKind.I, (6,2), (7,2), (8,2), (9,2)),
            Cells(CellKind.O, (3,4), (4,4), (3,5), (4,5)),
        };
        var rareTstSetup = new[] { Cells(CellKind.O, (3,8), (4,8), (3,9), (4,9)) };
        var rareTsd = new SearchBoard(ready.Occupancy & ~Mask(deepSetup[3].Cells));
        var held = new PieceFlowInput(CellKind.L, Pieces("IOSZJLT"), HoldKnowledge.KnownPiece, CellKind.T);
        return
        [
            new("current-t-immediate", "Same-current TSS", tss, Flow("TIOJLSZT")),
            new("held-t", "Known held T with actual HOLD alternatives", well, held),
            new("late-t", "First queue T at depth 7 without initial HOLD", Rows("###...####", "##......##", "#........#"), Flow("IOJLSZTI")),
            new("rare-tsd", "Z roof then exact TSD", rareTsd, Flow("ZTIOJLS"), Witness: new([deepSetup[3]], RotationState.Reverse, 6, 0, 2)),
            new("rare-tst", "O overhang then SRS (-1,-2) TST", TripleWell(4,4).WithCell(3,7), Flow("OTILSZJ"), Witness: new(rareTstSetup, RotationState.Right, 3, 4, 3)),
            new("many-tss", "Several first moves in a low fixed well", well, held),
            new("difficult-early-goal", "Empty-board expensive early goals with held T", SearchBoard.Empty,
                new(CellKind.S, Pieces("OILJZT"), HoldKnowledge.KnownPiece, CellKind.T)),
            new("deep-five-tsd", "Four setup locks plus terminal T", new(Mask(deepSetup[0].Cells)), Flow("OLZJTIS"),
                Witness: new(deepSetup.Skip(1).ToArray(), RotationState.Reverse, 6, 0, 2)),
            new("deep-six-tsd", "Five setup locks from empty board", SearchBoard.Empty, Flow("IOLZJTS"),
                Witness: new(deepSetup, RotationState.Reverse, 6, 0, 2)),
            new("deep-seven-tst", "Six setup locks plus kicked terminal T", Rows("####.#....", "..........", "#....#...."), Flow("ILIIIOT"),
                Witness: new(deepSeven, RotationState.Right, 3, 0, 3)),
            new("one-parking", "Unrelated O must lock before ready TSD", ready, Flow("OTISZJL"), Policy: "one"),
            new("two-parking", "Two unrelated O locks before ready TSD", ready, Flow("OOTISZJ"), Policy: "two"),
            new("exact-reroot-success", "Root with setup L and held-T suffix; transition benchmark also emitted", well, held),
            new("reroot-mismatch", "Unexpected hidden cell; transition benchmark must reject reuse", well, held),
            new("multiset-order-a", "I O L Z J setup ordering", SearchBoard.Empty, Flow("IOLZJTS")),
            new("multiset-order-b", "O I L Z J same setup multiset", SearchBoard.Empty, Flow("OILZJTS")),
            new("corner-alternatives", "Shared line fill, different occupied-corner alternatives", well, held),
            new("high-envelope", "High fixed well and high kicked terminal", TripleWell(4,12).WithCell(4,16).WithCell(4,17), Flow("TILOSZJ")),
            new("wall-kick", "Near-left-wall kicked TST", TripleWell(1,4).WithCell(1,8).WithCell(1,9), Flow("TILOSZJ")),
            new("180-enabled", "SRS+ with 180 enabled", tst, Flow("TILOSZJ")),
            new("180-disabled", "Identical board with 180 disabled", tst, Flow("TILOSZJ"), Allow180: false),
        ];
    }

    internal static MovementRuleProfile Movement(AnytimeScenario scenario) => scenario.Allow180
        ? MovementRuleProfile.TetrioSrsPlus
        : new MovementRuleProfile(MovementRuleProfile.TetrioSrsPlus.Id,
            MovementRuleProfile.TetrioSrsPlus.KickProvider, allow180: false, supportsTetrioSpinRecognition: true);
    internal static PieceFlowInput Flow(string ordered) => new(Pieces(ordered)[0], Pieces(ordered).Skip(1), holdAvailable: false);
    internal static CellKind[] Pieces(string value) => value.Select(letter => Enum.Parse<CellKind>(letter.ToString())).ToArray();
    internal static SearchBoard Rows(params string[] rows) => SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(rows));
    internal static SearchBitboard Mask(IEnumerable<GameplayGridPoint> cells)
    { var mask = SearchBitboard.Empty; foreach (var cell in cells) mask = mask.WithCell(cell.X, cell.Y); return mask; }
    private static WitnessPlacement Cells(CellKind piece, params (int X, int Y)[] cells) =>
        new(piece, cells.Select(cell => new GameplayGridPoint(cell.X, cell.Y)).ToArray());
    private static SearchBoard TripleWell(int axis, int reference)
    {
        var terminal = Mask(TetrominoGeometry.GetAbsoluteCells(CellKind.T, RotationState.Right, axis - 1, reference));
        var board = SearchBoard.Empty;
        for (var y = 0; y <= reference + 2; y++)
        for (var x = 0; x < 10; x++)
            if (!terminal.IsOccupied(x,y) && (y >= reference || x != axis)) board = board.WithCell(x,y);
        return board;
    }
}
