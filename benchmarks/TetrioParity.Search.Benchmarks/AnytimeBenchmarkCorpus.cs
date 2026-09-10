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
        var scenarios = new List<AnytimeScenario>
        {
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
        };
        scenarios.AddRange(CreateStressScenarios(ready, well));
        return scenarios;
    }

    private static IEnumerable<AnytimeScenario> CreateStressScenarios(SearchBoard ready, SearchBoard well)
    {
        // Deterministic benchmark-only expansion. These cases intentionally vary
        // physical board, flow, HOLD knowledge and movement rules so grouping by
        // SearchSessionKey cannot collapse the corpus back to a handful of roots.
        var flows = new[] { "IOLZJTS", "OILZJTS", "LZIOJST", "JOSLIZT" };

        var index = 0;
        foreach (var axis in new[] { 1, 4, 7 })
        foreach (var reference in new[] { 3, 6, 9, 12 })
        {
            var board = TripleWell(axis, reference)
                .WithCell(axis, reference + 4)
                .WithCell(axis, reference + 5);
            yield return new($"stress-tst-{axis}-{reference}",
                "Deep/high TST geometry with competing setup order", board,
                Flow(flows[index++ % flows.Length]));
        }

        var permutations = new[]
        {
            "IOLZJTS", "OILZJTS", "LIOZJST", "ZIOLJST",
            "JOLIZST", "SILOJZT", "ILZOSJT", "OSJILZT",
        };
        for (var i = 0; i < permutations.Length; i++)
        {
            var board = i % 2 == 0 ? SearchBoard.Empty : SearchBoard.Empty.WithCell((i * 3) % 10, 0);
            yield return new($"stress-order-{i + 1:00}",
                "Seven-piece setup-order sensitivity", board, Flow(permutations[i]));
        }

        // Additional deep orderings chosen to keep T late while varying the five
        // setup pieces substantially. The earlier 8-case set was useful, but the
        // enlarged corpus still had many 1-second all-method ties from roots that
        // produced no candidate at all. These cases are intentionally biased toward
        // roots that exercise deep scheduling and usually publish a candidate.
        var deepPermutations = new[]
        {
            "IOZLJST", "IZOLJST", "OLIZJST", "OZILJST",
            "LZOIJST", "LJOIZST", "ZOLIJST", "ZLOIJST",
            "JILOSZT", "JZILOST", "SIOLJZT", "SZILJOT",
            "IJSOLZT", "OZJLITS", "LJSOIZT", "ZJOSILT",
        };
        for (var i = 0; i < deepPermutations.Length; i++)
        {
            yield return new($"stress-order-deep-{i + 1:00}",
                "Late-T seven-piece ordering for scheduler discrimination",
                SearchBoard.Empty, Flow(deepPermutations[i]));
        }

        var currents = new[] { CellKind.I, CellKind.O, CellKind.L, CellKind.S, CellKind.Z, CellKind.J };
        var queues = new[] { "IOSZJLT", "OILZJST", "LJOSIZT", "SZJLIOT", "ZILOSJT", "JOSLIZT" };
        for (var i = 0; i < currents.Length; i++)
        {
            var board = i < 3 ? well : TripleWell(4, 3 + i);
            var flow = new PieceFlowInput(currents[i], Pieces(queues[i]), HoldKnowledge.KnownPiece, CellKind.T);
            yield return new($"stress-held-{i + 1:00}",
                "Known held T with a different current/queue pressure profile", board, flow);
        }


        var heldDeepQueues = new[]
        {
            "IZOSJLT", "OZILJST", "LJZOSIT", "SJOILZT",
            "ZLJOSIT", "JZIOLST", "ILJOSZT", "OSZILJT",
        };
        for (var i = 0; i < heldDeepQueues.Length; i++)
        {
            var current = currents[i % currents.Length];
            var board = well.WithCell((i * 3 + 2) % 10, 5 + i / 4);
            var flow = new PieceFlowInput(current, Pieces(heldDeepQueues[i]), HoldKnowledge.KnownPiece, CellKind.T);
            yield return new($"stress-held-deep-{i + 1:00}",
                "Held-T pressure with a perturbed well and deeper alternative search", board, flow);
        }

        for (var i = 0; i < 8; i++)
        {
            var x = (i * 3 + 1) % 10;
            var y = 4 + i / 4;
            var board = ready.WithCell(x, y);
            yield return new($"stress-ready-{i + 1:00}",
                "Ready TSD root perturbed by a high blocker", board,
                Flow(flows[i % flows.Length]), Allow180: i % 3 != 0);
        }

        // ML corpus expansion: deterministic seven-piece permutations with T kept
        // late enough to create non-trivial structural work. The matrix varies the
        // board, queue order and 180 rule independently, increasing physical roots
        // rather than duplicating labels for the same SearchSessionKey.
        var mlFlows = new List<string>();
        const string setup = "IOLJSZ";
        foreach (var reverse in new[] { false, true })
        foreach (var shift in Enumerable.Range(0, setup.Length))
        foreach (var tIndex in new[] { 4, 5, 6 })
        {
            var rotated = new string(Enumerable.Range(0, setup.Length)
                .Select(offset => setup[(shift + (reverse ? -offset : offset) + setup.Length * 2) % setup.Length])
                .ToArray());
            var chars = rotated.ToList();
            chars.Insert(tIndex, 'T');
            var flow = new string(chars.ToArray());
            if (!mlFlows.Contains(flow, StringComparer.Ordinal)) mlFlows.Add(flow);
        }

        for (var i = 0; i < mlFlows.Count; i++)
        {
            var x = (i * 7 + 1) % 10;
            var y = 4 + i % 4;
            var board = (i % 3) switch
            {
                0 => ready.WithCell(x, y),
                1 => well.WithCell(x, y + 1),
                _ => TripleWell(new[] { 1, 4, 7 }[i % 3], 3 + (i % 4) * 2)
                    .WithCell((x + 3) % 10, 9 + i % 3),
            };
            yield return new($"stress-ml-flow-{i + 1:00}",
                "Expanded queue/geometry sample for learned goal discrimination", board,
                Flow(mlFlows[i]), Allow180: i % 4 != 0);
        }

        // A second family keeps T in HOLD and perturbs a ready/well geometry. This
        // supplies examples where the same terminal family competes with different
        // current-piece and queue pressure, which was sparse in the original corpus.
        for (var i = 0; i < 24; i++)
        {
            var current = currents[i % currents.Length];
            var source = mlFlows[(i * 5) % mlFlows.Count];
            var queue = source.Replace("T", string.Empty, StringComparison.Ordinal) + "T";
            var x1 = (i * 3 + 2) % 10;
            var x2 = (i * 7 + 5) % 10;
            var board = (i % 2 == 0 ? well : ready)
                .WithCell(x1, 5 + i % 3)
                .WithCell(x2, 8 + i % 4);
            var flow = new PieceFlowInput(current, Pieces(queue), HoldKnowledge.KnownPiece, CellKind.T);
            yield return new($"stress-ml-held-{i + 1:00}",
                "Expanded held-T sample with deterministic board perturbations", board, flow,
                Allow180: i % 5 != 0);
        }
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
