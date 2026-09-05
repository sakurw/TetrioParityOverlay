using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class StructuralSolverPlannerTests
{
    public static void Register(Action<string, Action> run)
    {
        run("exact solver planner selects MITM by size and respects forced domains and memory", Selection);
        run("MITM family adapter retains geometry binding provenance and resumable output", Adapter);
        run("recording a second exact generator does not change path count or ranking", ProvenanceDedup);
    }

    // A deliberately constrained structural-only tiling, not a claimed playable T-spin.
    // The independent end-to-end suites are responsible for movement/spin legality.
    private static StructuralSearchRequest Tiling()
    {
        var terminal = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 6, -1);
        var terminalMask = SearchBitboard.Empty;
        foreach (var cell in terminal.Cells) terminalMask = terminalMask.WithCell(cell.X, cell.Y);
        var anchor = SearchBitboard.Empty;
        for (var y = 0; y < 4; y++) for (var x = 0; x < 4; x++) anchor = anchor.WithCell(x, y);
        var required = SearchBitboard.Empty.WithCell(1, 0);
        var core = new TSpinGoalCore(terminal, [0], required, required, terminalMask, SearchBitboard.Empty, anchor);
        var plan = new PieceFlowPlan(Enumerable.Range(0, 4).Select(index => new PieceTurn(index, CellKind.O,
            PieceFlowHoldAction.None)).Append(new PieceTurn(4, CellKind.T, PieceFlowHoldAction.None)), 4);
        return new(SearchBoard.Empty, new(core, new(0, 4, 0, 4), plan, 1, null), new(1_000_000, 10_000));
    }

    private static void Selection()
    {
        var request = Tiling();
        var planner = new StructuralSolverPlanner();
        var selected = planner.Choose(request);
        Equal(StructuralSolverKind.MeetInTheMiddle, selected.Kind);
        Require(selected.EstimatedLeftHalves > 0 && selected.EstimatedRightHalves > 0, "Half estimate was not computed.");
        Equal(StructuralSolverKind.IndexedDfs, planner.Choose(request, enableMitm: false).Kind);
        Equal(StructuralSolverKind.IndexedDfs, planner.Choose(request, maxEstimatedHalfBytes: 1).Kind);
        var old = request.Goal.Core;
        var forced = new TSpinGoalCore(old.TerminalT, old.TargetClearRows, old.LineRequiredMask.WithCell(0, 0),
            old.RequiredOccupied.WithCell(0, 0), old.RequiredEmpty, old.CornerMask, old.CoreMask);
        Equal(StructuralSolverKind.IndexedDfs, planner.Choose(new(request.Board,
            (request.Goal.Geometry with { Core = forced }).Bind(request.Goal.PieceFlowPlan))).Kind);
        var small = Phase5OracleTests.CreateFixture([CellKind.T], [1]);
        Equal(StructuralSolverKind.IndexedDfs, planner.Choose(new(small.Board, small.Goal)).Kind);
    }

    private static void Adapter()
    {
        var request = Tiling();
        var second = new PieceFlowPlan(request.Goal.PieceFlowPlan.Turns.Select(turn => turn.TurnIndex == 0
            ? turn with { HoldAction = PieceFlowHoldAction.SwapKnownPiece } : turn), 4);
        var binding = new GoalPlanBinding(request.Goal.Geometry, [request.Goal.PieceFlowPlan, second]);
        var expected = new StructuralExactSolver().Solve(request);
        Require(expected.IsComplete && expected.Constructions.Count > 0, "The structural tiling was not a nonempty exact fixture.");
        foreach (var quantum in new[] { 1L, 7L, long.MaxValue })
        {
            var adapter = new MitmGoalFamilySearchCursor(request.Board, [binding], request.Budget);
            var results = new List<BoundStructuralConstruction>();
            for (var slice = 0; !adapter.IsComplete && slice < 100_000; slice++)
                results.AddRange(adapter.Advance(new(TimeSpan.FromSeconds(10), quantum, 1, 1)).BoundConstructions);
            Require(adapter.IsComplete, "MITM adapter lost its finite frontier.");
            Require(expected.Constructions.Select(result => result.StableKey).ToHashSet().SetEquals(
                results.Select(result => result.Construction.StableKey)), "Adapter changed exact constructions.");
            Require(results.All(result => result.Provenance?.GeneratorKind == CandidateGeneratorKind.GoalDirectedMitm &&
                result.Binding.CompatiblePlans.Count == 2), "MITM provenance or an ordered binding was lost.");
            Require(adapter.MitmMetrics.LeftHalfCount > 0 && adapter.MitmMetrics.RightHalfCount > 0 &&
                adapter.MitmMetrics.JoinAttempts > 0 && adapter.MitmMetrics.AcceptedJoins > 0, "MITM work was not actually exercised.");
        }
    }

    private static void ProvenanceDedup()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####.#####", "####.#####", "####.#####"));
        var input = new PieceFlowInput(CellKind.L, [CellKind.I, CellKind.O, CellKind.S], HoldKnowledge.KnownPiece, CellKind.T);
        var search = new GoalDirectedTSpinSearch().Search(new(board, input, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 2),
            structuralBudget: new SearchBudget(2_000_000, 50_000), objective: SearchObjective.ExhaustiveInScope));
        var path = search.AllFirstMoves.First().BestPath;
        var pool = new CandidatePool();
        pool.Add(path);
        var before = pool.TopCandidates.Single();
        Require(pool.AddProvenance(path.GameplayPathKey, new(CandidateGeneratorKind.GoalDirectedMitm)), "Expected added source evidence.");
        Require(!pool.AddProvenance(path.GameplayPathKey, new(CandidateGeneratorKind.GoalDirectedMitm)), "Identical evidence duplicated.");
        var after = pool.TopCandidates.Single();
        Equal(before.Rank, after.Rank);
        Equal(before.TotalPathCount, after.TotalPathCount);
        Equal(1, pool.Count);
        Equal(2, pool.Entries.Single().Provenances.Count);
    }
    private static void Equal<T>(T expected, T actual) => Require(EqualityComparer<T>.Default.Equals(expected, actual), $"Expected {expected}; actual {actual}.");
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
}
