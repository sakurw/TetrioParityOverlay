using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class StructuralSharingTests
{
    private static readonly SearchBudget Budget = new(2_000_000, 100_000, 200_000);

    public static void Register(Action<string, Action> run)
    {
        run("geometry binding shares unordered setup while preserving each ordered plan", PlanBinding);
        run("corner alternatives share one line-fill frontier with exact roof result sets", CornerSharing);
        run("indexed family MRV matches legacy on small and seeded constrained fixtures", IndexedDifferential);
        run("structural full keys and compact placement sets preserve exact identity", ExactKeys);
        run("persistent discovery records real plan and corner reuse", DiscoveryReuse);
    }

    private static void PlanBinding()
    {
        var fixture = Phase5OracleTests.CreateFixture([CellKind.I, CellKind.O], [0, 1, 2, 3, 4, 5]);
        var otherPlan = new PieceFlowPlan([
            new(0, CellKind.O, PieceFlowHoldAction.SwapKnownPiece),
            new(1, CellKind.I, PieceFlowHoldAction.SwapKnownPiece),
            new(2, CellKind.T, PieceFlowHoldAction.SwapKnownPiece)], 2);
        var otherGoal = fixture.Goal.Geometry.Bind(otherPlan);
        Equal(StructuralProblemKey.Create(fixture.Board, fixture.Goal.Geometry),
            StructuralProblemKey.Create(fixture.Board, otherGoal.Geometry));
        var binding = new GoalPlanBinding(fixture.Goal.Geometry, [fixture.Goal.PieceFlowPlan, otherPlan]);
        var cursor = new GoalFamilySearchCursor(fixture.Board, [binding], Budget);
        var results = Drain(cursor, 3);
        Require(results.Count > 0, "The multiset fixture must contain actual structural solutions.");
        Equal(1L, cursor.PlanBindingsReused);
        foreach (var plan in binding.CompatiblePlans)
        {
            var goal = binding.Geometry.Bind(plan);
            var old = Legacy(fixture.Board, goal);
            SetEqual(old.Select(result => result.StableKey), results.Select(result => result.Construction.StableKey));
            var expectedOrdered = new HashSet<string>();
            var actualOrdered = new HashSet<string>();
            var verifier = new OrderedConstructionVerifier();
            foreach (var result in old)
                expectedOrdered.UnionWith(verifier.Verify(fixture.Board, goal, result.Placements, plan,
                    MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus).Constructions.Select(path => path.GameplayPathKey));
            foreach (var result in results)
            {
                var occurrences = plan.Turns.Take(2).Select((turn, index) => new PieceOccurrence(index, turn.Piece)).ToArray();
                var rebound = StructuralPlacementHelpers.AssignOccurrences(
                    result.Construction.Placements.Select(StructuralPlacementHelpers.ToCanonical), occurrences);
                Require(rebound.All(placement => placement.Piece == occurrences[placement.Occurrence.Index].Piece),
                    "An old plan's occurrence identity leaked into the new order.");
                actualOrdered.UnionWith(verifier.Verify(fixture.Board, goal, rebound, plan,
                    MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus).Constructions.Select(path => path.GameplayPathKey));
            }
            SetEqual(expectedOrdered, actualOrdered);
        }
    }

    private static void CornerSharing()
    {
        var fixture = Phase5OracleTests.CreateFixture([CellKind.T], [1]);
        var core = fixture.Goal.Core;
        var alternateCore = new TSpinGoalCore(core.TerminalT, core.TargetClearRows, core.LineRequiredMask,
            core.RequiredOccupied.WithCell(1, 1), core.RequiredEmpty, core.CornerMask.WithCell(1, 1), core.CoreMask);
        var alternate = fixture.Goal.Geometry with { Core = alternateCore };
        GoalPlanBinding[] bindings = [new(fixture.Goal.Geometry, [fixture.Goal.PieceFlowPlan]),
            new(alternate, [fixture.Goal.PieceFlowPlan])];
        var single = new GoalFamilySearchCursor(fixture.Board, [bindings[0]], Budget);
        _ = Drain(single, long.MaxValue);
        var whole = new GoalFamilySearchCursor(fixture.Board, bindings, Budget);
        var expected = Drain(whole, long.MaxValue);
        Equal(single.Diagnostics.LineFillStates, whole.Diagnostics.LineFillStates);
        Equal(single.Diagnostics.LineFillPartials, whole.LineFillReuses);
        Require(whole.LineFillReuses > 0, "No shared partial actually reached a second roof alternative.");
        foreach (var binding in bindings)
        {
            var key = StructuralProblemKey.Create(fixture.Board, binding.Geometry);
            SetEqual(Legacy(fixture.Board, binding.Geometry.Bind(binding.CompatiblePlans[0])).Select(result => result.StableKey),
                expected.Where(result => StructuralProblemKey.Create(fixture.Board, result.Binding.Geometry) == key)
                    .Select(result => result.Construction.StableKey));
        }
        for (var quantum = 1; quantum <= 7; quantum++)
        {
            var sliced = new GoalFamilySearchCursor(fixture.Board, bindings, Budget);
            using var cancelled = new CancellationTokenSource();
            cancelled.Cancel();
            try { sliced.Advance(SearchSliceBudget.Unlimited, cancelled.Token); throw new InvalidOperationException("Expected cancellation."); }
            catch (OperationCanceledException) { }
            Equal(0L, sliced.Diagnostics.LineFillStates);
            var actual = Drain(sliced, quantum);
            SetEqual(expected.Select(Key), actual.Select(Key));
            Equal(whole.Diagnostics, sliced.Diagnostics);
        }
        string Key(BoundStructuralConstruction result) =>
            $"{StructuralProblemKey.Create(fixture.Board, result.Binding.Geometry)}|{result.Construction.StableKey}";
    }

    private static void IndexedDifferential()
    {
        var fixtures = new List<Phase5OracleTests.StructuralFixture>
        {
            Phase5OracleTests.CreateFixture([], []),
            Phase5OracleTests.CreateFixture([CellKind.T], [1]),
            Phase5OracleTests.CreateFixture([CellKind.O, CellKind.O], [0, 1, 2, 3]),
        };
        var roof = Phase5Tests.CreateCornerScaffoldFixture();
        fixtures.Add(new(roof.Board, roof.Goal));
        var random = new Random(0x5F123);
        for (var index = 0; index < 24; index++)
        {
            CellKind[] pieces = index % 3 == 0 ? [CellKind.I, CellKind.O] :
                index % 3 == 1 ? [CellKind.T] : [CellKind.O, CellKind.T];
            var gaps = Enumerable.Range(0, 6).Where(_ => random.Next(2) == 0).ToArray();
            var fixture = Phase5OracleTests.CreateFixture(pieces, gaps);
            if (index % 2 == 0) fixture = fixture with { Board = fixture.Board.WithCell(random.Next(6), 2) };
            fixtures.Add(fixture);
        }
        foreach (var fixture in fixtures)
        {
            var cursor = new GoalFamilySearchCursor(fixture.Board,
                [new(fixture.Goal.Geometry, [fixture.Goal.PieceFlowPlan])], Budget);
            SetEqual(Legacy(fixture.Board, fixture.Goal).Select(result => result.StableKey),
                Drain(cursor, 11).Select(result => result.Construction.StableKey));
        }
    }

    private static void ExactKeys()
    {
        var fixture = Phase5OracleTests.CreateFixture([CellKind.O, CellKind.O], [0, 1, 2, 3]);
        var key = StructuralProblemKey.Create(fixture.Board, fixture.Goal.Geometry);
        Require(key != key with { InitialBoard = fixture.Board.WithCell(0, 39) }, "Hidden rows must identify the structural root.");
        Require(key != key with { RequiredOccupied = key.RequiredOccupied.WithCell(8, 39) }, "Required occupancy was omitted.");
        Require(key != key with { ConstructionPolicy = ConstructionPolicy.ExactOneParking }, "Policy was omitted.");
        var solution = Legacy(fixture.Board, fixture.Goal).Single();
        var placements = solution.Placements.Select(StructuralPlacementHelpers.ToCanonical).ToArray();
        Equal(CompactPlacementSet.Create(placements), CompactPlacementSet.Create(placements.Reverse().ToArray()));
        var changed = placements.ToArray();
        changed[0] = changed[0] with { Piece = CellKind.I };
        Require(CompactPlacementSet.Create(placements) != CompactPlacementSet.Create(changed), "Piece identity was omitted.");
        var collisionMap = new Dictionary<StructuralProblemKey, int>(new ConstantHashComparer())
        { [key] = 1, [key with { LowerBandAxisColumn = 7 }] = 2 };
        Equal(2, collisionMap.Count);
    }

    private static void DiscoveryReuse()
    {
        var fixture = Phase5OracleTests.CreateFixture([CellKind.I, CellKind.O], [0, 1, 2, 3, 4, 5]);
        var input = new PieceFlowInput(CellKind.I, [CellKind.T, CellKind.L, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece, CellKind.O);
        var request = new GoalDirectedSearchRequest(fixture.Board, input, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 3), structuralBudget: Budget);
        using var work = new GoalDirectedDiscoveryWork(request, new PieceFlowAnalyzer().Analyze(input, 3));
        var pool = new CandidatePool();
        var evaluated = new HashSet<string>();
        for (var index = 0; index < 100 && (work.SharingMetrics.PlanSolvesAvoided == 0 ||
             work.SharingMetrics.LineFillReuses == 0); index++)
            work.Advance(new(TimeSpan.FromMilliseconds(100), 2_000, 50, 50), pool, evaluated);
        Require(work.SharingMetrics.PlanSolvesAvoided > 0, "No compatible order reused a structural solve.");
        Require(work.SharingMetrics.LineFillReuses > 0, "No generated corner alternative reused line-fill.");
        Require(work.SharingMetrics.CatalogHits > 0, "No base catalog was shared across goal families.");
    }

    private static IReadOnlyList<StructuralConstruction> Legacy(SearchBoard board, TSpinGoal goal)
    {
        var result = new StructuralExactSolver().Solve(new(board, goal, Budget));
        Require(result.IsComplete, "The differential legacy scope did not finish.");
        return result.Constructions;
    }

    private static List<BoundStructuralConstruction> Drain(GoalFamilySearchCursor cursor, long quantum)
    {
        var result = new List<BoundStructuralConstruction>();
        for (var index = 0; !cursor.IsComplete && index < 100_000; index++)
            result.AddRange(cursor.Advance(new(TimeSpan.FromSeconds(10), quantum, quantum == long.MaxValue ? int.MaxValue : 1, 1)).BoundConstructions);
        Require(cursor.IsComplete, "Shared cursor did not complete.");
        return result;
    }
    private sealed class ConstantHashComparer : IEqualityComparer<StructuralProblemKey>
    {
        public bool Equals(StructuralProblemKey x, StructuralProblemKey y) => x == y;
        public int GetHashCode(StructuralProblemKey obj) => 0;
    }
    private static void SetEqual(IEnumerable<string> expected, IEnumerable<string> actual) =>
        Require(expected.ToHashSet(StringComparer.Ordinal).SetEquals(actual), "Exact construction/path sets differ.");
    private static void Equal<T>(T expected, T actual) =>
        Require(EqualityComparer<T>.Default.Equals(expected, actual), $"Expected {expected}; actual {actual}.");
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
}
