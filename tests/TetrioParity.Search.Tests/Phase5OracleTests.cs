using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Oracle;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

internal static class Phase5OracleTests
{
    public static void Register(Action<string, Action> run)
    {
        run("phase 5 solver exactly matches forward oracle for N=0", ZeroSetupMatches);
        run("phase 5 solver exactly matches multi-result forward oracle for N=1", OneSetupMatches);
        run("phase 5 solver exactly matches same-kind forward oracle for N=2", TwoSetupMatches);
    }

    private static void ZeroSetupMatches()
    {
        var fixture = CreateFixture([], []);
        CompareCompleteResultSets(fixture, expectedCount: 1, alsoWithoutMemo: false);
    }

    private static void OneSetupMatches()
    {
        // One setup T can fill the sole row gap with its Right, Reverse, or
        // Left footprint. This intentionally exercises a non-singleton result
        // set so the comparison catches both missing and invented branches.
        var fixture = CreateFixture([CellKind.T], [1]);
        CompareCompleteResultSets(fixture, expectedCount: 3, alsoWithoutMemo: true);
    }

    private static void TwoSetupMatches()
    {
        // Equal-kind occurrence exchange must not duplicate the unique pair of
        // floor O masks covering x=0..3.
        var fixture = CreateFixture([CellKind.O, CellKind.O], [0, 1, 2, 3]);
        var solver = CompareCompleteResultSets(
            fixture,
            expectedCount: 1,
            alsoWithoutMemo: true);
        var construction = solver.Constructions.Single();
        Equal(2, construction.Placements.Count);
        Equal(2, construction.Placements
            .Select(static placement => placement.Occurrence.Index)
            .Distinct()
            .Count());
    }

    private static StructuralSearchResult CompareCompleteResultSets(
        StructuralFixture fixture,
        int expectedCount,
        bool alsoWithoutMemo)
    {
        var oracle = new ForwardStructuralOracle().Enumerate(
            fixture.Board,
            fixture.Goal,
            maxSetupPieces: 2);
        var solver = Solve(fixture, enableMemoization: true);

        True(solver.IsComplete);
        Equal(expectedCount, oracle.Constructions.Count);
        Equal(expectedCount, solver.Constructions.Count);
        var oracleKeys = oracle.Constructions
            .Select(static construction => construction.StableKey)
            .ToHashSet(StringComparer.Ordinal);
        var solverKeys = solver.Constructions
            .Select(GeometryKey)
            .ToHashSet(StringComparer.Ordinal);
        Equal(solver.Constructions.Count, solverKeys.Count);
        SetEqual(oracleKeys, solverKeys);

        var oracleBoards = oracle.Constructions.ToDictionary(
            static construction => construction.StableKey,
            static construction => construction.SetupBoard,
            StringComparer.Ordinal);
        foreach (var construction in solver.Constructions)
        {
            Equal(oracleBoards[GeometryKey(construction)], construction.SetupBoard);
        }

        if (alsoWithoutMemo)
        {
            var withoutMemo = Solve(fixture, enableMemoization: false);
            True(withoutMemo.IsComplete);
            SetEqual(
                oracleKeys,
                withoutMemo.Constructions
                    .Select(GeometryKey)
                    .ToHashSet(StringComparer.Ordinal));
        }

        return solver;
    }

    private static StructuralSearchResult Solve(
        StructuralFixture fixture,
        bool enableMemoization) =>
        new StructuralExactSolver().Solve(new StructuralSearchRequest(
            fixture.Board,
            fixture.Goal,
            new SearchBudget(
                MaxVisitedStates: 2_000_000,
                MaxResults: 10_000,
                MaxMemoEntries: enableMemoization ? 500_000 : 0,
                EnableMemoization: enableMemoization)));

    internal static StructuralFixture CreateFixture(
        IReadOnlyList<CellKind> setupPieces,
        IReadOnlyCollection<int> missingLineColumns)
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 6,
            originY: -1);
        var terminalMask = ToMask(terminal.Cells);
        var board = SearchBoard.Empty;
        var missing = missingLineColumns.ToHashSet();
        foreach (var x in NonTerminalLineColumns)
        {
            if (!missing.Contains(x))
            {
                board = board.WithCell(x, 0);
            }
        }

        // With the two below-board corners this is the third occupied corner.
        board = board.WithCell(6, 1);

        var lineRequired = Mask(NonTerminalLineColumns.Select(static x => (x, 0)));
        var requiredOccupied = lineRequired.WithCell(6, 1);
        if (setupPieces.SequenceEqual([CellKind.O, CellKind.O]))
        {
            // Pin the upper half of both O pieces as well as their line cells.
            for (var x = 0; x <= 3; x++)
            {
                requiredOccupied = requiredOccupied.WithCell(x, 1);
            }
        }

        var cornerMask = Mask([(6, 1), (8, 1)]);
        var fullTargetRow = Mask(Enumerable.Range(0, SearchBitboard.Width)
            .Select(static x => (x, 0)));
        var coreMask = fullTargetRow | terminalMask | cornerMask | requiredOccupied;
        var core = new TSpinGoalCore(
            terminal,
            targetClearRows: [0],
            lineRequired,
            requiredOccupied,
            requiredEmpty: terminalMask,
            cornerMask,
            coreMask);

        var turns = setupPieces
            .Select((piece, index) => new PieceTurn(index, piece, PieceFlowHoldAction.None))
            .Append(new PieceTurn(setupPieces.Count, CellKind.T, PieceFlowHoldAction.None));
        var plan = new PieceFlowPlan(turns, terminalTurnIndex: setupPieces.Count);
        var goal = new TSpinGoal(
            core,
            new AutoConstructionEnvelope(0, SearchBitboard.Width, 0, 3),
            plan,
            minLineFillPieces: setupPieces.Count,
            lowerBandAxisColumn: null);
        return new StructuralFixture(board, goal);
    }

    private static string GeometryKey(StructuralConstruction construction) =>
        string.Join('|', construction.Placements
            .Select(static placement => StructuralOracleKeys.Placement(
                placement.Piece,
                placement.Mask))
            .Order(StringComparer.Ordinal));

    private static SearchBitboard ToMask(IEnumerable<GameplayGridPoint> cells) =>
        Mask(cells.Select(static cell => (cell.X, cell.Y)));

    private static SearchBitboard Mask(IEnumerable<(int X, int Y)> cells)
    {
        var result = SearchBitboard.Empty;
        foreach (var (x, y) in cells)
        {
            result = result.WithCell(x, y);
        }

        return result;
    }

    private static void SetEqual(
        IReadOnlySet<string> expected,
        IReadOnlySet<string> actual)
    {
        if (expected.SetEquals(actual))
        {
            return;
        }

        var missing = expected.Except(actual).Take(5);
        var unexpected = actual.Except(expected).Take(5);
        throw new InvalidOperationException(
            $"Geometry sets differ. Missing=[{string.Join(", ", missing)}], " +
            $"unexpected=[{string.Join(", ", unexpected)}].");
    }

    private static void Equal<T>(T expected, T actual)
        where T : notnull
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true; actual false.");
        }
    }

    private static IReadOnlyList<int> NonTerminalLineColumns { get; } =
        [0, 1, 2, 3, 4, 5, 9];

    internal sealed record StructuralFixture(SearchBoard Board, TSpinGoal Goal);
}
