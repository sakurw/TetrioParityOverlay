using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Oracle;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class MeetInTheMiddleTests
{
    private static readonly SearchBudget CompleteBudget = new(
        MaxVisitedStates: 20_000_000,
        MaxResults: 250_000,
        MaxMemoEntries: 1_000_000,
        EnableMemoization: true);

    public static void Register(Action<string, Action> run)
    {
        run("MITM matches the independent oracle for setup zero through two", OracleDifferential);
        run("MITM matches legacy DFS on positive setup-three through setup-six fixtures", PositiveDifferential);
        run("MITM arbitrary state and result slices preserve the exact set", ArbitrarySlices);
        run("MITM pre-cancellation leaves its resumable state unchanged", PreCancellation);
        run("MITM cancellation after an accepted join preserves its outbox", AcceptedJoinCancellationRace);
        run("MITM reports materialized half and join memory metrics", Metrics);
        run("MITM constrained seeded fixtures match legacy DFS", SeededDifferential);
    }

    private static void OracleDifferential()
    {
        Phase5OracleTests.StructuralFixture[] fixtures =
        [
            Phase5OracleTests.CreateFixture([], []),
            Phase5OracleTests.CreateFixture([CellKind.T], [1]),
            Phase5OracleTests.CreateFixture([CellKind.O, CellKind.O], [0, 1, 2, 3]),
        ];

        foreach (var fixture in fixtures)
        {
            var oracle = new ForwardStructuralOracle().Enumerate(
                fixture.Board,
                fixture.Goal,
                maxSetupPieces: 2);
            var mitm = Drain(CreateCursor(fixture.Board, fixture.Goal), long.MaxValue, int.MaxValue);
            SetEqual(
                oracle.Constructions.Select(OracleGeometryKey),
                mitm.Keys,
                $"setup-{fixture.Goal.SetupPieceCount} oracle differential");
            Require(mitm.Keys.Count == mitm.Keys.Distinct(StringComparer.Ordinal).Count(),
                "MITM emitted duplicate setup structures.");
        }
    }

    private static void PositiveDifferential()
    {
        foreach (var setupCount in new[] { 3, 4, 5, 6 })
        {
            var fixture = CreatePositiveFixture(setupCount);
            var expected = Legacy(fixture);
            var actual = Drain(CreateCursor(fixture.Board, fixture.Goal), long.MaxValue, int.MaxValue);
            Require(expected.Count > 0, $"Positive setup-{setupCount} fixture produced no legacy result.");
            SetEqual(expected, actual.Keys, $"positive setup-{setupCount}");
            Require(actual.Cursor.MitmMetrics.AcceptedJoins == actual.Keys.Count,
                "Accepted join count must equal the deduplicated delivered set.");
        }
    }

    private static void ArbitrarySlices()
    {
        var fixture = Phase5OracleTests.CreateFixture(
            [CellKind.O, CellKind.O],
            [0, 1, 2, 3]);
        var baseline = Drain(CreateCursor(fixture.Board, fixture.Goal), long.MaxValue, int.MaxValue);
        for (var quantum = 1; quantum <= 17; quantum++)
        {
            var sliced = Drain(CreateCursor(fixture.Board, fixture.Goal), quantum, resultQuantum: 1);
            SequenceEqual(baseline.Keys, sliced.Keys, $"fixed state quantum {quantum}");
            Equal(baseline.Cursor.Diagnostics, sliced.Cursor.Diagnostics,
                $"fixed state quantum {quantum} diagnostics");
            Equal(baseline.Cursor.MitmMetrics, sliced.Cursor.MitmMetrics,
                $"fixed state quantum {quantum} MITM metrics");
        }

        var random = new Random(0x6D17);
        var randomCursor = CreateCursor(fixture.Board, fixture.Goal);
        var randomKeys = new List<string>();
        long reportedStates = 0;
        for (var slice = 0; !randomCursor.IsComplete && slice < 1_000_000; slice++)
        {
            var result = randomCursor.Advance(Slice(random.Next(1, 18), random.Next(1, 4)));
            reportedStates += result.VisitedStates;
            randomKeys.AddRange(result.Constructions.Select(GeometryKey));
        }

        Require(randomCursor.IsComplete, "Random-quantum MITM cursor did not finish.");
        SequenceEqual(baseline.Keys, randomKeys, "seeded arbitrary slice sequence");
        Equal(
            randomCursor.Diagnostics.LineFillStates + randomCursor.Diagnostics.ScaffoldStates,
            reportedStates,
            "reported versus cumulative MITM states");
    }

    private static void PreCancellation()
    {
        var fixture = CreatePositiveFixture(3);
        var cursor = CreateCursor(fixture.Board, fixture.Goal);
        var prefix = cursor.Advance(Slice(31, 1)).Constructions
            .Select(GeometryKey)
            .ToArray();
        var beforeDiagnostics = cursor.Diagnostics;
        var beforeMetrics = cursor.MitmMetrics;
        var beforeMemory = cursor.EstimatedMemoryBytes;
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        Throws<OperationCanceledException>(() =>
            cursor.Advance(Slice(100, 10), cancellation.Token));
        Equal(beforeDiagnostics, cursor.Diagnostics, "pre-cancel diagnostics");
        Equal(beforeMetrics, cursor.MitmMetrics, "pre-cancel MITM metrics");
        Equal(beforeMemory, cursor.EstimatedMemoryBytes, "pre-cancel retained memory");

        var resumed = Drain(cursor, 13, 1);
        SetEqual(Legacy(fixture), prefix.Concat(resumed.Keys), "pre-cancel resumed set");
    }

    private static void AcceptedJoinCancellationRace()
    {
        var fixture = CreatePositiveFixture(3);
        var baseline = Drain(CreateCursor(fixture.Board, fixture.Goal), long.MaxValue, int.MaxValue);
        var cursor = CreateCursor(fixture.Board, fixture.Goal);
        using var cancellation = new CancellationTokenSource();
        cursor.StepCompleted = () =>
        {
            if (cursor.MitmMetrics.AcceptedJoins > 0)
            {
                cancellation.Cancel();
            }
        };
        Throws<OperationCanceledException>(() =>
            cursor.Advance(Slice(long.MaxValue, int.MaxValue), cancellation.Token));
        Require(cursor.MitmMetrics.AcceptedJoins > 0,
            "Cancellation seam did not run after an accepted join.");
        cursor.StepCompleted = null;
        var resumed = Drain(cursor, 7, 1);
        SetEqual(baseline.Keys, resumed.Keys, "post-join cancellation resumed set");
        Require(resumed.Keys.Count == resumed.Keys.Distinct(StringComparer.Ordinal).Count(),
            "Outbox resume duplicated an accepted join.");
    }

    private static void Metrics()
    {
        var fixture = CreatePositiveFixture(4);
        var run = Drain(CreateCursor(fixture.Board, fixture.Goal), 29, 2);
        var metrics = run.Cursor.MitmMetrics;
        Require(metrics.LeftHalfCount > 0 && metrics.RightHalfCount > 0,
            "Both exact half tables must be materialized.");
        Equal(metrics.LeftHalfCount, (long)metrics.ResidentLeftHalfCount,
            "resident left halves");
        Equal(metrics.RightHalfCount, (long)metrics.ResidentRightHalfCount,
            "resident right halves");
        Equal((metrics.LeftHalfCount + metrics.RightHalfCount) * 4_096,
            metrics.EstimatedHalfBytes,
            "conservative half payload accounting");
        Require(metrics.JoinAttempts >= metrics.AcceptedJoins && metrics.AcceptedJoins > 0,
            "Join counters are inconsistent.");
        Require(run.Cursor.EstimatedMemoryBytes >= metrics.EstimatedHalfBytes,
            "Cursor memory omitted its half tables.");
    }

    private static void SeededDifferential()
    {
        var random = new Random(0x15A7);
        for (var index = 0; index < 8; index++)
        {
            var gaps = Enumerable.Range(0, 6)
                .Where(_ => random.Next(3) != 0)
                .ToArray();
            var pieces = index % 2 == 0
                ? new[] { CellKind.O, CellKind.T }
                : new[] { CellKind.I, CellKind.O };
            var source = Phase5OracleTests.CreateFixture(pieces, gaps);
            var board = index % 3 == 0
                ? source.Board.WithCell(random.Next(0, 6), 2)
                : source.Board;
            var fixture = new MitmFixture(board, source.Goal);
            SetEqual(
                Legacy(fixture),
                Drain(CreateCursor(fixture.Board, fixture.Goal), random.Next(1, 18), 1).Keys,
                $"seeded constrained fixture {index}");
        }
    }

    internal static MitmFixture CreatePositiveFixture(int setupCount)
    {
        if (setupCount is < 3 or > 6)
        {
            throw new ArgumentOutOfRangeException(nameof(setupCount));
        }

        var baseFixture = Phase5OracleTests.CreateFixture(
            [CellKind.O, CellKind.O, CellKind.O],
            Enumerable.Range(0, 6).ToArray());
        if (setupCount == 3)
        {
            return new MitmFixture(baseFixture.Board, baseFixture.Goal);
        }

        var old = baseFixture.Goal;
        var extraRequired = SearchBitboard.Empty;
        for (var x = 0; x < (setupCount - 3) * 2; x++) extraRequired = extraRequired.WithCell(x, 3);
        var core = new TSpinGoalCore(
            old.TerminalT,
            old.TargetClearRows,
            old.Core.LineRequiredMask,
            old.RequiredOccupied | extraRequired,
            old.RequiredEmpty,
            old.CornerMask,
            old.CoreMask | extraRequired);
        var turns = Enumerable.Range(0, setupCount)
            .Select(index => new PieceTurn(index, CellKind.O, PieceFlowHoldAction.None))
            .Append(new PieceTurn(setupCount, CellKind.T, PieceFlowHoldAction.None));
        var plan = new PieceFlowPlan(turns, terminalTurnIndex: setupCount);
        var goal = new TSpinGoal(
            core,
            new AutoConstructionEnvelope(0, SearchBitboard.Width, 0, 4),
            plan,
            minLineFillPieces: 3,
            lowerBandAxisColumn: old.LowerBandAxisColumn);
        return new MitmFixture(baseFixture.Board, goal);
    }

    private static MeetInTheMiddleStructuralCursor CreateCursor(
        SearchBoard board,
        TSpinGoal goal) =>
        (MeetInTheMiddleStructuralCursor)new MeetInTheMiddleStructuralSolver()
            .CreateCursor(new StructuralSearchRequest(board, goal, CompleteBudget));

    private static CursorRun Drain(
        MeetInTheMiddleStructuralCursor cursor,
        long stateQuantum,
        int resultQuantum)
    {
        var keys = new List<string>();
        for (var slice = 0; !cursor.IsComplete && slice < 2_000_000; slice++)
        {
            var result = cursor.Advance(Slice(stateQuantum, resultQuantum));
            keys.AddRange(result.Constructions.Select(GeometryKey));
        }

        Require(cursor.IsComplete, "MITM cursor did not complete within the deterministic slice bound.");
        Require(keys.Count == keys.Distinct(StringComparer.Ordinal).Count(),
            "MITM cursor returned a duplicate construction.");
        return new CursorRun(Array.AsReadOnly(keys.ToArray()), cursor);
    }

    private static IReadOnlyList<string> Legacy(MitmFixture fixture)
    {
        var result = new StructuralExactSolver().Solve(new StructuralSearchRequest(
            fixture.Board,
            fixture.Goal,
            CompleteBudget));
        Require(result.IsComplete, "Legacy DFS did not complete for a constrained differential fixture.");
        return Array.AsReadOnly(result.Constructions.Select(GeometryKey)
            .Order(StringComparer.Ordinal)
            .ToArray());
    }

    private static SearchSliceBudget Slice(long states, int results) => new(
        TimeQuantum: TimeSpan.FromSeconds(30),
        StructuralStateQuantum: states,
        StructuralResultQuantum: results,
        OrderedVerificationQuantum: long.MaxValue);

    private static string GeometryKey(StructuralConstruction construction) =>
        string.Join('|', construction.Placements
            .Select(static placement => StructuralOracleKeys.Placement(
                placement.Piece,
                placement.Mask))
            .Order(StringComparer.Ordinal));

    private static string OracleGeometryKey(OracleStructuralConstruction construction) =>
        string.Join('|', construction.Placements
            .Select(static placement => StructuralOracleKeys.Placement(
                placement.Piece,
                placement.Mask))
            .Order(StringComparer.Ordinal));

    private static void SetEqual(
        IEnumerable<string> expected,
        IEnumerable<string> actual,
        string context)
    {
        var expectedSet = expected.ToHashSet(StringComparer.Ordinal);
        var actualSet = actual.ToHashSet(StringComparer.Ordinal);
        if (expectedSet.SetEquals(actualSet))
        {
            return;
        }

        throw new InvalidOperationException(
            $"{context}: missing=[{string.Join(',', expectedSet.Except(actualSet).Take(5))}], " +
            $"unexpected=[{string.Join(',', actualSet.Except(expectedSet).Take(5))}].");
    }

    private static void SequenceEqual(
        IEnumerable<string> expected,
        IEnumerable<string> actual,
        string context)
    {
        if (!expected.SequenceEqual(actual, StringComparer.Ordinal))
        {
            throw new InvalidOperationException($"{context}: result order or content differed.");
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private static void Equal<T>(T expected, T actual, string context)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException(
                $"{context}: expected {expected}; actual {actual}.");
        }
    }

    private static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    internal sealed record MitmFixture(SearchBoard Board, TSpinGoal Goal);

    private sealed record CursorRun(
        IReadOnlyList<string> Keys,
        MeetInTheMiddleStructuralCursor Cursor);
}
