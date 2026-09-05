using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class StructuralCursorTests
{
    private const int MaximumDrainSlices = 2_000_000;

    private static readonly SearchBudget DefaultBudget = new(
        MaxVisitedStates: 2_000_000,
        MaxResults: 50_000,
        MaxMemoEntries: 500_000,
        EnableMemoization: true);

    private static readonly SearchBudget NoMemoBudget = new(
        MaxVisitedStates: 2_000_000,
        MaxResults: 50_000,
        MaxMemoEntries: 0,
        EnableMemoization: false);

    private static readonly SearchBudget SaturatedMemoBudget = new(
        MaxVisitedStates: 2_000_000,
        MaxResults: 50_000,
        MaxMemoEntries: 1,
        EnableMemoization: true);

    public static void Register(Action<string, Action> run)
    {
        run("structural cursor state quanta 1 through 17 match one-shot and legacy", SmallStateQuantaMatch);
        run("structural cursor random state quanta preserve exact result sets", RandomStateQuantaMatch);
        run("structural cursor remains exact without memo and at memo saturation", MemoBoundariesMatch);
        run("pre-cancelled structural resume preserves cursor state", PreCancelledResumeIsNonMutating);
        run("cancel after structural result preserves the resumable outbox", CancelAfterResultRetainsOutbox);
    }

    private static void SmallStateQuantaMatch()
    {
        foreach (var fixture in CreateFixtures())
        {
            var legacy = RunLegacy(fixture, DefaultBudget);
            var oneShot = RunCursor(
                fixture,
                DefaultBudget,
                static _ => long.MaxValue,
                resultQuantum: int.MaxValue);
            AssertSameKeys(legacy.Keys, oneShot.Keys, $"{fixture.Name}, one-shot versus legacy");
            Equal(
                TotalStates(legacy.Diagnostics),
                TotalStates(oneShot.Diagnostics),
                $"{fixture.Name}, one-shot state count versus legacy");
            Equal(1, oneShot.Slices, $"{fixture.Name}, one-shot slice count");

            for (var quantum = 1; quantum <= 17; quantum++)
            {
                var sliced = RunCursor(
                    fixture,
                    DefaultBudget,
                    _ => quantum,
                    resultQuantum: 1);
                AssertSameKeys(
                    oneShot.Keys,
                    sliced.Keys,
                    $"{fixture.Name}, state quantum {quantum}");
                Equal(
                    oneShot.Diagnostics,
                    sliced.Diagnostics,
                    $"{fixture.Name}, state quantum {quantum} diagnostics");
                Equal(
                    oneShot.ReportedStates,
                    sliced.ReportedStates,
                    $"{fixture.Name}, state quantum {quantum} reported states");
            }
        }
    }

    private static void RandomStateQuantaMatch()
    {
        var fixtureIndex = 0;
        foreach (var fixture in CreateFixtures())
        {
            var legacy = RunLegacy(fixture, DefaultBudget);
            var oneShot = RunCursor(
                fixture,
                DefaultBudget,
                static _ => long.MaxValue,
                resultQuantum: int.MaxValue);
            var random = new Random(0x5EED + fixtureIndex++ * 97);
            var sliced = RunCursor(
                fixture,
                DefaultBudget,
                _ => random.Next(1, 18),
                resultQuantum: 1);

            AssertSameKeys(legacy.Keys, sliced.Keys, $"{fixture.Name}, random quantum versus legacy");
            Equal(oneShot.Diagnostics, sliced.Diagnostics, $"{fixture.Name}, random quantum diagnostics");
            Require(sliced.Slices >= oneShot.Slices, $"{fixture.Name}: slicing unexpectedly reduced slice count.");
        }
    }

    private static void MemoBoundariesMatch()
    {
        foreach (var fixture in CreateFixtures())
        {
            var canonical = RunLegacy(fixture, NoMemoBudget);
            foreach (var budget in new[] { NoMemoBudget, SaturatedMemoBudget })
            {
                var mode = budget.EnableMemoization ? "memo-cap-1" : "no-memo";
                var legacy = RunLegacy(fixture, budget);
                var oneShot = RunCursor(
                    fixture,
                    budget,
                    static _ => long.MaxValue,
                    resultQuantum: int.MaxValue);
                var random = new Random(0xC0DE + fixture.Name.Length * 31 + (budget.EnableMemoization ? 1 : 0));
                var sliced = RunCursor(
                    fixture,
                    budget,
                    _ => random.Next(1, 18),
                    resultQuantum: 1);

                AssertSameKeys(canonical.Keys, legacy.Keys, $"{fixture.Name}, {mode} legacy");
                AssertSameKeys(canonical.Keys, oneShot.Keys, $"{fixture.Name}, {mode} one-shot");
                AssertSameKeys(canonical.Keys, sliced.Keys, $"{fixture.Name}, {mode} sliced");
                Equal(oneShot.Diagnostics, sliced.Diagnostics, $"{fixture.Name}, {mode} diagnostics");
                Equal(
                    TotalStates(legacy.Diagnostics),
                    TotalStates(oneShot.Diagnostics),
                    $"{fixture.Name}, {mode} legacy/cursor state count");

                if (budget.EnableMemoization)
                {
                    Require(oneShot.Diagnostics.MemoEntries <= 1, $"{fixture.Name}: memo cap was exceeded.");
                }
                else
                {
                    Equal(0L, oneShot.Diagnostics.MemoEntries, $"{fixture.Name}, disabled memo entries");
                    Equal(0L, oneShot.Diagnostics.TranspositionHits, $"{fixture.Name}, disabled memo hits");
                }
            }
        }
    }

    private static void PreCancelledResumeIsNonMutating()
    {
        var fixture = CreateFixtures().Single(static fixture => fixture.Name == "roof-branch");
        var baseline = RunCursor(
            fixture,
            DefaultBudget,
            static _ => long.MaxValue,
            resultQuantum: int.MaxValue);
        var solver = new StructuralExactSolver();
        var cursor = solver.CreateCursor(CreateRequest(fixture, DefaultBudget));
        var prefix = cursor.Advance(SliceBudget(stateQuantum: 1, resultQuantum: 1));
        Require(!cursor.IsComplete, "The cancellation fixture completed before it could be interrupted.");

        var beforeDiagnostics = cursor.Diagnostics;
        var beforeMemory = cursor.EstimatedMemoryBytes;
        var beforeCompletion = cursor.IsComplete;
        using (var cancellation = new CancellationTokenSource())
        {
            cancellation.Cancel();
            Throws<OperationCanceledException>(() => cursor.Advance(
                SliceBudget(stateQuantum: 7, resultQuantum: 1),
                cancellation.Token));
        }

        Equal(beforeDiagnostics, cursor.Diagnostics, "pre-cancel diagnostics");
        Equal(beforeMemory, cursor.EstimatedMemoryBytes, "pre-cancel retained memory estimate");
        Equal(beforeCompletion, cursor.IsComplete, "pre-cancel completion state");

        var random = new Random(0xCA11CE);
        var resumed = DrainCursor(
            cursor,
            _ => random.Next(1, 18),
            resultQuantum: 1,
            initialKeys: prefix.Constructions.Select(static construction => construction.StableKey),
            initialReportedStates: prefix.VisitedStates,
            initialSlices: 1);
        AssertSameKeys(baseline.Keys, resumed.Keys, "pre-cancel resume result set");
        Equal(baseline.Diagnostics, resumed.Diagnostics, "pre-cancel resume diagnostics");
        Equal(baseline.ReportedStates, resumed.ReportedStates, "pre-cancel resume state count");
    }

    private static void CancelAfterResultRetainsOutbox()
    {
        var fixture = CreateFixtures().Single(static fixture => fixture.Name == "setup-1");
        var legacy = RunLegacy(fixture, DefaultBudget);
        var uninterrupted = RunCursor(
            fixture,
            DefaultBudget,
            static _ => long.MaxValue,
            resultQuantum: int.MaxValue);
        Require(legacy.Keys.Count > 1, "The cancellation race fixture must contain multiple results.");

        var cursor = (ExactStructuralSearchCursor)new StructuralExactSolver()
            .CreateCursor(CreateRequest(fixture, DefaultBudget));
        using var cancellation = new CancellationTokenSource();
        var cancellationIssued = false;
        cursor.StepCompleted = () =>
        {
            if (!cancellationIssued && cursor.Diagnostics.StructuralCandidates > 0)
            {
                cancellationIssued = true;
                cancellation.Cancel();
            }
        };

        Throws<OperationCanceledException>(() => cursor.Advance(
            SliceBudget(stateQuantum: long.MaxValue, resultQuantum: int.MaxValue),
            cancellation.Token));
        Require(cancellationIssued, "The cursor never reached the deterministic post-result cancel seam.");
        cursor.StepCompleted = null;

        // The throwing call cannot hand its local results to the caller. Its
        // cumulative states are nevertheless valid completed work; the result
        // itself must remain in the cursor-owned outbox for the next Advance.
        var statesBeforeResume = TotalStates(cursor.Diagnostics);
        Require(statesBeforeResume > 0, "The cancelled cursor recorded no completed structural work.");
        Require(!cursor.IsComplete, "A cursor with an undelivered outbox result reported completion.");

        var resumed = DrainCursor(
            cursor,
            static _ => 7,
            resultQuantum: 1,
            initialReportedStates: statesBeforeResume,
            initialSlices: 1);
        AssertSameKeys(legacy.Keys, resumed.Keys, "post-result cancel versus legacy");
        AssertSameKeys(uninterrupted.Keys, resumed.Keys, "post-result cancel versus uninterrupted cursor");
        Equal(uninterrupted.Diagnostics, resumed.Diagnostics, "post-result cancel diagnostics");
        Equal(uninterrupted.ReportedStates, resumed.ReportedStates, "post-result cancel state count");
    }

    private static LegacyRun RunLegacy(CursorFixture fixture, SearchBudget budget)
    {
        var result = new StructuralExactSolver().Solve(CreateRequest(fixture, budget));
        Require(result.IsComplete, $"{fixture.Name}: legacy solver did not complete ({result.StopReason}).");
        var keys = result.Constructions
            .Select(static construction => construction.StableKey)
            .Order(StringComparer.Ordinal)
            .ToArray();
        Require(keys.Length > 0, $"{fixture.Name}: legacy fixture produced no result.");
        Equal(
            keys.Length,
            keys.Distinct(StringComparer.Ordinal).Count(),
            $"{fixture.Name}: legacy duplicate result");
        return new LegacyRun(keys, result.Diagnostics);
    }

    private static CursorRun RunCursor(
        CursorFixture fixture,
        SearchBudget budget,
        Func<int, long> stateQuantum,
        int resultQuantum)
    {
        var cursor = new StructuralExactSolver().CreateCursor(CreateRequest(fixture, budget));
        return DrainCursor(cursor, stateQuantum, resultQuantum);
    }

    private static CursorRun DrainCursor(
        IStructuralSearchCursor cursor,
        Func<int, long> stateQuantum,
        int resultQuantum,
        IEnumerable<string>? initialKeys = null,
        long initialReportedStates = 0,
        int initialSlices = 0)
    {
        var keys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var key in initialKeys ?? [])
        {
            Require(keys.Add(key), $"Duplicate cursor result before resume: {key}.");
        }

        var previousStates = TotalStates(cursor.Diagnostics);
        var reportedStates = initialReportedStates;
        var slices = initialSlices;
        var selectorIndex = 0;
        while (!cursor.IsComplete)
        {
            if (slices >= MaximumDrainSlices)
            {
                throw new InvalidOperationException("Structural cursor exceeded the slice safety bound.");
            }

            var quantum = stateQuantum(selectorIndex++);
            Require(quantum > 0, "The state-quantum selector returned a non-positive value.");
            var slice = cursor.Advance(SliceBudget(quantum, resultQuantum));
            slices++;

            Require(
                slice.YieldReason != StructuralYieldReason.TimeQuantum,
                "A deterministic state-budget test unexpectedly exhausted its ten-second time quantum.");
            Require(
                slice.VisitedStates <= quantum,
                $"A slice visited {slice.VisitedStates} states with a quantum of {quantum}.");
            Equal(cursor.IsComplete, slice.IsComplete, "cursor/slice completion agreement");
            Equal(cursor.Diagnostics, slice.Diagnostics, "cursor/slice diagnostics agreement");

            var currentStates = TotalStates(slice.Diagnostics);
            Equal(
                currentStates - previousStates,
                slice.VisitedStates,
                "slice state delta");
            Require(
                slice.VisitedStates > 0 || slice.Constructions.Count > 0 || cursor.IsComplete,
                "A non-terminal cursor slice made no observable progress.");
            reportedStates += slice.VisitedStates;
            previousStates = currentStates;

            Require(
                slice.Constructions.Count <= resultQuantum,
                "A slice exceeded its result quantum.");
            foreach (var construction in slice.Constructions)
            {
                Require(
                    keys.Add(construction.StableKey),
                    $"Cursor published duplicate construction {construction.StableKey}.");
            }
        }

        var diagnostics = cursor.Diagnostics;
        Equal(TotalStates(diagnostics), reportedStates, "reported/cumulative cursor states");
        var orderedKeys = keys.Order(StringComparer.Ordinal).ToArray();
        Require(orderedKeys.Length > 0, "Structural cursor fixture produced no result.");
        return new CursorRun(orderedKeys, diagnostics, reportedStates, slices);
    }

    private static SearchSliceBudget SliceBudget(long stateQuantum, int resultQuantum) => new(
        TimeQuantum: TimeSpan.FromSeconds(10),
        StructuralStateQuantum: stateQuantum,
        StructuralResultQuantum: resultQuantum,
        OrderedVerificationQuantum: long.MaxValue);

    private static StructuralSearchRequest CreateRequest(CursorFixture fixture, SearchBudget budget) =>
        new(fixture.Board, fixture.Goal, budget);

    private static IEnumerable<CursorFixture> CreateFixtures()
    {
        var setupZero = Phase5OracleTests.CreateFixture([], []);
        yield return new CursorFixture("setup-0", setupZero.Board, setupZero.Goal);

        var setupOne = Phase5OracleTests.CreateFixture([CellKind.T], [1]);
        yield return new CursorFixture("setup-1", setupOne.Board, setupOne.Goal);

        var setupTwo = Phase5OracleTests.CreateFixture(
            [CellKind.O, CellKind.O],
            [0, 1, 2, 3]);
        yield return new CursorFixture("setup-2", setupTwo.Board, setupTwo.Goal);

        var roof = Phase5Tests.CreateCornerScaffoldFixture();
        yield return new CursorFixture("roof-branch", roof.Board, roof.Goal);
    }

    private static long TotalStates(StructuralSearchDiagnostics diagnostics) =>
        diagnostics.LineFillStates + diagnostics.ScaffoldStates;

    private static void AssertSameKeys(
        IReadOnlyList<string> expected,
        IReadOnlyList<string> actual,
        string context)
    {
        if (!expected.SequenceEqual(actual, StringComparer.Ordinal))
        {
            throw new InvalidOperationException(
                $"{context}: expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static void Equal<T>(T expected, T actual, string context)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"{context}: expected {expected}; actual {actual}.");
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

    private sealed record CursorFixture(string Name, SearchBoard Board, TSpinGoal Goal);

    private sealed record LegacyRun(
        IReadOnlyList<string> Keys,
        StructuralSearchDiagnostics Diagnostics);

    private sealed record CursorRun(
        IReadOnlyList<string> Keys,
        StructuralSearchDiagnostics Diagnostics,
        long ReportedStates,
        int Slices);
}
