using TetrioParity.Search.Benchmarking;
using TetrioParity.Search.Models;

var failures = new List<string>();
Run("options accept only total-piece bounds 1..7", OptionsBounds);
Run("fixed Top 5 and no intermediate clears are enforced", FixedModelOptions);
Run("benchmark harness visits every layer deterministically", HarnessOrder);
Run("benchmark percentile uses deterministic nearest-rank", Percentiles);
Phase2Tests.Register(Run);
Phase3Tests.Register(Run);
Phase4Tests.Register(Run);
Phase5Tests.Register(Run);
Phase5OracleTests.Register(Run);
Phase7Tests.Register(Run);
Phase6Tests.Register(Run);
TwoPieceExactTests.Register(Run);
SafeFeasibilityTests.Register(Run);
FinalRotationAlternativeTests.Register(Run);
ProductionPatternCorpusTests.Register(Run);
ProductionPatternGeneratorTests.Register(Run);
ProductionPackAcceptanceTests.Register(Run);
OrderedPrefixKernelTests.Register(Run);
OrderedPrefixCursorTests.Register(Run);
BeamStackTests.Register(Run);
QueueHorizonIntegrationTests.Register(Run);
TerminalPrerequisiteTests.Register(Run);
PositiveFrontierTests.Register(Run);
VerifiedSuffixScopeTests.Register(Run);
ExactLockBoundaryMatcherTests.Register(Run);
VerifiedPlanDagTests.Register(Run);
ImmediateTSpinDiagnosticTests.Register(Run);
PersistentSearchTests.Register(Run);
GoalWorkSchedulerTests.Register(Run);
GoalWorkQueueTests.Register(Run);
HeuristicQueueTests.Register(Run);
StructuralCursorTests.Register(Run);
DiscoveryWorkTests.Register(Run);
SearchReachabilityCacheTests.Register(Run);
PersistentSessionTests.Register(Run);
SearchRerootTests.Register(Run);
VerifiedPlanTrieTests.Register(Run);
StructuralSharingTests.Register(Run);
PlacementCatalogCacheTests.Register(Run);
StructuralSolverPlannerTests.Register(Run);
MeetInTheMiddleTests.Register(Run);
ParkingVerifierTests.Register(Run);
ParkingIntegrationTests.Register(Run);
PatternDatabaseCodecTests.Register(Run);
PatternDatabaseEditorTests.Register(Run);
TfdbPatternImportTests.Register(Run);
PatternRuntimeTests.Register(Run);
HeuristicPortfolioTests.Register(Run);
HeuristicSessionTests.Register(Run);
FinalAcceptanceTests.Register(Run);
PersistentExpandedExactTests.Register(Run);
ExactShallowIntegrationTests.Register(Run);
SearchResearchTests.Register(Run);
DynamicDepthExpansionTests.Register(Run);
ContinuationPatternTests.Register(Run);

if (failures.Count > 0)
{
    Console.Error.WriteLine(string.Join(Environment.NewLine, failures));
    Environment.ExitCode = 1;
    return;
}

Console.WriteLine("All search tests passed.");
return;

void Run(string name, Action test)
{
    // Optional name filters isolate a failing suite; the default still runs all tests.
    if (args.Length != 0 && !args.Any(filter => name.Contains(filter, StringComparison.OrdinalIgnoreCase))) return;
    try
    {
        test();
        Console.WriteLine($"PASS {name}");
    }
    catch (Exception exception)
    {
        failures.Add($"FAIL {name}: {exception.Message}");
    }
}

static void OptionsBounds()
{
    for (var total = 1; total <= 7; total++)
    {
        var options = new TSpinSearchOptions(MaxTotalPieces: total).Validate();
        Equal(total - 1, options.MaxSetupPieces);
    }

    Throws<ArgumentOutOfRangeException>(() =>
        new TSpinSearchOptions(MaxTotalPieces: 0).Validate());
    Throws<ArgumentOutOfRangeException>(() =>
        new TSpinSearchOptions(MaxTotalPieces: 8).Validate());
}

static void FixedModelOptions()
{
    Throws<ArgumentOutOfRangeException>(() =>
        new TSpinSearchOptions(ResultLimit: 4).Validate());
    Throws<ArgumentException>(() =>
        new TSpinSearchOptions(AllowIntermediateLineClears: true).Validate());
}

static void HarnessOrder()
{
    var calls = new List<int>();
    var measured = SearchBenchmarkHarness.Measure(
        total =>
        {
            calls.Add(total);
            return total * 10L;
        },
        samplesPerLayer: 2,
        warmupIterations: 1);

    Equal(15, calls.Count);
    Equal(7, calls[0]);
    SequenceEqual(
        Enumerable.Range(1, 7).SelectMany(total => new[] { total, total }),
        calls.Skip(1));
    SequenceEqual(
        Enumerable.Range(1, 7).SelectMany(total => new[] { total * 10L, total * 10L }),
        measured.Select(static sample => sample.WorkUnits));
}

static void Percentiles()
{
    long[] values = [5, 1, 4, 2, 3];
    Equal(3L, SearchBenchmarkHarness.Percentile(values, 0.5));
    Equal(5L, SearchBenchmarkHarness.Percentile(values, 0.95));
    Equal(5L, SearchBenchmarkHarness.Percentile(values, 0.99));
}

static void Equal<T>(T expected, T actual)
{
    if (!EqualityComparer<T>.Default.Equals(expected, actual))
    {
        throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
    }
}

static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
{
    if (!expected.SequenceEqual(actual))
    {
        throw new InvalidOperationException(
            $"Expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
    }
}

static void Throws<TException>(Action action)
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
