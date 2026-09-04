using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Mock;
using TetrioParity.Engine;
using TetrioParity.Engine.Models;

var suite = new TestSuite();

suite.Run("empty board selects column 1", () =>
{
    var axis = new DeepestColumnAxisSelector().Select(new BoardSnapshot());
    Assert.Equal(0, axis);
});

suite.Run("deepest surface wins", () =>
{
    var board = BoardSnapshot.FromBottomRows(
        "JJ.JJJJJJJ",
        "JJ.JJJJJJJ",
        "J..JJJJJJJ");
    var axis = new DeepestColumnAxisSelector().Select(board);
    Assert.Equal(2, axis);
});

suite.Run("equal depth selects leftmost", () =>
{
    var board = BoardSnapshot.FromBottomRows(
        "J.JJJJJ.JJ",
        "J.JJJJJ.JJ");
    var axis = new DeepestColumnAxisSelector().Select(board);
    Assert.Equal(1, axis);
});

suite.Run("empty board exposes axis without inventing reference or parity", () =>
{
    var analyzer = new CheckerboardParityAnalyzer();
    var evaluation = analyzer.Evaluate(new BoardSnapshot());

    Assert.Equal(0, evaluation.AxisColumn);
    Assert.Equal(0, evaluation.AxisSurfaceHeight);
    Assert.Null(evaluation.ReferenceRow);
    Assert.Null(evaluation.Parity);
    Assert.Null(analyzer.Analyze(new BoardSnapshot()));
});

suite.Run("default analyzer selects two rows above highest occupied adjacent pair", () =>
{
    var board = BoardSnapshot.FromBottomRows("####.#####")
        .WithCell(3, 6, CellKind.T)
        .WithCell(5, 6, CellKind.Z);
    var evaluation = new CheckerboardParityAnalyzer().Evaluate(board);
    var analysis = Assert.NotNull(evaluation.Parity);

    Assert.Equal(4, evaluation.AxisColumn);
    Assert.Equal(8, evaluation.ReferenceRow ?? -1);
    Assert.Equal(9, evaluation.ReferenceRowNumber ?? -1);
    Assert.Equal(8, analysis.ReferenceRow);
});

suite.Run("positive checkerboard difference maps to gamma", () =>
{
    var board = new BoardSnapshot()
        .WithCell(0, 0, CellKind.Garbage)
        .WithCell(1, 1, CellKind.Garbage);
    var analyzer = new CheckerboardParityAnalyzer(
        new FixedAxisSelector(4),
        new FixedRowSelector(0));
    var analysis = Assert.NotNull(analyzer.Analyze(board));
    Assert.Equal(2, analysis.Left.Difference);
    Assert.Equal(ParityType.Gamma, analysis.Left.Type);
});

suite.Run("negative difference normalizes to delta", () =>
{
    var board = new BoardSnapshot().WithCell(1, 0, CellKind.Garbage);
    var analyzer = new CheckerboardParityAnalyzer(
        new FixedAxisSelector(4),
        new FixedRowSelector(0));
    var analysis = Assert.NotNull(analyzer.Analyze(board));
    Assert.Equal(-1, analysis.Left.Difference);
    Assert.Equal(3, analysis.Left.Residue);
    Assert.Equal(ParityType.Delta, analysis.Left.Type);
});

suite.Run("canonical state orders even side before odd side", () =>
{
    var board = new BoardSnapshot().WithCell(0, 0, CellKind.Garbage);
    var analyzer = new CheckerboardParityAnalyzer(
        new FixedAxisSelector(3),
        new FixedRowSelector(0));
    var analysis = Assert.NotNull(analyzer.Analyze(board));
    Assert.False(analysis.Left.HasEvenWidth);
    Assert.True(analysis.Right.HasEvenWidth);
    Assert.Equal($"{analysis.Right.Type.Symbol()}{analysis.Left.Type.Symbol()}", analysis.StateName);
});

suite.Run("default mock scenarios retain distinct parity above the TSD reference", () =>
{
    var scenarios = MockScenarioFactory.CreateDefaultSet();
    var analyzer = new CheckerboardParityAnalyzer();
    var first = Assert.NotNull(analyzer.Evaluate(scenarios[0].Board).Parity);
    var second = Assert.NotNull(analyzer.Evaluate(scenarios[1].Board).Parity);
    var third = Assert.NotNull(analyzer.Evaluate(scenarios[2].Board).Parity);

    Assert.Equal(6, first.ReferenceRow);
    Assert.Equal(6, second.ReferenceRow);
    Assert.Equal(6, third.ReferenceRow);
    Assert.Equal(ParityType.Alpha, first.Left.Type);
    Assert.Equal(ParityType.Beta, first.Right.Type);
    Assert.Equal(ParityType.Beta, second.Left.Type);
    Assert.Equal(ParityType.Beta, second.Right.Type);
    Assert.Equal(ParityType.Beta, third.Left.Type);
    Assert.Equal(ParityType.Delta, third.Right.Type);
});

suite.Run("reducer retains next queue and board-derived parity atomically", () =>
{
    var reducer = new AnalysisReducer();
    var board = BoardSnapshot.FromBottomRows("####.#####");
    reducer.Reduce(new BoardObserved(new BoardObservation(board, 0.99, 1, "test")));
    var snapshot = reducer.Reduce(new NextObserved(new NextObservation(
        [CellKind.T, CellKind.I], 0.98, 2, "test-profile")));
    var parity = Assert.NotNull(snapshot.Parity);

    Assert.Equal(2, parity.ReferenceRow);
    Assert.Equal(2, snapshot.NextQueue.Count);
    Assert.Equal(0.98, snapshot.Confidence, 0.0001);
});

suite.Run("reducer keeps confirmed axis when no reference row exists", () =>
{
    var snapshot = new AnalysisReducer().Reduce(new BoardObserved(
        new BoardObservation(new BoardSnapshot(), 1, 1, "empty-board")));

    Assert.Null(snapshot.Parity);
    Assert.Equal(0, snapshot.BoardAxisColumn ?? -1);
    Assert.Null(snapshot.BoardReferenceRow);
    Assert.Equal(SyncState.Mock, snapshot.SyncState);
});

PtAlgebraTests.Register(suite);
UnifiedTerrainTransitionTests.Register(suite);
PlacementCandidateConsensusTests.Register(suite);
GameplayRuleTests.Register(suite);

suite.Complete();

internal sealed class FixedAxisSelector(int column) : IAxisSelector
{
    public int Select(BoardSnapshot board) => column;
}

internal sealed class FixedRowSelector(int row) : IReferenceRowSelector
{
    public int? Select(BoardSnapshot board, int axisColumn) => row;
}

internal sealed class TestSuite
{
    private int _passed;
    private int _failed;

    public void Run(string name, Action test)
    {
        try
        {
            test();
            _passed++;
            Console.WriteLine($"PASS  {name}");
        }
        catch (Exception exception)
        {
            _failed++;
            Console.WriteLine($"FAIL  {name}");
            Console.WriteLine($"      {exception.Message}");
        }
    }

    public void Complete()
    {
        Console.WriteLine();
        Console.WriteLine($"{_passed} passed, {_failed} failed");
        Environment.ExitCode = _failed == 0 ? 0 : 1;
    }
}

internal static class Assert
{
    public static void Equal<T>(T expected, T actual)
        where T : notnull
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}, got {actual}.");
        }
    }

    public static void Equal(double expected, double actual, double tolerance)
    {
        if (Math.Abs(expected - actual) > tolerance)
        {
            throw new InvalidOperationException($"Expected {expected}, got {actual}.");
        }
    }

    public static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true, got false.");
        }
    }

    public static void False(bool value) => True(!value);

    public static T NotNull<T>(T? value)
        where T : class
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected a non-null value.");
        }

        return value;
    }

    public static void Null(object? value)
    {
        if (value is not null)
        {
            throw new InvalidOperationException($"Expected null, got {value}.");
        }
    }
}
