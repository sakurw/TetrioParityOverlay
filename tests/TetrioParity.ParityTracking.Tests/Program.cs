using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;

var suite = new TestSuite();

suite.Run("top common row cannot produce an in-board TSD reference", () =>
{
    var board = Cells(
        (3, BoardSnapshot.StandardHeight - 1, CellKind.T),
        (5, BoardSnapshot.StandardHeight - 1, CellKind.Z));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Null(evaluation.ReferenceRow);
    Assert.Null(evaluation.Parity);
});

suite.Run("second-highest common row cannot produce an in-board TSD reference", () =>
{
    var board = Cells(
        (3, BoardSnapshot.StandardHeight - 2, CellKind.T),
        (5, BoardSnapshot.StandardHeight - 2, CellKind.Z));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Null(evaluation.ReferenceRow);
    Assert.Null(evaluation.Parity);
});

suite.Run("third-highest common row maps to the top reference row", () =>
{
    var board = Cells(
        (3, BoardSnapshot.StandardHeight - 3, CellKind.T),
        (5, BoardSnapshot.StandardHeight - 3, CellKind.Z),
        (0, BoardSnapshot.StandardHeight - 1, CellKind.Garbage));
    var evaluation = AnalyzerAt(4).Evaluate(board);
    var parity = Assert.NotNull(evaluation.Parity);

    Assert.Equal(BoardSnapshot.StandardHeight - 1, evaluation.ReferenceRow ?? -1);
    Assert.Equal(BoardSnapshot.StandardHeight, evaluation.ReferenceRowNumber ?? -1);
    Assert.Equal(1, parity.Left.SkyCount);
    Assert.Equal(0, parity.Left.YellowCount);
});

suite.Run("out-of-range highest common row does not fall back to a lower pair", () =>
{
    var board = Cells(
        (3, BoardSnapshot.StandardHeight - 1, CellKind.T),
        (5, BoardSnapshot.StandardHeight - 1, CellKind.Z),
        (3, BoardSnapshot.StandardHeight - 3, CellKind.S),
        (5, BoardSnapshot.StandardHeight - 3, CellKind.J));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Null(evaluation.ReferenceRow);
    Assert.Null(evaluation.Parity);
});

suite.Run("floor common row maps two rows upward", () =>
{
    var board = Cells(
        (3, 0, CellKind.Garbage),
        (5, 0, CellKind.Garbage));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Equal(2, evaluation.ReferenceRow ?? -1);
    Assert.Equal(3, evaluation.ReferenceRowNumber ?? -1);
    Assert.NotNull(evaluation.Parity);
});

suite.Run("independent higher cells do not replace highest common occupied row", () =>
{
    var board = Cells(
        (3, 8, CellKind.J),
        (5, 7, CellKind.L),
        (3, 3, CellKind.S),
        (5, 3, CellKind.Z));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Equal(5, evaluation.ReferenceRow ?? -1);
});

suite.Run("different occupied rows without a common pair produce no parity", () =>
{
    var board = Cells(
        (3, 8, CellKind.T),
        (5, 7, CellKind.O));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Null(evaluation.ReferenceRow);
    Assert.Null(evaluation.Parity);
    Assert.Null(AnalyzerAt(4).Analyze(board));
});

suite.Run("edge axes cannot have two adjacent reference columns", () =>
{
    var board = Cells(
        (0, 5, CellKind.I),
        (1, 5, CellKind.J),
        (8, 6, CellKind.L),
        (9, 6, CellKind.O));

    var leftEdge = AnalyzerAt(0).Evaluate(board);
    var rightEdge = AnalyzerAt(BoardSnapshot.StandardWidth - 1).Evaluate(board);

    Assert.Null(leftEdge.ReferenceRow);
    Assert.Null(leftEdge.Parity);
    Assert.Null(rightEdge.ReferenceRow);
    Assert.Null(rightEdge.Parity);
});

suite.Run("reference selector rejects null board and invalid axes", () =>
{
    var selector = new AdjacentColumnsReferenceRowSelector();
    var board = new BoardSnapshot();

    Assert.Throws<ArgumentNullException>(() => selector.Select(null!, 4));
    Assert.Throws<ArgumentOutOfRangeException>(() => selector.Select(board, -1));
    Assert.Throws<ArgumentOutOfRangeException>(() => selector.Select(board, board.Width));
    Assert.Throws<ArgumentOutOfRangeException>(() => AnalyzerAt(-1).Evaluate(board));
});

suite.Run("reference row is recomputed independently for every board", () =>
{
    var analyzer = AnalyzerAt(4);
    var high = Cells(
        (3, 9, CellKind.S),
        (5, 9, CellKind.Z));
    var low = Cells(
        (3, 2, CellKind.S),
        (5, 2, CellKind.Z));

    var first = analyzer.Evaluate(high);
    var second = analyzer.Evaluate(low);
    var repeated = analyzer.Evaluate(high);

    Assert.Equal(11, first.ReferenceRow ?? -1);
    Assert.Equal(4, second.ReferenceRow ?? -1);
    Assert.Equal(11, repeated.ReferenceRow ?? -1);
});

suite.Run("reference detection depends on occupancy rather than mino colour", () =>
{
    var board = Cells(
        (3, 6, CellKind.T),
        (5, 6, CellKind.Z));
    var evaluation = AnalyzerAt(4).Evaluate(board);

    Assert.Equal(8, evaluation.ReferenceRow ?? -1);
    Assert.NotNull(evaluation.Parity);
});

suite.Run("parity count starts two rows above the detected common row", () =>
{
    var board = Cells(
        (3, 2, CellKind.S),
        (5, 2, CellKind.Z),
        (0, 2, CellKind.T),
        (0, 3, CellKind.I),
        (0, 4, CellKind.J),
        (1, 4, CellKind.L),
        (1, 5, CellKind.O),
        (9, 4, CellKind.Garbage));
    var evaluation = AnalyzerAt(4).Evaluate(board);
    var parity = Assert.NotNull(evaluation.Parity);

    Assert.Equal(4, evaluation.ReferenceRow ?? -1);
    Assert.Equal(2, parity.Left.SkyCount);
    Assert.Equal(1, parity.Left.YellowCount);
    Assert.Equal(1, parity.Right.SkyCount);
    Assert.Equal(0, parity.Right.YellowCount);
});

suite.Run("ABABC introductory example starts above both TSD rows", () =>
{
    var board = BoardSnapshot.FromBottomRows(
        "#####.####",
        "#####.####",
        "#####.####",
        "#####.####",
        "####...###",
        "###...####",
        "..#....###",
        ".........#");
    var evaluation = AnalyzerAt(5).Evaluate(board);
    var parity = Assert.NotNull(evaluation.Parity);

    Assert.Equal(5, evaluation.AxisColumn);
    Assert.Equal(5, evaluation.ReferenceRow ?? -1);
    Assert.Equal(6, evaluation.ReferenceRowNumber ?? -1);
    Assert.Equal(2, parity.Left.SkyCount);
    Assert.Equal(2, parity.Left.YellowCount);
    Assert.Equal(4, parity.Right.SkyCount);
    Assert.Equal(4, parity.Right.YellowCount);
    Assert.Equal(ParityType.Alpha, parity.Left.Type);
    Assert.Equal(ParityType.Alpha, parity.Right.Type);
});

suite.Run("accepted mock board keeps physical beta alpha and canonical alpha beta", () =>
{
    var board = BoardSnapshot.FromBottomRows(
        "ILS.ZZJOOI",
        "ISS.JJJOOJ",
        "IS...ZZJJJ",
        "I...ZZLLOO",
        "......L.OO",
        "......L..I",
        ".........I",
        ".........I",
        ".........I");
    var evaluation = AnalyzerAt(3).Evaluate(board);
    var parity = Assert.NotNull(evaluation.Parity);

    Assert.Equal(3, evaluation.AxisColumn);
    Assert.Equal(3, evaluation.ReferenceRow ?? -1);
    Assert.Equal(1, parity.Left.SkyCount);
    Assert.Equal(0, parity.Left.YellowCount);
    Assert.Equal(ParityType.Beta, parity.Left.Type);
    Assert.Equal(7, parity.Right.SkyCount);
    Assert.Equal(7, parity.Right.YellowCount);
    Assert.Equal(ParityType.Alpha, parity.Right.Type);
    Assert.Equal("αβ", parity.StateName);
});

suite.Run("equal deepest axes select the leftmost before reference evaluation", () =>
{
    var board = BoardSnapshot.FromBottomRows(
        "J.JJJJJ.JJ",
        "J.JJJJJ.JJ");
    var evaluation = new CheckerboardParityAnalyzer().Evaluate(board);

    Assert.Equal(1, evaluation.AxisColumn);
    Assert.Equal(2, evaluation.AxisColumnNumber);
    Assert.Equal(3, evaluation.ReferenceRow ?? -1);
    Assert.NotNull(evaluation.Parity);
});

suite.Complete();

static CheckerboardParityAnalyzer AnalyzerAt(int axis) =>
    new(new FixedAxisSelector(axis));

static BoardSnapshot Cells(params (int X, int Y, CellKind Kind)[] cells)
{
    var board = new BoardSnapshot();
    foreach (var (x, y, kind) in cells)
    {
        board = board.WithCell(x, y, kind);
    }

    return board;
}

internal sealed class FixedAxisSelector(int column) : IAxisSelector
{
    public int Select(BoardSnapshot board) => column;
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

    public static void Throws<TException>(Action action)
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
        catch (Exception exception)
        {
            throw new InvalidOperationException(
                $"Expected {typeof(TException).Name}, got {exception.GetType().Name}.");
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}, but no exception was thrown.");
    }
}
