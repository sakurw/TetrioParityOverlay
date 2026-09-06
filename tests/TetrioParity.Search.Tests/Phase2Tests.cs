using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

internal static class Phase2Tests
{
    public static void Register(Action<string, Action> run)
    {
        run("bitboard preserves all 400 cells across word boundaries", BitboardBoundaries);
        run("search board caches full rows and surface heights", BoardCaches);
        run("search board round-trips authoritative occupancy", BoardRoundTrip);
        run("piece flow finds current, HOLD, and empty-HOLD T", CurrentAndHoldTargets);
        run("piece flow applies exact empty-HOLD queue consumption", EmptyHoldQueueConsumption);
        run("piece flow searches total-piece layers 1 through 7", Layering);
        run("piece flow does not invent an unknown queue suffix", UnknownQueueSuffix);
        run("piece flow does not invent unknown HOLD contents", UnknownHold);
        run("piece flow enforces one HOLD opportunity per turn", HoldAvailability);
        run("piece flow reports proven absence of a target T", NoReachableTarget);
        run("piece flow output is deterministic and input-owned", DeterministicAndInputOwned);
    }

    private static void BitboardBoundaries()
    {
        var empty = SearchBitboard.Empty;
        var mask = empty
            .WithCell(0, 0)
            .WithCell(3, 6)
            .WithCell(4, 6)
            .WithCell(9, 39);

        False(empty.IsOccupied(0, 0));
        Equal(4, mask.OccupiedCount);
        True(mask.IsOccupied(0, 0));
        True(mask.IsOccupied(3, 6));
        True(mask.IsOccupied(4, 6));
        True(mask.IsOccupied(9, 39));
        Equal((ushort)0b0000011000, mask.GetRowMask(6));

        var rebuilt = SearchBitboard.Empty
            .WithCell(9, 39)
            .WithCell(4, 6)
            .WithCell(3, 6)
            .WithCell(0, 0);
        Equal(mask, rebuilt);
        Equal(mask.StableHash64, rebuilt.StableHash64);

        var cleared = mask.WithCell(3, 6, occupied: false);
        Equal(3, cleared.OccupiedCount);
        False(cleared.IsOccupied(3, 6));
        True(mask.IsOccupied(3, 6));
        Throws<ArgumentOutOfRangeException>(() => mask.IsOccupied(10, 0));
        Throws<ArgumentOutOfRangeException>(() => mask.GetRowMask(40));
    }

    private static void BoardCaches()
    {
        var board = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            board = board.WithCell(x, 7);
        }

        board = board.WithCell(2, 20);
        True(board.HasFullRows);
        True(board.IsRowFull(7));
        Equal(1, board.FullRowCount);
        Equal(1UL << 7, board.FullRowsMask);
        Equal(21, board.GetSurfaceHeight(2));
        Equal(8, board.GetSurfaceHeight(9));

        var opened = board.WithCell(5, 7, occupied: false);
        False(opened.HasFullRows);
        True(board.IsRowFull(7));
    }

    private static void BoardRoundTrip()
    {
        var source = new BoardSnapshot()
            .WithCell(0, 0, CellKind.I)
            .WithCell(4, 12, CellKind.T)
            .WithCell(9, 39, CellKind.Garbage);
        var search = SearchBoard.FromBoardSnapshot(source);
        var restored = search.ToBoardSnapshot(CellKind.Z);

        Equal(3, search.OccupiedCount);
        Equal(CellKind.Z, restored[0, 0]);
        Equal(CellKind.Z, restored[4, 12]);
        Equal(CellKind.Z, restored[9, 39]);
        Equal(CellKind.Empty, restored[1, 0]);
        Throws<ArgumentException>(() => search.ToBoardSnapshot(CellKind.Empty));
    }

    private static void CurrentAndHoldTargets()
    {
        var analyzer = new PieceFlowAnalyzer();
        var current = analyzer.Analyze(
            new PieceFlowInput(CellKind.T, [], holdAvailable: false),
            maxTotalPieces: 1);
        Equal(PieceFlowAnalysisStatus.Complete, current.Status);
        Equal(0, current.IncompleteReasons.Count);
        True(current.Plans.Any(static plan =>
            plan.TotalPieceCount == 1 &&
            plan.Turns[0].HoldAction == PieceFlowHoldAction.None));

        var held = analyzer.Analyze(
            new PieceFlowInput(
                CellKind.I,
                [],
                HoldKnowledge.KnownPiece,
                heldPiece: CellKind.T),
            maxTotalPieces: 1);
        Equal(PieceFlowAnalysisStatus.Complete, held.Status);
        Equal(PieceFlowHoldAction.SwapKnownPiece, Single(held.Plans).Turns[0].HoldAction);

        var emptyHold = analyzer.Analyze(
            new PieceFlowInput(CellKind.I, [CellKind.T]),
            maxTotalPieces: 1);
        Equal(PieceFlowAnalysisStatus.Complete, emptyHold.Status);
        Equal(PieceFlowHoldAction.StoreCurrentAndTakeNext, Single(emptyHold.Plans).Turns[0].HoldAction);
    }

    private static void EmptyHoldQueueConsumption()
    {
        var analysis = new PieceFlowAnalyzer().Analyze(
            new PieceFlowInput(CellKind.I, [CellKind.J, CellKind.T, CellKind.L]),
            maxTotalPieces: 2);

        Equal(PieceFlowAnalysisStatus.Complete, analysis.Status);
        True(analysis.Plans.Any(static plan =>
            plan.Turns.Select(static turn => turn.Piece).SequenceEqual([CellKind.I, CellKind.T]) &&
            plan.Turns[1].HoldAction == PieceFlowHoldAction.StoreCurrentAndTakeNext));
        True(analysis.Plans.Any(static plan =>
            plan.Turns.Select(static turn => turn.Piece).SequenceEqual([CellKind.J, CellKind.T]) &&
            plan.Turns[0].HoldAction == PieceFlowHoldAction.StoreCurrentAndTakeNext &&
            plan.Turns[1].HoldAction == PieceFlowHoldAction.None));
    }

    private static void Layering()
    {
        var analyzer = new PieceFlowAnalyzer();
        var queue = new[]
        {
            CellKind.I, CellKind.J, CellKind.L, CellKind.O,
            CellKind.S, CellKind.Z, CellKind.T,
        };

        for (var maxTotalPieces = 1; maxTotalPieces <= 7; maxTotalPieces++)
        {
            var result = analyzer.Analyze(
                new PieceFlowInput(
                    CellKind.T,
                    queue,
                    holdKnowledge: HoldKnowledge.KnownEmpty,
                    holdAvailable: false),
                maxTotalPieces);
            True(result.Plans.All(plan => plan.TotalPieceCount <= maxTotalPieces));
            True(result.Plans.Any(static plan => plan.TotalPieceCount == 1));
        }

        var repeatedT = analyzer.Analyze(
            new PieceFlowInput(
                CellKind.T,
                [CellKind.T, CellKind.I],
                holdKnowledge: HoldKnowledge.KnownEmpty,
                holdAvailable: false),
            maxTotalPieces: 2);
        True(repeatedT.Plans.Any(static plan => plan.TotalPieceCount == 1));
        True(repeatedT.Plans.Any(static plan => plan.TotalPieceCount == 2));
    }

    private static void UnknownQueueSuffix()
    {
        var result = new PieceFlowAnalyzer().Analyze(
            new PieceFlowInput(CellKind.I, []),
            maxTotalPieces: 2);

        Equal(PieceFlowAnalysisStatus.Incomplete, result.Status);
        False(result.HasReachableTargetT);
        True(result.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownQueueSuffix));
    }

    private static void UnknownHold()
    {
        var result = new PieceFlowAnalyzer().Analyze(
            new PieceFlowInput(
                CellKind.I,
                [CellKind.T],
                holdKnowledge: HoldKnowledge.Unknown),
            maxTotalPieces: 2);

        Equal(PieceFlowAnalysisStatus.Incomplete, result.Status);
        True(result.HasReachableTargetT);
        True(result.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownHold));
        True(result.Plans.All(static plan => plan.Completeness == PieceFlowCompleteness.Complete));
    }

    private static void HoldAvailability()
    {
        var analyzer = new PieceFlowAnalyzer();
        var firstTurn = analyzer.Analyze(
            new PieceFlowInput(
                CellKind.I,
                [CellKind.J],
                HoldKnowledge.KnownPiece,
                heldPiece: CellKind.T,
                holdAvailable: false),
            maxTotalPieces: 1);
        Equal(PieceFlowAnalysisStatus.NoReachableTargetT, firstTurn.Status);

        var secondTurn = analyzer.Analyze(
            new PieceFlowInput(
                CellKind.I,
                [CellKind.J],
                HoldKnowledge.KnownPiece,
                heldPiece: CellKind.T,
                holdAvailable: false),
            maxTotalPieces: 2);
        var plan = Single(secondTurn.Plans);
        Equal(2, plan.TotalPieceCount);
        Equal(PieceFlowHoldAction.None, plan.Turns[0].HoldAction);
        Equal(PieceFlowHoldAction.SwapKnownPiece, plan.Turns[1].HoldAction);
        Equal(1, plan.HoldUseCount);
    }

    private static void NoReachableTarget()
    {
        var result = new PieceFlowAnalyzer().Analyze(
            new PieceFlowInput(
                CellKind.I,
                [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.I, CellKind.J]),
            maxTotalPieces: 7);

        Equal(PieceFlowAnalysisStatus.NoReachableTargetT, result.Status);
        False(result.HasReachableTargetT);
        Equal(0, result.IncompleteReasons.Count);
    }

    private static void DeterministicAndInputOwned()
    {
        var queue = new[] { CellKind.J, CellKind.T, CellKind.L };
        var input = new PieceFlowInput(CellKind.I, queue);
        queue[0] = CellKind.Z;

        var analyzer = new PieceFlowAnalyzer();
        var first = analyzer.Analyze(input, maxTotalPieces: 3);
        var second = analyzer.Analyze(input, maxTotalPieces: 3);

        Equal(CellKind.J, input.NextQueue[0]);
        SequenceEqual(Signatures(first), Signatures(second));
        Throws<ArgumentException>(() => new PieceFlowInput(CellKind.Garbage, []));
        Throws<ArgumentException>(() => new PieceFlowInput(
            CellKind.I,
            [],
            HoldKnowledge.KnownPiece));
    }

    private static IEnumerable<string> Signatures(PieceFlowAnalysis analysis) =>
        analysis.Plans.Select(static plan => string.Join(
            '|',
            plan.Turns.Select(static turn => $"{turn.Piece}:{turn.HoldAction}")));

    private static T Single<T>(IReadOnlyList<T> values)
    {
        if (values.Count != 1)
        {
            throw new InvalidOperationException($"Expected one value; actual {values.Count}.");
        }

        return values[0];
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException("Sequences differ.");
        }
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true; actual false.");
        }
    }

    private static void False(bool value) => True(!value);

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
}
