using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;

internal static class Phase4Tests
{
    private static readonly Lazy<IReadOnlyList<TSpinGoal>> EmptySixSetupGoals = new(
        () => CreatePermissiveGenerator().Generate(
            SearchBoard.Empty,
            CreatePlan(CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).ToArray());

    public static void Register(Action<string, Action> run)
    {
        run("goal generator covers all T rotations at walls and floor", EnumeratesRotationsWallsAndFloor);
        run("goal rows and masks are derived only from terminal T rows", GoalRowsAndMasks);
        run("goal scheduling visits triples then doubles then singles without dropping goals", ClearPriorityAndFilteredPasses);
        run("goal generator prunes RequiredEmpty collisions and cell capacity", RequiredEmptyAndCapacity);
        run("terminal T bound is exactly min(40, H + 4*s + 3)", TerminalTopBound);
        run("construction envelope is goal-specific, clamped, and deterministic", ConstructionEnvelope);
        run("fixed lower band requires nine cells on one shared hole axis", FixedLowerBand);
        run("piece-specific line-fill lower bound uses concrete piece occurrences", PieceSpecificLineBound);
        run("piece-specific line-fill bound caps entries and observes cancellation", PieceSpecificLineBoundBudgetAndCancellation);
        run("line-fill bound budget exhaustion is fail-open for goal generation", LineFillBoundBudgetFallback);
        run("goal roof budget comes from the line-fill lower bound", AutomaticRoofBound);
        run("goal generation is deterministic and retains fixtures for layers 1..7", DeterminismAndLayers);
        run("goal generation is lazy and cancellation-aware between yields", LazyGenerationAndCancellation);
    }

    private static void EnumeratesRotationsWallsAndFloor()
    {
        var goals = EmptySixSetupGoals.Value;
        True(goals.Count > 0);

        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var rotated = goals.Where(goal => goal.TerminalT.Rotation == rotation).ToArray();
            True(rotated.Length > 0);
            True(rotated.Any(static goal => goal.TerminalT.Cells.Min(static cell => cell.X) == 0));
            True(rotated.Any(static goal => goal.TerminalT.Cells.Max(static cell => cell.X) == 9));
            True(rotated.Any(static goal => goal.TerminalT.Cells.Min(static cell => cell.Y) == 0));
        }

        True(goals.All(static goal => goal.TerminalT.Cells.All(static cell =>
            (uint)cell.X < SearchBitboard.Width &&
            (uint)cell.Y < SearchBitboard.Height)));
    }

    private static void ClearPriorityAndFilteredPasses()
    {
        var generator = CreatePermissiveGenerator();
        var plan = CreatePlan(CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T);
        // A triple requires 26 setup cells. Six pieces alone have only 24.
        var board = SearchBoard.Empty.WithCell(0, 0).WithCell(1, 0).WithCell(2, 0).WithCell(3, 0);
        var goals = generator.Generate(board, plan, MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins).ToArray();
        var counts = goals.Select(goal => goal.TargetClearRows.Count).ToArray();
        True(counts.Distinct().Count() == 3);
        True(counts.SequenceEqual(counts.OrderDescending()));
        var passes = new[] { 3, 2, 1 }.SelectMany(count => generator.GenerateForClearCount(
            board, plan, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins, count, CancellationToken.None)).ToArray();
        True(GoalSignatures(goals).SequenceEqual(GoalSignatures(passes)));
    }

    private static void GoalRowsAndMasks()
    {
        foreach (var goal in EmptySixSetupGoals.Value)
        {
            True(goal.TargetClearRows.Count is >= 1 and <= 3);
            True(goal.TargetClearRows.All(row =>
                goal.TerminalT.Cells.Any(cell => cell.Y == row)));

            var terminalMask = ToMask(goal.TerminalT.Cells);
            var targetRowsMask = CreateFullRowsMask(goal.TargetClearRows);
            Equal(terminalMask, goal.RequiredEmpty);
            Equal(targetRowsMask & ~terminalMask, goal.Core.LineRequiredMask);
            True(goal.RequiredOccupied.ContainsAll(goal.Core.LineRequiredMask));
            True(goal.CoreMask.ContainsAll(targetRowsMask));
            True(goal.CoreMask.ContainsAll(terminalMask));
            True(goal.CoreMask.ContainsAll(goal.CornerMask));
        }
    }

    private static void RequiredEmptyAndCapacity()
    {
        var fixture = CreatePreparedSingleBoard();
        var terminalOnly = CreatePlan(CellKind.T);
        var generator = new TerminalTGoalGenerator();
        var baseline = generator.Generate(
            fixture,
            terminalOnly,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).ToArray();
        True(baseline.Any(IsPreparedTerminalGoal));

        var colliding = fixture.WithCell(5, 1);
        var afterCollision = generator.Generate(
            colliding,
            terminalOnly,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).ToArray();
        False(afterCollision.Any(IsPreparedTerminalGoal));

        var capacityOnly = new TerminalTGoalGenerator(
            lowerBandValidator: new AlwaysValidLowerBand(),
            lineFillLowerBound: new ThrowingLineFillLowerBound());
        var capacityPruned = capacityOnly.Generate(
            SearchBoard.Empty,
            terminalOnly,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).ToArray();
        Equal(0, capacityPruned.Length);
    }

    private static void TerminalTopBound()
    {
        Equal(3, TerminalTGoalGenerator.CalculateTerminalTopExclusive(
            SearchBoard.Empty,
            setupPieceCount: 0));
        Equal(27, TerminalTGoalGenerator.CalculateTerminalTopExclusive(
            SearchBoard.Empty,
            setupPieceCount: 6));

        var heightSix = SearchBoard.Empty.WithCell(2, 5);
        Equal(17, TerminalTGoalGenerator.CalculateTerminalTopExclusive(
            heightSix,
            setupPieceCount: 2));
        Equal(40, TerminalTGoalGenerator.CalculateTerminalTopExclusive(
            SearchBoard.Empty.WithCell(0, 37),
            setupPieceCount: 0));
        Throws<ArgumentOutOfRangeException>(() =>
            TerminalTGoalGenerator.CalculateTerminalTopExclusive(SearchBoard.Empty, -1));
        Throws<ArgumentOutOfRangeException>(() =>
            TerminalTGoalGenerator.CalculateTerminalTopExclusive(SearchBoard.Empty, 7));

        var goals = EmptySixSetupGoals.Value;
        True(goals.All(static goal =>
            goal.TerminalT.Cells.All(static cell => cell.Y < 27)));
        Equal(26, goals.Max(static goal =>
            goal.TerminalT.Cells.Max(static cell => cell.Y)));
    }

    private static void ConstructionEnvelope()
    {
        var builder = new AutoConstructionEnvelopeBuilder();
        var middleCore = CreateCore(
            TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 4, 9),
            targetRow: 10);
        var middle = builder.Build(SearchBoard.Empty, middleCore, setupPieceCount: 2);
        Equal(new AutoConstructionEnvelope(0, 10, 1, 20), middle);

        var bottomClamped = builder.Build(SearchBoard.Empty, middleCore, setupPieceCount: 3);
        Equal(0, bottomClamped.MinY);
        Equal(24, bottomClamped.MaxYExclusive);

        var topCore = CreateCore(
            TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 4, 37),
            targetRow: 38);
        var topClamped = builder.Build(SearchBoard.Empty, topCore, setupPieceCount: 2);
        Equal(new AutoConstructionEnvelope(0, 10, 29, 40), topClamped);

        var outsideCellBoard = SearchBoard.Empty.WithCell(0, 0);
        var withoutOutside = builder.Build(SearchBoard.Empty, middleCore, setupPieceCount: 0);
        var withOutside = builder.Build(outsideCellBoard, middleCore, setupPieceCount: 0);
        Equal(withoutOutside, withOutside);
        False(withOutside.Contains(0, 0));
        True(outsideCellBoard.IsOccupied(0, 0));
        Equal(withOutside, builder.Build(outsideCellBoard, middleCore, setupPieceCount: 0));
    }

    private static void FixedLowerBand()
    {
        var validator = new FixedWellLowerBandValidator();
        var valid = FillFixedWell(SearchBoard.Empty, rows: 3, holeColumn: 4);
        var validResult = validator.Validate(valid, fillBottom: 3);
        Equal(FixedWellLowerBandStatus.Valid, validResult.Status);
        Equal(4, validResult.AxisColumn);
        Equal<int?>(null, validResult.FailingRow);

        var mismatched = FillRowExcept(SearchBoard.Empty, row: 0, holeColumn: 4);
        mismatched = FillRowExcept(mismatched, row: 1, holeColumn: 5);
        var mismatchResult = validator.Validate(mismatched, fillBottom: 2);
        Equal(FixedWellLowerBandStatus.HoleAxisMismatch, mismatchResult.Status);
        Equal(4, mismatchResult.AxisColumn);
        Equal(1, mismatchResult.FailingRow);

        var shortRow = SearchBoard.Empty;
        for (var x = 0; x < 8; x++)
        {
            shortRow = shortRow.WithCell(x, 0);
        }

        var shortResult = validator.Validate(shortRow, fillBottom: 1);
        Equal(FixedWellLowerBandStatus.RowIsNotNineFilled, shortResult.Status);
        Equal(0, shortResult.FailingRow);

        var emptyResult = validator.Validate(SearchBoard.Empty, fillBottom: 0);
        Equal(FixedWellLowerBandStatus.EmptyBand, emptyResult.Status);
        Equal<int?>(null, emptyResult.AxisColumn);

        var plan = CreatePlan(
            CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T);
        var generator = new TerminalTGoalGenerator(
            lineFillLowerBound: new ConstantLineFillLowerBound(0));
        var validGoals = generator.Generate(
            FillFixedWell(SearchBoard.Empty, rows: 2, holeColumn: 4),
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).ToArray();
        var integrated = validGoals.Where(static goal =>
            goal.TerminalT.Rotation == RotationState.Spawn &&
            goal.TerminalT.OriginX == 4 &&
            goal.TerminalT.OriginY == 1 &&
            goal.TargetClearRows.SequenceEqual([2])).ToArray();
        True(integrated.Length > 0);
        True(integrated.All(static goal => goal.LowerBandAxisColumn == 4));

        var invalidGoals = generator.Generate(
            mismatched,
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).ToArray();
        False(invalidGoals.Any(static goal =>
            goal.TerminalT.Rotation == RotationState.Spawn &&
            goal.TerminalT.OriginX == 4 &&
            goal.TerminalT.OriginY == 1 &&
            goal.TargetClearRows.SequenceEqual([2])));
    }

    private static void PieceSpecificLineBound()
    {
        var solver = new PieceSpecificLineFillLowerBound();
        var fourAdjacent = ToMask([(0, 0), (1, 0), (2, 0), (3, 0)]);
        var adjacentResult = solver.CalculateBounded(
            SearchBoard.Empty,
            fourAdjacent,
            SearchBitboard.Empty,
            [CellKind.I],
            PieceSpecificLineFillLowerBound.DefaultMaxEntries);
        Equal(PieceSpecificLineFillLowerBoundStatus.Exact, adjacentResult.Status);
        Equal<int?>(1, adjacentResult.MinimumPieces);

        var separated = ToMask([(0, 0), (9, 0)]);
        var impossible = solver.CalculateBounded(
            SearchBoard.Empty,
            separated,
            SearchBitboard.Empty,
            [CellKind.O],
            PieceSpecificLineFillLowerBound.DefaultMaxEntries);
        Equal(PieceSpecificLineFillLowerBoundStatus.ProvenImpossible, impossible.Status);
        Equal<int?>(null, impossible.MinimumPieces);

        var twoPieces = solver.CalculateBounded(
            SearchBoard.Empty,
            separated,
            SearchBitboard.Empty,
            [CellKind.O, CellKind.O],
            PieceSpecificLineFillLowerBound.DefaultMaxEntries);
        Equal(PieceSpecificLineFillLowerBoundStatus.Exact, twoPieces.Status);
        Equal<int?>(2, twoPieces.MinimumPieces);

        var alreadyFilled = SearchBoard.Empty.WithCell(0, 0).WithCell(9, 0);
        var filledResult = solver.CalculateBounded(
            alreadyFilled,
            separated,
            SearchBitboard.Empty,
            [],
            PieceSpecificLineFillLowerBound.DefaultMaxEntries);
        Equal(PieceSpecificLineFillLowerBoundStatus.Exact, filledResult.Status);
        Equal<int?>(0, filledResult.MinimumPieces);
        Throws<ArgumentOutOfRangeException>(() => solver.CalculateBounded(
            SearchBoard.Empty,
            fourAdjacent,
            SearchBitboard.Empty,
            [CellKind.Garbage],
            PieceSpecificLineFillLowerBound.DefaultMaxEntries));
        Throws<ArgumentOutOfRangeException>(() => solver.CalculateBounded(
            SearchBoard.Empty,
            fourAdjacent,
            SearchBitboard.Empty,
            [CellKind.I],
            maxEntries: 0));
    }

    private static void PieceSpecificLineBoundBudgetAndCancellation()
    {
        var solver = new PieceSpecificLineFillLowerBound();
        var required = ToMask([(0, 0), (1, 0), (2, 0), (3, 0)]);
        var first = solver.CalculateBounded(
            SearchBoard.Empty,
            required,
            SearchBitboard.Empty,
            [CellKind.I],
            maxEntries: 1);
        var repeated = solver.CalculateBounded(
            SearchBoard.Empty,
            required,
            SearchBitboard.Empty,
            [CellKind.I],
            maxEntries: 1);

        Equal(PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget, first.Status);
        Equal<int?>(null, first.MinimumPieces);
        Equal(1, first.ConsumedEntries);
        Equal(first, repeated);

        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        Throws<OperationCanceledException>(() => solver.CalculateBounded(
            SearchBoard.Empty,
            required,
            SearchBitboard.Empty,
            [CellKind.I],
            maxEntries: 32,
            cancellation.Token));
    }

    private static void LineFillBoundBudgetFallback()
    {
        var generator = new TerminalTGoalGenerator(
            lowerBandValidator: new AlwaysValidLowerBand(),
            lineFillLowerBound: new PieceSpecificLineFillLowerBound(),
            lineFillLowerBoundMaxEntries: 1);
        var goal = generator.Generate(
                SearchBoard.Empty,
                CreatePlan(CellKind.I, CellKind.J, CellKind.L, CellKind.T),
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins)
            .First();
        var missingLineCells = goal.Core.LineRequiredMask.OccupiedCount;

        True(missingLineCells > 0);
        Equal((missingLineCells + 3) / 4, goal.MinLineFillPieces);
        True(goal.MinLineFillPieces <= goal.SetupPieceCount);
    }

    private static void AutomaticRoofBound()
    {
        var plan = CreatePlan(CellKind.I, CellKind.J, CellKind.T);
        var generator = new TerminalTGoalGenerator(
            lowerBandValidator: new AlwaysValidLowerBand(),
            lineFillLowerBound: new ConstantLineFillLowerBound(1));
        var goal = generator.Generate(
                CreatePreparedSingleBoard(),
                plan,
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins)
            .First(IsPreparedTerminalGoal);
        Equal(1, goal.MinLineFillPieces);
        Equal(1, goal.MaxRoofPieces);

        var impossible = new TerminalTGoalGenerator(
            lowerBandValidator: new AlwaysValidLowerBand(),
            lineFillLowerBound: new ConstantLineFillLowerBound(3));
        Equal(0, impossible.Generate(
            CreatePreparedSingleBoard(),
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).Count());
    }

    private static void DeterminismAndLayers()
    {
        CellKind[] setup = [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z];
        var board = CreatePreparedSingleBoard();
        var generator = new TerminalTGoalGenerator();
        IReadOnlyList<string>? reference = null;

        for (var totalPieceCount = 1; totalPieceCount <= 7; totalPieceCount++)
        {
            var pieces = setup
                .Take(totalPieceCount - 1)
                .Append(CellKind.T)
                .ToArray();
            var goals = generator.Generate(
                board,
                CreatePlan(pieces),
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins).ToArray();
            True(goals.Any(IsPreparedTerminalGoal));

            if (totalPieceCount == 3)
            {
                reference = GoalSignatures(goals).ToArray();
                var repeated = generator.Generate(
                    board,
                    CreatePlan(pieces),
                    MovementRuleProfile.TetrioSrsPlus,
                    SpinRuleProfile.TetrioTSpins);
                SequenceEqual(reference, GoalSignatures(repeated));
            }
        }

        NotNull(reference);
    }

    private static void LazyGenerationAndCancellation()
    {
        var lowerBound = new CountingLineFillLowerBound();
        var generator = new TerminalTGoalGenerator(
            lowerBandValidator: new AlwaysValidLowerBand(),
            lineFillLowerBound: lowerBound);
        using var cancellation = new CancellationTokenSource();
        var goals = generator.Generate(
            SearchBoard.Empty,
            CreatePlan(CellKind.I, CellKind.J, CellKind.T),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            cancellation.Token);

        Equal(0, lowerBound.CallCount);
        using var enumerator = goals.GetEnumerator();
        True(enumerator.MoveNext());
        Equal(1, lowerBound.CallCount);
        cancellation.Cancel();
        Throws<OperationCanceledException>(() => enumerator.MoveNext());
        Equal(1, lowerBound.CallCount);
    }

    private static TerminalTGoalGenerator CreatePermissiveGenerator() => new(
        lowerBandValidator: new AlwaysValidLowerBand(),
        lineFillLowerBound: new ConstantLineFillLowerBound(0));

    private static PieceFlowPlan CreatePlan(params CellKind[] pieces) =>
        new(
            pieces.Select((piece, index) =>
                new PieceTurn(index, piece, PieceFlowHoldAction.None)),
            terminalTurnIndex: pieces.Length - 1);

    private static SearchBoard CreatePreparedSingleBoard()
    {
        var result = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (x is not (4 or 5 or 6))
            {
                result = result.WithCell(x, 0);
            }
        }

        return result
            .WithCell(3, 1)
            .WithCell(6, 1);
    }

    private static bool IsPreparedTerminalGoal(TSpinGoal goal) =>
        goal.TerminalT.Rotation == RotationState.Spawn &&
        goal.TerminalT.OriginX == 4 &&
        goal.TerminalT.OriginY == -1 &&
        goal.TargetClearRows.SequenceEqual([0]);

    private static TSpinGoalCore CreateCore(PlacementPoseEvidence pose, int targetRow)
    {
        var terminal = ToMask(pose.Cells);
        var fullRow = CreateFullRowsMask([targetRow]);
        var corners = SearchBitboard.Empty;
        foreach (var (deltaX, deltaY) in new[] { (-1, 1), (1, 1), (-1, -1), (1, -1) })
        {
            var x = pose.Pivot.X + deltaX;
            var y = pose.Pivot.Y + deltaY;
            if ((uint)x < SearchBitboard.Width && (uint)y < SearchBitboard.Height)
            {
                corners = corners.WithCell(x, y);
            }
        }

        var lineRequired = fullRow & ~terminal;
        return new TSpinGoalCore(
            pose,
            [targetRow],
            lineRequired,
            lineRequired | corners,
            terminal,
            corners,
            fullRow | terminal | corners);
    }

    private static SearchBoard FillFixedWell(
        SearchBoard source,
        int rows,
        int holeColumn)
    {
        var result = source;
        for (var row = 0; row < rows; row++)
        {
            result = FillRowExcept(result, row, holeColumn);
        }

        return result;
    }

    private static SearchBoard FillRowExcept(
        SearchBoard source,
        int row,
        int holeColumn)
    {
        var result = source;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (x != holeColumn)
            {
                result = result.WithCell(x, row);
            }
        }

        return result;
    }

    private static SearchBitboard CreateFullRowsMask(IEnumerable<int> rows)
    {
        var result = SearchBitboard.Empty;
        foreach (var row in rows)
        {
            for (var x = 0; x < SearchBitboard.Width; x++)
            {
                result = result.WithCell(x, row);
            }
        }

        return result;
    }

    private static SearchBitboard ToMask(
        IEnumerable<GameplayGridPoint> cells) =>
        ToMask(cells.Select(static cell => (cell.X, cell.Y)));

    private static SearchBitboard ToMask(
        IEnumerable<(int X, int Y)> cells)
    {
        var result = SearchBitboard.Empty;
        foreach (var (x, y) in cells)
        {
            result = result.WithCell(x, y);
        }

        return result;
    }

    private static IEnumerable<string> GoalSignatures(IEnumerable<TSpinGoal> goals) =>
        goals.Select(static goal => string.Join(
            ':',
            goal.TerminalT.Rotation,
            goal.TerminalT.OriginX,
            goal.TerminalT.OriginY,
            string.Join(',', goal.TargetClearRows),
            goal.RequiredOccupied.StableHash64,
            goal.RequiredEmpty.StableHash64,
            goal.CornerMask.StableHash64,
            goal.CoreMask.StableHash64,
            goal.Envelope.MinY,
            goal.Envelope.MaxYExclusive,
            goal.MinLineFillPieces,
            goal.LowerBandAxisColumn?.ToString() ?? "-"));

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

    private static void NotNull(object? value)
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected a non-null value.");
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

    private sealed class AlwaysValidLowerBand : IFixedWellLowerBandValidator
    {
        public FixedWellLowerBandResult Validate(SearchBoard board, int fillBottom) =>
            new(FixedWellLowerBandStatus.EmptyBand, AxisColumn: null, FailingRow: null);
    }

    private sealed class ConstantLineFillLowerBound(int value)
        : IPieceSpecificLineFillLowerBound
    {
        public int? Calculate(
            SearchBoard board,
            SearchBitboard requiredLineMask,
            SearchBitboard forbiddenMask,
            IReadOnlyList<CellKind> setupPieces) =>
            value;
    }

    private sealed class CountingLineFillLowerBound : IPieceSpecificLineFillLowerBound
    {
        public int CallCount { get; private set; }

        public int? Calculate(
            SearchBoard board,
            SearchBitboard requiredLineMask,
            SearchBitboard forbiddenMask,
            IReadOnlyList<CellKind> setupPieces)
        {
            CallCount++;
            return 0;
        }
    }

    private sealed class ThrowingLineFillLowerBound : IPieceSpecificLineFillLowerBound
    {
        public int? Calculate(
            SearchBoard board,
            SearchBitboard requiredLineMask,
            SearchBitboard forbiddenMask,
            IReadOnlyList<CellKind> setupPieces) =>
            throw new InvalidOperationException("Cell capacity should prune before line-fill.");
    }
}
