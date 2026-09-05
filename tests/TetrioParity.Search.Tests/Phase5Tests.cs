using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

internal static class Phase5Tests
{
    private static readonly SearchBudget LargeBudget = new(
        MaxVisitedStates: 2_000_000,
        MaxResults: 50_000,
        MaxMemoEntries: 500_000,
        EnableMemoization: true);

    private static readonly Lazy<AmbiguousFixture> Ambiguous =
        new(CreateAmbiguousSameOccupancyFixture);

    public static void Register(Action<string, Action> run)
    {
        run("structural exact solver fills TSS TSD and TST target lines", FillsTssTsdTst);
        run("scaffold solver builds required corner and roof within automatic budget", BuildsCornerAndRoof);
        run("construction removal rejects parking and retains local roof geometry", RemovalRelevance);
        run("setup branches that complete any row before terminal T are rejected", RejectsIntermediateClear);
        run("memo cache on and off preserve every geometry and partition", CacheEquivalenceAndProvenance);
        run("same-kind occurrence exchange is canonical without losing tilings", SameKindCanonicalization);
        run("state/result limits stop search but bounded memo saturation does not", BudgetAndCancellation);
        run("terminal line-fill outcomes consume state but not memo capacity", TerminalLineFillOutcomesConsumeStateButNotMemo);
        run("terminal structural outcomes do not consume memo capacity", TerminalOutcomesDoNotConsumeMemoCapacity);
        run("structural output is deterministic and does not mutate the input board", DeterminismAndInputOwnership);
    }

    private static void FillsTssTsdTst()
    {
        var solver = new StructuralExactSolver();
        for (var clearCount = 1; clearCount <= 3; clearCount++)
        {
            var fixture = CreateLineFixture(clearCount);
            var result = solver.Solve(new StructuralSearchRequest(
                fixture.Board,
                fixture.Goal,
                LargeBudget));

            True(result.IsComplete);
            True(result.Constructions.Any(construction =>
                construction.Placements.Count == 1 &&
                construction.Placements[0].Piece == fixture.SetupPiece &&
                construction.Placements[0].Mask == fixture.ExpectedPlacement));
            True(result.Constructions.All(construction =>
                construction.SetupBoard.Occupancy.ContainsAll(fixture.Goal.RequiredOccupied) &&
                !construction.SetupBoard.HasFullRows));
            True(result.Diagnostics.LineFillStates > 0);
        }
    }

    private static void BuildsCornerAndRoof()
    {
        var fixture = CreateCornerScaffoldFixture();
        var result = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(fixture.Board, fixture.Goal, LargeBudget));

        True(result.IsComplete);
        var construction = result.Constructions.SingleOrDefault(candidate =>
            candidate.Placements.Count == 2 &&
            candidate.Placements.Any(placement =>
                placement.Piece == CellKind.O &&
                placement.Mask == fixture.LinePlacement) &&
            candidate.Placements.Any(placement =>
                placement.Piece == CellKind.I &&
                placement.Mask == fixture.RoofPlacement));
        NotNull(construction);
        Equal(1, fixture.Goal.MinLineFillPieces);
        Equal(1, fixture.Goal.MaxRoofPieces);
        True(construction!.SetupBoard.Occupancy.ContainsAll(fixture.Goal.CornerMask));
        False(construction.SetupBoard.HasFullRows);
    }

    private static void RemovalRelevance()
    {
        var validator = new ConstructionRelevanceValidator();
        var roof = CreateOptionalRoofFixture();
        var roofResult = validator.Validate(
            roof.Board,
            roof.Goal,
            roof.Placements);
        Equal(ConstructionRelevanceStatus.Valid, roofResult.Status);

        var parked = CreateParkedFixture();
        var parkedResult = validator.Validate(
            parked.Board,
            parked.Goal,
            parked.Placements);
        Equal(ConstructionRelevanceStatus.RedundantPlacement, parkedResult.Status);
        Equal(1, parkedResult.RedundantOccurrenceIndex);
    }

    private static void RejectsIntermediateClear()
    {
        var fixture = CreateIntermediateClearFixture();
        var result = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(fixture.Board, fixture.Goal, LargeBudget));

        True(result.IsComplete);
        Equal(0, result.Constructions.Count);
        True(result.Diagnostics.FullRowPrunes > 0);
        False(fixture.Board.HasFullRows);
    }

    private static void CacheEquivalenceAndProvenance()
    {
        var fixture = Ambiguous.Value;
        var cached = new StructuralExactSolver().Solve(new StructuralSearchRequest(
            fixture.Board,
            fixture.Goal,
            LargeBudget));
        var uncached = new StructuralExactSolver().Solve(new StructuralSearchRequest(
            fixture.Board,
            fixture.Goal,
            LargeBudget with
            {
                EnableMemoization = false,
                MaxMemoEntries = 0,
            }));

        True(cached.IsComplete);
        True(uncached.IsComplete);
        SequenceEqual(
            cached.Constructions.Select(static item => item.StableKey),
            uncached.Constructions.Select(static item => item.StableKey));
        True(cached.Diagnostics.MemoEntries > 0);
        Equal(0L, uncached.Diagnostics.MemoEntries);
        var saturated = new StructuralExactSolver().Solve(new StructuralSearchRequest(
            fixture.Board, fixture.Goal, LargeBudget with { MaxMemoEntries = 1 }));
        True(saturated.IsComplete);
        True(saturated.Diagnostics.MemoEntries <= 1);
        SequenceEqual(cached.Constructions.Select(static item => item.StableKey),
            saturated.Constructions.Select(static item => item.StableKey));
        Console.WriteLine($"memo comparison: full={cached.Diagnostics.MemoEntries} bounded={saturated.Diagnostics.MemoEntries} " +
            $"uncached={uncached.Diagnostics.MemoEntries} identical constructions={saturated.Constructions.Count}");

        var sameOccupancy = cached.Constructions
            .Where(construction => construction.SetupBoard.Occupancy == fixture.SharedOccupancy)
            .Select(static construction => construction.StableKey)
            .Distinct(StringComparer.Ordinal)
            .ToArray();
        True(sameOccupancy.Length >= 2);
        True(fixture.ExpectedGeometryKeys.All(key =>
            cached.Constructions.Any(construction =>
                Normalize(construction.Placements) == key)));
    }

    private static void SameKindCanonicalization()
    {
        var fixture = Ambiguous.Value;
        var result = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(fixture.Board, fixture.Goal, LargeBudget));

        Equal(
            result.Constructions.Count,
            result.Constructions.Select(static item => item.StableKey)
                .Distinct(StringComparer.Ordinal)
                .Count());
        foreach (var construction in result.Constructions)
        {
            Equal(
                construction.Placements.Count,
                construction.Placements
                    .Select(static placement => placement.Occurrence.Index)
                    .Distinct()
                    .Count());
            var equalKind = construction.Placements
                .Where(placement => placement.Piece == fixture.Piece)
                .OrderBy(static placement => placement.PlacementKey, StringComparer.Ordinal)
                .ToArray();
            SequenceEqual(
                Enumerable.Range(0, equalKind.Length),
                equalKind.Select(static placement => placement.Occurrence.Index).Order());
        }
    }

    private static void BudgetAndCancellation()
    {
        var line = CreateLineFixture(clearCount: 1);
        var stateFixture = CreateCornerScaffoldFixture();
        var stateLimited = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(
                stateFixture.Board,
                stateFixture.Goal,
                new SearchBudget(
                    MaxVisitedStates: 1,
                    MaxResults: 10,
                    MaxMemoEntries: 10,
                    EnableMemoization: true)));
        False(stateLimited.IsComplete);
        Equal(StructuralSearchStopReason.StateBudgetExceeded, stateLimited.StopReason);

        var ambiguous = Ambiguous.Value;
        var resultLimited = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(
                ambiguous.Board,
                ambiguous.Goal,
                LargeBudget with { MaxResults = 1 }));
        False(resultLimited.IsComplete);
        Equal(StructuralSearchStopReason.ResultBudgetExceeded, resultLimited.StopReason);
        Equal(1, resultLimited.Constructions.Count);

        var memoryLimited = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(
                ambiguous.Board,
                ambiguous.Goal,
                LargeBudget with { MaxMemoEntries = 1 }));
        True(memoryLimited.IsComplete);
        Equal(StructuralSearchStopReason.Complete, memoryLimited.StopReason);
        Equal(1L, memoryLimited.Diagnostics.MemoEntries);

        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        Throws<OperationCanceledException>(() => new StructuralExactSolver().Solve(
            new StructuralSearchRequest(line.Board, line.Goal, LargeBudget),
            cancellation.Token));

        Throws<ArgumentOutOfRangeException>(() =>
            new SearchBudget(MaxVisitedStates: 0).Validate());
        Throws<ArgumentOutOfRangeException>(() =>
            new SearchBudget(MaxResults: 0).Validate());
        Throws<ArgumentOutOfRangeException>(() =>
            new SearchBudget(MaxMemoEntries: 0, EnableMemoization: true).Validate());
        new SearchBudget(MaxMemoEntries: 0, EnableMemoization: false).Validate();
    }

    private static void TerminalOutcomesDoNotConsumeMemoCapacity()
    {
        var fixture = CreateCornerScaffoldFixture();
        var result = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(
                fixture.Board,
                fixture.Goal,
                new SearchBudget(
                    MaxVisitedStates: 50_000,
                    MaxResults: 1_000,
                    MaxMemoEntries: 2,
                    EnableMemoization: true)));

        True(result.IsComplete);
        True(result.Constructions.Any(construction =>
            construction.Placements.Count == 2 &&
            construction.Placements.Any(placement =>
                placement.Mask == fixture.LinePlacement) &&
            construction.Placements.Any(placement =>
                placement.Mask == fixture.RoofPlacement)));
        Equal(2L, result.Diagnostics.MemoEntries);
    }

    private static void TerminalLineFillOutcomesConsumeStateButNotMemo()
    {
        var fixture = CreateLineFixture(clearCount: 1);
        var recursiveTerminal = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(
                fixture.Board,
                fixture.Goal,
                new SearchBudget(
                    MaxVisitedStates: 1,
                    MaxResults: 100,
                    MaxMemoEntries: 100,
                    EnableMemoization: true)));

        False(recursiveTerminal.IsComplete);
        Equal(StructuralSearchStopReason.StateBudgetExceeded, recursiveTerminal.StopReason);
        Equal(1L, recursiveTerminal.Diagnostics.LineFillStates);
        Equal(0L, recursiveTerminal.Diagnostics.LineFillPartials);
        Equal(0L, recursiveTerminal.Diagnostics.MemoEntries);
        True(
            recursiveTerminal.Diagnostics.LineFillPartials <=
            recursiveTerminal.Diagnostics.LineFillStates);

        var alreadyFilledBoard = new SearchBoard(
            fixture.Board.Occupancy | fixture.ExpectedPlacement);
        var topLevelTerminal = new StructuralExactSolver().Solve(
            new StructuralSearchRequest(
                alreadyFilledBoard,
                fixture.Goal,
                new SearchBudget(
                    MaxVisitedStates: 1,
                    MaxResults: 100,
                    MaxMemoEntries: 100,
                    EnableMemoization: true)));

        True(topLevelTerminal.IsComplete);
        Equal(StructuralSearchStopReason.Complete, topLevelTerminal.StopReason);
        Equal(1L, topLevelTerminal.Diagnostics.LineFillStates);
        Equal(1L, topLevelTerminal.Diagnostics.LineFillPartials);
        Equal(0L, topLevelTerminal.Diagnostics.ScaffoldStates);
        Equal(0L, topLevelTerminal.Diagnostics.MemoEntries);
    }

    private static void DeterminismAndInputOwnership()
    {
        var fixture = CreateCornerScaffoldFixture();
        var solver = new StructuralExactSolver();
        var beforeHash = fixture.Board.StableHash64;
        var first = solver.Solve(
            new StructuralSearchRequest(fixture.Board, fixture.Goal, LargeBudget));
        var second = solver.Solve(
            new StructuralSearchRequest(fixture.Board, fixture.Goal, LargeBudget));

        SequenceEqual(
            first.Constructions.Select(static item => item.StableKey),
            second.Constructions.Select(static item => item.StableKey));
        Equal(beforeHash, fixture.Board.StableHash64);
        False(fixture.Board.IsOccupied(6, 1));
    }

    private static LineFixture CreateLineFixture(int clearCount)
    {
        if (clearCount is < 1 or > 3)
        {
            throw new ArgumentOutOfRangeException(nameof(clearCount));
        }

        var terminal = clearCount == 1
            ? TetrominoGeometry.CreatePose(
                CellKind.T,
                RotationState.Spawn,
                originX: 4,
                originY: -1)
            : TetrominoGeometry.CreatePose(
                CellKind.T,
                RotationState.Right,
                originX: 4,
                originY: 0);
        var rows = Enumerable.Range(0, clearCount).ToArray();
        var setupPiece = clearCount == 3 ? CellKind.I : CellKind.O;
        var expected = clearCount == 3
            ? ToMask([(0, 0), (0, 1), (0, 2), (0, 3)])
            : ToMask([(0, 0), (1, 0), (0, 1), (1, 1)]);
        var terminalMask = ToMask(terminal.Cells);
        var lineGap = expected & CreateFullRowsMask(rows);
        var board = FillRowsExcept(
            SearchBoard.Empty,
            rows,
            terminalMask | lineGap);
        var corner = clearCount switch
        {
            1 => ToMask([(6, 1)]),
            2 => ToMask([(4, 0), (6, 0), (4, 2)]),
            _ => ToMask([(4, 0), (6, 0), (4, 2)]),
        };
        foreach (var cell in corner.GetOccupiedCells())
        {
            if (!terminalMask.IsOccupied(cell.X, cell.Y))
            {
                board = board.WithCell(cell.X, cell.Y);
            }
        }

        var goal = CreateGoal(
            board,
            terminal,
            rows,
            [setupPiece],
            corner,
            minLineFillPieces: 1);
        return new LineFixture(board, goal, setupPiece, expected);
    }

    internal static CornerScaffoldFixture CreateCornerScaffoldFixture()
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 4,
            originY: -1);
        var terminalMask = ToMask(terminal.Cells);
        var linePlacement = ToMask([(0, 0), (1, 0), (0, 1), (1, 1)]);
        var board = FillRowsExcept(
            SearchBoard.Empty,
            [0],
            terminalMask | linePlacement);
        var corner = ToMask([(6, 1)]);
        var goal = CreateGoal(
            board,
            terminal,
            [0],
            [CellKind.O, CellKind.I],
            corner,
            minLineFillPieces: 1);
        var roofPlacement = ToMask([(6, 1), (7, 1), (8, 1), (9, 1)]);
        return new CornerScaffoldFixture(
            board,
            goal,
            linePlacement,
            roofPlacement);
    }

    private static RelevanceFixture CreateOptionalRoofFixture()
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 4,
            originY: -1);
        var terminalMask = ToMask(terminal.Cells);
        var linePlacement = ToMask([(0, 0), (1, 0), (0, 1), (1, 1)]);
        var board = FillRowsExcept(
            SearchBoard.Empty,
            [0],
            terminalMask | linePlacement)
            .WithCell(6, 1);
        var corner = ToMask([(6, 1)]);
        var goal = CreateGoal(
            board,
            terminal,
            [0],
            [CellKind.O, CellKind.I],
            corner,
            minLineFillPieces: 1);
        PlacedPieceTemplate[] placements =
        [
            new(new PieceOccurrence(0, CellKind.O), RotationState.Spawn, -1, -1),
            new(new PieceOccurrence(1, CellKind.I), RotationState.Spawn, 3, 0),
        ];
        return new RelevanceFixture(board, goal, placements);
    }

    internal static RelevanceFixture CreateParkedFixture()
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 4,
            originY: -1);
        var terminalMask = ToMask(terminal.Cells);
        var linePlacement = ToMask([(8, 0), (9, 0), (8, 1), (9, 1)]);
        var board = FillRowsExcept(
            SearchBoard.Empty,
            [0],
            terminalMask | linePlacement)
            .WithCell(6, 1);
        var goal = CreateGoal(
            board,
            terminal,
            [0],
            [CellKind.O, CellKind.I],
            ToMask([(6, 1)]),
            minLineFillPieces: 1);
        PlacedPieceTemplate[] placements =
        [
            new(new PieceOccurrence(0, CellKind.O), RotationState.Spawn, 7, -1),
            new(new PieceOccurrence(1, CellKind.I), RotationState.Spawn, 0, -1),
        ];
        return new RelevanceFixture(board, goal, placements);
    }

    private static SolverFixture CreateIntermediateClearFixture()
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 4,
            originY: -1);
        var terminalMask = ToMask(terminal.Cells);
        var verticalI = ToMask([(0, 0), (0, 1), (0, 2), (0, 3)]);
        var board = FillRowsExcept(
            SearchBoard.Empty,
            [0],
            terminalMask | verticalI);
        for (var x = 1; x < SearchBitboard.Width; x++)
        {
            board = board.WithCell(x, 3);
        }

        board = board.WithCell(6, 1);
        var goal = CreateGoal(
            board,
            terminal,
            [0],
            [CellKind.I],
            ToMask([(6, 1)]),
            minLineFillPieces: 1);
        return new SolverFixture(board, goal);
    }

    private static AmbiguousFixture CreateAmbiguousSameOccupancyFixture()
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 7,
            originY: -1);
        var terminalMask = ToMask(terminal.Cells);
        foreach (var piece in new[]
                 {
                     CellKind.T, CellKind.L, CellKind.J,
                     CellKind.S, CellKind.Z, CellKind.I, CellKind.O,
                 })
        {
            var placements = EnumerateTestPlacements(piece)
                .Where(placement => !placement.Mask.Intersects(terminalMask))
                .ToArray();
            var byUnion = new Dictionary<SearchBitboard, List<PlacementPair>>();
            for (var left = 0; left < placements.Length; left++)
            {
                for (var right = left + 1; right < placements.Length; right++)
                {
                    if (placements[left].Mask.Intersects(placements[right].Mask) ||
                        !HasSupportOrder(placements[left].Mask, placements[right].Mask))
                    {
                        continue;
                    }

                    var pair = new PlacementPair(placements[left], placements[right]);
                    var union = pair.Left.Mask | pair.Right.Mask;
                    if (!byUnion.TryGetValue(union, out var pairs))
                    {
                        pairs = [];
                        byUnion.Add(union, pairs);
                    }

                    if (pairs.All(existing => Normalize(existing) != Normalize(pair)))
                    {
                        pairs.Add(pair);
                    }
                }
            }

            var ambiguous = byUnion
                .OrderBy(static pair => MaskKey(pair.Key), StringComparer.Ordinal)
                .FirstOrDefault(static pair => pair.Value.Count >= 2);
            if (ambiguous.Value is null || ambiguous.Value.Count < 2)
            {
                continue;
            }

            var expected = ambiguous.Value
                .Take(2)
                .Select(Normalize)
                .ToArray();
            var plan = CreatePlan(piece, piece);
            var core = new TSpinGoalCore(
                terminal,
                [0],
                ambiguous.Key,
                ambiguous.Key,
                terminalMask,
                SearchBitboard.Empty,
                ambiguous.Key | terminalMask);
            var goal = new TSpinGoal(
                core,
                new AutoConstructionEnvelope(0, 10, 0, 6),
                plan,
                minLineFillPieces: 2,
                lowerBandAxisColumn: null);
            return new AmbiguousFixture(
                SearchBoard.Empty,
                goal,
                piece,
                ambiguous.Key,
                expected);
        }

        throw new InvalidOperationException(
            "The test geometry catalog did not contain an ambiguous two-piece tiling.");
    }

    private static TSpinGoal CreateGoal(
        SearchBoard board,
        PlacementPoseEvidence terminal,
        IReadOnlyList<int> targetRows,
        IReadOnlyList<CellKind> setupPieces,
        SearchBitboard cornerRequirement,
        int minLineFillPieces)
    {
        var terminalMask = ToMask(terminal.Cells);
        var rowsMask = CreateFullRowsMask(targetRows);
        var lineRequired = rowsMask & ~terminalMask;
        var allCorners = GetInBoardCorners(terminal);
        var core = new TSpinGoalCore(
            terminal,
            targetRows,
            lineRequired,
            lineRequired | cornerRequirement,
            terminalMask,
            cornerRequirement,
            rowsMask | terminalMask | allCorners);
        var plan = CreatePlan(setupPieces.ToArray());
        return new TSpinGoal(
            core,
            new AutoConstructionEnvelopeBuilder().Build(
                board,
                core,
                setupPieces.Count),
            plan,
            minLineFillPieces,
            lowerBandAxisColumn: null);
    }

    private static PieceFlowPlan CreatePlan(params CellKind[] setupPieces)
    {
        var pieces = setupPieces.Append(CellKind.T).ToArray();
        return new PieceFlowPlan(
            pieces.Select((piece, index) =>
                new PieceTurn(index, piece, PieceFlowHoldAction.None)),
            terminalTurnIndex: pieces.Length - 1);
    }

    private static IReadOnlyList<TestPlacement> EnumerateTestPlacements(CellKind piece)
    {
        var byMask = new Dictionary<SearchBitboard, TestPlacement>();
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var local = TetrominoGeometry.GetLocalCells(piece, rotation);
            for (var originY = -3; originY <= 3; originY++)
            {
                for (var originX = -3; originX <= 5; originX++)
                {
                    var cells = local.Select(cell =>
                        new GameplayGridPoint(
                            originX + cell.X,
                            originY + cell.Y)).ToArray();
                    if (cells.Any(static cell =>
                            cell.X < 0 || cell.X > 5 ||
                            cell.Y < 0 || cell.Y > 3))
                    {
                        continue;
                    }

                    var mask = ToMask(cells);
                    byMask.TryAdd(
                        mask,
                        new TestPlacement(piece, rotation, originX, originY, mask));
                }
            }
        }

        return byMask.Values
            .OrderBy(static placement => placement.Rotation)
            .ThenBy(static placement => placement.OriginY)
            .ThenBy(static placement => placement.OriginX)
            .ToArray();
    }

    private static bool HasSupportOrder(SearchBitboard left, SearchBitboard right)
    {
        var empty = SearchBitboard.Empty;
        return IsGrounded(left, empty) && IsGrounded(right, left) ||
            IsGrounded(right, empty) && IsGrounded(left, right);
    }

    private static bool IsGrounded(SearchBitboard placement, SearchBitboard occupied) =>
        placement.GetOccupiedCells().Any(cell =>
            cell.Y == 0 || occupied.IsOccupied(cell.X, cell.Y - 1));

    private static SearchBoard FillRowsExcept(
        SearchBoard source,
        IEnumerable<int> rows,
        SearchBitboard excluded)
    {
        var result = source;
        foreach (var row in rows)
        {
            for (var x = 0; x < SearchBitboard.Width; x++)
            {
                if (!excluded.IsOccupied(x, row))
                {
                    result = result.WithCell(x, row);
                }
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

    private static SearchBitboard GetInBoardCorners(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var (deltaX, deltaY) in new[] { (-1, 1), (1, 1), (-1, -1), (1, -1) })
        {
            var x = pose.Pivot.X + deltaX;
            var y = pose.Pivot.Y + deltaY;
            if ((uint)x < SearchBitboard.Width && (uint)y < SearchBitboard.Height)
            {
                result = result.WithCell(x, y);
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

    private static string Normalize(IEnumerable<PlacedPieceTemplate> placements) =>
        string.Join(
            "|",
            placements.Select(placement => $"{placement.Piece}:{MaskKey(placement.Mask)}")
                .Order(StringComparer.Ordinal));

    private static string Normalize(PlacementPair pair) =>
        string.Join(
            "|",
            new[] { pair.Left, pair.Right }
                .Select(placement => $"{placement.Piece}:{MaskKey(placement.Mask)}")
                .Order(StringComparer.Ordinal));

    private static string MaskKey(SearchBitboard mask)
    {
        Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
        mask.CopyWordsTo(words);
        return string.Join(
            "-",
            words.ToArray().Select(static word => word.ToString("X16")));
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

    private static void NotNull(object? value)
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected non-null.");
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

    private sealed record LineFixture(
        SearchBoard Board,
        TSpinGoal Goal,
        CellKind SetupPiece,
        SearchBitboard ExpectedPlacement);

    internal sealed record CornerScaffoldFixture(
        SearchBoard Board,
        TSpinGoal Goal,
        SearchBitboard LinePlacement,
        SearchBitboard RoofPlacement);

    internal sealed record RelevanceFixture(
        SearchBoard Board,
        TSpinGoal Goal,
        IReadOnlyList<PlacedPieceTemplate> Placements);

    private sealed record SolverFixture(SearchBoard Board, TSpinGoal Goal);

    private sealed record AmbiguousFixture(
        SearchBoard Board,
        TSpinGoal Goal,
        CellKind Piece,
        SearchBitboard SharedOccupancy,
        IReadOnlyList<string> ExpectedGeometryKeys);

    private readonly record struct TestPlacement(
        CellKind Piece,
        RotationState Rotation,
        int OriginX,
        int OriginY,
        SearchBitboard Mask);

    private readonly record struct PlacementPair(
        TestPlacement Left,
        TestPlacement Right);
}
