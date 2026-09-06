using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class FinalRotationAlternativeTests
{
    internal static void Register(Action<string, Action> run)
    {
        foreach (var scenario in AnytimeBenchmarkCorpus.Create())
            run($"final-rotation alternatives contain every independent Core BFS edge: {scenario.Id}", () => CompareCore(scenario));
        run("future kick blockers and missing support never kill structural alternatives", FutureBlockers);
        run("required-empty alternative deaths are monotone under added cells", EmptyConflict);
        run("all-dead final rotations prune legacy DFS and resumable DFS/MITM", AllDeadSolvers);
        run("line signature cache shares only exact board masks and piece multisets", CacheIdentity);
        run("line signature cache retries incomplete work and cancels even cache hits", CacheIncomplete);
    }

    private static void CompareCore(AnytimeScenario scenario)
    {
        var movement = AnytimeBenchmarkCorpus.Movement(scenario);
        var reachable = new ReachableLockEnumerator().Enumerate(scenario.Board.ToBoardSnapshot(), CellKind.T, movement);
        foreach (var terminal in reachable.Locks)
        {
            var alternatives = FinalRotationAlternativeSet.Create(terminal.Pose, movement);
            var alive = alternatives.SurvivingBits(scenario.Board.Occupancy, alternatives.AllBits, finalBoard: true);
            foreach (var edge in terminal.RotationEndEdges)
            {
                var witness = NormalizedRotationWitness.FromRotationEndEdge(edge);
                var index = alternatives.Alternatives.ToList().FindIndex(item => item.Witness == witness);
                Require(index >= 0 && (alive & (BigInteger.One << index)) != 0,
                    $"A Core BFS rotation witness was removed: {scenario.Id}, {witness}.");
            }
        }
    }

    private static void FutureBlockers()
    {
        var tested = 0;
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var set = FinalRotationAlternativeSet.Create(Pose(rotation, 3, 6), MovementRuleProfile.TetrioSrsPlus);
            foreach (var alternative in set.Alternatives.Where(item => item.EarlierKickMustHit.Count > 0))
            {
                Require(alternative.CanSurvive(SearchBitboard.Empty, finalBoard: false),
                    "A currently legal earlier kick was treated as permanently legal.");
                Require(!alternative.CanSurvive(SearchBitboard.Empty, finalBoard: true),
                    "A finished empty board improperly proves kick blockers/support.");
                var witnessBoard = SearchBitboard.Empty;
                var requiredEmpty = alternative.RequiredEmptyBefore | alternative.RequiredEmptyAfter;
                foreach (var blocker in alternative.EarlierKickMustHit)
                {
                    var cell = (blocker & ~requiredEmpty).GetOccupiedCells().First();
                    witnessBoard = witnessBoard.WithCell(cell.X, cell.Y);
                }
                Require(alternative.CanSurvive(witnessBoard, finalBoard: false),
                    "Adding legal future kick blockers killed their own alternative.");
                tested++;
            }
        }
        Require(tested > 0, "No non-direct future-kick alternative was exercised.");
        var high = FinalRotationAlternativeSet.Create(Pose(RotationState.Spawn, 3, 35), MovementRuleProfile.TetrioSrsPlus);
        Require(!high.SurvivingBits(SearchBitboard.Empty, high.AllBits).IsZero &&
            high.SurvivingBits(SearchBitboard.Empty, high.AllBits, finalBoard: true).IsZero,
            "A presently floating high terminal was hard-pruned before future support.");
    }

    private static void EmptyConflict()
    {
        var set = FinalRotationAlternativeSet.Create(Pose(RotationState.Right, 3, 6), MovementRuleProfile.TetrioSrsPlus);
        for (var index = 0; index < set.Alternatives.Count; index++)
        {
            var cell = set.Alternatives[index].RequiredEmptyBefore.GetOccupiedCells().First();
            var occupied = SearchBitboard.Empty.WithCell(cell.X, cell.Y);
            var bit = BigInteger.One << index;
            Require(set.SurvivingBits(occupied, bit).IsZero, "A required-empty collision survived.");
            Require(set.SurvivingBits(occupied.WithCell(9, 39), bit).IsZero,
                "Added cells resurrected an irreversible empty conflict.");
        }
        Require(set.SurvivingBits(SearchBitboard.Empty, BigInteger.Zero).IsZero,
            "A previously dead alternative was silently reintroduced.");
        var no180 = new MovementRuleProfile(MovementRuleProfile.TetrioSrsPlus.Id, MovementRuleProfile.TetrioSrsPlus.KickProvider,
            allow180: false, supportsTetrioSpinRecognition: true);
        var restricted = FinalRotationAlternativeSet.Create(Pose(RotationState.Right, 3, 6), no180);
        Require(restricted.Key != set.Key && restricted.Alternatives.All(item => item.Witness.EdgeKind != ReachabilityEdgeKind.Rotate180),
            "The profile/180 scope was erased from alternative identity.");
    }

    private static void AllDeadSolvers()
    {
        var terminal = Pose(RotationState.Spawn, 3, 5);
        var set = FinalRotationAlternativeSet.Create(terminal, MovementRuleProfile.TetrioSrsPlus);
        var footprint = TwoPieceExactOracle.Mask(terminal);
        var occupied = SearchBitboard.Empty;
        foreach (var alternative in set.Alternatives)
        {
            var cell = (alternative.RequiredEmptyBefore & ~footprint).GetOccupiedCells().First();
            occupied = occupied.WithCell(cell.X, cell.Y);
        }
        var board = new SearchBoard(occupied);
        Require(!board.HasFullRows && !footprint.Intersects(occupied) && set.SurvivingBits(occupied, set.AllBits).IsZero,
            "The all-dead fixture needs free terminal cells and no intermediate full row.");
        var plan = new PieceFlowPlan([new PieceTurn(0, CellKind.T, PieceFlowHoldAction.None)], 0);
        TSpinGoal Goal(FinalRotationAlternativeSet? rotations) => new(new TSpinGoalCore(terminal, [5],
            SearchBitboard.Empty, SearchBitboard.Empty, footprint, SearchBitboard.Empty, footprint, rotations),
            new(0, 10, 0, 40), plan, 0, null);
        var budget = new SearchBudget();
        var legacy = new StructuralExactSolver().Solve(new(board, Goal(null), budget));
        Require(legacy.IsComplete && legacy.Constructions.Count == 1,
            "The control must have one structural candidate without precomputed alternatives.");
        var request = new StructuralSearchRequest(board, Goal(set), budget);
        var rejected = new StructuralExactSolver().Solve(request);
        Require(rejected.IsComplete && rejected.Constructions.Count == 0 && rejected.Diagnostics.Pruning.RotationPrunes > 0,
            "Legacy DFS failed to stop a proved-dead rotation set.");
        IStructuralSearchCursor[] cursors = [new StructuralExactSolver().CreateCursor(request),
            new MeetInTheMiddleStructuralSolver().CreateCursor(request),
            new GoalFamilySearchCursor(board, [new(Goal(set).Geometry, [plan])], budget),
            new MitmGoalFamilySearchCursor(board, [new(Goal(set).Geometry, [plan])], budget)];
        foreach (var cursor in cursors)
        {
            var count = 0;
            for (var sliceIndex = 0; sliceIndex < 1000 && !cursor.IsComplete; sliceIndex++)
                count += cursor.Advance(new(TimeSpan.FromSeconds(10), 1, 1, 1)).Constructions.Count;
            Require(cursor.IsComplete && count == 0 && cursor.Diagnostics.Pruning.RotationPrunes > 0,
                "A resumable structural solver retained a proved-dead rotation set.");
        }
    }

    private static void CacheIdentity()
    {
        var cache = new CachedPieceSpecificLineFillLowerBound();
        var required = SearchBitboard.Empty.WithCell(0, 0).WithCell(9, 0);
        var source = new PieceSpecificLineFillLowerBound();
        var first = cache.CalculateBounded(SearchBoard.Empty, required, SearchBitboard.Empty, [CellKind.O, CellKind.I], 50_000);
        var hit = cache.CalculateBounded(SearchBoard.Empty, required, SearchBitboard.Empty, [CellKind.I, CellKind.O], 1);
        Require(first.Status == PieceSpecificLineFillLowerBoundStatus.Exact && cache.Hits == 1 && hit.ConsumedEntries == 0 &&
            hit.MinimumPieces == first.MinimumPieces, "Piece order prevented multiset reuse or a hit spent DP entries.");
        var variants = new[]
        {
            (Board: SearchBoard.Empty.WithCell(0, 0), Forbidden: SearchBitboard.Empty, Pieces: new[] { CellKind.O, CellKind.I }),
            (Board: SearchBoard.Empty, Forbidden: SearchBitboard.Empty.WithCell(0, 0), Pieces: new[] { CellKind.O, CellKind.I }),
            (Board: SearchBoard.Empty, Forbidden: SearchBitboard.Empty, Pieces: new[] { CellKind.O }),
        };
        foreach (var variant in variants)
        {
            var actual = cache.CalculateBounded(variant.Board, required, variant.Forbidden, variant.Pieces, 50_000);
            var expected = source.CalculateBounded(variant.Board, required, variant.Forbidden, variant.Pieces, 50_000);
            Require(actual == expected && cache.Hits == 1, "An incomplete cache key reused another board/mask/multiset.");
        }
        Require(cache.EstimatedMemoryBytes > 0, "Cache memory escaped diagnostics.");
    }

    private static void CacheIncomplete()
    {
        var cache = new CachedPieceSpecificLineFillLowerBound();
        var required = SearchBitboard.Empty;
        for (var x = 0; x < 4; x++) required = required.WithCell(x, 0);
        var first = cache.CalculateBounded(SearchBoard.Empty, required, SearchBitboard.Empty, [CellKind.I], 1);
        var retry = cache.CalculateBounded(SearchBoard.Empty, required, SearchBitboard.Empty, [CellKind.I], 50_000);
        Require(first.Status == PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget &&
            retry.Status == PieceSpecificLineFillLowerBoundStatus.Exact && cache.Hits == 0,
            "An incomplete signature search became a cached negative.");
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        try
        {
            cache.CalculateBounded(SearchBoard.Empty, required, SearchBitboard.Empty, [CellKind.I], 1, cancellation.Token);
            throw new InvalidOperationException("A cache hit ignored cancellation.");
        }
        catch (OperationCanceledException) { }
        Require(cache.Hits == 0, "Cancellation mutated cache-hit diagnostics.");
    }

    private static PlacementPoseEvidence Pose(RotationState rotation, int x, int y) =>
        TetrominoGeometry.CreatePose(CellKind.T, rotation, x, y, EvidenceConfidence.GeometryDerived);
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
