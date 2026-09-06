using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class OrderedPrefixCursorTests
{
    public static void Register(Action<string, Action> run)
    {
        run("ordered prefix one-step DFS matches an independent finite Core oracle", CoreOracleAndResume);
        run("ordered prefix retains same-board different ordered construction witnesses", CanonicalWitnesses);
        run("ordered prefix FIFO eviction only repeats work and bounds retained state", PositiveEviction);
        run("ordered prefix enumerates the real seven-piece TSD vertical-I prefix", SevenPieceTsdPrefix);
        run("ordered prefix resolves empty swap disabled and unknown HOLD exactly", HoldTransitions);
        run("ordered prefix never collapses and continues intermediate full rows", IntermediateClears);
        run("ordered prefix cancellation leaves interrupted Core BFS resumable", Cancellation);
        run("ordered prefix charges scalar BFS states and uncached live lock payload", AccountingAndBounds);
    }

    private static void CoreOracleAndResume()
    {
        var request = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.T], holdAvailable: false));
        var plan = Plan(CellKind.O, CellKind.O, CellKind.T);
        var expected = Oracle(request, plan);
        using var cursor = Cursor(request, plan);
        var actual = Drain(cursor);
        Require(expected.SetEquals(actual.Select(Signature)) && actual.Count == expected.Count,
            "One-operation calls lost or duplicated a physical ordered prefix.");
        Require(actual.All(witness => witness.Flow == new PieceFlowState(CellKind.T, 2, null, HoldKnowledge.KnownEmpty, true, 2) &&
            witness.Placements.Select(piece => piece.Occurrence.Index).SequenceEqual(new[] { 0, 1 }) &&
            witness.Placements is ICollection<PlacedPieceTemplate> { IsReadOnly: true }), "Witness flow/order is not exact and immutable.");
        var states = cursor.States;
        Require(cursor.Step(CancellationToken.None) is null && cursor.States == states, "An exhausted cursor performed more work.");
        var threeRequest = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.O, CellKind.T], holdAvailable: false), 4);
        using var three = Cursor(threeRequest, Plan(CellKind.O, CellKind.O, CellKind.O, CellKind.T), depth: 3);
        var leaf = First(three);
        Require(leaf.Placements.Count == 3 && leaf.Flow.LockedPieceCount == 3 && leaf.Flow.Current == CellKind.T,
            "Three-turn mode did not retain its third legal prefix placement.");
    }

    private static void CanonicalWitnesses()
    {
        var request = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.T], holdAvailable: false));
        using var cursor = Cursor(request, Plan(CellKind.O, CellKind.O, CellKind.T));
        var witnesses = Drain(cursor);
        var left = PoseMask(CellKind.O, RotationState.Spawn, -1, -1);
        var right = PoseMask(CellKind.O, RotationState.Spawn, 1, -1);
        Require(witnesses.Any(witness => witness.Placements[0].Mask == left && witness.Placements[1].Mask == right) &&
            witnesses.Any(witness => witness.Placements[0].Mask == right && witness.Placements[1].Mask == left),
            "Board-plus-flow canonicalization erased a distinct first move/order.");
        Require(cursor.TranspositionHits > 0 && cursor.DuplicateWitnesses > 0 && cursor.CanonicalStates < cursor.PrefixStates,
            "Canonical state sharing did not distinguish state hits from duplicate ordered witnesses.");
    }

    private static void PositiveEviction()
    {
        var request = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.T], holdAvailable: false));
        var plan = Plan(CellKind.O, CellKind.O, CellKind.T);
        var expected = Oracle(request, plan);
        foreach (var capacity in new[] { 0, 1, 2 })
        {
            using var cursor = Cursor(request, plan, capacity: capacity);
            var actual = Drain(cursor);
            Require(expected.SetEquals(actual.Select(Signature)), "Positive eviction became an unsafe negative memo.");
            Require(cursor.EstimatedMemoryBytes <= 4096L + capacity * 2048L, "Eviction did not bound the retained positive table.");
        }
    }

    private static void SevenPieceTsdPrefix()
    {
        var source = ProductionPatternCorpus.Create().Single(seed => seed.Id == "tsd-seven/d00/s3f/strict");
        var request = Request(source.Board, new(CellKind.I, [CellKind.I, CellKind.I, CellKind.L, CellKind.Z, CellKind.J, CellKind.T],
            holdAvailable: false), 7);
        using var cursor = Cursor(request, Plan(CellKind.I, CellKind.I, CellKind.I, CellKind.L, CellKind.Z, CellKind.J, CellKind.T));
        PrefixWitness? found = null;
        for (var step = 0; step < 20_000 && !cursor.IsComplete && found is null; step++)
        {
            var witness = cursor.Step(CancellationToken.None);
            if (witness is not null && witness.Placements[0].Mask == source.Placements[0].Mask &&
                witness.Placements[1].Mask == source.Placements[1].Mask) found = witness;
        }
        Require(found is not null && found.Flow.Current == CellKind.I && found.Flow.NextIndex == 2 &&
            found.Board.OccupiedCount == 8, "The real required vertical-I pair was not reached by forward Core BFS.");
    }

    private static void HoldTransitions()
    {
        var empty = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.I, CellKind.I, CellKind.T]));
        using (var cursor = Cursor(empty, Plan((CellKind.I, PieceFlowHoldAction.StoreCurrentAndTakeNext),
                   (CellKind.I, PieceFlowHoldAction.None), (CellKind.T, PieceFlowHoldAction.None))))
            Require(First(cursor).Flow == new PieceFlowState(CellKind.T, 3, CellKind.O, HoldKnowledge.KnownPiece, true, 2),
                "Empty HOLD failed to consume its extra NEXT entry.");
        var swap = Request(SearchBoard.Empty, new(CellKind.J, [CellKind.I, CellKind.T], HoldKnowledge.KnownPiece, CellKind.I));
        var swapPlan = Plan((CellKind.I, PieceFlowHoldAction.SwapKnownPiece), (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        using (var cursor = Cursor(swap, swapPlan))
            Require(First(cursor).Flow == new PieceFlowState(CellKind.T, 2, CellKind.J, HoldKnowledge.KnownPiece, true, 2),
                "Known HOLD exchange changed CURRENT/NEXT/HOLD state.");
        var reenabled = Request(SearchBoard.Empty, new(CellKind.I, [CellKind.J, CellKind.T], HoldKnowledge.KnownPiece, CellKind.O, false));
        using (var cursor = Cursor(reenabled, Plan((CellKind.I, PieceFlowHoldAction.None),
                   (CellKind.O, PieceFlowHoldAction.SwapKnownPiece), (CellKind.T, PieceFlowHoldAction.None))))
            Require(First(cursor).Flow.HeldPiece == CellKind.J, "A real lock did not re-enable HOLD for the next turn.");
        var unknown = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.T], HoldKnowledge.Unknown));
        using (var cursor = Cursor(unknown, Plan(CellKind.O, CellKind.O, CellKind.T)))
            Require(First(cursor).Flow.HoldKnowledge == HoldKnowledge.Unknown, "A known no-HOLD route invented held contents.");
        foreach (var invalid in new[]
        {
            Request(SearchBoard.Empty, new(CellKind.J, [CellKind.I, CellKind.T], HoldKnowledge.KnownPiece, CellKind.I, false)),
            Request(SearchBoard.Empty, new(CellKind.J, [CellKind.I, CellKind.T], HoldKnowledge.Unknown)),
            Request(SearchBoard.Empty, new(null, [CellKind.I, CellKind.I, CellKind.T])),
        })
        {
            using var cursor = Cursor(invalid, swapPlan);
            Require(cursor.IsComplete && cursor.PieceFlowRejects > 0 && cursor.PrefixStates == 0,
                "An unavailable/unknown HOLD or CURRENT was fabricated.");
        }
        using var missing = Cursor(Request(SearchBoard.Empty, new(CellKind.I, [CellKind.I], holdAvailable: false)),
            Plan(CellKind.I, CellKind.I, CellKind.T));
        Require(missing.IsComplete && missing.PieceFlowRejects > 0, "A missing NEXT suffix was guessed after the prefix.");
    }

    private static void IntermediateClears()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("######...."));
        var request = Request(board, new(CellKind.I, [CellKind.O, CellKind.T], holdAvailable: false));
        var plan = Plan(CellKind.I, CellKind.O, CellKind.T);
        using var cursor = Cursor(request, plan);
        var actual = Drain(cursor);
        Require(actual.Count > 0 && cursor.IntermediateClearRejects > 0 && Oracle(request, plan).SetEquals(actual.Select(Signature)),
            "An intermediate clear was collapsed/continued or legal no-clear branches disappeared.");
        Require(actual.All(witness => witness.Placements[0].Mask != PoseMask(CellKind.I, RotationState.Spawn, 6, -2)),
            "A first-step line clear became a two-step setup prefix.");
    }

    private static void Cancellation()
    {
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        var request = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.T], holdAvailable: false));
        var plan = Plan(CellKind.O, CellKind.O, CellKind.T);
        using var cursor = Cursor(request, plan);
        var initialMemory = cursor.EstimatedMemoryBytes;
        Throws<OperationCanceledException>(() => cursor.Step(cancelled.Token));
        Require(cursor.States == 0 && cursor.PrefixStates == 0 && cursor.EstimatedMemoryBytes == initialMemory,
            "Pre-cancellation mutated a pending cursor.");
        using var duringBfs = new CancellationTokenSource();
        var provider = new CancelOnceKickProvider(duringBfs);
        var movement = new MovementRuleProfile(provider.ProfileId, provider, true, true);
        var interruptedRequest = Request(request.InitialBoard, request.PieceFlow, movement: movement);
        using var interrupted = Cursor(interruptedRequest, plan);
        Throws<OperationCanceledException>(() => interrupted.Step(duringBfs.Token));
        Require(interrupted.States == 0 && interrupted.PrefixStates == 0 && !interrupted.IsComplete,
            "Interrupted Core BFS advanced its unfinished frame.");
        Require(Oracle(request, plan).SetEquals(Drain(interrupted).Select(Signature)), "A cancelled BFS could not resume its exact frontier.");
    }

    private static void AccountingAndBounds()
    {
        var request = Request(SearchBoard.Empty, new(CellKind.O, [CellKind.O, CellKind.T], holdAvailable: false));
        var plan = Plan(CellKind.O, CellKind.O, CellKind.T);
        var cache = new SearchReachabilityCache(0L);
        using var cursor = new OrderedPrefixCursor(request, plan, 2, cache);
        var initial = cursor.EstimatedMemoryBytes;
        cursor.Step(CancellationToken.None);
        var scalarStates = new ReachableLockEnumerator().Enumerate(request.InitialBoard.ToBoardSnapshot(), CellKind.O,
            request.MovementRules).ReachableStateCount;
        Require(cursor.States == scalarStates + 1L && cursor.EstimatedMemoryBytes > initial && cache.EstimatedRetainedBytes == 0,
            "BFS work or uncached live lock payload escaped accounting.");
        cursor.Dispose();
        Require(cursor.IsComplete && cursor.EstimatedMemoryBytes == 0, "Dispose retained prefix resources.");
        Throws<ObjectDisposedException>(() => cursor.Step(CancellationToken.None));
        Throws<ArgumentOutOfRangeException>(() => new OrderedPrefixCursor(request, plan, 1, cache));
        Throws<ArgumentOutOfRangeException>(() => new OrderedPrefixCursor(request, plan, 3, cache));
        Throws<ArgumentOutOfRangeException>(() => new OrderedPrefixCursor(request, plan, 2, cache, -1));
    }

    private static HashSet<string> Oracle(GoalDirectedSearchRequest request, PieceFlowPlan plan)
    {
        var core = new ReachableLockEnumerator();
        var result = new HashSet<string>(StringComparer.Ordinal);
        var firstKind = plan.Turns[0].Piece;
        var secondKind = plan.Turns[1].Piece;
        foreach (var first in core.Enumerate(request.InitialBoard.ToBoardSnapshot(), firstKind, request.MovementRules).Locks
                     .DistinctBy(item => PoseMask(item.Pose.Piece, item.Pose.Rotation, item.Pose.OriginX, item.Pose.OriginY)))
        {
            var firstMask = PoseMask(firstKind, first.Pose.Rotation, first.Pose.OriginX, first.Pose.OriginY);
            var middle = new SearchBoard(request.InitialBoard.Occupancy | firstMask);
            if (middle.HasFullRows) continue;
            foreach (var second in core.Enumerate(middle.ToBoardSnapshot(), secondKind, request.MovementRules).Locks
                         .DistinctBy(item => PoseMask(item.Pose.Piece, item.Pose.Rotation, item.Pose.OriginX, item.Pose.OriginY)))
            {
                var secondMask = PoseMask(secondKind, second.Pose.Rotation, second.Pose.OriginX, second.Pose.OriginY);
                if (new SearchBoard(middle.Occupancy | secondMask).HasFullRows) continue;
                result.Add(Key(firstKind, firstMask) + "/" + Key(secondKind, secondMask));
            }
        }
        return result;
    }
    private static List<PrefixWitness> Drain(OrderedPrefixCursor cursor)
    {
        var result = new List<PrefixWitness>();
        for (var operation = 0; operation < 100_000 && !cursor.IsComplete; operation++)
        {
            var before = cursor.States;
            var witness = cursor.Step(CancellationToken.None);
            Require(cursor.States > before, "A live atomic step did not charge work.");
            if (witness is not null) result.Add(witness);
        }
        Require(cursor.IsComplete, "The small finite prefix scope failed to exhaust.");
        return result;
    }
    private static PrefixWitness First(OrderedPrefixCursor cursor)
    {
        for (var operation = 0; operation < 10_000 && !cursor.IsComplete; operation++)
            if (cursor.Step(CancellationToken.None) is { } witness) return witness;
        throw new InvalidOperationException("Expected a known reachable prefix witness.");
    }
    private static string Signature(PrefixWitness witness) => string.Join('/', witness.Placements.Select(piece => Key(piece.Piece, piece.Mask)));
    private static string Key(CellKind piece, SearchBitboard mask) => piece + ":" +
        string.Join(',', mask.GetOccupiedCells().Select(cell => cell.Y * 10 + cell.X).Order());
    private static SearchBitboard PoseMask(CellKind piece, RotationState rotation, int x, int y) =>
        TetrominoGeometry.GetAbsoluteCells(piece, rotation, x, y).Aggregate(SearchBitboard.Empty, (mask, cell) => mask.WithCell(cell.X, cell.Y));
    private static PieceFlowPlan Plan(params CellKind[] pieces) => Plan(pieces.Select(piece => (piece, PieceFlowHoldAction.None)).ToArray());
    private static PieceFlowPlan Plan(params (CellKind Piece, PieceFlowHoldAction Hold)[] turns) =>
        new(turns.Select((turn, index) => new PieceTurn(index, turn.Piece, turn.Hold)), turns.Length - 1);
    private static OrderedPrefixCursor Cursor(GoalDirectedSearchRequest request, PieceFlowPlan plan, int depth = 2, int capacity = 4096) =>
        new(request, plan, depth, new SearchReachabilityCache(8L * 1024 * 1024), capacity);
    private static GoalDirectedSearchRequest Request(SearchBoard board, PieceFlowInput flow, int maximum = 3, MovementRuleProfile? movement = null) =>
        new(board, flow, movement ?? MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new(MaxTotalPieces: maximum));
    private sealed class CancelOnceKickProvider(CancellationTokenSource source) : IRotationKickProvider
    {
        private bool _cancelled;
        public string ProfileId => MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId;
        public IReadOnlyList<RotationKickAttempt> GetKickAttempts(CellKind piece, RotationState from, RotationState to)
        {
            if (!_cancelled) { _cancelled = true; source.Cancel(); }
            return MovementRuleProfile.TetrioSrsPlus.KickProvider.GetKickAttempts(piece, from, to);
        }
    }
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
