using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class SearchRerootTests
{
    public static void Register(Action<string, Action> run)
    {
        run("exact child reroot rebinds verified suffix first move depth and rank", ExactSuccessor);
        run("reroot mismatch starts a fresh exact search without stale candidates", MismatchFallsBack);
        run("cancelled root retains its verified plans for authoritative reroot", CancellationRetainsProofs);
        run("same-board reachability is reused but changed-board negatives are not", CacheReuse);
    }

    private static PersistentSearchOptions Options => PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
    {
        CumulativeCpuLimit = TimeSpan.FromMinutes(2), CumulativeStateLimit = 2_000_000,
        ConstructionPolicy = ConstructionPolicy.StrictRelevant,
        CumulativeOrderedLimit = 100_000,
    };

    internal static GoalDirectedSearchRequest Request(SearchBoard? board = null, PieceFlowInput? flow = null, int maximum = 2) => new(
        board ?? SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####.#####", "####.#####", "####.#####")),
        flow ?? new PieceFlowInput(CellKind.L, [CellKind.I, CellKind.O, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece, CellKind.T),
        MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
        new TSpinSearchOptions(MaxTotalPieces: maximum), structuralBudget:
            new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 50_000));

    private static (PersistentTSpinSearchSession Root, GoalDirectedSearchRequest Next, AuthoritativeSearchLock Boundary,
        PersistentSearchSnapshot Snapshot) Fixture(bool unfinished = false)
    {
        var request = Request(maximum: unfinished ? 7 : 2);
        var root = new PersistentTSpinSearchSession(request, Options);
        var snapshot = root.Advance(new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 32, 3, 3));
        if (!unfinished) snapshot = Complete(root);
        else
            for (var i = 0; root.CanContinue && i < 2_000 &&
                !root.CandidatePool.Paths.Any(path => path.Construction.ActualTotalPieceCount == 2); i++)
                snapshot = root.Advance(new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 32, 3, 3));
        var path = root.CandidatePool.Paths.FirstOrDefault(path => path.Construction.ActualTotalPieceCount == 2 &&
            path.Construction.Steps[0].HoldAction == PieceFlowHoldAction.None)
            ?? throw new InvalidOperationException("The real fixture produced no setup-L / held-T continuation.");
        var first = path.Construction.Steps[0];
        var mask = SearchBitboard.Empty;
        foreach (var cell in first.Pose.Cells) mask = mask.WithCell(cell.X, cell.Y);
        var board = new SearchBoard(request.InitialBoard.Occupancy | mask);
        var next = Request(board, new PieceFlowInput(CellKind.I, [CellKind.O, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece, CellKind.T), maximum: request.SearchOptions.MaxTotalPieces);
        var boundary = new AuthoritativeSearchLock(request.InitialBoard, board, CellKind.L, mask,
            PieceFlowHoldAction.None, first.Pose, 5, 10, 11, 3, 200);
        return (root, next, boundary, snapshot);
    }

    private static void ExactSuccessor()
    {
        var fixture = Fixture();
        using var root = fixture.Root;
        using var successor = root.CreateSuccessor(fixture.Next, Options, fixture.Boundary);
        var result = Complete(successor);
        Require(result.Metrics.Reuse.Status == SearchRerootStatus.ExactChild &&
            result.Metrics.Reuse.ExactRerootSuccesses == 1 && result.Metrics.Reuse.ReusedTerminalSuffixes > 0,
            "Exact child did not reuse and verify any suffix.");
        Require(successor.CandidatePool.Paths.Any(path => path.Construction.ActualTotalPieceCount == 1 &&
            path.FirstMove.Piece == CellKind.T && path.FirstMove.UsesHoldBeforePlacement),
            "The consumed L remained in the successor's first move/depth.");
        Require(successor.CandidatePool.Paths.All(path => path.Construction.Steps[0].TurnIndex == 0),
            "Old-root turn indices leaked into the new session.");
        using var fresh = new PersistentTSpinSearchSession(fixture.Next, Options);
        var expected = Complete(fresh);
        Require(result.Result.AllFirstMoves.Select(move => (move.Key, move.Rank, move.TotalPathCount))
            .SequenceEqual(expected.Result.AllFirstMoves.Select(move => (move.Key, move.Rank, move.TotalPathCount))),
            "Reroot changed the exact child scope's moves, semantic ranks or represented path counts.");
    }

    private static void MismatchFallsBack()
    {
        var fixture = Fixture();
        using var root = fixture.Root;
        var changed = fixture.Next.InitialBoard.WithCell(9, 39);
        var changedRequest = Request(changed, fixture.Next.PieceFlow);
        using var successor = root.CreateSuccessor(changedRequest, Options, fixture.Boundary with { AfterBoard = changed });
        var result = Complete(successor);
        Require(result.Metrics.Reuse.Status == SearchRerootStatus.Rejected && result.Metrics.Reuse.ReusedTerminalSuffixes == 0,
            "An unexpected hidden cell reused old suffixes.");
        using var fresh = new PersistentTSpinSearchSession(changedRequest, Options);
        var expected = Complete(fresh);
        Require(result.Result.TopCandidates.Select(move => (move.Key, move.Rank))
            .SequenceEqual(expected.Result.TopCandidates.Select(move => (move.Key, move.Rank))),
            "Mismatch fallback retained a stale candidate.");
    }

    private static void CancellationRetainsProofs()
    {
        var fixture = Fixture(unfinished: true);
        using var root = fixture.Root;
        Require(root.CanContinue, "Cancellation fixture had already completed.");
        var count = root.VerifiedPlans.PathCount;
        using var stop = new CancellationTokenSource();
        stop.Cancel();
        var cancelled = root.Advance(SearchSliceBudget.Unlimited, stop.Token);
        Require(cancelled.Result.CoverageStatus == SearchCoverageStatus.Cancelled, "The active root was not cancelled.");
        Require(root.VerifiedPlans.PathCount == count && count > 0, "Cancellation discarded verified prefix proofs.");
        using var successor = root.CreateSuccessor(fixture.Next, Options, fixture.Boundary);
        var resumed = successor.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 1, 50, 50));
        Require(resumed.Metrics.Reuse.ReusedTerminalSuffixes > 0, "A cancelled lifetime could not transfer exact suffixes.");
    }

    private static void CacheReuse()
    {
        var fixture = Fixture();
        using var root = fixture.Root;
        using var successor = root.CreateSuccessor(fixture.Next, Options, fixture.Boundary);
        var reused = successor.Advance(new SearchSliceBudget(TimeSpan.FromTicks(1), 1, 1, 1));
        using var fresh = new PersistentTSpinSearchSession(fixture.Next, Options);
        var uncached = fresh.Advance(new SearchSliceBudget(TimeSpan.FromTicks(1), 1, 1, 1));
        var newMisses = reused.Metrics.ReachabilityMisses - fixture.Snapshot.Metrics.ReachabilityMisses;
        Require(newMisses < uncached.Metrics.ReachabilityMisses,
            "Exact same-board reuse did not reduce fresh BFS enumerations.");
        Require(reused.Result.TopCandidates.Select(move => (move.Key, move.Rank))
            .SequenceEqual(uncached.Result.TopCandidates.Select(move => (move.Key, move.Rank))),
            "Cached proof changed immediate candidates.");
    }

    private static PersistentSearchSnapshot Complete(PersistentTSpinSearchSession session)
    {
        var result = session.Advance(new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 10_000, 1000, 1000));
        for (var i = 0; session.CanContinue && i < 2_000; i++)
            result = session.Advance(new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 10_000, 1000, 1000));
        Require(!session.CanContinue, "Small reroot scope failed to stop.");
        return result;
    }

    private static void Require(bool value, string reason)
    {
        if (!value) throw new InvalidOperationException(reason);
    }
}
