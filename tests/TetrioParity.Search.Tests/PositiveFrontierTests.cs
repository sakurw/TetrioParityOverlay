using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class PositiveFrontierTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("positive DAG unifies exact endpoint state while retaining different ordered witnesses", CanonicalWitnesses);
        run("positive DAG shares equal-piece past HOLD histories without losing either witness", SameKindHoldWitnesses);
        run("imported positive frontier cancellation and one-state slices preserve full exact proofs", ImportedCancellation);
        run("unfinished Core prefix reroot resumes known future work and proves a new-root terminal", ResumeUnverifiedPrefix);
        run("positive DAG FIFO zero and one capacity never become negative pruning", EvictionAndNoPruning);
        run("positive frontier refuses foreign flow rules garbage and ambiguous HOLD but accepts exact pose aliases", BoundaryRejections);
        run("positive frontier records unknown HOLD when HOLD is unavailable", UnknownUnavailableHoldRecords);
        run("session reroot imports positive work before any original terminal proof exists", SessionIntegration);
        run("beam discovery feeds bounded positive DAG receipts and exposes both graph diagnostics", RealBeamRecords);
    }

    private static readonly BeamStackOptions Beam = new(1, 3_000_000, 128L * 1024 * 1024);
    private static void SameKindHoldWitnesses()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s3f/strict");
        var request = BeamStackTests.Request(fixture.Seed, new(CellKind.I, fixture.Request.PieceFlow.NextQueue,
            HoldKnowledge.KnownPiece, CellKind.I, true));
        var normal = fixture with { Request = request };
        var swapPlan = new PieceFlowPlan(fixture.Plan.Turns.Select((turn, index) =>
            turn with { HoldAction = index == 0 ? PieceFlowHoldAction.SwapKnownPiece : turn.HoldAction }), fixture.Plan.TerminalTurnIndex);
        var swap = normal with { Plan = swapPlan, Goal = new(fixture.Goal.Core, fixture.Goal.Envelope, swapPlan,
            fixture.Goal.MinLineFillPieces, fixture.Goal.LowerBandAxisColumn) };
        var wanted = fixture.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray();
        var first = Capture(normal, wanted); var second = Capture(swap, wanted);
        using var dag = new PositiveFrontierDag(request, ConstructionPolicy.StrictRelevant, 8);
        dag.Record(first); dag.Record(second);
        Require(dag.Metrics is { CanonicalNodes: 1, RetainedWitnesses: 2, TranspositionHits: 1 },
            "Consumed equal-kind HOLD history polluted canonical future state or erased a witness.");
        foreach (var receipt in new[] { first, second })
        {
            var (next, boundary) = Successor(request, receipt);
            var match = dag.TryMatch(boundary, next, ConstructionPolicy.StrictRelevant);
            Require(match?.Seeds.Count == 1, "An explicit HOLD boundary did not select its own incoming witness.");
        }
    }

    private static void ImportedCancellation()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s38/strict");
        var prefix = Capture(fixture, fixture.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray());
        using var dag = new PositiveFrontierDag(fixture.Request, ConstructionPolicy.StrictRelevant, 8);
        dag.Record(prefix);
        var (next, boundary) = Successor(fixture.Request, prefix);
        var seeds = dag.TryMatch(boundary, next, ConstructionPolicy.StrictRelevant)!.Seeds;
        BeamStackCandidateWork Work() => new(next, new([], PieceFlowAnalysisStatus.Complete),
            new SearchReachabilityCache(16L * 1024 * 1024), Beam, positiveSeeds: seeds);
        using var interrupted = Work(); using var reference = Work();
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        var before = interrupted.Metrics;
        Throws<OperationCanceledException>(() => interrupted.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1),
            new CandidatePool(), new HashSet<string>(), _ => { }, cancelled.Token));
        Require(interrupted.Metrics.States == before.States && !interrupted.IsExhausted,
            "Cancellation consumed an imported positive frontier before work committed.");
        var small = Drain(interrupted, 1); var large = Drain(reference);
        Require(small.Paths.Count > 0 && small.Paths.Select(path => path.GameplayPathKey).Order().SequenceEqual(
                large.Paths.Select(path => path.GameplayPathKey).Order()) && small.Metrics.States == large.Metrics.States &&
            small.Metrics.ImportedExactVerifiedCandidates == large.Metrics.ImportedExactVerifiedCandidates &&
            small.Metrics.ImportedOrderedCalls == large.Metrics.ImportedOrderedCalls,
            "One-state positive resumption changed exact outcomes or committed work counters.");
        TwoPieceExactOracle.VerifyAll(next, small.Paths, 3);
    }
    private static void CanonicalWitnesses()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s3f/strict");
        var forward = Capture(fixture, [fixture.Seed.Placements[0].Mask, fixture.Seed.Placements[1].Mask]);
        var reverse = Capture(fixture, [fixture.Seed.Placements[1].Mask, fixture.Seed.Placements[0].Mask]);
        using var dag = new PositiveFrontierDag(fixture.Request, ConstructionPolicy.StrictRelevant, 8);
        dag.Record(forward); dag.Record(reverse); dag.Record(forward);
        Require(dag.Metrics is { CanonicalNodes: 1, RetainedWitnesses: 2, TranspositionHits: 1, DuplicateWitnesses: 1, Admissions: 2 },
            $"Exact endpoint sharing erased ordered witnesses or duplicated their canonical state: {dag.Metrics}.");
        var (next, boundary) = Successor(fixture.Request, forward);
        var matched = dag.TryMatch(boundary, next, ConstructionPolicy.StrictRelevant);
        Require(matched is { Kind: SearchRootMatchKind.ExactChild } && matched.Seeds.Count == 1 &&
            matched.Seeds[0].Placements.Count == 1 && matched.Seeds[0].Placements[0].Mask == forward.Placements[1].Mask &&
            matched.Seeds[0].Flow.Current == CellKind.I && matched.Seeds[0].Flow.NextIndex == 1,
            "The authoritative first move did not select its correct remaining ordered witness.");
        var detached = matched!.Seeds[0];
        dag.Dispose();
        Require(detached.Board == forward.Board && detached.Placements is ICollection<PlacedPieceTemplate> { IsReadOnly: true },
            "Disposing the old index invalidated the successor's detached positive data.");
    }

    private static void ResumeUnverifiedPrefix()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s38/strict");
        var prefix = Capture(fixture, fixture.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray());
        using var dag = new PositiveFrontierDag(fixture.Request, ConstructionPolicy.StrictRelevant, 8);
        dag.Record(prefix);
        var (next, boundary) = Successor(fixture.Request, prefix);
        var match = dag.TryMatch(boundary, next, ConstructionPolicy.StrictRelevant)!;
        var result = RunImported(next, match.Seeds);
        Require(result.Paths.Count > 0 && result.Metrics.ImportedFrontiers == 1 && result.Metrics.ImportedPrefixLocks == 1 &&
            result.Metrics.ImportedOrderedCalls > 0 && result.Metrics.ImportedVerifiedPaths > 0 && result.Metrics.IsProvisional,
            $"A legal unfinished prefix was not resumed and re-proved: {result.Metrics}.");
        Require(result.Paths.All(path => path.Construction.ActualTotalPieceCount == 3 &&
            path.FirstMove.Piece == fixture.Plan.Turns[1].Piece && path.Construction.Steps[0].TurnIndex == 0),
            "The consumed first lock leaked into the new-root plan or first move.");
        TwoPieceExactOracle.VerifyAll(next, result.Paths, 3);
        // A different root cannot replay even a formerly valid positive seed.
        var changed = new GoalDirectedSearchRequest(next.InitialBoard.WithCell(9, 39), next.PieceFlow,
            next.MovementRules, next.SpinRules, next.SearchOptions);
        Throws<ArgumentException>(() => RunImported(changed, match.Seeds));
    }

    private static void EvictionAndNoPruning()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s3c/strict");
        var paths = new List<string[]>();
        foreach (var capacity in new[] { 0, 1, 16 })
        {
            using var dag = new PositiveFrontierDag(fixture.Request, ConstructionPolicy.StrictRelevant, capacity);
            using var work = new BeamStackCandidateWork(fixture.Request, new([fixture.Plan], PieceFlowAnalysisStatus.Complete),
                new SearchReachabilityCache(16L * 1024 * 1024), Beam,
                (_, clear) => clear == 2 ? [fixture.Goal] : [], dag.Record);
            var result = Drain(work);
            Require(result.Paths.Count > 0 && result.Metrics.Status == "FiniteAuxiliaryWorkExhausted" &&
                dag.Metrics.RetainedWitnesses <= capacity && dag.Metrics.CanonicalNodes <= capacity,
                "Positive table eviction changed finite scope exhaustion or exceeded its capacity.");
            if (capacity == 0) Require(dag.Metrics.Admissions == 0, "Disabled positive retention admitted a witness.");
            else Require(dag.Metrics.Evictions > 0, "The bounded positive table never exercised FIFO eviction.");
            paths.Add(result.Paths.Select(path => path.GameplayPathKey).Order().ToArray());
        }
        Require(paths[0].SequenceEqual(paths[1]) && paths[0].SequenceEqual(paths[2]),
            "A forgotten positive frontier became a permanent no-good.");
    }

    private static void BoundaryRejections()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s38/strict");
        var prefix = Capture(fixture, fixture.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray());
        using var dag = new PositiveFrontierDag(fixture.Request, ConstructionPolicy.StrictRelevant, 8);
        dag.Record(prefix);
        var (next, boundary) = Successor(fixture.Request, prefix);
        foreach (var rejected in new[] { boundary with { IsAuthoritative = false }, boundary with { GarbageRowsAdded = 1 },
            boundary with { ClearedRowCount = 1 }, boundary with { PlacementCount = 2 }, boundary with { HiddenCellsKnown = false },
            boundary with { Confidence = .69 }, boundary with { BeforeBoard = boundary.BeforeBoard.WithCell(9, 39) },
            boundary with { HoldAction = PieceFlowHoldAction.StoreCurrentAndTakeNext } })
            Require(dag.TryMatch(rejected, next, ConstructionPolicy.StrictRelevant) is null, "An unsafe positive lineage was accepted.");
        var rejectedBefore = dag.Metrics.RejectedRecords;
        dag.Record(prefix with { Context = SearchSessionKey.Create(next) });
        Require(dag.Metrics.RejectedRecords == rejectedBefore + 1 && dag.Metrics.RetainedWitnesses == 1,
            "A Core receipt from a different exact source context entered the DAG.");
        var unknown = new GoalDirectedSearchRequest(next.InitialBoard,
            new(next.PieceFlow.CurrentPiece, next.PieceFlow.NextQueue, HoldKnowledge.Unknown), next.MovementRules, next.SpinRules, next.SearchOptions);
        Require(dag.TryMatch(boundary, unknown, ConstructionPolicy.StrictRelevant) is null, "Unknown HOLD reused positive work.");
        var movement = new MovementRuleProfile(next.MovementRules.Id, next.MovementRules.KickProvider, false, true);
        var different = new GoalDirectedSearchRequest(next.InitialBoard, next.PieceFlow, movement, next.SpinRules, next.SearchOptions);
        Require(dag.TryMatch(boundary, different, ConstructionPolicy.StrictRelevant) is null, "A changed movement profile reused positive work.");
        Require(dag.TryMatch(boundary, next, ConstructionPolicy.ExactOneParking) is null, "A changed declared policy reused a positive frontier.");

        var iFixture = BeamStackTests.Fixture("tsd-seven/d00/s3f/strict");
        var iPrefix = Capture(iFixture, iFixture.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray());
        using var iDag = new PositiveFrontierDag(iFixture.Request, ConstructionPolicy.StrictRelevant, 8);
        iDag.Record(iPrefix);
        var (iNext, iBoundary) = Successor(iFixture.Request, iPrefix);
        var alias = TetrominoGeometry.CreatePose(CellKind.I, RotationState.Left, -1, 0);
        var aliasMask = alias.Cells.Aggregate(SearchBitboard.Empty, (mask, cell) => mask.WithCell(cell.X, cell.Y));
        Require(aliasMask == iBoundary.PlacedCells && iDag.TryMatch(iBoundary with { Pose = alias }, iNext,
            ConstructionPolicy.StrictRelevant) is { Kind: SearchRootMatchKind.ExactTransposition },
            "An exact Core occupancy/flow state could not resume through an authoritative pose alias.");
    }

    private static void UnknownUnavailableHoldRecords()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s38/strict");
        var request = BeamStackTests.Request(fixture.Seed, new(
            fixture.Request.PieceFlow.CurrentPiece,
            fixture.Request.PieceFlow.NextQueue,
            HoldKnowledge.Unknown,
            heldPiece: null,
            holdAvailable: false));
        var unknownUnavailable = fixture with { Request = request };
        var prefix = Capture(unknownUnavailable,
            unknownUnavailable.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray());
        using var dag = new PositiveFrontierDag(request, ConstructionPolicy.StrictRelevant, 8);

        dag.Record(prefix);

        Require(dag.Metrics is { Admissions: 1, RetainedWitnesses: 1, RejectedRecords: 0 },
            $"Unknown HOLD was rejected even though HOLD was unavailable: {dag.Metrics}.");
    }

    private static void SessionIntegration()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s38/strict");
        var prefix = Capture(fixture, fixture.Seed.Placements.Take(2).Select(piece => piece.Mask).ToArray());
        var options = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        { EnableBeamStack = true, BeamOptions = Beam, PositiveFrontierCapacity = 8, ConstructionPolicy = ConstructionPolicy.StrictRelevant,
            CumulativeCpuLimit = TimeSpan.FromSeconds(30), CumulativeStateLimit = 3_000_000, CumulativeOrderedLimit = 100_000 };
        using var root = new PersistentTSpinSearchSession(fixture.Request, options);
        root.PositiveFrontiers.Record(prefix);
        Require(root.VerifiedPlans.PathCount == 0 && root.CandidatePool.Count == 0, "The fixture already had a verified terminal.");
        var (next, boundary) = Successor(fixture.Request, prefix);
        using var child = root.CreateSuccessor(next, options, boundary);
        // Parent disposal cannot destroy the transferred immutable prefix.
        root.Dispose();
        PersistentSearchSnapshot? snapshot = null;
        for (var slice = 0; slice < 1000 && child.CanContinue; slice++)
        {
            snapshot = child.Advance(new(TimeSpan.FromSeconds(1), 64, 4, 4));
            if (snapshot.Metrics.Reuse.FrontierExactVerifiedCandidates > 0) break;
        }
        Require(snapshot is not null && snapshot.Metrics.Reuse is { Status: SearchRerootStatus.ExactChild,
            ReusedPositiveFrontiers: 1, ReusedPrefixLocks: 1, ReusedTerminalSuffixes: 0 } &&
            snapshot.Metrics.Reuse.FrontierOrderedVerifications > 0 && snapshot.Metrics.Reuse.FrontierExactVerifiedCandidates > 0,
            $"The session lost a positive-only reroot or confused it with a terminal proof: {snapshot?.Metrics.Reuse}.");
        var paths = child.CandidatePool.Paths.Where(path => path.Construction.ActualTotalPieceCount == 3).ToArray();
        Require(paths.Length > 0, "Reused positive work was never published after exact verification.");
        TwoPieceExactOracle.VerifyAll(next, paths, 3);
    }

    private static void RealBeamRecords()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s3c/strict");
        using var dag = new PositiveFrontierDag(fixture.Request, ConstructionPolicy.StrictRelevant, 16);
        using var work = new BeamStackCandidateWork(fixture.Request, new([fixture.Plan], PieceFlowAnalysisStatus.Complete),
            new SearchReachabilityCache(16L * 1024 * 1024), Beam,
            (_, clear) => clear == 2 ? [fixture.Goal] : [], dag.Record);
        var result = Drain(work);
        Require(dag.Metrics.Admissions > 16 && dag.Metrics.Evictions > 0 && dag.Metrics.RejectedRecords == 0 &&
            result.Paths.Count > 0, "Real ordered beam nodes were not recorded as bounded positive work.");
        TwoPieceExactOracle.VerifyAll(fixture.Request, result.Paths, 5);
    }

    private static CorePrefixFrontier Capture(BeamStackTests.FixtureData fixture, IReadOnlyList<SearchBitboard> wanted)
    {
        using var cursor = new OrderedPrefixCursor(fixture.Request, fixture.Plan, wanted.Count, new SearchReachabilityCache(16L * 1024 * 1024));
        for (var step = 0; step < 100_000 && !cursor.IsComplete; step++)
            if (cursor.Step(CancellationToken.None) is { } witness && witness.Placements.Select(piece => piece.Mask).SequenceEqual(wanted))
                return new(fixture.Goal, witness.Board, witness.Flow, witness.Placements,
                    fixture.Goal.Core.FinalRotationAlternatives!.SurvivingBits(witness.Board.Occupancy,
                        fixture.Goal.Core.FinalRotationAlternatives.AllBits, finalBoard: false), SearchSessionKey.Create(fixture.Request));
        throw new InvalidOperationException("The independent Core prefix cursor did not find the known ordered witness.");
    }
    private static (GoalDirectedSearchRequest Next, AuthoritativeSearchLock Boundary) Successor(GoalDirectedSearchRequest request, CorePrefixFrontier prefix)
    {
        var first = prefix.Placements[0];
        var flow = new PieceFlowState(request.PieceFlow.CurrentPiece!.Value, 0, request.PieceFlow.HeldPiece,
            request.PieceFlow.HoldKnowledge, request.PieceFlow.HoldAvailable, 0);
        var action = PieceFlowTransitions.Expand(flow, request.PieceFlow.NextQueue).Actions.Single(item =>
            item.Piece == first.Piece && item.HoldAction == prefix.Goal.PieceFlowPlan.Turns[0].HoldAction);
        Require(PieceFlowTransitions.TryAdvanceAfterLock(flow, action, request.PieceFlow.NextQueue, out var after), "Known first flow did not advance.");
        var board = new SearchBoard(request.InitialBoard.Occupancy | first.Mask);
        var next = new GoalDirectedSearchRequest(board, new(after.Current, request.PieceFlow.NextQueue.Skip(after.NextIndex),
            after.HoldKnowledge, after.HeldPiece, after.HoldAvailable), request.MovementRules, request.SpinRules, request.SearchOptions);
        var pose = TetrominoGeometry.CreatePose(first.Piece, first.Rotation, first.OriginX, first.OriginY);
        return (next, new(request.InitialBoard, board, first.Piece, first.Mask, action.HoldAction, pose, 1, 1, 2, 1, 123));
    }
    private static Result RunImported(GoalDirectedSearchRequest request, IReadOnlyList<PositiveFrontierSeed> seeds)
    {
        using var work = new BeamStackCandidateWork(request, new([], PieceFlowAnalysisStatus.Complete),
            new SearchReachabilityCache(16L * 1024 * 1024), Beam, positiveSeeds: seeds);
        return Drain(work);
    }
    private static Result Drain(BeamStackCandidateWork work, long quantum = 1024)
    {
        var pool = new CandidatePool(); var seen = new HashSet<string>(); var paths = new List<RankedTerminalPath>();
        for (var slice = 0; slice < 100_000 && !work.IsExhausted; slice++)
            work.Advance(new(TimeSpan.FromSeconds(1), quantum, 100, 100), pool, seen, paths.Add, CancellationToken.None);
        Require(work.IsExhausted, "Finite positive-frontier fixture did not reach its terminal condition.");
        return new(paths, work.Metrics);
    }
    private sealed record Result(IReadOnlyList<RankedTerminalPath> Paths, BeamStackMetrics Metrics);
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
