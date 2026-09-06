using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class ParkingIntegrationTests
{
    public static void Register(Action<string, Action> run)
    {
        run("parking bindings remove only a multiset and preserve the actual ordered plan", Bindings);
        run("persistent exact one parking adds fully verified routes beyond strict scope", OneParking);
        run("exact parked first lock reroots onto a freshly verified T continuation", ParkingReroot);
        run("two parking policy cannot claim exhaustive coverage", HeuristicCoverage);
        run("review parking defaults retain strict live preview", Profiles);
        run("relevance option reaches structural DFS shared cursors MITM and full keys", StructuralRelevanceOption);
        run("two parking persistent lane publishes only reverified provisional candidates", TwoParking);
        run("relevance false changes real persistent and legacy ordered search results", RelevanceEndToEnd);
    }

    internal static GoalDirectedSearchRequest Request(SearchBoard? board = null, PieceFlowInput? flow = null,
        int maximum = 2, bool requireRelevance = true) => new(board ?? SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z...")),
        flow ?? new PieceFlowInput(CellKind.O, [CellKind.T, CellKind.I, CellKind.S, CellKind.Z], holdAvailable: false),
        MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
        new TSpinSearchOptions(MaxTotalPieces: maximum, RequireConstructionRelevance: requireRelevance),
        structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 50_000));

    private static PersistentSearchOptions Options(ConstructionPolicy policy) =>
        PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
        {
            ConstructionPolicy = policy, CumulativeCpuLimit = TimeSpan.FromMinutes(2),
            CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000,
            MaxEstimatedResidentBytes = 512L * 1024 * 1024,
        };

    private static PersistentSearchSnapshot Complete(PersistentTSpinSearchSession session)
    {
        var snapshot = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
        for (var index = 0; session.CanContinue && index < 2_000; index++)
            snapshot = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
        Require(!session.CanContinue, "Small parking fixture did not terminate.");
        return snapshot;
    }

    private static void Bindings()
    {
        var full = new PieceFlowPlan([
            new(0, CellKind.I, PieceFlowHoldAction.None),
            new(1, CellKind.O, PieceFlowHoldAction.SwapKnownPiece),
            new(2, CellKind.I, PieceFlowHoldAction.None),
            new(3, CellKind.T, PieceFlowHoldAction.None)], 3);
        var parking = PieceMultiset.From([CellKind.I]);
        var compressed = GoalPlanBinding.CreateStructuralPlan(full, parking);
        Require(compressed.Turns.Select(turn => turn.Piece).SequenceEqual([CellKind.O, CellKind.I, CellKind.T]),
            "Structural multiset was not reduced by exactly one I.");
        Require(full.Turns[1].UsesHold && full.TotalPieceCount == 4, "Actual HOLD evidence was rewritten.");
        Require(PieceMultiset.FromPlan(full).Subsets(2).Select(set => set.Packed).Distinct().Count() == 2,
            "Repeated piece subsets were missing or duplicated.");
        var threw = false;
        try { _ = PieceMultiset.FromPlan(full).Without(PieceMultiset.From([CellKind.Z])); }
        catch (ArgumentException) { threw = true; }
        Require(threw, "A nonexistent NEXT piece was invented for parking.");
    }

    private static void OneParking()
    {
        var request = StructuralParkingRequest();
        using var strict = new PersistentTSpinSearchSession(request, Options(ConstructionPolicy.StrictRelevant));
        var old = Complete(strict);
        var oldKeys = strict.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path.GameplayPathKey).ToHashSet();
        using var parking = new PersistentTSpinSearchSession(request, Options(ConstructionPolicy.ExactOneParking));
        var result = Complete(parking);
        Require(old.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope &&
            result.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope, "Exact small scope was not exhausted.");
        Require(parking.CandidatePool.Paths.Any(path => !oldKeys.Contains(path.GameplayPathKey) &&
            path.Construction.Steps.Count(step => step.IsParking) == 1 &&
            path.VerificationStatus == CandidateVerificationStatus.FullyVerified &&
            path.Provenance.GeneratorKind == CandidateGeneratorKind.ExactOneParking),
            "One parking did not add an exact route beyond strict relevance.");
        Require(oldKeys.IsSubsetOf(parking.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path.GameplayPathKey)),
            "Adding parking removed a strict verified route from the actual explored scope.");
        Require(result.Metrics.Parking.AcceptedParkingLocks > 0 && result.Metrics.Parking.ExactVerifierCalls > 0 &&
            result.Metrics.Parking.BeamPrunes == 0 && !result.Metrics.Parking.IsProvisional,
            "Exact parking was beam-pruned or omitted from metrics.");
        Require(result.Metrics.StructuralStates >= result.Metrics.Parking.VisitedStates,
            "Parking expansions escaped the cumulative state allowance.");
    }

    private static void ParkingReroot()
    {
        var request = StructuralParkingRequest();
        var options = Options(ConstructionPolicy.ExactOneParking);
        using var root = new PersistentTSpinSearchSession(request, options);
        _ = Complete(root);
        var path = root.CandidatePool.Paths.FirstOrDefault(path => path.Construction.Steps[0].IsParking)
            ?? throw new InvalidOperationException("No exact parked first move to reroot.");
        var first = path.Construction.Steps[0];
        var mask = SearchBitboard.Empty;
        foreach (var cell in first.Pose.Cells) mask = mask.WithCell(cell.X, cell.Y);
        var board = new SearchBoard(request.InitialBoard.Occupancy | mask);
        var next = Request(board, new PieceFlowInput(CellKind.Z, [CellKind.T, CellKind.I, CellKind.S, CellKind.Z]), maximum: 3);
        var boundary = new AuthoritativeSearchLock(request.InitialBoard, board, CellKind.O, mask,
            PieceFlowHoldAction.None, first.Pose, 7, 20, 21, 5, 300);
        using var successor = root.CreateSuccessor(next, options, boundary);
        var result = successor.Advance(new(TimeSpan.FromSeconds(10), 1, 1000, 1000));
        Require(result.Metrics.Reuse.Status == SearchRerootStatus.ExactChild &&
            result.Metrics.Reuse.ReusedTerminalSuffixes > 0, "Parked authoritative child did not revalidate its suffix.");
        Require(successor.CandidatePool.Paths.Any(candidate => candidate.Construction.ActualTotalPieceCount == 2 &&
            candidate.Construction.Steps.All(step => !step.IsParking)), "Consumed parking metadata leaked into the next turn.");
    }

    private static void HeuristicCoverage()
    {
        var request = Request(flow: new PieceFlowInput(CellKind.T, []), maximum: 1);
        using var session = new PersistentTSpinSearchSession(request, Options(ConstructionPolicy.HeuristicTwoParking));
        var result = Complete(session);
        Require(result.Result.CoverageStatus is not (SearchCoverageStatus.CompleteInScope or
            SearchCoverageStatus.CertifiedBest or SearchCoverageStatus.CertifiedTopK), "Heuristic scope claimed a proof.");
    }

    private static void Profiles()
    {
        Require(PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview).ConstructionPolicy ==
            ConstructionPolicy.StrictRelevant, "Live scope changed implicitly.");
        foreach (var profile in new[] { SearchExecutionProfile.ReviewBalanced, SearchExecutionProfile.ReviewDeep })
            Require(PersistentSearchOptions.ForProfile(profile).ConstructionPolicy == ConstructionPolicy.ExactOneParking,
                "Review profile did not opt into exact one parking.");
    }

    private static void StructuralRelevanceOption()
    {
        var fixture = Phase5Tests.CreateParkedFixture();
        var expected = new StructuralConstruction(fixture.Placements, fixture.Board).StableKey;
        var budget = new SearchBudget(2_000_000, 100_000, 100_000);
        var solver = new StructuralExactSolver();
        var strict = solver.Solve(new(fixture.Board, fixture.Goal, budget));
        var relaxedRequest = new StructuralSearchRequest(fixture.Board, fixture.Goal, budget)
            { RequireConstructionRelevance = false };
        var relaxed = solver.Solve(relaxedRequest);
        Require(strict.IsComplete && relaxed.IsComplete && !strict.Constructions.Any(item => item.StableKey == expected) &&
            relaxed.Constructions.Any(item => item.StableKey == expected), "Structural relevance option remained dead.");
        var keys = relaxed.Constructions.Select(item => item.StableKey).ToHashSet();
        foreach (var cursor in new IStructuralSearchCursor[] {
            solver.CreateCursor(relaxedRequest), new MeetInTheMiddleStructuralSolver().CreateCursor(relaxedRequest),
            new GoalFamilySearchCursor(fixture.Board, [new(fixture.Goal.Geometry, [fixture.Goal.PieceFlowPlan])],
                budget, requireConstructionRelevance: false) })
        {
            var actual = new HashSet<string>();
            for (var index = 0; !cursor.IsComplete && index < 20_000; index++)
                actual.UnionWith(cursor.Advance(new(TimeSpan.FromSeconds(1), 17, 5, 5)).Constructions.Select(item => item.StableKey));
            Require(cursor.IsComplete && keys.SetEquals(actual), "Relaxed DFS/family/MITM scope diverged.");
        }
        Require(StructuralProblemKey.Create(fixture.Board, fixture.Goal.Geometry) !=
            StructuralProblemKey.Create(fixture.Board, fixture.Goal.Geometry, requireConstructionRelevance: false),
            "Structural keys mixed relevance policies.");
        Require(relaxed.Constructions.All(item => !item.SetupBoard.HasFullRows &&
            item.SetupBoard.Occupancy.ContainsAll(fixture.Goal.RequiredOccupied)), "Relevance disabled a safety condition.");
    }

    private static void TwoParking()
    {
        var request = Request(flow: new PieceFlowInput(CellKind.O,
            [CellKind.O, CellKind.T, CellKind.I, CellKind.S, CellKind.Z], holdAvailable: false), maximum: 3);
        using var session = new PersistentTSpinSearchSession(request, Options(ConstructionPolicy.HeuristicTwoParking) with
            { ParkingOptions = new(BeamWidth: 12, PerFirstMoveBeamQuota: 2, DeterministicSeed: 41) });
        PersistentSearchSnapshot? snapshot = null;
        for (var index = 0; session.CanContinue && index < 500 &&
            !session.VerifiedPlans.Root.TerminalSuffixes.Any(suffix => suffix.Path.Provenance.IsHeuristic); index++)
            snapshot = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
        Require(snapshot is not null && snapshot.Metrics.Parking.IsProvisional &&
            snapshot.Metrics.Generators.Any(generator => generator.GeneratorKind == CandidateGeneratorKind.HeuristicTwoParking &&
                generator.OrderedCalls > 0), "The two-parking lane was never actually verified.");
        Require(session.VerifiedPlans.Root.TerminalSuffixes.Any(suffix =>
            suffix.Path.Provenance.GeneratorKind == CandidateGeneratorKind.HeuristicTwoParking &&
            suffix.Path.Construction.Steps.Count(step => step.IsParking) == 2 &&
            suffix.Path.VerificationStatus == CandidateVerificationStatus.FullyVerified),
            "Two-parking integration produced no exact two-park continuation.");
        Require(snapshot!.Result.CoverageStatus is not (SearchCoverageStatus.CompleteInScope or
            SearchCoverageStatus.CertifiedBest or SearchCoverageStatus.CertifiedTopK), "Two-parking publication implied a proof.");
    }

    private static void RelevanceEndToEnd()
    {
        using var strict = new PersistentTSpinSearchSession(StructuralParkingRequest(), Options(ConstructionPolicy.StrictRelevant));
        _ = Complete(strict);
        var before = strict.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path.GameplayPathKey).ToHashSet();
        var request = StructuralParkingRequest(requireRelevance: false);
        using var relaxed = new PersistentTSpinSearchSession(request, Options(ConstructionPolicy.StrictRelevant));
        var result = Complete(relaxed);
        var after = relaxed.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path.GameplayPathKey).ToHashSet();
        Require(result.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope && before.IsProperSubsetOf(after),
            "Relevance false did not reach real persistent candidate generation and ordered proof.");
        var extraFirstMoves = relaxed.VerifiedPlans.Root.TerminalSuffixes.Where(suffix => !before.Contains(suffix.Path.GameplayPathKey))
            .Select(suffix => suffix.Path.FirstMove).ToHashSet();
        var legacyRequest = new GoalDirectedSearchRequest(request.InitialBoard, request.PieceFlow, request.MovementRules,
            request.SpinRules, request.SearchOptions, structuralBudget: request.StructuralBudget,
            objective: SearchObjective.ExhaustiveInScope);
        var legacy = new GoalDirectedTSpinSearch().Search(legacyRequest);
        Require(legacy.CoverageStatus == SearchCoverageStatus.CompleteInScope &&
            legacy.AllFirstMoves.Any(move => extraFirstMoves.Contains(move.Key)),
            "Relevance false was not wired to the legacy exact facade.");
    }

    // N2 is now full legal scope under every profile. Keep the original parking /
    // relevance policy differential on N3: unrelated O, necessary Z roof, terminal T.
    private static GoalDirectedSearchRequest StructuralParkingRequest(bool requireRelevance = true) => Request(
        AnytimeBenchmarkCorpus.Create().Single(item => item.Id == "rare-tsd").Board,
        new PieceFlowInput(CellKind.O, [CellKind.Z, CellKind.T, CellKind.I, CellKind.S, CellKind.Z], holdAvailable: false),
        maximum: 3, requireRelevance: requireRelevance);

    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
