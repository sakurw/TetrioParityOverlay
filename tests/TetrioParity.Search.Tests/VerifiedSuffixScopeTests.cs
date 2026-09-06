using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;

internal static class VerifiedSuffixScopeTests
{
    internal static void Register(Action<string, Action> run) =>
        run("full-scope two-piece terminal suffix reroot does not impose the old fixed-well discovery restriction", RareTstSuffix);

    private static void RareTstSuffix()
    {
        var scenario = AnytimeBenchmarkCorpus.Create().Single(item => item.Id == "rare-tst");
        var request = SearchRerootTests.Request(scenario.Board, scenario.Flow, maximum: 2);
        var layer = new TwoPieceExactLayer(request, new SearchReachabilityCache(16L * 1024 * 1024));
        var paths = new List<RankedTerminalPath>();
        for (var slice = 0; slice < 1000 && !layer.IsComplete; slice++)
            layer.Advance(new(TimeSpan.FromSeconds(1), 2_000_000, 10000, 10000), paths.Add, CancellationToken.None);
        Require(layer.IsComplete, "The full two-piece fixture did not finish.");
        var path = paths.FirstOrDefault(candidate => candidate.Construction.Steps[0].HoldAction == PieceFlowHoldAction.None &&
            !new FixedWellLowerBandValidator().Validate(candidate.Construction.BeforeTerminalBoard,
                candidate.Construction.Simulation.ClearedRows[0]).IsValid)
            ?? throw new InvalidOperationException("No independently reachable terminal outside the old well discovery envelope.");
        TwoPieceExactOracle.VerifyAll(request, [path]);
        var options = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        { CumulativeCpuLimit = TimeSpan.FromSeconds(30), CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000 };
        using var root = new PersistentTSpinSearchSession(request, options);
        root.VerifiedPlans.Add(path);
        var first = path.Construction.Steps[0];
        var board = path.Construction.BeforeTerminalBoard;
        var next = SearchRerootTests.Request(board, new(request.PieceFlow.NextQueue[0], request.PieceFlow.NextQueue.Skip(1),
            request.PieceFlow.HoldKnowledge, request.PieceFlow.HeldPiece, holdAvailable: true), maximum: 2);
        var boundary = new AuthoritativeSearchLock(request.InitialBoard, board, first.Pose.Piece,
            TwoPieceExactOracle.Mask(first.Pose), first.HoldAction, first.Pose, 1, 1, 2, 1, 100);
        using var successor = root.CreateSuccessor(next, options, boundary);
        PersistentSearchSnapshot? snapshot = null;
        for (var slice = 0; slice < 1000 && successor.CanContinue; slice++)
        {
            snapshot = successor.Advance(new(TimeSpan.FromSeconds(1), 64, 4, 4));
            if (snapshot.Metrics.Reuse.SuffixOrderedVerifications > 0) break;
        }
        Require(snapshot is not null && snapshot.Metrics.Reuse.ReusedTerminalSuffixes > 0 &&
            snapshot.Metrics.Reuse.Status == SearchRerootStatus.ExactChild,
            $"The legal suffix was still filtered by a root discovery rule: {snapshot?.Metrics.Reuse}.");
        var suffixes = successor.CandidatePool.Paths.Where(candidate => candidate.Construction.ActualTotalPieceCount == 1 &&
            candidate.Construction.TerminalPose.Rotation == path.Construction.TerminalPose.Rotation &&
            candidate.Construction.TerminalPose.OriginX == path.Construction.TerminalPose.OriginX &&
            candidate.Construction.TerminalPose.OriginY == path.Construction.TerminalPose.OriginY).ToArray();
        Require(suffixes.Length > 0 && suffixes.All(candidate => candidate.Construction.ActualClearCount == path.Construction.ActualClearCount),
            "The new-root proof changed the exact terminal geometry/clear count.");
        TwoPieceExactOracle.VerifyAll(next, suffixes, 1);
        Console.WriteLine($"INFO unrestricted suffix: clear={path.Construction.ActualClearCount}, first={first.Pose.Rotation}/{first.Pose.OriginX}/{first.Pose.OriginY}, " +
            $"terminal={path.Construction.TerminalPose.Rotation}/{path.Construction.TerminalPose.OriginX}/{path.Construction.TerminalPose.OriginY}, " +
            $"reused={snapshot!.Metrics.Reuse.ReusedTerminalSuffixes}");
    }
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
}
