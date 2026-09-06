using System.Globalization;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;

internal static class ProductionPatternGeneratorTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("production compiler reproducibly proves deep TSD/TST and retains exact source receipts", Reproducible);
        run("production compiler preserves input order and rejects unreachable source permutations", SourceOrder);
        run("production work limits and two-parking grammar never counterfeit completeness", Limits);
        run("production input digest covers masks poses order rows and parking", InputIdentity);
        run("production snapshots caller-owned options before enumerating input seeds", OptionSnapshot);
        run("production deep templates rebind actual runtime flow and cannot bypass spawn obstruction", Runtime);
        run("kick-dependent seven-piece TST survives structural relevance and retains its single witness", KickDependency);
    }

    private static readonly string[] DeepIds = ["tsd-six/d00/s1e/strict", "tsd-six/d00/s1f/strict",
        "tsd-seven/d00/s3f/strict", "tst-seven/d00/s3f/strict"];
    private static PatternConstructionSeed[] Seeds() => ProductionPatternCorpus.Create().Where(seed => DeepIds.Contains(seed.Id)).ToArray();
    private static OfflinePatternGenerationOptions Options => ProductionPatternDatabase.DefaultOptions();
    private static OfflinePatternGenerationResult Compile(IEnumerable<PatternConstructionSeed> seeds,
        OfflinePatternGenerationOptions? options = null, CancellationToken token = default) =>
        new OfflinePatternGenerator().GenerateConstructions(seeds, options ?? Options,
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, token);

    private static void Reproducible()
    {
        var seeds = Seeds();
        var first = Compile(seeds);
        var second = Compile(seeds.Reverse());
        Require(first.PatternScopeComplete && second.PatternScopeComplete && first.Templates.Count == 4 &&
            first.ExaminedConstructions == 4 && first.Sources.Count == 4, "Deep finite seeds were lost or left unverified.");
        Require(first.States == second.States && first.OrderedCalls == second.OrderedCalls && first.OrderedCalls == 4 &&
            first.Sources.SequenceEqual(second.Sources), "Input enumeration order changed deterministic work or receipts.");
        var left = ProductionPatternDatabase.Package(seeds, first, Options, "test-source-v1");
        var right = ProductionPatternDatabase.Package(seeds.Reverse().ToArray(), second, Options, "test-source-v1");
        Require(Bytes(left).SequenceEqual(Bytes(right)), "Equivalent input/revision/settings changed binary checksum.");
        using var encoded = new MemoryStream(Bytes(left));
        var decoded = PatternDatabaseCodec.Read(encoded);
        Require(decoded.PatternScopeComplete && decoded.Patterns.Count == 4 && decoded.Scope.Description.Contains("MaxOrderedCalls") &&
            decoded.Scope.Description.Contains("MaxEstimatedResidentBytes"), "The persisted scope omitted deterministic budget settings.");
    }

    private static void SourceOrder()
    {
        var source = Seeds().Single(seed => seed.Id.StartsWith("tst-seven", StringComparison.Ordinal));
        var reverse = source with { Id = "reversed-source", Placements = source.Placements.Reverse().Select((placement, index) =>
            new NormalizedPlacement(index, placement.Piece, placement.Rotation, placement.OriginX, placement.OriginY)).ToArray() };
        var result = Compile([reverse]);
        Require(result.PatternScopeComplete && result.Templates.Count == 0 && result.Rejections.GetValueOrDefault("SourceOrderUnreachable") == 1,
            "The verifier silently repaired an unreachable explicitly supplied input order.");
    }

    private static void Limits()
    {
        foreach (var options in new[] { Options with { MaxStates = 1 }, Options with { MaxOrderedCalls = 1 },
            Options with { MaxPatterns = 1 }, Options with { MaxEstimatedResidentBytes = 1 } })
        {
            var result = Compile(Seeds(), options);
            Require(!result.PatternScopeComplete && result.StopReason.EndsWith("Limit", StringComparison.Ordinal),
                "A deterministic work stop counterfeited grammar exhaustion.");
        }
        var provisional = ProductionPatternCorpus.Create(true).Where(seed => seed.Id == "tsd-six/d00/s00/two-parking").ToArray();
        var two = Compile(provisional, ProductionPatternDatabase.DefaultOptions(true));
        Require(two.Templates.Count == 1 && !two.PatternScopeComplete && two.StopReason == "ProvisionalTwoParkingGrammar" &&
            two.Templates[0].Policy == ConstructionPolicy.HeuristicTwoParking, "Two-parking scope was promoted to exact.");
        Throws<ArgumentException>(() => Compile(Seeds(), Options with { TimeLimit = TimeSpan.FromSeconds(1) }));
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Throws<OperationCanceledException>(() => Compile(Seeds(), token: cancelled.Token));
        var lastSeed = ProductionPatternCorpus.Create().Where(seed => seed.Id == "tsd-six/d00/s00/one-parking").ToArray();
        var lastLimit = Compile(lastSeed, Options with { MaxStates = 1000 });
        Require(lastLimit.States >= 1000 && !lastLimit.PatternScopeComplete && lastLimit.StopReason == "StateLimit" &&
            lastLimit.PeakEstimatedResidentBytes > 100_000, "The last atomic proof escaped the work limit or peak accounting.");
    }

    private static void OptionSnapshot()
    {
        var clears = new List<int> { 2, 3 };
        var orientations = Enum.GetValues<RotationState>().ToList();
        var options = Options with { ClearCounts = clears, TerminalOrientations = orientations };
        IEnumerable<PatternConstructionSeed> MutatingInput()
        {
            clears.Clear(); orientations.Clear();
            yield return Seeds()[0];
        }
        var result = Compile(MutatingInput(), options);
        Require(result.PatternScopeComplete && result.Templates.Count == 1,
            "Caller mutation changed the validated scope during input enumeration.");
    }

    private static void InputIdentity()
    {
        var seed = Seeds()[0];
        var original = OfflinePatternGenerator.ConstructionSeedChecksum([seed]);
        var oldCulture = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("ar-SA");
            Require(OfflinePatternGenerator.ConstructionSeedChecksum([seed]) == original, "The input digest depends on UI culture.");
        }
        finally { CultureInfo.CurrentCulture = oldCulture; }
        var first = seed.Placements[0];
        foreach (var changed in new[] { seed with { Board = seed.Board.WithCell(9, 39) }, seed with { Id = seed.Id + "-changed" },
            seed with { Placements = new[] { new NormalizedPlacement(0, first.Piece, first.Rotation, first.OriginX, first.OriginY, true) }
                .Concat(seed.Placements.Skip(1)).ToArray() } })
            Require(OfflinePatternGenerator.ConstructionSeedChecksum([changed]) != original, "A material construction input was omitted from its digest.");
        Throws<ArgumentException>(() => OfflinePatternGenerator.ConstructionSeedChecksum([seed, seed]));
    }

    private static void Runtime()
    {
        var seeds = Seeds();
        var generated = Compile(seeds);
        var database = ProductionPatternDatabase.Package(seeds, generated, Options, "runtime-test");
        foreach (var seed in seeds)
        {
            var request = Request(seed, seed.Board);
            var paths = Match(request, database, out var metrics);
            Require(paths.Count > 0 && metrics.OrderedCalls > 0 && paths.All(path => path.Construction.ActualTotalPieceCount == seed.TotalPieceCount &&
                path.Construction.ActualClearCount == seed.ClearRows.Count && path.VerificationStatus == CandidateVerificationStatus.FullyVerified),
                $"A deep production source did not revalidate at runtime: {seed.Id}.");
            var spawn = TetrominoGeometry.GetAbsoluteCells(seed.Placements[0].Piece, RotationState.Spawn,
                TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY)[0];
            var blocked = Match(Request(seed, seed.Board.WithCell(spawn.X, spawn.Y)), database, out var blockedMetrics);
            Require(blocked.Count == 0 && blockedMetrics.MatchedEmbeddings > 0 && blockedMetrics.OrderedCalls > 0,
                "A stored deep proof bypassed a changed current-board spawn obstruction.");
        }
    }

    private static IReadOnlyList<TetrioParity.Search.Ranking.RankedTerminalPath> Match(GoalDirectedSearchRequest request,
        PatternDatabase database, out PatternRuntimeMetrics metrics)
    {
        using var work = new PatternCandidateWork(request, new PieceFlowAnalyzer().Analyze(request.PieceFlow, request.SearchOptions.MaxTotalPieces),
            ConstructionPolicy.StrictRelevant, new(new(database), "Loaded", null, TimeSpan.Zero), new SearchReachabilityCache(16L * 1024 * 1024));
        var pool = new CandidatePool();
        var seen = new HashSet<string>();
        for (var index = 0; index < 10_000 && !work.IsComplete; index++)
            work.Advance(new(TimeSpan.FromSeconds(5), 100, 10, 10), pool, seen, _ => { }, CancellationToken.None);
        Require(work.IsComplete, "Finite source pack matching failed to exhaust.");
        metrics = work.Metrics;
        return pool.Paths;
    }

    private static void KickDependency()
    {
        var seed = Seeds().Single(seed => seed.Id.StartsWith("tst-seven", StringComparison.Ordinal));
        var generated = Compile([seed]);
        Require(generated.Templates.Count == 1 && generated.Templates[0].Policy == ConstructionPolicy.StrictRelevant &&
            generated.Templates[0].Terminal.FinalRotationWitnesses.Count == 1, "The necessary O kick blocker was treated as parking/redundant.");
        var before = seed.Placements.Aggregate(seed.Board.Occupancy, (mask, placement) => mask | placement.Mask);
        var alternatives = FinalRotationAlternativeSet.Create(seed.Terminal, MovementRuleProfile.TetrioSrsPlus);
        var alive = alternatives.SurvivingBits(before, alternatives.AllBits, finalBoard: true);
        Require(alive > 0 && (alive & (alive - 1)) == 0, "The named single-alternative fixture no longer has exactly one survivor.");
    }

    private static GoalDirectedSearchRequest Request(PatternConstructionSeed seed, SearchBoard board) => new(board,
        new(seed.Placements[0].Piece, seed.Placements.Skip(1).Select(placement => placement.Piece).Append(CellKind.T), holdAvailable: false),
        MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new(MaxTotalPieces: seed.TotalPieceCount));
    private static byte[] Bytes(PatternDatabase database)
    { using var stream = new MemoryStream(); PatternDatabaseCodec.Write(stream, database); return stream.ToArray(); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
