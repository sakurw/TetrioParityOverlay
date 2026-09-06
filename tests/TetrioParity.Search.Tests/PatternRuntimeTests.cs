using System.Security.Cryptography;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;

internal static class PatternRuntimeTests
{
    public static void Register(Action<string, Action> run)
    {
        run("offline pattern grammar is deterministic and bounded independently of runtime proof", OfflineGeneration);
        run("pattern runtime rebinds actual HOLD and emits only exact ordered paths", RuntimeBinding);
        run("pattern hit never bypasses current spawn reachability", RevalidatesChangedBoard);
        run("missing and corrupt pattern databases fall back to exact discovery", Fallback);
        run("database scope completion cannot certify an unfinished runtime scope", SessionCoverage);
        run("embedded test database reproduces byte for byte from its finite seed grammar", EmbeddedReproducibility);
        run("runtime pattern mask filters reject support empty and added-cell violations", MaskFilters);
        run("pattern candidate quantum counts matches rather than duplicate gameplay paths", MatchQuantum);
    }

    private static PersistentSearchOptions Options => PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview) with
    { CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000, CumulativeCpuLimit = TimeSpan.FromMinutes(2),
        MaxEstimatedResidentBytes = 512L * 1024 * 1024 };

    private static PersistentSearchSnapshot Complete(PersistentTSpinSearchSession session)
    {
        var result = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
        for (var index = 0; session.CanContinue && index < 2_000; index++)
            result = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
        Require(!session.CanContinue, "Small pattern scope did not terminate.");
        return result;
    }

    private static (GoalDirectedSearchRequest Request, PatternDatabase Database) Fixture(bool setup)
    {
        var request = setup ? SearchRerootTests.Request() : new GoalDirectedSearchRequest(
            PatternSeedCorpus.Smoke().Single(seed => seed.Id == "ready-tsd").Board,
            new PieceFlowInput(CellKind.T, [], holdAvailable: false), MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 1));
        using var session = new PersistentTSpinSearchSession(request, Options);
        _ = Complete(session);
        var paths = session.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path)
            .Where(path => path.Construction.ActualTotalPieceCount == (setup ? 2 : 1)).ToArray();
        Require(paths.Length > 0, "Real Core fixture had no verified source pattern.");
        var templates = paths.Select(path => PatternNormalizer.FromVerified(request.InitialBoard, path.Construction,
            request.MovementRules, request.SpinRules, ConstructionPolicy.StrictRelevant)).DistinctBy(template => template.PatternId).ToArray();
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes("exact-test-seed-v1")));
        return (request, new(PatternDatabaseFormat.CurrentSchemaVersion,
            new("exact-test-seed-v1", "Only the explicit verified source paths in this test fixture.", hash,
                request.SearchOptions.MaxTotalPieces, [1, 2, 3], Enum.GetValues<RotationState>(), 10, 40,
                PatternRuleSignature.From(request.MovementRules, request.SpinRules), ConstructionPolicy.StrictRelevant),
            new("test-v1", "fixture", 2_000_000, 10_000), true, templates));
    }

    private static void OfflineGeneration()
    {
        var options = new OfflinePatternGenerationOptions(MaxTotalPieces: 1, MaxStates: 100_000);
        var generator = new OfflinePatternGenerator();
        var first = generator.Generate(PatternSeedCorpus.Smoke(), options, MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus);
        var second = generator.Generate(PatternSeedCorpus.Smoke(), options, MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus);
        Require(first.PatternScopeComplete && second.PatternScopeComplete && first.Templates.Count > 0 &&
            first.Templates.Select(template => template.PatternId).SequenceEqual(second.Templates.Select(template => template.PatternId)) &&
            first.States == second.States && first.OrderedCalls == second.OrderedCalls, "Offline generation is not deterministic.");
        Require(first.Templates.Any(template => template.ClearCount == 2), "Real TSD fixture did not enter the database.");
        Require(first.Templates.Any(template => template.ClearCount == 3), "Real SRS TST fixture did not enter the database.");
        var limited = generator.Generate(PatternSeedCorpus.Smoke(), options with { MaxStates = 1 },
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus);
        Require(!limited.PatternScopeComplete && limited.StopReason == "StateLimit", "Truncated grammar claimed completion.");
    }

    private static void RuntimeBinding()
    {
        var fixture = Fixture(setup: true);
        var flow = new PieceFlowAnalyzer().Analyze(fixture.Request.PieceFlow, 2);
        using var work = new PatternCandidateWork(fixture.Request, flow, ConstructionPolicy.StrictRelevant,
            new(new(fixture.Database), "Loaded", null, TimeSpan.Zero), new SearchReachabilityCache(8L * 1024 * 1024));
        var pool = new CandidatePool();
        var seen = new HashSet<string>();
        for (var index = 0; !work.IsComplete && index < 10_000; index++)
            work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1), pool, seen, _ => { }, CancellationToken.None);
        Require(work.IsComplete && pool.Count > 0 && work.Metrics.MatchedEmbeddings > 0 && work.OrderedCalls > 0,
            "A real source pattern did not match and reverify.");
        Require(pool.Paths.All(path => path.VerificationStatus == CandidateVerificationStatus.FullyVerified &&
            path.Provenance.GeneratorKind == CandidateGeneratorKind.PatternDatabase && path.Provenance.PatternId is not null),
            "A pattern skipped exact verification or lost provenance.");
        Require(pool.Paths.Any(path => path.Construction.Steps.Any(step => step.UsesHold)), "Runtime did not bind the actual held T.");
        using var fresh = new PersistentTSpinSearchSession(fixture.Request, Options);
        _ = Complete(fresh);
        var exact = fresh.VerifiedPlans.Root.TerminalSuffixes.Select(suffix => suffix.Path.GameplayPathKey).ToHashSet();
        Require(pool.Paths.All(path => exact.Contains(path.GameplayPathKey)), "DB path was absent from the fresh exact scope.");
    }

    private static void RevalidatesChangedBoard()
    {
        var fixture = Fixture(setup: false);
        var spawn = TetrominoGeometry.GetAbsoluteCells(CellKind.T, RotationState.Spawn,
            TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY)[0];
        var blocked = new GoalDirectedSearchRequest(fixture.Request.InitialBoard.WithCell(spawn.X, spawn.Y),
            fixture.Request.PieceFlow, fixture.Request.MovementRules, fixture.Request.SpinRules, fixture.Request.SearchOptions);
        using var work = new PatternCandidateWork(blocked, new PieceFlowAnalyzer().Analyze(blocked.PieceFlow, 1),
            ConstructionPolicy.StrictRelevant, new(new(fixture.Database), "Loaded", null, TimeSpan.Zero),
            new SearchReachabilityCache(8L * 1024 * 1024));
        var pool = new CandidatePool();
        work.Advance(SearchSliceBudget.Unlimited, pool, new HashSet<string>(), _ => { }, CancellationToken.None);
        Require(work.IsComplete && work.Metrics.MatchedEmbeddings > 0 && work.OrderedCalls > 0 && pool.Count == 0,
            "Stored proof bypassed the changed-board spawn obstruction.");
    }

    private static void Fallback()
    {
        var fixture = Fixture(setup: true);
        using var baseline = new PersistentTSpinSearchSession(fixture.Request, Options);
        var expected = Complete(baseline);
        var path = Path.Combine(Path.GetTempPath(), "tetrio-pattern-test-" + Guid.NewGuid().ToString("N") + ".tspdb");
        try
        {
            foreach (var corrupt in new[] { false, true })
            {
                if (corrupt) File.WriteAllBytes(path, [1, 2, 3, 4]);
                using var session = new PersistentTSpinSearchSession(fixture.Request,
                    Options with { EnablePatternDatabase = true, PatternDatabasePath = path });
                var actual = Complete(session);
                Require(actual.Metrics.Patterns.Status == "Rejected" &&
                    actual.Result.TopCandidates.Select(candidate => (candidate.Key, candidate.Rank))
                        .SequenceEqual(expected.Result.TopCandidates.Select(candidate => (candidate.Key, candidate.Rank))),
                    "Unavailable/corrupt database stopped or changed exact fallback.");
            }
        }
        finally { if (File.Exists(path)) File.Delete(path); }
    }

    private static void SessionCoverage()
    {
        var fixture = Fixture(setup: true);
        var request = SearchRerootTests.Request(maximum: 7);
        var path = Path.Combine(Path.GetTempPath(), "tetrio-pattern-test-" + Guid.NewGuid().ToString("N") + ".tspdb");
        try
        {
            using (var stream = File.Create(path)) PatternDatabaseCodec.Write(stream, fixture.Database);
            using var session = new PersistentTSpinSearchSession(request, Options with
                { EnablePatternDatabase = true, PatternDatabasePath = path });
            var snapshot = session.Advance(new(TimeSpan.FromMilliseconds(100), 16, 4, 4));
            Require(snapshot.Metrics.Patterns.Status == "Loaded" && snapshot.Metrics.Patterns.PatternScopeComplete &&
                snapshot.CanContinue && snapshot.Result.CoverageStatus is not (SearchCoverageStatus.CompleteInScope or
                    SearchCoverageStatus.CertifiedBest or SearchCoverageStatus.CertifiedTopK),
                "Offline completion was promoted to a runtime proof.");
        }
        finally { File.Delete(path); }
    }

    private static void EmbeddedReproducibility()
    {
        using var embedded = typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(PatternDatabaseSource.EmbeddedResourceName)
            ?? throw new InvalidOperationException("Embedded test DB is missing.");
        using var original = new MemoryStream();
        embedded.CopyTo(original);
        original.Position = 0;
        var database = PatternDatabaseCodec.Read(original);
        Require(database.Patterns.Count == 30 && database.PatternScopeComplete &&
            database.Patterns.Count(pattern => pattern.ClearCount == 3) == 1 &&
            database.Patterns.Count(pattern => pattern.ClearCount == 2) == 1 &&
            database.Patterns.Count(pattern => pattern.SetupPieces.Count == 1) == 24,
            "Embedded corpus contents or finite scope changed without updating its receipt.");
        var generated = new OfflinePatternGenerator().Generate(PatternSeedCorpus.Smoke(),
            new(MaxTotalPieces: 2), MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus);
        var rebuilt = new PatternDatabase(database.SchemaVersion, database.Scope, database.GenerationOptions,
            generated.PatternScopeComplete, generated.Templates);
        using var encoded = new MemoryStream();
        PatternDatabaseCodec.Write(encoded, rebuilt);
        Require(original.ToArray().SequenceEqual(encoded.ToArray()), "Deterministic DB generation differs from the checked-in bytes.");
        Require(PatternDatabaseSource.Load(null, 32L * 1024 * 1024).Index is not null,
            "Default embedded loader failed.");
        Require(PatternDatabaseSource.Load(null, 16L * 1024 * 1024).Status == "Rejected",
            "Production catalog must respect the smaller retained-memory budget.");
        Require(PatternDatabaseSource.Load(null, 64).Status == "Rejected", "Loader ignored its memory allowance.");
    }

    private static void MaskFilters()
    {
        var fixture = Fixture(setup: true);
        var index = new PatternDatabaseIndex(fixture.Database);
        var template = fixture.Database.Patterns.First(pattern => pattern.AddedCells.OccupiedCount > 0);
        PatternEmbedding? valid = null;
        foreach (var variant in index.Find(template.SetupPieces, template.Rules, ConstructionPolicy.StrictRelevant))
        for (var y = 0; y < 40 && valid is null; y++)
        for (var x = 0; x < 10 && valid is null; x++)
            if (PatternNormalizer.TryTransform(variant.PreparedTemplate, x, y, false, out var embedding) &&
                embedding is not null && PatternCandidateWork.MatchesBoard(fixture.Request.InitialBoard, embedding)) valid = embedding;
        Require(valid is not null, "Source pattern did not pass the runtime mask filter.");
        var added = valid!.AddedCells.GetOccupiedCells()[0];
        var empty = valid.RequiredEmpty.GetOccupiedCells()[0];
        var support = valid.RequiredExistingSupport.GetOccupiedCells()[0];
        Require(!PatternCandidateWork.MatchesBoard(fixture.Request.InitialBoard.WithCell(added.X, added.Y), valid), "Added-cell collision passed.");
        Require(!PatternCandidateWork.MatchesBoard(fixture.Request.InitialBoard.WithCell(empty.X, empty.Y), valid), "Required-empty collision passed.");
        var missing = new TetrioParity.Search.Bitboards.SearchBoard(fixture.Request.InitialBoard.Occupancy &
            ~TetrioParity.Search.Bitboards.SearchBitboard.Empty.WithCell(support.X, support.Y));
        Require(!PatternCandidateWork.MatchesBoard(missing, valid), "Missing support passed.");
    }

    private static void MatchQuantum()
    {
        var fixture = Fixture(setup: true);
        using var work = new PatternCandidateWork(fixture.Request, new PieceFlowAnalyzer().Analyze(fixture.Request.PieceFlow, 2),
            ConstructionPolicy.StrictRelevant, new(new(fixture.Database), "Loaded", null, TimeSpan.Zero), new(8L * 1024 * 1024));
        var pool = new CandidatePool();
        var evaluated = new HashSet<string>();
        for (var index = 0; !work.IsComplete && index < 1_000; index++)
        {
            var before = work.MatchedEmbeddings;
            work.Advance(new(TimeSpan.FromSeconds(1), 10_000, 1, 100), pool, evaluated, _ => { }, CancellationToken.None);
            Require(work.MatchedEmbeddings - before <= 1, "Duplicate outputs bypassed the structural-match quantum.");
        }
        Require(work.IsComplete && work.MatchedEmbeddings > 1 && pool.Count > 0, "Quantum fixture did not exercise multiple matches.");
    }

    private static void Require(bool value, string reason)
    { if (!value) throw new InvalidOperationException(reason); }
}
