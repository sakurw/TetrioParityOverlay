using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;

internal static class TfdbPatternImportTests
{
    private const string Ready = "......#...\n.....##..#\n######...#\n#######.##";
    private const string Header = "FumenId,FumenPage,FumenPageCode,FumenPage01\n";

    public static void Register(Action<string, Action> run)
    {
        run("TFDB CSV preserves top-down cells and excludes the encoded garbage row", CsvCoordinates);
        run("TFDB CSV validates headers, row lengths, bit values and quoted fields", CsvValidation);
        run("TFDB extraction requires actual spawn reachability, spin and line clears", PhysicalProof);
        run("TFDB minimization deletes noise, re-proves each deletion and crops the local window", Minimization);
        run("TFDB minimal masks retain non-corner immobility and kick blockers", EssentialBlockers);
        run("TFDB import deduplicates boards, reflected shapes and existing patterns", Deduplication);
        run("TFDB import cancellation is not a partial successful database", Cancellation);
        run("TFDB minimal template survives codec and current-board runtime re-verification", RuntimeProof);
        var fullCsv = Environment.GetEnvironmentVariable("TETRIO_TFDB_CSV");
        if (!string.IsNullOrWhiteSpace(fullCsv))
            run("TFDB full source import receipt is deterministic and all retained shapes have source proofs", () => FullSource(fullCsv));
    }

    private static string Row(int id, string board, string garbage = "0000000000") =>
        $"{id},1,unused,{board.Replace("\r", "").Replace("\n", "").Replace('#', '1').Replace('.', '0')}{garbage}\n";
    private static SearchBoard Board(string topDown) => TfdbPatternImporter.Read(new StringReader(Header + Row(1, topDown)))[0].Board;

    private static void CsvCoordinates()
    {
        var pages = TfdbPatternImporter.Read(new StringReader(Header + Row(1, Ready) + Row(2, Ready, "1010000000")));
        Require(pages.Count == 2 && pages.All(page => page.Rejection is null), "Valid TFDB rows were rejected.");
        Require(pages[0].Board == pages[1].Board && !pages[0].HadGarbageCells && pages[1].HadGarbageCells,
            "Garbage was shifted into the playable field.");
        var lines = Ready.Split('\n');
        for (var y = 0; y < lines.Length; y++)
        for (var x = 0; x < 10; x++)
            Require(pages[0].Board.IsOccupied(x, y) == (lines[lines.Length - 1 - y][x] == '#'), "TFDB row orientation changed.");
        Require(pages[0].Board.OccupiedCount == 20, "Fixture occupancy changed.");
    }

    private static void CsvValidation()
    {
        Throws<InvalidDataException>(() => TfdbPatternImporter.Read(new StringReader("FumenId,FumenPage,x\n1,1,000\n")));
        Throws<InvalidDataException>(() => TfdbPatternImporter.Read(new StringReader("FumenId,FumenPage,FumenPage01,FumenPage01\n")));
        var quoted = "\uFEFFFumenId,FumenPage,FumenPageCode,FumenPageCode01\n1,1,\"a,b\",0000000000\n";
        var empty = TfdbPatternImporter.Read(new StringReader(quoted)).Single();
        Require(empty.Board.OccupiedCount == 0 && empty.Rejection is null, "Quoted alias/BOM or empty field was rejected.");
        var bad = TfdbPatternImporter.Read(new StringReader(Header + "2,1,x,000000000\n3,1,x,000000000X\n4,1,x\n"));
        Require(bad.Count == 3 && bad.All(page => page.Rejection is not null), "Malformed row entered the board set.");
    }

    private static void PhysicalProof()
    {
        var source = ImmediateTSpinPatternExtractor.Find(Board(Ready));
        Require(source.Any(proof => proof.Construction.ActualClearCount == 2 &&
            proof.Construction.BestClassification == TSpinClassification.Full), "Real TSD not proved.");
        Require(ImmediateTSpinPatternExtractor.Find(Board("####...###")).Count == 0,
            "An ordinary line clear was labelled a T-spin.");
        Require(ImmediateTSpinPatternExtractor.Find(Board("..........")).Count == 0, "Empty board produced a line-clearing spin.");
        Require(!ImmediateTSpinPatternExtractor.Find(Board(".#########\n.#########\n" + Ready)).Any(proof =>
            proof.Construction.TerminalPose.OriginY == 0 && proof.Construction.ActualClearCount == 2),
            "An unreachable T slot below a sealed roof was accepted.");
        Throws<ArgumentException>(() => ImmediateTSpinPatternExtractor.Find(Board("##########")));
    }

    private static void Minimization()
    {
        var noisy = Board(Ready).WithCell(0, 15).WithCell(9, 12).WithCell(1, 9);
        var source = ImmediateTSpinPatternExtractor.Find(noisy).First(proof => proof.Construction.ActualClearCount == 2 &&
            proof.Construction.BestClassification == TSpinClassification.Full);
        var minimal = ImmediateTSpinPatternExtractor.Minimize(source);
        Require(minimal.RemovedExistingCells >= 3 && minimal.Template.WindowHeight < 8 && minimal.Template.WindowWidth < 10,
            "Unrelated rows/columns were retained.");
        Require(minimal.Template.Terminal.FinalRotationWitnesses.Count == 1, "Unused rotation alternatives padded the window.");
        var proof = minimal.Proof.Construction; var rows = proof.Simulation.ClearedRows;
        foreach (var cell in minimal.Proof.Board.GetOccupiedCells().Where(cell => !rows.Contains(cell.Y)))
        {
            var variants = ImmediateTSpinPatternExtractor.Find(minimal.Proof.Board.WithCell(cell.X, cell.Y, false));
            Require(!variants.Any(item => SameOutcome(item.Construction, proof)), "A deletable non-clear-row cell survived minimization.");
        }
        Require(ImmediateTSpinPatternExtractor.Minimize(source).Template.PatternId == minimal.Template.PatternId,
            "Minimization is nondeterministic.");
        var reflected = PatternNormalizer.ReflectTemplate(minimal.Template);
        Require(ImmediateTSpinPatternExtractor.ShapeKey(minimal.Template) == ImmediateTSpinPatternExtractor.ShapeKey(reflected),
            "Mirror-equivalent shape key changed.");
    }

    private static void Deduplication()
    {
        var mirror = string.Join('\n', Ready.Split('\n').Select(line => new string(line.Reverse().ToArray())));
        var pages = TfdbPatternImporter.Read(new StringReader(Header + Row(1, Ready) + Row(2, Ready) + Row(3, mirror)));
        var imported = TfdbPatternImporter.Import(pages, PatternDatabaseEditor.CreateEmpty());
        Require(imported.DuplicateBoardRows == 1 && imported.AddedPatterns == 4 &&
            imported.Pages[0].PatternIds.SequenceEqual(imported.Pages[2].PatternIds),
            "Exact or reflected duplicates inflated the DB.");
        var repeated = TfdbPatternImporter.Import(pages, imported.Database);
        Require(repeated.AddedPatterns == 0 && repeated.Database.Patterns.Count == imported.Database.Patterns.Count,
            "Existing shape was added again with a different witness.");
        var original = LoadTestDatabase();
        var intoExisting = TfdbPatternImporter.Import(pages, original);
        Require(intoExisting.AddedPatterns < imported.AddedPatterns &&
            intoExisting.Origins.All(origin => intoExisting.Database.Patterns.Single(pattern => pattern.PatternId == origin.PatternId).ClearCount != 2),
            "The embedded TSD shape was not recognized as existing.");
        Require(!imported.Database.PatternScopeComplete, "Manual CSV shapes claimed global completion.");
        Require(imported.Pages.Count == pages.Count && imported.Pages.All(page => page.PatternIds.Count > 0), "Per-page provenance was lost.");
    }

    private static void EssentialBlockers()
    {
        // No occupied T corners: the upper centre blocker is nevertheless essential
        // to All Mini+ immobility. A corners-only footprint would silently omit it.
        var board = Board("....#.....\n..........\n###...####\n....#.....");
        var source = ImmediateTSpinPatternExtractor.Find(board).FirstOrDefault(proof =>
            proof.Construction.TerminalPose.Rotation == RotationState.Spawn &&
            proof.Construction.TerminalPose.OriginX == 3 && proof.Construction.TerminalPose.OriginY == 0 &&
            proof.Construction.BestClassification == TSpinClassification.Mini)
            ?? throw new InvalidOperationException("The real immobility fixture did not produce its proved Mini.");
        var minimal = ImmediateTSpinPatternExtractor.Minimize(source);
        Require(minimal.Template.WindowHeight >= 4 && EssentialCellsRetained(minimal),
            "An essential blocker outside the terminal/witness footprint was omitted.");
    }

    private static bool EssentialCellsRetained(MinimizedTSpinPattern minimal)
    {
        var pose = minimal.Proof.Construction.TerminalPose; var template = minimal.Template;
        var cells = minimal.Proof.Board.GetOccupiedCells()
            .Where(cell => !minimal.Proof.Construction.Simulation.ClearedRows.Contains(cell.Y));
        return new[] { false, true }.Any(reflected => cells.All(cell =>
        {
            var relativeX = cell.X - pose.OriginX;
            var x = template.Terminal.OriginX + (reflected ? 2 - relativeX : relativeX);
            var y = template.Terminal.OriginY + cell.Y - pose.OriginY;
            return x is >= 0 and < 10 && y is >= 0 and < 40 && template.RequiredExistingSupport.IsOccupied(x, y);
        }));
    }

    private static void Cancellation()
    {
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        Throws<OperationCanceledException>(() => TfdbPatternImporter.Import(
            TfdbPatternImporter.Read(new StringReader(Header + Row(1, Ready))), PatternDatabaseEditor.CreateEmpty(), token: cancelled.Token));
        Throws<OperationCanceledException>(() => ImmediateTSpinPatternExtractor.Find(Board(Ready), cancelled.Token));
    }

    private static void RuntimeProof()
    {
        var source = Board(Ready);
        var imported = TfdbPatternImporter.Import(TfdbPatternImporter.Read(new StringReader(Header + Row(1, Ready))),
            PatternDatabaseEditor.CreateEmpty());
        using var encoded = new MemoryStream();
        PatternDatabaseCodec.Write(encoded, imported.Database); encoded.Position = 0;
        var database = PatternDatabaseCodec.Read(encoded);
        var request = new GoalDirectedSearchRequest(source, new PieceFlowInput(CellKind.T, [], holdAvailable: false),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 1));
        using var work = new PatternCandidateWork(request, new PieceFlowAnalyzer().Analyze(request.PieceFlow, 1),
            ConstructionPolicy.StrictRelevant, new(new(database), "Loaded", null, TimeSpan.Zero),
            new SearchReachabilityCache(8L * 1024 * 1024));
        var pool = new CandidatePool();
        work.Advance(SearchSliceBudget.Unlimited, pool, new HashSet<string>(), _ => { }, CancellationToken.None);
        Require(work.IsComplete && pool.Count > 0 && work.Metrics.OrderedCalls > 0 &&
            pool.Paths.All(path => path.VerificationStatus == CandidateVerificationStatus.FullyVerified),
            "The minimized DB shape failed actual runtime re-verification.");
    }

    private static void FullSource(string path)
    {
        using var reader = File.OpenText(path);
        var pages = TfdbPatternImporter.Read(reader);
        var result = TfdbPatternImporter.Import(pages, LoadTestDatabase());
        Require(result.SourceRows == 50_867 && result.UniqueBoards == 33_700 && result.InvalidRows == 0 &&
            result.AddedPatterns == 83 && result.Database.Patterns.Count == 113, "TFDB receipt changed without review.");
        Require(result.Origins.Count == result.AddedPatterns && result.Pages.Count == result.SourceRows &&
            result.SourceRows == result.UniqueBoards + result.DuplicateBoardRows + result.InvalidRows, "Source counts do not reconcile.");
        Require(result.UniqueBoards == result.EmptyBoards + result.PreexistingFullRowBoards +
            result.NoImmediateSpinBoards + result.BoardsWithImmediateSpin, "Exclusions do not reconcile.");
        Require(result.VerifiedSourceOutcomes == result.AddedPatterns + result.ExistingShapeOutcomes +
            result.RepeatedImportedShapeOutcomes, "Shape outcome counts do not reconcile.");
        using var legacyStream = typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(
            PatternDatabaseSource.DefaultEmbeddedResourceName) ?? throw new InvalidOperationException("Reference DB missing.");
        var bundled = PatternDatabaseCodec.Read(legacyStream);
        Require(result.Database.Patterns.Select(pattern => pattern.PatternId).Order(StringComparer.Ordinal)
            .SequenceEqual(bundled.Patterns.Select(pattern => pattern.PatternId).Order(StringComparer.Ordinal)),
            "The shipped reference component differs from the fully reproduced source import.");
        var catalogIds = PatternDatabaseEditor.Load(null).Patterns.Select(pattern => pattern.PatternId).ToHashSet();
        Require(bundled.Patterns.All(pattern => catalogIds.Contains(pattern.PatternId)),
            "The production catalog lost a preserved reference shape.");
        foreach (var origin in result.Origins)
        {
            var page = pages.Single(page => page.CsvRow == origin.CsvRow);
            var originals = ImmediateTSpinPatternExtractor.Find(page.Board);
            Require(originals.Select(proof => ImmediateTSpinPatternExtractor.Minimize(proof))
                .Any(minimal => minimal.Template.PatternId == origin.PatternId && EssentialCellsRetained(minimal)),
                "Retained pattern cannot be reproduced from its cited CSV source.");
        }
    }

    private static PatternDatabase LoadTestDatabase()
    {
        using var embedded = typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(PatternDatabaseSource.EmbeddedResourceName)
            ?? throw new InvalidOperationException("Test DB missing.");
        return PatternDatabaseCodec.Read(embedded);
    }
    private static bool SameOutcome(TetrioParity.Search.Ordering.VerifiedOrderedConstruction left,
        TetrioParity.Search.Ordering.VerifiedOrderedConstruction right) =>
        left.TerminalPose.Rotation == right.TerminalPose.Rotation && left.TerminalPose.OriginX == right.TerminalPose.OriginX &&
        left.TerminalPose.OriginY == right.TerminalPose.OriginY && left.BestClassification == right.BestClassification &&
        left.Simulation.ClearedRows.SequenceEqual(right.Simulation.ClearedRows);
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
    private static void Throws<T>(Action action) where T : Exception
    {
        try { action(); } catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }
}
