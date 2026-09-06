using System.Security.Cryptography;
using System.Text.Json;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;

internal static class ProductionPackAcceptanceTests
{
    private const string SourceRevision = "0102dbc+hold7-production-v1";
    private static readonly MovementRuleProfile Movement = MovementRuleProfile.TetrioSrsPlus;
    private static readonly SpinRuleProfile Spin = SpinRuleProfile.TetrioAllMiniPlus;

    public static void Register(Action<string, Action> run)
    {
        run("embedded production packs match whole payload hashes and unique source receipts", ReceiptAndPayloadIntegrity);
        run("production pack covers every two through seven piece clear policy bucket", DeclaredDepthAndPolicyCoverage);
        run("all 2704 stored production sources independently replay through authoritative Core", AllStoredSourcesReplayInCore);
    }

    private static void ReceiptAndPayloadIntegrity()
    {
        var exact = Load(provisional: false);
        var provisional = Load(provisional: true);
        Require(exact.Database.Patterns.Count == 1413 && provisional.Database.Patterns.Count == 1291,
            "Embedded production counts changed without a new generation receipt.");
        Require(exact.Database.Patterns.Select(pattern => pattern.PatternId)
            .Intersect(provisional.Database.Patterns.Select(pattern => pattern.PatternId), StringComparer.Ordinal).Count() == 0,
            "Exact and provisional packs contain the same policy-qualified pattern identity.");
    }

    private static void DeclaredDepthAndPolicyCoverage()
    {
        var exact = Load(provisional: false).Database;
        var provisional = Load(provisional: true).Database;
        Require(exact.PatternScopeComplete && exact.Scope.Policy == ConstructionPolicy.ExactOneParking &&
            !provisional.PatternScopeComplete && provisional.Scope.Policy == ConstructionPolicy.HeuristicTwoParking,
            "Finite exact completion or separate provisional scope changed.");
        foreach (var total in Enumerable.Range(2, 6))
        foreach (var clear in new[] { 2, 3 })
        foreach (var policy in new[] { ConstructionPolicy.StrictRelevant, ConstructionPolicy.ExactOneParking })
            Require(exact.Patterns.Any(pattern => pattern.Placements.Count + 1 == total &&
                pattern.ClearCount == clear && pattern.Policy == policy),
                $"Empty production bucket total={total}, clear={clear}, policy={policy}.");
        Require(exact.Patterns.All(pattern => pattern.Placements.Count + 1 is >= 2 and <= 7 &&
            pattern.ClearCount is 2 or 3 && pattern.Policy != ConstructionPolicy.HeuristicTwoParking &&
            pattern.Placements.Count(piece => piece.IsParking) == (int)pattern.Policy),
            "Production pack escaped the exact two-through-seven TSD/TST scope.");
        Require(provisional.Patterns.All(pattern => pattern.Policy == ConstructionPolicy.HeuristicTwoParking &&
            pattern.Placements.Count(piece => piece.IsParking) == 2 && pattern.ClearCount is 2 or 3 &&
            pattern.Placements.Count + 1 is >= 3 and <= 7), "Provisional pack contains a different policy.");
    }

    private static void AllStoredSourcesReplayInCore()
    {
        // No Search compiler, goal builder, ordered verifier, reachability
        // adapter, or normalizer participates in this independent replay.
        var cache = new CoreReplayCache();
        var evaluator = new TSpinRuleEvaluator();
        var simulator = new LockedPlacementSimulator();
        var replayed = 0;
        foreach (var pack in new[] { Load(provisional: false), Load(provisional: true) })
        foreach (var pattern in pack.Database.Patterns)
        {
            var seed = pack.Seeds[pack.Sources[pattern.PatternId]];
            var label = $"{seed.Id} ({pattern.PatternId[..12]})";
            Require(MatchesStoredGeometry(pattern, seed), $"Stored payload is not its receipt source: {label}.");
            var board = seed.Board.ToBoardSnapshot();
            var occupancy = seed.Board.Occupancy;
            Require(FullRows(board).Count == 0, $"Source starts with a full row: {label}.");
            foreach (var placement in seed.Placements)
            {
                var reachable = cache.Get(board, occupancy, placement.Piece);
                var actual = reachable.Locks.SingleOrDefault(item => SamePose(item.Pose,
                    placement.Piece, placement.Rotation, placement.OriginX, placement.OriginY));
                Require(actual is not null, $"Core cannot reach source step {placement.OccurrenceIndex}: {label}.");
                foreach (var cell in actual!.Pose.Cells)
                {
                    Require(!board.IsOccupied(cell.X, cell.Y), $"Source setup overlaps a locked cell: {label}.");
                    board = board.WithCell(cell.X, cell.Y, actual.Pose.Piece);
                    occupancy = occupancy.WithCell(cell.X, cell.Y);
                }
                // Core's locked-placement simulator is T-only. Non-T locks
                // have already passed Core BFS; independently detect every row
                // before advancing, and never collapse/continue a setup clear.
                Require(FullRows(board).Count == 0, $"Source has an intermediate clear: {label}.");
            }
            var terminal = cache.Get(board, occupancy, CellKind.T).Locks.SingleOrDefault(item => SamePose(item.Pose,
                CellKind.T, seed.Terminal.Rotation, seed.Terminal.OriginX, seed.Terminal.OriginY));
            Require(terminal is { CanEndWithRotation: true }, $"Core cannot end with the source T rotation: {label}.");
            var spins = terminal!.RotationEndEdges.Select(edge => evaluator.Evaluate(
                new(board, terminal.Pose, true, Spin, edge.KickEvidence))).Where(result => result.IsSpin).ToArray();
            Require(spins.Length > 0 && spins.All(result => result.IsRuleSupported), $"No real Core T-spin route: {label}.");
            var classification = spins.Any(result => result.Classification == TSpinClassification.Full)
                ? TSpinClassification.Full : TSpinClassification.Mini;
            Require(pattern.Classification == classification, $"Stored spin classification differs from Core: {label}.");
            var simulation = simulator.Simulate(board, CellKind.T,
                terminal.Pose.Cells.Select(cell => new GridPoint(cell.X, cell.Y)).ToArray());
            Require(simulation.IsValid && simulation.PreClearBoard is not null && simulation.AfterBoard is not null &&
                simulation.ClearedRows.SequenceEqual(seed.ClearRows) && simulation.ClearedRows.Count == pattern.ClearCount,
                $"Actual terminal clear differs from the stored source: {label}.");
            Require(FullRows(simulation.PreClearBoard!).SequenceEqual(seed.ClearRows), $"Pre-clear rows differ: {label}.");
            var survivors = Enumerable.Range(0, board.Height).Except(seed.ClearRows).ToArray();
            for (var y = 0; y < board.Height; y++)
            for (var x = 0; x < board.Width; x++)
            {
                var expected = y < survivors.Length ? simulation.PreClearBoard![x, survivors[y]] : CellKind.Empty;
                Require(simulation.AfterBoard![x, y] == expected, $"Core after-board differs at ({x},{y}): {label}.");
            }
            replayed++;
        }
        Require(replayed == 2704 && cache.PeakBytes <= CoreReplayCache.ByteLimit && cache.PeakEntries <= CoreReplayCache.EntryLimit,
            "Not every stored source replayed or the independent BFS cache exceeded its bounds.");
        Console.WriteLine($"INFO independent Core replay: {replayed} sources, {cache.Misses} BFS calls, " +
            $"{cache.Hits} cache hits, {cache.States} states, {cache.PeakBytes} estimated cached bytes.");
    }

    private static Pack Load(bool provisional)
    {
        var resource = provisional ? PatternDatabaseSource.ProvisionalEmbeddedResourceName
            : PatternDatabaseSource.ProductionEmbeddedResourceName;
        var bytes = ResourceBytes(resource);
        using var stream = new MemoryStream(bytes, writable: false);
        var database = PatternDatabaseCodec.Read(stream, maxPayloadBytes: 64L * 1024 * 1024);
        using var receipt = JsonDocument.Parse(ResourceBytes(Path.ChangeExtension(resource, ".manifest.json")));
        var manifest = receipt.RootElement;
        Require(Convert.ToHexStringLower(SHA256.HashData(bytes)) == manifest.GetProperty("Sha256").GetString(),
            $"Whole-file receipt checksum differs: {resource}.");
        Require(database.Checksum is { IsSha256: true } && database.Checksum.HexDigest ==
            manifest.GetProperty("PayloadChecksum").GetProperty("HexDigest").GetString(), $"Payload checksum differs: {resource}.");
        Require(manifest.GetProperty("SchemaVersion").GetInt32() == database.SchemaVersion &&
            manifest.GetProperty("SourceRevision").GetString() == SourceRevision &&
            database.GenerationOptions.SourceRevision == SourceRevision &&
            manifest.GetProperty("Compiler").GetString() == database.GenerationOptions.GeneratorVersion &&
            manifest.GetProperty("Grammar").GetString() == ProductionPatternCorpus.GrammarId &&
            database.Scope.Rules.Equals(PatternRuleSignature.From(Movement, Spin)), $"Rule/revision metadata differs: {resource}.");
        Require(manifest.GetProperty("PatternScopeComplete").GetBoolean() == database.PatternScopeComplete &&
            database.PatternScopeComplete == !provisional && manifest.GetProperty("Patterns").GetInt32() == database.Patterns.Count &&
            manifest.GetProperty("InputChecksum").GetString() == database.Scope.SeedSetChecksum,
            $"Scope or count metadata differs: {resource}.");
        var seeds = ProductionPatternCorpus.Create(provisional).ToDictionary(seed => seed.Id, StringComparer.Ordinal);
        Require(manifest.GetProperty("InputCount").GetInt32() == seeds.Count &&
            manifest.GetProperty("ExaminedConstructions").GetInt64() == seeds.Count,
            $"The finite input grammar was not fully examined: {resource}.");
        var sources = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var source in manifest.GetProperty("Sources").EnumerateArray())
        {
            var patternId = source.GetProperty("PatternId").GetString()!;
            var seedId = source.GetProperty("SeedId").GetString()!;
            Require(sources.TryAdd(patternId, seedId) && seeds.TryGetValue(seedId, out _), $"Duplicate/unknown source receipt: {resource}.");
            var seed = seeds[seedId];
            Require(source.GetProperty("TotalPieces").GetInt32() == seed.TotalPieceCount &&
                source.GetProperty("ClearCount").GetInt32() == seed.ClearRows.Count && ReadPolicy(source.GetProperty("Policy")) == seed.Policy,
                $"Source receipt metadata does not describe {seedId}.");
        }
        Require(sources.Count == database.Patterns.Count && sources.Values.Distinct(StringComparer.Ordinal).Count() == sources.Count &&
            database.Patterns.All(pattern => sources.ContainsKey(pattern.PatternId)), $"Stored identities and unique sources differ: {resource}.");
        var expectedCounts = database.Patterns.GroupBy(pattern => (Total: pattern.Placements.Count + 1, pattern.ClearCount, pattern.Policy))
            .ToDictionary(group => group.Key, group => group.Count());
        var actualCounts = manifest.GetProperty("Counts").EnumerateArray().ToDictionary(item =>
            (Total: item.GetProperty("TotalPieces").GetInt32(), ClearCount: item.GetProperty("ClearCount").GetInt32(),
                Policy: ReadPolicy(item.GetProperty("Policy"))), item => item.GetProperty("Count").GetInt32());
        Require(expectedCounts.Count == actualCounts.Count && expectedCounts.All(pair => actualCounts.GetValueOrDefault(pair.Key) == pair.Value),
            $"Receipt bucket counts differ from actual stored templates: {resource}.");
        return new(database, seeds, sources);
    }

    private static bool MatchesStoredGeometry(TSpinConstructionTemplate pattern, PatternConstructionSeed seed)
    {
        if (pattern.Placements.Count != seed.Placements.Count || pattern.Policy != seed.Policy) return false;
        var sourceTerminal = Mask(seed.Terminal.Cells);
        var sourceAdded = seed.Placements.Aggregate(SearchBitboard.Empty, (mask, piece) => mask | piece.Mask);
        foreach (var reflected in new[] { false, true })
        {
            var localCells = pattern.Terminal.Mask.GetOccupiedCells();
            var dx = seed.Terminal.Cells.Min(cell => cell.X) - localCells.Min(cell => reflected ? pattern.WindowWidth - 1 - cell.X : cell.X);
            var dy = seed.Terminal.Cells.Min(cell => cell.Y) - localCells.Min(cell => cell.Y);
            if (pattern.SourceWindowTouchesFloor && dy != 0 ||
                !Project(pattern.Terminal.Mask, pattern.WindowWidth, reflected, dx, dy, out var terminal) || terminal != sourceTerminal ||
                !pattern.ActualClearRows.Select(row => row + dy).SequenceEqual(seed.ClearRows)) continue;
            if (!Project(pattern.AddedCells, pattern.WindowWidth, reflected, dx, dy, out var added) || added != sourceAdded ||
                !Project(pattern.RequiredExistingSupport, pattern.WindowWidth, reflected, dx, dy, out var existing) ||
                !seed.Board.Occupancy.ContainsAll(existing) ||
                !Project(pattern.RequiredEmpty, pattern.WindowWidth, reflected, dx, dy, out var empty) ||
                empty.Intersects(seed.Board.Occupancy | sourceAdded)) continue;
            if (pattern.Placements.All(piece => Project(piece.Mask, pattern.WindowWidth, reflected, dx, dy, out var mask) &&
                seed.Placements.Any(source => source.Mask == mask && source.IsParking == piece.IsParking &&
                    source.Piece == (reflected ? ReflectKind(piece.Piece) : piece.Piece)))) return true;
        }
        return false;
    }

    // Test-only addressing of normalized payload cells, not a movement or
    // normalization authority. Actual piece geometry/locks come only from Core.
    private static bool Project(SearchBitboard source, int width, bool reflect, int dx, int dy, out SearchBitboard result)
    {
        result = SearchBitboard.Empty;
        foreach (var cell in source.GetOccupiedCells())
        {
            var x = (reflect ? width - 1 - cell.X : cell.X) + dx;
            var y = cell.Y + dy;
            if ((uint)x >= SearchBitboard.Width || (uint)y >= SearchBitboard.Height) return false;
            result = result.WithCell(x, y);
        }
        return true;
    }

    private static CellKind ReflectKind(CellKind piece) => piece switch
    { CellKind.J => CellKind.L, CellKind.L => CellKind.J, CellKind.S => CellKind.Z, CellKind.Z => CellKind.S, _ => piece };
    private static SearchBitboard Mask(IEnumerable<GameplayGridPoint> cells) =>
        cells.Aggregate(SearchBitboard.Empty, (mask, cell) => mask.WithCell(cell.X, cell.Y));
    private static bool SamePose(PlacementPoseEvidence pose, CellKind piece, RotationState rotation, int x, int y) =>
        pose.Piece == piece && pose.Rotation == rotation && pose.OriginX == x && pose.OriginY == y;
    private static IReadOnlyList<int> FullRows(BoardSnapshot board) => Enumerable.Range(0, board.Height)
        .Where(y => Enumerable.Range(0, board.Width).All(x => board.IsOccupied(x, y))).ToArray();
    private static ConstructionPolicy ReadPolicy(JsonElement value) => value.ValueKind == JsonValueKind.String
        ? Enum.Parse<ConstructionPolicy>(value.GetString()!) : (ConstructionPolicy)value.GetInt32();
    private static byte[] ResourceBytes(string resource)
    {
        using var stream = typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(resource)
            ?? throw new InvalidOperationException($"Missing embedded production artifact: {resource}.");
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        return copy.ToArray();
    }
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
    private sealed record Pack(PatternDatabase Database, IReadOnlyDictionary<string, PatternConstructionSeed> Seeds,
        IReadOnlyDictionary<string, string> Sources);

    private sealed class CoreReplayCache
    {
        internal const long ByteLimit = 32L * 1024 * 1024;
        internal const int EntryLimit = 256;
        private readonly ReachableLockEnumerator _core = new();
        private readonly Dictionary<(SearchBitboard, CellKind), Entry> _entries = [];
        private readonly LinkedList<(SearchBitboard, CellKind)> _lru = [];
        private long _bytes;
        internal long Hits { get; private set; }
        internal long Misses { get; private set; }
        internal long States { get; private set; }
        internal long PeakBytes { get; private set; }
        internal int PeakEntries { get; private set; }
        internal ReachabilityEnumeration Get(BoardSnapshot board, SearchBitboard occupancy, CellKind piece)
        {
            // Piece colors do not affect Core movement; the complete occupancy,
            // kind and this fixed rule profile define an exact cache key.
            var key = (occupancy, piece);
            if (_entries.TryGetValue(key, out var cached))
            {
                Hits++;
                _lru.Remove(cached.Node); _lru.AddLast(cached.Node);
                return cached.Result;
            }
            Misses++;
            var result = _core.Enumerate(board, piece, Movement);
            States += result.ReachableStateCount;
            var bytes = 768L + result.Locks.Sum(item => 256L + item.RotationEndEdges.Count * 384L);
            if (bytes > ByteLimit) return result;
            while (_entries.Count >= EntryLimit || _bytes + bytes > ByteLimit)
            {
                var oldest = _lru.First!;
                _bytes -= _entries[oldest.Value].Bytes;
                _entries.Remove(oldest.Value); _lru.RemoveFirst();
            }
            _entries.Add(key, new(result, bytes, _lru.AddLast(key)));
            _bytes += bytes;
            PeakBytes = Math.Max(PeakBytes, _bytes);
            PeakEntries = Math.Max(PeakEntries, _entries.Count);
            return result;
        }
        private sealed record Entry(ReachabilityEnumeration Result, long Bytes, LinkedListNode<(SearchBitboard, CellKind)> Node);
    }
}
