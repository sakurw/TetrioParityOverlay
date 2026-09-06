using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

internal static class AnytimeCandidateAudit
{
    internal static object AuditPaths(AnytimeScenario scenario, IEnumerable<RankedTerminalPath> paths)
    {
        var cache = new Dictionary<(SearchBoard Board, CellKind Piece, bool Allow180), ReachabilityEnumeration>();
        long bfs = 0, hits = 0, steps = 0;
        var unique = paths.DistinctBy(path => path.GameplayPathKey).ToArray();
        foreach (var path in unique) Audit(scenario, path.GameplayPathKey, path.Rank, cache, ref bfs, ref hits, ref steps);
        return new { UniquePaths = unique.Length, StepsChecked = steps, BfsEnumerations = bfs, CacheHits = hits, FalseCandidates = 0 };
    }
    internal static void Run(BenchmarkOptions options, IReadOnlyList<string> inputs)
    {
        if (inputs.Count == 0) throw new ArgumentException("Supply --audit-input <benchmark.json> at least once.");
        var jsonOptions = new JsonSerializerOptions { Converters = { new JsonStringEnumConverter() } };
        var corpus = AnytimeBenchmarkCorpus.Create().Concat(Hold7SearchCorpus.Create()).ToDictionary(s => s.Id, StringComparer.Ordinal);
        var candidates = new Dictionary<(string Scenario, string Gameplay), ParityRank>();
        var sources = new List<object>();
        foreach (var input in inputs)
        {
            if (new FileInfo(input).Length > 64L * 1024 * 1024) throw new ArgumentException("Audit input exceeds 64 MiB.");
            var bytes = File.ReadAllBytes(input);
            using var document = JsonDocument.Parse(bytes);
            foreach (var entry in document.RootElement.GetProperty("Corpus").EnumerateArray())
            {
                var scenario = corpus[entry.GetProperty("Id").GetString()!];
                if (!entry.GetProperty("BoardRowsBottomUp").EnumerateArray().Select(row => row.GetInt32())
                    .SequenceEqual(Enumerable.Range(0,40).Select(y => (int)scenario.Board.Occupancy.GetRowMask(y))))
                    throw new InvalidOperationException("Audit corpus board differs from the measured board.");
                if (entry.GetProperty("Current").Deserialize<CellKind?>(jsonOptions) != scenario.Flow.CurrentPiece ||
                    !entry.GetProperty("Next").Deserialize<CellKind[]>(jsonOptions)!.SequenceEqual(scenario.Flow.NextQueue) ||
                    entry.GetProperty("Held").Deserialize<CellKind?>(jsonOptions) != scenario.Flow.HeldPiece ||
                    entry.GetProperty("HoldKnowledge").Deserialize<HoldKnowledge>(jsonOptions) != scenario.Flow.HoldKnowledge ||
                    entry.GetProperty("HoldAvailable").GetBoolean() != scenario.Flow.HoldAvailable ||
                    entry.GetProperty("Allow180").GetBoolean() != scenario.Allow180)
                    throw new InvalidOperationException("Audit piece flow or rules differ from the measured context.");
            }
            foreach (var sample in document.RootElement.GetProperty("Samples").EnumerateArray())
            {
                var scenario = sample.GetProperty("ScenarioId").GetString()!;
                var points = sample.TryGetProperty("Checkpoints", out var checkpoints) ? checkpoints.EnumerateArray().ToArray() : [sample];
                foreach (var point in points)
                foreach (var path in point.GetProperty("Paths").EnumerateArray())
                {
                    var key = (scenario, path.GetProperty("GameplayPathKey").GetString()!);
                    var rank = path.GetProperty("Rank").Deserialize<ParityRank>(jsonOptions);
                    if (candidates.TryGetValue(key, out var previous) && previous != rank)
                        throw new InvalidOperationException("Identical measured gameplay has inconsistent ranks.");
                    candidates[key] = rank;
                }
            }
            sources.Add(new { Path = input, Sha256 = Convert.ToHexString(SHA256.HashData(bytes)) });
        }
        var failures = new List<object>();
        var cache = new Dictionary<(SearchBoard Board, CellKind Piece, bool Allow180), ReachabilityEnumeration>();
        long bfsCalls = 0, cacheHits = 0, stepsChecked = 0;
        foreach (var entry in candidates)
        {
            try { Audit(corpus[entry.Key.Scenario], entry.Key.Gameplay, entry.Value, cache, ref bfsCalls, ref cacheHits, ref stepsChecked); }
            catch (InvalidOperationException error) { failures.Add(new { entry.Key.Scenario, entry.Key.Gameplay, Error = error.Message }); }
        }
        var negativeControls = 0;
        if (candidates.Count > 0)
        {
            var probe = candidates.First();
            var split = probe.Key.Gameplay.Split(":rows=",StringSplitOptions.None);
            var turns = split[0].Split('>'); var firstFields = turns[0].Split(':');
            firstFields[4] = "50"; turns[0] = string.Join(':',firstFields);
            var mutatedPose = string.Join('>',turns) + ":rows=" + split[1];
            foreach (var mutation in new[] { (mutatedPose, probe.Value), (split[0] + ":rows=39", probe.Value),
                (probe.Key.Gameplay, probe.Value with { PostSpinHoleCount = probe.Value.PostSpinHoleCount + 1 }) })
            {
                long probeBfs = 0, probeHits = 0, probeSteps = 0;
                var rejected = false;
                try { Audit(corpus[probe.Key.Scenario],mutation.Item1,mutation.Item2,[],ref probeBfs,ref probeHits,ref probeSteps); }
                catch (InvalidOperationException) { rejected = true; }
                Require(rejected,"Candidate audit failed to reject a corrupted pose, clear row or semantic rank.");
                negativeControls++;
            }
        }
        AnytimeBenchmarkOutput.Write(new
        {
            Schema = "tetrio-published-candidate-physics-audit-v1", Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = "Post-measurement audit of every distinct recorded scenario/gameplay path. Independently replay known CURRENT/NEXT/HOLD transitions; " +
                "re-enumerate the Core movement graph at each actual board, simulate every lock, reject intermediate clears, re-evaluate terminal rotation/spin and actual rows, " +
                "then recompute semantic parity/hole rank. This does not call any candidate generator or OrderedConstructionVerifier. " +
                "Uses the shared authoritative Core rules, not an independent implementation of SRS. It validates candidate legality/rank, not construction-scope completeness. " +
                "Audit-only reachability cache uses full board/piece/180 keys and is cleared at 128 entries; no runtime search cache is reused.",
            Sources = sources, UniqueScenarioGameplayPaths = candidates.Count, StepsChecked = stepsChecked,
            BfsEnumerations = bfsCalls, AuditCacheHits = cacheHits, NegativeControlsRejected = negativeControls,
            FalseCandidates = failures.Count, Failures = failures,
        }, options);
        if (failures.Count > 0) Environment.ExitCode = 1;
    }

    private static void Audit(AnytimeScenario scenario, string gameplay, ParityRank expectedRank,
        Dictionary<(SearchBoard Board, CellKind Piece, bool Allow180), ReachabilityEnumeration> cache,
        ref long bfsCalls, ref long cacheHits, ref long stepsChecked)
    {
        var parts = gameplay.Split(":rows=", StringSplitOptions.None);
        Require(parts.Length == 2, "Malformed gameplay key.");
        var rows = parts[1].Split(',').Select(value => int.Parse(value,CultureInfo.InvariantCulture)).ToArray();
        var tokens = parts[0].Split('>');
        var board = scenario.Board;
        CellKind? current = scenario.Flow.CurrentPiece ?? throw new InvalidOperationException("Unknown CURRENT.");
        var held = scenario.Flow.HeldPiece;
        var holdKnown = scenario.Flow.HoldKnowledge;
        var holdAvailable = scenario.Flow.HoldAvailable;
        var nextIndex = 0;
        var terminalPrerequisite = PieceFlowTerminalPrerequisite.None;
        CellKind Next() { Require(nextIndex < scenario.Flow.NextQueue.Count, "Unknown NEXT was consumed."); return scenario.Flow.NextQueue[nextIndex++]; }
        var steps = new List<OrderedPlacementStep>();
        var turns = new List<PieceTurn>();
        for (var index = 0; index < tokens.Length; index++)
        {
            var fields = tokens[index].Split(':');
            Require(fields.Length == 6 && int.Parse(fields[0],CultureInfo.InvariantCulture) == index, "Malformed turn sequence.");
            var hold = Enum.Parse<PieceFlowHoldAction>(fields[1]);
            var piece = Enum.Parse<CellKind>(fields[2]);
            var rotation = Enum.Parse<RotationState>(fields[3]);
            var x = int.Parse(fields[4],CultureInfo.InvariantCulture); var y = int.Parse(fields[5],CultureInfo.InvariantCulture);
            if (hold != PieceFlowHoldAction.None)
            {
                Require(holdAvailable, "HOLD unavailable on actual turn.");
                if (hold == PieceFlowHoldAction.SwapKnownPiece)
                { Require(holdKnown == HoldKnowledge.KnownPiece && held is not null, "Unknown/empty held piece was swapped."); (current,held) = (held!.Value,current); }
                else
                { Require(hold == PieceFlowHoldAction.StoreCurrentAndTakeNext && holdKnown == HoldKnowledge.KnownEmpty, "Incorrect empty-HOLD action."); held = current; holdKnown = HoldKnowledge.KnownPiece; current = Next(); }
            }
            Require(current == piece, "Piece differs from actual NEXT/HOLD order.");
            var cacheKey = (board,piece,scenario.Allow180);
            if (!cache.TryGetValue(cacheKey,out var reachability))
            {
                reachability = new ReachableLockEnumerator().Enumerate(board.ToBoardSnapshot(),piece,AnytimeBenchmarkCorpus.Movement(scenario));
                bfsCalls++;
                if (cache.Count >= 128) cache.Clear();
                cache.Add(cacheKey,reachability);
            }
            else cacheHits++;
            var reachable = reachability.Locks.FirstOrDefault(item => item.Pose.Rotation == rotation && item.Pose.OriginX == x && item.Pose.OriginY == y);
            Require(reachable is not null, "A published placement is not spawn-reachable and grounded.");
            var pose = reachable!.Pose;
            var placedMask = AnytimeBenchmarkCorpus.Mask(pose.Cells);
            Require(!board.Occupancy.Intersects(placedMask),"Lock overlaps the board.");
            stepsChecked++;
            turns.Add(new(index,piece,hold)); steps.Add(new(index,hold,pose,null));
            if (index + 1 < tokens.Length)
            {
                // The shared LockedPlacementSimulator deliberately accepts T only.
                // Setup locks need no collapse because any intermediate full row is forbidden.
                board = new SearchBoard(board.Occupancy | placedMask);
                Require(!board.HasFullRows,"Intermediate line clear.");
                if (nextIndex < scenario.Flow.NextQueue.Count) current = Next();
                else
                {
                    Require(index == tokens.Length - 2 && holdKnown == HoldKnowledge.KnownPiece && held == CellKind.T,
                        "An unknown CURRENT would be consumed before a nonterminal lock.");
                    var terminalFields = tokens[^1].Split(':');
                    Require(terminalFields.Length == 6 && terminalFields[1] == nameof(PieceFlowHoldAction.SwapKnownPiece) &&
                        terminalFields[2] == nameof(CellKind.T), "The unknown fresh turn did not immediately use a known held T.");
                    foreach (var possible in Enum.GetValues<CellKind>().Where(TetrominoGeometry.IsTetromino))
                    {
                        var spawn = new ReachableLockEnumerator().Enumerate(board.ToBoardSnapshot(), possible, AnytimeBenchmarkCorpus.Movement(scenario));
                        bfsCalls++;
                        Require(spawn.Locks.Count > 0, "A possible unknown fresh CURRENT fails the Core spawn check.");
                    }
                    current = null;
                    terminalPrerequisite = PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT;
                }
                holdAvailable = true; continue;
            }
            Require(piece == CellKind.T,"The terminal piece is not T.");
            var simulation = new LockedPlacementSimulator().Simulate(board.ToBoardSnapshot(),piece,
                pose.Cells.Select(cell => new GridPoint(cell.X,cell.Y)).ToArray());
            Require(simulation.IsValid && simulation.AfterBoard is not null, "Invalid terminal lock simulation: " + simulation.Diagnostic);
            Require(piece == CellKind.T && simulation.ClearedRows.SequenceEqual(rows), "Terminal piece or actual clear rows differ.");
            var routes = reachable.RotationEndEdges.Select(edge => new OrderedTSpinRoute(edge,
                new TSpinRuleEvaluator().Evaluate(new TSpinEvaluationRequest(board.ToBoardSnapshot(),pose,true,SpinRuleProfile.TetrioAllMiniPlus,edge.KickEvidence))))
                .Where(route => route.SpinRuleResult.IsSpin).ToArray();
            Require(routes.Length > 0, "No legal terminal rotation witnesses an accepted spin.");
            var mask = AnytimeBenchmarkCorpus.Mask(pose.Cells);
            var plan = new PieceFlowPlan(turns,index,terminalPrerequisite);
            // A neutral proof carrier; this audit does not assert StrictRelevant eligibility.
            var core = new TSpinGoalCore(pose,rows,board.Occupancy,board.Occupancy,mask,SearchBitboard.Empty,board.Occupancy | mask);
            var goal = new TSpinGoal(core,new(0,10,0,40),plan,0,null);
            var verified = new VerifiedOrderedConstruction(OrderedTerminalKind.PlannedGoal,goal,steps,board,routes,simulation);
            var actualRank = new OrderedParityEvaluator().Evaluate(verified).Rank;
            Require(actualRank == expectedRank, $"Recomputed semantic rank differs: expected={expectedRank}, actual={actualRank}.");
        }
    }
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
}
