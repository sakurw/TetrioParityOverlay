// The app's decision search without a window, for the T-spin suggestion audit (2026-12-24).
//   run <states.tsv> <out.jsonl> <part> <parts> <milliseconds per position> [variant]
// variant (not the app's settings, for the cause analysis only): noweak = EnableWeakFirstTSpinGeometryPruning off; strict / park2 =
// construction policy StrictRelevant / HeuristicTwoParking; depth7 = no dynamic depth (all depths from the start).
// One LatestDecisionAnalysisCoordinator as in MainWindow (default constructor), requests as LiveDecisionSearchBridge.CreateRequest builds
// them with the app's defaults: profile ReviewUnlimited, ExactOneParking, MITM / pattern database / heuristic portfolio off, at most 7
// pieces, no minimum of lines, default rules, no known axis. Differences from live play: every position is new (no authoritative lock,
// so no reroot), HOLD and the queue are known, and the position stays for the given time whatever the player would do.
// Output per position: every publication (time since Submit, state, what the UI would list) and every plan the search held.
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var (part, parts, budget) = (int.Parse(args[3]), int.Parse(args[4]), int.Parse(args[5]));
var lines = File.ReadLines(args[1]).Where(l => l.Length > 0).Where((_, j) => j % parts == part).ToArray();
var done = File.Exists(args[2]) ? File.ReadLines(args[2]).Select(l => JsonDocument.Parse(l).RootElement.GetProperty("i").GetInt32()).ToHashSet() : [];
using var output = new StreamWriter(args[2], append: true) { AutoFlush = true };
var options = (PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewUnlimited) with
{
    ConstructionPolicy = ConstructionPolicy.ExactOneParking, EnableMitm = false, EnablePatternDatabase = false, PatternDatabasePath = null, EnableHeuristicPortfolio = false,
}).Validate();
var variant = args.Length > 6 ? args[6] : "";
if (variant.Contains("noweak")) options = options with { EnableWeakFirstTSpinGeometryPruning = false };
if (variant.Contains("strict")) options = options with { ConstructionPolicy = ConstructionPolicy.StrictRelevant };
if (variant.Contains("park2")) options = options with { ConstructionPolicy = ConstructionPolicy.HeuristicTwoParking };
if (variant.Contains("depth7")) options = options with { DynamicDepthExpansion = null };
options = options.Validate();
await using var coordinator = new LatestDecisionAnalysisCoordinator();
var gate = new object();
long context = -1;
var clock = new Stopwatch();
List<object> publications = [];
Dictionary<string, object> plans = [];
coordinator.Updated += (_, telemetry) =>
{
    var at = clock.Elapsed.TotalMilliseconds;
    lock (gate)
    {
        if (telemetry.ContextId != context) return;
        var result = telemetry.Result;
        string[] Keys(IEnumerable<RankedTerminalPath> paths) => paths.Select(Keep).ToArray();
        publications.Add(new
        {
            t = Math.Round(at, 1), search = Math.Round(telemetry.Elapsed.TotalMilliseconds, 1), state = telemetry.State.ToString(),
            completeness = result?.Completeness.ToString(), coverage = result?.CoverageStatus.ToString(), reason = telemetry.Reason,
            shown = result is null ? [] : Keys(result.RecommendationCandidates.Select(c => c.BestPath)),
            top = result is null ? [] : Keys(result.TopCandidates.Select(c => c.BestPath)),
            first = result is null ? [] : Keys(result.AllFirstMoves.Select(c => c.BestPath)),
            held = result is null ? [] : Keys(result.VerifiedTerminalPaths),
            ranked = result?.ContinuationRanking is not null,
            terrain = result?.CurrentTSpinTerrain?.HasConstructibleTerrain,
            immediate = result?.Immediate.IsComplete, twoPiece = result?.TwoPiece?.IsComplete, twoPiecePrunedClears = result?.TwoPiece?.IntermediateClearPrunes,
            slices = telemetry.SessionMetrics?.SliceCount, states = telemetry.SessionMetrics?.StructuralStates, ordered = telemetry.SessionMetrics?.OrderedVerifications,
            active = telemetry.SessionMetrics is { } m ? Math.Round(m.ActiveElapsed.TotalMilliseconds, 1) : (double?)null,
            evicted = telemetry.SessionMetrics?.Candidates.EvictedPaths,
            // per depth: pieces, piece-flow plans, goals, goals cut by bounds, line-fill states, structural candidates, ordered candidates, reachable T, done
            layers = result?.LayerMetrics.Select(m => new long[] { m.TotalPieceCount, m.PieceFlowPlans, m.GeneratedGoals, m.GoalsPrunedByBounds ?? -1, m.LineFillStates, m.StructuralCandidates, m.OrderedCandidates, m.ReachableTerminalTs, m.Completed ? 1 : 0 }).ToArray(),
            flowPlans = result?.PieceFlowAnalysis?.Plans.GroupBy(x => x.TotalPieceCount).OrderBy(g => g.Key).Select(g => new[] { g.Key, g.Count() }).ToArray(),
            flowStatus = result?.PieceFlowAnalysis?.Status.ToString(), diagnostic = result?.Diagnostic,
            pruning = telemetry.SessionMetrics?.Pruning.ToString(), buckets = telemetry.SessionMetrics?.Buckets.Count,
        });
    }
};

string Keep(RankedTerminalPath path)
{
    var c = path.Construction;
    var key = c.GameplayPathKey;
    if (!plans.ContainsKey(key))
        plans[key] = new
        {
            k = c.ActualTotalPieceCount, lines = c.ActualClearCount, mini = c.BestClassification == TSpinClassification.Mini, tSetup = path.UsesTAsSetup,
            eligible = TSpinCandidatePublicationPolicy.IsEligible(path), early = c.TerminalKind == OrderedTerminalKind.EarlySetupTSpin, source = path.Provenance.GeneratorKind.ToString(),
            quality = path.Parity.Quality.ToString(), certainty = path.Parity.Certainty.ToString(),
            steps = c.Steps.Select(s => new { p = (int)s.Pose.Piece - (int)CellKind.I, hold = s.UsesHold, parking = s.IsParking, r = (int)s.Pose.Rotation, cells = s.Pose.Cells.Select(g => new[] { g.X, g.Y }).ToArray() }).ToArray(),
        };
    return key;
}

static CellKind Piece(int p) => (CellKind)((int)CellKind.I + p);
long revision = 0;
foreach (var line in lines)
{
    var f = line.Split('\t');
    var index = int.Parse(f[0]);
    if (done.Contains(index)) continue;
    var board = new BoardSnapshot();
    var rows = f[1].Split(',').Select(int.Parse).ToArray();
    for (var y = 0; y < rows.Length; y++) for (var x = 0; x < 10; x++) if ((rows[y] >> x & 1) != 0) board = board.WithCell(x, y, CellKind.Garbage);
    var (current, hold, used) = (int.Parse(f[2]), int.Parse(f[3]), f[4] != "0");
    var next = f[5].Split(',').Select(p => Piece(int.Parse(p))).ToArray();
    revision++;
    var request = new DecisionAnalysisRequest(board, Piece(current), next, hold < 7 ? DecisionHoldKnowledge.KnownPiece : DecisionHoldKnowledge.KnownEmpty,
        hold < 7 ? Piece(hold) : null, !used, 7, revision, Stopwatch.GetTimestamp(), 0, knownEventAxisColumn: null, timeLimit: options.Slice.TimeQuantum,
        structuralBudget: DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget with { MaxVisitedStates = options.Slice.StructuralStateQuantum, MaxResults = options.Slice.StructuralResultQuantum },
        sourceNextTimestampTicks: Stopwatch.GetTimestamp(), persistentSearchOptions: options, authoritativeLock: null, sourceSessionId: 1, minimumLineClearCount: 0);
    lock (gate) { publications = []; plans = []; clock.Restart(); context = coordinator.Submit(request).ContextId; }
    var completed = false;
    while (clock.ElapsedMilliseconds < budget && !completed)
    {
        Thread.Sleep(5);
        lock (gate) completed = publications.Count > 0 && JsonSerializer.Serialize(publications[^1]).Contains("\"state\":\"Completed\"");
    }
    if (completed) Thread.Sleep(150); // the continuation ranking may still re-order what is shown
    string text;
    lock (gate)
    {
        context = -1;
        text = JsonSerializer.Serialize(new { i = index, budget, waited = clock.ElapsedMilliseconds, completed, publications, plans });
    }
    coordinator.Invalidate(7, revision, Stopwatch.GetTimestamp(), "audit: next position");
    output.WriteLine(text);
    Thread.Sleep(30);
}
