// M2: replays each replay-derived edge with Core (spawn BFS reachability, T-spin rules,
// line clear) through ContinuationReplayVerifier, on the actual board and on the
// canonical K-row board produced by benchmarks/build_replay_edges.py.
// Usage: EdgeVerify <edges.jsonl> <verify.jsonl>
//        EdgeVerify pilot-trans <out.bin> <threads> <limit|0>
//        EdgeVerify pilot-dp <trans.bin> <boards.jsonl> <out.json> <maxN> <boards> <games> <threads>   (see Pilot.cs)
//        EdgeVerify enumstates <maxDepth> <frontierCap> <threads>   (see StateEnumeration.cs)
//        EdgeVerify generate <boards.jsonl> <out.jsonl> <split|all> <maxBoards> <timeoutMs> [shard shards]
//   generate: runs the existing goal-directed T-spin search (no intermediate clears) on each
//   exported replay board and queue and writes its verified terminal paths that use T only at the end.
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Continuation;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

var movement = MovementRuleProfile.TetrioSrsPlus;
var spin = SpinRuleProfile.TetrioAllMiniPlus;
var rules = new ContinuationReplayRules(movement.Id, SrsKickVariant.SrsPlus, movement.Allow180,
    spin.Id, spin.RecognitionRule, spin.MiniPolicy, spin.UpgradeRules.ToArray());
var enumerator = new ReachableLockEnumerator();
var evaluator = new TSpinRuleEvaluator();
if (args.Contains("--fast"))
{
    Pilot.UseFast = true;
    args = args.Where(a => a != "--fast").ToArray();
}
if (args[0] == "band-estimate")
{
    BandEstimate.Run(args[1], int.Parse(args[2]));
    return;
}
if (args[0] == "bag-solve")
{
    Pilot.BagSolve(args[1], args[2], args[3] == "full", args[4], int.Parse(args[5]), int.Parse(args[6]));
    return;
}
if (args[0] == "bag-compare")
{
    Pilot.BagCompare(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]), int.Parse(args[5]));
    return;
}
if (args[0] == "core-search")
{
    Pilot.CoreSearch(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]));
    return;
}
if (args[0] == "export-layers")
{
    Pilot.ExportLayers(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]));
    return;
}
if (args[0] == "export-values")
{
    Pilot.ExportValues(args[1], args[2], args[3], args[4], int.Parse(args[5]), int.Parse(args[6]));
    return;
}
if (args[0] == "bag-compress")
{
    Pilot.BagCompress(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]));
    return;
}
if (args[0] == "preview-value")
{
    Pilot.PreviewValue(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]));
    return;
}
if (args[0] == "queue-cost")
{
    Pilot.QueueCost(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]));
    return;
}
if (args[0] == "path-check")
{
    PathCheck.Run(args[1], args[2], int.Parse(args[3]));
    return;
}
if (args[0] == "chance-eval")
{
    Pilot.ChanceEval(args[1], args[2], args[3], int.Parse(args[4]));
    return;
}
if (args[0] == "pn-compare")
{
    Pilot.PnCompare(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]));
    return;
}
if (args[0] == "fast-check")
{
    FastCheck.Run(args[1], args[2], int.Parse(args[3]));
    return;
}
if (args[0] == "fastreach-diff")
{
    FastReachDiff.Run(args[1], int.Parse(args[2]), int.Parse(args[3]), args.Length > 4 ? int.Parse(args[4]) : 20261214, args.Length > 5 ? int.Parse(args[5]) : 0);
    return;
}
if (args[0] is "ikick-boards" or "ikick-pilot")
{
    if (args[0] == "ikick-boards") Pilot.IKickBoards(args[1], int.Parse(args[2]), int.Parse(args[3]), int.Parse(args[4]), args[5]);
    else Pilot.IKickPilot(args[1], int.Parse(args[2]), args[3]);
    return;
}
if (args[0] == "fullboard-verify")
{
    Pilot.FullBoardVerify(args[1], int.Parse(args[2]), int.Parse(args[3]));
    return;
}
if (args[0] is "fullboard-verify2" or "abstract-compare")
{
    if (args[0] == "fullboard-verify2") Pilot.FullBoardVerify2(args[1], int.Parse(args[2]), int.Parse(args[3]));
    else Pilot.AbstractCompare(args[1], args[2]);
    return;
}
if (args[0] is "pilot-trans-full" or "pilot-full-compare")
{
    if (args[0] == "pilot-trans-full") Pilot.TransitionsFull(args[1], int.Parse(args[2]), args[3]);
    else Pilot.PilotFullCompare(args[1], args[2], args[3], args[4], int.Parse(args[5]), int.Parse(args[6]));
    return;
}
if (args[0] == "tspin-floor-check")
{
    Pilot.TSpinFloorCheck(args[1], int.Parse(args[2]), int.Parse(args[3]), int.Parse(args[4]));
    return;
}
if (args[0] == "fullboard-sample")
{
    Pilot.FullBoardSample(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]));
    return;
}
if (args[0] == "fullboard-expand")
{
    Pilot.FullBoardExpand(args[1], args[2], int.Parse(args[3]));
    return;
}
if (args[0] == "pilot-trans")
{
    Pilot.Transitions(args[1], int.Parse(args[2]), int.Parse(args[3]));
    return;
}
if (args[0] == "pilot-bellman")
{
    Pilot.Bellman(args[1], int.Parse(args[2]));
    return;
}
if (args[0] == "pilot-check")
{
    Pilot.Check(args[1], int.Parse(args[2]), int.Parse(args[3]));
    return;
}
if (args[0] == "pilot-dp")
{
    Pilot.SolveAndValidate(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]));
    return;
}
if (args[0] == "next-info")
{
    // next-info <trans.bin> <maxBump> <kMax> <maxN> <startsJson> <out.json> <threads> <memGB> [store auto|f32|u16] [mcGames] [refLayersDir|-] [heights] [qcheckK] [lookaheadJson|-] [kMin]
    Pilot.NextInfo(args[1], int.Parse(args[2]), int.Parse(args[3]), int.Parse(args[4]), args[5], args[6], int.Parse(args[7]), double.Parse(args[8], System.Globalization.CultureInfo.InvariantCulture),
        args.Length > 9 ? args[9] : "auto", args.Length > 10 ? int.Parse(args[10]) : 64, args.Length > 11 ? args[11] : "-",
        args.Length > 12 ? int.Parse(args[12]) : 20, args.Length > 13 ? int.Parse(args[13]) : 1, args.Length > 14 && args[14] != "-" ? args[14] : null, args.Length > 15 ? int.Parse(args[15]) : 0);
    return;
}
if (args[0] == "pilot-v5") { Pilot.PilotV5(args); return; }
if (args[0] == "pilot-mc-la")
{
    PilotMcLookaheadCommand.Run(args);
    return;
}

if (args[0] == "pilot-mc")
{
    Pilot.McValidate(args[1], args[2], args[3], FullAbstraction(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]), int.Parse(args[8]));
    return;
}
if (args[0] == "bag-mc")
{
    Pilot.BagMc(args[1], args[2], args[3], FullAbstraction(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]), int.Parse(args[8]),
        args.Length > 9 ? args[9] switch { "any" => false, "exact" => true, _ => throw new ArgumentException($"moves must be any|exact: {args[9]}") } : false,
        args.Length > 10 ? args[10] switch { "tallest" => false, "vary" => true, _ => throw new ArgumentException($"filler must be tallest|vary: {args[10]}") } : false);
    return;
}
if (args[0] == "bag-mc-diverge")
{
    Pilot.BagMcDiverge(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]));
    return;
}
if (args[0] == "below-min-study")
{
    Pilot.BelowMinStudy(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]), int.Parse(args[8]));
    return;
}
if (args[0] == "k1-proto")
{
    Pilot.K1Proto(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]), int.Parse(args[7]), double.Parse(args[8], System.Globalization.CultureInfo.InvariantCulture),
        args.Length > 9 ? int.Parse(args[9]) : 10);
    return;
}
if (args[0] == "enumstates")
{
    StateEnumeration.Run(int.Parse(args[1]), int.Parse(args[2]), int.Parse(args[3]));
    return;
}
if (args[0] == "m5c-qcheck")
{
    M5cRuntime.QCheck(args[1], args[2], int.Parse(args[3]), args.Length > 4 ? args[4] : null);
    return;
}
if (args[0] == "m5c-e1root")
{
    M5cRuntime.E1Root(args);
    return;
}
if (args[0] == "m5c-bench")
{
    M5cRuntime.Bench(args);
    return;
}
if (args[0] is "m5c-eval" or "m5c-search")
{
    if (args[0] == "m5c-eval") M5cRuntime.Eval(args[1], args[2], args[3], int.Parse(args[4]));
    else M5cRuntime.Search(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]), int.Parse(args[6]),
        args[7] == "max" ? int.MaxValue : int.Parse(args[7]), args[8] == "max" ? int.MaxValue : int.Parse(args[8]), args.Length > 9 ? args[9] : null);
    return;
}
if (args[0] == "runtime-search")
{
    RuntimeSearch.Run(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]));
    return;
}
if (args[0] == "runtime-search-bag")
{
    if (args.Length > 7 && args[5] == "leafcheck") RuntimeSearchBag.DumpLeaves(args[1], args[2], args[6], args[7]);
    else RuntimeSearchBag.Run(args[1], args[2], int.Parse(args[3]), int.Parse(args[4]));
    return;
}
if (args[0].StartsWith("ub-") && Pilot.UbDispatch(args)) return; // G5 upper bounds (UpperBound.cs)
if (args[0] == "generate")
{
    Generate(args[1], args[2], args[3], int.Parse(args[4]), int.Parse(args[5]),
        args.Length > 7 ? int.Parse(args[6]) : 0, args.Length > 7 ? int.Parse(args[7]) : 1);
    return;
}

if (!File.Exists(args[0]))
{
    // unknown subcommand (e.g. a stale build): never open args[1] for writing, it may be an input file
    Console.Error.WriteLine($"unknown command or missing input: {args[0]}");
    Environment.Exit(2);
}
using var output = new StreamWriter(args[1]);
var counts = new Dictionary<string, int>();
foreach (var line in File.ReadLines(args[0]))
{
    var edge = JsonNode.Parse(line)!;
    var expected = edge["mini"]!.GetValue<bool>() ? TSpinClassification.Mini : TSpinClassification.Full;
    var actual = Check(edge["actual"]!, expected);
    var canon = edge["canon"]!["ok"]!.GetValue<bool>() ? Check(edge["canon"]!, expected) : null;
    Count("actual:" + actual);
    if (canon is not null) Count("canon:" + canon);
    output.WriteLine(JsonSerializer.Serialize(new { id = edge["id"]!.GetValue<int>(), actual, canon }));
}

foreach (var (key, value) in counts.OrderBy(pair => pair.Key)) Console.WriteLine($"{key} {value}");
return;

void Generate(string boardsPath, string outPath, string split, int maxBoards, int timeoutMs, int shard, int shards)
{
    var terrain = new DirectTerrainEvaluator();
    var search = new GoalDirectedTSpinSearch(currentTerrainEvaluator: terrain);
    using var writer = new StreamWriter(outPath);
    var boards = 0;
    long requests = 0, timeouts = 0, witnesses = 0;
    var clock = Stopwatch.StartNew();
    foreach (var line in File.ReadLines(boardsPath))
    {
        var item = JsonNode.Parse(line)!;
        if (split != "all" && item["split"]!.GetValue<string>() != split) continue;
        if (item["bid"]!.GetValue<int>() % shards != shard) continue;
        if (boards++ >= maxBoards) break;
        var board = SearchBoard.FromBoardSnapshot(Board(Rows(item["rows"]!)));
        foreach (var queue in item["queues"]!.AsArray().Select(q => q!.GetValue<string>()))
        {
            requests++;
            var request = new GoalDirectedSearchRequest(board,
                new PieceFlowInput(Piece(queue[..1]), queue[1..].Select(c => Piece(c.ToString()))),
                movement, spin, timeLimit: TimeSpan.FromMilliseconds(timeoutMs));
            using var cancel = new CancellationTokenSource(TimeSpan.FromMilliseconds(timeoutMs * 2));
            var started = clock.Elapsed;
            IReadOnlyCollection<RankedTerminalPath> paths = [];
            try
            {
                paths = search.Search(request, cancel.Token).VerifiedTerminalPaths;
            }
            catch (OperationCanceledException)
            {
                timeouts++;
            }
            var ms = (int)(clock.Elapsed - started).TotalMilliseconds;
            foreach (var path in paths)
            {
                var c = path.Construction;
                if (path.UsesTAsSetup || c.Simulation.AfterBoard is null) continue;
                witnesses++;
                writer.WriteLine(JsonSerializer.Serialize(new
                {
                    bid = item["bid"]!.GetValue<int>(), queue,
                    to = Enumerable.Range(0, 40).Select(SearchBoard.FromBoardSnapshot(c.Simulation.AfterBoard).GetRowMask).ToArray(),
                    mini = c.BestClassification == TSpinClassification.Mini, lines = c.ActualClearCount,
                    pieces = string.Concat(c.Steps.Select(step => step.Pose.Piece.ToString().ToLowerInvariant())),
                    ms,
                }));
            }
        }
        if (boards % 50 == 0)
            Console.WriteLine($"boards={boards} requests={requests} timeouts={timeouts} witnesses={witnesses} elapsed={clock.Elapsed.TotalSeconds:F0}s");
    }
    Console.WriteLine($"done boards={Math.Min(boards, maxBoards)} requests={requests} timeouts={timeouts} witnesses={witnesses} elapsed={clock.Elapsed.TotalSeconds:F0}s");
}

void Count(string key) => counts[key] = counts.GetValueOrDefault(key) + 1;

string Check(JsonNode side, TSpinClassification expected)
{
    var fromRows = Rows(side["from"]!);
    var board = Board(fromRows);
    var setups = new List<ContinuationReplayPlacement>();
    foreach (var setup in side["setups"]!.AsArray())
    {
        var piece = Piece(setup!["p"]!.GetValue<string>());
        var cells = Cells(setup["cells"]!);
        var pose = enumerator.Enumerate(board, piece, movement).Locks
            .FirstOrDefault(item => SameCells(item.Pose.Cells, cells));
        if (pose is null) return "UnreachableSetup";
        setups.Add(ContinuationReplayPlacement.FromPose(pose.Pose));
        foreach (var cell in pose.Pose.Cells) board = board.WithCell(cell.X, cell.Y, piece);
    }

    var tCells = Cells(side["t"]!);
    var terminal = enumerator.Enumerate(board, CellKind.T, movement).Locks
        .FirstOrDefault(item => SameCells(item.Pose.Cells, tCells));
    if (terminal is null) return "UnreachableTerminal";
    var routes = terminal.RotationEndEdges
        .Select(edge => (Edge: edge, Spin: evaluator.Evaluate(
            new TSpinEvaluationRequest(board, terminal.Pose, true, spin, edge.KickEvidence))))
        .Where(route => route.Spin.IsRuleSupported && route.Spin.IsSpin).ToArray();
    if (routes.Length == 0) return "CoreNotSpin";
    var best = routes.Any(route => route.Spin.Classification == TSpinClassification.Full)
        ? TSpinClassification.Full : TSpinClassification.Mini;
    if (best != expected) return $"CoreSays{best}";
    var rotation = ContinuationReplayRotation.FromEdge(routes.First(route => route.Spin.Classification == best).Edge);
    var evidence = new ContinuationReplayEvidence(ContinuationReplayEvidence.CurrentVersion, fromRows,
        Rows(side["to"]!), setups.ToArray(), ContinuationReplayPlacement.FromPose(terminal.Pose), rules,
        rotation, side["cleared"]!.AsArray().Select(y => y!.GetValue<int>()).ToArray(), expected);
    var result = ContinuationReplayVerifier.Verify(evidence);
    return result.IsValid ? "Ok" : result.Failure ?? "Unknown";
}

static ushort[] Rows(JsonNode node) => node.AsArray().Select(value => (ushort)value!.GetValue<int>()).ToArray();

static HashSet<(int, int)> Cells(JsonNode node) =>
    node.AsArray().Select(cell => (cell![0]!.GetValue<int>(), cell[1]!.GetValue<int>())).ToHashSet();

static bool SameCells(IReadOnlyList<GameplayGridPoint> pose, HashSet<(int, int)> cells) =>
    pose.Count == cells.Count && pose.All(cell => cells.Contains((cell.X, cell.Y)));

static BoardSnapshot Board(ushort[] rows)
{
    var board = new BoardSnapshot();
    for (var y = 0; y < rows.Length; y++)
    for (var x = 0; x < 10; x++)
        if ((rows[y] & (1 << x)) != 0) board = board.WithCell(x, y, CellKind.Garbage);
    return board;
}

// abstraction argument: only the literal values are accepted (anything else used to select Abstract silently)
static bool FullAbstraction(string value) => value switch
{
    "full" => true,
    "abstract" => false,
    _ => throw new ArgumentException($"abstraction must be full|abstract: {value}"),
};

static CellKind Piece(string name) => name switch
{
    "i" => CellKind.I, "j" => CellKind.J, "l" => CellKind.L, "o" => CellKind.O,
    "s" => CellKind.S, "t" => CellKind.T, "z" => CellKind.Z,
    _ => throw new InvalidDataException(name),
};
