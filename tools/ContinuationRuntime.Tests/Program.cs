// Console test runner for tools/ContinuationRuntime (same style as the repo's other test projects).
// Usage: TetrioParity.ContinuationRuntime.Tests [--model <weights dir>] [--queue-model <dir>] [--core-dll <TetrioParity.Core.dll>] [--threads 8]
//                                               [--only <text>]
//   --queue-model: benchmarks/export_queue_net.py output for the m5e run4 net. Default: env D1_QUEUE_MODEL_DIR, else
//            benchmarks/results/m2/queue-runtime/m5e-run4-seed0 found the same way. --only runs the tests whose name contains the text
//            ("queue" = everything about the queue-aware net).
//   --model: benchmarks/dump_mlp_weights.py output (mlp.json + layer*.f32). Default: env D1_MODEL_DIR, else
//            benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0-f32 found by walking up from the current directory.
//   --core-dll: optional; checks the literal kick / geometry tables against Core by reflection.
// Exit code 0 = every run test passed (tests that cannot run are reported NOT RUN and are not counted as passed).
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

internal static class Program
{
    private static int _passed, _failed, _notRun;
    private static string _only = "";
    private static readonly List<string> Report = [];

    private static int Main(string[] args)
    {
        var opts = ParseArgs(args);
        var fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures");
        var modelDir = opts.GetValueOrDefault("model") ?? Environment.GetEnvironmentVariable("D1_MODEL_DIR")
            ?? FindUp(Path.Combine("benchmarks", "results", "m2", "m5c2-models", "A_m5c2_final_seed0-f32"));
        var coreDll = opts.GetValueOrDefault("core-dll")
            ?? FindUp(Path.Combine("tools", "EdgeVerify", "bin", "Release", "net9.0", "TetrioParity.Core.dll"));
        var threads = int.Parse(opts.GetValueOrDefault("threads") ?? "8");
        Console.WriteLine($"fixtures={fixtures}");
        Console.WriteLine($"model={(modelDir ?? "(not found)")} coreDll={(coreDll ?? "(not found)")} threads={threads} avxvnni={System.Runtime.Intrinsics.X86.AvxVnni.IsSupported} fma={System.Runtime.Intrinsics.X86.Fma.IsSupported}");

        _only = opts.GetValueOrDefault("only") ?? "";
        ContinuationRootSearch? b8d1 = null;
        Run("T1 features match hand-computed vectors", FeatureTests.FeatureEncoderMatchesReference);
        Run("T2 state key round trip", FeatureTests.KeyRoundTrip);
        Run("T3a I-kick tables pinned (AsTrained vs TetrioCorrected differ only in I L->0 / L->2)", MoveTests.TablesPinned);
        if (coreDll is not null && File.Exists(coreDll)) Run("T3b literal tables vs Core (reflection)", () => MoveTests.TablesMatchCore(coreDll));
        else NotRun("T3b literal tables vs Core (reflection)", "Core dll not found");
        Run("T11 tracker vs brute force (random streams, shifts, stale, mismatches)", TrackerTests.MatchesBruteForce);
        Run("T11 tracker hypothesis maxima (5 seen -> 8, 6 seen -> 7)", TrackerTests.HypothesisMaxima);
        Run("T11 tracker reset, stale observation, TrySeedFirstTurn", TrackerTests.ResetAndSeed);
        Run("T10 model load errors (size, hash, chain, rules id)", LoadTests.LoadErrors);

        if (modelDir is null || !ContinuationValueModel.Exists(modelDir))
        {
            foreach (var t in new[] { "T4", "T5", "T6", "T7", "T8", "T9", "latency" }) NotRun(t, "model directory not found");
        }
        else
        {
            var sw = Stopwatch.StartNew();
            var model = ContinuationValueModel.Load(modelDir);
            Console.WriteLine($"model loaded in {sw.ElapsedMilliseconds} ms: id={model.ModelId} rules={model.RulesId} int8={(model.Int8 is not null)}");
            var search = new ContinuationRootSearch(model, new ContinuationMoveGenerator(ContinuationRulesTable.AsTrainedM5c2));
            b8d1 = search;
            var g = new GoldenTests(search, model, fixtures, threads);
            Run("T4 fp32 b8d1 vs EdgeVerify / Python (546 starts)", g.Fp32RootValuesMatchEdgeVerify);
            Run("T4b fp32 b8d3 vs EdgeVerify (546 starts)", g.Fp32Depth3MatchesEdgeVerify);
            Run("T4c fp32 b8d1 corrected (dead end = 0, default) vs Python rootfix (546 starts)", () => g.Fp32CorrectedMatchesPython(1));
            Run("T4d fp32 b8d3 corrected (dead end = 0, default) vs Python rootfix (546 starts)", () => g.Fp32CorrectedMatchesPython(3));
            if (model.Int8 is not null) Run("T5 int8 b8d1 vs EdgeVerify int8 and vs fp32", g.Int8RootValuesMatchEdgeVerify);
            else NotRun("T5 int8", "AVX-VNNI not available");
            Run("T6 threads 1 / 4 / 8 bit-identical (fp32)", g.ThreadCountDoesNotChangeValues);
            Run("T7 HoldUsed restricts the root only", g.HoldUsedRestrictsRootOnly);
            Run("T8 bag hypotheses averaged", g.BagHypothesesAreAveraged);
            Run("T9 cancellation", g.CancellationIsObserved);
            Run("T10b rules id mismatch refused", () => LoadTests.RulesMismatch(model));
            Run("latency (546 starts, b8d1)", g.Latency);
        }
        RunQueue(opts, fixtures, threads, b8d1);
        RunProver(opts, fixtures);
        return Finish();
    }

    private static void RunQueue(Dictionary<string, string> opts, string fixtures, int threads, ContinuationRootSearch? b8d1)
    {
        var q = new QueueTests(fixtures, threads);
        Run("queue Q1 small nets (mlp / res / row, T-spin counts, two heads, output rules) vs Python", q.TinyNetsMatchPython);
        Run("queue Q2 queue model load errors", q.LoadErrors);
        Run("queue Q12 T-spin counts and look-ahead inputs vs Python (2,000 states)", () => q.MoveFeaturesMatchPython(Path.Combine(fixtures, "queue", "look-states.bin")));
        Run("queue D1 T-spin filter vs the full test", () => DeadlineTests.FilterLosesNoSpin(Path.Combine(fixtures, "queue", "look-states.bin")));
        var look = Path.Combine(fixtures, "queue", "tiny-look");
        Run("queue D2 a late thread is replaced, precise waits", DeadlineTests.LateHelperIsReplaced);
        Run("queue D3 search with a time limit", () => DeadlineTests.ResultInTime(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue D5 P_2 from its own depth", () => DeadlineTests.PairDepthChangesOnlyP2(look, Path.Combine(fixtures, "queue", "tiny-metrics"), Path.Combine(fixtures, "e1-states.bin")));
        if (ContinuationProver.IsSupported) Run("queue D4 proof with a time limit", () => DeadlineTests.ProofInTime(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue V1 mixed shown value: formula, limits, refused entries", () => ShownValueTests.Formula());
        Run("queue V2 mixed shown value in the search", () => ShownValueTests.InTheSearch(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue A1 value after one move, also after HOLD", () => AfterMoveTests.LikeSearchesOfTheNextPositions(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue V5 shift of the shown value vs Python", () => ValueShiftTests.Function(Path.Combine(fixtures, "queue", "value-shift.json")));
        Run("queue V6 shift: entries that are refused, same numbers", () => ValueShiftTests.Entries());
        Run("queue V6b shift of refined values by the number of moves", ValueShiftTests.Refined);
        Run("core C1 store, facts and carry-over, with the slow core", () => CoreTests.Engine(Path.Combine(fixtures, "e1-states.bin")));
        Run("core C2 the three shown ways from the store", () => CoreTests.Selection(Path.Combine(fixtures, "e1-states.bin")));
        Run("core C3 budget", CoreTests.Budget);
        Run("core C4 TSpinCompleteCore against the slow core, unit by unit", () =>
        {
            using var core = new TSpinCompleteCore(8);
            CoreTests.SameUnits(core, Path.Combine(fixtures, "e1-states.bin"), 13, 3);
        });
        Run("core C5 TSpinCompleteCoreA1 against the slow core, unit by unit", () =>
        {
            using var core = new TSpinCompleteCoreA1(8);
            CoreTests.SameUnits(core, Path.Combine(fixtures, "e1-states.bin"), 13, 3);
        });
        Run("core C6 TSpinCompleteCoreA1 against TSpinCompleteCore, 5 placements", () =>
        {
            using var core = new TSpinCompleteCoreA1(8);
            using var known = new TSpinCompleteCore(8);
            CoreTests.SameAs(core, known, Path.Combine(fixtures, "e1-states.bin"), 5, 5);
        });
        Run("core C7 TSpinCompleteCoreA1 cancelled at any moment", () =>
        {
            using var core = new TSpinCompleteCoreA1(4);
            CoreTests.Cancelled(core, Path.Combine(fixtures, "e1-states.bin"));
        });
        Run("core C8 TSpinCompleteCoreA1 with a jumping number of threads", () =>
        {
            using var core = new TSpinCompleteCoreA1(4);
            CoreTests.JumpingBudget(core, Path.Combine(fixtures, "e1-states.bin"), 4);
        });
        Run("core C9 TSpinCompleteCoreA1 gives its memory back", () => CoreTests.GivesMemoryBack(Path.Combine(fixtures, "e1-states.bin")));
        Run("core C10 TSpinCompleteCoreA1 cancels promptly", CoreTests.CancelLatency);
        Run("queue R8 routes: poses with ordinary clears vs both generators", () => RouteTests.Poses(Path.Combine(fixtures, "e1-states.bin")));
        Run("queue R8b routes with a least number of lines", () => RouteTests.LeastLines(Path.Combine(fixtures, "e1-states.bin")));
        Run("queue R9 routes to the first T-spin, replayed", () => RouteTests.Replayed(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue V7a shift: bounds and order", () => ValueShiftTests.Bounds(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue V7 shift with search and proof", () => ValueShiftTests.InTheSearch(look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue V4 wider last step for undecided positions", () => ShownValueTests.WideStep(look, Path.Combine(fixtures, "e1-states.bin")));
        var app = opts.GetValueOrDefault("app-model") ?? FindUp(Path.Combine("benchmarks", "results", "m2", "app-model"));
        Run("queue V3 mixed shown value vs Python (200 positions)", () => ShownValueTests.MatchesPython(Path.Combine(fixtures, "queue", "shown-value.json"), app));
        var trust = Path.Combine(fixtures, "reliability");
        Run("queue R1 reliability vs the Python fit (300 searches)", () => ReliabilityTests.MatchesPython(trust));
        Run("reliability R1b ranges of refined values", () => ReliabilityTests.RefinedRanges(trust));
        Run("queue R2 reliability: cut, bags, HOLD, short NEXT, proof, dead end", () => ReliabilityTests.Cautious(trust));
        Run("queue R3 reliability file: hash and contents", () => ReliabilityTests.LoadErrors(trust));
        Run("queue R4 steps of a real search, time of the estimate", () => ReliabilityTests.OnARealSearch(trust, look, Path.Combine(fixtures, "e1-states.bin")));
        Run("queue Q16 T-spin counts vs the move generator", q.SpinCountsMatchGenerator);
        Run("queue Q13 small net with look-ahead, beam vs Python", () => q.BeamMatchesPython(Path.Combine(fixtures, "queue", "tiny-look"), "tiny-look"));
        var evals = Path.Combine(fixtures, "queue", "tiny-metrics");
        var e1 = Path.Combine(fixtures, "e1-states.bin");
        Run("queue M1 metrics net, outputs vs Python (500 positions)", () => MetricTests.OutputsMatchPython(ContinuationQueueModel.Load(evals), evals));
        Run("queue M2 metrics of the move chosen for P_5 vs Python (39 starts)", () => MetricTests.RootsMatchPython(ContinuationQueueModel.Load(Path.Combine(fixtures, "queue", "tiny-look")), ContinuationQueueModel.Load(evals), e1, evals));
        Run("queue M3 metrics: relations, bags, short NEXT, bounds", () => MetricTests.Relations(ContinuationQueueModel.Load(Path.Combine(fixtures, "queue", "tiny-look")), ContinuationQueueModel.Load(evals), e1));
        Run("queue Q10 int8 layer vs plain integer sums", q.Int8KernelIsExact);
        var dir = opts.GetValueOrDefault("queue-model") ?? Environment.GetEnvironmentVariable("D1_QUEUE_MODEL_DIR")
            ?? FindUp(Path.Combine("benchmarks", "results", "m2", "queue-runtime", "m5e-run4-seed0"));
        if (dir is null || !ContinuationQueueModel.IsQueueModel(dir))
        {
            foreach (var t in new[] { "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q11", "queue latency" }) NotRun(t, "queue model directory not found");
            return;
        }
        var m = ContinuationQueueModel.Load(dir);
        Console.WriteLine($"queue model {m.ModelId} rules={m.RulesId} encoding={m.Manifest.Encoding} int8={m.HasInt8}");
        var beam = Path.Combine(dir, "golden-beam8d3-small-zero.f32");
        if (File.Exists(beam)) Run($"queue Q14 {m.ModelId}, beam vs Python", () => q.BeamMatchesPython(dir, Path.GetFullPath(Path.Combine(dir, "golden"))));
        if (Directory.Exists(Path.Combine(dir, "metrics")) && File.Exists(Path.Combine(dir, "metrics", "golden-roots.f32")))
        {
            var golden = Path.Combine(dir, "metrics", "golden");
            Run($"queue M4 {m.ModelId} with its metrics net vs Python", () =>
            {
                var net = ContinuationQueueModel.Load(Path.Combine(dir, "metrics"), buildInt8: false);
                MetricTests.OutputsMatchPython(net, golden);
                MetricTests.RootsMatchPython(m, net, e1, golden);
            });
        }
        if (opts.GetValueOrDefault("look-states") is { } states) Run("queue Q15 look-ahead inputs vs Python (all states of the file)", () => q.MoveFeaturesMatchPython(states));
        if (m.ModelId == "m5e-run4-seed0") Run("queue Q3 m5e run4 vs Python (modes 0 and 1, 546 starts)", () => q.MatchesPython(m));
        else if (File.Exists(Path.Combine(dir, "golden-mode1-all.f32")))
            Run($"queue Q3 {m.ModelId} vs Python (greedy, one backup, mirror average, 39 starts)", () => q.MatchesM6(m, Path.GetFullPath(Path.Combine(dir, "golden"))));
        else NotRun("queue Q3 model vs Python", $"no golden-*.f32 next to {m.ModelId} (benchmarks/queue_runtime_fixtures.py m6)");
        Run("queue Q4 P_1 >= P_2 >= ... >= P_5 (queue-aware and b8d1)", () => q.ValuesNeverIncreaseInN(m, b8d1));
        Run("queue Q5 bag hypotheses averaged", () => q.BagHypothesesAreAveraged(m));
        Run("queue Q6 threads 1 / 2 / 4 / 6 bit-identical (fp32, int8)", () => q.ThreadsDoNotChangeValues(m));
        if (m.HasInt8) Run("queue Q7 int8 vs fp32", () => q.Int8IsClose(m)); else NotRun("queue Q7 int8", "AVX-VNNI not available");
        Run("queue Q8 beams, hold used, short NEXT, dead ends, refused inputs", () => q.SearchProperties(m));
        Run("queue Q9 hold lock", () => q.HoldLockForcesTheNextPiece(m));
        Run("queue Q11 all bag remainders in one search vs one by one (display options)", () => q.ManyBagsMatchSingleBags(m));
        Run("queue latency (546 starts)", () => q.Latency(m, threads, dir));
    }

    /// <summary>--truth / --order-net: default found by walking up. Without the order net the tests run with the simple move order.</summary>
    private static void RunProver(Dictionary<string, string> opts, string fixtures)
    {
        if (!ContinuationProver.IsSupported) { NotRun("prover", "AVX2 / BMI2 not available"); return; }
        var truth = opts.GetValueOrDefault("truth") ?? FindUp(Path.Combine("benchmarks", "fixtures", "exact-fullboard-truth-v3.json"));
        var order = opts.GetValueOrDefault("order-net") ?? FindUp(Path.Combine("benchmarks", "results", "m2", "exact-fullboard", "order2.f32"));
        Console.WriteLine($"prover: order net {(order is null ? "not found" : Path.GetFileName(order))}");
        var t = new ProverTests(fixtures, truth, order);
        Run("prover P1 moves vs ContinuationMoveGenerator", t.MovesMatchTheGenerator);
        Run("prover P2 waiting certificate played out", t.WaitCertificateHoldsWhenPlayedOut);
        Run("prover P3 vs brute force", t.MatchesBruteForce);
        Run("prover P7 one table for many positions vs a new prover", t.OneTableForManyPositions);
        Run("prover P8 only sure values are certified", t.OnlySureValuesAreCertified);
        if (truth is null)
        {
            foreach (var n in new[] { "prover P4", "prover P5", "prover P6" }) NotRun(n, "truth fixture not found");
            return;
        }
        Run("prover P10 bounds from the arrival of the T", t.TimingBoundsHold);
        Run("prover P4 vs the Rust solver (real boards)", t.MatchesTheRustSolver);
        Run("prover P11 positions after HOLD", t.AfterHold);
        Run("prover P9 proven ones are won when played", t.ProvenOnesAreWonWhenPlayed);
        Run("prover P5 budget, cancellation, bags, short NEXT, reuse, clamping", t.ProverApi);
        Run("prover P6 certified evaluator", t.CertifiedEvaluator);
    }

    private static int Finish()
    {
        Console.WriteLine();
        foreach (var line in Report) Console.WriteLine(line);
        Console.WriteLine($"passed={_passed} failed={_failed} notRun={_notRun}");
        return _failed == 0 ? 0 : 1;
    }

    internal static void Info(string s) => Console.WriteLine("    " + s);

    private static void Run(string name, Action test)
    {
        if (!name.Contains(_only, StringComparison.Ordinal)) return;
        var sw = Stopwatch.StartNew();
        try
        {
            test();
            _passed++;
            Report.Add($"PASS    {name} ({sw.Elapsed.TotalSeconds:F1}s)");
            Console.WriteLine($"PASS    {name}");
        }
        catch (Exception e)
        {
            _failed++;
            Report.Add($"FAIL    {name}: {e.GetType().Name}: {e.Message}");
            Console.WriteLine($"FAIL    {name}: {e}");
        }
    }

    private static void NotRun(string name, string why)
    {
        _notRun++;
        Report.Add($"NOT RUN {name}: {why}");
        Console.WriteLine($"NOT RUN {name}: {why}");
    }

    private static Dictionary<string, string> ParseArgs(string[] args)
    {
        var d = new Dictionary<string, string>();
        for (var i = 0; i + 1 < args.Length; i += 2)
        {
            if (!args[i].StartsWith("--", StringComparison.Ordinal)) throw new ArgumentException($"unexpected argument {args[i]}");
            d[args[i][2..]] = args[i + 1];
        }
        return d;
    }

    private static string? FindUp(string relative)
    {
        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            var dir = new DirectoryInfo(start);
            while (dir is not null)
            {
                var p = Path.Combine(dir.FullName, relative);
                if (File.Exists(p) || Directory.Exists(p)) return p;
                dir = dir.Parent;
            }
        }
        return null;
    }
}

internal static class Assert
{
    public static void True(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    public static void Throws<T>(Action action, string what) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        catch (Exception e) { throw new InvalidOperationException($"{what}: expected {typeof(T).Name}, got {e.GetType().Name}: {e.Message}"); }
        throw new InvalidOperationException($"{what}: expected {typeof(T).Name}, nothing thrown");
    }
}

internal static class FeatureTests
{
    public static void FeatureEncoderMatchesReference()
    {
        var f = new float[ContinuationValueConstants.FeatureCount];
        // empty board, hold empty, full bag
        var rows = new ushort[40];
        ContinuationFeatureEncoder.Encode(rows, 7, 127, f);
        var e = new float[155];
        for (var x = 0; x < 10; x++) e[29 + x] = 1f;      // window row y = -1 is solid
        e[119 + 0] = 1f;                                  // min height 0
        e[139 + 7] = 1f;                                  // hold empty
        for (var p = 0; p < 7; p++) e[147 + p] = 1f;      // bag bits
        e[154] = 1f;                                      // 7 / 7
        Same(e, f, "empty board");

        // column 0: cells at rows 0 and 2 (hole at row 1); column 9: row 0. Hold T (5), bag {I, O} = 1 | 8
        rows = new ushort[40];
        rows[0] = 1 | 1 << 9;
        rows[2] = 1;
        ContinuationFeatureEncoder.Encode(rows, 5, 9, f);
        e = new float[155];
        e[0] = 3 / 20f; e[9] = 1 / 20f;                   // heights
        e[10 + 0] = (0 - 3) / 10f; e[10 + 8] = (1 - 0) / 10f; // diffs h[x+1]-h[x]
        e[19 + 0] = (3 - 2) / 20f;                        // holes column 0
        // min height 0 -> window rows -1..7
        for (var x = 0; x < 10; x++) e[29 + x] = 1f;
        e[39 + 0] = 1f; e[39 + 9] = 1f;                   // row 0
        e[59 + 0] = 1f;                                   // row 2
        e[119 + 0] = 1f;
        e[139 + 5] = 1f;
        e[147 + 0] = 1f; e[147 + 3] = 1f;
        e[154] = 2 / 7f;
        Same(e, f, "column board");

        // flat board of height 3 (rows 0..2 have 9 cells, column 4 empty except row 2 -> hole column 4? no: column 4 empty)
        rows = new ushort[40];
        for (var y = 0; y < 3; y++) rows[y] = 0x3FF & ~(1 << 4);
        ContinuationFeatureEncoder.Encode(rows, 0, 127, f);
        e = new float[155];
        for (var x = 0; x < 10; x++) if (x != 4) e[x] = 3 / 20f;
        e[10 + 3] = -3 / 10f; e[10 + 4] = 3 / 10f;
        // min height 0 (column 4) -> window -1..7
        for (var x = 0; x < 10; x++) e[29 + x] = 1f;
        for (var j = 1; j <= 3; j++) for (var x = 0; x < 10; x++) if (x != 4) e[29 + j * 10 + x] = 1f;
        e[119] = 1f;
        e[139] = 1f;
        for (var p = 0; p < 7; p++) e[147 + p] = 1f;
        e[154] = 1f;
        Same(e, f, "well board");

        // high board: min height 19 -> one-hot index 19, window starts at row 18 and reads 0 above 19
        rows = new ushort[40];
        for (var y = 0; y < 19; y++) rows[y] = 0x3FF;
        rows[19] = 1;
        ContinuationFeatureEncoder.Encode(rows, 7, 64, f);
        Assert.True(f[119 + 19] == 1f && f.Skip(119).Take(20).Sum() == 1f, "min height one-hot 19");
        Assert.True(f.Skip(29).Take(10).All(v => v == 1f), "window row 18 full");
        Assert.True(f[39] == 1f && f.Skip(40).Take(9).All(v => v == 0f), "window row 19");
        Assert.True(f.Skip(49).Take(70).All(v => v == 0f), "window rows above 19 empty");
        Assert.True(f[147 + 6] == 1f && Math.Abs(f[154] - 1 / 7f) < 1e-7, "bag Z only");
    }

    private static void Same(float[] expected, float[] actual, string what)
    {
        for (var i = 0; i < expected.Length; i++)
            Assert.True(expected[i] == actual[i], $"{what}: feature {i} expected {expected[i]} got {actual[i]}");
    }

    public static void KeyRoundTrip()
    {
        var rng = new Random(7);
        var back = new ushort[40];
        for (var t = 0; t < 2000; t++)
        {
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = (ushort)rng.Next(0, 1024);
            int hold = rng.Next(0, 8), bag = rng.Next(1, 128);
            var k = ContinuationStateKey.Make(rows, hold, bag);
            Assert.True(k.Hold == hold && k.Bag == bag, "hold / bag");
            k.Rows(back);
            Assert.True(back.AsSpan().SequenceEqual(rows), "rows");
            var h2 = rng.Next(0, 8);
            var b2 = rng.Next(1, 128);
            var k2 = k.With(h2, b2);
            Assert.True(k2.Hold == h2 && k2.Bag == b2 && k2.Board == k.Board, "With");
            Assert.True(k.Board == ContinuationStateKey.Make(rows, 0, 0), "Board");
        }
    }
}

internal static class MoveTests
{
    public static void TablesPinned()
    {
        for (var p = 0; p < 7; p++)
        for (var from = 0; from < 4; from++)
        for (var to = 0; to < 4; to++)
        {
            var a = ContinuationMoveGenerator.KickOffsets(p, from, to, ContinuationRulesTable.AsTrainedM5c2);
            var b = ContinuationMoveGenerator.KickOffsets(p, from, to, ContinuationRulesTable.TetrioCorrected);
            var special = p == 0 && from == 3 && (to == 0 || to == 2);
            Assert.True(special != a.SequenceEqual(b), $"piece {p} {from}->{to}");
        }
        // swapped rows: as-trained L->0 = TETR.IO L->2 and vice versa
        Assert.True(ContinuationMoveGenerator.ILeftToSpawnAsTrained.SequenceEqual(ContinuationMoveGenerator.ILeftToReverseTetrio), "L->0 swap");
        Assert.True(ContinuationMoveGenerator.ILeftToReverseAsTrained.SequenceEqual(ContinuationMoveGenerator.ILeftToSpawnTetrio), "L->2 swap");
        Assert.True(new ContinuationMoveGenerator(ContinuationRulesTable.AsTrainedM5c2).RulesId == ContinuationValueConstants.RulesIdAsTrainedM5c2, "rules id");
        Assert.True(new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected).RulesId == ContinuationValueConstants.RulesIdTetrioCorrected, "rules id 2");
        // the two tables give different moves on some board (sanity: the switch is live)
        var gA = new ContinuationMoveGenerator(ContinuationRulesTable.AsTrainedM5c2);
        var gB = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
        var rng = new Random(3);
        var differ = false;
        for (var t = 0; t < 3000 && !differ; t++)
        {
            var rows = new ushort[40];
            var h = rng.Next(2, 12);
            for (var y = 0; y < h; y++) rows[y] = (ushort)(rng.Next(0, 1024) & 0x3FF);
            var la = new List<ContinuationMove>();
            var lb = new List<ContinuationMove>();
            gA.Generate(rows, 0, la);
            gB.Generate(rows, 0, lb);
            differ = !la.SequenceEqual(lb);
        }
        Assert.True(differ, "the I tables never changed the moves on 3000 random boards");
    }

    /// <summary>Loads Core by reflection and compares geometry, kick tables (SRS+) and T-spin upgrade offsets.</summary>
    public static void TablesMatchCore(string coreDll)
    {
        var asm = Assembly.LoadFrom(coreDll);
        var cellKind = asm.GetType("TetrioParity.Core.Domain.CellKind", true)!;
        var rotState = asm.GetType("TetrioParity.Core.Gameplay.RotationState", true)!;
        var geom = asm.GetType("TetrioParity.Core.Gameplay.TetrominoGeometry", true)!;
        var provType = asm.GetType("TetrioParity.Core.Gameplay.SrsKickProvider", true)!;
        var variant = asm.GetType("TetrioParity.Core.Gameplay.SrsKickVariant", true)!;
        var provider = Activator.CreateInstance(provType, Enum.Parse(variant, "SrsPlus"))!;
        var getKicks = provType.GetMethod("GetKickAttempts")!;
        var getCells = geom.GetMethod("GetLocalCells", [cellKind, rotState])!;
        string[] names = ["I", "J", "L", "O", "S", "T", "Z"];
        static int Prop(object o, string n) => (int)o.GetType().GetProperty(n)!.GetValue(o)!;
        var coreMatchesAsTrained = true;
        var coreMatchesTetrio = true;
        for (var p = 0; p < 7; p++)
        {
            var kind = Enum.Parse(cellKind, names[p]);
            for (var r = 0; r < 4; r++)
            {
                var cells = ((Array)getCells.Invoke(null, [kind, Enum.ToObject(rotState, r)])!).Cast<object>().Select(c => (Prop(c, "X"), Prop(c, "Y"))).ToArray();
                Assert.True(cells.SequenceEqual(ContinuationMoveGenerator.LocalCells(p, r)), $"cells {names[p]} r{r}");
                foreach (var to in new[] { (r + 1) % 4, (r + 3) % 4, (r + 2) % 4 })
                {
                    var attempts = ((System.Collections.IEnumerable)getKicks.Invoke(provider, [kind, Enum.ToObject(rotState, r), Enum.ToObject(rotState, to)])!)
                        .Cast<object>().ToArray();
                    var offs = attempts.Skip(1).Select(a =>
                    {
                        var off = a.GetType().GetProperty("Offset")!.GetValue(a)!;
                        return (Prop(off, "X"), Prop(off, "Y"));
                    }).ToArray();
                    var ex = attempts.Select(a => (int?)a.GetType().GetProperty("DirectExcludedIndex")!.GetValue(a)).ToArray();
                    Assert.True(ex[0] is null && ex.Skip(1).Select((v, i) => v == i).All(b => b), $"excluded index {names[p]} {r}->{to}");
                    var a1 = ContinuationMoveGenerator.KickOffsets(p, r, to, ContinuationRulesTable.AsTrainedM5c2);
                    var a2 = ContinuationMoveGenerator.KickOffsets(p, r, to, ContinuationRulesTable.TetrioCorrected);
                    if (!offs.SequenceEqual(a1)) coreMatchesAsTrained = false;
                    if (!offs.SequenceEqual(a2)) coreMatchesTetrio = false;
                }
            }
        }
        Program.Info($"Core SRS+ table == AsTrainedM5c2: {coreMatchesAsTrained}; == TetrioCorrected: {coreMatchesTetrio}");
        Assert.True(coreMatchesAsTrained || coreMatchesTetrio, "Core table matches neither pinned table");
        // upgrade offsets
        var spinProfile = asm.GetType("TetrioParity.Core.Gameplay.SpinRuleProfile", true)!;
        var allMiniPlus = spinProfile.GetProperty("TetrioAllMiniPlus")!.GetValue(null)!;
        var rules = ((System.Collections.IEnumerable)spinProfile.GetProperty("UpgradeRules")!.GetValue(allMiniPlus)!).Cast<object>().ToArray();
        var seen = 0;
        foreach (var rule in rules)
        {
            var t = rule.GetType();
            if ((string)t.GetProperty("MovementProfileId")!.GetValue(rule)! != "tetrio:SRS+") continue;
            if ((int)t.GetProperty("DirectExcludedKickIndex")!.GetValue(rule)! != 3) continue;
            var tr = t.GetProperty("Transition")!.GetValue(rule)!;
            var from = Convert.ToInt32(tr.GetType().GetProperty("From")!.GetValue(tr));
            var to = Convert.ToInt32(tr.GetType().GetProperty("To")!.GetValue(tr));
            var off = t.GetProperty("RequiredOffset")!.GetValue(rule)!;
            Assert.True(ContinuationMoveGenerator.UpgradeOffset(from, to) == (Prop(off, "X"), Prop(off, "Y")), $"upgrade {from}->{to}");
            seen++;
        }
        var expected = 0;
        for (var a = 0; a < 4; a++) for (var b = 0; b < 4; b++) if (ContinuationMoveGenerator.UpgradeOffset(a, b) is not null) expected++;
        Assert.True(seen == expected, $"upgrade rule count {seen} vs {expected}");
    }
}

internal static class LoadTests
{
    private static string MakeFakeModel(string dir, int hidden, bool writeModelJson, string rulesId, Func<string, byte[], byte[]>? tamper = null, string? hashOverride = null)
    {
        Directory.CreateDirectory(dir);
        var rng = new Random(11);
        int[] sizes = [155, hidden, 5];
        var layers = new List<string>();
        for (var l = 0; l < 2; l++)
        {
            var w = new float[sizes[l] * sizes[l + 1]];
            var b = new float[sizes[l + 1]];
            for (var i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (var i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            var wb = MemoryMarshal.AsBytes(w.AsSpan()).ToArray();
            var bb = MemoryMarshal.AsBytes(b.AsSpan()).ToArray();
            var wn = $"layer{l}.weight.f32";
            var bn = $"layer{l}.bias.f32";
            var wh = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(wb));
            var bh = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bb));
            if (tamper is not null) { wb = tamper(wn, wb); bb = tamper(bn, bb); }
            File.WriteAllBytes(Path.Combine(dir, wn), wb);
            File.WriteAllBytes(Path.Combine(dir, bn), bb);
            if (hashOverride is not null && l == 0) wh = hashOverride;
            layers.Add($"{{\"in\":{sizes[l]},\"out\":{sizes[l + 1]},\"weight\":\"{wn}\",\"bias\":\"{bn}\",\"weightSha256\":\"{wh}\",\"biasSha256\":\"{bh}\"}}");
        }
        var json = $"{{\"modelId\":\"fake\",\"rulesId\":\"{rulesId}\",\"encoding\":\"A155\",\"source\":\"test\",\"layers\":[{string.Join(",", layers)}]}}";
        File.WriteAllText(Path.Combine(dir, writeModelJson ? "model.json" : "mlp.json"), json);
        return dir;
    }

    public static void LoadErrors()
    {
        var root = Path.Combine(Path.GetTempPath(), "d1-continuation-tests-" + Environment.ProcessId);
        try
        {
            var ok = MakeFakeModel(Path.Combine(root, "ok"), 32, true, ContinuationValueConstants.RulesIdAsTrainedM5c2);
            Assert.True(ContinuationValueModel.Exists(ok), "Exists(ok)");
            var m = ContinuationValueModel.Load(ok);
            Assert.True(m.ModelId == "fake" && m.RulesId == ContinuationValueConstants.RulesIdAsTrainedM5c2, "manifest");
            // fp32 vs int8 on the fake net agree roughly
            var x = new float[7 * 155];
            var rng = new Random(5);
            for (var i = 0; i < x.Length; i++) x[i] = (float)rng.NextDouble();
            var y = new float[7 * 5];
            m.Fp32.Evaluate(x, 7, y, 1);
            Assert.True(y.All(v => v > 0 && v < 1), "sigmoid range");

            var research = MakeFakeModel(Path.Combine(root, "research"), 32, false, "ignored");
            var mr = ContinuationValueModel.Load(research);
            Assert.True(mr.ModelId == "research" && mr.RulesId == ContinuationValueConstants.RulesIdAsTrainedM5c2, "mlp.json fallback");

            var trunc = MakeFakeModel(Path.Combine(root, "trunc"), 32, true, "r", (n, b) => n == "layer1.weight.f32" ? b[..^4] : b);
            Assert.True(!ContinuationValueModel.Exists(trunc), "Exists(trunc)");
            var e1 = Catch(() => ContinuationValueModel.Load(trunc));
            Assert.True(e1 is InvalidDataException && e1.Message.Contains("layer1.weight.f32"), $"size error names the file: {e1?.Message}");

            var badHash = MakeFakeModel(Path.Combine(root, "hash"), 32, true, "r", hashOverride: new string('0', 64));
            var e2 = Catch(() => ContinuationValueModel.Load(badHash));
            Assert.True(e2 is InvalidDataException && e2.Message.Contains("layer0.weight.f32") && e2.Message.Contains("SHA-256"), $"hash error: {e2?.Message}");
            ContinuationValueModel.Load(badHash, new ContinuationModelLoadOptions(VerifyHashes: false));

            var e3 = Catch(() => new ContinuationRootSearch(m, new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected)));
            Assert.True(e3 is InvalidOperationException, "rules id mismatch refused");
        }
        finally
        {
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    public static void RulesMismatch(ContinuationValueModel model)
    {
        Assert.Throws<InvalidOperationException>(() => _ = new ContinuationRootSearch(model, new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected)), "TetrioCorrected generator with m5c2");
    }

    private static Exception? Catch(Action a)
    {
        try { a(); return null; } catch (Exception e) { return e; }
    }
}
