// Windowless part of benchmarks/acceptance.py. States: 49-byte records = u16 rows[20], hold (7 = empty), current, next[5], bag left
// after next[4], bag left before next[0].
//   shown <model dir> <states.bin> <out.tsv> <search threads>
//       The value the app shows for a known bag: the same construction as ContinuationProbabilityFeature.LoadEvaluator (search of
//       DisplayFor(1), proof 60 ms on 2 threads, order net from the model folder), one position after the other as in a game.
//       index, P_1..P_5 shown, P_1..P_5 of the search alone, lo_1..lo_5, hi_1..hi_5, milliseconds
//   prove <order net> <states.bin> <out.tsv> <workers> <milliseconds> [table MB] [max n] [file with the state numbers to do]
//       Bounds from a long proof, one thread per worker and a fresh table per state. Lines already in <out> are kept and skipped.
//       index, lo_1..lo_5, hi_1..hi_5, milliseconds
//   display <model dir> <states.tsv> <out.tsv>
//       The display path of the app with its default threads (ContinuationProbabilityFeature.LoadEvaluator, QueueNetContinuationEvaluator):
//       search DisplayFor(number of bag hypotheses), proof 60 ms on 2 threads. Input per line: index, rows[20], current, hold, hold used,
//       next[5], bag before next[0], NEXT windows seen since joining (";" between windows; "-" = bag known). Output: index, hypotheses, shown
//       (0: more than 8 hypotheses or spread over 0.02), mean[5], min[5], max[5], proven[5], cut by the time limit, milliseconds,
//       T-spin metrics present, reliability class[5] (0 proven, 1 settled, 2 approximate, 3 rough, -1 none), low[5], high[5]
using System.Diagnostics;
using System.Globalization;
using TetrioParity.ContinuationRuntime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.BelowNormal;
if (args[0] == "display") return Display(args[1], args[2], args[3]);
var data = File.ReadAllBytes(args[2]);
var states = Enumerable.Range(0, data.Length / 49).Select(i => Read(data.AsSpan(49 * i, 49))).ToArray();
var written = File.Exists(args[3]) ? File.ReadLines(args[3]).Select(l => int.Parse(l.Split('\t')[0])).ToHashSet() : [];
using var output = new StreamWriter(args[3], append: true) { AutoFlush = true };

if (args[0] == "shown")
{
    var search = (ContinuationQueueRootSearch)ContinuationEvaluatorFactory.Load(args[1]);
    search.WarmUp();
    if (search.RulesId != ContinuationProver.RulesId) throw new InvalidOperationException("other rules");
    using var prover = new ContinuationProver(ContinuationQueueRootSearch.LoadOrderNet(args[1]) ?? throw new InvalidDataException("no order net"));
    var proof = new ContinuationProofOptions(BudgetMilliseconds: 60, Threads: 2);
    prover.WarmUp(proof.Threads);
    using var certified = new ContinuationCertifiedEvaluator(search, prover, new ContinuationCertifiedOptions { Proof = proof });
    var options = search.DisplayFor(1) with { Threads = int.Parse(args[4]) };
    Console.WriteLine($"{search.ModelId} {options}");
    for (var i = 0; i < states.Length; i++)
    {
        if (written.Contains(i)) continue;
        var clock = Stopwatch.StartNew();
        var shown = certified.Evaluate(states[i], options, CancellationToken.None);
        var ms = clock.Elapsed.TotalMilliseconds;
        // A proof that is not ready in time is given up by the runtime (TimeoutException): the app then shows the search value, bounds 0..1.
        var bounds = certified.LastProof?.Bounds ?? (certified.LastError is TimeoutException ? Enumerable.Repeat(ContinuationBounds.Unknown, 5).ToArray()
            : throw new InvalidOperationException("proof failed", certified.LastError));
        var raw = search.Evaluate(states[i], options, CancellationToken.None);
        output.WriteLine(string.Join('\t', [$"{i}", .. N(n => shown.Mean[n]), .. N(n => raw.Mean[n]), .. N(n => bounds[n - 1].Lo), .. N(n => bounds[n - 1].Hi), $"{ms:F1}"]));
    }
}
else if (args[0] == "prove")
{
    var net = ContinuationProverOrderNet.Load(args[1]);
    var (workers, budget, megabytes) = (int.Parse(args[4]), double.Parse(args[5]), args.Length > 6 ? int.Parse(args[6]) : 512);
    var maxN = args.Length > 7 ? int.Parse(args[7]) : 5;
    var only = args.Length > 8 ? File.ReadAllText(args[8]).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToHashSet() : null;
    var next = -1;
    var threads = Enumerable.Range(0, workers).Select(_ => new Thread(() =>
    {
        while (true)
        {
            var i = Interlocked.Increment(ref next);
            if (i >= states.Length) return;
            if (written.Contains(i) || only?.Contains(i) == false) continue;
            using var prover = new ContinuationProver(net, megabytes);
            var proof = prover.Prove(states[i], new ContinuationProofOptions(budget, 1, maxN), CancellationToken.None);
            var line = string.Join('\t', [$"{i}", .. N(n => proof.Bounds[n - 1].Lo), .. N(n => proof.Bounds[n - 1].Hi), $"{proof.Elapsed.TotalMilliseconds:F0}"]);
            lock (output) output.WriteLine(line);
        }
    }, 16 << 20)).ToArray();
    foreach (var t in threads) t.Start();
    foreach (var t in threads) t.Join();
}
else throw new ArgumentException(args[0]);
return 0;

static int Display(string model, string input, string outputPath)
{
    var search = (ContinuationQueueRootSearch)ContinuationEvaluatorFactory.Load(model);
    search.WarmUp();
    // NO_ORDER_NET=1: sensitivity check only (that net was trained on positions of every replay, the tested ones included)
    using var prover = new ContinuationProver(Environment.GetEnvironmentVariable("NO_ORDER_NET") == "1" ? null : ContinuationQueueRootSearch.LoadOrderNet(model));
    var proof = new ContinuationProofOptions(BudgetMilliseconds: 60, Threads: 2);
    prover.WarmUp(proof.Threads);
    using var certified = new ContinuationCertifiedEvaluator(search, prover, new ContinuationCertifiedOptions { Proof = proof });
    Console.WriteLine($"{search.ModelId} {search.DisplayFor(1)} | {search.DisplayFor(2)}");
    var reliability = ContinuationReliabilityModel.Load(model);
    using var output = new StreamWriter(outputPath);
    foreach (var line in File.ReadLines(input))
    {
        var f = line.Split('\t');
        int[] Ints(string t) => t.Split(',').Select(int.Parse).ToArray();
        var rows = new ushort[ContinuationValueConstants.RowCount];
        Ints(f[1]).Select(v => (ushort)v).ToArray().CopyTo(rows, 0);
        IReadOnlyList<int> bags = [int.Parse(f[6])];
        if (f[7] != "-")
        {
            var tracker = new SevenBagRemainderTracker();
            tracker.BeginEpoch(SevenBagEpochReason.Recovery, 0);
            var time = 0;
            foreach (var window in f[7].Split(';')) tracker.ObserveNext(Ints(window), ++time);
            bags = tracker.Snapshot.RemainingBeforeNext;
            if (!bags.Contains(int.Parse(f[6]))) throw new InvalidOperationException($"true bag missing at {f[0]}");
        }
        if (bags.Count > search.DisplayFor(2).MaxBagHypotheses)
        {
            output.WriteLine(string.Join('\t', [f[0], $"{bags.Count}", "0", .. Enumerable.Repeat("0", 23), .. Enumerable.Repeat("-1", 15)]));
            continue;
        }
        var request = new ContinuationRootRequest(rows, int.Parse(f[2]), int.Parse(f[3]), f[4] == "1", Ints(f[5]), bags);
        var clock = Stopwatch.StartNew();
        var r = certified.Evaluate(request, search.DisplayFor(bags.Count), CancellationToken.None);
        var ms = clock.Elapsed.TotalMilliseconds;
        if (certified.LastProof is null && certified.LastError is not TimeoutException) throw new InvalidOperationException("proof failed", certified.LastError);
        var trust = reliability?.Estimate(request, r, certified.LastProof);
        var shown = bags.Count == 1 || Enumerable.Range(1, 5).All(n => (double)r.Max[n] - r.Min[n] <= 0.02 + 1e-6);
        output.WriteLine(string.Join('\t', [f[0], $"{bags.Count}", shown ? "1" : "0", .. N(n => r.Mean[n]), .. N(n => r.Min[n]), .. N(n => r.Max[n]),
            .. N(n => certified.LastProof?.IsCertified(n) == true ? 1 : 0), r.IsCut ? "1" : "0", $"{ms:F1}", r.Metrics is null ? "0" : "1",
            .. N(n => trust is null ? -1 : (int)trust[n - 1].Class), .. N(n => trust?[n - 1].Low ?? -1), .. N(n => trust?[n - 1].High ?? -1)]));
    }
    return 0;
}

static IEnumerable<string> N(Func<int, double> value) => Enumerable.Range(1, 5).Select(n => value(n).ToString("R"));

static ContinuationRootRequest Read(ReadOnlySpan<byte> r)
{
    var rows = new ushort[ContinuationValueConstants.RowCount];
    for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(r[(2 * y)..]);
    return new ContinuationRootRequest(rows, r[41], r[40] > 7 ? r[40] - 8 : r[40], r[40] > 7, [r[42], r[43], r[44], r[45], r[46]], [r[48]]);
}
