// Measurements of ContinuationProver (docs/RUNTIME_PROVER_20261222.md).
//   prover-solve <states.bin> <out.tsv> [--threads 1] [--ms 1000] [--n 3] [--table <MB>] [--id 0] [--order <net.f32>]
//        single worker per state on an empty table, same lines as `exact_fullboard solve`, so its scripts can compare them.
//        --id: which thread of the prover (0 whole window, 1 / 3 lazy with 1 / 2 pieces known)
//   prover-budget <states.bin> <out.json> [--budgets 20,60,100,300] [--threads 4] [--n 5] [--order <net.f32>] [--count N]
//        ContinuationProver.Prove on an empty table: share of exact values, of proven 1 and 0, and mean width per budget and P_n
//   prover-each <states.bin> <out.tsv> [--budgets 20,60,80] [--threads 4] [--n 5] [--order <net.f32>]
//        the same calls, one line per state and budget: index ms, lo hi of P_1..P_3, nodes, elapsed ms
//   prover-lemma <boards.bin> <out.tsv> [--ms 5000] [--n 3] [--threads 5] [--table <MB>] [--stages ahead:budget,...] [--order <net.f32>]
//        proofs of "P_n = 1 for any queue"; records as above, bag = set before the first piece, pieces ignored.
//        Lines: index n proven nodes seconds. prover-budget --lemmas <path without .bin / .tsv> puts them into the table first
//   prover-net <states.bin> <values.tsv> <out.json> --model <queue model dir> [--budgets ...] [--threads 4] [--order <net.f32>]
//        (--dump <path>: also the values; --app 0: without the last part, which uses the threads of both at once)
//        display values of the net search (and the time of ContinuationCertifiedEvaluator) against the exact values of prover-solve, before and after clamping into the bounds
//   prover-live <boards_full.jsonl> <out.json> [--rounds 40] [--turns 15] [--ms 60] [--threads 4] [--ponder 2] [--order <net.f32>]
//        consecutive decisions of recorded rounds at their recorded pace: empty table, table kept, table kept + Ponder in between
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

internal static class ProverBench
{
    /// <summary>48-byte records of benchmarks/exact_fullboard: 20 x u16 rows, hold (+ 8 = locked), 6 pieces, bag left after them.</summary>
    internal static List<ProverState> ReadStates(string path)
    {
        var raw = File.ReadAllBytes(path);
        var list = new List<ProverState>();
        var rows = new ushort[20];
        for (var at = 0; at + 48 <= raw.Length; at += 48)
        {
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(raw, at + 2 * y);
            uint w = 0;
            for (var i = 0; i < 6; i++) w |= (uint)raw[at + 41 + i] << 4 * i;
            list.Add(new ProverState { Board = ProverBoard.FromRows(rows), Hold = raw[at + 40], Window = w, Bag = raw[at + 47] });
        }
        return list;
    }

    internal static string? Text(string[] a, string name)
    {
        var i = Array.IndexOf(a, name);
        return i >= 0 ? a[i + 1] : null;
    }

    public static int Run(string[] a) => a[0] switch
    {
        "prover-solve" => Solve(a),
        "prover-budget" => Budget(a),
        "prover-each" => Each(a),
        "prover-lemma" => Lemma(a),
        "prover-net" => Net(a),
        "prover-live" => Live(a),
        _ => throw new ArgumentException(a[0]),
    };

    private static int Solve(string[] a)
    {
        var states = ReadStates(a[1]);
        var ms = double.Parse(Text(a, "--ms") ?? "1000", CultureInfo.InvariantCulture);
        var maxN = int.Parse(Text(a, "--n") ?? "3");
        var threads = int.Parse(Text(a, "--threads") ?? "1");
        var plain = Text(a, "--plain") == "1";
        var id = int.Parse(Text(a, "--id") ?? "0");
        var net = Text(a, "--order") is { } p ? ContinuationProverOrderNet.Load(p) : null;
        var lines = new string[states.Count];
        var next = -1;
        long nodes = 0;
        var all = Stopwatch.StartNew();
        Task.WaitAll(Enumerable.Range(0, threads).Select(_ => Task.Factory.StartNew(() =>
        {
            var table = new ProverTable(int.Parse(Text(a, "--table") ?? "256"));
            var w = new ProverWorker(table, net, id) { Plain = plain, Refute = Text(a, "--refute") == "1" };
            while (true)
            {
                var i = Interlocked.Increment(ref next);
                if (i >= states.Count) break;
                table.Clear();
                var cap = 1.0;
                var text = "";
                for (var n = 1; n <= maxN; n++)
                {
                    var (from, t) = (w.Nodes, Stopwatch.GetTimestamp());
                    var stop = new ProverStop(t + (long)(ms / 1000 * Stopwatch.Frequency), CancellationToken.None);
                    var (lo, hi) = w.Solve(states[i], n, stop);
                    cap = Math.Min(cap, hi);
                    var s = Stopwatch.GetElapsedTime(t).TotalSeconds;
                    text += string.Create(CultureInfo.InvariantCulture, $"{i}\t{n}\t{lo:F7}\t{cap:F7}\t{w.Nodes - from}\t0\t0\t{s:F4}\t{(hi - lo <= 1e-4 ? "exact" : "open")}\t0\t0\n");
                }
                lines[i] = text + $"{i}\tend\n";
            }
            Interlocked.Add(ref nodes, w.Nodes);
        }, TaskCreationOptions.LongRunning)).ToArray());
        File.WriteAllText(a[2], string.Concat(lines));
        Console.WriteLine($"{states.Count} states, {nodes} nodes, {nodes / all.Elapsed.TotalSeconds / threads / 1000:F0}k nodes/s per thread");
        return 0;
    }

    internal static ContinuationRootRequest Request(in ProverState s)
    {
        var rows = new ushort[ContinuationValueConstants.RowCount];
        ProverBoard.ToRows(s.Board, rows);
        var (window, left) = (s.Window, s.Bag);
        var next = Enumerable.Range(1, 5).Select(i => (int)(window >> 4 * i & 7)).ToArray();
        // bag set before NEXT 1 from the set after NEXT 5
        var bag = Enumerable.Range(1, 127).First(g => ContinuationRootRequest.IsConsistent(g, next) && next.Aggregate(g, ContinuationQueueModel.BagAfter) == left);
        return new ContinuationRootRequest(rows, (int)(window & 7), s.Hold & 7, s.Hold > 7, next, [bag]);
    }

    private static int Budget(string[] a)
    {
        var lemmas = new List<(ProverState S, int N)>();
        if (Text(a, "--lemmas") is { } lp)
        {
            var from = ReadStates(lp + ".bin");
            foreach (var l in File.ReadLines(lp + ".tsv")) { var f = l.Split('\t'); if (f[2] == "1" && int.Parse(f[1]) > 1) lemmas.Add((from[int.Parse(f[0])], int.Parse(f[1]))); }
            Console.WriteLine($"{lemmas.Count} lemmas");
        }
        var states = ReadStates(a[1]);
        states = states.Take(int.Parse(Text(a, "--count") ?? "1000000")).ToList();
        var maxN = int.Parse(Text(a, "--n") ?? "5");
        var threads = int.Parse(Text(a, "--threads") ?? "4");
        var net = Text(a, "--order") is { } p ? ContinuationProverOrderNet.Load(p) : null;
        using var prover = new ContinuationProver(net);
        var requests = states.Select(x => Request(x)).ToList();
        prover.WarmUp(threads);
        var json = new JsonArray();
        void AddLemmas()
        {
            foreach (var (s, n) in lemmas) { var b = s.Board; ProverWorker.AddLemma(prover.Table, ref b, s.Hold, n, s.Bag); }
        }
        foreach (var ms in (Text(a, "--budgets") ?? "20,60,100,300").Split(',').Select(x => double.Parse(x, CultureInfo.InvariantCulture)))
        {
            var proofs = new List<ContinuationProof>();
            foreach (var r in requests)
            {
                prover.Clear();
                AddLemmas();
                proofs.Add(prover.Prove(r, new ContinuationProofOptions(ms, threads, maxN), CancellationToken.None));
            }
            var times = proofs.Select(x => x.Elapsed.TotalMilliseconds).Order().ToArray();
            var o = new JsonObject { ["budgetMs"] = ms, ["threads"] = threads, ["states"] = proofs.Count, ["medianMs"] = Math.Round(times[times.Length / 2], 1), ["p95Ms"] = Math.Round(times[times.Length * 95 / 100], 1), ["maxMs"] = Math.Round(times[^1], 1) };
            Add("exact", b => b.IsExact ? 1 : 0);
            Add("one", b => b.IsOne ? 1 : 0);
            Add("zero", b => b.IsZero ? 1 : 0);
            Add("below1", b => b.Hi < 1 ? 1 : 0);
            Add("meanLo", b => b.Lo);
            Add("meanHi", b => b.Hi);
            Console.WriteLine(o.ToJsonString());
            json.Add(o);

            void Add(string name, Func<ContinuationBounds, double> f) =>
                o[name] = new JsonArray(Enumerable.Range(0, 5).Select(n => (JsonNode)Math.Round(proofs.Average(x => f(x.Bounds[n])), 4)).ToArray());
        }
        File.WriteAllText(a[2], json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return 0;
    }

    private static int Net(string[] a)
    {
        var states = ReadStates(a[1]);
        var threads = int.Parse(Text(a, "--threads") ?? "4");
        var truth = Enumerable.Range(0, states.Count).Select(_ => new double?[5]).ToArray();
        foreach (var line in File.ReadLines(a[2]))
        {
            var f = line.Split('\t');
            if (f[1] == "end" || double.Parse(f[3], CultureInfo.InvariantCulture) - double.Parse(f[2], CultureInfo.InvariantCulture) > 1e-4) continue;
            if (int.Parse(f[0]) < truth.Length) truth[int.Parse(f[0])][int.Parse(f[1]) - 1] = double.Parse(f[2], CultureInfo.InvariantCulture);
        }
        var search = ContinuationQueueRootSearch.Load(Text(a, "--model")!);
        var options = search.DisplayFor(1);
        search.WarmUp();
        using var prover = new ContinuationProver(Text(a, "--order") is { } p ? ContinuationProverOrderNet.Load(p) : null);
        var requests = states.Select(x => Request(x)).ToList();
        var alone = new List<double>();
        var plain = requests.Select(r =>
        {
            var sw = Stopwatch.StartNew();
            var v = search.Evaluate(r, options, CancellationToken.None).Mean;
            alone.Add(sw.Elapsed.TotalMilliseconds);
            return v;
        }).ToList();
        var json = new JsonObject { ["model"] = search.ModelId, ["options"] = options.ToString() };
        Add("net", plain);
        prover.WarmUp(threads);
        foreach (var ms in (Text(a, "--budgets") ?? "20,60,100,300").Split(',').Select(x => double.Parse(x, CultureInfo.InvariantCulture)))
            Add($"clamped {ms} ms", requests.Select((r, i) =>
            {
                prover.Clear();
                return prover.Prove(r, new ContinuationProofOptions(ms, threads), CancellationToken.None).Clamp(plain[i]);
            }).ToList());
        // the call of the app: net search and proof at the same time
        prover.Clear();
        if (Text(a, "--app") != "0")
        using (var app = new ContinuationCertifiedEvaluator(search, prover))
        {
            var time = new List<double>();
            Add("app", requests.Select(r =>
            {
                var sw = Stopwatch.StartNew();
                var v = app.Evaluate(r, options, CancellationToken.None).Mean;
                time.Add(sw.Elapsed.TotalMilliseconds);
                return v;
            }).ToList());
            foreach (var (name, t) in new[] { ("netMs", alone), ("appMs", time) })
            {
                t.Sort();
                json[name] = new JsonObject { ["median"] = Math.Round(t[t.Count / 2], 1), ["p95"] = Math.Round(t[t.Count * 95 / 100], 1), ["max"] = Math.Round(t[^1], 1) };
                Console.WriteLine(name + json[name]!.ToJsonString());
            }
        }
        File.WriteAllText(a[3], json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return 0;

        void Add(string name, List<ContinuationProbabilities> v)
        {
            if (Text(a, "--dump") is { } dump) // one line per position: P_1..P_5
                File.WriteAllLines($"{dump}-{name.Replace(' ', '-')}.tsv", v.Select(x => string.Join("\t", x.ToArray().Select(y => y.ToString("F6", CultureInfo.InvariantCulture)))));
            var o = new JsonObject();
            for (var n = 1; n <= 5; n++)
            {
                var e = Enumerable.Range(0, states.Count).Where(i => truth[i][n - 1] is not null).Select(i => v[i][n] - truth[i][n - 1]!.Value).ToArray();
                if (e.Length > 0)
                    o[$"P{n}"] = new JsonObject
                    {
                        ["states"] = e.Length, ["bias"] = Math.Round(e.Average(), 5), ["meanAbs"] = Math.Round(e.Average(Math.Abs), 5), ["max"] = Math.Round(e.Max(Math.Abs), 4),
                        ["over0.005"] = Math.Round(e.Count(x => Math.Abs(x) > 0.005) / (double)e.Length, 4),
                    };
            }
            json[name] = o;
            Console.WriteLine($"{name}: {o.ToJsonString()}");
        }
    }

    private static int Live(string[] a)
    {
        var (rounds, turns, threads, ponder) = (int.Parse(Text(a, "--rounds") ?? "40"), int.Parse(Text(a, "--turns") ?? "15"), int.Parse(Text(a, "--threads") ?? "4"), int.Parse(Text(a, "--ponder") ?? "2"));
        var ms = double.Parse(Text(a, "--ms") ?? "60", CultureInfo.InvariantCulture);
        // consecutive decisions with their time in ms; ids are only compared, never written
        var all = new List<List<(double Time, ContinuationRootRequest Request)>>();
        string? id = null;
        var last = -2;
        foreach (var line in File.ReadLines(a[1]))
        {
            using var doc = JsonDocument.Parse(line);
            var e = doc.RootElement;
            var (now, index) = (e.GetProperty("id").GetString(), e.GetProperty("i").GetInt32());
            var rows = e.GetProperty("rows").EnumerateArray().Select(v => (ushort)v.GetInt32()).ToList();
            while (rows.Count > 0 && rows[^1] == 0) rows.RemoveAt(rows.Count - 1);
            var next = e.GetProperty("next").GetString()!.Select(c => "ijlostz".IndexOf(c)).ToArray();
            var bag = e.GetProperty("bag_rem").GetString()!.Aggregate(0, (m, c) => m | 1 << "ijlostz".IndexOf(c));
            if (bag == 0) bag = 127;
            if (rows.Count > 20 || rows.Contains(1023) || next.Length != 5 || !ContinuationRootRequest.IsConsistent(bag, next)) { last = -2; continue; }
            if (now != id || index != last + 1) all.Add([]);
            (id, last) = (now, index);
            var hold = e.GetProperty("hold");
            all[^1].Add((e.GetProperty("f").GetInt32() * 1000.0 / 60, new ContinuationRootRequest([.. rows, .. new ushort[40 - rows.Count]], "ijlostz".IndexOf(e.GetProperty("cur").GetString()![0]),
                hold.ValueKind == JsonValueKind.Null ? 7 : "ijlostz".IndexOf(hold.GetString()![0]), false, next, [bag])));
        }
        var rng = new Random(20261222);
        // a random decision of all decisions, and the ones after it
        var starts = all.SelectMany((r, i) => Enumerable.Range(0, Math.Max(0, r.Count - turns + 1)).Select(t => (i, t))).ToArray();
        rng.Shuffle(starts);
        var parts = starts.Take(rounds).Select(x => all[x.i].GetRange(x.t, turns)).ToList();
        var json = new JsonObject { ["rounds"] = parts.Count, ["turns"] = turns, ["budgetMs"] = ms, ["threads"] = threads, ["ponderThreads"] = ponder,
            ["medianMsBetweenDecisions"] = Math.Round(parts.SelectMany(p => p.Zip(p.Skip(1), (x, y) => y.Time - x.Time)).Order().ElementAt(parts.Count * (turns - 1) / 2)) };
        using var prover = new ContinuationProver(Text(a, "--order") is { } net ? ContinuationProverOrderNet.Load(net) : null);
        prover.WarmUp(threads);
        foreach (var mode in new[] { "empty table", "table kept", "table kept + ponder" })
        {
            var (exact, count, high, highCount) = (new int[5], 0, new int[5], 0);
            foreach (var part in parts)
            {
                prover.Clear();
                for (var t = 0; t < part.Count; t++)
                {
                    if (mode == "empty table") prover.Clear();
                    var proof = prover.Prove(part[t].Request, new ContinuationProofOptions(ms, threads), CancellationToken.None);
                    if (mode == "table kept + ponder" && t + 1 < part.Count && !proof.Bounds.Take(3).All(b => b.IsExact))
                    {
                        // at most 1 s, as if the player never stopped longer
                        var left = Math.Min(part[t + 1].Time - part[t].Time, 1000) - proof.Elapsed.TotalMilliseconds;
                        if (left > 1)
                        {
                            using var stop = new CancellationTokenSource(TimeSpan.FromMilliseconds(left));
                            prover.Ponder(part[t].Request, ponder, stop.Token);
                        }
                    }
                    if (t == 0) continue; // nothing to reuse yet
                    count++;
                    var tall = part[t].Request.Rows.AsSpan(9).IndexOfAnyExcept((ushort)0) >= 0;
                    if (tall) highCount++;
                    for (var n = 0; n < 5; n++) if (proof.Bounds[n].IsExact) { exact[n]++; if (tall) high[n]++; }
                }
            }
            json[mode] = new JsonObject
            {
                ["decisions"] = count, ["exact"] = Share(exact, count), ["decisionsHeight10"] = highCount, ["exactHeight10"] = Share(high, highCount),
            };
            Console.WriteLine($"{mode}: {json[mode]!.ToJsonString()}");
        }
        File.WriteAllText(a[2], json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        return 0;

        static JsonArray Share(int[] v, int count) => new(v.Select(x => (JsonNode)Math.Round(x / (double)Math.Max(count, 1), 4)).ToArray());
    }

    private static int Each(string[] a)
    {
        var requests = ReadStates(a[1]).Select(x => Request(x)).ToList();
        var (maxN, threads) = (int.Parse(Text(a, "--n") ?? "5"), int.Parse(Text(a, "--threads") ?? "4"));
        using var prover = new ContinuationProver(Text(a, "--order") is { } p ? ContinuationProverOrderNet.Load(p) : null, int.Parse(Text(a, "--table") ?? "256"));
        prover.WarmUp(threads);
        using var to = new StreamWriter(a[2]);
        foreach (var ms in (Text(a, "--budgets") ?? "20,60,80").Split(',').Select(x => double.Parse(x, CultureInfo.InvariantCulture)))
            for (var i = 0; i < requests.Count; i++)
            {
                prover.Clear();
                var r = prover.Prove(requests[i], new ContinuationProofOptions(ms, threads, maxN), CancellationToken.None);
                to.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{i}\t{ms}\t{string.Join("\t", r.Bounds.Take(3).Select(b => string.Create(CultureInfo.InvariantCulture, $"{b.Lo:F7}\t{b.Hi:F7}")))}\t{r.Nodes}\t{r.Elapsed.TotalMilliseconds:F1}"));
            }
        return 0;
    }

    private static int Lemma(string[] a)
    {
        // records: rows, hold, (ignored), bag = set before the first piece
        var states = ReadStates(a[1]);
        var ms = double.Parse(Text(a, "--ms") ?? "5000", CultureInfo.InvariantCulture);
        var maxN = int.Parse(Text(a, "--n") ?? "3");
        var threads = int.Parse(Text(a, "--threads") ?? "5");
        var net = Text(a, "--order") is { } p ? ContinuationProverOrderNet.Load(p) : null;
        var stages = (Text(a, "--stages") ?? "1:0,1:1,2:0,2:1,1:2,2:2,3:1,3:2,2:3,3:3,4:2,4:4,5:4").Split(',').Select(x => (int.Parse(x.Split(':')[0]), int.Parse(x.Split(':')[1]))).ToArray();
        var lines = new string[states.Count];
        var next = -1;
        Task.WaitAll(Enumerable.Range(0, threads).Select(_ => Task.Factory.StartNew(() =>
        {
            var table = new ProverTable(int.Parse(Text(a, "--table") ?? "256"));
            var w = new ProverWorker(table, net, 0);
            while (true)
            {
                var i = Interlocked.Increment(ref next);
                if (i >= states.Count) break;
                var s = states[i];
                lines[i] = "";
                for (var n = 1; n <= maxN; n++)
                {
                    var (from, t) = (w.Nodes, Stopwatch.GetTimestamp());
                    var ok = w.Lemma(ref s.Board, s.Hold, n, s.Bag, stages, new ProverStop(t + (long)(ms / 1000 * Stopwatch.Frequency), CancellationToken.None));
                    lines[i] += string.Create(CultureInfo.InvariantCulture, $"{i}\t{n}\t{(ok ? 1 : 0)}\t{w.Nodes - from}\t{Stopwatch.GetElapsedTime(t).TotalSeconds:F4}\n");
                    if (!ok) break;
                }
            }
        }, TaskCreationOptions.LongRunning)).ToArray());
        File.WriteAllText(a[2], string.Concat(lines));
        return 0;
    }
}
