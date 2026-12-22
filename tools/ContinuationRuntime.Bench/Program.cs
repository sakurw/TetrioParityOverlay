// D1 measurements on top of tools/ContinuationRuntime (no changes to the library).
//   bag  <repo> <out.json> [--threads N] [--sample-every K]
//        (1) E1 real starts (benchmarks/results/m2/e1cs/e1-states.bin, group 0) matched to boards_full.jsonl: b8d1 root
//            value with the true bag vs the average over every bag hypothesis the SevenBagRemainderTracker keeps after
//            observing the last k dealt pieces (k = 5.. ; NEXT windows sliding by one, ending at the real queue).
//        (2) replays (boards_full.jsonl): tracker from game start over the recorded NEXT stream, with and without
//            TrySeedFirstTurn; share of decision points still ambiguous; hypothesis counts after a mid-game join.
//   hold <repo> <out.json> [--threads N]
//        C# b8d1 fp32 with HoldUsed = true / false on benchmarks/results/m2/d1bh/hold-states.bin (written by
//        benchmarks/d1_hold_used_mc.py), compared with the Python values hold-py.f64.
//   monotone <repo> <out.json> --model <queue model dir> [--threads N] [--deep-states N]   (MonotoneBench.cs)
//   beams <repo> <out.json> --model <queue model dir> [--threads N]   (BeamBench.cs)
//   prover-...   (ProverBench.cs)
//   reliability-dump / reliability-check ...   inputs and check of the reliability estimate (ReliabilityDump.cs)
//   search ...   value error against time of the queue-net searches (SearchBench.cs)
// Round ids are mapped to integers in memory; no id or name is written.
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

internal static class Program
{
    private const string Pieces = "ijlostz";
    private const int MAXN = 5;

    private static int Main(string[] args)
    {
        var cmd = args[0];
        if (cmd.StartsWith("prover", StringComparison.Ordinal)) return ProverBench.Run(args);
        if (cmd is "reliability-dump" or "reliability-check") return ReliabilityDump.Run(args);
        var repo = args[1];
        var outPath = args[2];
        var threads = Opt(args, "--threads", 2);
        if (cmd == "search") return SearchBench.Run(args);
        if (cmd is "monotone" or "beams" or "join")
        {
            var queueModel = args[Array.IndexOf(args, "--model") + 1];
            var r = cmd == "beams" ? BeamBench.Run(repo, queueModel, threads)
                : cmd == "join" ? JoinBench.Run(repo, queueModel, threads, Opt(args, "--repeat", 1)) : MonotoneBench.Run(repo, queueModel, threads, Opt(args, "--deep-states", 100));
            File.WriteAllText(outPath, r.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine(r.ToJsonString());
            return 0;
        }
        var modelDir = Path.Combine(repo, "benchmarks", "results", "m2", "m5c2-models", "A_m5c2_final_seed0-f32");
        var model = ContinuationValueModel.Load(modelDir);
        var search = new ContinuationRootSearch(model, new ContinuationMoveGenerator(ContinuationRulesTable.AsTrainedM5c2));
        Console.WriteLine($"model {model.ModelId} rules {model.RulesId} int8 {(model.Int8 is not null)} threads {threads}");
        JsonObject result = cmd switch
        {
            "bag" => Bag(repo, search, threads, Opt(args, "--sample-every", 5)),
            "hold" => Hold(repo, search, threads),
            _ => throw new ArgumentException(cmd),
        };
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine("wrote " + outPath);
        return 0;
    }

    private static int Opt(string[] a, string name, int d)
    {
        var i = Array.IndexOf(a, name);
        return i >= 0 ? int.Parse(a[i + 1]) : d;
    }

    // ------------------------------------------------------------------ records
    private sealed record Rec(int Game, int I, ushort[]? Rows, int Hold, int Cur, int[] Next, int BagRemRaw, bool HoldUsed);

    private static int Mask(string s) => s.Aggregate(0, (m, c) => m | 1 << Pieces.IndexOf(c));
    private static int Full(int raw) => raw == 0 ? 127 : raw;

    private static List<Rec> ReadBoards(string repo)
    {
        var ids = new Dictionary<string, int>();
        var list = new List<Rec>(400_000);
        foreach (var line in File.ReadLines(Path.Combine(repo, "benchmarks", "results", "m2", "boards_full.jsonl")))
        {
            using var doc = JsonDocument.Parse(line);
            var e = doc.RootElement;
            var id = e.GetProperty("id").GetString()!;
            if (!ids.TryGetValue(id, out var g)) ids[id] = g = ids.Count;
            var rws = e.GetProperty("rows").EnumerateArray().Select(v => v.GetInt32()).ToList();
            while (rws.Count > 0 && rws[^1] == 0) rws.RemoveAt(rws.Count - 1);
            ushort[]? rows = null;
            if (rws.Count <= 20 && rws.All(v => v is >= 0 and < 1023))
            {
                rows = new ushort[40];
                for (var y = 0; y < rws.Count; y++) rows[y] = (ushort)rws[y];
            }
            var h = e.GetProperty("hold");
            list.Add(new Rec(g, e.GetProperty("i").GetInt32(), rows,
                h.ValueKind == JsonValueKind.Null ? 7 : Pieces.IndexOf(h.GetString()![0]),
                Pieces.IndexOf(e.GetProperty("cur").GetString()![0]),
                e.GetProperty("next").GetString()!.Select(c => Pieces.IndexOf(c)).ToArray(),
                Mask(e.GetProperty("bag_rem").GetString()!),
                e.GetProperty("hold_used").GetBoolean()));
        }
        ids.Clear();
        return list;
    }

    /// <summary>One game segment: records in order, deal stream, index of Next[0] of each record in the stream.</summary>
    private sealed record Segment(List<Rec> Recs, List<int> Stream, List<int> Pos);

    private static List<Segment> BuildSegments(List<Rec> recs, out int broken)
    {
        broken = 0;
        var segs = new List<Segment>();
        foreach (var grp in recs.GroupBy(r => r.Game))
        {
            var rs = grp.OrderBy(r => r.I).ToList();
            Segment? seg = null;
            Rec? prev = null;
            foreach (var r in rs)
            {
                if (seg is null || prev is null || r.I != prev.I + 1)
                {
                    if (seg is not null) broken++;
                    if (r.I != 0) { seg = null; prev = r; continue; } // only segments that start at the game start
                    seg = new Segment([], [r.Cur, .. r.Next], []);
                    seg.Recs.Add(r);
                    seg.Pos.Add(1);
                    segs.Add(seg);
                    prev = r;
                    continue;
                }
                var pos = seg.Pos[^1] + 1 + (prev.HoldUsed && prev.Hold == 7 ? 1 : 0);
                var ok = true;
                for (var t = 0; t < r.Next.Length && ok; t++)
                {
                    if (pos + t < seg.Stream.Count) ok = seg.Stream[pos + t] == r.Next[t];
                    else seg.Stream.Add(r.Next[t]);
                }
                if (!ok)
                {
                    broken++;
                    seg = null;
                    prev = r;
                    continue;
                }
                seg.Recs.Add(r);
                seg.Pos.Add(pos);
                prev = r;
            }
        }
        return segs;
    }

    /// <summary>Direct enumeration: remaining-before-Next[0] sets consistent with seq (Next[0] = seq[n0]).</summary>
    private static SortedSet<int> DirectHyps(IReadOnlyList<int> seq, int n0)
    {
        var set = new SortedSet<int>();
        for (var u = 0; u < 127; u++)
        {
            var used = u;
            var ok = true;
            var rem = -1;
            for (var t = 0; t < seq.Count && ok; t++)
            {
                if (t == n0) rem = used == 0 ? 127 : 127 & ~used;
                var bit = 1 << seq[t];
                if ((used & bit) != 0) { ok = false; break; }
                used |= bit;
                if (used == 127) used = 0;
            }
            if (ok) set.Add(rem);
        }
        return set;
    }

    /// <summary>Tracker after a join that has seen stream[a .. pos+4] as NEXT windows sliding by one.</summary>
    private static SevenBagRemainderSnapshot TrackerJoin(List<int> stream, int a, int pos)
    {
        var tr = new SevenBagRemainderTracker();
        tr.BeginEpoch(SevenBagEpochReason.Recovery, 0);
        for (var s = a; s <= pos; s++) tr.ObserveNext(stream.GetRange(s, 5), s);
        return tr.Snapshot;
    }

    private static double Disp(double v) => Math.Floor(v * 100 + 0.5) / 100;
    private static double R4(double v) => Math.Round(v, 5);

    // ------------------------------------------------------------------ bag
    private static JsonObject Bag(string repo, ContinuationRootSearch search, int threads, int sampleEvery)
    {
        var recs = ReadBoards(repo);
        var segs = BuildSegments(recs, out var broken);
        Console.WriteLine($"records {recs.Count} segments {segs.Count} broken {broken}");
        var res = new JsonObject();
        // --- (2) replays: tracker from game start ---
        long dec = 0, amb = 0, over8 = 0, zero = 0, truthMissing = 0, seedAmb = 0, seedFail = 0, seedMissing = 0, resets = 0;
        var byDecision = new long[41, 2];   // decision index (capped 40) -> [decisions, ambiguous]
        var untilUnique = new List<int>();
        var countHist = new SortedDictionary<int, long>();
        foreach (var seg in segs)
        {
            var tr = new SevenBagRemainderTracker();
            var ts = new SevenBagRemainderTracker();
            tr.BeginEpoch(SevenBagEpochReason.GameStart, 0);
            ts.BeginEpoch(SevenBagEpochReason.GameStart, 0);
            var firstUnique = -1;
            for (var j = 0; j < seg.Recs.Count; j++)
            {
                var r = seg.Recs[j];
                tr.ObserveNext(r.Next, j + 1);
                ts.ObserveNext(r.Next, j + 1);
                if (j == 0 && !(r.Hold == 7 && ts.TrySeedFirstTurn(r.Cur))) seedFail++;
                var truth = Full(r.BagRemRaw);
                var sn = tr.Snapshot;
                var c = sn.HypothesisCount;
                dec++;
                countHist[c] = countHist.GetValueOrDefault(c) + 1;
                if (c > 1) amb++;
                if (c > 8) over8++;
                if (c == 0) zero++;
                if (!sn.RemainingBeforeNext.Contains(truth)) truthMissing++;
                var jj = Math.Min(j, 40);
                byDecision[jj, 0]++;
                if (c > 1) byDecision[jj, 1]++;
                if (c == 1 && firstUnique < 0) firstUnique = j;
                var ss = ts.Snapshot;
                if (ss.HypothesisCount > 1) seedAmb++;
                if (!ss.RemainingBeforeNext.Contains(truth)) seedMissing++;
            }
            resets += tr.Snapshot.ResetCount;
            untilUnique.Add(firstUnique < 0 ? int.MaxValue : firstUnique);
        }
        untilUnique.Sort();
        int Q(double q) => untilUnique[(int)Math.Min(untilUnique.Count - 1, Math.Floor(q * untilUnique.Count))];
        var bd = new JsonObject();
        for (var j = 0; j <= 40; j++)
            if (byDecision[j, 0] > 0) bd[j == 40 ? "40+" : j.ToString()] = R4((double)byDecision[j, 1] / byDecision[j, 0]);
        res["replay_from_game_start"] = new JsonObject
        {
            ["source"] = "benchmarks/results/m2/boards_full.jsonl (all rounds, segments that start at i = 0 and keep a consistent NEXT stream)",
            ["segments"] = segs.Count,
            ["broken_segment_cuts"] = broken,
            ["decisions"] = dec,
            ["ambiguous_share"] = R4((double)amb / dec),
            ["over8_share"] = R4((double)over8 / dec),
            ["zero_hypotheses"] = zero,
            ["truth_not_in_hypotheses"] = truthMissing,
            ["tracker_resets"] = resets,
            ["hypothesis_count_hist"] = new JsonObject(countHist.Select(kv => KeyValuePair.Create(kv.Key.ToString(), (JsonNode?)kv.Value))),
            ["ambiguous_share_by_decision_index"] = bd,
            ["rounds_never_unique"] = untilUnique.Count(x => x == int.MaxValue),
            ["decision_index_first_unique"] = new JsonObject { ["median"] = Q(0.5), ["p90"] = Q(0.9), ["p99"] = Q(0.99), ["max"] = untilUnique[^1] },
            ["with_TrySeedFirstTurn"] = new JsonObject
            {
                ["seed_failed_or_hold_not_empty_at_first_turn"] = seedFail,
                ["ambiguous_share"] = R4((double)seedAmb / dec),
                ["truth_not_in_hypotheses"] = seedMissing,
            },
        };
        Console.WriteLine(res["replay_from_game_start"]!.ToJsonString());
        // --- (2b) mid-game join: hypothesis count after seeing the last k pieces (every sampleEvery-th decision) ---
        int[] ks = [5, 6, 7, 8, 9, 10, 11, 12, 14, 17, 20, 25];
        var join = new JsonObject();
        foreach (var k in ks)
        {
            long n = 0, a = 0, o8 = 0, miss = 0;
            double sumc = 0;
            var maxc = 0;
            var idx = 0;
            foreach (var seg in segs)
                for (var j = 0; j < seg.Recs.Count; j++)
                {
                    var pos = seg.Pos[j];
                    if (pos + 5 - k < 1) continue;           // not enough history for a join k pieces back
                    if (idx++ % sampleEvery != 0) continue;
                    var seq = seg.Stream.GetRange(pos + 5 - k, k);
                    var h = DirectHyps(seq, k - 5);
                    n++;
                    sumc += h.Count;
                    maxc = Math.Max(maxc, h.Count);
                    if (h.Count > 1) a++;
                    if (h.Count > 8) o8++;
                    if (!h.Contains(Full(seg.Recs[j].BagRemRaw))) miss++;
                }
            join[$"k{k}"] = new JsonObject
            {
                ["decisions_sampled"] = n, ["ambiguous_share"] = R4((double)a / n), ["over8_share"] = R4((double)o8 / n),
                ["mean_hypotheses"] = R4(sumc / n), ["max_hypotheses"] = maxc, ["truth_missing"] = miss,
            };
        }
        res["replay_mid_game_join"] = join;
        Console.WriteLine(join.ToJsonString());

        // --- (1) E1 real starts ---
        var starts = ReadE1(Path.Combine(repo, "benchmarks", "results", "m2", "e1cs", "e1-states.bin"));
        var truthFile = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(repo, "benchmarks", "results", "m2", "e1cs", "cs-fp32-b8d1.f32"))).ToArray();
        var index = new Dictionary<string, List<(Segment Seg, int J)>>();
        foreach (var seg in segs)
            for (var j = 0; j < seg.Recs.Count; j++)
            {
                var r = seg.Recs[j];
                if (r.Rows is null) continue;
                var key = Key(r.Rows, r.Hold, r.BagRemRaw | 1 << r.Cur, [r.Cur, .. r.Next]);
                if (!index.TryGetValue(key, out var l)) index[key] = l = [];
                l.Add((seg, j));
            }
        var fp = new ContinuationSearchOptions(Beam: 8, Depth: 1, Threads: threads, Precision: ContinuationNetPrecision.Fp32, MaxBagHypotheses: 127);
        var i8 = fp with { Precision = ContinuationNetPrecision.Int8 };
        var real = starts.Select((s, i) => (s, i)).Where(t => t.s.Group == 0).ToList();
        int matched = 0, multi = 0;
        var trueFp = new List<float[]>();
        var rowsK = new Dictionary<int, List<(int Count, float[] Fp, float[] I8, float[] Min, float[] Max, bool Capped)>>();
        foreach (var k in ks) rowsK[k] = [];
        double maxTruthFileDiff = 0;
        var trackerDirectMismatch = 0;
        var swAll = System.Diagnostics.Stopwatch.StartNew();
        foreach (var (s, si) in real)
        {
            var key = Key(s.Rows, s.Hold, s.Bag0, s.Window);
            if (!index.TryGetValue(key, out var hits)) continue;
            matched++;
            if (hits.Count > 1) multi++;
            var (seg, j) = hits[0];
            var pos = seg.Pos[j];
            var nextArr = s.Window[1..];
            var trueRem = ContinuationRootRequest.RemainingBagFromE1Bag0(s.Bag0, s.Window[0]);
            if (trueRem != Full(seg.Recs[j].BagRemRaw)) throw new InvalidDataException("bag mismatch");
            var tv = search.Evaluate(new ContinuationRootRequest(s.Rows, s.Window[0], s.Hold, false, nextArr, [trueRem]), fp, CancellationToken.None).Mean.ToArray();
            for (var n = 0; n < MAXN; n++) maxTruthFileDiff = Math.Max(maxTruthFileDiff, Math.Abs(tv[n] - truthFile[si * MAXN + n]));
            trueFp.Add(tv);
            var cache = new Dictionary<string, (float[], float[], float[], float[])>();
            foreach (var k in ks)
            {
                var a = Math.Max(1, pos + 5 - k);
                var capped = pos + 5 - k < 1;
                var sn = TrackerJoin(seg.Stream, a, pos);
                var direct = DirectHyps(seg.Stream.GetRange(a, pos + 5 - a), pos - a);
                if (!direct.SequenceEqual(sn.RemainingBeforeNext)) trackerDirectMismatch++;
                if (!sn.Queue.SequenceEqual(nextArr)) throw new InvalidDataException("queue mismatch");
                if (!sn.RemainingBeforeNext.Contains(trueRem)) throw new InvalidDataException("truth not in hypotheses");
                var hk = string.Join(",", sn.RemainingBeforeNext);
                if (!cache.TryGetValue(hk, out var v))
                {
                    if (sn.HypothesisCount == 1) v = (tv, tv, tv, tv);
                    else
                    {
                        var req = new ContinuationRootRequest(s.Rows, s.Window[0], s.Hold, false, nextArr, sn.RemainingBeforeNext.ToArray());
                        var rf = search.Evaluate(req, fp, CancellationToken.None);
                        var ri = search.Evaluate(req, i8, CancellationToken.None);
                        v = (rf.Mean.ToArray(), ri.Mean.ToArray(), rf.Min.ToArray(), rf.Max.ToArray());
                    }
                    cache[hk] = v;
                }
                rowsK[k].Add((sn.HypothesisCount, v.Item1, v.Item2, v.Item3, v.Item4, capped));
            }
            if (matched % 50 == 0) Console.WriteLine($"  e1 matched {matched} ({swAll.Elapsed.TotalSeconds:F0} s)");
        }
        var e1 = new JsonObject
        {
            ["real_starts"] = real.Count,
            ["matched_to_replay_records"] = matched,
            ["matched_more_than_once"] = multi,
            ["true_bag_fp32_vs_fixture_max_abs"] = R4(maxTruthFileDiff),
            ["tracker_vs_direct_enumeration_mismatches"] = trackerDirectMismatch,
            ["definition"] = "true = b8d1 fp32 root value with the recorded bag; avg = simple mean over every hypothesis the tracker keeps after " +
                             "observing the last k dealt pieces (NEXT windows sliding by one, last window = the real queue); same rows/current/hold/next. " +
                             "fp32avg = averaging in fp32, int8avg = averaging in int8 (spec 7: product path for 2-8 hypotheses). Unweighted over the " +
                             "E1 real starts (stratified sample, not population-weighted). capped = fewer than k pieces exist before the state (game start).",
        };
        var perK = new JsonObject();
        foreach (var k in ks)
        {
            var rows = rowsK[k];
            var o = new JsonObject
            {
                ["states"] = rows.Count,
                ["capped_by_game_start"] = rows.Count(r => r.Capped),
                ["ambiguous"] = rows.Count(r => r.Count > 1),
                ["ambiguous_uncapped"] = rows.Count(r => r.Count > 1 && !r.Capped),
                ["over8"] = rows.Count(r => r.Count > 8),
                ["mean_hypotheses"] = R4(rows.Average(r => r.Count)),
                ["max_hypotheses"] = rows.Max(r => r.Count),
            };
            foreach (var (name, sel) in new (string, Func<int, bool>)[] {
                         ("all", _ => true), ("ambiguous_only", i => rows[i].Count > 1), ("ambiguous_le8", i => rows[i].Count is > 1 and <= 8),
                         ("uncapped_all", i => !rows[i].Capped), ("uncapped_ambiguous", i => !rows[i].Capped && rows[i].Count > 1),
                         ("capped_ambiguous", i => rows[i].Capped && rows[i].Count > 1) })
            {
                var ids = Enumerable.Range(0, rows.Count).Where(sel).ToList();
                if (ids.Count == 0) { o[name] = null; continue; }
                var g = new JsonObject { ["n"] = ids.Count };
                foreach (var (vn, pick) in new (string, Func<int, float[]>)[] { ("fp32avg_vs_true", i => rows[i].Fp), ("int8avg_vs_true", i => rows[i].I8) })
                {
                    var pn = new JsonObject();
                    for (var n = 0; n < MAXN; n++)
                    {
                        var d = ids.Select(i => (double)pick(i)[n] - trueFp[i][n]).ToArray();
                        var agree = ids.Count(i => Disp(pick(i)[n]) == Disp(trueFp[i][n]));
                        pn[$"P{n + 1}"] = new JsonObject
                        {
                            ["max_abs"] = R4(d.Max(Math.Abs)), ["mean_abs"] = R4(d.Average(Math.Abs)), ["mean_signed"] = R4(d.Average()),
                            ["agree_2dec"] = R4((double)agree / ids.Count),
                        };
                    }
                    g[vn] = pn;
                }
                var spread = new JsonObject();
                for (var n = 0; n < MAXN; n++)
                {
                    var sp = ids.Select(i => (double)rows[i].Max[n] - rows[i].Min[n]).ToArray();
                    var inside = ids.Count(i => rows[i].Min[n] <= trueFp[i][n] + 1e-6 && trueFp[i][n] <= rows[i].Max[n] + 1e-6);
                    spread[$"P{n + 1}"] = new JsonObject { ["mean_max_minus_min"] = R4(sp.Average()), ["max_max_minus_min"] = R4(sp.Max()), ["true_inside_min_max"] = R4((double)inside / ids.Count) };
                }
                g["fp32_hypothesis_spread"] = spread;
                o[name] = g;
            }
            perK[$"k{k}"] = o;
        }
        e1["per_k"] = perK;
        e1["seconds"] = Math.Round(swAll.Elapsed.TotalSeconds, 1);
        res["e1_real_bag_average"] = e1;
        return res;
    }

    private static string Key(ushort[] rows, int hold, int bag0, int[] win) =>
        string.Join(",", rows.Take(20)) + "|" + hold + "|" + bag0 + "|" + string.Join(",", win);

    private sealed record E1Start(ushort[] Rows, int Hold, int Bag0, int[] Window, int Group);

    private static List<E1Start> ReadE1(string path)
    {
        var data = File.ReadAllBytes(path);
        var s = BitConverter.ToInt32(data, 0);
        const int rb = 50;
        var list = new List<E1Start>(s);
        for (var i = 0; i < s; i++)
        {
            var r = data.AsSpan(4 + i * rb, rb);
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(r.Slice(y * 2, 2));
            int hold = (sbyte)r[40], bag = BitConverter.ToInt16(r.Slice(41, 2));
            var win = new int[6];
            for (var j = 0; j < 6; j++) win[j] = (sbyte)r[43 + j];
            list.Add(new E1Start(rows, hold, bag, win, r[49]));
        }
        return list;
    }

    // ------------------------------------------------------------------ hold
    private static JsonObject Hold(string repo, ContinuationRootSearch search, int threads)
    {
        var dir = Path.Combine(repo, "benchmarks", "results", "m2", "d1bh");
        var data = File.ReadAllBytes(Path.Combine(dir, "hold-states.bin"));
        var s = BitConverter.ToInt32(data, 0);
        const int rb = 40 + 1 + 2 + 5 + 1 + 1;
        if (data.Length != 4 + s * rb) throw new InvalidDataException("hold-states length");
        var py = MemoryMarshal.Cast<byte, double>(File.ReadAllBytes(Path.Combine(dir, "hold-py.f64"))).ToArray();
        var fp = new ContinuationSearchOptions(Beam: 8, Depth: 1, Threads: threads, Precision: ContinuationNetPrecision.Fp32);
        double maxR = 0, maxF = 0;
        int agreeR = 0, agreeF = 0, cnt = 0, restrictedAboveFree = 0, identDiffer = 0, deadRestricted = 0, deadFree = 0;
        var lat = new List<double>();
        for (var i = 0; i < s; i++)
        {
            var r = data.AsSpan(4 + i * rb, rb);
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(r.Slice(y * 2, 2));
            int hold = (sbyte)r[40], rem = BitConverter.ToInt16(r.Slice(41, 2));
            var win = new int[5];
            for (var j = 0; j < 5; j++) win[j] = (sbyte)r[43 + j];
            var ident = r[49] != 0;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var ru = search.Evaluate(new ContinuationRootRequest(rows, win[0], hold, true, win[1..], [rem]), fp, CancellationToken.None);
            lat.Add(sw.Elapsed.TotalMilliseconds);
            var rf = search.Evaluate(new ContinuationRootRequest(rows, win[0], hold, false, win[1..], [rem]), fp, CancellationToken.None);
            var vu = ru.Mean.ToArray();
            var vf = rf.Mean.ToArray();
            if (ru.IsDeadEnd) deadRestricted++;
            if (rf.IsDeadEnd) deadFree++;
            for (var n = 0; n < MAXN; n++)
            {
                var pr = py[i * 10 + n];
                var pf = py[i * 10 + 5 + n];
                maxR = Math.Max(maxR, Math.Abs(vu[n] - pr));
                maxF = Math.Max(maxF, Math.Abs(vf[n] - pf));
                if (Disp(vu[n]) == Disp(pr)) agreeR++;
                if (Disp(vf[n]) == Disp(pf)) agreeF++;
                if (vu[n] > vf[n] + 1e-6) restrictedAboveFree++;
                if (ident && vu[n] != vf[n]) identDiffer++;
                cnt++;
            }
        }
        lat.Sort();
        return new JsonObject
        {
            ["states"] = s,
            ["cs_restricted_vs_py_restricted"] = new JsonObject { ["max_abs"] = R4(maxR), ["agree_2dec"] = R4((double)agreeR / cnt) },
            ["cs_free_vs_py_free"] = new JsonObject { ["max_abs"] = R4(maxF), ["agree_2dec"] = R4((double)agreeF / cnt) },
            ["cs_restricted_above_free_values"] = restrictedAboveFree,
            ["cs_identical_root_but_values_differ"] = identDiffer,
            ["cs_dead_root_restricted"] = deadRestricted,
            ["cs_dead_root_free"] = deadFree,
            ["cs_restricted_latency_ms"] = new JsonObject { ["median"] = R4(lat[lat.Count / 2]), ["p95"] = R4(lat[(int)(lat.Count * 0.95)]), ["threads"] = threads },
            ["note"] = "py values: GPU net in benchmarks/d1_hold_used_mc.py (same restriction: level-0 children with child.hold == root hold)",
        };
    }
}
