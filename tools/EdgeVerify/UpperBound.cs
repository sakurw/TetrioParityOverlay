// G5 (docs/GOAL_TASKS.md, docs/UPPER_BOUND_20261222.md): upper bounds of the optimal P_n.
//
// Commands
//   ub-clair <in.bin> <out.bin> <threads> <nodeBudget>
//     Information relaxation on full boards. For each record (board, hold, spins so far, target, a KNOWN piece
//     sequence) an exhaustive depth-first search over every move sequence (Pilot.Expand rules: FullBoardMoves,
//     hold into empty hold, swap) decides how many T-spins a player who sees the whole sequence can reach.
//     Transposition table with exact keys (board rows 0..19, hold, sequence position) and spin dominance;
//     the only pruning besides that is the cell-count bound StructRemain (sound, see below). No beam.
//     status 0 = search exhausted: `best` is the exact clairvoyant maximum (so target > best is IMPOSSIBLE for any
//                player on this sequence), 1 = target reached (witness found), 2 = node budget exceeded (unknown:
//                must be counted as "possible" in an upper bound), 3 = sequence too short (unknown).
//     Input : "UBC1", int32 count, int32 seqLen, then per record ushort rows[20], sbyte hold (7 = empty),
//             byte spins0, byte target, byte 0, byte seq[seqLen] (piece index 0..6 = I J L O S T Z).
//     Output: "UBR1", int32 count, then per record byte best, byte status, byte structMax, byte 0, int32 0, int64 nodes.
//             structMax = spins0 + the cell-count bound at the root (an upper bound that needs no search).
//   ub-pilot <trans.bin> <maxBump> <starts.json> <layersDir|-> <out.json> <threads> <clairSeqs> <dualStarts> <dualSeqs> <rollouts> <seed>
//     Validation in the exact 7-bag pilot world (BagValue rules, NextInfo.cs): <starts.json> = next-info output
//     (per start s, h, hold, bag set and the exact P_n for k visible next pieces).
//     A. clairvoyant value: for random bag sequences the exact maximum number of spins over all move sequences
//        (forward reachability on the graph, spin dominance) -> P_n^clair per start, compared with the exact k values.
//     B. dual (martingale penalty) bound for the k = 0 player with value function W: for a sequence p_0, p_1, ...
//          J_t(x, r) = max_a [ r' == 0 ? 1 : J_{t+1}(x', r') ] - (G_r(x, p_t) - EG_r(x)),  no move: EG_r(x)
//        with G_r(x, p) = max_a W_{r'}(x'), EG = bag expectation of G; bound = mean over sequences of J_0(start, n).
//        Sound for ANY W; exact (zero variance) for W = V*. W variants: exact layers, +-eps noise, a low-biased
//        version, 0 (= clairvoyant). Layers 1..3 only (layersDir = ExportLayers output of the same world).
//     C. Bellman-residual "bound" for the same W variants: U(x0) + mean over greedy(U) rollouts of sum_t (TU - U)^+
//        and the played rate of greedy(U) (a lower bound). This is NOT a sound upper bound; the output counts how
//        often it falls below the exact value.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static bool UbDispatch(string[] args)
    {
        if (args[0] == "ub-clair") { UbClair(args[1], args[2], int.Parse(args[3]), long.Parse(args[4])); return true; }
        if (args[0] == "ub-pilot")
        {
            UbPilot(args[1], int.Parse(args[2]), args[3], args[4], args[5], int.Parse(args[6]), int.Parse(args[7]), int.Parse(args[8]),
                int.Parse(args[9]), int.Parse(args[10]), int.Parse(args[11]));
            return true;
        }
        return false;
    }

    // =====================================================================================================
    // ub-clair
    // =====================================================================================================
    private readonly record struct UbKey(ulong A, ulong B, ulong C, ulong D)
    {
        public static UbKey Make(ushort[] rows, int hold, int t)
        {
            ulong a = 0, b = 0, c = 0, d = 0;
            for (var y = 0; y < 5; y++)
            {
                a |= (ulong)rows[y] << (10 * y);
                b |= (ulong)rows[5 + y] << (10 * y);
                c |= (ulong)rows[10 + y] << (10 * y);
                d |= (ulong)rows[15 + y] << (10 * y);
            }
            a |= (ulong)hold << 50 | (ulong)t << 54;
            return new UbKey(a, b, c, d);
        }

        public override int GetHashCode()
        {
            var h = A * 0x9E3779B97F4A7C15UL;
            h = (h ^ (h >> 29)) + B * 0xBF58476D1CE4E5B9UL;
            h = (h ^ (h >> 31)) + C * 0x94D049BB133111EBUL;
            h = (h ^ (h >> 30)) + D * 0xD6E8FEB86659FD93UL;
            return (int)(h ^ (h >> 32));
        }
    }

    /// <summary>Sound upper bound of the number of FURTHER T-spins from (rows, hold) before seq[t] is drawn.
    /// Facts used: between moves no row is full, so at most 9 cells per row in rows 0..19; a T-spin clears at most
    /// 3 rows (net -26 cells); every drawn non-T piece except at most one (the hold) has been placed (+4 cells each)
    /// before the i-th T is used; the i-th usable T is the held T or the i-th T of the sequence. Just before the
    /// i-th spin locks, cells + 4 <= 9 * 20 + 3.</summary>
    private static int StructRemain(ushort[] rows, int hold, byte[] seq, int t, int cap)
    {
        var cells = 0;
        for (var y = 0; y < Ceiling; y++) cells += BitOperations.PopCount(rows[y]);
        var nonT = hold != HoldEmpty && hold != TIndex ? 1 : 0;
        var i = 0;
        if (hold == TIndex)
        {
            // the held T is played by a swap, which needs one drawn piece (it goes to the hold, not placed)
            if (t >= seq.Length) return cap;
            if (cells + 4 > 183) return 0;
            i = 1;
        }
        for (var q = t; q < seq.Length && i < cap; q++)
        {
            if (seq[q] != TIndex) { nonT++; continue; }
            // i spins done before this one: cells >= cells0 + 4 * (nonT - 1) - 26 * i
            if (cells + 4 * Math.Max(0, nonT - 1) - 26 * i + 4 > 183) return i;
            i++;
        }
        return cap; // no violation found up to cap spins (or the sequence ended): no bound
    }

    private sealed class ClairSearch(byte[] seq, int target, long budget)
    {
        public int Best;
        public long Nodes;
        public bool Aborted, Horizon, Done;
        private readonly Dictionary<UbKey, sbyte> _seen = new();

        public void Dfs(ushort[] rows, int hold, int t, int spins)
        {
            if (Done || Aborted) return;
            if (t >= seq.Length) { Horizon = true; return; }
            ref var slot = ref CollectionsMarshal.GetValueRefOrAddDefault(_seen, UbKey.Make(rows, hold, t), out var exists);
            if (exists && slot >= spins) return;
            slot = (sbyte)spins;
            if (spins + StructRemain(rows, hold, seq, t, target - spins) <= Best) return;
            if (++Nodes > budget) { Aborted = true; return; }
            int p = seq[t];
            var kids = new List<(int Cost, ushort[] Rows, int Hold, int Spin)>(96);
            foreach (var m in FullBoardMoves(rows, p)) kids.Add((Cost(m.After, m.Kind), m.After, hold, m.Kind != 0 ? 1 : 0));
            if (hold == HoldEmpty) kids.Add((Cost(rows, 0) + 6, rows, p, 0));
            else if (hold != p)
                foreach (var m in FullBoardMoves(rows, hold)) kids.Add((Cost(m.After, m.Kind), m.After, p, m.Kind != 0 ? 1 : 0));
            kids.Sort(static (x, y) => x.Cost.CompareTo(y.Cost));
            foreach (var k in kids)
            {
                var s2 = spins + k.Spin;
                if (s2 > Best)
                {
                    Best = s2;
                    if (Best >= target) { Done = true; return; }
                }
                Dfs(k.Rows, k.Hold, t + 1, s2);
                if (Done || Aborted) return;
            }
        }

        // move ordering only (no effect on the result of an exhausted search)
        private static int Cost(ushort[] rows, byte kind)
        {
            Span<int> h = stackalloc int[10];
            var cells = 0;
            for (var y = 0; y < Ceiling; y++)
            {
                var r = rows[y];
                cells += BitOperations.PopCount(r);
                while (r != 0) { var x = BitOperations.TrailingZeroCount(r); h[x] = y + 1; r &= (ushort)(r - 1); }
            }
            int sum = 0, mx = 0, bump = 0;
            for (var x = 0; x < 10; x++) { sum += h[x]; mx = Math.Max(mx, h[x]); if (x > 0) bump += Math.Abs(h[x] - h[x - 1]); }
            return 4 * (sum - cells) + 2 * mx + bump - 1000 * kind;
        }
    }

    public static void UbClair(string inPath, string outPath, int threads, long budget)
    {
        var clock = Stopwatch.StartNew();
        var data = File.ReadAllBytes(inPath);
        if (data.Length < 12 || data[0] != 'U' || data[1] != 'B' || data[2] != 'C' || data[3] != '1') throw new InvalidDataException("not a UBC1 file");
        var count = BitConverter.ToInt32(data, 4);
        var seqLen = BitConverter.ToInt32(data, 8);
        var rec = 44 + seqLen;
        if (data.Length != 12 + (long)count * rec) throw new InvalidDataException("length mismatch");
        var outBytes = new byte[12 + (long)count * 16];
        "UBR1"u8.CopyTo(outBytes);
        BitConverter.TryWriteBytes(outBytes.AsSpan(4, 4), count);
        var statusCount = new long[4];
        long totalNodes = 0;
        var done = 0;
        // largest searches first is not known in advance: dynamic partitioning
        Parallel.ForEach(Partitioner.Create(0, count, 1), new ParallelOptions { MaxDegreeOfParallelism = threads }, range =>
        {
            for (var i = range.Item1; i < range.Item2; i++)
            {
                var span = data.AsSpan(12 + i * rec, rec);
                var rows = new ushort[40];
                for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(span.Slice(2 * y, 2));
                int hold = (sbyte)span[40], spins0 = span[41], target = span[42];
                var seq = span.Slice(44, seqLen).ToArray();
                var search = new ClairSearch(seq, target, budget) { Best = spins0 };
                var structMax = Math.Min(255, spins0 + StructRemain(rows, hold, seq, 0, Math.Max(0, target - spins0)));
                if (spins0 >= target) search.Done = true;
                else search.Dfs(rows, hold, 0, spins0);
                var status = search.Done ? 1 : search.Aborted ? 2 : search.Horizon ? 3 : 0;
                var o = outBytes.AsSpan(12 + i * 16, 16);
                o[0] = (byte)search.Best; o[1] = (byte)status; o[2] = (byte)structMax;
                BitConverter.TryWriteBytes(o.Slice(8, 8), search.Nodes);
                Interlocked.Increment(ref statusCount[status]);
                Interlocked.Add(ref totalNodes, search.Nodes);
                var d = Interlocked.Increment(ref done);
                if (d % 500 == 0) Console.WriteLine($"  {d}/{count} {clock.Elapsed.TotalSeconds:F0}s");
            }
        });
        File.WriteAllBytes(outPath, outBytes);
        Console.WriteLine($"records={count} exhausted={statusCount[0]} witness={statusCount[1]} budget={statusCount[2]} horizon={statusCount[3]} " +
            $"nodes={totalNodes} seconds={clock.Elapsed.TotalSeconds:F1} threads={threads} budget={budget}");
    }

    // =====================================================================================================
    // ub-pilot
    // =====================================================================================================
    private const int UbVariants = 5; // exact, noise 0.02, noise 0.05, low bias, zero
    private static readonly string[] UbVariantNames = ["exact", "noise0.02", "noise0.05", "lowbias", "zero"];

    private static float UbVar(int v, float w, long idx, int r)
    {
        switch (v)
        {
            case 0: return w;
            case 1:
            case 2:
            {
                var h = (ulong)idx * 0x9E3779B97F4A7C15UL + (ulong)r * 0xD6E8FEB86659FD93UL;
                h ^= h >> 32; h *= 0xBF58476D1CE4E5B9UL; h ^= h >> 29;
                var u = (h >> 11) * (1.0 / 9007199254740992.0);
                return Math.Clamp(w + (v == 1 ? 0.02f : 0.05f) * (float)(2 * u - 1), 0f, 1f);
            }
            case 3: return w - 0.2f * w * (1 - w);
            default: return 0f;
        }
    }

    private sealed class UbWorld
    {
        public Graph G = null!;
        public Bag Bag = null!;
        public float[][] Layers = [];
        public long Idx(int tri, int b) => (long)tri * 127 + b;          // tri = (s * Heights + h) * 8 + hold
        public float W(int r, int tri, int b) => r <= 0 ? 1f : Layers[r - 1][Idx(tri, b)];
    }

    /// <summary>Children of (tri, r) for drawn piece p: (triple', spin). No allocation: callback.</summary>
    private static void UbKids(Graph g, int tri, int p, List<(int Tri, bool Spin)> output)
    {
        output.Clear();
        var hold = tri & 7; var h = (tri >> 3) % Heights; var s = (tri >> 3) / Heights;
        void Place(int piece, int holdAfter)
        {
            var isT = piece == TIndex;
            for (var t = g.Offsets[s * 7 + piece]; t < g.Offsets[s * 7 + piece + 1]; t++)
            {
                var kind = g.Kind[t];
                if (isT && kind == 0) continue;
                if (h + g.MaxY[t] >= Ceiling) continue;
                var next = g.Next[t];
                if (next < 0) continue;
                var nh = h + g.DH[t];
                if (nh >= Heights) continue;
                output.Add((((next * Heights + nh) << 3) | holdAfter, kind != 0));
            }
        }
        Place(p, hold);
        if (hold == HoldEmpty) output.Add(((tri & ~7) | p, false));
        else if (hold != p) Place(hold, p);
    }

    private static int[] UbSequence(Bag bag, int b0, int len, Random rng, out int[] bagAfter)
    {
        var seq = new int[len]; bagAfter = new int[len];
        var b = b0;
        for (var t = 0; t < len; t++)
        {
            var set = b + 1; var c = BitOperations.PopCount((uint)set); var k = rng.Next(c);
            var p = 0;
            for (; p < 7; p++) if ((set >> p & 1) != 0 && k-- == 0) break;
            seq[t] = p; b = bag.Next[b, p]; bagAfter[t] = b;
        }
        return seq;
    }

    /// <summary>A: exact clairvoyant maximum number of spins (capped at 5) for one sequence.</summary>
    private static int UbPilotClair(Graph g, int tri0, int[] seq, byte[] cur, byte[] nxt, List<int> curList, List<int> nxtList,
        List<(int Tri, bool Spin)> kids, ref long work)
    {
        curList.Clear(); curList.Add(tri0); cur[tri0] = 1; // value = spins + 1
        var best = 0;
        for (var t = 0; t < seq.Length && curList.Count > 0 && best < 5; t++)
        {
            nxtList.Clear();
            foreach (var tri in curList)
            {
                var spins = cur[tri] - 1;
                cur[tri] = 0;
                UbKids(g, tri, seq[t], kids);
                work += kids.Count;
                foreach (var (c, spin) in kids)
                {
                    var s2 = Math.Min(5, spins + (spin ? 1 : 0));
                    if (s2 > best) best = s2;
                    if (nxt[c] == 0) nxtList.Add(c);
                    if (nxt[c] < s2 + 1) nxt[c] = (byte)(s2 + 1);
                }
            }
            (cur, nxt) = (nxt, cur);
            (curList, nxtList) = (nxtList, curList);
        }
        foreach (var tri in curList) cur[tri] = 0;
        return best;
    }

    /// <summary>B: dual bound J_0 for every W variant, one sequence, target n (layers 1..n needed).</summary>
    private static bool UbPilotDual(UbWorld w, int tri0, int b0, int n, int[] seq, int[] bagAfter, double[] result, long nodeCap, ref long nodesOut)
    {
        var g = w.G;
        // forward: levels of nodes (tri, r); per node children ranges and the penalty per variant
        var levelKeys = new List<List<long>>();
        var levelKidStart = new List<List<int>>();
        var levelKids = new List<List<int>>();       // child node index in next level, -1 = target reached
        var levelPen = new List<float[]>();          // [node * UbVariants] = G - EG
        var levelEg = new List<float[]>();           // [node * UbVariants] = EG (value when no move)
        var index = new Dictionary<long, int>();
        var keys = new List<long> { ((long)tri0 << 3) | (uint)n };
        var kids = new List<(int Tri, bool Spin)>(64);
        Span<float> gv = stackalloc float[UbVariants];
        Span<float> gp = stackalloc float[UbVariants];
        Span<float> eg = stackalloc float[UbVariants];
        long total = 0;
        for (var t = 0; keys.Count > 0; t++)
        {
            if (t >= seq.Length) return false;
            total += keys.Count;
            if (total > nodeCap) return false;
            var b = t == 0 ? b0 : bagAfter[t - 1];
            var set = b + 1; var bc = BitOperations.PopCount((uint)set);
            var nextKeys = new List<long>();
            index.Clear();
            var kidStart = new List<int>(keys.Count + 1);
            var kidList = new List<int>(keys.Count * 4);
            var pen = new float[keys.Count * UbVariants];
            var egA = new float[keys.Count * UbVariants];
            for (var i = 0; i < keys.Count; i++)
            {
                var tri = (int)(keys[i] >> 3); var r = (int)(keys[i] & 7);
                eg.Clear(); gp.Clear();
                for (var p = 0; p < 7; p++)
                {
                    if ((set >> p & 1) == 0) continue;
                    var bn = w.Bag.Next[b, p];
                    UbKids(g, tri, p, kids);
                    gv.Clear();
                    foreach (var (c, spin) in kids)
                    {
                        var r2 = spin ? r - 1 : r;
                        var val = w.W(r2, c, bn);
                        var idx = w.Idx(c, bn);
                        for (var v = 0; v < UbVariants; v++)
                        {
                            // the last variant has no penalty at all (G = EG = 0): pure clairvoyant value
                            var x = v == UbVariants - 1 ? 0f : r2 == 0 ? 1f : UbVar(v, val, idx, r2);
                            if (x > gv[v]) gv[v] = x;
                        }
                    }
                    for (var v = 0; v < UbVariants; v++) eg[v] += gv[v] / bc;
                    if (p == seq[t])
                    {
                        gv.CopyTo(gp);
                        kidStart.Add(kidList.Count);
                        foreach (var (c, spin) in kids)
                        {
                            var r2 = spin ? r - 1 : r;
                            if (r2 == 0) { kidList.Add(-1); continue; }
                            var key = ((long)c << 3) | (uint)r2;
                            if (!index.TryGetValue(key, out var j)) { j = nextKeys.Count; index[key] = j; nextKeys.Add(key); }
                            kidList.Add(j);
                        }
                    }
                }
                for (var v = 0; v < UbVariants; v++) { pen[i * UbVariants + v] = gp[v] - eg[v]; egA[i * UbVariants + v] = eg[v]; }
            }
            kidStart.Add(kidList.Count);
            levelKeys.Add(keys); levelKidStart.Add(kidStart); levelKids.Add(kidList); levelPen.Add(pen); levelEg.Add(egA);
            keys = nextKeys;
        }
        nodesOut += total;
        // backward
        var jNext = Array.Empty<float>();
        for (var t = levelKeys.Count - 1; t >= 0; t--)
        {
            var cnt = levelKeys[t].Count;
            var j = new float[cnt * UbVariants];
            var ks = levelKidStart[t]; var kl = levelKids[t]; var pen = levelPen[t]; var egA = levelEg[t];
            for (var i = 0; i < cnt; i++)
                for (var v = 0; v < UbVariants; v++)
                {
                    if (ks[i] == ks[i + 1]) { j[i * UbVariants + v] = egA[i * UbVariants + v]; continue; }
                    var best = float.NegativeInfinity;
                    for (var q = ks[i]; q < ks[i + 1]; q++)
                    {
                        var x = kl[q] < 0 ? 1f : jNext[kl[q] * UbVariants + v];
                        if (x > best) best = x;
                    }
                    j[i * UbVariants + v] = best - pen[i * UbVariants + v];
                }
            jNext = j;
        }
        for (var v = 0; v < UbVariants; v++) result[v] = jNext[v];
        return true;
    }

    public static void UbPilot(string transPath, int maxBump, string startsPath, string layersDir, string outPath, int threads,
        int clairSeqs, int dualStarts, int dualSeqs, int rollouts, int seed)
    {
        var clock = Stopwatch.StartNew();
        var g = Subset(Load(transPath), maxBump);
        var bag = MakeBag("full");
        Console.WriteLine($"world: maxBump={maxBump} shapes={g.Shapes.Length} transitions={g.Next.Length} ({clock.Elapsed.TotalSeconds:F0}s)");
        var doc = JsonNode.Parse(File.ReadAllText(startsPath))!;
        var starts = doc["starts"]!.AsArray();
        var S = starts.Count;
        var tri0 = new int[S]; var b0 = new int[S]; var kind = new string[S];
        var exact = new double[S, 5, 4];
        for (var i = 0; i < S; i++)
        {
            var e = starts[i]!;
            int s = e["s"]!.GetValue<int>(), h = e["h"]!.GetValue<int>(), hold = e["hold"]!.GetValue<int>();
            tri0[i] = ((s * Heights + h) << 3) | hold;
            b0[i] = e["bag"]!.GetValue<int>() - 1;
            kind[i] = e["kind"]!.GetValue<string>();
            for (var n = 1; n <= 5; n++)
            {
                var arr = e[$"P{n}_by_k"]!.AsArray();
                for (var k = 0; k < 4 && k < arr.Count; k++) exact[i, n - 1, k] = arr[k] is null ? double.NaN : arr[k]!.GetValue<double>();
            }
        }
        var triCount = g.Shapes.Length * Heights * 8;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };

        // ---------- A: clairvoyant ----------
        var clairWins = new int[S, 5];
        long work = 0;
        Parallel.For(0, S, po, () => (new byte[triCount], new byte[triCount], new List<int>(), new List<int>(), new List<(int, bool)>(64)), (i, _, loc) =>
        {
            var rng = new Random(HashCode.Combine(seed, i, 1));
            long wk = 0;
            for (var q = 0; q < clairSeqs; q++)
            {
                var seq = UbSequence(bag, b0[i], 300, rng, out var unusedBag);
                var best = UbPilotClair(g, tri0[i], seq, loc.Item1, loc.Item2, loc.Item3, loc.Item4, loc.Item5, ref wk);
                for (var n = 1; n <= best; n++) Interlocked.Increment(ref clairWins[i, n - 1]);
            }
            Interlocked.Add(ref work, wk);
            return loc;
        }, _ => { });
        Console.WriteLine($"A clairvoyant: starts={S} seqs={clairSeqs} edge-visits={work} ({clock.Elapsed.TotalSeconds:F0}s)");

        var result = new JsonObject
        {
            ["command"] = "ub-pilot", ["max_bump"] = maxBump, ["shapes"] = g.Shapes.Length, ["starts"] = S, ["seed"] = seed,
            ["clair_sequences_per_start"] = clairSeqs,
        };
        var perStart = new JsonArray();
        var groups = new[] { "all", "replay", "random" };
        var clairSummary = new JsonObject();
        foreach (var grp in groups)
        {
            var sel = Enumerable.Range(0, S).Where(i => grp == "all" || kind[i] == grp).ToArray();
            var go = new JsonObject { ["starts"] = sel.Length };
            for (var n = 1; n <= 5; n++)
            {
                var cl = sel.Select(i => (double)clairWins[i, n - 1] / clairSeqs).ToArray();
                var mean = cl.Average();
                // sampling s.e. of the group mean (independent sequences per start)
                var se = Math.Sqrt(cl.Sum(p => p * (1 - p) / clairSeqs)) / sel.Length;
                var o = new JsonObject { ["clair_mean"] = Math.Round(mean, 5), ["clair_se"] = Math.Round(se, 5) };
                var ex = new JsonArray(); var gapA = new JsonArray(); var viol = new JsonArray();
                for (var k = 0; k < 4; k++)
                {
                    var m = sel.Average(i => exact[i, n - 1, k]);
                    ex.Add(double.IsNaN(m) ? null : Math.Round(m, 5)); gapA.Add(double.IsNaN(m) ? null : Math.Round(mean - m, 5));
                    // per-start: clairvoyant estimate below exact value by more than 3 binomial s.e. (would contradict soundness)
                    viol.Add(sel.Count(i =>
                    {
                        var p = exact[i, n - 1, k];
                        var sd = Math.Sqrt(Math.Max(p * (1 - p), 1e-9) / clairSeqs);
                        return (double)clairWins[i, n - 1] / clairSeqs < p - 3 * sd - 1e-9;
                    }));
                }
                o["exact_mean_by_k"] = ex; o["clair_minus_exact_by_k"] = gapA; o["starts_clair_below_exact_3se_by_k"] = viol;
                // bracket widths clair - exact(k=3) per start
                var width = sel.Select(i => (double)clairWins[i, n - 1] / clairSeqs - exact[i, n - 1, 3]).ToArray();
                if (width.Any(double.IsNaN)) width = [];
                if (width.Length == 0) { go[$"P{n}"] = o; continue; }
                o["share_width_le_0.005_vs_k3"] = Math.Round(width.Count(x => x <= 0.005) / (double)sel.Length, 4);
                o["share_width_le_0.02_vs_k3"] = Math.Round(width.Count(x => x <= 0.02) / (double)sel.Length, 4);
                o["share_width_le_0.05_vs_k3"] = Math.Round(width.Count(x => x <= 0.05) / (double)sel.Length, 4);
                go[$"P{n}"] = o;
            }
            clairSummary[grp] = go;
        }
        result["A_clairvoyant"] = clairSummary;
        for (var i = 0; i < S; i++)
        {
            var o = new JsonObject { ["kind"] = kind[i], ["tri"] = tri0[i], ["bag"] = b0[i] + 1 };
            o["clair"] = new JsonArray(Enumerable.Range(0, 5).Select(n => (JsonNode)Math.Round((double)clairWins[i, n] / clairSeqs, 4)).ToArray());
            perStart.Add(o);
        }

        // ---------- B, C: need the exact k = 0 layers ----------
        if (layersDir != "-" && dualStarts > 0)
        {
            var size = (long)triCount * 127;
            var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(layersDir, "meta.json")))!;
            if (meta["size"]!.GetValue<long>() != size || meta["shapes"]!.GetValue<int>() != g.Shapes.Length) throw new InvalidDataException("layers do not match the world");
            var maxN = meta["max_n"]!.GetValue<int>();
            var w = new UbWorld { G = g, Bag = bag, Layers = new float[maxN][] };
            using (var fs = new FileStream(Path.Combine(layersDir, "layers.f32"), FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 22))
                for (var n = 0; n < maxN; n++)
                {
                    var arr = new float[size];
                    const int chunk = 1 << 24;
                    for (long o = 0; o < size; o += chunk)
                        fs.ReadExactly(MemoryMarshal.AsBytes(arr.AsSpan((int)o, (int)Math.Min(chunk, size - o))));
                    w.Layers[n] = arr;
                }
            Console.WriteLine($"layers loaded: {maxN} ({clock.Elapsed.TotalSeconds:F0}s)");
            // consistency: layer value at the start = exact k = 0 value of the starts file
            double maxDiff = 0;
            for (var i = 0; i < S; i++)
                for (var n = 1; n <= maxN; n++)
                    if (!double.IsNaN(exact[i, n - 1, 0])) maxDiff = Math.Max(maxDiff, Math.Abs(w.W(n, tri0[i], b0[i]) - exact[i, n - 1, 0]));
            Console.WriteLine($"max |layer(start) - exact k0 of starts file| = {maxDiff:E2}");
            result["layer_vs_starts_file_max_abs"] = maxDiff;

            var pick = Enumerable.Range(0, S).OrderBy(i => HashCode.Combine(seed, i, 7)).Take(Math.Min(dualStarts, S)).OrderBy(i => i).ToArray();
            var D = pick.Length;
            var dualSum = new double[D, maxN, UbVariants];
            var dualSq = new double[D, maxN, UbVariants];
            var dualMax = new double[D, maxN, UbVariants];
            var dualCount = new int[D, maxN];
            long dualNodes = 0; var dualSkipped = 0;
            var jobs = (from d in Enumerable.Range(0, D) from n in Enumerable.Range(1, maxN) from q in Enumerable.Range(0, dualSeqs) select (d, n, q)).ToArray();
            var lockObj = new object();
            Parallel.ForEach(jobs, po, job =>
            {
                var (d, n, q) = job;
                var i = pick[d];
                var rng = new Random(HashCode.Combine(seed, i, 2, q)); // same sequence for every n
                var seq = UbSequence(bag, b0[i], 300, rng, out var bagAfter);
                var res = new double[UbVariants];
                long nodes = 0;
                var ok = UbPilotDual(w, tri0[i], b0[i], n, seq, bagAfter, res, 40_000_000, ref nodes);
                lock (lockObj)
                {
                    if (!ok) { dualSkipped++; return; }
                    dualNodes += nodes;
                    dualCount[d, n - 1]++;
                    for (var v = 0; v < UbVariants; v++)
                    {
                        dualSum[d, n - 1, v] += res[v]; dualSq[d, n - 1, v] += res[v] * res[v];
                        dualMax[d, n - 1, v] = Math.Max(dualMax[d, n - 1, v], res[v]);
                    }
                }
            });
            Console.WriteLine($"B dual: starts={D} seqs={dualSeqs} nodes={dualNodes} skipped={dualSkipped} ({clock.Elapsed.TotalSeconds:F0}s)");

            // C: rollouts
            var rollWin = new double[D, maxN, UbVariants];
            var rollPos = new double[D, maxN, UbVariants];
            var rollSigned = new double[D, maxN, UbVariants];
            var u0 = new double[D, maxN, UbVariants];
            Parallel.For(0, D, po, d =>
            {
                var i = pick[d];
                var kids = new List<(int Tri, bool Spin)>(64);
                for (var n = 1; n <= maxN; n++)
                    for (var v = 0; v < UbVariants; v++)
                    {
                        u0[d, n - 1, v] = UbVar(v, w.W(n, tri0[i], b0[i]), w.Idx(tri0[i], b0[i]), n);
                        var rng = new Random(HashCode.Combine(seed, i, 3, n)); // common random numbers across variants
                        double win = 0, pos = 0, sg = 0;
                        for (var q = 0; q < rollouts; q++)
                        {
                            var tri = tri0[i]; var b = b0[i]; var r = n;
                            for (var t = 0; t < 400; t++)
                            {
                                var set = b + 1; var bc = BitOperations.PopCount((uint)set);
                                var draw = rng.Next(bc);
                                double tu = 0; int nextTri = -1, nextR = 0, nextB = 0;
                                for (var p = 0; p < 7; p++)
                                {
                                    if ((set >> p & 1) == 0) continue;
                                    var bn = bag.Next[b, p];
                                    UbKids(g, tri, p, kids);
                                    var gbest = 0f; int cb = -1, rb = 0;
                                    foreach (var (c, spin) in kids)
                                    {
                                        var r2 = spin ? r - 1 : r;
                                        var x = r2 == 0 ? 1f : UbVar(v, w.W(r2, c, bn), w.Idx(c, bn), r2);
                                        if (cb < 0 || x > gbest) { gbest = x; cb = c; rb = r2; }
                                    }
                                    tu += (double)gbest / bc;
                                    if (draw-- == 0) { nextTri = cb; nextR = rb; nextB = bn; }
                                }
                                var u = UbVar(v, w.W(r, tri, b), w.Idx(tri, b), r);
                                sg += tu - u; pos += Math.Max(0, tu - u);
                                if (nextTri < 0) break;            // dead end
                                if (nextR == 0) { win++; break; }
                                tri = nextTri; r = nextR; b = nextB;
                            }
                        }
                        rollWin[d, n - 1, v] = win / rollouts; rollPos[d, n - 1, v] = pos / rollouts; rollSigned[d, n - 1, v] = sg / rollouts;
                    }
            });
            Console.WriteLine($"C rollouts: {rollouts} per start/target/variant ({clock.Elapsed.TotalSeconds:F0}s)");

            var bc2 = new JsonObject { ["starts"] = D, ["dual_sequences"] = dualSeqs, ["rollouts"] = rollouts, ["dual_nodes"] = dualNodes, ["dual_skipped"] = dualSkipped,
                ["variants"] = new JsonArray(UbVariantNames.Select(x => (JsonNode)x).ToArray()) };
            for (var n = 1; n <= maxN; n++)
            {
                var o = new JsonObject();
                var ok = Enumerable.Range(0, D).Where(d => dualCount[d, n - 1] > 0).ToArray();
                var vstar = ok.Select(d => exact[pick[d], n - 1, 0]).ToArray();
                o["starts_used"] = ok.Length;
                o["exact_k0_mean"] = Math.Round(vstar.Average(), 5);
                for (var v = 0; v < UbVariants; v++)
                {
                    var vo = new JsonObject();
                    var dm = ok.Select(d => dualSum[d, n - 1, v] / dualCount[d, n - 1]).ToArray();
                    var sdw = ok.Select(d =>
                    {
                        var c = dualCount[d, n - 1]; var m = dualSum[d, n - 1, v] / c;
                        return c > 1 ? Math.Sqrt(Math.Max(0, (dualSq[d, n - 1, v] / c - m * m) * c / (c - 1))) : 0;
                    }).ToArray();
                    var gap = dm.Zip(vstar, (a, b) => a - b).ToArray();
                    var seGap = Math.Sqrt(ok.Select((d, j) => sdw[j] * sdw[j] / dualCount[d, n - 1]).Sum()) / ok.Length;
                    vo["dual_mean"] = Math.Round(dm.Average(), 5);
                    vo["dual_minus_exact_mean"] = Math.Round(gap.Average(), 5);
                    vo["dual_minus_exact_se"] = Math.Round(seGap, 5);
                    vo["per_sequence_sd_mean"] = Math.Round(sdw.Average(), 5);
                    vo["dual_minus_exact_min_start"] = Math.Round(gap.Min(), 5);
                    vo["dual_minus_exact_max_start"] = Math.Round(gap.Max(), 5);
                    vo["share_starts_gap_le_0.005"] = Math.Round(gap.Count(x => x <= 0.005) / (double)ok.Length, 4);
                    vo["share_starts_gap_le_0.02"] = Math.Round(gap.Count(x => x <= 0.02) / (double)ok.Length, 4);
                    // C
                    var all = Enumerable.Range(0, D).ToArray();
                    var vs = all.Select(d => exact[pick[d], n - 1, 0]).ToArray();
                    var resid = all.Select(d => u0[d, n - 1, v] + rollPos[d, n - 1, v]).ToArray();
                    vo["U_start_mean"] = Math.Round(all.Average(d => u0[d, n - 1, v]), 5);
                    vo["greedy_played_mean"] = Math.Round(all.Average(d => rollWin[d, n - 1, v]), 5);
                    vo["residual_pos_sum_mean"] = Math.Round(all.Average(d => rollPos[d, n - 1, v]), 5);
                    vo["residual_signed_sum_mean"] = Math.Round(all.Average(d => rollSigned[d, n - 1, v]), 5);
                    vo["residual_bound_mean"] = Math.Round(resid.Average(), 5);
                    vo["residual_bound_minus_exact_mean"] = Math.Round(resid.Zip(vs, (a, b) => a - b).Average(), 5);
                    vo["residual_bound_below_exact_by_0.005_share"] = Math.Round(resid.Zip(vs, (a, b) => a < b - 0.005 ? 1.0 : 0.0).Average(), 4);
                    vo["residual_bound_below_exact_by_0.02_share"] = Math.Round(resid.Zip(vs, (a, b) => a < b - 0.02 ? 1.0 : 0.0).Average(), 4);
                    o[UbVariantNames[v]] = vo;
                }
                bc2[$"P{n}"] = o;
            }
            result["BC_dual_and_residual_k0"] = bc2;
        }
        result["per_start"] = perStart;
        result["seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 1);
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s -> {outPath}");
    }
}
