// next-info: exact value of next-piece information in the 7-bag pilot world (research doc §10.10, §10.10c).
// World = BagValue's (pilot graph Subset(g, maxBump), MakeBag("full"), full hold 8, Heights/Ceiling as Pilot):
// a T placement must be a spin, any Kind != 0 placement counts as a spin (reads layer n-1), off-graph = 0.
// A player who sees k next pieces: the pre-reveal state is (s, h, hold, Q, b) with Q = the k known pieces
// (Q[0] is the piece played next) and b = bag remainder after Q. One step reveals p ~ uniform(b), the player
// plays Q[0] (k = 0: p itself) knowing Q[1..] + p, and the state becomes (s', h', hold', Q[1..] + p, Next[b, p]).
// Hold rules exactly as BagValue (hold-empty "hold" consumes the piece; swap places the held piece).
// k = 0 reproduces BagValue / layers-bag5 (checked against layers.f32 when refDir is given).
// Compression (all exact):
//   * only bag-consistent (Q, b) pairs are enumerated (k=5: 39,480 instead of 7^5 x 127);
//   * a (s, h, hold) triple whose k=0 value is 0 for every bag state is 0 for every k (a positive k-value needs
//     a winning piece sequence, which the k=0 player also wins with positive probability) -> stored sparse;
//   * layer n-1 is read only after a spin, so only spin-target (s, h) triples of layer n-1 are kept;
//   * store "u16" = fixed point 1/65535 (error measured against f32 at k=0/1, see quant_check in the output).
// Layer n is solved bag-ordered (as BagLayerOrdered): blocks (Q, b) by |b| ascending, full bag last, repeated
// until the largest change < tol. Start values: E over the first k reveals from the start's bag state.
// Check: first-spin Monte Carlo on the graph with an independently generated 7-bag sequence (queue and bag
// remainder recomputed from the sequence each step): score = layer n-1 value at the first spin (1 for n=1).
//
// Command
//   next-info <trans.bin> <maxBump> <kMax> <maxN> <startsJson> <out.json> <threads> <memGB> [store auto|f32|u16|u16s]
//             [mcGames] [refLayersDir|-] [heights] [qcheckK] [lookaheadJson|-] [kMin]
//   startsJson = bag-mc output (starts: s, h, hold, bag as B4 indices); starts are mapped by shape key.
//   u16s = level-streamed solve (SolveStream: only bag-size levels 7, m-1, m in memory; no Monte Carlo check).
//   auto = f32 if it fits memGB, else u16, else u16s; for k <= qcheckK also u16 and u16s (quant/stream checks).
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

internal interface INiStore<T> where T : unmanaged
{
    static abstract float Get(T v);
    static abstract T Put(float f);
    static abstract float Tol { get; }
    static abstract int Bytes { get; }
}

internal struct NiF32 : INiStore<float>
{
    public static float Get(float v) => v;
    public static float Put(float f) => f;
    public static float Tol => 1e-6f;
    public static int Bytes => 4;
}

internal struct NiU16 : INiStore<ushort>
{
    public static float Get(ushort v) => v * (1f / 65535f);
    public static ushort Put(float f) => (ushort)Math.Clamp((int)MathF.Round(f * 65535f), 0, 65535);
    public static float Tol => 1.5f / 65535f;
    public static int Bytes => 2;
}

internal static partial class Pilot
{
    private sealed class NiQSpace
    {
        public int K, Count;
        public int[] Q = [], B = [], Played = [], NextQ = [], Order = [], Pre = [];
        public float[] Prob = [];
        public Dictionary<(int Q, int B), int> Index = [];

        public static NiQSpace Build(int k, Bag bag)
        {
            var qs = new NiQSpace { K = k };
            var list = new List<(int Q, int B)>();
            var pre = new List<int>();
            void Dfs(int q, int len, int b, int b0)
            {
                if (len == k)
                {
                    if (qs.Index.TryAdd((q, b), list.Count)) { list.Add((q, b)); pre.Add(b0); }
                    else if (pre[qs.Index[(q, b)]] != b0) throw new InvalidOperationException("bag state before Q is not unique");
                    return;
                }
                var set = b + 1;
                for (var p = 0; p < 7; p++) if ((set >> p & 1) != 0) Dfs(q | p << (3 * len), len + 1, bag.Next[b, p], b0);
            }
            for (var b0 = 0; b0 < 127; b0++) Dfs(0, 0, b0, b0);
            qs.Pre = pre.ToArray();
            qs.Count = list.Count;
            qs.Q = list.Select(x => x.Q).ToArray();
            qs.B = list.Select(x => x.B).ToArray();
            qs.Played = list.Select(x => k == 0 ? -1 : x.Q & 7).ToArray();
            qs.Prob = list.Select(x => 1f / System.Numerics.BitOperations.PopCount((uint)(x.B + 1))).ToArray();
            qs.NextQ = new int[qs.Count * 7];
            for (var i = 0; i < qs.Count; i++)
            {
                var (q, b) = list[i];
                for (var p = 0; p < 7; p++)
                {
                    if (((b + 1) >> p & 1) == 0) { qs.NextQ[i * 7 + p] = -1; continue; }
                    var q2 = k == 0 ? 0 : (q >> 3) | p << (3 * (k - 1));
                    if (!qs.Index.TryGetValue((q2, bag.Next[b, p]), out var j)) throw new InvalidOperationException("q-space not closed");
                    qs.NextQ[i * 7 + p] = j;
                }
            }
            qs.Order = Enumerable.Range(0, qs.Count).OrderBy(i => System.Numerics.BitOperations.PopCount((uint)(qs.B[i] + 1))).ToArray();
            return qs;
        }

        /// <summary>Distribution of the pre-reveal q-state after revealing k pieces from bag state b0.</summary>
        public List<(int Qi, double Prob)> Reveal(int b0, Bag bag)
        {
            var res = new List<(int, double)>();
            void Dfs(int q, int len, int b, double pr)
            {
                if (len == K) { res.Add((Index[(q, b)], pr)); return; }
                var set = b + 1; var c = System.Numerics.BitOperations.PopCount((uint)set);
                for (var p = 0; p < 7; p++) if ((set >> p & 1) != 0) Dfs(q | p << (3 * len), len + 1, bag.Next[b, p], pr / c);
            }
            Dfs(0, 0, b0, 1.0);
            return res;
        }
    }

    /// <summary>Per bag-state class c (the bag state before Q; unique for k <= 6): live list and position map.
    /// Pos[c][i] = position of item i (triple, or spin-target index) in class c, -1 if dead.</summary>
    private sealed class NiClassLive
    {
        public int[][] Pos = [];
        public int[][] Tri = [];

        public static NiClassLive Build(ulong[] bits, int[]? items, int domain, int threads)
        {
            var l = new NiClassLive { Pos = new int[127][], Tri = new int[127][] };
            Parallel.For(0, 127, new ParallelOptions { MaxDegreeOfParallelism = threads }, c =>
            {
                var pos = new int[domain]; var tri = new List<int>();
                for (var i = 0; i < domain; i++)
                {
                    var t = items is null ? i : items[i];
                    if ((bits[t * 2 + (c >> 6)] >> (c & 63) & 1) != 0) { pos[i] = tri.Count; tri.Add(t); } else pos[i] = -1;
                }
                l.Pos[c] = pos; l.Tri[c] = tri.ToArray();
            });
            return l;
        }
    }

    private sealed class NiCtx<T, TS> where T : unmanaged where TS : INiStore<T>
    {
        public required Graph G;
        public required NiQSpace Qs;
        public required int N;
        public required int H;
        public required NiClassLive Cur;
        public required T[][] CurV;
        public required int[] SpinIdx;
        public NiClassLive? Prev;
        public T[][]? PrevV;
        public long NegH;

        private float PrevAt(int tri, int qn)
        {
            if (N == 1) return 1f;
            var si = SpinIdx[tri];
            if (si < 0) return 0f;
            var pos = Prev!.Pos[Qs.Pre[qn]][si];
            return pos < 0 ? 0f : TS.Get(PrevV![qn][pos]);
        }

        private float CurAt(int tri, int qn)
        {
            var pos = Cur.Pos[Qs.Pre[qn]][tri];
            return pos < 0 ? 0f : TS.Get(CurV[qn][pos]);
        }

        private void Place(int s, int h, int piece, int holdAfter, int qBase, int mask, Span<float> best)
        {
            var g = G;
            for (var t = g.Offsets[s * 7 + piece]; t < g.Offsets[s * 7 + piece + 1]; t++)
            {
                var kind = g.Kind[t];
                if (piece == TIndex && kind == 0) continue;
                if (h + g.MaxY[t] >= Ceiling) continue;
                var next = g.Next[t];
                if (next < 0) continue;
                var nh = h + g.DH[t];
                if (nh >= H) continue;
                if (nh < 0) { Interlocked.Increment(ref NegH); continue; }
                var tri = (next * H + nh) * 8 + holdAfter;
                if (kind != 0)
                {
                    if (N == 1) { for (var p = 0; p < 7; p++) if ((mask >> p & 1) != 0) best[p] = Math.Max(best[p], 1f); continue; }
                    var si = SpinIdx[tri];
                    if (si < 0) continue;
                    for (var p = 0; p < 7; p++)
                    {
                        if ((mask >> p & 1) == 0) continue;
                        var qn = Qs.NextQ[qBase + p]; var pos = Prev!.Pos[Qs.Pre[qn]][si];
                        if (pos >= 0) best[p] = Math.Max(best[p], TS.Get(PrevV![qn][pos]));
                    }
                }
                else
                {
                    for (var p = 0; p < 7; p++)
                    {
                        if ((mask >> p & 1) == 0) continue;
                        var qn = Qs.NextQ[qBase + p]; var pos = Cur.Pos[Qs.Pre[qn]][tri];
                        if (pos >= 0) best[p] = Math.Max(best[p], TS.Get(CurV[qn][pos]));
                    }
                }
            }
        }

        private void Act(int s, int h, int hold, int pp, int qBase, int mask, Span<float> best)
        {
            Place(s, h, pp, hold, qBase, mask, best);
            if (hold == HoldEmpty)
            {
                var tri = (s * H + h) * 8 + pp;
                for (var p = 0; p < 7; p++) if ((mask >> p & 1) != 0) best[p] = Math.Max(best[p], CurAt(tri, Qs.NextQ[qBase + p]));
            }
            else if (hold != pp) Place(s, h, hold, pp, qBase, mask, best);
        }

        public float Value(int qi, int triple)
        {
            Span<float> best = stackalloc float[7];
            best.Clear();
            var hold = triple & 7; var sh = triple >> 3; var h = sh % H; var s = sh / H;
            var set = Qs.B[qi] + 1; var qBase = qi * 7;
            if (Qs.K == 0) { for (var p = 0; p < 7; p++) if ((set >> p & 1) != 0) Act(s, h, hold, p, qBase, 1 << p, best); }
            else Act(s, h, hold, Qs.Played[qi], qBase, set, best);
            var total = 0f;
            for (var p = 0; p < 7; p++) if ((set >> p & 1) != 0) total += best[p];
            return total * Qs.Prob[qi];
        }

        public int Solve(int threads, out float lastDelta)
        {
            var passes = 0; lastDelta = 0;
            for (var pass = 0; pass < 300; pass++)
            {
                passes++;
                var maxDelta = 0f;
                var lk = new object();
                foreach (var qi in Qs.Order)
                {
                    var blk = CurV[qi]; var tris = Cur.Tri[Qs.Pre[qi]];
                    if (tris.Length == 0) continue;
                    Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(0, tris.Length, Math.Max(1024, tris.Length / (threads * 4) + 1)),
                        new ParallelOptions { MaxDegreeOfParallelism = threads }, () => 0f, (range, _, md) =>
                        {
                            for (var pos = range.Item1; pos < range.Item2; pos++)
                            {
                                var v = TS.Put(Value(qi, tris[pos]));
                                md = Math.Max(md, Math.Abs(TS.Get(v) - TS.Get(blk[pos])));
                                blk[pos] = v;
                            }
                            return md;
                        }, md => { lock (lk) maxDelta = Math.Max(maxDelta, md); });
                }
                lastDelta = maxDelta;
                if (maxDelta < TS.Tol) break;
            }
            return passes;
        }

        /// <summary>Level-streamed solve: level m = q-states with |b| = m reads only level m-1 (level 1 reads level 7),
        /// so a pass 1..7 keeps only levels 7(old), m-1, m in memory. Convergence on level 7. Each level's spin-target
        /// subset (next layer's prev) and its share of the start values are extracted when it is computed; the
        /// last pass's extraction is returned. CurV must hold nulls on entry.</summary>
        public int SolveStream(int threads, NiClassLive spinL, int[] startTri, List<(int Qi, double Prob)>[] startReveal,
            out float lastDelta, out T[][] newPrev, out double[] startVals, out double peakGb)
        {
            var lev = Qs.B.Select(b => System.Numerics.BitOperations.PopCount((uint)(b + 1))).ToArray();
            var byLev = Enumerable.Range(0, 8).Select(m => Enumerable.Range(0, Qs.Count).Where(i => lev[i] == m).ToArray()).ToArray();
            T[] Alloc(int qi) => new T[Cur.Tri[Qs.Pre[qi]].Length];
            foreach (var qi in byLev[7]) CurV[qi] = Alloc(qi);
            newPrev = new T[Qs.Count][]; startVals = new double[startTri.Length];
            var passes = 0; lastDelta = 0; peakGb = 0;
            var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
            for (var pass = 0; pass < 300; pass++)
            {
                passes++;
                var acc = new double[startTri.Length];
                var old7 = byLev[7].Select(qi => CurV[qi]).ToArray();
                for (var m = 1; m <= 7; m++)
                {
                    foreach (var qi in byLev[m]) CurV[qi] = Alloc(qi);
                    long held = 0; foreach (var a in CurV) if (a is not null) held += a.LongLength;
                    if (m == 7) foreach (var a in old7) held += a.LongLength;
                    peakGb = Math.Max(peakGb, held * (double)TS.Bytes / (1 << 30));
                    foreach (var qi in byLev[m])
                    {
                        var blk = CurV[qi]; var tris = Cur.Tri[Qs.Pre[qi]];
                        if (tris.Length == 0) continue;
                        Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(0, tris.Length, Math.Max(1024, tris.Length / (threads * 4) + 1)), po,
                            range => { for (var pos = range.Item1; pos < range.Item2; pos++) blk[pos] = TS.Put(Value(qi, tris[pos])); });
                    }
                    // extraction for this level
                    var np = newPrev;
                    Parallel.ForEach(byLev[m], po, qi =>
                    {
                        var c = Qs.Pre[qi]; var lst = spinL.Tri[c]; var cp = Cur.Pos[c];
                        var a = new T[lst.Length]; var src = CurV[qi];
                        for (var j = 0; j < lst.Length; j++) a[j] = src[cp[lst[j]]];
                        np[qi] = a;
                    });
                    Parallel.For(0, startTri.Length, po, i =>
                    {
                        double v = 0;
                        foreach (var (qi, pr) in startReveal[i])
                        {
                            if (lev[qi] != m) continue;
                            var pos = Cur.Pos[Qs.Pre[qi]][startTri[i]];
                            if (pos >= 0) v += pr * TS.Get(CurV[qi][pos]);
                        }
                        acc[i] += v;
                    });
                    if (m >= 2) foreach (var qi in byLev[m - 1]) CurV[qi] = null!;
                }
                foreach (var qi in byLev[6]) CurV[qi] = null!;
                var delta = 0f;
                for (var j = 0; j < byLev[7].Length; j++)
                {
                    var a = old7[j]; var b = CurV[byLev[7][j]];
                    for (var i = 0; i < a.Length; i++) delta = Math.Max(delta, Math.Abs(TS.Get(a[i]) - TS.Get(b[i])));
                }
                startVals = acc; lastDelta = delta;
                if (pass >= 1 && delta < TS.Tol) break;
            }
            return passes;
        }

        public float StartValue(int triple, List<(int Qi, double Prob)> reveal)
        {
            double v = 0;
            foreach (var (qi, pr) in reveal) { var pos = Cur.Pos[Qs.Pre[qi]][triple]; if (pos >= 0) v += pr * TS.Get(CurV[qi][pos]); }
            return (float)v;
        }

        /// <summary>First-spin Monte Carlo on the graph: a 7-bag sequence is drawn explicitly; the queue and the
        /// bag remainder of each step are recomputed from the sequence (not from NextQ). Greedy on this layer;
        /// score = layer n-1 value of the state right after the first spin (1 for n = 1), 0 if stuck / capped.</summary>
        public double McFirstSpin(int s, int h, int hold, int b0, Random rng, out bool qcheckFail)
        {
            qcheckFail = false;
            var k = Qs.K;
            var seq = new List<int>();
            var n0 = System.Numerics.BitOperations.PopCount((uint)(b0 + 1));
            void AddBag(int set) { var ps = Enumerable.Range(0, 7).Where(p => (set >> p & 1) != 0).ToArray(); rng.Shuffle(ps); seq.AddRange(ps); }
            AddBag(b0 + 1);
            int Rem(int m)
            {
                int set, from;
                if (m < n0) { set = b0 + 1; from = 0; }
                else { var r = (m - n0) % 7; set = 127; from = m - r; }
                for (var i = from; i < m; i++) set &= ~(1 << seq[i]);
                return (set == 0 ? 127 : set) - 1;
            }
            int Pack(int from) { var q = 0; for (var i = 0; i < k; i++) q |= seq[from + i] << (3 * i); return q; }
            for (var t = 0; t < 300; t++)
            {
                while (seq.Count < t + k + 2) AddBag(127);
                if (!Qs.Index.TryGetValue((Pack(t), Rem(t + k)), out var qi)) { qcheckFail = true; return 0; }
                var p = seq[t + k];
                var qn = Qs.NextQ[qi * 7 + p];
                if (qn < 0 || !Qs.Index.TryGetValue((Pack(t + 1), Rem(t + k + 1)), out var qn2) || qn2 != qn) { qcheckFail = true; return 0; }
                var pp = seq[t];
                if (k > 0 && Qs.Played[qi] != pp) { qcheckFail = true; return 0; }
                var bestV = -1f; int bs = -1, bh = 0, bHold = 0; var bSpin = false;
                void Consider(int piece, int holdAfter)
                {
                    var g = G;
                    for (var e = g.Offsets[s * 7 + piece]; e < g.Offsets[s * 7 + piece + 1]; e++)
                    {
                        var kind = g.Kind[e];
                        if (piece == TIndex && kind == 0) continue;
                        if (h + g.MaxY[e] >= Ceiling || g.Next[e] < 0) continue;
                        var nh = h + g.DH[e];
                        if (nh >= H || nh < 0) continue;
                        var tri = (g.Next[e] * H + nh) * 8 + holdAfter;
                        var v = kind != 0 ? PrevAt(tri, qn) : CurAt(tri, qn);
                        if (v > bestV) { bestV = v; bs = g.Next[e]; bh = nh; bHold = holdAfter; bSpin = kind != 0; }
                    }
                }
                Consider(pp, hold);
                if (hold == HoldEmpty)
                {
                    var v = CurAt((s * H + h) * 8 + pp, qn);
                    if (v > bestV) { bestV = v; bs = s; bh = h; bHold = pp; bSpin = false; }
                }
                else if (hold != pp) Consider(hold, pp);
                if (bs < 0) return 0;
                if (bSpin) return bestV;
                s = bs; h = bh; hold = bHold;
            }
            return 0;
        }
    }

    /// <summary>Exact liveness: bit b of triple x set iff some bag-consistent piece sequence from bag state b and
    /// some play reach n spins (n-1 after a spin; n = 1 spin child always live). Bag-ordered fixpoint.</summary>
    private static ulong[] NiLiveBits(Graph g, int H, Bag bag, ulong[]? prevBits, int threads)
    {
        var shapes = g.Shapes.Length; var triples = shapes * H * 8;
        var bits = new ulong[triples * 2];
        bool Get(ulong[] a, int tri, int b) => (a[tri * 2 + (b >> 6)] >> (b & 63) & 1) != 0;
        var order = Enumerable.Range(1, 127).OrderBy(x => System.Numerics.BitOperations.PopCount((uint)x)).ToArray();
        bool changed;
        do
        {
            changed = false;
            foreach (var set in order)
            {
                var b = set - 1;
                var any = 0;
                Parallel.For(0, triples, new ParallelOptions { MaxDegreeOfParallelism = threads }, tri =>
                {
                    if (Get(bits, tri, b)) return;
                    var hold = tri & 7; var sh = tri >> 3; var h = sh % H; var s = sh / H;
                    bool Place(int piece, int holdAfter, int bn)
                    {
                        for (var t = g.Offsets[s * 7 + piece]; t < g.Offsets[s * 7 + piece + 1]; t++)
                        {
                            var kind = g.Kind[t];
                            if (piece == TIndex && kind == 0) continue;
                            if (h + g.MaxY[t] >= Ceiling || g.Next[t] < 0) continue;
                            var nh = h + g.DH[t];
                            if (nh >= H || nh < 0) continue;
                            var ct = (g.Next[t] * H + nh) * 8 + holdAfter;
                            if (kind != 0) { if (prevBits is null || Get(prevBits, ct, bn)) return true; }
                            else if (Get(bits, ct, bn)) return true;
                        }
                        return false;
                    }
                    for (var p = 0; p < 7; p++)
                    {
                        if ((set >> p & 1) == 0) continue;
                        var bn = bag.Next[b, p];
                        var ok = Place(p, hold, bn);
                        if (!ok && hold == HoldEmpty) ok = Get(bits, (s * H + h) * 8 + p, bn);
                        else if (!ok && hold != p) ok = Place(hold, p, bn);
                        if (ok)
                        {
                            Interlocked.Or(ref bits[tri * 2 + (b >> 6)], 1UL << (b & 63));
                            any = 1;
                            return;
                        }
                    }
                });
                if (any != 0) changed = true;
            }
        } while (changed);
        return bits;
    }

    private sealed record NiStart(string Kind, int Id, int S, int H, int Hold, int B);

    public static void NextInfo(string transPath, int maxBump, int kMax, int maxN, string startsPath, string outPath, int threads,
        double memGB, string store, int mcGames, string refDir, int H, int qcheckK, string? laPath, int kMin = 0)
    {
        var clock = Stopwatch.StartNew();
        var bag = MakeBag("full");
        var gAll = Load(transPath);
        var g4 = Subset(gAll, 4);
        var g = maxBump == 4 ? g4 : Subset(gAll, maxBump);
        gAll = null!;
        var shapes = g.Shapes.Length; var triples = shapes * H * 8;
        Console.WriteLine($"world: maxBump={maxBump} shapes={shapes} heights={H} triples={triples:N0} transitions={g.Next.Length:N0} ({clock.Elapsed.TotalSeconds:F0}s)");

        // starts (bag-mc's 527) mapped by shape key, plus all shapes at h=0, hold empty, fresh bag
        var starts = new List<NiStart>();
        var sj = JsonNode.Parse(File.ReadAllText(startsPath))!["starts"]!.AsArray();
        var dropped = 0;
        foreach (var o in sj)
        {
            var key = g4.Shapes[o!["s"]!.GetValue<int>()];
            var h = o["h"]!.GetValue<int>();
            if (!g.Index.TryGetValue(key, out var s) || h >= H) { dropped++; continue; }
            starts.Add(new NiStart(o["kind"]!.GetValue<string>(), o["id"]!.GetValue<int>(), s, h, o["hold"]!.GetValue<int>(), o["bag"]!.GetValue<int>() - 1));
        }
        var nStarts = starts.Count;
        for (var s = 0; s < shapes; s++) starts.Add(new NiStart("fresh_h0", -1, s, 0, HoldEmpty, 126));
        int Tri(NiStart st) => (st.S * H + st.H) * 8 + st.Hold;
        Console.WriteLine($"starts: {nStarts} from {startsPath} (dropped {dropped} not in world) + {shapes} fresh_h0");

        // exact liveness and spin targets
        var spinSH = new bool[shapes * H];
        for (var s = 0; s < shapes; s++)
            for (var p = 0; p < 7; p++)
                for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
                {
                    if (g.Kind[t] == 0 || g.Next[t] < 0) continue;
                    for (var h = 0; h < H; h++)
                    {
                        if (h + g.MaxY[t] >= Ceiling) continue;
                        var nh = h + g.DH[t];
                        if (nh >= 0 && nh < H) spinSH[g.Next[t] * H + nh] = true;
                    }
                }
        var liveBits = new ulong[maxN + 1][];
        var spinTri = Enumerable.Range(0, triples).Where(t => spinSH[t >> 3]).ToArray();
        var spinIdx = new int[triples]; Array.Fill(spinIdx, -1);
        for (var i = 0; i < spinTri.Length; i++) spinIdx[spinTri[i]] = i;
        var classCnt = new long[maxN + 1, 127]; var spinClassCnt = new long[maxN + 1, 127];
        var worldNode = new JsonObject { ["max_bump"] = maxBump, ["shapes"] = shapes, ["heights"] = H, ["ceiling"] = Ceiling, ["triples"] = triples, ["transitions"] = g.Next.Length,
            ["spin_target_sh_share"] = Math.Round(spinSH.Count(x => x) / (double)spinSH.Length, 4) };
        var liveArr = new JsonArray();
        for (var n = 1; n <= maxN; n++)
        {
            liveBits[n] = NiLiveBits(g, H, bag, n == 1 ? null : liveBits[n - 1], threads);
            var lb = liveBits[n];
            var liveTri = 0L; long liveSB = 0, spinSB = 0;
            for (var t = 0; t < triples; t++)
            {
                if ((lb[t * 2] | lb[t * 2 + 1]) != 0) liveTri++;
                for (var c = 0; c < 127; c++)
                    if ((lb[t * 2 + (c >> 6)] >> (c & 63) & 1) != 0) { classCnt[n, c]++; liveSB++; if (spinIdx[t] >= 0) { spinClassCnt[n, c]++; spinSB++; } }
            }
            liveArr.Add(new JsonObject { ["n"] = n, ["live_triples"] = liveTri, ["live_share"] = Math.Round(liveTri / (double)triples, 4),
                ["live_state_bag_share"] = Math.Round(liveSB / (127.0 * triples), 4), ["spin_target_live_state_bag"] = spinSB });
            Console.WriteLine($"live n={n}: triples {liveTri:N0} ({100.0 * liveTri / triples:F1}%) state-bag {100.0 * liveSB / (127.0 * triples):F1}% spin-target state-bag {spinSB:N0} ({clock.Elapsed.TotalSeconds:F0}s)");
        }
        worldNode["live"] = liveArr;

        var result = new JsonObject
        {
            ["command"] = "next-info", ["trans"] = transPath, ["starts_file"] = startsPath, ["threads"] = threads, ["mem_gb_budget"] = memGB,
            ["model"] = "BagValue world (Subset(maxBump), 7-bag full remainder, full hold 8, T must spin, any Kind!=0 placement is a spin); k = next pieces visible besides the current piece; pre-reveal state (s,h,hold,Q[k],bag remainder after Q)",
            ["world"] = worldNode,
        };
        var kNodes = new JsonObject();
        // values[k][n][start]
        var values = new Dictionary<(int K, string Store), float[][]>();
        var mcRes = new Dictionary<(int K, int N), double[]>();

        for (var k = kMin; k <= kMax; k++)
        {
            var qs = NiQSpace.Build(k, bag);
            long maxElems = 0;
            var qPerClass = new long[127]; foreach (var c in qs.Pre) qPerClass[c]++;
            for (var n = 1; n <= maxN; n++)
            {
                long e = 0;
                for (var c = 0; c < 127; c++) e += qPerClass[c] * (classCnt[n, c] + (n > 1 ? spinClassCnt[n - 1, c] : 0) + spinClassCnt[n, c]);
                maxElems = Math.Max(maxElems, e);
            }
            var posBytes = 127.0 * 4 * (triples + 2.0 * spinTri.Length);
            double Gb(int bytes) => (maxElems * (double)bytes + posBytes) / (1 << 30);
            var levQ = qs.B.Select(b => System.Numerics.BitOperations.PopCount((uint)(b + 1))).ToArray();
            long streamElems = 0;
            for (var n = 1; n <= maxN; n++)
            {
                var e = new long[8]; long sp = 0;
                for (var qi = 0; qi < qs.Count; qi++) { e[levQ[qi]] += classCnt[n, qs.Pre[qi]]; sp += (n > 1 ? spinClassCnt[n - 1, qs.Pre[qi]] : 0) + spinClassCnt[n, qs.Pre[qi]]; }
                for (var m = 1; m <= 7; m++) streamElems = Math.Max(streamElems, e[7] + e[m - 1] + e[m] + (m == 7 ? e[7] : 0) + sp);
            }
            double GbS(int bytes) => (streamElems * (double)bytes + posBytes) / (1 << 30);
            var kNode = new JsonObject { ["q_states"] = qs.Count, ["est_gb_f32"] = Math.Round(Gb(4), 2), ["est_gb_u16"] = Math.Round(Gb(2), 2), ["est_gb_u16_stream"] = Math.Round(GbS(2), 2) };
            Console.WriteLine($"k={k}: q-states={qs.Count} est f32 {Gb(4):F1} GB, u16 {Gb(2):F1} GB, u16 stream {GbS(2):F1} GB");
            var stores = new List<string>();
            if (store == "f32" || store == "auto") { if (Gb(4) <= memGB) stores.Add("f32"); }
            if (store == "u16" || (store == "auto" && (stores.Count == 0 || k <= qcheckK))) { if (Gb(2) <= memGB) stores.Add("u16"); }
            if (store == "u16s" || (store == "auto" && (stores.Count == 0 || k <= qcheckK))) { if (GbS(2) <= memGB) stores.Add("u16s"); }
            if (stores.Count == 0) { kNode["skipped"] = $"estimate exceeds {memGB} GB"; kNodes[$"k{k}"] = kNode; Console.WriteLine($"k={k}: skipped (memory)"); continue; }
            var reveal = new Dictionary<int, List<(int Qi, double Prob)>>();
            foreach (var st in starts) if (!reveal.ContainsKey(st.B)) reveal[st.B] = qs.Reveal(st.B, bag);
            foreach (var st0 in stores)
            {
                var vals = new float[maxN + 1][];
                var sNode = new JsonObject();
                var useMc = st0 == stores[0];
                var stream = st0 == "u16s";
                if (st0 == "f32") RunK<float, NiF32>(); else RunK<ushort, NiU16>();
                values[(k, st0)] = vals;
                kNode[st0] = sNode;

                void RunK<T, TS>() where T : unmanaged where TS : INiStore<T>
                {
                    NiClassLive? prevL = null; T[][]? prevV = null;
                    for (var n = 1; n <= maxN; n++)
                    {
                        var lc = Stopwatch.StartNew();
                        var curV = new T[qs.Count][];
                        var curL = NiClassLive.Build(liveBits[n], null, triples, threads);
                        if (stream)
                        {
                            var sctx = new NiCtx<T, TS> { G = g, Qs = qs, N = n, H = H, Cur = curL, CurV = curV, SpinIdx = spinIdx, Prev = prevL, PrevV = prevV };
                            var snl = NiClassLive.Build(liveBits[n], spinTri, spinTri.Length, threads);
                            var sp = sctx.SolveStream(threads, snl, starts.Select(Tri).ToArray(), starts.Select(st => reveal[st.B]).ToArray(),
                                out var sDelta, out var sPrev, out var sVals, out var peak);
                            var sv = sVals.Select(x => (float)x).ToArray();
                            vals[n] = sv;
                            sNode[$"P{n}"] = new JsonObject { ["mode"] = "level-streamed", ["passes"] = sp, ["last_delta"] = sDelta, ["seconds"] = Math.Round(lc.Elapsed.TotalSeconds, 1),
                                ["neg_h_edges"] = sctx.NegH, ["value_arrays_peak_gb"] = Math.Round(peak, 2),
                                ["mean_all"] = Math.Round(sv.Take(nStarts).Average(), 5), ["mean_fresh_h0"] = Math.Round(sv.Skip(nStarts).Average(), 5) };
                            prevL = snl; prevV = sPrev; sctx = null!; curV = null!; curL = null!;
                            GC.Collect(2, GCCollectionMode.Forced, true, true);
                            sNode[$"P{n}"]!["working_set_gb"] = Math.Round(Environment.WorkingSet / (double)(1 << 30), 2);
                            Console.WriteLine($"k={k} {st0} P{n}: mean(all {nStarts})={sv.Take(nStarts).Average():F5} fresh_h0={sv.Skip(nStarts).Average():F5} passes={sp} delta={sDelta:E1} peak={peak:F1}GB {lc.Elapsed.TotalSeconds:F0}s ws={Environment.WorkingSet / (double)(1 << 30):F1}GB total {clock.Elapsed.TotalMinutes:F1}min");
                            continue;
                        }
                        for (var i = 0; i < qs.Count; i++) curV[i] = new T[curL.Tri[qs.Pre[i]].Length];
                        var ctx = new NiCtx<T, TS> { G = g, Qs = qs, N = n, H = H, Cur = curL, CurV = curV, SpinIdx = spinIdx, Prev = prevL, PrevV = prevV };
                        var passes = ctx.Solve(threads, out var lastDelta);
                        var v = new float[starts.Count];
                        Parallel.For(0, starts.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, i => v[i] = ctx.StartValue(Tri(starts[i]), reveal[starts[i].B]));
                        vals[n] = v;
                        var ln = new JsonObject { ["passes"] = passes, ["last_delta"] = lastDelta, ["seconds"] = Math.Round(lc.Elapsed.TotalSeconds, 1), ["neg_h_edges"] = ctx.NegH,
                            ["mean_all"] = Math.Round(v.Take(nStarts).Average(), 5), ["mean_fresh_h0"] = Math.Round(v.Skip(nStarts).Average(), 5) };
                        // k=0 reference check against exported layers (BagLayerOrdered, f32)
                        if (k == 0 && refDir != "-" && maxBump == 4 && H == Heights)
                        {
                            var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(refDir, "meta.json")))!;
                            if (n <= meta["max_n"]!.GetValue<int>())
                            {
                                var size = meta["size"]!.GetValue<long>();
                                using var fs = File.OpenRead(Path.Combine(refDir, "layers.f32"));
                                fs.Position = (n - 1) * size * 4;
                                var buf = new float[127 * 8 * H];
                                double maxDiff = 0; long cmp = 0, zeroMismatch = 0;
                                for (var s = 0; s < shapes; s++)
                                {
                                    fs.ReadExactly(MemoryMarshal.AsBytes(buf.AsSpan()));
                                    for (var h = 0; h < H; h++)
                                        for (var hold = 0; hold < 8; hold++)
                                        {
                                            var tri = (s * H + h) * 8 + hold;
                                            for (var b = 0; b < 127; b++)
                                            {
                                                var pos = curL.Pos[b][tri];
                                                var r = buf[(h * 8 + hold) * 127 + b];
                                                var mine = pos < 0 ? 0f : TS.Get(curV[b][pos]);
                                                maxDiff = Math.Max(maxDiff, Math.Abs(r - mine)); cmp++;
                                                if ((r > 0) != (mine > 0)) zeroMismatch++;
                                            }
                                        }
                                }
                                ln["ref_check"] = new JsonObject { ["values"] = cmp, ["max_abs_diff"] = maxDiff, ["zero_pattern_mismatch"] = zeroMismatch };
                                Console.WriteLine($"  ref check n={n}: values={cmp:N0} maxAbsDiff={maxDiff:E2} zeroMismatch={zeroMismatch}");
                            }
                        }
                        if (useMc && mcGames > 0)
                        {
                            var sc = new double[nStarts]; long fails = 0;
                            Parallel.For(0, nStarts, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
                            {
                                var st = starts[i]; double sum = 0;
                                for (var gm = 0; gm < mcGames; gm++)
                                {
                                    var rng = new Random(HashCode.Combine(st.Id, n, gm, 77));
                                    sum += ctx.McFirstSpin(st.S, st.H, st.Hold, st.B, rng, out var f);
                                    if (f) Interlocked.Increment(ref fails);
                                }
                                sc[i] = sum / mcGames;
                            });
                            mcRes[(k, n)] = sc;
                            var d = Enumerable.Range(0, nStarts).Select(i => sc[i] - v[i]).ToArray();
                            var dm = d.Average(); var sd = Math.Sqrt(d.Sum(x => (x - dm) * (x - dm)) / Math.Max(1, d.Length - 1));
                            ln["mc_first_spin"] = new JsonObject { ["games_per_start"] = mcGames, ["mc_mean"] = Math.Round(sc.Average(), 5), ["pred_mean"] = Math.Round(v.Take(nStarts).Average(), 5),
                                ["mc_minus_pred"] = Math.Round(dm, 5), ["ci95_half"] = Math.Round(1.96 * sd / Math.Sqrt(d.Length), 5), ["queue_check_failures"] = fails };
                            Console.WriteLine($"  mc n={n}: mc={sc.Average():F4} pred={v.Take(nStarts).Average():F4} diff={dm:+0.0000;-0.0000}±{1.96 * sd / Math.Sqrt(d.Length):F4} qfail={fails}");
                        }
                        // keep only spin targets of this layer for layer n+1
                        prevL = null; prevV = null; ctx.Prev = null; ctx.PrevV = null;
                        var nl = NiClassLive.Build(liveBits[n], spinTri, spinTri.Length, threads);
                        var nv = new T[qs.Count][];
                        Parallel.For(0, qs.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, qi =>
                        {
                            var c = qs.Pre[qi]; var lst = nl.Tri[c]; var cp = curL.Pos[c];
                            var a = new T[lst.Length]; var src = curV[qi];
                            for (var j = 0; j < lst.Length; j++) a[j] = src[cp[lst[j]]];
                            nv[qi] = a;
                        });
                        curL = null!;
                        prevL = nl; prevV = nv; curV = null!; ctx = null!;
                        GC.Collect(2, GCCollectionMode.Forced, true, true);
                        ln["working_set_gb"] = Math.Round(Environment.WorkingSet / (double)(1 << 30), 2);
                        sNode[$"P{n}"] = ln;
                        Console.WriteLine($"k={k} {st0} P{n}: mean(all {nStarts})={v.Take(nStarts).Average():F5} fresh_h0={v.Skip(nStarts).Average():F5} passes={passes} delta={lastDelta:E1} {lc.Elapsed.TotalSeconds:F0}s ws={Environment.WorkingSet / (double)(1 << 30):F1}GB total {clock.Elapsed.TotalMinutes:F1}min");
                    }
                }
            }
            kNodes[$"k{k}"] = kNode;
            // partial output after every k
            result["k"] = kNodes;
            NiSummary(result, values, starts, nStarts, maxN, kMax, laPath);
            result["total_seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 1);
            File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        Console.WriteLine($"done {clock.Elapsed.TotalMinutes:F1} min -> {outPath}");
    }

    private static void NiSummary(JsonObject result, Dictionary<(int K, string Store), float[][]> values, List<NiStart> starts, int nStarts, int maxN, int kMax, string? laPath)
    {
        float[][]? Best(int k) => values.TryGetValue((k, "f32"), out var a) ? a : values.TryGetValue((k, "u16"), out var b) ? b : values.TryGetValue((k, "u16s"), out var c) ? c : null;
        // quantization check
        var qc = new JsonObject();
        for (var k = 0; k <= kMax; k++)
            if (values.TryGetValue((k, "f32"), out var f) && values.TryGetValue((k, "u16"), out var u))
            {
                var o = new JsonObject();
                for (var n = 1; n <= maxN; n++)
                {
                    var d = Enumerable.Range(0, starts.Count).Select(i => (double)u[n][i] - f[n][i]).ToArray();
                    o[$"P{n}"] = new JsonObject { ["max_abs_diff_starts"] = Math.Round(d.Max(Math.Abs), 6), ["mean_diff_starts"] = Math.Round(d.Average(), 7) };
                }
                qc[$"k{k}"] = o;
            }
        result["quant_check_u16_minus_f32"] = qc;
        var sc = new JsonObject();
        for (var k = 0; k <= kMax; k++)
            if (values.TryGetValue((k, "u16"), out var u) && values.TryGetValue((k, "u16s"), out var st))
            {
                var o = new JsonObject();
                for (var n = 1; n <= maxN; n++)
                {
                    var d = Enumerable.Range(0, starts.Count).Select(i => (double)st[n][i] - u[n][i]).ToArray();
                    o[$"P{n}"] = new JsonObject { ["max_abs_diff_starts"] = Math.Round(d.Max(Math.Abs), 6), ["mean_diff_starts"] = Math.Round(d.Average(), 7) };
                }
                sc[$"k{k}"] = o;
            }
        result["stream_check_u16s_minus_u16"] = sc;
        var groups = new (string Name, Func<NiStart, bool> Sel)[]
        {
            ("all", st => st.Kind != "fresh_h0"), ("replay", st => st.Kind == "replay"), ("random", st => st.Kind == "random"), ("fresh_h0", st => st.Kind == "fresh_h0"),
        };
        var curve = new JsonObject();
        foreach (var (name, sel) in groups)
        {
            var ids = Enumerable.Range(0, starts.Count).Where(i => sel(starts[i])).ToArray();
            if (ids.Length == 0) continue;
            var go = new JsonObject { ["starts"] = ids.Length };
            for (var n = 1; n <= maxN; n++)
            {
                var no = new JsonObject();
                var means = new JsonArray();
                for (var k = 0; k <= kMax; k++)
                {
                    var a = Best(k); if (a is null) { means.Add(null); continue; }
                    means.Add(Math.Round(ids.Average(i => (double)a[n][i]), 5));
                    var b = k == 0 ? null : Best(k - 1);
                    if (b is null || Best(0) is null) continue;
                    var gain = ids.Select(i => (double)a[n][i] - b[n][i]).OrderBy(x => x).ToArray();
                    double Q(double q) => gain[(int)Math.Min(gain.Length - 1, Math.Floor(q * gain.Length))];
                    var g0 = ids.Select(i => (double)a[n][i] - Best(0)![n][i]).ToArray();
                    no[$"gain_k{k - 1}_to_k{k}"] = new JsonObject
                    {
                        ["mean"] = Math.Round(gain.Average(), 5), ["p10"] = Math.Round(Q(0.1), 5), ["p50"] = Math.Round(Q(0.5), 5), ["p90"] = Math.Round(Q(0.9), 5),
                        ["max"] = Math.Round(gain[^1], 5), ["min"] = Math.Round(gain[0], 6), ["share_gt_0.01"] = Math.Round(gain.Count(x => x > 0.01) / (double)gain.Length, 4),
                        ["share_gt_0.05"] = Math.Round(gain.Count(x => x > 0.05) / (double)gain.Length, 4), ["mean_total_from_k0"] = Math.Round(g0.Average(), 5),
                    };
                }
                no["mean_by_k"] = means;
                go[$"P{n}"] = no;
            }
            curve[name] = go;
        }
        result["curve"] = curve;
        // per-start values (bag-mc starts only)
        var per = new JsonArray();
        for (var i = 0; i < nStarts; i++)
        {
            var o = new JsonObject { ["kind"] = starts[i].Kind, ["id"] = starts[i].Id, ["s"] = starts[i].S, ["h"] = starts[i].H, ["hold"] = starts[i].Hold, ["bag"] = starts[i].B + 1 };
            for (var n = 1; n <= maxN; n++)
            {
                var arr = new JsonArray();
                for (var k = 0; k <= kMax; k++) { var a = Best(k); arr.Add(a is null ? null : Math.Round(a[n][i], 5)); }
                o[$"P{n}_by_k"] = arr;
            }
            per.Add(o);
        }
        result["starts"] = per;
        // full-board lookahead MC (m5c2 net): played means by depth d (= current + d known next pieces)
        if (laPath is not null && File.Exists(laPath))
        {
            var la = JsonNode.Parse(File.ReadAllText(laPath))!["groups"]!.AsObject();
            var cmp = new JsonObject { ["source"] = laPath, ["note"] = "beam/net-leaf lookahead policy (lower bound of the optimum), not exact; d = known next pieces" };
            foreach (var (gname, gnode) in la)
            {
                var go = new JsonObject();
                for (var n = 1; n <= 5; n++)
                {
                    var arr = new JsonArray();
                    for (var d = 0; d <= 9; d++)
                    {
                        var dn = gnode![$"d{d}"]; if (dn is null) break;
                        arr.Add(dn[$"P{n}"]!["played_mean"]!.GetValue<double>());
                    }
                    go[$"P{n}_played_by_d"] = arr;
                }
                cmp[gname] = go;
            }
            result["fullboard_lookahead_mc"] = cmp;
        }
    }
}
