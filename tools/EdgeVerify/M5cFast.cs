// M5c runtime, latency work (research doc §10.10c, follow-up of M5cRuntime.cs; v2 net A_m5c2_final_seed0.pt).
//
// Commands
//   m5c-qcheck <weights dir> <in.bin> <threads> [out.json]
//     fp32 vs int8 (MlpQ) on 83-byte state records: max |diff| per output, 2-decimal display mismatches, and the
//     throughput of both nets (us/state) on the same batch.
//   m5c-bench key=value ...
//     weights=<dir> boards=<jsonl> out=<json> [roots=500] [threads=8] [kmin=0] [kmax=3] [beam=64] [chance=3]
//     [cap=max] [net=fp32|int8] [mode=indep|seq] [seqs=50] [seqlen=10] [cache=off|on|both] [values=<f32 out>]
//     [ref=<f32 from another run on the same roots>] [refk=<list of k in ref, default kmin..kmax>]
//     mode=indep: the roots of m5c-search (same rng, same order). mode=seq: `seqs` games of `seqlen` consecutive
//     roots; the trajectory is fixed by the k = 0, fp32, beam 64 / chance 3 search (best root child by the mean over
//     n of the root-relative backed value), so every config sees the same roots. cache=on keeps the net values of
//     the previous query (and the current one) by exact state; the values are bit-identical with and without it.
//     cap = at most `cap` expanded nodes per chance level below the first (top by Level.Score), after the per
//     (parent, piece) top `chance`.
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Nodes;

static partial class M5cRuntime
{
    interface INet
    {
        void Evaluate(float[] x, int rows, float[] y, int threads);
    }

    // ---------- helpers used by Query ----------
    static void CapExpanded(Level lv, int cap)
    {
        var idx = new List<int>();
        for (var i = 0; i < lv.Expand.Length; i++) if (lv.Expand[i]) idx.Add(i);
        if (idx.Count <= cap) return;
        var sc = idx.Select(i => -lv.Score(i)).ToArray();
        var ia = idx.ToArray();
        Array.Sort(sc, ia);
        for (var i = cap; i < ia.Length; i++) lv.Expand[ia[i]] = false;
    }

    /// <summary>Root child (level 1 state) with the best mean over n of the root-relative backed value.</summary>
    static Key BestRootChild(Level root, Level l1, float[] cv)
    {
        var best = float.NegativeInfinity;
        var bestKey = default(Key);
        for (var gi = root.NodeGroupStart[0]; gi < root.NodeGroupStart[1]; gi++)
            for (var e = root.GroupEdgeStart[gi]; e < root.GroupEdgeStart[gi + 1]; e++)
            {
                var b = root.EdgeTarget[e] * MAXN;
                var s = 0f;
                for (var n = 0; n < MAXN; n++)
                    s += root.EdgeSpin[e] != 0 ? (n == 0 ? 1f : cv[b + n - 1]) : cv[b + n];
                if (s > best) { best = s; bestKey = l1.States[root.EdgeTarget[e]]; }
            }
        return bestKey;
    }

    static void EvalKeys(INet net, IReadOnlyList<Key> keys, float[] outV, int threads, ParallelOptions po)
    {
        var nl = keys.Count;
        if (nl == 0) return;
        const int chunk = 16384;
        var cs = Math.Min(chunk, nl);
        var xc = new float[cs * NF];
        var yc = new float[cs * MAXN];
        for (var c0 = 0; c0 < nl; c0 += chunk)
        {
            var m = Math.Min(chunk, nl - c0);
            Parallel.For(0, (m + 255) / 256, po, () => new ushort[40], (c, _, rows) =>
            {
                for (var i = c * 256; i < Math.Min(m, (c + 1) * 256); i++)
                {
                    keys[c0 + i].Rows(rows);
                    Features(rows, keys[c0 + i].Hold, keys[c0 + i].Bag, xc.AsSpan(i * NF, NF));
                }
                return rows;
            }, _ => { });
            net.Evaluate(xc, m, yc, threads);
            Array.Copy(yc, 0, outV, (long)c0 * MAXN, (long)m * MAXN);
        }
    }

    // ---------- cross-query transposition cache of net values ----------
    [InlineArray(MAXN)]
    struct V5 { float _e; }

    sealed class NetCache
    {
        Dictionary<Key, V5> prev = new(), cur = new();
        public long Hits, Misses;

        public void Rotate() { prev = cur; cur = new Dictionary<Key, V5>(prev.Count); }
        public void Reset() { prev = new(); cur = new(); }

        public void EvalLevel(INet net, Level lv, int threads, ParallelOptions po)
        {
            var n = lv.States.Count;
            var miss = new List<int>();
            var missKeys = new List<Key>();
            for (var i = 0; i < n; i++)
            {
                var k = lv.States[i];
                if (cur.TryGetValue(k, out var v) || prev.TryGetValue(k, out v))
                {
                    for (var j = 0; j < MAXN; j++) lv.NetV[i * MAXN + j] = v[j];
                    cur[k] = v;
                    Hits++;
                }
                else { miss.Add(i); missKeys.Add(k); }
            }
            Misses += miss.Count;
            var mv = new float[miss.Count * MAXN];
            EvalKeys(net, missKeys, mv, threads, po);
            for (var t = 0; t < miss.Count; t++)
            {
                var v = new V5();
                for (var j = 0; j < MAXN; j++) { v[j] = mv[t * MAXN + j]; lv.NetV[miss[t] * MAXN + j] = v[j]; }
                cur[missKeys[t]] = v;
            }
        }
    }

    // ---------- int8 net: hidden 1024 x 1024 layers with AVX-VNNI (u8 activations per row, s8 weights per output) ----------
    sealed class MlpQ : INet
    {
        const int RT = 6, OB = 16, ROW_CHUNK = 240, OB_GROUP = 8;
        readonly Mlp f;
        readonly sbyte[][] qw;
        readonly float[][] sw;
        readonly bool[] quant;
        float[] bufX = [], bufF = [], bufG = [], sa = [];
        byte[] bufQ = [];

        public MlpQ(Mlp fp)
        {
            if (!AvxVnni.IsSupported) throw new PlatformNotSupportedException("AVX-VNNI");
            f = fp;
            var L = f.In.Length;
            qw = new sbyte[L][];
            sw = new float[L][];
            // M5C_QLAYERS = comma list of the hidden layers (1..L-2) run in int8 (default: all)
            var ql = Environment.GetEnvironmentVariable("M5C_QLAYERS");
            quant = new bool[L];
            for (var l = 1; l < L - 1; l++) quant[l] = string.IsNullOrEmpty(ql) || ql.Split(',').Contains(l.ToString());
            for (var l = 1; l < L - 1; l++)
            {
                if (!quant[l]) continue;
                int fin = f.In[l], pad = f.OutPad[l];
                if (fin % 4 != 0) throw new InvalidDataException("fin % 4");
                var pk = f.packed[l];
                var q = new sbyte[pad * fin];
                var s = new float[pad];
                for (var o = 0; o < pad; o++)
                {
                    int ob = o / OB, j = o % OB;
                    var mx = 0f;
                    for (var i = 0; i < fin; i++) mx = Math.Max(mx, Math.Abs(pk[(ob * fin + i) * OB + j]));
                    var sc = mx > 0 ? mx / 127f : 1f;
                    s[o] = sc;
                    for (var i = 0; i < fin; i++)
                    {
                        var v = (int)MathF.Round(pk[(ob * fin + i) * OB + j] / sc);
                        q[((ob * (fin / 4) + i / 4) * OB + j) * 4 + i % 4] = (sbyte)Math.Clamp(v, -127, 127);
                    }
                }
                qw[l] = q;
                sw[l] = s;
            }
        }

        static void Items(int rp, int nob, int threads, Action<int, int, int, int> body)
        {
            var nrc = (rp + ROW_CHUNK - 1) / ROW_CHUNK;
            var nog = (nob + OB_GROUP - 1) / OB_GROUP;
            var items = nrc * nog;
            void Item(int it)
            {
                int rc = it / nog, og = it % nog;
                body(rc * ROW_CHUNK, Math.Min(rp, (rc + 1) * ROW_CHUNK), og * OB_GROUP, Math.Min(nob, (og + 1) * OB_GROUP));
            }
            if (threads > 1 && items > 1) Parallel.For(0, items, new ParallelOptions { MaxDegreeOfParallelism = threads }, Item);
            else for (var it = 0; it < items; it++) Item(it);
        }

        public void Evaluate(float[] x, int rows, float[] y, int threads)
        {
            var L = f.In.Length;
            var rp = (rows + RT - 1) / RT * RT;
            var width = f.OutPad.Max();
            if (bufF.Length < rp * width)
            {
                bufF = new float[rp * width]; bufG = new float[rp * width]; bufQ = new byte[rp * width]; sa = new float[rp];
                bufX = new float[rp * NF];
            }
            Array.Clear(bufX, 0, rp * NF);
            Array.Copy(x, bufX, rows * NF);
            Items(rp, f.OutPad[0] / OB, threads, (r0, r1, o0, o1) => f.Kernel(0, bufX, NF, bufF, f.OutPad[0], r0, r1, o0, o1, true));
            var stride = f.OutPad[0];
            for (var l = 1; l < L - 1; l++)
            {
                var (st, li) = (stride, l);
                if (!quant[l])
                {
                    Items(rp, f.OutPad[l] / OB, threads, (r0, r1, o0, o1) => f.Kernel(li, bufF, st, bufG, f.OutPad[li], r0, r1, o0, o1, true));
                    (bufF, bufG) = (bufG, bufF);
                    stride = f.OutPad[l];
                    continue;
                }
                var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
                Parallel.For(0, (rp + 63) / 64, po, c =>
                {
                    for (var r = c * 64; r < Math.Min(rp, (c + 1) * 64); r++) QuantRow(bufF.AsSpan(r * st, st), bufQ.AsSpan(r * st, st), out sa[r]);
                });
                Items(rp, f.OutPad[l] / OB, threads, (r0, r1, o0, o1) => KernelQ(li, bufQ, st, bufG, f.OutPad[li], r0, r1, o0, o1));
                (bufF, bufG) = (bufG, bufF);
                stride = f.OutPad[l];
            }
            var lastStride = stride;
            Items(rp, f.OutPad[L - 1] / OB, threads, (r0, r1, o0, o1) => f.Kernel(L - 1, bufF, lastStride, bufG, f.OutPad[L - 1], r0, r1, o0, o1, false));
            var os = f.OutPad[L - 1];
            for (var r = 0; r < rows; r++)
                for (var n = 0; n < MAXN; n++)
                    y[r * MAXN + n] = 1f / (1f + MathF.Exp(-bufG[r * os + n]));
        }

        static void QuantRow(Span<float> a, Span<byte> q, out float scale)
        {
            var mx = Vector256<float>.Zero;
            var vs = MemoryMarshal.Cast<float, Vector256<float>>(a);
            foreach (var v in vs) mx = Vector256.Max(mx, v);
            var m = 0f;
            for (var i = 0; i < 8; i++) m = Math.Max(m, mx.GetElement(i));
            for (var i = vs.Length * 8; i < a.Length; i++) m = Math.Max(m, a[i]);
            if (m <= 0) { scale = 0f; q.Clear(); return; }
            scale = m / 255f;
            var inv = Vector256.Create(255f / m);
            var half = Vector256.Create(0.5f);
            var i0 = 0;
            for (; i0 + 32 <= a.Length; i0 += 32)
            {
                var c0 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0]) * inv + half);
                var c1 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0 + 8]) * inv + half);
                var c2 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0 + 16]) * inv + half);
                var c3 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0 + 24]) * inv + half);
                var s01 = Vector256.Narrow(c0.AsUInt32(), c1.AsUInt32());
                var s23 = Vector256.Narrow(c2.AsUInt32(), c3.AsUInt32());
                Vector256.Narrow(s01, s23).StoreUnsafe(ref q[i0]);
            }
            for (; i0 < a.Length; i0++) q[i0] = (byte)Math.Min(255, (int)(a[i0] * (255f / m) + 0.5f));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void St(ref float ys, Vector256<int> p, Vector256<int> q, float scale, nuint off, Vector256<float> s0, Vector256<float> s1,
            Vector256<float> b0, Vector256<float> b1)
        {
            var sc = Vector256.Create(scale);
            Vector256.Max(Vector256.ConvertToSingle(p) * (s0 * sc) + b0, Vector256<float>.Zero).StoreUnsafe(ref ys, off);
            Vector256.Max(Vector256.ConvertToSingle(q) * (s1 * sc) + b1, Vector256<float>.Zero).StoreUnsafe(ref ys, off + 8);
        }

        void KernelQ(int l, byte[] src, int srcStride, float[] dst, int dstStride, int r0, int r1, int ob0, int ob1)
        {
            var fin = f.In[l];
            var k4n = fin / 4;
            ref var w = ref MemoryMarshal.GetArrayDataReference(qw[l]);
            ref var xs = ref MemoryMarshal.GetArrayDataReference(src);
            ref var ys = ref MemoryMarshal.GetArrayDataReference(dst);
            for (var ob = ob0; ob < ob1; ob++)
            {
                var b0 = Vector256.Create(f.bias[l], ob * OB);
                var b1 = Vector256.Create(f.bias[l], ob * OB + 8);
                var s0 = Vector256.Create(sw[l], ob * OB);
                var s1 = Vector256.Create(sw[l], ob * OB + 8);
                ref var wb = ref Unsafe.Add(ref w, ob * k4n * OB * 4);
                for (var r = r0; r < r1; r += RT)
                {
                    Vector256<int> a00 = default, a01 = default, a10 = default, a11 = default, a20 = default, a21 = default,
                        a30 = default, a31 = default, a40 = default, a41 = default, a50 = default, a51 = default;
                    ref var x0 = ref Unsafe.Add(ref xs, r * srcStride);
                    for (var i = 0; i < k4n; i++)
                    {
                        var w0 = Vector256.LoadUnsafe(ref wb, (nuint)(i * 64));
                        var w1 = Vector256.LoadUnsafe(ref wb, (nuint)(i * 64 + 32));
                        var v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, i * 4))).AsByte();
                        a00 = AvxVnni.MultiplyWideningAndAdd(a00, v, w0); a01 = AvxVnni.MultiplyWideningAndAdd(a01, v, w1);
                        v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, srcStride + i * 4))).AsByte();
                        a10 = AvxVnni.MultiplyWideningAndAdd(a10, v, w0); a11 = AvxVnni.MultiplyWideningAndAdd(a11, v, w1);
                        v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 2 * srcStride + i * 4))).AsByte();
                        a20 = AvxVnni.MultiplyWideningAndAdd(a20, v, w0); a21 = AvxVnni.MultiplyWideningAndAdd(a21, v, w1);
                        v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 3 * srcStride + i * 4))).AsByte();
                        a30 = AvxVnni.MultiplyWideningAndAdd(a30, v, w0); a31 = AvxVnni.MultiplyWideningAndAdd(a31, v, w1);
                        v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 4 * srcStride + i * 4))).AsByte();
                        a40 = AvxVnni.MultiplyWideningAndAdd(a40, v, w0); a41 = AvxVnni.MultiplyWideningAndAdd(a41, v, w1);
                        v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 5 * srcStride + i * 4))).AsByte();
                        a50 = AvxVnni.MultiplyWideningAndAdd(a50, v, w0); a51 = AvxVnni.MultiplyWideningAndAdd(a51, v, w1);
                    }
                    var o = (nuint)(r * dstStride + ob * OB);
                    var ds = (nuint)dstStride;
                    St(ref ys, a00, a01, sa[r], o, s0, s1, b0, b1); St(ref ys, a10, a11, sa[r + 1], o + ds, s0, s1, b0, b1);
                    St(ref ys, a20, a21, sa[r + 2], o + 2 * ds, s0, s1, b0, b1); St(ref ys, a30, a31, sa[r + 3], o + 3 * ds, s0, s1, b0, b1);
                    St(ref ys, a40, a41, sa[r + 4], o + 4 * ds, s0, s1, b0, b1); St(ref ys, a50, a51, sa[r + 5], o + 5 * ds, s0, s1, b0, b1);
                }
            }
        }
    }

    // ---------- m5c-qcheck ----------
    public static void QCheck(string weightsDir, string inPath, int threads, string? outPath)
    {
        threads = Math.Clamp(threads, 1, 8);
        var f = Mlp.Load(weightsDir);
        var q = new MlpQ(f);
        var data = File.ReadAllBytes(inPath);
        var n = data.Length / 83;
        var x = new float[n * NF];
        var rows = new ushort[40];
        for (var i = 0; i < n; i++)
        {
            var s = data.AsSpan(i * 83, 83);
            for (var yy = 0; yy < 40; yy++) rows[yy] = BitConverter.ToUInt16(s.Slice(yy * 2, 2));
            Features(rows, (sbyte)s[80], BitConverter.ToInt16(s.Slice(81, 2)), x.AsSpan(i * NF, NF));
        }
        var yf = new float[n * MAXN];
        var yq = new float[n * MAXN];
        double Time(INet net, float[] y)
        {
            net.Evaluate(x, n, y, threads);
            var best = double.MaxValue;
            for (var rep = 0; rep < 5; rep++)
            {
                var sw = Stopwatch.StartNew();
                net.Evaluate(x, n, y, threads);
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
            }
            return best;
        }
        var tf = Time(f, yf);
        var tq = Time(q, yq);
        static double Disp(double a) => Math.Floor(a * 100 + 0.5);
        var maxd = new double[MAXN];
        var mism = new int[MAXN];
        var sumd = new double[MAXN];
        var states = 0;
        for (var i = 0; i < n; i++)
        {
            var any = false;
            for (var j = 0; j < MAXN; j++)
            {
                var d = Math.Abs(yf[i * MAXN + j] - yq[i * MAXN + j]);
                maxd[j] = Math.Max(maxd[j], d); sumd[j] += d;
                if (Disp(yf[i * MAXN + j]) != Disp(yq[i * MAXN + j])) { mism[j]++; any = true; }
            }
            if (any) states++;
        }
        var res = new JsonObject
        {
            ["states"] = n, ["threads"] = threads, ["vnni"] = AvxVnni.IsSupported,
            ["fp32_us_per_state"] = Math.Round(tf * 1000 / n, 3), ["int8_us_per_state"] = Math.Round(tq * 1000 / n, 3),
            ["int8_vs_fp32_max_abs_diff"] = new JsonArray(maxd.Select(v => (JsonNode)Math.Round(v, 5)).ToArray()),
            ["int8_vs_fp32_mean_abs_diff"] = new JsonArray(sumd.Select(v => (JsonNode)Math.Round(v / n, 6)).ToArray()),
            ["int8_display_mismatch_values_per_output"] = new JsonArray(mism.Select(v => (JsonNode)v).ToArray()),
            ["int8_display_mismatch_states"] = states,
        };
        Console.WriteLine(res.ToJsonString());
        if (outPath is not null) File.WriteAllText(outPath, res.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    // ---------- m5c-bench ----------
    sealed record Root(ushort[] Rows, int Hold, int Bag, int[] Queue, int Seq);

    static List<ushort[]> DistinctBoards(string boardsPath)
    {
        var boards = new List<ushort[]>();
        var seen = new HashSet<string>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            if (rows.Skip(20).Any(r => r != 0)) continue;
            if (seen.Add(string.Join(",", rows))) boards.Add(rows);
        }
        return boards;
    }

    /// <summary>The roots of m5c-search (same rng calls).</summary>
    static List<Root> IndepRoots(List<ushort[]> boards, int rootCount)
    {
        var rng = new Random(20261214);
        var order = Enumerable.Range(0, boards.Count).OrderBy(_ => rng.Next()).Take(rootCount).ToArray();
        var roots = new List<Root>();
        foreach (var bi in order)
        {
            var seq = new List<int>();
            for (var b = 0; b < 2; b++) seq.AddRange(Enumerable.Range(0, 7).OrderBy(_ => rng.Next()));
            var j = rng.Next(7);
            var bag = 0;
            for (var i = j; i < 7; i++) bag |= 1 << seq[i];
            var hold = rng.NextDouble() < 0.2 ? HOLD_EMPTY : rng.Next(7);
            roots.Add(new Root(boards[bi], hold, bag, seq.Skip(j).Take(QUEUE).ToArray(), roots.Count));
        }
        return roots;
    }

    static List<Root> SeqRoots(INet net, List<ushort[]> boards, int seqs, int seqLen, int threads)
    {
        var rng = new Random(20261215);
        var order = Enumerable.Range(0, boards.Count).OrderBy(_ => rng.Next()).Take(seqs).ToArray();
        var roots = new List<Root>();
        var key = new Key[1];
        for (var si = 0; si < order.Length; si++)
        {
            var stream = new List<int>();
            for (var b = 0; b < (seqLen + QUEUE) / 7 + 3; b++) stream.AddRange(Enumerable.Range(0, 7).OrderBy(_ => rng.Next()));
            var pos = rng.Next(7);
            var hold = rng.NextDouble() < 0.2 ? HOLD_EMPTY : rng.Next(7);
            var rows = boards[order[si]];
            var bag = 0;
            for (var i = pos; i < 7; i++) bag |= 1 << stream[i];
            for (var t = 0; t < seqLen; t++)
            {
                var bagEnd = (pos / 7 + 1) * 7;
                var expect = 0;
                for (var i = pos; i < bagEnd; i++) expect |= 1 << stream[i];
                if (expect != bag) throw new InvalidOperationException("bag bookkeeping");
                var r = new Root(rows, hold, bag, stream.Skip(pos).Take(QUEUE).ToArray(), si);
                roots.Add(r);
                key[0] = default;
                Query(net, r.Rows, r.Hold, r.Bag, r.Queue, 0, 64, 3, threads, null, null, null, int.MaxValue, key);
                if (key[0] == default) break; // no move
                rows = new ushort[40];
                key[0].Rows(rows);
                hold = key[0].Hold;
                bag = key[0].Bag;
                pos++;
            }
        }
        return roots;
    }

    public static void Bench(string[] args)
    {
        var o = args.Skip(1).Select(a => a.Split('=', 2)).ToDictionary(a => a[0], a => a[1]);
        string Get(string k, string d) => o.TryGetValue(k, out var v) ? v : d;
        int GetI(string k, int d) => o.TryGetValue(k, out var v) ? (v == "max" ? int.MaxValue : int.Parse(v)) : d;
        var threads = Math.Clamp(GetI("threads", 8), 1, 8);
        int kmin = GetI("kmin", 0), kmax = GetI("kmax", 3), beam = GetI("beam", 64), chance = GetI("chance", 3), cap = GetI("cap", int.MaxValue);
        var mode = Get("mode", "indep");
        var cacheMode = Get("cache", mode == "seq" ? "both" : "off");
        var f = Mlp.Load(Get("weights", ""));
        INet net = Get("net", "fp32") == "int8" ? new MlpQ(f) : f;
        var boards = DistinctBoards(Get("boards", ""));
        var tw = Stopwatch.StartNew();
        var roots = mode == "seq" ? SeqRoots(f, boards, GetI("seqs", 50), GetI("seqlen", 10), threads) : IndepRoots(boards, GetI("roots", 500));
        Console.WriteLine($"m5c-bench net={Get("net", "fp32")} mode={mode} roots={roots.Count} beam={beam} chance={chance} cap={cap} k={kmin}..{kmax} cache={cacheMode} threads={threads} (roots {tw.Elapsed.TotalSeconds:F1}s)");
        var result = new JsonObject
        {
            ["net"] = Get("net", "fp32"), ["mode"] = mode, ["roots"] = roots.Count, ["beam_w"] = beam, ["chance_m"] = chance,
            ["chance_cap"] = cap == int.MaxValue ? "max" : cap, ["threads"] = threads, ["cache"] = cacheMode,
            ["weights"] = Get("weights", ""), ["vnni"] = AvxVnni.IsSupported,
        };
        if (mode == "seq") { result["seqs"] = roots.Select(r => r.Seq).Distinct().Count(); result["seq_len"] = GetI("seqlen", 10); }
        for (var i = 0; i < 3; i++) Query(net, roots[i].Rows, roots[i].Hold, roots[i].Bag, roots[i].Queue, 0, beam, chance, threads, null, null);
        var nk = kmax - kmin + 1;
        var values = new float[nk][];
        var lat = new JsonObject();
        for (var k = kmin; k <= kmax; k++)
        {
            var passes = cacheMode == "both" ? new[] { false, true } : [cacheMode == "on"];
            float[]? first = null;
            foreach (var useCache in passes)
            {
                var vals = new float[roots.Count * MAXN];
                var cache = useCache ? new NetCache() : null;
                var stats = new List<Stats>();
                var w = Stopwatch.StartNew();
                for (var i = 0; i < roots.Count; i++)
                {
                    var r = roots[i];
                    if (cache is not null && (i == 0 || roots[i - 1].Seq != r.Seq)) cache.Reset();
                    var st = new Stats();
                    var v = Query(net, r.Rows, r.Hold, r.Bag, r.Queue, k, beam, chance, threads, st, null, cache, cap);
                    cache?.Rotate();
                    v.CopyTo(vals.AsSpan(i * MAXN, MAXN));
                    stats.Add(st);
                }
                var s = Summ(stats);
                if (cache is not null) s["cache_hit_rate"] = Math.Round(cache.Hits / (double)Math.Max(1, cache.Hits + cache.Misses), 4);
                s["wall_s"] = Math.Round(w.Elapsed.TotalSeconds, 1);
                var name = $"k{k}" + (cacheMode == "both" ? (useCache ? "_cache" : "_nocache") : "");
                lat[name] = s;
                Console.WriteLine($"{name} {s.ToJsonString()}");
                if (first is null) first = vals;
                else
                {
                    var md = 0.0;
                    for (var i = 0; i < vals.Length; i++) md = Math.Max(md, Math.Abs(vals[i] - first[i]));
                    lat[name + "_vs_nocache_max_abs_diff"] = md;
                }
            }
            values[k - kmin] = first!;
        }
        result["latency"] = lat;
        static double Disp(double a) => Math.Floor(a * 100 + 0.5) / 100;
        JsonObject Compare(float[] a, float[] b)
        {
            var row = new JsonObject();
            var any = 0;
            for (var i = 0; i < roots.Count; i++)
                if (Enumerable.Range(0, MAXN).Any(n => Disp(a[i * MAXN + n]) != Disp(b[i * MAXN + n]))) any++;
            for (var n = 0; n < MAXN; n++)
            {
                double sd = 0, sa = 0, sg = 0, mx = 0; var ch = 0;
                for (var i = 0; i < roots.Count; i++)
                {
                    double x = a[i * MAXN + n], y = b[i * MAXN + n];
                    sa += Math.Abs(y - x); sg += y - x; mx = Math.Max(mx, Math.Abs(y - x));
                    var dd = Math.Abs(Disp(y) - Disp(x));
                    sd += dd; if (dd > 1e-9) ch++;
                }
                row[$"P{n + 1}"] = new JsonObject
                {
                    ["mean_abs_diff_display"] = Math.Round(sd / roots.Count, 4), ["mean_abs_diff_raw"] = Math.Round(sa / roots.Count, 4),
                    ["mean_signed_diff_raw"] = Math.Round(sg / roots.Count, 4), ["max_abs_diff_raw"] = Math.Round(mx, 4),
                    ["share_display_changed"] = Math.Round(ch / (double)roots.Count, 3),
                };
            }
            row["share_roots_any_P_changed"] = Math.Round(any / (double)roots.Count, 3);
            return row;
        }
        var mv = new JsonObject();
        for (var k = kmin; k <= kmax; k++)
            mv[$"k{k}"] = new JsonArray(Enumerable.Range(0, MAXN).Select(n => (JsonNode)Math.Round(Enumerable.Range(0, roots.Count).Average(i => values[k - kmin][i * MAXN + n]), 4)).ToArray());
        result["mean_values"] = mv;
        var dc = new JsonObject();
        for (var k = kmin + 1; k <= kmax; k++)
        {
            dc[$"k{k}_vs_k{kmin}"] = Compare(values[0], values[k - kmin]);
            if (k - 1 > kmin) dc[$"k{k}_vs_k{k - 1}"] = Compare(values[k - 1 - kmin], values[k - kmin]);
        }
        result["display_change"] = dc;
        if (o.TryGetValue("values", out var vp))
        {
            using var bw = new BinaryWriter(File.Create(vp));
            for (var k = 0; k < nk; k++) foreach (var x in values[k]) bw.Write(x);
            result["values_file"] = vp;
            result["values_layout"] = $"float32 [k={kmin}..{kmax}][root][P1..P5]";
        }
        if (o.TryGetValue("ref", out var rp))
        {
            var refRaw = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(rp)).ToArray();
            var refK = o.TryGetValue("refk", out var rk) ? rk.Split(',').Select(int.Parse).ToArray() : Enumerable.Range(kmin, nk).ToArray();
            var per = roots.Count * MAXN;
            if (refRaw.Length != refK.Length * per) throw new InvalidDataException("ref size");
            var vr = new JsonObject { ["ref_file"] = rp };
            for (var k = kmin; k <= kmax; k++)
            {
                var ri = Array.IndexOf(refK, k);
                if (ri < 0) continue;
                vr[$"k{k}"] = Compare(refRaw.AsSpan(ri * per, per).ToArray(), values[k - kmin]);
            }
            // the net alone at the root (no search, fp32) vs every ref k: how much the known-queue search and the chance plies move P_n
            var rn = new float[roots.Count * MAXN];
            {
                var xr = new float[roots.Count * NF];
                for (var i = 0; i < roots.Count; i++) Features(roots[i].Rows, roots[i].Hold, roots[i].Bag, xr.AsSpan(i * NF, NF));
                f.Evaluate(xr, roots.Count, rn, threads);
            }
            var vn = new JsonObject
            {
                ["mean_root_net"] = new JsonArray(Enumerable.Range(0, MAXN).Select(n => (JsonNode)Math.Round(Enumerable.Range(0, roots.Count).Average(i => rn[i * MAXN + n]), 4)).ToArray()),
            };
            for (var ri = 0; ri < refK.Length; ri++) vn[$"ref_k{refK[ri]}_vs_root_net"] = Compare(rn, refRaw.AsSpan(ri * per, per).ToArray());
            result["ref_vs_root_net"] = vn;
            result["vs_ref"] = vr;
            Console.WriteLine($"vs ref {vr.ToJsonString()}");
        }
        File.WriteAllText(Get("out", "m5c-bench.json"), result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"wrote {Get("out", "m5c-bench.json")}");
    }
}
