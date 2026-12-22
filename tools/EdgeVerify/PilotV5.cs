// pilot-v5: exact V*_k for k = 0..5 visible next pieces in a small 7-bag pilot world, and the error of runtime
// formulas against V*_5 (docs/PILOT_V5_20261222.md). State conventions are those of NextInfo.cs:
//   pre-reveal state (s, h, hold, Q[k], b); one step reveals p ~ uniform(b), then Q[0] is played (or swapped/held).
// World = M shapes of Subset(trans, maxBump) x heights h0..h0+H-1. Height never decreases (DH >= 0, asserted), so
// cutting off the heights below h0 changes no value; dropping shapes makes a smaller world that is exact in itself.
// Solver: values are u16 (1/65535), state index tri = (h * S + s) * 8 + hold. A layer is solved one height slice at a
// time from the top (children are at h .. h + maxDH), so only a window of slices is in memory; finished slices go to
// disk (file order [h][qi][s*8+hold]). All parents that differ only in Q[0] share the same
// successors, so for each (tail, b, p) the 8x8 table (placed piece x hold after) of best children is computed once
// with 8-lane vectors and used for all parents.
//
//   pilot-v5 world <trans.bin> <maxBump> <M> <h0> <H> <dir> <threads> [games]
//   pilot-v5 narrow <width> <maxBump> <h0> <H> <dir> <threads> [fill]   (every shape of a board of that width, same move and
//             spin code: the missing columns are solid walls, so a row is full when its <width> cells are;
//             fill = a move that leaves holes is allowed and the holes count as filled (a different, denser game: many
//             plays per piece like the full board; of several roofs the one on the tallest column is kept))
//   pilot-v5 solve <dir> <kMin> <kMax> <maxN> <threads> <mcGames>
//   pilot-v5 eval  <dir> <maxN> <states> <samples> <threads>
//   pilot-v5 mc    <dir> <k> <n> <games> <seed> <threads>
//   pilot-v5 check <dir> <nextInfoJson> <kMax>     (unselected world only: compare with next-info per-start values)
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private sealed class V5World
    {
        public long[] Keys = [];
        public int S, H0, H, SH;
        public int[] Off = [], Child = [];       // sh = h * S + s; Off[(sh*7+p)*2] .. non-spin children, then spin children
        public byte[] ChildD = []; public int[] ChildO = [];   // height difference and s * 8 of each child
        public int MaxD;
        public Graph G = new();

        public static V5World From(Graph g, int h0, int H)
        {
            var w = new V5World { Keys = g.Shapes, S = g.Shapes.Length, H0 = h0, H = H, SH = g.Shapes.Length * H, G = g };
            for (var t = 0; t < g.Next.Length; t++)
                if (g.Next[t] >= 0 && g.DH[t] < 0) throw new InvalidOperationException("height decreases");
            w.Off = new int[w.SH * 14 + 1];
            var c = new List<int>();
            var seen = new HashSet<int>();
            for (var sh = 0; sh < w.SH; sh++)
                for (var p = 0; p < 7; p++)
                    for (var spin = 0; spin < 2; spin++)
                    {
                        w.Off[(sh * 7 + p) * 2 + spin] = c.Count;
                        int s = sh % w.S, h = sh / w.S + h0;
                        seen.Clear();
                        for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
                        {
                            if ((g.Kind[t] != 0) != (spin == 1) || (p == TIndex && spin == 0) || g.Next[t] < 0) continue;
                            if (h + g.MaxY[t] >= Ceiling || h + g.DH[t] >= h0 + H) continue;
                            var ch = (h + g.DH[t] - h0) * w.S + g.Next[t];
                            if (seen.Add(ch)) c.Add(ch);
                        }
                    }
            w.Off[w.SH * 14] = c.Count;
            w.Child = c.ToArray();
            w.ChildD = new byte[c.Count]; w.ChildO = new int[c.Count];
            for (var sh = 0; sh < w.SH; sh++)
                for (var i = w.Off[sh * 14]; i < w.Off[sh * 14 + 14]; i++)
                {
                    w.ChildD[i] = (byte)(w.Child[i] / w.S - sh / w.S); w.ChildO[i] = w.Child[i] % w.S * 8;
                    w.MaxD = Math.Max(w.MaxD, w.ChildD[i]);
                }
            return w;
        }

        public void Save(string dir)
        {
            using (var f = new BinaryWriter(File.Create(Path.Combine(dir, "world.bin"))))
            {
                f.Write(S); f.Write(H0); f.Write(H); f.Write(G.Next.Length);
                foreach (var k in Keys) f.Write(k);
                foreach (var o in G.Offsets) f.Write(o);
                foreach (var o in G.Next) f.Write(o);
                f.Write(MemoryMarshal.AsBytes(G.DH.AsSpan())); f.Write(MemoryMarshal.AsBytes(G.MaxY.AsSpan())); f.Write(G.Kind);
            }
            // tables for the Python trainer: 10 x i8 relative heights + i16 roof bits; child CSR (non-spin, spin per sh and piece)
            using (var f = new BinaryWriter(File.Create(Path.Combine(dir, "shapes.bin"))))
                foreach (var k in Keys)
                {
                    var hs = ColumnHeights(Representative(k, out _)); var min = hs.Min();
                    foreach (var x in hs) f.Write((sbyte)(x - min));
                    f.Write((short)(k & 0x3FF));
                }
            File.WriteAllBytes(Path.Combine(dir, "off.i32"), MemoryMarshal.AsBytes(Off.AsSpan()).ToArray());
            File.WriteAllBytes(Path.Combine(dir, "child.i32"), MemoryMarshal.AsBytes(Child.AsSpan()).ToArray());
        }

        public static V5World LoadFrom(string dir)
        {
            using var f = new BinaryReader(File.OpenRead(Path.Combine(dir, "world.bin")));
            int s = f.ReadInt32(), h0 = f.ReadInt32(), h = f.ReadInt32(), e = f.ReadInt32();
            var g = new Graph { Shapes = new long[s], Offsets = new int[s * 7 + 1], Next = new int[e] };
            for (var i = 0; i < s; i++) g.Shapes[i] = f.ReadInt64();
            for (var i = 0; i <= s * 7; i++) g.Offsets[i] = f.ReadInt32();
            for (var i = 0; i < e; i++) g.Next[i] = f.ReadInt32();
            g.DH = MemoryMarshal.Cast<byte, sbyte>(f.ReadBytes(e)).ToArray();
            g.MaxY = MemoryMarshal.Cast<byte, sbyte>(f.ReadBytes(e)).ToArray();
            g.Kind = f.ReadBytes(e);
            return From(g, h0, h);
        }

        public ReadOnlySpan<int> Kids(int sh, int p, int spin)
        {
            var i = (sh * 7 + p) * 2 + spin;
            return Child.AsSpan(Off[i], Off[i + 1] - Off[i]);
        }
    }

    private static ushort[][] V5Alloc(int count, int len)
    {
        var v = new ushort[count][];
        for (var i = 0; i < count; i++) v[i] = new ushort[len];
        return v;
    }

    /// <summary>Solves the slice at relative height h in place: cur[d] / prev[d] = slices at h + d (null above the top).
    /// prev = null means layer 0 (value 1 everywhere).</summary>
    private static int V5SolveSlice(V5World w, NiQSpace qs, int h, ushort[]?[]?[] cur, ushort[]?[]?[]? prev, int[][][] byLev, int threads)
    {
        var passes = 0;
        for (var pass = 0; pass < 200; pass++)
        {
            passes++;
            var changed = 0;
            foreach (var lev in byLev)
                Parallel.ForEach(Partitioner.Create(lev, EnumerablePartitionerOptions.NoBuffering), new ParallelOptions { MaxDegreeOfParallelism = threads },
                    () => Enumerable.Range(0, 7).Select(_ => new uint[w.S * 8]).ToArray(), (grp, _, acc) =>
                    {
                        if (V5Group(w, qs, h, cur, prev, grp, acc)) Volatile.Write(ref changed, 1);
                        return acc;
                    }, _ => { });
            if (Volatile.Read(ref changed) == 0) break;
        }
        return passes;
    }

    /// <summary>Groups of parents sharing (Q[1..], b), by |b| ascending; k = 0: one group per b, the revealed piece is played.</summary>
    private static int[][][] V5Levels(NiQSpace qs)
    {
        var groups = Enumerable.Range(0, qs.Count).GroupBy(i => (qs.K == 0 ? 0 : qs.Q[i] >> 3, qs.B[i])).Select(g => g.ToArray()).ToArray();
        return Enumerable.Range(1, 7).Select(m => groups.Where(g => BitOperations.PopCount((uint)(qs.B[g[0]] + 1)) == m).ToArray()).ToArray();
    }

    /// <summary>One whole layer in memory, [h][qi][s*8+hold] (used for the k = 0 world selection).</summary>
    private static ushort[][][] V5SolveRam(V5World w, NiQSpace qs, ushort[][][]? prev, int threads)
    {
        var lev = V5Levels(qs); var all = new ushort[w.H][][];
        for (var h = w.H - 1; h >= 0; h--)
        {
            all[h] = V5Alloc(qs.Count, w.S * 8);
            var hh = h; ushort[][]?[] Win(ushort[][][] a) => Enumerable.Range(0, w.MaxD + 1).Select(d => hh + d < w.H ? a[hh + d] : null).ToArray();
            V5SolveSlice(w, qs, h, Win(all), prev is null ? null : Win(prev), lev, threads);
        }
        return all;
    }

    private static bool V5Group(V5World w, NiQSpace qs, int h, ushort[]?[]?[] cur, ushort[]?[]?[]? prev, int[] grp, uint[][] acc)
    {
        var tri = w.S * 8;
        var set = qs.B[grp[0]] + 1; var cnt = (uint)BitOperations.PopCount((uint)set);
        for (var j = 0; j < grp.Length; j++) Array.Clear(acc[j]);
        Span<Vector128<ushort>> z = stackalloc Vector128<ushort>[8];
        Span<Vector128<ushort>> tr = stackalloc Vector128<ushort>[8];
        var off = w.Off; var cd = w.ChildD; var co = w.ChildO; var sh0 = h * w.S;
        var cq = new ushort[w.MaxD + 1][]; var pq = new ushort[w.MaxD + 1][];
        for (var p = 0; p < 7; p++)
        {
            if ((set >> p & 1) == 0) continue;
            var qn = qs.NextQ[grp[0] * 7 + p];
            for (var d = 0; d <= w.MaxD; d++) { cq[d] = cur[d]?[qn]!; if (prev is not null) pq[d] = prev[d]?[qn]!; }
            ref var c0 = ref MemoryMarshal.GetArrayDataReference(cq[0]);
            for (var sh = 0; sh < w.S; sh++)
            {
                for (var x = 0; x < 7; x++)
                {
                    var v = Vector128<ushort>.Zero;
                    var i = ((sh0 + sh) * 7 + x) * 2;
                    int a = off[i], b = off[i + 1], e = off[i + 2];
                    for (; a < b; a++) v = Vector128.Max(v, Vector128.LoadUnsafe(ref MemoryMarshal.GetArrayDataReference(cq[cd[a]]), (nuint)co[a]));
                    if (b < e)
                    {
                        if (prev is null) v = Vector128<ushort>.AllBitsSet;
                        else for (; b < e; b++) v = Vector128.Max(v, Vector128.LoadUnsafe(ref MemoryMarshal.GetArrayDataReference(pq[cd[b]]), (nuint)co[b]));
                    }
                    z[x] = v;
                }
                z[7] = Vector128.LoadUnsafe(ref c0, (nuint)(sh * 8));   // hold empty: the played piece goes to hold
                V5Transpose(z, tr);
                for (var j = 0; j < grp.Length; j++)
                    for (var one = qs.K == 0 ? p : qs.Played[grp[j]]; one >= 0; one = -1)
                    {
                        var (lo, hi) = Vector128.Widen(Vector128.Max(z[one], tr[one]));
                        ref var ac = ref MemoryMarshal.GetArrayDataReference(acc[j]);
                        (Vector128.LoadUnsafe(ref ac, (nuint)(sh * 8)) + lo).StoreUnsafe(ref ac, (nuint)(sh * 8));
                        (Vector128.LoadUnsafe(ref ac, (nuint)(sh * 8 + 4)) + hi).StoreUnsafe(ref ac, (nuint)(sh * 8 + 4));
                    }
            }
        }
        var diff = false;
        for (var j = 0; j < grp.Length; j++)
        {
            var dst = cur[0]![grp[j]]!; var ac = acc[j];
            for (var i = 0; i < tri; i++)
            {
                var v = (ushort)((ac[i] + cnt / 2) / cnt);
                if (v != dst[i]) { dst[i] = v; diff = true; }
            }
        }
        return diff;
    }

    /// <summary>8x8 u16 transpose: o[j][i] = r[i][j].</summary>
    private static void V5Transpose(ReadOnlySpan<Vector128<ushort>> r, Span<Vector128<ushort>> o)
    {
        var a0 = Sse2.UnpackLow(r[0], r[1]).AsUInt32(); var a1 = Sse2.UnpackHigh(r[0], r[1]).AsUInt32();
        var a2 = Sse2.UnpackLow(r[2], r[3]).AsUInt32(); var a3 = Sse2.UnpackHigh(r[2], r[3]).AsUInt32();
        var a4 = Sse2.UnpackLow(r[4], r[5]).AsUInt32(); var a5 = Sse2.UnpackHigh(r[4], r[5]).AsUInt32();
        var a6 = Sse2.UnpackLow(r[6], r[7]).AsUInt32(); var a7 = Sse2.UnpackHigh(r[6], r[7]).AsUInt32();
        var b0 = Sse2.UnpackLow(a0, a2).AsUInt64(); var b1 = Sse2.UnpackHigh(a0, a2).AsUInt64();
        var b2 = Sse2.UnpackLow(a1, a3).AsUInt64(); var b3 = Sse2.UnpackHigh(a1, a3).AsUInt64();
        var b4 = Sse2.UnpackLow(a4, a6).AsUInt64(); var b5 = Sse2.UnpackHigh(a4, a6).AsUInt64();
        var b6 = Sse2.UnpackLow(a5, a7).AsUInt64(); var b7 = Sse2.UnpackHigh(a5, a7).AsUInt64();
        o[0] = Sse2.UnpackLow(b0, b4).AsUInt16(); o[1] = Sse2.UnpackHigh(b0, b4).AsUInt16();
        o[2] = Sse2.UnpackLow(b1, b5).AsUInt16(); o[3] = Sse2.UnpackHigh(b1, b5).AsUInt16();
        o[4] = Sse2.UnpackLow(b2, b6).AsUInt16(); o[5] = Sse2.UnpackHigh(b2, b6).AsUInt16();
        o[6] = Sse2.UnpackLow(b3, b7).AsUInt16(); o[7] = Sse2.UnpackHigh(b3, b7).AsUInt16();
    }

    private static string V5File(string dir, int k, int n) => Path.Combine(dir, $"V{k}_n{n}.u16");

    /// <summary>A layer file: single values by (qi, tri), or one height slice in memory.</summary>
    private sealed class V5Layer(string path, V5World w, int count) : IDisposable
    {
        private readonly Microsoft.Win32.SafeHandles.SafeFileHandle handle = File.OpenHandle(path);
        private long At(int h, int qi) => ((long)h * count + qi) * w.S * 8 * 2;
        public ushort this[int qi, int tri]
        {
            get
            {
                Span<byte> b = stackalloc byte[2];
                RandomAccess.Read(handle, b, At(tri / (w.S * 8), qi) + tri % (w.S * 8) * 2);
                return BitConverter.ToUInt16(b);
            }
        }
        public ushort[][] Slice(int h, int threads)
        {
            var v = new ushort[count][];
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = threads }, qi =>
            {
                v[qi] = new ushort[w.S * 8]; var s = MemoryMarshal.AsBytes(v[qi].AsSpan());
                if (RandomAccess.Read(handle, s, At(h, qi)) != s.Length) throw new EndOfStreamException(path);
            });
            return v;
        }
        public void Dispose() => handle.Dispose();
    }

    private static void V5WriteSlice(FileStream f, long offset, ushort[][] v)
    {
        f.Position = offset;
        foreach (var a in v) f.Write(MemoryMarshal.AsBytes(a.AsSpan()));
    }

    /// <summary>E over the k reveals from bag state b0, for one slice, written into ev[b0][at ..].</summary>
    private static void V5Reveal(NiQSpace qs, ushort[][] v, Bag bag, float[][] ev, int at, int threads) =>
        Parallel.For(0, 127, new ParallelOptions { MaxDegreeOfParallelism = threads }, b0 =>
        {
            var a = new double[v[0].Length];
            foreach (var (qi, pr) in qs.Reveal(b0, bag)) { var src = v[qi]; for (var i = 0; i < a.Length; i++) a[i] += pr * src[i]; }
            for (var i = 0; i < a.Length; i++) ev[b0][at + i] = (float)(a[i] / 65535);
        });

    /// <summary>A 7-bag sequence drawn as shuffled bags, and the remainder after its first m pieces.</summary>
    private static List<int> V5Seq(Random rng, int length)
    {
        var seq = new List<int>();
        while (seq.Count < length) { var ps = Enumerable.Range(0, 7).ToArray(); rng.Shuffle(ps); seq.AddRange(ps); }
        return seq;
    }

    private static int V5Rem(List<int> seq, int m)
    {
        var set = 127;
        for (var i = m - m % 7; i < m; i++) set &= ~(1 << seq[i]);
        return set - 1;
    }

    private static int V5Pack(List<int> seq, int from, int k)
    {
        var q = 0;
        for (var i = 0; i < k; i++) q |= seq[from + i] << (3 * i);
        return q;
    }

    /// <summary>First-spin Monte Carlo with an independently drawn 7-bag sequence (queue and remainder recomputed from it).</summary>
    private static (double Mc, double Pred, double Ci) V5Mc(V5World w, NiQSpace qs, V5Layer cur, V5Layer? prev, float[][] ev, int games, int seed, int threads)
    {
        var k = qs.K; double sum = 0, sum2 = 0, psum = 0; var lk = new object();
        Parallel.For(0, games, new ParallelOptions { MaxDegreeOfParallelism = threads }, gi =>
        {
            var rng = new Random(seed * 1000003 + gi);
            var seq = V5Seq(rng, 420);
            var state = rng.Next(w.S) * 8 + HoldEmpty; double pred = ev[126][state], score = 0;
            for (var t = 0; t < 400; t++)
            {
                var qn = qs.Index[(V5Pack(seq, t + 1, k), V5Rem(seq, t + 1 + k))];
                int best = -1, bc = -1, bs = 0;
                V5Children(w, state, seq[t], (c, spin) =>
                {
                    int v = spin == 0 ? cur[qn, c] : prev is null ? 65535 : prev[qn, c];
                    if (v > best) { best = v; bc = c; bs = spin; }
                });
                if (bc < 0) break;
                if (bs == 1) { score = best / 65535.0; break; }
                state = bc;
            }
            lock (lk) { sum += score - pred; sum2 += (score - pred) * (score - pred); psum += pred; }
        });
        var d = sum / games;
        return (psum / games + d, psum / games, 1.96 * Math.Sqrt((sum2 / games - d * d) / games));
    }

    /// <summary>All children of consuming one known piece (place it, swap with hold, or put it into an empty hold).</summary>
    private static void V5Children(V5World w, int tri, int piece, Action<int, int> add)
    {
        int sh = tri >> 3, hold = tri & 7;
        foreach (var c in w.Kids(sh, piece, 0)) add(c * 8 + hold, 0);
        foreach (var c in w.Kids(sh, piece, 1)) add(c * 8 + hold, 1);
        if (hold == HoldEmpty) add(sh * 8 + piece, 0);
        else if (hold != piece)
        {
            foreach (var c in w.Kids(sh, hold, 0)) add(c * 8 + piece, 0);
            foreach (var c in w.Kids(sh, hold, 1)) add(c * 8 + piece, 1);
        }
    }

    public static void PilotV5(string[] a)
    {
        switch (a[1])
        {
            case "world": V5BuildWorld(a[2], int.Parse(a[3]), int.Parse(a[4]), int.Parse(a[5]), int.Parse(a[6]), a[7], int.Parse(a[8]), a.Length > 9 ? int.Parse(a[9]) : 4000); break;
            case "narrow": V5BuildNarrow(int.Parse(a[2]), int.Parse(a[3]), int.Parse(a[4]), int.Parse(a[5]), a[6], int.Parse(a[7]), a.Length > 8 && a[8] == "fill"); break;
            case "solve": V5SolveAll(a[2], int.Parse(a[3]), int.Parse(a[4]), int.Parse(a[5]), int.Parse(a[6]), int.Parse(a[7])); break;
            case "eval": V5Eval(a[2], int.Parse(a[3]), int.Parse(a[4]), int.Parse(a[5]), int.Parse(a[6])); break;
            case "mc": V5McCommand(a[2], int.Parse(a[3]), int.Parse(a[4]), int.Parse(a[5]), int.Parse(a[6]), int.Parse(a[7])); break;
            case "check": V5Check(a[2], a[3], int.Parse(a[4])); break;
            default: throw new ArgumentException(a[1]);
        }
    }

    // ---------- world ----------
    private static void V5BuildWorld(string trans, int maxBump, int M, int h0, int H, string dir, int threads, int games)
    {
        var clock = Stopwatch.StartNew();
        Directory.CreateDirectory(dir);
        var bag = MakeBag("full");
        var g = Subset(Load(trans), maxBump);
        var w = V5World.From(g, h0, H);
        Console.WriteLine($"parent world: maxBump={maxBump} shapes={w.S} heights={h0}..{h0 + H - 1} edges={g.Next.Length} ({clock.Elapsed.TotalSeconds:F0}s)");
        if (M <= 0 || M >= w.S) { w.Save(dir); Console.WriteLine("saved without selection"); return; }
        // repeated halving: solve k = 0 in the current world, let a player play in it, keep the most visited shapes
        var qs = NiQSpace.Build(0, bag);
        const int N = 5;
        int parent = w.S; double wonShare = 0, share = 0; var stages = new JsonArray();
        while (w.S > M)
        {
            var keep = Math.Max(M, w.S / 2);
            var lay = new ushort[N + 1][][][];                  // k = 0: qi = b, and no reveal is left to average
            float Val(int n, int b, int t) { var (h, r) = Math.DivRem(t, w.S * 8); return lay[n][h][b][r] / 65535f; }
            var means = new List<string>();
            for (var n = 1; n <= N; n++)
            {
                lay[n] = V5SolveRam(w, qs, n == 1 ? null : lay[n - 1], threads);
                var fresh = Enumerable.Range(0, w.S).Select(s => Val(n, 126, s * 8 + HoldEmpty)).ToArray();
                means.Add($"{fresh.Average():F3}/{fresh.Max():F3}");
            }
            // player: search of the 6 known pieces with V*_0 leaves (beam 300), started from the best shapes
            var top = Enumerable.Range(0, w.S).OrderByDescending(s => Val(5, 126, s * 8 + HoldEmpty)).Take(Math.Max(200, keep / 10)).ToArray();
            var visits = new long[w.S]; long won = 0; var world = w;
            Parallel.For(0, games, new ParallelOptions { MaxDegreeOfParallelism = threads }, gi =>
            {
                var rng = new Random(gi);
                var seq = V5Seq(rng, 210);
                int tri = top[rng.Next(top.Length)] * 8 + HoldEmpty, need = N;
                for (var t = 0; t < 190; t++)
                {
                    Interlocked.Increment(ref visits[tri / 8 % world.S]);
                    var beam = new List<(int Tri, int M, int First, int FSpin)> { (tri, 0, -1, 0) };
                    var seen = new HashSet<(int, int)>();
                    for (var d = 0; d < 6 && beam.Count > 0; d++)
                    {
                        var nb = new List<(int Tri, int M, int First, int FSpin)>(); seen.Clear();
                        foreach (var x in beam)
                            V5Children(world, x.Tri, seq[t + d], (c, spin) => { if (seen.Add((c, x.M + spin))) nb.Add((c, x.M + spin, d == 0 ? c : x.First, d == 0 ? spin : x.FSpin)); });
                        var bb = V5Rem(seq, t + d + 1);
                        beam = nb.OrderByDescending(x => x.M >= need ? 1f + x.M : Val(need - x.M, bb, x.Tri)).Take(300).ToList();
                    }
                    if (beam.Count == 0) break;
                    tri = beam[0].First; need -= beam[0].FSpin;
                    if (need <= 0) { Interlocked.Increment(ref won); break; }
                }
            });
            var keepIdx = Enumerable.Range(0, w.S).OrderByDescending(s => visits[s]).ThenByDescending(s => Val(5, 126, s * 8 + HoldEmpty)).Take(keep).OrderBy(s => s).ToArray();
            share = keepIdx.Sum(s => visits[s]) / (double)visits.Sum(); wonShare = won / (double)games;
            stages.Add(new JsonObject { ["shapes"] = w.S, ["player_5_spins"] = Math.Round(wonShare, 4), ["visit_share_kept"] = Math.Round(share, 4) });
            Console.WriteLine($"shapes={w.S} k=0 mean/max P1..P5 {string.Join(" ", means)} | games won={wonShare:F3} visited={visits.Count(v => v > 0)} keep={keep} visit share kept={share:F4} ({clock.Elapsed.TotalSeconds:F0}s)");
            g = V5Restrict(g, keepIdx); w = V5World.From(g, h0, H);
        }
        w.Save(dir);
        var info = new JsonObject
        {
            ["trans"] = Path.GetFileName(trans), ["max_bump"] = maxBump, ["parent_shapes"] = parent, ["shapes"] = M, ["h0"] = h0, ["heights"] = H, ["edges"] = g.Next.Length, ["selection_stages"] = stages,
        };
        File.WriteAllText(Path.Combine(dir, "world.json"), info.ToJsonString());
        Console.WriteLine($"saved: shapes={M} edges={g.Next.Length} edges per (shape,piece)={g.Next.Length / 7.0 / M:F2}");
    }

    private static void V5BuildNarrow(int width, int maxBump, int h0, int H, string dir, int threads, bool fill)
    {
        var clock = Stopwatch.StartNew();
        Directory.CreateDirectory(dir);
        const int left = 2;                                       // the spawn columns 3..6 stay inside the well
        var inner = (1 << width) - 1; var wall = (ushort)(0x3FF & ~(inner << left));
        var shapes = new List<long>(); var hs = new int[10];
        // key = the 10-column key with the missing columns at the height of the last real one
        void Rec(int x, int bump)
        {
            if (x == width)
            {
                var full = hs.Select((v, i) => i < width ? v : hs[width - 1]).ToArray(); var min = full.Min();
                shapes.Add(Encode(full, 0));
                for (var c = 0; c < width; c++) if (full[c] - min >= 2) shapes.Add(Encode(full, 1 << c));
                return;
            }
            for (var d = -maxBump; d <= maxBump; d++) if (bump + Math.Abs(d) <= maxBump) { hs[x] = hs[x - 1] + d; Rec(x + 1, bump + Math.Abs(d)); }
        }
        Rec(1, 0);
        var g = new Graph { Shapes = shapes.ToArray(), Offsets = new int[shapes.Count * 7 + 1] };
        for (var i = 0; i < shapes.Count; i++) g.Index[shapes[i]] = i;
        var per = new (int Next, sbyte DH, sbyte MaxY, byte Kind)[shapes.Count * 7][]; long outside = 0, inexact = 0;
        Parallel.For(0, shapes.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, s =>
        {
            var rep = Representative(shapes[s], out _); var rows = new ushort[40];
            for (var y = 0; y < 40; y++) rows[y] = (ushort)((rep[y] & inner) << left | wall);
            for (var p = 0; p < 7; p++)
            {
                var set = new HashSet<(int, sbyte, sbyte, byte)>();
                foreach (var move in FastReach.Moves(rows, p))
                {
                    var after = move.After.Select(r => (ushort)(r >> left & inner)).ToArray();
                    var ch = ColumnHeights(after); for (var c = width; c < 10; c++) ch[c] = ch[width - 1];
                    var min = ch.Min(); var roof = 0;
                    for (var c = 0; c < width; c++) if (ch[c] >= 2 && (after[ch[c] - 2] >> c & 1) == 0) roof |= 1 << c;
                    if (fill && (roof & roof - 1) != 0) roof = 1 << Enumerable.Range(0, width).Where(c => (roof >> c & 1) != 0).MaxBy(c => ch[c]);
                    if (fill) for (var c = 0; c < width; c++) if (ch[c] - min < 2) roof &= ~(1 << c);
                    var key = Encode(ch, roof); var back = Representative(key, out _); var same = true;
                    for (var y = 0; y + min < 40 && same && !fill; y++) same = after[y + min] == (back[y] & inner);
                    if (!same) { Interlocked.Increment(ref inexact); continue; }
                    if (!g.Index.TryGetValue(key, out var next)) { Interlocked.Increment(ref outside); continue; }
                    set.Add((next, (sbyte)min, (sbyte)move.MaxY, move.Kind));
                }
                per[s * 7 + p] = set.ToArray();
            }
        });
        for (var i = 0; i < per.Length; i++) g.Offsets[i + 1] = g.Offsets[i] + per[i].Length;
        g.Next = per.SelectMany(x => x.Select(t => t.Next)).ToArray(); g.DH = per.SelectMany(x => x.Select(t => t.DH)).ToArray();
        g.MaxY = per.SelectMany(x => x.Select(t => t.MaxY)).ToArray(); g.Kind = per.SelectMany(x => x.Select(t => t.Kind)).ToArray();
        var w = V5World.From(g, h0, H); w.Save(dir);
        var info = new JsonObject
        {
            ["board_width"] = width, ["holes"] = fill ? "filled" : "forbidden", ["max_bump"] = maxBump, ["shapes"] = shapes.Count, ["h0"] = h0, ["heights"] = H, ["edges"] = g.Next.Length, ["max_height_step"] = w.MaxD,
            ["moves_dropped_new_holes"] = inexact, ["moves_dropped_too_rough"] = outside, ["selection_stages"] = null,
        };
        File.WriteAllText(Path.Combine(dir, "world.json"), info.ToJsonString());
        Console.WriteLine($"narrow width={width} maxBump={maxBump}: shapes={shapes.Count} edges={g.Next.Length} per (shape,piece)={g.Next.Length / 7.0 / shapes.Count:F2} spins={g.Kind.Count(k => k != 0)} maxDH={w.MaxD} dropped holes={inexact} rough={outside} ({clock.Elapsed.TotalSeconds:F0}s)");
    }

    private static Graph V5Restrict(Graph g, int[] keepIdx)
    {
        var M = keepIdx.Length;
        var map = new int[g.Shapes.Length]; Array.Fill(map, -1); for (var i = 0; i < M; i++) map[keepIdx[i]] = i;
        var sub = new Graph { Shapes = keepIdx.Select(s => g.Shapes[s]).ToArray(), Offsets = new int[M * 7 + 1] };
        var nx = new List<int>(); var dh = new List<sbyte>(); var my = new List<sbyte>(); var kd = new List<byte>();
        for (var i = 0; i < M; i++)
            for (var p = 0; p < 7; p++)
            {
                sub.Offsets[i * 7 + p] = nx.Count;
                for (var t = g.Offsets[keepIdx[i] * 7 + p]; t < g.Offsets[keepIdx[i] * 7 + p + 1]; t++)
                    if (g.Next[t] >= 0 && map[g.Next[t]] >= 0) { nx.Add(map[g.Next[t]]); dh.Add(g.DH[t]); my.Add(g.MaxY[t]); kd.Add(g.Kind[t]); }
            }
        sub.Offsets[M * 7] = nx.Count; sub.Next = nx.ToArray(); sub.DH = dh.ToArray(); sub.MaxY = my.ToArray(); sub.Kind = kd.ToArray();
        return sub;
    }

    // ---------- solve ----------
    private static void V5SolveAll(string dir, int kMin, int kMax, int maxN, int threads, int mcGames)
    {
        var clock = Stopwatch.StartNew();
        var w = V5World.LoadFrom(dir); var bag = MakeBag("full"); var tri = w.SH * 8;
        for (var k = kMin; k <= kMax; k++)
        {
            var qs = NiQSpace.Build(k, bag);
            Console.WriteLine($"k={k}: q-states={qs.Count} values per layer={(long)qs.Count * tri:N0} ({(long)qs.Count * tri * 2 / 1e9:F1} GB)");
            using var evf = new FileStream(Path.Combine(dir, $"EV{k}.f32"), FileMode.Create);
            var node = new JsonObject { ["k"] = k, ["q_states"] = qs.Count, ["triples"] = tri };
            var lev = V5Levels(qs); long sliceBytes = (long)qs.Count * w.S * 16;
            for (var n = 1; n <= maxN; n++)
            {
                var lc = Stopwatch.StartNew(); var passes = 0;
                var ev = Enumerable.Range(0, 127).Select(_ => new float[tri]).ToArray();
                var win = new ushort[][]?[w.MaxD + 1]; var pwin = n == 1 ? null : new ushort[][]?[w.MaxD + 1];
                using (var pf = n == 1 ? null : new V5Layer(V5File(dir, k, n - 1), w, qs.Count))
                using (var f = new FileStream(V5File(dir, k, n), FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20))
                    for (var h = w.H - 1; h >= 0; h--)
                    {
                        var free = win[w.MaxD];
                        for (var d = w.MaxD; d > 0; d--) { win[d] = win[d - 1]; if (pwin is not null) pwin[d] = pwin[d - 1]; }
                        if (free is not null) foreach (var a in free) Array.Clear(a);
                        win[0] = free ?? V5Alloc(qs.Count, w.S * 8);
                        if (pwin is not null) pwin[0] = pf!.Slice(h, threads);
                        passes = Math.Max(passes, V5SolveSlice(w, qs, h, win, pwin, lev, threads));
                        V5WriteSlice(f, h * sliceBytes, win[0]!);
                        V5Reveal(qs, win[0]!, bag, ev, h * w.S * 8, threads);
                    }
                win = null; pwin = null; GC.Collect();
                var sec = lc.Elapsed.TotalSeconds;
                foreach (var e in ev) evf.Write(MemoryMarshal.AsBytes(e.AsSpan()));
                var mean = Enumerable.Range(0, w.S).Average(s => (double)ev[126][s * 8 + HoldEmpty]);
                (double Mc, double Pred, double Ci) mc = default;
                if (mcGames > 0)
                {
                    using var cf = new V5Layer(V5File(dir, k, n), w, qs.Count); using var pf = n == 1 ? null : new V5Layer(V5File(dir, k, n - 1), w, qs.Count);
                    mc = V5Mc(w, qs, cf, pf, ev, mcGames, k * 10 + n, threads);
                }
                node[$"P{n}"] = new JsonObject
                {
                    ["mean_fresh_lowest"] = Math.Round(mean, 5), ["passes"] = passes, ["solve_seconds"] = Math.Round(sec, 1),
                    ["mc"] = Math.Round(mc.Mc, 5), ["mc_pred"] = Math.Round(mc.Pred, 5), ["mc_ci95_half"] = Math.Round(mc.Ci, 5), ["mc_games"] = mcGames,
                };
                Console.WriteLine($"k={k} P{n}: mean={mean:F5} passes={passes} solve={sec:F0}s mc={mc.Mc:F4} pred={mc.Pred:F4} +-{mc.Ci:F4} ws={Environment.WorkingSet / 1e9:F1}GB total={clock.Elapsed.TotalMinutes:F1}min");
            }
            File.WriteAllText(Path.Combine(dir, $"solve-k{k}.json"), node.ToJsonString());
        }
    }

    private static void V5McCommand(string dir, int k, int n, int games, int seed, int threads)
    {
        var w = V5World.LoadFrom(dir); var bag = MakeBag("full"); var qs = NiQSpace.Build(k, bag);
        var ev = new float[127][];
        using (var f = File.OpenRead(Path.Combine(dir, $"EV{k}.f32")))
        {
            f.Position = (n - 1) * 127L * w.SH * 8 * 4;
            for (var b = 0; b < 127; b++) { ev[b] = new float[w.SH * 8]; f.ReadExactly(MemoryMarshal.AsBytes(ev[b].AsSpan())); }
        }
        using var cf = new V5Layer(V5File(dir, k, n), w, qs.Count); using var pf = n == 1 ? null : new V5Layer(V5File(dir, k, n - 1), w, qs.Count);
        var (mc, pred, ci) = V5Mc(w, qs, cf, pf, ev, games, seed, threads);
        Console.WriteLine($"mc k={k} P{n} games={games} seed={seed}: mc={mc:F5} pred={pred:F5} diff={mc - pred:+0.00000;-0.00000} +-{ci:F5}");
    }

    private static void V5Check(string dir, string json, int kMax)
    {
        var w = V5World.LoadFrom(dir); var tri = w.SH * 8;
        var starts = JsonNode.Parse(File.ReadAllText(json))!["starts"]!.AsArray();
        for (var k = 0; k <= kMax; k++)
        {
            using var f = File.OpenRead(Path.Combine(dir, $"EV{k}.f32"));
            var layers = (int)(f.Length / (127L * tri * 4));
            for (var n = 1; n <= layers; n++)
            {
                var ev = new float[127][];
                for (var b = 0; b < 127; b++) { ev[b] = new float[tri]; f.ReadExactly(MemoryMarshal.AsBytes(ev[b].AsSpan())); }
                double mx = 0; var c = 0;
                foreach (var o in starts)
                {
                    var arr = o![$"P{n}_by_k"]!.AsArray(); if (arr.Count <= k || arr[k] is null) continue;
                    var h = o["h"]!.GetValue<int>() - w.H0; if (h < 0 || h >= w.H) continue;
                    var mine = ev[o["bag"]!.GetValue<int>() - 1][(h * w.S + o["s"]!.GetValue<int>()) * 8 + o["hold"]!.GetValue<int>()];
                    mx = Math.Max(mx, Math.Abs(arr[k]!.GetValue<double>() - mine)); c++;
                }
                Console.WriteLine($"check k={k} P{n}: starts={c} max abs diff={mx:E2}");
            }
        }
    }

    // ---------- eval ----------
    private static void V5Eval(string dir, int maxN, int nStates, int nSamples, int threads)
    {
        var clock = Stopwatch.StartNew();
        var w = V5World.LoadFrom(dir); var bag = MakeBag("full"); var tri = w.SH * 8;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        var qss = Enumerable.Range(0, 6).Select(k => NiQSpace.Build(k, bag)).ToArray();
        var q5 = qss[5];
        using (var f = new BinaryWriter(File.Create(Path.Combine(dir, "q5.i32"))))   // Q (packed), b, NextQ[7]
            for (var i = 0; i < q5.Count; i++) { f.Write(q5.Q[i]); f.Write(q5.B[i]); for (var p = 0; p < 7; p++) f.Write(q5.NextQ[i * 7 + p]); }

        // decision states (tri, parent qi, revealed p): cur = Q[0], next 5 = Q[1..4] + p, bag remainder Next[b, p]
        var v3 = new V5Layer[maxN + 1]; for (var n = 1; n <= maxN; n++) v3[n] = new V5Layer(V5File(dir, 3, n), w, qss[3].Count);
        var play = new ConcurrentBag<(int G, int T, int Tri, int Qi, int P)>();
        Parallel.For(0, Math.Max(200, nStates / 4), po, gi =>
        {
            var rng = new Random(900000 + gi);
            var seq = V5Seq(rng, 210);
            int t0 = rng.Next(7), cur = (rng.Next(Math.Min(w.H, 3)) * w.S + rng.Next(w.S)) * 8 + HoldEmpty, need = maxN;
            for (var t = t0; t < 190 && need > 0; t++)
            {
                play.Add((gi, t, cur, q5.Index[(V5Pack(seq, t, 5), V5Rem(seq, t + 5))], seq[t + 5]));
                var qn = qss[3].Index[(V5Pack(seq, t + 1, 3), V5Rem(seq, t + 4))]; int best = -1, bc = -1, bspin = 0;
                V5Children(w, cur, seq[t], (c, spin) => { int v = need - spin <= 0 ? 65535 : v3[need - spin][qn, c]; if (v > best) { best = v; bc = c; bspin = spin; } });
                if (bc < 0) break;
                cur = bc; need -= bspin;
            }
        });
        var ordered = play.OrderBy(x => x.G).ThenBy(x => x.T).ToArray();
        var rs = new Random(5); rs.Shuffle(ordered);
        var st = ordered.Take(nStates).Select(x => (x.Tri, x.Qi, x.P)).ToList();
        var nPlay = st.Count;
        (int Tri, int Qi) Uni(Random r)
        {
            int m = r.Next(7), set = 127, p;
            for (var i = 0; i < m; i++) { do p = r.Next(7); while ((set >> p & 1) == 0); set &= ~(1 << p); }
            var b = set - 1; var q = 0;
            for (var i = 0; i < 5; i++) { do p = r.Next(7); while (((b + 1) >> p & 1) == 0); q |= p << (3 * i); b = bag.Next[b, p]; }
            return (r.Next(tri), q5.Index[(q, b)]);
        }
        for (var i = 0; i < nStates; i++) { var (t, q) = Uni(rs); int p; do p = rs.Next(7); while (((q5.B[q] + 1) >> p & 1) == 0); st.Add((t, q, p)); }
        Console.WriteLine($"states: play {nPlay} (from {ordered.Length} decisions) + uniform {nStates} ({clock.Elapsed.TotalSeconds:F0}s)");

        var names = new List<string> { "truth" };
        for (var j = 0; j <= 5; j++) names.Add($"F{j}");           // 6 known pieces, leaf = E over j reveals of V*_j
        for (var j = 1; j <= 4; j++) names.Add($"G{j}");           // 6-j known pieces, leaf = V*_j with the remaining j known pieces
        for (var t = 2; t <= 3; t++) names.Add($"H{t}");           // t known pieces, leaf = E over t-1 reveals of V*_5 (committed plan)
        for (var r = 1; r <= 2; r++) names.Add($"R{r}");           // E over r further pieces of (search of 6+r known pieces, leaf V*_0)
        names.Add("N0");                                           // current piece only, leaf = V*_0 (what a no-next net shows)
        var C = names.Count; var res = new float[st.Count][]; for (var i = 0; i < res.Length; i++) res[i] = new float[C * maxN];
        var sizes = new long[8];
        void Put(int i, int col, int n, float v) { ref var x = ref res[i][col * maxN + n - 1]; if (v > x) x = v; }
        int Col(string s) => names.IndexOf(s);

        // per state the reachable (tri, spins) sets after d known pieces; reaching n spins at any depth makes P_n = 1
        (int Tri, int M)[] Expand((int Tri, int M)[] from, int piece, HashSet<int> seen, ref int maxM)
        {
            var o = new List<(int, int)>(); seen.Clear(); var mm = maxM;
            foreach (var x in from)
                V5Children(w, x.Tri, piece, (c, spin) => { var m = Math.Min(maxN, x.M + spin); mm = Math.Max(mm, m); if (seen.Add(c * 8 + m)) o.Add((c, m)); });
            maxM = mm; return o.ToArray();
        }
        void Run(string label, int count, Action<int, (int Tri, int M)[][], int[], int[], int, HashSet<int>> body)
        {
            var lc = Stopwatch.StartNew();
            Parallel.For(0, st.Count, po, () => new HashSet<int>(), (i, _, seen) =>
            {
                var (t0, qi, p) = st[i];
                var pc = new int[6]; for (var j = 0; j < 5; j++) pc[j] = q5.Q[qi] >> (3 * j) & 7; pc[5] = p;
                var sets = new (int, int)[7][]; var mms = new int[7]; sets[0] = [(t0, 0)]; var mm = 0;
                for (var d = 0; d < count; d++) { sets[d + 1] = Expand(sets[d], pc[d], seen, ref mm); mms[d + 1] = mm; }
                body(i, sets, mms, pc, bag.Next[q5.B[qi], p], seen);
                return seen;
            }, _ => { });
            Console.WriteLine($"{label}: {lc.Elapsed.TotalSeconds:F0}s (total {clock.Elapsed.TotalMinutes:F1} min)");
        }
        var evs = new float[6][][][];
        for (var j = 0; j <= 5; j++)
        {
            evs[j] = new float[maxN + 1][][];
            using var f = File.OpenRead(Path.Combine(dir, $"EV{j}.f32"));
            for (var n = 1; n <= maxN; n++) { evs[j][n] = new float[127][]; for (var b = 0; b < 127; b++) { evs[j][n][b] = new float[tri]; f.ReadExactly(MemoryMarshal.AsBytes(evs[j][n][b].AsSpan())); } }
        }
        int cF = Col("F0"), cN = Col("N0"), cR = Col("R1"), cG = Col("G1"), cH = Col("H2");
        Run("F, R, N0", 6, (i, sets, mms, pc, b, seen) =>
        {
            for (var d = 1; d <= 6; d++) Interlocked.Add(ref sizes[d], sets[d].Length);
            for (var j = 0; j <= 5; j++)
                for (var n = 1; n <= maxN; n++)
                {
                    if (n <= mms[6]) { Put(i, cF + j, n, 1f); continue; }
                    foreach (var (t, m) in sets[6]) Put(i, cF + j, n, evs[j][n - m][b][t]);
                }
            // bag remainder after the current piece only: put the 5 later pieces back (a full bag came from a single piece)
            var b1 = b; for (var j = 5; j >= 1; j--) { var set = b1 + 1 == 127 ? 0 : b1 + 1; b1 = (set | 1 << pc[j]) - 1; }
            for (var n = 1; n <= maxN; n++) { if (n <= mms[1]) Put(i, cN, n, 1f); else foreach (var (t, m) in sets[1]) Put(i, cN, n, evs[0][n - m][b1][t]); }
            void Rec((int, int)[] set, int bb, int mm, int left, double pr, double[] acc)
            {
                if (left == 0)
                {
                    for (var n = 1; n <= maxN; n++) { var v = n <= mm ? 1f : 0f; if (n > mm) foreach (var (t, m) in set) v = Math.Max(v, evs[0][n - m][bb][t]); acc[n] += pr * v; }
                    return;
                }
                var c = BitOperations.PopCount((uint)(bb + 1));
                for (var p = 0; p < 7; p++)
                    if (((bb + 1) >> p & 1) != 0) { var m2 = mm; var s2 = Expand(set, p, seen, ref m2); Rec(s2, bag.Next[bb, p], m2, left - 1, pr / c, acc); }
            }
            for (var r = 1; r <= 2; r++) { var acc = new double[maxN + 1]; Rec(sets[6], b, mms[6], r, 1.0, acc); for (var n = 1; n <= maxN; n++) Put(i, cR + r - 1, n, (float)acc[n]); }
        });
        evs = null!;
        // G1..G4, truth, H2, H3: one layer L and one height slice in memory; a leaf contributes to n = L + spins
        var state = new int[nSamples * 2]; var val = new ushort[maxN][]; for (var n = 0; n < maxN; n++) val[n] = new ushort[nSamples];
        const int block = 1 << 16;
        Parallel.For(0, (nSamples + block - 1) / block, po, bl =>
        {
            var r = new Random(7000 + bl);
            for (var i = bl * block; i < Math.Min(nSamples, (bl + 1) * block); i++) (state[i * 2], state[i * 2 + 1]) = Uni(r);
        });
        var tph = w.S * 8;
        for (var j = 1; j <= 5; j++)
        {
            var qj = qss[j]; var jj = j; var depths = j == 5 ? new[] { 1, 2, 3 } : [6 - j];
            // leaves per state: (tri, spins) sorted by height, and the q-states with their weights
            var leafSets = new (int Tri, int M)[st.Count][][]; var leafQ = new (int Qi, float Pr)[st.Count][][];
            Run($"expand for V{j}", depths[^1], (i, sets, mms, pc, b, seen) =>
            {
                leafSets[i] = depths.Select(d => sets[d].OrderBy(x => x.Tri).ToArray()).ToArray();
                leafQ[i] = depths.Select(d =>
                {
                    var q = 0; for (var x = d; x < 6; x++) q |= pc[x] << (3 * (x - d));
                    var leaves = new List<(int, float)>();
                    void Rev(int q0, int len, int bb, float pr)
                    {
                        if (len == jj) { leaves.Add((qj.Index[(q0, bb)], pr)); return; }
                        var c = BitOperations.PopCount((uint)(bb + 1));
                        for (var p = 0; p < 7; p++) if (((bb + 1) >> p & 1) != 0) Rev(q0 | p << (3 * len), len + 1, bag.Next[bb, p], pr / c);
                    }
                    Rev(q, 6 - d, b, 1f);
                    return leaves.ToArray();
                }).ToArray();
                for (var z = 0; z < depths.Length; z++) for (var n = 1; n <= mms[depths[z]]; n++) Put(i, jj < 5 ? cG + jj - 1 : z == 0 ? 0 : cH + z - 1, n, 1f);
            });
            for (var L = 1; L <= maxN; L++)
            {
                using var file = new V5Layer(V5File(dir, j, L), w, qj.Count); var LL = L;
                for (var h = 0; h < w.H; h++)
                {
                    var v = file.Slice(h, threads); int lo = h * tph, hi = lo + tph;
                    Parallel.For(0, st.Count, po, i =>
                    {
                        for (var z = 0; z < depths.Length; z++)
                        {
                            var col = jj < 5 ? cG + jj - 1 : z == 0 ? 0 : cH + z - 1; var qs = leafQ[i][z];
                            foreach (var (t, m) in leafSets[i][z])
                            {
                                if (t < lo || LL + m > maxN) continue;
                                if (t >= hi) break;
                                var a = 0f; foreach (var (qi, pr) in qs) a += pr * v[qi][t - lo];
                                Put(i, col, LL + m, a / 65535f);
                            }
                        }
                    });
                    if (j == 5) Parallel.For(0, nSamples, po, i => { var t = state[i * 2]; if (t >= lo && t < hi) val[LL - 1][i] = v[state[i * 2 + 1]][t - lo]; });
                    v = null!;
                }
                GC.Collect();
                Console.WriteLine($"leaf V{j} n={L} (total {clock.Elapsed.TotalMinutes:F1} min)");
            }
        }
        // labelled random pre-reveal states for the supervised reference and the net evaluation
        using (var f = File.Create(Path.Combine(dir, "samples.bin")))
        {
            f.Write(MemoryMarshal.AsBytes(state.AsSpan()));
            foreach (var a in val) f.Write(MemoryMarshal.AsBytes(a.AsSpan()));
        }
        using (var f = new BinaryWriter(File.Create(Path.Combine(dir, "eval.bin"))))
        {
            foreach (var x in st) { f.Write(x.Tri); f.Write(x.Qi); f.Write(x.P); }
            foreach (var r in res) f.Write(MemoryMarshal.AsBytes(r.AsSpan()));
        }
        var meta = new JsonObject
        {
            ["states"] = st.Count, ["play_states"] = nPlay, ["max_n"] = maxN, ["samples"] = nSamples,
            ["mean_set_size_by_depth"] = new JsonArray(Enumerable.Range(1, 6).Select(d => (JsonNode?)Math.Round(sizes[d] / (double)st.Count, 1)).ToArray()),
            ["columns"] = new JsonArray(names.Select(s => (JsonNode?)s).ToArray()),
        };
        File.WriteAllText(Path.Combine(dir, "eval.json"), meta.ToJsonString());
        Console.WriteLine($"done {clock.Elapsed.TotalMinutes:F1} min");
    }
}
