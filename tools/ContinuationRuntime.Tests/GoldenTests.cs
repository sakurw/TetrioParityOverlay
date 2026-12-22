using System.Diagnostics;
using System.Runtime.InteropServices;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>T4-T9 and the latency run on the 546 E1 starts (fixtures copied from benchmarks/results/m2/e1cs).</summary>
internal sealed class GoldenTests
{
    internal sealed record E1Start(ushort[] Rows, int Hold, int Bag0, int[] Window, int Group);

    private const int MAXN = ContinuationValueConstants.MaxN;
    private readonly ContinuationRootSearch _search;
    private readonly ContinuationValueModel _model;
    private readonly string _fixtures;
    private readonly int _threads;
    private readonly List<E1Start> _starts;
    private float[]? _fp32B8d1;

    public GoldenTests(ContinuationRootSearch search, ContinuationValueModel model, string fixtures, int threads)
    {
        _search = search;
        _model = model;
        _fixtures = fixtures;
        _threads = threads;
        _starts = ReadStarts(Path.Combine(fixtures, "e1-states.bin"));
    }

    /// <summary>int32 S, then per start: ushort rows[20], sbyte hold, short bag0, sbyte win[6], byte group.</summary>
    internal static List<E1Start> ReadStarts(string path)
    {
        var data = File.ReadAllBytes(path);
        var s = BitConverter.ToInt32(data, 0);
        const int rb = 40 + 1 + 2 + 6 + 1;
        if (data.Length != 4 + s * rb) throw new InvalidDataException("states length");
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

    internal static ContinuationRootRequest ToRequest(E1Start start, bool holdUsed = false) => new(
        start.Rows,
        Current: start.Window[0],
        Hold: start.Hold,
        HoldUsed: holdUsed,
        Next: start.Window.AsSpan(1).ToArray(),
        RemainingBagHypotheses: [ContinuationRootRequest.RemainingBagFromE1Bag0(start.Bag0, start.Window[0])]);

    private float[] ReadF32(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(_fixtures, name))).ToArray();
    private double[] ReadF64(string name) => MemoryMarshal.Cast<byte, double>(File.ReadAllBytes(Path.Combine(_fixtures, name))).ToArray();

    private static double Disp(double a) => Math.Floor(a * 100 + 0.5) / 100;

    /// <summary>The EdgeVerify / Python fixtures cs-*.f32 and py-fp32-b8d{1,3}.f64 use the old definition.</summary>
    private const ContinuationRootValueDefinition Old = ContinuationRootValueDefinition.DeepestLiveLevel;
    private const ContinuationRootValueDefinition Fixed = ContinuationRootValueDefinition.DeadEndIsZero;

    private float[] RunAll(ContinuationNetPrecision precision, int depth, int threads, List<double>? latencyMs = null,
        ContinuationRootValueDefinition definition = Old, long[]? deadEndTargets = null)
    {
        var opt = new ContinuationSearchOptions(Beam: 8, Depth: depth, Threads: threads, Precision: precision, ValueDefinition: definition,
            RootMonotone: ContinuationMonotone.None);
        var vals = new float[_starts.Count * MAXN];
        for (var i = 0; i < _starts.Count; i++)
        {
            var sw = Stopwatch.StartNew();
            var res = _search.Evaluate(ToRequest(_starts[i]), opt, CancellationToken.None);
            if (deadEndTargets is not null) deadEndTargets[i] = res.BeamDeadEndTargets;
            latencyMs?.Add(sw.Elapsed.TotalMilliseconds);
            Assert.True(res.PrecisionUsed == precision, $"precision used {res.PrecisionUsed}");
            Assert.True(res.DepthUsed == depth, "depth used");
            res.Mean.ToArray().CopyTo(vals, i * MAXN);
        }
        return vals;
    }

    private static (double MaxDiff, int DispMismatch, int RootsAllSame) Compare(float[] a, IReadOnlyList<double> b)
    {
        double max = 0;
        var mism = 0;
        var roots = 0;
        for (var i = 0; i < a.Length / MAXN; i++)
        {
            var same = true;
            for (var n = 0; n < MAXN; n++)
            {
                var j = i * MAXN + n;
                max = Math.Max(max, Math.Abs(a[j] - b[j]));
                if (Disp(a[j]) != Disp(b[j])) { mism++; same = false; }
            }
            if (same) roots++;
        }
        return (max, mism, roots);
    }

    public void Fp32RootValuesMatchEdgeVerify()
    {
        Assert.True(_starts.Count == 546, $"starts {_starts.Count}");
        var v = RunAll(ContinuationNetPrecision.Fp32, 1, _threads);
        _fp32B8d1 = v;
        var cs = ReadF32("cs-fp32-b8d1.f32");
        var py = ReadF64("py-fp32-b8d1.f64");
        var (dCs, mCs, _) = Compare(v, cs.Select(x => (double)x).ToArray());
        var (dPy, mPy, _) = Compare(v, py);
        var bitSame = v.AsSpan().SequenceEqual(cs);
        Program.Info($"fp32 b8d1 vs EdgeVerify: max|diff|={dCs:E2} 2-dec mismatches={mCs}/{v.Length} bit-identical={bitSame}");
        Program.Info($"fp32 b8d1 vs Python:     max|diff|={dPy:E2} 2-dec mismatches={mPy}/{v.Length}");
        // spec 9.1 examples
        foreach (var (i, p1, p5) in new[] { (345, 1.0, 0.944060), (400, 1.0, 0.419748), (545, 1.0, 0.471349) })
            Program.Info($"start {i}: P1={v[i * 5]:F6} P5={v[i * 5 + 4]:F6} (spec table {p1:F6} / {p5:F6})");
        var dead = Enumerable.Range(0, 546).Count(i => v.AsSpan(i * 5, 5).ToArray().All(x => x == 0));
        Program.Info($"roots with all-zero value: {dead}");
        Assert.True(dCs <= 1e-6, $"max diff vs EdgeVerify {dCs}");
        Assert.True(mCs == 0, $"2-decimal mismatches vs EdgeVerify {mCs}");
        Assert.True(dPy <= 2e-6, $"max diff vs Python {dPy}");
        Assert.True(mPy == 0, $"2-decimal mismatches vs Python {mPy}");
    }

    public void Fp32Depth3MatchesEdgeVerify()
    {
        var v = RunAll(ContinuationNetPrecision.Fp32, 3, _threads);
        var cs = ReadF32("cs-fp32-b8d3.f32");
        var (d, m, _) = Compare(v, cs.Select(x => (double)x).ToArray());
        Program.Info($"fp32 b8d3 vs EdgeVerify: max|diff|={d:E2} 2-dec mismatches={m} bit-identical={v.AsSpan().SequenceEqual(cs)}");
        Assert.True(d <= 1e-6 && m == 0, "b8d3");
    }

    /// <summary>
    /// Corrected root value (DeadEndIsZero, the default) vs Python. Fixtures py-fp32-b8d{1,3}-rootfix.f64 = float64 [546, 5]:
    /// e1_root_value_vs_mc.root_value() on the CPU in fp32 (no autocast, same path as e1_csharp_root_check.py export,
    /// whose old values it reproduces bit for bit), then the e1_rootfix.py rule: 0 where lvl &lt; d and no hit.
    /// Python dead-end roots: b8d1 10 on 2 starts (243, 302; both real); b8d3 25 on 5 starts (243, 287, 292, 302, 395).
    /// </summary>
    public void Fp32CorrectedMatchesPython(int depth)
    {
        var (expRoots, expStarts) = depth switch { 1 => (10, new[] { 243, 302 }), 3 => (25, new[] { 243, 287, 292, 302, 395 }), _ => throw new ArgumentException("depth") };
        var dead = new long[_starts.Count];
        var v = RunAll(ContinuationNetPrecision.Fp32, depth, _threads, definition: Fixed, deadEndTargets: dead);
        var old = depth == 1 && _fp32B8d1 is not null ? _fp32B8d1 : RunAll(ContinuationNetPrecision.Fp32, depth, _threads, definition: Old);
        var py = ReadF64($"py-fp32-b8d{depth}-rootfix.f64");
        var pyOld = ReadF64($"py-fp32-b8d{depth}.f64");
        var (d, m, _) = Compare(v, py);
        // default options use the corrected definition
        var def = _search.Evaluate(ToRequest(_starts[expStarts[0]]), new ContinuationSearchOptions(Depth: depth, Threads: _threads, Precision: ContinuationNetPrecision.Fp32, RootMonotone: ContinuationMonotone.None), CancellationToken.None);
        Assert.True(def.Mean.ToArray().AsSpan().SequenceEqual(v.AsSpan(expStarts[0] * MAXN, MAXN)), "default definition is DeadEndIsZero");
        int changed = 0, otherDiff = 0, pyChanged = 0, setMismatch = 0;
        var changedStarts = new SortedSet<int>();
        var groups = new int[3];
        for (var j = 0; j < v.Length; j++)
        {
            var c = v[j] != old[j];
            var pc = py[j] != pyOld[j];
            if (c) { changed++; if (changedStarts.Add(j / MAXN)) groups[_starts[j / MAXN].Group]++; if (v[j] != 0f) otherDiff++; }
            if (pc) pyChanged++;
            if (c != pc) setMismatch++;
        }
        var deadTotal = dead.Sum();
        var deadStarts = Enumerable.Range(0, dead.Length).Where(i => dead[i] > 0).ToArray();
        Program.Info($"fp32 b8d{depth} corrected vs Python rootfix: max|diff|={d:E2} 2-dec mismatches={m}/{v.Length}");
        Program.Info($"b8d{depth} corrected vs old: changed values={changed} on {changedStarts.Count} starts [{string.Join(", ", changedStarts)}] (real/pool_high/pool_easy {string.Join("/", groups)}); Python changed={pyChanged}; set mismatches={setMismatch}; beam dead-end targets (counter)={deadTotal}");
        Assert.True(d <= 1e-6, $"max diff vs Python rootfix {d}");
        Assert.True(m == 0, $"2-decimal mismatches vs Python rootfix {m}");
        Assert.True(otherDiff == 0, "a changed value is not 0");
        Assert.True(setMismatch == 0, "changed set differs from Python");
        Assert.True(changed == expRoots && changedStarts.SequenceEqual(expStarts), $"changed {changed} on [{string.Join(",", changedStarts)}]");
        Assert.True(deadTotal == expRoots && deadStarts.SequenceEqual(expStarts), $"dead-end counter {deadTotal}");
        // old definition on the same run: counter identical, values untouched
        var deadOld = new long[_starts.Count];
        var vOld = RunAll(ContinuationNetPrecision.Fp32, depth, _threads, definition: Old, deadEndTargets: deadOld);
        Assert.True(vOld.AsSpan().SequenceEqual(old) && deadOld.SequenceEqual(dead), "old definition rerun");
    }

    public void Int8RootValuesMatchEdgeVerify()
    {
        var v = RunAll(ContinuationNetPrecision.Int8, 1, _threads);
        var cs = ReadF32("cs-int8-b8d1.f32");
        var fp = _fp32B8d1 ?? RunAll(ContinuationNetPrecision.Fp32, 1, _threads);
        var (dCs, mCs, _) = Compare(v, cs.Select(x => (double)x).ToArray());
        var (dFp, mFp, rootsSame) = Compare(v, fp.Select(x => (double)x).ToArray());
        var agree = 1.0 - (double)mFp / v.Length;
        var perN = new double[MAXN];
        for (var n = 0; n < MAXN; n++)
        {
            var same = 0;
            for (var i = 0; i < 546; i++) if (Disp(v[i * 5 + n]) == Disp(fp[i * 5 + n])) same++;
            perN[n] = same / 546.0;
        }
        var meanShift = Enumerable.Range(0, v.Length).Average(j => (double)v[j] - fp[j]);
        Program.Info($"int8 b8d1 vs EdgeVerify int8: max|diff|={dCs:E2} 2-dec mismatches={mCs} bit-identical={v.AsSpan().SequenceEqual(cs)}");
        Program.Info($"int8 vs fp32: max|diff|={dFp:F4} 2-dec agreement={agree:P1} per-P {string.Join(" / ", perN.Select(x => x.ToString("P1")))} roots all-equal={rootsSame}/546 ({rootsSame / 546.0:P1}) mean shift={meanShift:+0.00000;-0.00000}");
        Assert.True(dCs <= 1e-6, $"int8 vs EdgeVerify int8 {dCs}");
        Assert.True(dFp <= 0.017, $"int8 vs fp32 max diff {dFp}");
        Assert.True(agree >= 0.95, $"int8 display agreement {agree}");
    }

    public void ThreadCountDoesNotChangeValues()
    {
        var v8 = _fp32B8d1 ?? RunAll(ContinuationNetPrecision.Fp32, 1, 8);
        foreach (var t in new[] { 1, 4, 8 })
        {
            var v = RunAll(ContinuationNetPrecision.Fp32, 1, t);
            Assert.True(v.AsSpan().SequenceEqual(v8), $"threads {t} differs");
        }
    }

    public void HoldUsedRestrictsRootOnly()
    {
        var opt0 = new ContinuationSearchOptions(Beam: 8, Depth: 0, Threads: _threads, Precision: ContinuationNetPrecision.Fp32);
        var opt1 = opt0 with { Depth = 1 };
        int noHoldChildSame = 0, noHoldChildRoots = 0, depth1Higher = 0, depth0Checked = 0, fewerChildren = 0;
        for (var i = 0; i < _starts.Count; i++)
        {
            var s = _starts[i];
            var a0 = _search.Evaluate(ToRequest(s), opt0, CancellationToken.None);
            var b0 = _search.Evaluate(ToRequest(s, holdUsed: true), opt0, CancellationToken.None);
            // depth 0: the HoldUsed children are a subset, so the value can only drop
            for (var n = 1; n <= 5; n++) Assert.True(b0.Mean[n] <= a0.Mean[n], $"start {i} depth 0 P{n}: HoldUsed {b0.Mean[n]} > {a0.Mean[n]}");
            depth0Checked++;
            if (b0.Children < a0.Children) fewerChildren++;
            var a1 = _search.Evaluate(ToRequest(s), opt1, CancellationToken.None);
            var b1 = _search.Evaluate(ToRequest(s, holdUsed: true), opt1, CancellationToken.None);
            if (s.Hold == s.Window[0])
            {
                // no hold child at the root anyway (hold == current): identical
                noHoldChildRoots++;
                Assert.True(a1.Mean == b1.Mean && a1.Children == b1.Children, $"start {i}: hold == current but HoldUsed changed the value");
                noHoldChildSame++;
            }
            else
            {
                Assert.True(b0.Children <= a0.Children, $"start {i}: HoldUsed added root children");
                for (var n = 1; n <= 5; n++) if (b1.Mean[n] > a1.Mean[n]) depth1Higher++;
            }
        }
        Program.Info($"depth 0: HoldUsed <= free on {depth0Checked} roots; fewer root children on {fewerChildren}; hold == current roots identical {noHoldChildSame}/{noHoldChildRoots}");
        Program.Info($"depth 1 (beam effect, informational): HoldUsed value > free on {depth1Higher} (root, n) pairs");
        // hand-built board: hold empty, HoldUsed removes exactly the (board, hold = current) child at level 0
        var rows = new ushort[40];
        var req = new ContinuationRootRequest(rows, 1, 7, false, [0], [127 & ~(1 << 1)]);
        var reqUsed = req with { HoldUsed = true };
        var r0 = _search.Evaluate(req, opt0, CancellationToken.None);
        var r1 = _search.Evaluate(reqUsed, opt0, CancellationToken.None);
        var moves = new List<ContinuationMove>();
        new ContinuationMoveGenerator(ContinuationRulesTable.AsTrainedM5c2).Generate(rows, 1, moves);
        Assert.True(r1.Children == 5 * moves.Count && r0.Children == 5 * (moves.Count + 1), $"children {r0.Children} / {r1.Children} vs moves {moves.Count}");
    }

    public void BagHypothesesAreAveraged()
    {
        var checkedRoots = 0;
        var fp = new ContinuationSearchOptions(Beam: 8, Depth: 1, Threads: _threads, Precision: ContinuationNetPrecision.Fp32);
        for (var i = 0; i < _starts.Count && checkedRoots < 40; i += 7)
        {
            var s = _starts[i];
            var next = s.Window.Skip(1).ToArray();
            var hyps = Enumerable.Range(1, 127).Where(h => ContinuationRootRequest.IsConsistent(h, next)).ToList();
            if (hyps.Count < 3) continue;
            var rng = new Random(i);
            var pick = hyps.OrderBy(_ => rng.Next()).Take(2 + i % 2).Order().ToArray();
            var baseReq = ToRequest(s);
            var multi = _search.Evaluate(baseReq with { RemainingBagHypotheses = pick }, fp, CancellationToken.None);
            var singles = pick.Select(h => _search.Evaluate(baseReq with { RemainingBagHypotheses = [h] }, fp, CancellationToken.None)).ToArray();
            Assert.True(multi.BagHypotheses == pick.Length, "count");
            for (var n = 1; n <= 5; n++)
            {
                var mean = (float)(singles.Sum(r => (double)r.Mean[n]) / singles.Length);
                Assert.True(multi.Mean[n] == mean, $"start {i} P{n}: mean {multi.Mean[n]} vs {mean}");
                Assert.True(multi.Min[n] == singles.Min(r => r.Mean[n]) && multi.Max[n] == singles.Max(r => r.Mean[n]), "min / max");
                Assert.True(multi.Min[n] <= multi.Mean[n] && multi.Mean[n] <= multi.Max[n], "order");
            }
            checkedRoots++;
        }
        Assert.True(checkedRoots >= 10, $"only {checkedRoots} roots checked");
        // Auto picks int8 for several hypotheses (when built), fp32 for one
        var s0 = _starts[0];
        var autoOpt = new ContinuationSearchOptions(Threads: _threads);
        var one = _search.Evaluate(ToRequest(s0), autoOpt, CancellationToken.None);
        Assert.True(one.PrecisionUsed == ContinuationNetPrecision.Fp32, "auto, one hypothesis -> fp32");
        var nx = s0.Window.Skip(1).ToArray();
        var two = Enumerable.Range(1, 127).Where(h => ContinuationRootRequest.IsConsistent(h, nx)).Take(2).ToArray();
        var many = _search.Evaluate(ToRequest(s0) with { RemainingBagHypotheses = two }, autoOpt, CancellationToken.None);
        Assert.True(many.PrecisionUsed == (_model.Int8 is null ? ContinuationNetPrecision.Fp32 : ContinuationNetPrecision.Int8), "auto, several -> int8");
        // more than MaxBagHypotheses: refused
        var nine = Enumerable.Range(1, 9).ToArray();
        Assert.Throws<ArgumentException>(() => _search.Evaluate(ToRequest(s0) with { RemainingBagHypotheses = nine }, autoOpt, CancellationToken.None), "9 hypotheses");
        Assert.True(!ContinuationRootRequest.TryCreate(s0.Rows, s0.Window[0], s0.Hold, false, nx, nine, 8, out _, out var why) && why == "袋の位置を確認中", "TryCreate 9");
        var bad = Enumerable.Range(1, 127).First(h => !ContinuationRootRequest.IsConsistent(h, nx));
        Assert.True(!ContinuationRootRequest.TryCreate(s0.Rows, s0.Window[0], s0.Hold, false, nx, [bad], 8, out _, out why) && why == "袋の同期待ち", "TryCreate inconsistent");
        Assert.True(ContinuationRootRequest.TryCreate(s0.Rows, s0.Window[0], s0.Hold, false, nx, two, 8, out var created, out _) && created!.Next.Count == 5, "TryCreate ok");
        // no next: depth 0
        var d0 = _search.Evaluate(ToRequest(s0) with { Next = [] }, autoOpt, CancellationToken.None);
        Assert.True(d0.DepthUsed == 0, "no next -> depth 0");
        // cell above the ceiling: dead end, all zero
        var high = (ushort[])s0.Rows.Clone();
        high[21] = 1;
        var de = _search.Evaluate(ToRequest(s0) with { Rows = high }, autoOpt, CancellationToken.None);
        Assert.True(de.IsDeadEnd && de.Mean.ToArray().All(x => x == 0), "dead end above ceiling");
    }

    public void CancellationIsObserved()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var opt = new ContinuationSearchOptions(Threads: _threads, Precision: ContinuationNetPrecision.Fp32, ValueDefinition: Old, RootMonotone: ContinuationMonotone.None);
        Assert.Throws<OperationCanceledException>(() => _search.Evaluate(ToRequest(_starts[3]), opt, cts.Token), "cancelled token");
        var after = _search.Evaluate(ToRequest(_starts[3]), opt, CancellationToken.None);
        var cs = ReadF32("cs-fp32-b8d1.f32");
        Assert.True(after.Mean.ToArray().AsSpan().SequenceEqual(cs.AsSpan(3 * 5, 5)), "value after cancellation");
    }

    public void Latency()
    {
        // warm-up
        for (var i = 0; i < 10; i++) _search.Evaluate(ToRequest(_starts[i]), new ContinuationSearchOptions(Threads: _threads, Precision: ContinuationNetPrecision.Fp32), CancellationToken.None);
        // definition order alternates (Fixed, Old, Fixed, Old) at 8 threads so drift in background load affects both
        var configs = new List<(ContinuationNetPrecision, int, ContinuationRootValueDefinition)>
        {
            (ContinuationNetPrecision.Fp32, 8, Fixed), (ContinuationNetPrecision.Fp32, 8, Old),
            (ContinuationNetPrecision.Fp32, 8, Fixed), (ContinuationNetPrecision.Fp32, 8, Old),
            (ContinuationNetPrecision.Fp32, 4, Fixed),
        };
        if (_model.Int8 is not null)
        {
            configs.Add((ContinuationNetPrecision.Int8, 8, Fixed)); configs.Add((ContinuationNetPrecision.Int8, 8, Old));
            configs.Add((ContinuationNetPrecision.Int8, 4, Fixed));
        }
        foreach (var (prec, t, def) in configs)
        {
            if (t > _threads) continue;
            var lat = new List<double>();
            RunAll(prec, 1, t, lat, def);
            lat.Sort();
            double Q(double q) => lat[Math.Min(lat.Count - 1, (int)Math.Floor(q * (lat.Count - 1) + 0.5))];
            Program.Info($"latency {prec} threads={t} {def}: median {Q(0.5):F1} / p95 {Q(0.95):F1} / p99 {Q(0.99):F1} / max {lat[^1]:F1} ms / mean {lat.Average():F2} (n={lat.Count})");
        }
        // 8 hypotheses (Auto -> int8 when available)
        foreach (var def in new[] { Fixed, Old })
        {
            var lat8 = new List<double>();
            var autoOpt = new ContinuationSearchOptions(Threads: Math.Min(8, _threads), ValueDefinition: def);
            foreach (var s in _starts)
            {
                var nx = s.Window.Skip(1).ToArray();
                var hyps = Enumerable.Range(1, 127).Where(h => ContinuationRootRequest.IsConsistent(h, nx)).Take(8).ToArray();
                var sw = Stopwatch.StartNew();
                _search.Evaluate(ToRequest(s) with { RemainingBagHypotheses = hyps }, autoOpt, CancellationToken.None);
                lat8.Add(sw.Elapsed.TotalMilliseconds);
            }
            lat8.Sort();
            Program.Info($"latency Auto with 8 bag hypotheses threads={autoOpt.Threads} {def}: median {lat8[lat8.Count / 2]:F1} / p95 {lat8[(int)(0.95 * (lat8.Count - 1) + 0.5)]:F1} / max {lat8[^1]:F1} ms");
        }
    }
}
