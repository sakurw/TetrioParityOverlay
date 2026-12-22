using System.Diagnostics;
using System.Runtime.InteropServices;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>
/// Queue-aware net and search. Reference values: benchmarks/queue_runtime_fixtures.py. The tiny random nets are fixtures, so
/// those tests need no weights; the m5e run4 tests need the exported weights (benchmarks/export_queue_net.py).
/// </summary>
internal sealed class QueueTests(string fixtures, int threads)
{
    private const int MaxN = 5;
    private readonly string _dir = Path.Combine(fixtures, "queue");
    private readonly List<GoldenTests.E1Start> _starts = GoldenTests.ReadStarts(Path.Combine(fixtures, "e1-states.bin"));

    /// <summary>Raw values, every P_n with its own beam: the definition of m5e_next_aware.py decide_q.</summary>
    private static ContinuationQueueRootSearch Raw(ContinuationQueueModel m, bool holdLock = true, bool mirror = false) =>
        new(m) { NetMonotone = ContinuationMonotone.None, FixedBeam = true, HoldLock = holdLock, MirrorAverage = mirror };

    private ContinuationSearchOptions Options(int depth, int beam = 8, ContinuationNetPrecision precision = ContinuationNetPrecision.Fp32,
        ContinuationMonotone root = ContinuationMonotone.Raise) =>
        new(Beam: beam, Depth: depth, Threads: threads, Precision: precision, RootMonotone: root);

    private static float[] Run(ContinuationQueueRootSearch search, IEnumerable<GoldenTests.E1Start> starts, ContinuationSearchOptions o, List<double>? ms = null)
    {
        var all = new List<float>();
        foreach (var s in starts)
        {
            var r = search.Evaluate(GoldenTests.ToRequest(s), o, CancellationToken.None);
            ms?.Add(r.Elapsed.TotalMilliseconds);
            all.AddRange(r.Mean.ToArray());
            foreach (var h in r.ExtraHeads.Values) all.AddRange(h);
        }
        return all.ToArray();
    }

    /// <summary>
    /// beam: values that are both above 0.9999 may differ by 1E-5. Up there many positions differ by less than the rounding of the two
    /// programs, so the beams keep different ones of them.
    /// </summary>
    private void Same(float[] actual, string fixture, bool beam = false)
    {
        var expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(_dir, fixture + ".f32"))); // _dir is ignored for a full path
        fixture = Path.GetFileName(fixture);
        Assert.True(actual.Length == expected.Length, $"{fixture}: {actual.Length} values, expected {expected.Length}");
        var max = 0.0;
        var (shown, ones) = (0, 0);
        for (var i = 0; i < actual.Length; i++)
        {
            if (beam && actual[i] > 0.9999f && expected[i] > 0.9999f && Math.Abs(actual[i] - expected[i]) is > 1e-6f and <= 1e-5f) { ones++; continue; }
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
            if (Math.Floor(actual[i] * 100.0 + 0.5) != Math.Floor(expected[i] * 100.0 + 0.5)) shown++;
        }
        Program.Info($"{fixture}: {actual.Length} values, max|diff|={max:E2}, 2-decimal mismatches={shown}{(beam ? $", {ones} above 0.9999 within 1E-5" : "")}");
        Assert.True(max <= 1e-6 && shown == 0, $"{fixture}: max diff {max:E2}, 2-decimal mismatches {shown}");
    }

    private IEnumerable<GoldenTests.E1Start> Every(int step) => _starts.Where((_, i) => i % step == 0);

    public void TinyNetsMatchPython()
    {
        foreach (var name in new[] { "tiny-mlp", "tiny-res", "tiny-row", "tiny-look" }) MatchesM6(ContinuationQueueModel.Load(Path.Combine(_dir, name)), Path.Combine(_dir, name));
    }

    /// <summary>prefix-mode0 / -mode1-all, and the same with "sym" = averaged over the mirror image (m6_common.py).</summary>
    public void MatchesM6(ContinuationQueueModel m, string prefix)
    {
        foreach (var mirror in new[] { false, true })
        {
            if (mirror && !File.Exists(Path.Combine(_dir, prefix + "-sym-mode0.f32"))) continue;
            var search = Raw(m, mirror: mirror);
            var name = prefix + (mirror ? "-sym" : "");
            Same(Run(search, Every(14), Options(0, root: ContinuationMonotone.None)), name + "-mode0");
            Same(Run(search, Every(14), Options(1, 100_000, root: ContinuationMonotone.None)), name + "-mode1-all");
        }
    }

    /// <summary>pick_beam (beam 8, 3 NEXT pieces) for n = 1..5; -zero: a beam that dies before its last piece counts as 0.</summary>
    public void BeamMatchesPython(string directory, string prefix)
    {
        var m = ContinuationQueueModel.Load(directory);
        var o = Options(3, root: ContinuationMonotone.None) with { Method = ContinuationQueueMethod.Beam };
        float[] First(float[] v) => v.Where((_, i) => i % m.Outputs < MaxN).ToArray(); // pick_beam plays for the first head only
        Same(First(Run(Raw(m), Every(14), o)), prefix + "-beam8d3-zero", beam: true);
        Same(First(Run(Raw(m), Every(14), o with { ValueDefinition = ContinuationRootValueDefinition.DeepestLiveLevel })), prefix + "-beam8d3", beam: true);
        var small = ContinuationQueueModel.Load(Path.Combine(directory, "small"));
        ContinuationQueueRootSearch Two() => new(m, null, small) { NetMonotone = ContinuationMonotone.None };
        Same(First(Run(Two(), Every(14), o with { Leaves = 1_000_000 })), prefix + "-beam8d3-small-zero", beam: true);
        var (few, all) = (Run(Two(), Every(14), o with { Leaves = 4 }), Run(Two(), Every(14), o with { Leaves = 1_000_000 }));
        Assert.True(few.Zip(all).All(x => x.First <= x.Second) && !few.AsSpan().SequenceEqual(all), "fewer leaves can only lower a value");
        // several bags at once = one by one
        var search = new ContinuationQueueRootSearch(m);
        var max = 0.0;
        foreach (var s in Every(50))
        {
            var bags = Bags(s).Take(4).ToArray();
            var request = GoldenTests.ToRequest(s);
            var multi = search.Evaluate(request with { RemainingBagHypotheses = bags }, o, CancellationToken.None).Mean;
            var single = bags.Select(b => search.Evaluate(request with { RemainingBagHypotheses = [b] }, o, CancellationToken.None).Mean).ToArray();
            for (var n = 1; n <= MaxN; n++) max = Math.Max(max, Math.Abs(multi[n] - single.Average(v => (double)v[n])));
        }
        // int8 and thread counts, with the settings of the display
        var display = ContinuationQueueRootSearch.Load(directory);
        Assert.True(display is { HasSmallNet: true } && display.DisplayFor(1) is { Method: ContinuationQueueMethod.Beam, Beam: 24, Depth: 5 }, "display settings");
        var whole = display.DisplayFor(1) with { BudgetMilliseconds = 60_000 }; // never cut, see DeadlineTests
        var one = Run(display, Every(14), whole with { Threads = 1 });
        Assert.True(Run(display, Every(14), whole with { Threads = Math.Min(4, threads) }).AsSpan().SequenceEqual(one), "threads change a value");
        for (var i = 0; i < one.Length; i++) Assert.True(i % (m.Outputs) is 0 or MaxN || one[i] <= one[i - 1], "P_n increases");
        var four = GoldenTests.ToRequest(_starts[3]);
        display.Evaluate(four with { Next = four.Next.Take(3).ToArray() }, display.DisplayFor(1), CancellationToken.None);
        Program.Info($"beam, up to 4 bags at once vs one by one: max|diff|={max:E2}");
        Assert.True(max <= 1e-6, $"bags: {max:E2}");
    }

    /// <summary>The fast T-spin count and move list against the moves of ContinuationMoveGenerator, on random boards and on boards of the state files.</summary>
    public void SpinCountsMatchGenerator()
    {
        var generator = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
        var rng = new Random(11);
        var states = File.ReadAllBytes(Path.Combine(_dir, "look-states.bin"));
        var (spins, full, boards) = (0, 0, 0);
        Parallel.For(0, 120_000, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => (new ProverMoves(), new List<ContinuationMove>()), (i, _, l) =>
        {
            var rows = new ushort[40];
            int seed;
            lock (rng) seed = rng.Next();
            var r = new Random(seed);
            if (i % 3 != 0)
            {
                // few holes per row, so that many rows can be completed
                var h = r.Next(3, i % 3 == 1 ? 9 : 20);
                for (var y = 0; y < h; y++)
                {
                    rows[y] = 0x3FF;
                    for (var k = r.Next(1, 5); k > 0; k--) rows[y] &= (ushort)~(1 << Math.Clamp(r.Next(0, 3) + r.Next(0, 8), 0, 9));
                }
            }
            else
            {
                var o = r.Next(states.Length / 148) * 148;
                for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(states, o + 2 * y);
                for (var k = r.Next(0, 3); k > 0; k--) rows[r.Next(0, 8)] ^= (ushort)(1 << r.Next(10));
            }
            if (rows.Contains((ushort)0x3FF)) return l;
            Span<int> expected = stackalloc int[8], actual = stackalloc int[8];
            l.Item2.Clear();
            generator.Generate(rows, ContinuationValueConstants.TIndex, l.Item2);
            foreach (var m in l.Item2) { expected[m.Kind - 1]++; expected[4 + m.MaxY / 5]++; }
            var b = ProverBoard.FromRows(rows);
            l.Item1.CountSpins(ref b, actual);
            Assert.True(actual.SequenceEqual(expected), $"board {string.Join(",", rows.Take(20))}: {string.Join(" ", actual.ToArray())}, expected {string.Join(" ", expected.ToArray())}");
            Interlocked.Add(ref spins, l.Item2.Count);
            Interlocked.Add(ref full, l.Item2.Count(m => m.Kind > 1));
            // and the moves themselves (the highest row only of T-spins)
            var piece = i % 7;
            l.Item2.Clear();
            generator.Generate(rows, piece, l.Item2);
            var moves = new List<ContinuationMove>();
            l.Item1.Moves(ref b, piece, moves);
            Assert.True(moves.Select(m => (m.After, m.Kind, m.IsTSpin ? m.MaxY : 0)).ToHashSet().SetEquals(l.Item2.Select(m => (m.After, m.Kind, m.IsTSpin ? m.MaxY : 0)))
                && moves.Count == l.Item2.Count, $"piece {piece}, board {string.Join(",", rows.Take(20))}: other moves");
            Interlocked.Increment(ref boards);
            return l;
        }, _ => { });
        Program.Info($"{boards} boards, {spins} T-spins, {full} full");
        Assert.True(spins > 10_000 && full > 3_000, "too few T-spins");
    }

    /// <summary>
    /// T-spin counts and look-ahead inputs, every bit, against benchmarks/queue_look_reference.py feats (m6_common.move_feats).
    /// </summary>
    public void MoveFeaturesMatchPython(string path)
    {
        var data = File.ReadAllBytes(path);
        const int size = 148;
        var n = data.Length / size;
        var row = ContinuationQueueModel.Load(Path.Combine(_dir, "tiny-look"));
        var searched = 0;
        Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => new ContinuationLookAhead(), (i, _, look) =>
        {
            var d = data.AsSpan(i * size, size);
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(d[(2 * y)..]);
            int hold = d[40], q1 = d[41], q2 = d[42], q3 = d[43];
            var f = new float[row.BoardFeatures];
            var spins = new int[8];
            row.CountSpins(rows, spins);
            row.EncodeBoard(rows, spins, f);
            var actual = new float[51];
            f.AsSpan(^24..).CopyTo(actual);
            var at = ContinuationLookAhead.SecondT(hold, q1, q2, q3, d[44], d[45]);
            var slot = spins.Take(4).Any(c => c > 0);
            actual[24 + at - 1] = 1;
            if (!slot) actual[24 + 5 + at] = 1;
            if (!slot && at is >= 2 and <= 4)
            {
                var r = look.Search(ProverBoard.FromRows(rows), hold, [q1, q2, q3], at);
                actual[24 + 12 + (at - 2) * 4 + r.First] = 1;
                (actual[48], actual[49], actual[50]) = (r.L0, r.L1, r.L2);
                Interlocked.Increment(ref searched);
            }
            for (var k = 0; k < 51; k++)
                Assert.True(BitConverter.SingleToUInt32Bits(actual[k]) == (uint)BitConverter.ToUInt16(d[(46 + 2 * k)..]) << 16, $"state {i}, feature {k}");
            return look;
        }, _ => { });
        Program.Info($"{n} states, {searched} with a search, all 51 features equal");
        Assert.True(searched > n / 5, "too few searches");
    }

    /// <summary>Hold empty: storing the current piece forces the next one, so the lock can only lower a value, and only here.</summary>
    public void HoldLockForcesTheNextPiece(ContinuationQueueModel m)
    {
        var (locked, free) = (Raw(m), Raw(m, holdLock: false));
        var o = Options(1, 100_000, root: ContinuationMonotone.None);
        var (empty, lower, max) = (0, 0, 0.0);
        foreach (var s in Every(6))
        {
            var r = GoldenTests.ToRequest(s);
            var (a, b) = (locked.Evaluate(r, o, CancellationToken.None).Mean.ToArray(), free.Evaluate(r, o, CancellationToken.None).Mean.ToArray());
            // a net with the lock input also values the locked state itself differently, so only one without it gives a bound
            if (r.Hold != ContinuationValueConstants.HoldEmpty) { Assert.True(a.AsSpan().SequenceEqual(b), "hold in use"); continue; }
            empty++;
            if (m.Manifest.Encoding.Contains("L1")) continue;
            Assert.True(a.Zip(b).All(x => x.First <= x.Second + 1e-6), "the lock raised a value");
            var d = a.Zip(b).Max(x => (double)x.Second - x.First);
            if (d > 1e-6) lower++;
            max = Math.Max(max, d);
        }
        Program.Info($"hold empty: {empty} starts, {lower} lower with the lock, by at most {max:F4}");
        Assert.True(empty > 0, "no start with an empty hold");
        // the small nets value a locked hold differently, so there the lock must show
        var tiny = ContinuationQueueModel.Load(Path.Combine(_dir, "tiny-res"));
        var changed = Every(6).Select(s => GoldenTests.ToRequest(s)).Where(r => r.Hold == ContinuationValueConstants.HoldEmpty)
            .Count(r => Raw(tiny).Evaluate(r, o, CancellationToken.None).Mean != Raw(tiny, holdLock: false).Evaluate(r, o, CancellationToken.None).Mean);
        Program.Info($"small net: {changed} of {empty} starts change with the lock");
        Assert.True(changed > 0, "the lock has no effect");
    }

    public void MatchesPython(ContinuationQueueModel m)
    {
        var search = Raw(m, holdLock: false);
        Same(Run(search, _starts, Options(0, root: ContinuationMonotone.None)), "m5e-run4-mode0");
        Same(Run(search, _starts, Options(1, root: ContinuationMonotone.None)), "m5e-run4-mode1-b8");
        Same(Run(search, Every(14), Options(1, 100_000, root: ContinuationMonotone.None)), "m5e-run4-mode1-all");
    }

    /// <summary>Never P_n &lt; P_{n+1}: queue-aware search (every depth, precision, beam and net rule) and the b8d1 search.</summary>
    public void ValuesNeverIncreaseInN(ContinuationQueueModel m, ContinuationRootSearch? b8d1)
    {
        Span<float> p = [0.5f, 0.6f, 0.2f, 0.3f, 0.25f];
        foreach (var (rule, expected) in new (ContinuationMonotone, float[])[]
        {
            (ContinuationMonotone.Raise, [0.6f, 0.6f, 0.3f, 0.3f, 0.25f]), (ContinuationMonotone.Lower, [0.5f, 0.5f, 0.2f, 0.2f, 0.2f]),
            (ContinuationMonotone.Average, [0.55f, 0.55f, 0.25f, 0.25f, 0.25f]), (ContinuationMonotone.None, p.ToArray()),
        })
        {
            var q = p.ToArray();
            ContinuationMonotoneCorrection.Apply(q, rule);
            Assert.True(q.Zip(expected).All(x => Math.Abs(x.First - x.Second) < 1e-6), $"{rule}: {string.Join(" ", q)}");
        }

        int raw = 0, checkedValues = 0;
        void Check(IContinuationRootEvaluator e, IEnumerable<GoldenTests.E1Start> starts, ContinuationSearchOptions o, bool bags, string what)
        {
            foreach (var s in starts)
            {
                var request = GoldenTests.ToRequest(s);
                if (bags) request = request with { RemainingBagHypotheses = Bags(s).Take(3).ToArray() };
                var r = e.Evaluate(request, o, CancellationToken.None);
                foreach (var v in new[] { r.Mean, r.Min, r.Max })
                    for (var n = 1; n < MaxN; n++, checkedValues++)
                    {
                        if (o.RootMonotone == ContinuationMonotone.None) { if (v[n] < v[n + 1]) raw++; continue; }
                        Assert.True(v[n] >= v[n + 1], $"{what}: P{n} {v[n]} < P{n + 1} {v[n + 1]}");
                    }
            }
        }

        Check(Raw(m), _starts, Options(0, root: ContinuationMonotone.None), false, "raw");
        Program.Info($"raw net, greedy: {raw / 3} adjacent pairs in the wrong order on {_starts.Count} starts");
        foreach (var rule in Enum.GetValues<ContinuationMonotone>())
        {
            var e = new ContinuationQueueRootSearch(m) { NetMonotone = rule };
            Check(e, _starts, Options(0), false, $"net {rule} depth 0");
            Check(e, Every(5), Options(1), false, $"net {rule} depth 1");
        }
        var search = new ContinuationQueueRootSearch(m);
        Check(search, Every(5), Options(1), true, "bags, fp32");
        Check(search, Every(60), Options(2, 3), false, "depth 2");
        if (m.HasInt8)
        {
            Check(search, _starts, Options(1, precision: ContinuationNetPrecision.Int8), false, "int8");
        }
        if (b8d1 is not null)
        {
            raw = 0;
            Check(b8d1, _starts, Options(1, root: ContinuationMonotone.None), false, "b8d1 raw");
            Program.Info($"raw b8d1: {raw / 3} adjacent pairs in the wrong order on {_starts.Count} starts");
            Check(b8d1, _starts, new ContinuationSearchOptions(Threads: threads), false, "b8d1 default options");
            Check(b8d1, Every(5), new ContinuationSearchOptions(Threads: threads), true, "b8d1 bags");
        }
        Program.Info($"{checkedValues} pairs checked");
    }

    private static IEnumerable<int> Bags(GoldenTests.E1Start s) =>
        Enumerable.Range(1, 127).Where(h => ContinuationRootRequest.IsConsistent(h, s.Window.AsSpan(1).ToArray()));

    public void BagHypothesesAreAveraged(ContinuationQueueModel m)
    {
        var search = new ContinuationQueueRootSearch(m);
        var checkedStarts = 0;
        foreach (var s in Every(23))
        {
            var bags = Bags(s).Take(5).ToArray();
            if (bags.Length < 2) continue;
            var request = GoldenTests.ToRequest(s);
            foreach (var depth in new[] { 0, 1 })
            {
                var multi = search.Evaluate(request with { RemainingBagHypotheses = bags }, Options(depth), CancellationToken.None);
                var single = bags.Select(b => search.Evaluate(request with { RemainingBagHypotheses = [b] }, Options(depth), CancellationToken.None).Mean).ToArray();
                for (var n = 1; n <= MaxN; n++)
                    Assert.True(Near(multi.Mean[n], single.Average(v => (double)v[n])) && Near(multi.Min[n], single.Min(v => v[n]))
                        && Near(multi.Max[n], single.Max(v => v[n])), $"depth {depth} P{n}: mean / min / max over {bags.Length} bags");
            }
            checkedStarts++;
        }
        Assert.True(checkedStarts >= 10, $"only {checkedStarts} starts");
        static bool Near(double a, double b) => Math.Abs(a - b) <= 1e-6; // the first-layer sums depend on the parent a board was found from
        var one = GoldenTests.ToRequest(_starts[0]);
        var auto = Options(1, precision: ContinuationNetPrecision.Auto);
        Assert.True(search.Evaluate(one, auto, CancellationToken.None).PrecisionUsed
            == (m.HasInt8 && m.Manifest.Arch != "mlp" ? ContinuationNetPrecision.Int8 : ContinuationNetPrecision.Fp32), "auto, one bag");
        var two = search.Evaluate(one with { RemainingBagHypotheses = Bags(_starts[0]).Take(2).ToArray() }, auto, CancellationToken.None);
        Assert.True(two.PrecisionUsed == (m.HasInt8 ? ContinuationNetPrecision.Int8 : ContinuationNetPrecision.Fp32), "auto, two bags");
    }

    /// <summary>Skipping zero groups, sorting the inputs and the row order change no bit against the plain integer sums.</summary>
    public void Int8KernelIsExact()
    {
        if (!System.Runtime.Intrinsics.X86.AvxVnni.IsSupported) { Program.Info("AVX-VNNI not available"); return; }
        var rng = new Random(5);
        foreach (var width in new[] { 16, 32, 48, 256 })
        {
            float[] Uniform(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
            var (weight, bias) = (Uniform(width * width), Uniform(width));
            var layer = new QueueNetLayer(width, width, weight, bias, true);
            const int rows = 18;
            var used = Enumerable.Range(0, width).Select(_ => rng.NextDouble() * rng.NextDouble()).ToArray(); // some inputs are rarely used
            var src = Enumerable.Range(0, rows * width).Select(i => i / width == 3 || rng.NextDouble() > used[i % width] ? 0f : (float)rng.NextDouble()).ToArray();
            var expected = new float[rows * width];
            for (var r = 0; r < rows; r++)
            {
                var max = src.AsSpan(r * width, width).ToArray().Max();
                for (var o = 0; o < width; o++)
                {
                    var scale = weight.AsSpan(o * width, width).ToArray().Max(Math.Abs) / 127f;
                    var sum = 0;
                    for (var i = 0; i < width && max > 0; i++)
                        sum += (int)(src[r * width + i] * (255f / max) + 0.5f) * Math.Clamp((int)MathF.Round(weight[o * width + i] / scale), -127, 127);
                    expected[r * width + o] = Math.Max(sum * (scale * (max / 255f)) + bias[o], 0f);
                }
            }
            float[] Multiply()
            {
                var dst = new float[rows * width];
                layer.MultiplyInt8(src, new byte[rows * width], new float[rows], new int[rows / QueueNetLayer.Rows * width / 4], dst, rows, true);
                return dst;
            }
            Assert.True(Multiply().AsSpan().SequenceEqual(expected), $"width {width}: inputs in their own order");
            layer.StartCounting();
            Multiply();
            layer.Reorder();
            Assert.True(Multiply().AsSpan().SequenceEqual(expected), $"width {width}: sorted inputs");
        }
    }

    /// <summary>The state right after joining a game: every remainder that fits the 5 NEXT pieces, as the display computes it.</summary>
    public void ManyBagsMatchSingleBags(ContinuationQueueModel m)
    {
        var search = new ContinuationQueueRootSearch(m);
        var o = ContinuationQueueRootSearch.DisplayOptions with { Threads = Math.Min(threads, ContinuationQueueRootSearch.DisplayThreadsManyBags), Precision = m.HasInt8 ? ContinuationNetPrecision.Int8 : ContinuationNetPrecision.Fp32 };
        var (max, values, most) = (0.0, 0, 0);
        foreach (var s in Every(9))
        {
            var bags = Bags(s).ToArray();
            most = Math.Max(most, bags.Length);
            var request = GoldenTests.ToRequest(s);
            var multi = search.Evaluate(request with { RemainingBagHypotheses = bags }, o, CancellationToken.None);
            var single = bags.Select(b => search.Evaluate(request with { RemainingBagHypotheses = [b] }, o, CancellationToken.None).Mean).ToArray();
            for (var n = 1; n <= MaxN; n++)
                foreach (var d in new[] { multi.Mean[n] - single.Average(v => (double)v[n]), multi.Min[n] - single.Min(v => v[n]), multi.Max[n] - single.Max(v => v[n]) })
                { max = Math.Max(max, Math.Abs(d)); values++; }
        }
        Program.Info($"{values} values, up to {most} bags, max|diff|={max:E2}");
        Assert.True(most == 8 && max <= 1e-6, $"max diff {max:E2}, at most {most} bags");
    }

    public void ThreadsDoNotChangeValues(ContinuationQueueModel m)
    {
        foreach (var precision in m.HasInt8 ? new[] { ContinuationNetPrecision.Fp32, ContinuationNetPrecision.Int8 } : [ContinuationNetPrecision.Fp32])
        {
            var search = new ContinuationQueueRootSearch(m);
            var one = Run(search, Every(6), Options(1, precision: precision) with { Threads = 1 });
            foreach (var t in new[] { 2, 4, 6 })
                Assert.True(Run(new ContinuationQueueRootSearch(m), Every(6), Options(1, precision: precision) with { Threads = t }).AsSpan().SequenceEqual(one),
                    $"{precision}: {t} threads differ from 1");
        }
    }

    public void Int8IsClose(ContinuationQueueModel m)
    {
        var search = new ContinuationQueueRootSearch(m);
        var f = Run(search, _starts, Options(1));
        var q = Run(search, _starts, Options(1, precision: ContinuationNetPrecision.Int8));
        var d = f.Zip(q, (a, b) => Math.Abs((double)a - b)).Order().ToArray();
        var same = f.Zip(q, (a, b) => Math.Floor(a * 100.0 + 0.5) == Math.Floor(b * 100.0 + 0.5)).Count(x => x) / (double)f.Length;
        Program.Info($"int8 vs fp32, depth 1: |diff| mean={d.Average():F5} p99={d[(int)(0.99 * (d.Length - 1))]:F4} max={d[^1]:F4}, over 0.01: {d.Count(x => x > 0.01)}/{d.Length}, same 2 decimals={same:P1}");
        Assert.True(same >= 0.9 && d.Average() <= 0.002, "int8 differs too much from fp32");
    }

    /// <summary>Relations that hold whatever the net is, and the refused inputs.</summary>
    public void SearchProperties(ContinuationQueueModel m)
    {
        var search = new ContinuationQueueRootSearch(m);
        var separate = new ContinuationQueueRootSearch(m) { FixedBeam = true };
        var none = CancellationToken.None;
        foreach (var s in Every(20))
        {
            var r = GoldenTests.ToRequest(s);
            var shared = search.Evaluate(r, Options(1), none);
            // the widening search starts with the same children
            var own = separate.Evaluate(r, Options(1, root: ContinuationMonotone.None), none);
            var free = search.Evaluate(r, Options(0), none);
            var used = search.Evaluate(r with { HoldUsed = true }, Options(0), none);
            for (var n = 1; n <= MaxN; n++)
            {
                Assert.True(shared.Mean[n] >= own.Mean[n], $"P{n}: shared beam {shared.Mean[n]} < separate beam {own.Mean[n]}");
                Assert.True(used.Mean[n] <= free.Mean[n], $"P{n}: hold used {used.Mean[n]} > free {free.Mean[n]}");
            }
        }

        // a missing NEXT piece is averaged: one placement for all completions, so at most the mean of the completed values
        foreach (var s in Every(60))
        {
            var r = GoldenTests.ToRequest(s);
            var four = r with { Next = r.Next.Take(4).ToArray() };
            var bag = r.Next.Take(4).Aggregate(r.RemainingBagHypotheses[0], ContinuationQueueModel.BagAfter);
            var pieces = Enumerable.Range(0, 7).Where(p => (bag >> p & 1) != 0).ToArray();
            var completed = pieces.Select(p => search.Evaluate(r with { Next = [.. four.Next, p] }, Options(0), none).Mean).ToArray();
            var v = search.Evaluate(four, Options(0), none).Mean;
            for (var n = 1; n <= MaxN; n++) Assert.True(v[n] <= completed.Average(c => (double)c[n]) + 1e-6, $"four NEXT pieces, P{n}");
            if (pieces.Length == 1) Assert.True(Enumerable.Range(1, MaxN).All(n => Math.Abs(v[n] - completed[0][n]) < 1e-6), "forced fifth piece");
        }

        var q = GoldenTests.ToRequest(_starts[0]);
        var high = (ushort[])q.Rows.Clone();
        high[20] = 1;
        var dead = search.Evaluate(q with { Rows = high }, Options(1), none);
        Assert.True(dead.IsDeadEnd && dead.Mean.ToArray().All(x => x == 0), "cell above the ceiling");
        var full = new ushort[40];
        for (var y = 0; y < 20; y++) full[y] = (ushort)(0x3FF & ~(1 << (y % 2 == 0 ? 0 : 9)));
        dead = search.Evaluate(q with { Rows = full, HoldUsed = true }, Options(1), none);
        Assert.True(dead.IsDeadEnd && dead.Mean.ToArray().All(x => x == 0), "no placement = dead end");
        Assert.Throws<ArgumentException>(() => search.Evaluate(q with { Next = q.Next.Take(2).ToArray() }, Options(1), none), "two NEXT pieces");
        var bad = Enumerable.Range(1, 127).Except(Bags(_starts[0])).First();
        Assert.Throws<ArgumentException>(() => search.Evaluate(q with { RemainingBagHypotheses = [bad] }, Options(1), none), "inconsistent bag");
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => search.Evaluate(q, Options(1), cancelled.Token), "cancelled");
        var other = m.RulesId == ContinuationValueConstants.RulesIdTetrioCorrected ? ContinuationRulesTable.AsTrainedM5c2 : ContinuationRulesTable.TetrioCorrected;
        Assert.Throws<InvalidOperationException>(() => _ = new ContinuationQueueRootSearch(m, new ContinuationMoveGenerator(other)), "other kick table");
        Assert.True(ContinuationQueueModel.TableFor(search.RulesId) != other, "table follows the rules id");
    }

    public void LoadErrors()
    {
        var root = Path.Combine(Path.GetTempPath(), "queue-model-tests-" + Environment.ProcessId);
        try
        {
            var src = Path.Combine(_dir, "tiny-res");
            Assert.True(ContinuationQueueModel.IsQueueModel(src) && !ContinuationValueModel.Exists(src), "model type");
            Assert.True(ContinuationEvaluatorFactory.Load(src) is ContinuationQueueRootSearch { RulesId: ContinuationValueConstants.RulesIdTetrioCorrected }, "factory");
            void Refused(string what, string expected, Action<string> damage)
            {
                var dir = Path.Combine(root, what);
                Directory.CreateDirectory(dir);
                foreach (var f in Directory.GetFiles(src)) File.Copy(f, Path.Combine(dir, Path.GetFileName(f)));
                damage(dir);
                try { ContinuationQueueModel.Load(dir); }
                catch (InvalidDataException e) when (e.Message.Contains(expected, StringComparison.Ordinal)) { return; }
                throw new InvalidOperationException($"{what}: not refused with '{expected}'");
            }
            void Json(string dir, string a, string b)
            {
                var p = Path.Combine(dir, "model.json");
                var t = File.ReadAllText(p);
                Assert.True(t.Contains(a), a);
                File.WriteAllText(p, t.Replace(a, b));
            }
            Refused("one byte changed", "SHA-256", d =>
            {
                var p = Path.Combine(d, "out.bias.f32");
                var b = File.ReadAllBytes(p);
                b[0] ^= 1;
                File.WriteAllBytes(p, b);
            });
            Refused("file missing", "out.bias.f32", d => File.Delete(Path.Combine(d, "out.bias.f32")));
            Refused("short file", "do not match shape", d => File.WriteAllBytes(Path.Combine(d, "out.bias.f32"), new byte[8]));
            Refused("rules", "rulesId", d => Json(d, ContinuationValueConstants.RulesIdTetrioCorrected, "something-else"));
            Refused("encoding", "encoding", d => Json(d, "A155O200L1Q43", "A155O200L1Q44"));
            Refused("other layout", "input.weight", d => Json(d, "A155O200L1Q43", "A155O200Q43"));
            Refused("arch", "unused tensors", d => Json(d, "\"res\"", "\"mlp\""));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    public void Latency(ContinuationQueueModel m, int maxThreads, string? directory = null)
    {
        var search = new ContinuationQueueRootSearch(m);
        var precisions = m.HasInt8 ? new[] { ContinuationNetPrecision.Fp32, ContinuationNetPrecision.Int8 } : [ContinuationNetPrecision.Fp32];
        foreach (var precision in precisions) Run(search, Every(4), Options(1, 4, precision));
        foreach (var precision in precisions)
            foreach (var (t, depth, step) in new[] { (4, 0, 1), (4, 1, 1), (1, 1, 6), (4, 2, 12) })
            {
                if (t > maxThreads) continue;
                var ms = new List<double>();
                var o = Options(depth, 4, precision) with { Threads = t };
                Run(search, Every(step), o, ms);
                Print($"{precision} depth {depth}, {t} threads", ms);
            }
        var shown = directory is null ? search : ContinuationQueueRootSearch.Load(directory);
        var display = new List<double>();
        Run(shown, _starts, shown.DisplayFor(1) with { Threads = Math.Min(4, maxThreads) }, display);
        Print("DisplayFor(1)", display);
        var many = new List<double>();
        foreach (var s in _starts)
        {
            var r = shown.Evaluate(GoldenTests.ToRequest(s) with { RemainingBagHypotheses = Bags(s).Take(8).ToArray() },
                shown.DisplayFor(2) with { Threads = Math.Min(shown.DisplayFor(2).Threads, maxThreads) }, CancellationToken.None);
            many.Add(r.Elapsed.TotalMilliseconds);
        }
        Print($"DisplayFor(2), up to 8 bags, {Math.Min(shown.DisplayFor(2).Threads, maxThreads)} threads", many);
        var evals = _starts.Select(s => (double)search.Evaluate(GoldenTests.ToRequest(s), Options(1, 4), CancellationToken.None).NetEvaluations).Order().ToArray();
        Program.Info($"net evaluations, depth 1: median {evals[evals.Length / 2]}, max {evals[^1]}");

        static void Print(string what, List<double> ms)
        {
            ms.Sort();
            double Q(double q) => ms[(int)(q * (ms.Count - 1) + 0.5)];
            Program.Info($"latency {what}: median {Q(0.5):F1} / p95 {Q(0.95):F1} / p99 {Q(0.99):F1} / max {ms[^1]:F1} ms (n={ms.Count})");
        }
    }
}
