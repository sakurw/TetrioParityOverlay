using System.Runtime.InteropServices;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>The net of the other T-spin quantities (ContinuationMetrics). Reference values: benchmarks/queue_metrics_reference.py.</summary>
internal static class MetricTests
{
    private static double[] All(ContinuationMetrics m) => [.. m.Spins, .. m.Attack, .. m.Kinds, .. m.Within, .. m.Big, m.NextT ?? double.NaN];

    /// <summary>prefix-states.bin: raw and decoded outputs of 500 positions.</summary>
    public static void OutputsMatchPython(ContinuationQueueModel net, string prefix)
    {
        const int size = 47 + 2 * 4 * ContinuationMetrics.Count;
        var data = File.ReadAllBytes(prefix + "-states.bin");
        var states = new List<(ushort[], int, int, int[])>();
        var expected = new List<float>();
        for (var o = 0; o < data.Length; o += size)
        {
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(data, o + 2 * y);
            states.Add((rows, data[o + 40], data[o + 41], Enumerable.Range(42, 5).Select(k => (int)data[o + k]).ToArray()));
            expected.AddRange(MemoryMarshal.Cast<byte, float>(data.AsSpan(o + 47, 8 * ContinuationMetrics.Count)).ToArray());
        }
        var raw = new ContinuationQueueRootSearch(net) { NetMonotone = ContinuationMonotone.None }.AfterstateValues(states, 0, new ContinuationSearchOptions(Precision: ContinuationNetPrecision.Fp32));
        var (maxRaw, maxValue) = (0.0, 0.0);
        for (var i = 0; i < states.Count; i++)
        {
            var z = raw.AsSpan(i * ContinuationMetrics.Count, ContinuationMetrics.Count);
            var v = ContinuationMetrics.Decode(z);
            for (var k = 0; k < v.Length; k++)
            {
                maxRaw = Math.Max(maxRaw, Math.Abs(z[k] - expected[2 * i * v.Length + k]) / Math.Max(1, Math.Abs(z[k]))); // relative: raw outputs reach +-20
                var attack = k is >= 10 and < 20 ? 6 * (k - 9) : 1;
                maxValue = Math.Max(maxValue, Math.Abs(v[k] - expected[(2 * i + 1) * v.Length + k]) / attack);
            }
        }
        Program.Info($"{states.Count} positions: max|diff| raw {maxRaw:E1}, decoded {maxValue:E1}");
        Assert.True(states.Count == 500 && maxRaw <= 1e-5 && maxValue <= 3e-6, "outputs differ");
    }

    /// <summary>prefix-roots.f32: values of the move that a beam of 8 over 3 NEXT pieces chooses for P_5.</summary>
    public static void RootsMatchPython(ContinuationQueueModel p, ContinuationQueueModel net, string starts, string prefix)
    {
        var expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(prefix + "-roots.f32")).ToArray();
        var search = new ContinuationQueueRootSearch(p) { NetMonotone = ContinuationMonotone.None, Metrics = net };
        var options = new ContinuationSearchOptions(Beam: 8, Depth: 3, Threads: 4, Precision: ContinuationNetPrecision.Fp32, Method: ContinuationQueueMethod.Beam);
        var (at, other, max, spins) = (0, 0, 0.0, 0);
        foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 14 == 0))
        {
            var result = search.Evaluate(GoldenTests.ToRequest(s), options, CancellationToken.None);
            var m = result.Metrics!;
            var worst = All(m).Select((x, k) => Math.Abs(x - expected[at + k]) / (k is >= 10 and < 20 ? 6 * (k - 9) : 1)).Max();
            if (worst > 1e-5) 
            {
                // another move only where the best moves differ by less than the rounding of the two programs
                Assert.True(result.Mean.P5 > 0.9999f, $"start {at / ContinuationMetrics.Count}: {worst:E1} although P_5 is {result.Mean.P5}");
                other++;
            }
            else max = Math.Max(max, worst);
            if (m.SpinsNow) spins++;
            at += ContinuationMetrics.Count;
        }
        Program.Info($"{at / ContinuationMetrics.Count} starts, {spins} with a T-spin now: max|diff|={max:E1}, other move chosen: {other}");
        Assert.True(at == expected.Length && other <= at / ContinuationMetrics.Count / 10, "roots differ");
    }

    /// <summary>What holds for every net, on roots of all kinds; several bags and hidden pieces are plain means.</summary>
    public static void Relations(ContinuationQueueModel p, ContinuationQueueModel net, string starts)
    {
        var search = new ContinuationQueueRootSearch(p) { Metrics = net };
        var options = new ContinuationSearchOptions(Beam: 4, Depth: 3, Threads: 4, Precision: ContinuationNetPrecision.Fp32, Method: ContinuationQueueMethod.Beam);
        ContinuationMetrics Run(ContinuationRootRequest r) => search.Evaluate(r, options, CancellationToken.None).Metrics!;
        foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 20 == 0))
        {
            var r = GoldenTests.ToRequest(s);
            var m = Run(r);
            Ordered(m);
            // the P_n themselves do not notice the second net
            Assert.True(new ContinuationQueueRootSearch(p).Evaluate(r, options, CancellationToken.None).Mean == search.Evaluate(r, options, CancellationToken.None).Mean, "P_n changed");
            var bags = Enumerable.Range(1, 127).Where(b => ContinuationRootRequest.IsConsistent(b, r.Next)).Take(3).ToArray();
            var many = All(Run(r with { RemainingBagHypotheses = bags }));
            var single = bags.Select(b => All(Run(r with { RemainingBagHypotheses = [b] }))).ToArray();
            var perBag = Run(r with { RemainingBagHypotheses = bags }).PerBag;
            Assert.True(m.PerBag.Count == 0 && (bags.Length == 1 ? perBag.Count == 0 : perBag.Count == bags.Length && perBag.Select((v, i) => All(v).Zip(single[i]).All(d => double.IsNaN(d.First) || Math.Abs(d.First - d.Second) < 1e-6)).All(ok => ok)), "values per bag");
            for (var k = 0; k < many.Length; k++) Assert.True(k is >= 24 and < 38 || Math.Abs(many[k] - single.Average(v => v[k])) < 1e-6, $"bags, value {k}");
            Ordered(Run(r with { Next = r.Next.Take(3).ToArray() }));
            var used = Run(r with { HoldUsed = true });
            Assert.True(used.NextT is null == (r.Current == ContinuationValueConstants.TIndex || r.Hold == ContinuationValueConstants.TIndex), "next T after HOLD");
        }

        // dead end: everything is 0
        var tall = new ushort[40];
        for (var y = 0; y < 20; y++) tall[y] = (ushort)(0x3FF & ~(1 << (y % 2 == 0 ? 0 : 9)));
        var dead = Run(new ContinuationRootRequest(tall, 0, 1, true, [2, 3, 4, 6, 5], [0b1111100]));
        Assert.True(All(dead).All(v => v == 0), "dead end");

        // a move that is a T-spin, by hand
        var v0 = Enumerable.Range(1, ContinuationMetrics.Count).Select(k => k / 100.0).ToArray();
        var triple = ContinuationMetrics.From(ContinuationMetrics.AfterMove(v0, 4, false, true), true);
        Assert.True(triple is { SpinsNow: true, NextT: 1 } && triple.Spins[0] == 1 && triple.Spins[1] == v0[0] && triple.Attack[0] == 6 && triple.Attack[9] == 6 + v0[18]
            && triple.Kinds.SequenceEqual([0, 0, 0, 1]) && triple.Big.SequenceEqual([1, v0[38]]), "triple");
        var mini = ContinuationMetrics.From(ContinuationMetrics.AfterMove(v0, 1, true, false), true);
        Assert.True(mini.Attack[0] == 1 && mini.Big.SequenceEqual(v0[38..40]) && mini.NextT == v0[40], "mini double");
        var plain = ContinuationMetrics.From(ContinuationMetrics.AfterMove(v0, 0, false, true), true);
        Assert.True(plain.Within[0] == 0 && plain.Within[13] == v0[36] && plain.NextT == 0, "no spin");

        // the values of the best play also bound this play, and the values agree with each other
        var clamped = triple.Fit(new(0.5f, 0.2f, 0, 0, 0));
        Assert.True(clamped.Spins[0] == 0.5 && clamped.Spins[1] <= 0.2f && clamped.Spins.Skip(2).All(v => v == 0) && clamped.Kinds[3] == 0.5 && clamped.Within.All(v => v == 0.5) && clamped.Big[1] <= 0.2f, "clamp");
        Assert.True(All(triple.Fit(default)).All(v => v == 0), "P_1 = 0");
        Assert.True(All(triple.Fit(new(1, 1, 1, 1, 1))).Take(10).SequenceEqual(triple.Spins), "no clamp");
        // P_2 = 0 and a mini now: no full T-spin and no attack can follow
        var last = ContinuationMetrics.From(ContinuationMetrics.AfterMove(v0, 1, false, true), true).Fit(new(1, 0, 0, 0, 0));
        Assert.True(last.SpinsNow && last.ExpectedSpins == 1 && last.Big.All(v => v == 0) && last.ExpectedAttack <= 1 && last.NextT == 1, "last T-spin");
        // the next T-spin is a double or triple: Big[0] is at least that; a T drawn on turn 3 is spun then only with a T-spin within 3
        var odd = (plain with { Spins = Enumerable.Repeat(0.9, 10).ToArray(), Kinds = [0.1, 0.1, 0.5, 0.2], Big = [0.3, 0.2], NextT = 0.8, VisibleT = 3 }).Fit(new(1, 1, 1, 1, 1));
        Assert.True(Math.Abs(odd.Big[0] - 0.7) < 1e-12 && odd.NextT == odd.Within[2], "agreement");
        var random = new Random(3);
        for (var i = 0; i < 2000; i++)
        {
            var z = Enumerable.Range(0, ContinuationMetrics.Count).Select(_ => (float)(random.NextDouble() * 16 - 8)).ToArray();
            var x = ContinuationMetrics.From(ContinuationMetrics.AfterMove(ContinuationMetrics.Decode(z), random.Next(5), random.Next(2) == 0, random.Next(2) == 0), true) with { VisibleT = random.Next(7) };
            var best = Enumerable.Range(0, 5).Select(_ => random.Next(4) == 0 ? random.Next(2) : random.NextSingle()).OrderDescending().ToArray();
            Agrees(x.Fit(ContinuationProbabilities.FromSpan(best)), ContinuationProbabilities.FromSpan(best));
        }        // T seen at the third piece at the earliest; after 6 pieces a bag of {T, I}
        var late = triple.ClampByArrival([0, 1, 5, 2, 3, 4], false, [0b0100001]);
        Assert.True(late.Within[0] == 0 && late.Within[1] == 0 && late.Within[2] == 1, "arrival, visible");
        late = triple.ClampByArrival([0, 1, 2, 3, 4, 6], false, [0b0100001]);
        Assert.True(late.Within[5] == 0 && late.Within[6] == 0.5 && late.Within[7] == 1, "arrival, hidden");
        Assert.True(triple.ClampByArrival([0, 1, 2, 3, 4, 6], true, [1]).Within[0] == 1, "arrival, T held");

        static void Agrees(ContinuationMetrics m, ContinuationProbabilities p)
        {
            Ordered(m);
            const double e = 1e-9;
            for (var n = 0; n < 10; n++) Assert.True(m.Spins[n] <= p[Math.Min(n + 1, 5)] + e, "S_n <= P_n");
            var full = m.Kinds[2] + m.Kinds[3];
            Assert.True(m.Big[0] >= full - e && m.Big[0] <= full + m.Spins[1] + e && m.Big[1] <= m.Spins[1] + e, "Q and K");
            Assert.True(m.ExpectedAttack <= 6 * m.ExpectedSpins + e && m.Attack.All(a => a >= 0), "attack");
            Assert.True(m.NextT <= (m.VisibleT > 0 ? m.Within[m.VisibleT - 1] : m.Spins[0]) + e, "next T");
        }

        static void Ordered(ContinuationMetrics m)
        {
            for (var n = 1; n < 10; n++) Assert.True(m.Spins[n] <= m.Spins[n - 1] + 1e-12, "S");
            for (var k = 1; k < 14; k++) Assert.True(m.Within[k] >= m.Within[k - 1] - 1e-12, "F");
            Assert.True(m.Within[13] <= m.Spins[0] + 1e-9 && m.Big[1] <= m.Big[0] + 1e-12 && m.Big[0] <= m.Spins[0] + 1e-9, "F, Q <= S_1");
            Assert.True(Math.Abs(m.Kinds.Sum() - m.Spins[0]) < 1e-9, "K sums to S_1");
        }
    }
}
