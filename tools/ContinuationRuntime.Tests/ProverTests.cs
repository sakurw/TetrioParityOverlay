using System.Diagnostics;
using System.Text.Json;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>
/// ContinuationProver. Fixtures/prover-brute.json: exact values of small positions by an independent brute force (by = "brute") or the Rust solver
/// (make_prover_fixture.py). truth: benchmarks/fixtures/exact-fullboard-truth-v3.json, values of the Rust solver for real boards.
/// </summary>
internal sealed class ProverTests(string fixtures, string? truthPath, string? orderNetPath)
{
    private sealed record Small(ushort[] Rows, int Hold, bool Used, int[] W, int Bag, double[] P, string By);
    private sealed record Truth(ProverState State, ContinuationRootRequest Request, double[] Lo, double[] Hi);

    private readonly ContinuationProverOrderNet? _net = orderNetPath is null ? null : ContinuationProverOrderNet.Load(orderNetPath);
    private readonly List<Small> _small = JsonSerializer.Deserialize<List<Small>>(File.ReadAllText(Path.Combine(fixtures, "prover-brute.json")),
        new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;

    private static ProverState State(ushort[] rows, int hold, bool used, int[] w, int bag) => new()
    {
        Board = ProverBoard.FromRows(rows), Hold = hold + (used ? 8 : 0), Bag = bag, Window = w.Select((p, i) => (uint)p << 4 * i).Aggregate((a, b) => a | b),
    };

    private static ContinuationRootRequest Request(ushort[] rows, int hold, bool used, int[] w, int bag)
    {
        var next = w[1..];
        var before = Enumerable.Range(1, 127).Single(g => ContinuationRootRequest.IsConsistent(g, next) && next.Aggregate(g, ContinuationQueueModel.BagAfter) == bag);
        return new ContinuationRootRequest([.. rows, .. new ushort[40 - rows.Length]], w[0], hold, used, next, [before]);
    }

    private List<Truth> ReadTruth()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(truthPath!));
        return doc.RootElement.GetProperty("states").EnumerateArray().Select(e =>
        {
            var rows = e.GetProperty("rows").EnumerateArray().Select(v => v.GetUInt16()).ToArray();
            var w = e.GetProperty("w").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            var (hold, bag) = (e.GetProperty("hold").GetInt32(), e.GetProperty("bag").GetInt32());
            return new Truth(State(rows, hold, false, w, bag), Request(rows, hold, false, w, bag),
                e.GetProperty("lo").EnumerateArray().Select(v => v.GetDouble()).ToArray(), e.GetProperty("hi").EnumerateArray().Select(v => v.GetDouble()).ToArray());
        }).ToList();
    }

    /// <summary>Real boards (small fixture and truth), and the same with random cells added or removed.</summary>
    private IEnumerable<ushort[]> Boards(int perBoard, Random rng)
    {
        var all = _small.Select(s => s.Rows).ToList();
        if (truthPath is not null)
            foreach (var t in ReadTruth())
            {
                var rows = new ushort[20];
                ProverBoard.ToRows(t.State.Board, rows);
                all.Add(rows);
            }
        foreach (var b in all)
            for (var k = 0; k < perBoard; k++)
            {
                var r = (ushort[])b.Clone();
                for (var i = 0; i < 3 * k; i++) r[rng.Next(18)] ^= (ushort)(1 << rng.Next(10));
                for (var y = 0; y < 20; y++) if (r[y] == 1023) r[y] = 1019;
                yield return r;
            }
    }

    public void MovesMatchTheGenerator()
    {
        var (reference, moves, to) = (new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected), new ProverMoves(), new ProverBoards());
        var (boards, children, spins) = (0, 0L, 0);
        var list = new List<ContinuationMove>();
        foreach (var rows in Boards(4, new Random(1)))
        {
            boards++;
            var full = new ushort[40];
            rows.CopyTo(full, 0);
            var b = ProverBoard.FromRows(rows);
            for (var p = 0; p < 7; p++)
            {
                list.Clear();
                reference.Generate(full, p, list);
                var expected = list.Select(m => m.After).ToHashSet();
                to.Count = 0;
                moves.Expand(ref b, p, to);
                var actual = to.Items.Take(to.Count).Select(x =>
                {
                    var r = new ushort[40];
                    ProverBoard.ToRows(x, r);
                    return ContinuationStateKey.Make(r, 0, 0);
                }).ToHashSet();
                Assert.True(actual.Count == to.Count && actual.SetEquals(expected), $"board {boards} piece {p}: {to.Count} children, expected {expected.Count}");
                children += to.Count;
                if (p != ProverMoves.T) continue;
                Assert.True(moves.HasSpin(ref b) == expected.Count > 0, "HasSpin");
                if (expected.Count > 0) spins++;
            }
        }
        Program.Info($"{boards} boards, {children} children, {spins} boards with a T-spin");
    }

    /// <summary>
    /// The certificate says "after any k non-T pieces a T-spin is there". Plays it out: random and repeated pieces, each parked at a place
    /// that the reference generator offers and that keeps room for the rest; then the reference generator has to find the T-spin.
    /// </summary>
    public void WaitCertificateHoldsWhenPlayedOut()
    {
        var rng = new Random(2);
        var (reference, moves) = (new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected), new ProverMoves());
        var list = new List<ContinuationMove>();
        var to = new ProverBoards();
        var (ready, certain, parked) = (0, new int[25], 0);
        int[] pieces = [0, 1, 2, 3, 4, 6];
        foreach (var rows in Boards(6, rng))
        {
            // also the boards one piece later, where most certificates are used
            var starts = new List<ProverBoard> { ProverBoard.FromRows(rows) };
            to.Count = 0;
            var root = starts[0];
            moves.Expand(ref root, pieces[rng.Next(6)], to);
            for (var i = 0; i < Math.Min(to.Count, 6); i++) starts.Add(to.Items[rng.Next(to.Count)]);
            for (var s = 0; s < starts.Count; s++)
            {
                var start = starts[s];
                if (!moves.HasSpin(ref start)) continue;
                ready++;
                var k = Math.Min(moves.Wait(ref start, ProverParking.MaxPieces), 24);
                if (k < 0) continue;
                certain[k]++;
                var (lo, hi) = moves.WaitColumns; // columns lo..hi - 1 are not used for parking
                for (var game = 0; game < 4; game++)
                {
                    var b = start;
                    var same = pieces[rng.Next(6)];
                    for (var left = k; ; left--)
                    {
                        var full = new ushort[40];
                        ProverBoard.ToRows(b, full);
                        list.Clear();
                        reference.Generate(full, ProverMoves.T, list);
                        Assert.True(list.Count > 0, $"no T-spin with {left} of {k} pieces left");
                        if (left == 0) break;
                        list.Clear();
                        reference.Generate(full, game < 2 ? pieces[rng.Next(6)] : game == 2 ? same : left % 2 == 0 ? 4 : 6, list);
                        ProverBoard? next = null;
                        foreach (var m in list.OrderBy(_ => rng.Next()))
                        {
                            var r = new ushort[40];
                            m.After.Rows(r);
                            var c = ProverBoard.FromRows(r);
                            var inside = true;
                            for (var x = lo; x < hi; x++) inside &= c[x] == b[x];
                            if (inside && ProverMoves.ParkingRoom(c, lo, hi) >= left - 1) { next = c; break; }
                        }
                        Assert.True(next is not null, $"no parking place with {left} of {k} pieces left");
                        b = next!.Value;
                        parked++;
                    }
                }
            }
        }
        Program.Info($"{ready} boards with a T-spin ready, certain for k pieces: {string.Join(" ", certain.Select((c, i) => (c, i)).Where(x => x.c > 0).Select(x => $"{x.i}:{x.c}"))}; {parked} pieces parked");
        Assert.True(certain.Skip(6).Sum() > 100, "too few certificates to test");
    }

    /// <summary>Brute force values: with the order net (all solved), without it, without prunings, and with 4 threads.</summary>
    public void MatchesBruteForce()
    {
        var (values, middle) = (0, 0);
        foreach (var (net, plain) in new[] { (_net, false), (null, false), (_net, true) })
        {
            var table = new ProverTable(64);
            var w = new ProverWorker(table, net, 0) { Plain = plain };
            foreach (var s in _small)
            {
                var state = State(s.Rows, s.Hold, s.Used, s.W, s.Bag);
                if (plain) table.Clear();
                for (var n = 1; n <= s.P.Length; n++)
                {
                    // without the prunings or the net only what is quick
                    var stop = new ProverStop(Stopwatch.GetTimestamp() + (long)((plain ? 0.02 : net is null ? 0.1 : 30) * Stopwatch.Frequency), CancellationToken.None);
                    var (lo, hi) = w.Solve(state, n, stop);
                    var p = s.P[n - 1];
                    Assert.True(lo <= p + 2e-6 && p <= hi + 2e-6, $"P_{n} = {p} outside [{lo}, {hi}] (plain {plain})");
                    Assert.True(plain || net is null || hi - lo <= 2e-6, $"P_{n} not solved: [{lo}, {hi}]");
                    if (hi - lo > 2e-6) break;
                    values++;
                    if (p is > 0 and < 1) middle++;
                }
            }
        }
        using var prover = new ContinuationProver(_net, 64);
        foreach (var s in _small)
        {
            var proof = prover.Prove(Request(s.Rows, s.Hold, s.Used, s.W, s.Bag), new ContinuationProofOptions(20_000, 4, s.P.Length), CancellationToken.None);
            for (var n = 0; n < s.P.Length; n++)
                Assert.True(proof.Bounds[n].Lo <= s.P[n] + 2e-6 && s.P[n] <= proof.Bounds[n].Hi + 2e-6 && proof.Bounds[n].IsExact, $"4 threads: P_{n + 1} = {s.P[n]}, {proof.Bounds[n]}");
        }
        Program.Info($"{_small.Count} positions ({_small.Count(s => s.By == "brute")} by brute force, {_small.Count(s => s.Used)} with hold used, {_small.Count(s => s.Hold == 7)} with empty hold): {values} values solved, {middle} strictly between 0 and 1");
    }

    /// <summary>Real boards against the Rust solver (its fixed version): the bounds never contradict each other.</summary>
    public void MatchesTheRustSolver()
    {
        using var prover = new ContinuationProver(_net);
        var (solved, both) = (new int[5], 0);
        var truth = ReadTruth();
        foreach (var t in truth)
        {
            var proof = prover.Prove(t.Request, new ContinuationProofOptions(60, 4), CancellationToken.None);
            for (var n = 0; n < 5; n++)
            {
                var b = proof.Bounds[n];
                Assert.True(b.Hi >= t.Lo[n] - 3e-6 && b.Lo <= t.Hi[n] + 3e-6, $"P_{n + 1}: {b}, Rust [{t.Lo[n]}, {t.Hi[n]}]");
                if (n > 0) Assert.True(b.Lo <= proof.Bounds[n - 1].Lo && b.Hi <= proof.Bounds[n - 1].Hi, "bounds not ordered in n");
                if (!b.IsExact) continue;
                solved[n]++;
                if (t.Hi[n] - t.Lo[n] <= 1e-4) both++;
            }
        }
        Program.Info($"{truth.Count} real boards, 60 ms: solved per P_n {string.Join(" ", solved)}; {both} values solved by both");
        Assert.True(both > 600, $"only {both} values compared");
    }

    /// <summary>Budget, cancellation, several bags, short NEXT, table reuse, pondering, clamping.</summary>
    public void ProverApi()
    {
        var truth = ReadTruth();
        using var prover = new ContinuationProver(_net, 64);
        prover.WarmUp();
        var late = 0.0;
        foreach (var t in truth.Take(100))
        {
            var sw = Stopwatch.StartNew();
            prover.Prove(t.Request, new ContinuationProofOptions(20, 4), CancellationToken.None);
            late = Math.Max(late, sw.Elapsed.TotalMilliseconds - 20);
        }
        Program.Info($"20 ms budget: at most {late:F1} ms late");
        var open = truth.First(t => !prover.Prove(t.Request, new ContinuationProofOptions(20, 4), CancellationToken.None).Complete);

        using (var done = new CancellationTokenSource())
        {
            done.Cancel();
            Assert.Throws<OperationCanceledException>(() => prover.Prove(open.Request, new ContinuationProofOptions(), done.Token), "cancelled before");
        }
        using (var soon = new CancellationTokenSource(30))
        {
            var sw = Stopwatch.StartNew();
            Assert.Throws<OperationCanceledException>(() => prover.Prove(open.Request, new ContinuationProofOptions(60_000, 4), soon.Token), "cancelled while running");
            Assert.True(sw.ElapsedMilliseconds < 2000, $"cancellation took {sw.ElapsedMilliseconds} ms");
        }
        Assert.Throws<ArgumentException>(() => prover.Prove(open.Request with { Next = [1, 2] }, new ContinuationProofOptions(), CancellationToken.None), "2 NEXT");
        Assert.Throws<ArgumentException>(() => prover.Prove(open.Request with { RemainingBagHypotheses = [] }, new ContinuationProofOptions(), CancellationToken.None), "no bag");
        var high = (ushort[])open.Request.Rows.Clone();
        high[20] = 1;
        Assert.True(prover.Prove(open.Request with { Rows = high }, new ContinuationProofOptions(), CancellationToken.None).Bounds.All(b => b.IsZero), "cell above row 19");

        // several bags = the mean of the single ones; a short NEXT list = the mean of its completions
        foreach (var s in _small.Where(s => s.P.Length == 5).Take(20))
        {
            var request = Request(s.Rows, s.Hold, s.Used, s.W, s.Bag);
            var bags = Enumerable.Range(1, 127).Where(g => ContinuationRootRequest.IsConsistent(g, request.Next)).Take(3).ToArray();
            var options = new ContinuationProofOptions(20_000, 2, 2);
            var single = bags.Select(g => prover.Prove(request with { RemainingBagHypotheses = [g] }, options, CancellationToken.None)).ToArray();
            var all = prover.Prove(request with { RemainingBagHypotheses = bags }, options, CancellationToken.None);
            for (var n = 0; n < 2; n++)
            {
                Assert.True(Math.Abs(all.Bounds[n].Lo - single.Average(p => p.Bounds[n].Lo)) < 1e-5 && Math.Abs(all.Bounds[n].Hi - single.Average(p => p.Bounds[n].Hi)) < 1e-5, "mean over bags");
                Assert.True(Math.Abs(all.Min[n].Lo - single.Min(p => p.Bounds[n].Lo)) < 1e-5 && Math.Abs(all.Max[n].Hi - single.Max(p => p.Bounds[n].Hi)) < 1e-5, "min / max over bags");
            }
            var four = request.Next.Take(4).ToArray();
            var rest = four.Aggregate(request.RemainingBagHypotheses[0], ContinuationQueueModel.BagAfter);
            var filled = Enumerable.Range(0, 7).Where(p => (rest >> p & 1) != 0).Select(p => prover.Prove(request with { Next = [.. four, p] }, options, CancellationToken.None)).ToArray();
            var shorter = prover.Prove(request with { Next = four }, options, CancellationToken.None);
            Assert.True(Math.Abs(shorter.Bounds[0].Lo - filled.Average(p => p.Bounds[0].Lo)) < 1e-5, "short NEXT");
        }

        // what is proven stays: a second call is at least as good, after pondering too
        foreach (var t in truth.Take(30))
        {
            var a = prover.Prove(t.Request, new ContinuationProofOptions(20, 4), CancellationToken.None);
            using (var stop = new CancellationTokenSource(40)) prover.Ponder(t.Request, 2, stop.Token);
            var b = prover.Prove(t.Request, new ContinuationProofOptions(20, 4), CancellationToken.None);
            for (var n = 0; n < 5; n++)
                Assert.True(b.Bounds[n].Lo <= a.Bounds[n].Hi + 3e-6 && a.Bounds[n].Lo <= b.Bounds[n].Hi + 3e-6, "contradiction between calls");
        }

        // clamping
        ContinuationBounds[] bounds = [new(0.5, 1), new(0.5, 0.75), new(0, 0.75), new(0, 0.2), new(0, 0)];
        var proof = new ContinuationProof(bounds, bounds, bounds, 0, TimeSpan.Zero);
        var rng = new Random(4);
        for (var i = 0; i < 10_000; i++)
        {
            var v = proof.Clamp(ContinuationProbabilities.FromSpan(Enumerable.Range(0, 5).Select(_ => (float)rng.NextDouble()).ToArray())).ToArray();
            for (var n = 0; n < 5; n++) Assert.True(v[n] >= bounds[n].Lo && v[n] <= (float)bounds[n].Hi && (n == 0 || v[n] <= v[n - 1]), $"clamp: {string.Join(" ", v)}");
        }
        Assert.True(proof.Clamp(new ContinuationProbabilities(0.9f, 0.6f, 0.3f, 0.1f, 0)) == new ContinuationProbabilities(0.9f, 0.6f, 0.3f, 0.1f, 0), "values inside the bounds changed");
    }

    /// <summary>The wrapper changes only values outside the bounds, and passes errors and cancellation on.</summary>
    public void CertifiedEvaluator()
    {
        using var prover = new ContinuationProver(_net, 64);
        var fake = new Fake();
        using var e = new ContinuationCertifiedEvaluator(fake, prover, new ContinuationCertifiedOptions { Proof = new ContinuationProofOptions(30, 2), PonderThreads = 1 });
        var changed = 0;
        foreach (var t in ReadTruth().Take(60))
        {
            var r = e.Evaluate(t.Request, new ContinuationSearchOptions(), CancellationToken.None);
            var (v, b) = (r.Mean.ToArray(), e.LastProof!.Bounds);
            for (var n = 0; n < 5; n++) Assert.True(v[n] >= (float)b[n].Lo && v[n] <= (float)b[n].Hi && (n == 0 || v[n] <= v[n - 1]), "outside the bounds");
            Assert.True(r.ModelId == "fake" && r.NetEvaluations == 7, "other fields");
            if (r.Mean != Fake.Value) changed++;
        }
        Assert.True(changed > 0, "nothing was clamped");
        fake.Fail = true;
        Assert.Throws<InvalidOperationException>(() => e.Evaluate(ReadTruth()[0].Request, new ContinuationSearchOptions(), CancellationToken.None), "error of the inner evaluator");
        fake.Fail = false;
        using var done = new CancellationTokenSource();
        done.Cancel();
        Assert.Throws<OperationCanceledException>(() => e.Evaluate(ReadTruth()[0].Request, new ContinuationSearchOptions(), done.Token), "cancelled");
        e.StopPondering();
    }

    private sealed class Fake : IContinuationRootEvaluator
    {
        public static readonly ContinuationProbabilities Value = new(0.9f, 0.8f, 0.7f, 0.6f, 0.5f);
        public bool Fail;
        public string ModelId => "fake";
        public string RulesId => ContinuationProver.RulesId;
        public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, CancellationToken cancellationToken)
        {
            if (Fail) throw new InvalidOperationException("inner");
            return new ContinuationRootResult(Value, Value, Value, 1, 0, 1, ContinuationNetPrecision.Fp32, false, 7, 0, 0, TimeSpan.Zero, ModelId, RulesId);
        }
    }
}
