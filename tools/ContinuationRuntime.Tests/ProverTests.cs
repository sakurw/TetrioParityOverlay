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
    /// The certificate says "whatever comes before the T, a T-spin is there" (or two, one after the other). Plays it out on boards where it
    /// is claimed: the pieces come from the bag in random order, half of the time with the T last; every piece is parked at a place that the
    /// reference generator offers and for which the claim still holds; when a T comes the reference generator has to find the T-spin.
    /// </summary>
    public void WaitCertificateHoldsWhenPlayedOut()
    {
        const int T = ProverMoves.T;
        var rng = new Random(2);
        var (reference, moves) = (new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected), new ProverMoves());
        var list = new List<ContinuationMove>();
        var to = new ProverBoards();
        var (ready, games, parked, spun) = (0, new int[3], 0, 0);
        int[] pieces = [0, 1, 2, 3, 4, 6];
        foreach (var rows in Boards(8, rng))
        {
            // also the boards one piece later, where most certificates are used
            var starts = new List<ProverBoard> { ProverBoard.FromRows(rows) };
            to.Count = 0;
            var root = starts[0];
            moves.Expand(ref root, pieces[rng.Next(6)], to);
            for (var i = 0; i < Math.Min(to.Count, 12); i++) starts.Add(to.Items[rng.Next(to.Count)]);
            for (var s = 0; s < starts.Count; s++)
            {
                var start = starts[s];
                if (!moves.HasSpin(ref start)) continue;
                ready++;
                foreach (var spins in new[] { 1, 2 })
                    for (var trial = 0; trial < (spins == 1 ? 2 : 12); trial++)
                    {
                        var (bag, length, rest) = (rng.Next(1, 128), rng.Next(6), 0u);
                        for (var i = 0; i < length; i++) rest |= (uint)pieces[rng.Next(6)] << 4 * i;
                        var hold = rng.Next(3) == 0 ? 7 : pieces[rng.Next(6)];
                        if (hold < 7 && rng.Next(4) == 0) hold += 8;
                        // half of the claims for one T-spin only cover a T that comes after at most `limit` pieces of the bag
                        var limit = spins == 1 && trial == 1 ? rng.Next(7) : ProverParkingGame.NoLimit;
                        if (!moves.Wait(ref start, hold, rest, length, bag, spins, limit)) continue;
                        games[limit < ProverParkingGame.NoLimit ? 0 : spins]++;
                        Play(start, moves.WaitFree, hold, rest, length, bag, spins, rng.Next(2) == 0, limit);
                    }
            }
        }
        Program.Info($"{ready} boards with a T-spin ready; claims played out: {games[1]} for one T-spin, {games[0]} for one when the T comes early enough, {games[2]} for two; {parked} pieces parked, {spun} T-spins");
        Assert.True(games[1] > 1000 && games[0] > 1000 && games[2] > 500, "too few certificates to test");

        void Play(ProverBoard b, int free, int hold, uint rest, int length, int bag, int spins, bool late, int limit)
        {
            while (spins > 0)
            {
                int piece;
                if (length > 0) (piece, rest, length) = ((int)(rest & 7), rest >> 4, length - 1);
                else
                {
                    var set = Enumerable.Range(0, 7).Where(p => (bag >> p & 1) != 0 && (p != T || !late || bag == 1 << T)).ToArray();
                    piece = set[rng.Next(set.Length)];
                    bag = ContinuationQueueModel.BagAfter(bag, piece);
                    if (piece != T && limit < ProverParkingGame.NoLimit && --limit < 0) return; // too late: nothing was claimed
                }
                var next = new List<(ProverBoard Board, int Hold)>();
                var after = hold > 7 ? hold - 8 : hold;
                foreach (var c in Children(b, piece)) next.Add((c, after));
                if (piece == T)
                {
                    Assert.True(next.Count > 0, "no T-spin when the T came");
                    spun++;
                    if (--spins == 0) return;
                }
                else
                {
                    if (hold < 7 && hold != piece) foreach (var c in Children(b, hold)) next.Add((c, piece));
                    if (hold == 7) next.Add((b, piece + 8));
                }
                var found = false;
                foreach (var (board, keep) in next.OrderBy(_ => rng.Next()))
                {
                    var c = board;
                    if (!moves.StillWaits(ref c, free, keep, rest, length, bag, spins, limit)) continue;
                    (b, hold, found) = (c, keep, true);
                    break;
                }
                Assert.True(found, $"no way to go on after piece {piece}, {spins} T-spins to do, bag {bag}");
                parked++;
            }
        }

        List<ProverBoard> Children(ProverBoard b, int piece)
        {
            var full = new ushort[40];
            ProverBoard.ToRows(b, full);
            list.Clear();
            reference.Generate(full, piece, list);
            return list.Select(m =>
            {
                var r = new ushort[40];
                m.After.Rows(r);
                return ProverBoard.FromRows(r);
            }).ToList();
        }
    }

    /// <summary>Brute force values: with the order net (all solved), without it, without prunings, and with 4 threads.</summary>
    public void MatchesBruteForce()
    {
        var (values, middle) = (0, 0);
        foreach (var (net, plain, id) in new[] { (_net, false, 0), (_net, false, 1), (_net, false, 3), (null, false, 0), (_net, true, 0) }) // id: way of proving
        {
            var table = new ProverTable(64);
            var w = new ProverWorker(table, net, id) { Plain = plain };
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

    /// <summary>The bounds from the arrival of the T pieces alone, against the exact values, and inside the bounds of the Rust solver.</summary>
    public void TimingBoundsHold()
    {
        var table = new ProverTable(64);
        var w = new ProverWorker(table, _net, 3);
        var (below, above, tight, count) = (0, 0, 0, 0);
        void Check(ProverState s, int n, double lo, double hi)
        {
            var (early, late) = w.Timing(s, n, new ProverStop(Stopwatch.GetTimestamp() + 5 * Stopwatch.Frequency, CancellationToken.None));
            Assert.True(late >= lo - 2e-6 && early <= hi + 2e-6 && early <= late, $"P_{n}: timing [{early}, {late}], value in [{lo}, {hi}]");
            count++;
            if (late < 1) below++;
            if (early > 0) above++;
            if (late < 1 && hi - lo < 1e-4 && late - hi < 1e-4) tight++;
        }
        foreach (var s in _small)
            for (var n = 1; n <= s.P.Length; n++) Check(State(s.Rows, s.Hold, s.Used, s.W, s.Bag), n, s.P[n - 1], s.P[n - 1]);
        foreach (var t in ReadTruth())
            for (var n = 1; n <= 3; n++) Check(t.State, n, t.Lo[n - 1], t.Hi[n - 1]);
        Program.Info($"{count} values: upper bound below 1 for {below} (equal to the exact value for {tight}), lower bound above 0 for {above}");
        Assert.True(below > 100 && above > 100, "too few bounds to test");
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

    private sealed record HoldCase(string Kind, int Left, ushort[] Rows, int Hold, int[] W, int Bag, double[] Lo, double[] Hi, int Brute);

    /// <summary>
    /// Positions right after HOLD (make_after_hold_fixture.py): a piece out of hold is current, or the first piece was stored and hold is
    /// locked, with 1..7 pieces left in the bag. The current piece is then not the one that the bag gave before NEXT 1, so nothing may be
    /// concluded from it about the bag. Values: brute force and the Rust solver. Also: every way of proving, timing bounds, all bag
    /// remainders that fit the NEXT pieces at once, and proven ones played to the end.
    /// </summary>
    public void AfterHold()
    {
        var cases = JsonSerializer.Deserialize<List<HoldCase>>(File.ReadAllText(Path.Combine(fixtures, "prover-after-hold.json")), new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        using var prover = new ContinuationProver(_net);
        prover.WarmUp();
        var table = new ProverTable(64);
        var workers = new[] { 0, 1, 3 }.Select(id => new ProverWorker(table, _net, id)).ToArray();
        var count = cases.GroupBy(c => (c.Kind, c.Left)).ToDictionary(g => g.Key, _ => (States: 0, Both: 0, Ones: 0));
        var (several, won, open, decisions) = (0, 0, 0, 0);
        var rng = new Random(12);
        var reference = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
        foreach (var c in cases)
        {
            var (state, request) = (State(c.Rows, c.Hold, true, c.W, c.Bag), Request(c.Rows, c.Hold, true, c.W, c.Bag));
            Assert.True(int.PopCount(request.RemainingBagHypotheses[0]) == c.Left, "pieces left in the bag");
            void Within(double lo, double hi, int n, string what) => Assert.True(lo <= c.Hi[n] + 3e-6 && c.Lo[n] <= hi + 3e-6,
                $"{c.Kind}, {c.Left} left, P_{n + 1}, {what}: [{lo}, {hi}], reference [{c.Lo[n]}, {c.Hi[n]}] (brute force: {c.Brute > n})");
            var proof = prover.Prove(request, new ContinuationProofOptions(30, 4, 3), CancellationToken.None);
            var (states, both, ones) = count[(c.Kind, c.Left)];
            for (var n = 0; n < 3; n++)
            {
                Within(proof.Bounds[n].Lo, proof.Bounds[n].Hi, n, "prover");
                if (proof.Bounds[n].IsExact && c.Hi[n] - c.Lo[n] <= 1e-4) both++;
                var (early, late) = workers[2].Timing(state, n + 1, new ProverStop(Stopwatch.GetTimestamp() + Stopwatch.Frequency / 50, CancellationToken.None));
                Within(early, late, n, "timing");
                foreach (var w in workers)
                {
                    var (lo, hi) = w.Solve(state, n + 1, new ProverStop(Stopwatch.GetTimestamp() + Stopwatch.Frequency / 200, CancellationToken.None));
                    Within(lo, hi, n, "one thread");
                }
            }

            // as after joining a game: the NEXT pieces leave several remainders open
            var bags = Enumerable.Range(1, 127).Where(g => ContinuationRootRequest.IsConsistent(g, request.Next)).ToArray();
            if (bags.Length is > 1 and <= 8 && several < 150)
            {
                several++;
                var all = prover.Prove(request with { RemainingBagHypotheses = bags }, new ContinuationProofOptions(60, 4, 2), CancellationToken.None);
                var single = bags.Select(g => prover.Prove(request with { RemainingBagHypotheses = [g] }, new ContinuationProofOptions(30, 4, 2), CancellationToken.None)).ToArray();
                for (var n = 0; n < 2; n++)
                {
                    Within(all.Min[n].Lo, all.Max[n].Hi, n, "all remainders, smallest to largest");
                    Assert.True(all.Bounds[n].Lo <= single.Average(p => p.Bounds[n].Hi) + 1e-6 && single.Average(p => p.Bounds[n].Lo) <= all.Bounds[n].Hi + 1e-6, "mean over the remainders");
                    if (all.IsCertified(n + 1)) Assert.True(Math.Abs(all.Bounds[n].Lo - c.Lo[n]) < 2e-4 || c.Hi[n] - c.Lo[n] > 1e-4, "certified for all remainders, but another value");
                }
            }
            for (var n = 1; n <= 3; n++)
            {
                if (!proof.Bounds[n - 1].IsOne) continue;
                ones++;
                if (n < 3 && proof.Bounds[n].IsOne) continue; // the largest n covers the others
                if (PlayOut(state, n, workers[0], reference, rng, ref decisions)) won++; else open++;
            }
            count[(c.Kind, c.Left)] = (states + 1, both, ones);
        }
        foreach (var g in count.GroupBy(x => x.Key.Kind))
            Program.Info($"{g.Key}: {g.Sum(x => x.Value.States)} states, 1..7 left: exact in both {string.Join(" ", g.OrderBy(x => x.Key.Left).Select(x => x.Value.Both))}; proven ones {string.Join(" ", g.OrderBy(x => x.Key.Left).Select(x => x.Value.Ones))}");
        Program.Info($"{cases.Count(c => c.Brute > 0)} states with brute force values; {several} with several bag remainders; played: {won} won, {open} not finished, {decisions} decisions");
        Assert.True(count.Values.All(x => x.Both > 20) && several > 50 && open * 10 < won, "too little compared");
    }

    /// <summary>
    /// "P_n = 1" as shown after 60 ms, played: random pieces, in every position a placement that is proven to keep the value at 1, and only
    /// boards that the reference generator offers. A wrong proof ends in a position where the opposite can be proven, or in a lost game.
    /// </summary>
    public void ProvenOnesAreWonWhenPlayed()
    {
        var reference = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
        var rng = new Random(9);
        using var prover = new ContinuationProver(_net);
        var worker = new ProverWorker(new ProverTable(256), _net, 0);
        var (won, open, decisions) = (new int[6], new int[6], 0);
        var low = Boards(3, rng).Where(r => r.AsSpan(12).IndexOfAnyExcept((ushort)0) < 0).Take(150).Select(rows =>
        {
            // low boards with random pieces
            var bag = rng.Next(1, 128);
            var w = new int[6];
            for (var i = 0; i < 6; i++)
            {
                var set = Enumerable.Range(0, 7).Where(p => (bag >> p & 1) != 0).ToArray();
                w[i] = set[rng.Next(set.Length)];
                bag = ContinuationQueueModel.BagAfter(bag, w[i]);
            }
            var hold = rng.Next(8);
            return (State: State(rows, hold, false, w, bag), Request: Request(rows, hold, false, w, bag));
        });
        foreach (var (state, request) in ReadTruth().Take(250).Select(t => (t.State, t.Request)).Concat(low))
        {
            var proof = prover.Prove(request, new ContinuationProofOptions(60, 4, 3), CancellationToken.None);
            for (var n = 1; n <= 5; n++)
            {
                if (!proof.Bounds[n - 1].IsOne) continue;
                if (PlayOut(state, n, worker, reference, rng, ref decisions)) won[n]++; else open[n]++;
            }
        }
        Program.Info($"games won for P_1..P_5 = 1: {string.Join(" ", won[1..])}; not finished (no proven placement within 0.5 s): {string.Join(" ", open[1..])}; {decisions} decisions");
        Assert.True(won.Sum() > 500 && open.Sum() * 10 < won.Sum(), "too many games not finished");
    }

    /// <summary>One game from a position with "P_n = 1": true = n T-spins made, false = no proven placement found in time.</summary>
    private static bool PlayOut(ProverState state, int n, ProverWorker worker, ContinuationMoveGenerator reference, Random rng, ref int decisions)
    {
        var (s, left) = (state, n);
        while (left > 0)
        {
            decisions++;
            var move = worker.ProvenMove(s, left, new ProverStop(Stopwatch.GetTimestamp() + Stopwatch.Frequency / 2, CancellationToken.None));
            if (move is null)
            {
                var (_, hi) = worker.Solve(s, left, new ProverStop(Stopwatch.GetTimestamp() + Stopwatch.Frequency / 2, CancellationToken.None));
                Assert.True(hi >= 1, $"P_{n} = 1 was shown, but a position after proven moves has P_{left} <= {hi}");
                break;
            }
            var (board, hold, rest) = move.Value;
            CheckMove(s, board, hold, left - rest);
            var set = Enumerable.Range(0, 7).Where(p => (s.Bag >> p & 1) != 0).ToArray();
            var next = set[rng.Next(set.Length)];
            s = new ProverState { Board = board, Hold = hold, Window = s.Window >> 4 | (uint)next << 20, Bag = ContinuationQueueModel.BagAfter(s.Bag, next) };
            left = rest;
        }
        return left == 0;

        // with one T-spin left the board may be the representative of all boards with the same value
        void CheckMove(in ProverState s, in ProverBoard board, int hold, int spins)
        {
            var current = (int)(s.Window & 7);
            var piece = hold == current + 8 && s.Hold == 7 ? -1 : hold == (s.Hold & 7) && !(s.Hold < 7 && hold == current && s.Hold != current) ? current : s.Hold;
            if (piece < 0) { Assert.True(ProverBoard.Same(board, s.Board), "storing a piece changed the board"); return; }
            Assert.True((piece == ProverMoves.T ? 1 : 0) == spins, "T-spin count");
            var rows = new ushort[40];
            ProverBoard.ToRows(s.Board, rows);
            var list = new List<ContinuationMove>();
            reference.Generate(rows, piece, list);
            var found = false;
            foreach (var m in list)
            {
                m.After.Rows(rows);
                var after = ProverBoard.FromRows(rows);
                found |= ProverBoard.Same(after, board);
                ProverBounds.Room(ref after, canonical: true);
                found |= ProverBoard.Same(after, board);
            }
            Assert.True(found, $"piece {piece}: a board that no placement gives");
        }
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

        // 3 and 4 NEXT pieces with a proven 1: the weights of the completions do not add up to exactly 1
        var ones = 0;
        foreach (var t in truth.Where(t => t.Lo[0] >= 1).Take(60))
            foreach (var known in new[] { 3, 4 })
            {
                var p = prover.Prove(t.Request with { Next = [.. t.Request.Next.Take(known)] }, new ContinuationProofOptions(100, 4, 1), CancellationToken.None);
                Assert.True(p.Bounds.Concat(p.Min).Concat(p.Max).All(b => b.Lo <= b.Hi && b.Hi <= 1), "Lo > Hi");
                p.Clamp(new ContinuationProbabilities(0.9f, 0.8f, 0.7f, 0.6f, 0.5f));
                if (p.Bounds[0].IsOne) ones++;
            }
        Assert.True(ones > 20, $"only {ones} proven ones with a short NEXT list");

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

    /// <summary>
    /// One table through many positions, as in a long session (small table: entries are replaced all the time; every fifth call is
    /// cancelled in the middle), against a new prover per position. The variants share the board and differ in bag, hold, hold used and pieces.
    /// </summary>
    public void OneTableForManyPositions()
    {
        var rng = new Random(6);
        using var shared = new ContinuationProver(_net, 1);
        var (positions, both, cancelled) = (0, 0, 0);
        foreach (var rows in Boards(2, rng).OrderBy(_ => rng.Next()).Take(50))
            for (var variant = 0; variant < 3; variant++)
            {
                var (bag, w) = (rng.Next(1, 128), new int[6]);
                for (var i = 0; i < 6; i++)
                {
                    do w[i] = rng.Next(7); while ((bag >> w[i] & 1) == 0);
                    bag = ContinuationQueueModel.BagAfter(bag, w[i]);
                }
                var hypotheses = Enumerable.Range(1, 127).Where(g => ContinuationRootRequest.IsConsistent(g, w[1..])).ToArray();
                var request = new ContinuationRootRequest([.. rows, .. new ushort[40 - rows.Length]], w[0], rng.Next(8), rng.Next(3) == 0, w[1..], [hypotheses[rng.Next(hypotheses.Length)]]);
                if (rng.Next(5) == 0)
                {
                    using var soon = new CancellationTokenSource(rng.Next(1, 15));
                    try { shared.Prove(request, new ContinuationProofOptions(200, 2), soon.Token); } catch (OperationCanceledException) { cancelled++; }
                }
                var a = shared.Prove(request, new ContinuationProofOptions(30, 2), CancellationToken.None);
                using var fresh = new ContinuationProver(_net, 16);
                var b = fresh.Prove(request, new ContinuationProofOptions(30, 2), CancellationToken.None);
                positions++;
                for (var n = 0; n < 5; n++)
                {
                    Assert.True(a.Bounds[n].Lo <= b.Bounds[n].Hi + 3e-6 && b.Bounds[n].Lo <= a.Bounds[n].Hi + 3e-6, $"P_{n + 1}: {a.Bounds[n]} with the old table, {b.Bounds[n]} with a new one");
                    if (a.Bounds[n].IsExact && b.Bounds[n].IsExact) both++;
                }
            }
        Program.Info($"{positions} positions, {both} values solved by both, {cancelled} calls cancelled");
        Assert.True(both > 100, "too few values compared");
    }

    /// <summary>What may be called proven, a wrongly read board, and a proof that fails.</summary>
    public void OnlySureValuesAreCertified()
    {
        ContinuationBounds[] mean = [new(0.99, 0.99)], low = [new(0.98, 0.98)], high = [new(1, 1)];
        Assert.True(mean[0].IsExact && !new ContinuationProof(mean, low, high, 0, TimeSpan.Zero).IsCertified(1), "the mean of 0.98 and 1 is the value of no bag");
        Assert.True(new ContinuationProof(mean, mean, mean, 0, TimeSpan.Zero).IsCertified(1), "the same value for all bags");

        using var prover = new ContinuationProver(_net, 16);
        var s = _small[0];
        var request = Request(s.Rows, s.Hold, s.Used, s.W, s.Bag);
        var full = (ushort[])request.Rows.Clone();
        full[0] = 1023;
        var proof = prover.Prove(request with { Rows = full }, new ContinuationProofOptions(20, 2), CancellationToken.None);
        Assert.True(proof.Bounds.All(b => b is { Lo: 0, Hi: 1 }), "a full row: nothing is claimed");

        using var e = new ContinuationCertifiedEvaluator(new Fake(), prover, new ContinuationCertifiedOptions { Proof = new ContinuationProofOptions(20, 2) });
        e.Evaluate(request, new ContinuationSearchOptions(), CancellationToken.None);
        Assert.True(e.LastProof is not null && e.LastError is null, "proof");
        prover.Dispose();
        Assert.True(e.Evaluate(request, new ContinuationSearchOptions(), CancellationToken.None).Mean == Fake.Value && e is { LastProof: null, LastError: ObjectDisposedException }, "a failed proof keeps the inner value");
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
