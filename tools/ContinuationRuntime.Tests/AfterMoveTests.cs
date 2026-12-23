using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>ContinuationQueueRootSearch.AfterOneMove.</summary>
internal static class AfterMoveTests
{
    /// <summary>
    /// The mean over all pieces that can come, each position after the move put together here by hand and searched by the ordinary Evaluate. The bag is counted
    /// here from the pieces themselves. Positions before HOLD, after a swap (also with the piece in play still in the bag) and after the first HOLD.
    /// </summary>
    public static void LikeSearchesOfTheNextPositions(string model, string starts)
    {
        var search = ContinuationQueueRootSearch.Load(model);
        var none = CancellationToken.None;
        var o = search.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 0, RootMonotone = ContinuationMonotone.None };
        o = o with { Beam = Math.Max(o.Beam, o.WidestBeam), WidestBeam = 0 };
        var (kinds, spins, stillInBag, worst) = (new int[3], 0, 0, 0.0);
        foreach (var start in GoldenTests.ReadStarts(starts).Where((_, i) => i % 41 == 0))
        {
            var plain = GoldenTests.ToRequest(start);
            if (plain.HoldUsed || plain.RemainingBagHypotheses.Count != 1 || plain.Next.Count < 5) continue;
            foreach (var kind in new[] { 0, 1, 2 })
            {
                var (request, bag) = (plain, new Bag(plain.RemainingBagHypotheses[0]));
                if (kind == 1)
                {
                    // the piece in HOLD comes into play, the one in play goes away; nothing is drawn
                    if (plain.Hold > 6 || plain.Hold == plain.Current) continue;
                    request = plain with { Current = plain.Hold, Hold = plain.Current, HoldUsed = true };
                    if (bag.Has(request.Current)) stillInBag++;
                }
                if (kind == 2)
                {
                    // HOLD was empty: the first NEXT piece is drawn and comes into play, another one comes into sight
                    var seen = new Bag(plain.RemainingBagHypotheses[0]);
                    foreach (var p in plain.Next) seen.Draw(p);
                    bag.Draw(plain.Next[0]);
                    request = plain with { Current = plain.Next[0], Hold = plain.Current, HoldUsed = true, Next = [.. plain.Next.Skip(1), seen.Any()], RemainingBagHypotheses = [bag.Mask] };
                }
                kinds[kind]++;
                var moves = new Dictionary<int, (ushort[] Rows, int Hold, bool Spin)>();
                var value = search.AfterOneMove(request, [1, 2, 3, 4, 5], 2, none, (n, rows, hold, spin) => { lock (moves) moves[n] = (rows, hold, spin); });
                // the pieces that can follow the five visible ones
                foreach (var p in request.Next) bag.Draw(p);
                var coming = Enumerable.Range(0, 7).Where(bag.Has).ToArray();
                for (var n = 1; n <= 5; n++)
                {
                    if (!moves.TryGetValue(n, out var m)) { Assert.True(value[n - 1] == 0, "no move"); continue; }
                    Assert.True(!request.HoldUsed || m.Hold == request.Hold, "HOLD is not free on this move");
                    var left = n - (m.Spin ? 1 : 0);
                    if (m.Spin) spins++;
                    var expected = 1.0;
                    if (left > 0)
                    {
                        var after = new Bag(request.RemainingBagHypotheses[0]);
                        after.Draw(request.Next[0]);
                        expected = coming.Average(p => (double)search.Evaluate(new ContinuationRootRequest(m.Rows, request.Next[0], m.Hold & 7, m.Hold >= 8, [.. request.Next.Skip(1), p], [after.Mask]), o, none).Mean[left]);
                    }
                    worst = Math.Max(worst, Math.Abs(expected - value[n - 1]!.Value));
                }
            }
        }
        Program.Info($"positions before HOLD {kinds[0]}, after a swap {kinds[1]} ({stillInBag} with the same piece still in the bag), after the first HOLD {kinds[2]}; {spins} moves are T-spins; max|diff|={worst:E1}");
        Assert.True(kinds.All(k => k >= 3) && stillInBag >= 1 && spins > 0 && worst < 1e-6, $"mean over the next pieces: {worst:E2}");
    }

    /// <summary>What is left of a bag of seven, piece by piece.</summary>
    private sealed class Bag(int mask)
    {
        private readonly List<int> _left = Enumerable.Range(0, 7).Where(p => (mask >> p & 1) != 0).ToList();
        public int Mask => _left.Sum(p => 1 << p);
        public bool Has(int piece) => _left.Contains(piece);
        public int Any() => _left[_left.Count / 2];
        public void Draw(int piece)
        {
            if (!_left.Remove(piece)) throw new InvalidOperationException($"piece {piece} is not in the bag");
            if (_left.Count == 0) _left.AddRange(Enumerable.Range(0, 7));
        }
    }
}
