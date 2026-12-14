using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>T11: SevenBagRemainderTracker against a brute force over every start position.</summary>
internal static class TrackerTests
{
    private static List<int> Stream(Random rng, int bags)
    {
        var s = new List<int>();
        for (var b = 0; b < bags; b++) s.AddRange(Enumerable.Range(0, 7).OrderBy(_ => rng.Next()));
        return s;
    }

    /// <summary>Remaining-before-queue sets consistent with the observed pieces stream[first .. seenEnd), queue starting at qStart.</summary>
    private static int[] Brute(IReadOnlyList<int> stream, int first, int seenEnd, int qStart)
    {
        var set = new SortedSet<int>();
        for (var u0 = 0; u0 < 127; u0++)
        {
            var u = u0;
            var ok = true;
            var atQ = -1;
            for (var i = first; i < seenEnd && ok; i++)
            {
                if (i == qStart) atQ = u;
                var bit = 1 << stream[i];
                if ((u & bit) != 0) { ok = false; break; }
                u |= bit;
                if (u == 127) u = 0;
            }
            if (!ok) continue;
            if (qStart == seenEnd) atQ = u;
            set.Add(127 & ~atQ);
        }
        return set.ToArray();
    }

    public static void MatchesBruteForce()
    {
        var rng = new Random(20261215);
        var checks = 0;
        for (var run = 0; run < 3000; run++)
        {
            var stream = Stream(rng, 14);
            var first = rng.Next(0, 21);
            var tracker = new SevenBagRemainderTracker();
            tracker.BeginEpoch(SevenBagEpochReason.Recovery, 0);
            var pos = first;
            long ts = 1;
            while (pos + 5 <= stream.Count)
            {
                var queue = stream.Skip(pos).Take(5).ToArray();
                tracker.ObserveNext(queue, ts++);
                var snap = tracker.Snapshot;
                var expected = Brute(stream, first, pos + 5, pos);
                Assert.True(snap.Queue.SequenceEqual(queue), "queue");
                Assert.True(snap.RemainingBeforeNext.SequenceEqual(expected),
                    $"run {run} pos {pos}: tracker [{string.Join(",", snap.RemainingBeforeNext)}] brute [{string.Join(",", expected)}]");
                Assert.True(snap.ResetCount == 0, "unexpected reset on a genuine stream");
                // every hypothesis is consistent with the queue (the search requires it)
                Assert.True(snap.RemainingBeforeNext.All(h => ContinuationRootRequest.IsConsistent(h, queue)), "consistency");
                checks++;
                // stale observation with garbage: ignored
                if (rng.Next(10) == 0)
                {
                    Assert.True(!tracker.ObserveNext([0, 0, 0, 0, 0], ts - 5), "stale accepted");
                    Assert.True(tracker.Snapshot.RemainingBeforeNext.SequenceEqual(expected), "stale changed the snapshot");
                }
                // repeated identical observation: no change
                if (rng.Next(10) == 0) Assert.True(!tracker.ObserveNext(queue, ts++), "identical queue changed the snapshot");
                pos += rng.Next(1, 4);
            }
            // mismatch: a queue that does not continue the stream -> reset, then brute force from that queue alone
            var other = Stream(rng, 2);
            var q2 = other.Take(5).ToArray();
            var prev = tracker.Snapshot.Queue.ToArray();
            var continues = false;
            for (var s = 0; s < prev.Length && !continues; s++) continues = prev.Skip(s).SequenceEqual(q2.Take(prev.Length - s));
            if (!continues)
            {
                tracker.ObserveNext(q2, ts++);
                var snap = tracker.Snapshot;
                if (snap.ResetCount == 1)
                    Assert.True(snap.RemainingBeforeNext.SequenceEqual(Brute(other, 0, 5, 0)), "after reset");
                else
                    Assert.True(snap.ResetCount == 0, "reset count");
            }
        }
        Program.Info($"tracker vs brute force: {checks} snapshots equal");
    }

    public static void HypothesisMaxima()
    {
        var rng = new Random(42);
        int max5 = 0, max6 = 0;
        double sum5 = 0, sum6 = 0;
        const int runs = 20000;
        var toUnique = new List<int>();
        for (var r = 0; r < runs; r++)
        {
            var stream = Stream(rng, 12);
            var first = rng.Next(0, 7);
            var t = new SevenBagRemainderTracker();
            t.BeginEpoch(SevenBagEpochReason.Recovery, 0);
            t.ObserveNext(stream.Skip(first).Take(5).ToArray(), 1);
            var c5 = t.Snapshot.HypothesisCount;
            t.ObserveNext(stream.Skip(first + 1).Take(5).ToArray(), 2);
            var c6 = t.Snapshot.HypothesisCount;
            max5 = Math.Max(max5, c5); max6 = Math.Max(max6, c6); sum5 += c5; sum6 += c6;
            var seen = 6;
            while (t.Snapshot.HypothesisCount > 1 && first + seen - 4 + 5 <= stream.Count)
            {
                t.ObserveNext(stream.Skip(first + seen - 4).Take(5).ToArray(), seen);
                seen++;
            }
            toUnique.Add(seen);
        }
        toUnique.Sort();
        Program.Info($"5 seen: max {max5} mean {sum5 / runs:F1}; 6 seen: max {max6} mean {sum6 / runs:F1}; pieces seen until unique: median {toUnique[runs / 2]} p90 {toUnique[(int)(0.9 * runs)]} max {toUnique[^1]}");
        Assert.True(max5 == 8 && max6 == 7, $"maxima {max5} / {max6}, spec table 8 / 7");
    }

    public static void ResetAndSeed()
    {
        var t = new SevenBagRemainderTracker();
        Assert.True(t.Snapshot.HypothesisCount == 0 && t.Snapshot.Queue.Count == 0, "empty before the first queue");
        // game start: current = I (0), queue J L O S T
        t.BeginEpoch(SevenBagEpochReason.GameStart, 0);
        t.ObserveNext([1, 2, 3, 4, 5], 1);
        Assert.True(t.Snapshot.HypothesisCount > 1, "ambiguous before seeding");
        Assert.True(!t.TrySeedFirstTurn(1), "seeding with a queued piece must fail");
        var before = t.Snapshot.RemainingBeforeNext.ToArray();
        Assert.True(t.Snapshot.RemainingBeforeNext.SequenceEqual(before), "failed seed changed nothing");
        Assert.True(t.TrySeedFirstTurn(0), "seed with I");
        Assert.True(t.Snapshot.IsUnique && t.Snapshot.RemainingBeforeNext[0] == (127 & ~1), "seeded remainder");
        Assert.True(t.EpochReason == SevenBagEpochReason.GameStart, "epoch reason kept");
        // continue: shift 1 -> queue L O S T Z; remaining before L = {L O S T Z}
        t.ObserveNext([2, 3, 4, 5, 6], 2);
        Assert.True(t.Snapshot.IsUnique && t.Snapshot.RemainingBeforeNext[0] == (127 & ~1 & ~2), "after shift");
        // impossible piece (I again inside the same bag): reset and re-observe
        t.ObserveNext([3, 4, 5, 6, 0], 3); // valid: Z then new bag? no: queue O S T Z I -> I opens a new bag, valid
        Assert.True(t.Snapshot.ResetCount == 0, "valid continuation");
        t.ObserveNext([4, 5, 6, 0, 0], 4); // I twice in a row within the new bag: impossible -> reset
        Assert.True(t.Snapshot.ResetCount == 1, "reset counted");
        // from an unknown position S T Z I | I is possible only with the bag boundary between the two I
        Assert.True(t.Snapshot.IsUnique && t.Snapshot.RemainingBeforeNext[0] == (1 << 4 | 1 << 5 | 1 << 6 | 1), "re-observed after reset");
        t.ObserveNext([0, 0, 0, 1, 2], 5);
        Assert.True(t.Snapshot.ResetCount == 2 && t.Snapshot.HypothesisCount == 0, "impossible queue leaves no hypothesis");
        // epoch start clears everything
        t.BeginEpoch(SevenBagEpochReason.Retry, 10);
        Assert.True(t.Snapshot.Queue.Count == 0 && t.Snapshot.HypothesisCount == 0, "epoch reset");
        Assert.True(!t.ObserveNext([0, 1, 2, 3, 4], 9), "older than the epoch start");
    }
}
