// Moves per state if holes are part of the state: counts, for sampled pilot representatives,
// the distinct successor boards whose bump <= B and whose holes above the lowest column <= k.
internal static class BandEstimate
{
    public static void Run(string transPath, int samples)
    {
        long[] keys;
        using (var reader = new BinaryReader(File.OpenRead(transPath)))
        {
            var count = reader.ReadInt32();
            keys = new long[count];
            for (var i = 0; i < count; i++) keys[i] = reader.ReadInt64();
        }
        var rng = new Random(3);
        var bounds = new (int B, int K)[] { (7, 0), (7, 1), (7, 2), (8, 1), (10, 1), (12, 2) };
        var totals = new long[bounds.Length];
        long raw = 0;
        for (var i = 0; i < samples; i++)
        {
            var rows = Pilot.Representative(keys[rng.Next(keys.Length)], out _);
            for (var p = 0; p < 7; p++)
            {
                var seen = new HashSet<string>[bounds.Length];
                for (var b = 0; b < bounds.Length; b++) seen[b] = [];
                foreach (var move in FastReach.Moves(rows, p))
                {
                    raw++;
                    var h = Pilot.ColumnHeights(move.After);
                    var min = h.Min();
                    var bump = 0;
                    for (var x = 0; x < 9; x++) bump += Math.Abs(h[x + 1] - h[x]);
                    var holes = 0;
                    for (var x = 0; x < 10; x++)
                        for (var y = min; y < h[x] - 1; y++)
                            if ((move.After[y] >> x & 1) == 0) holes++;
                    var key = string.Join(",", move.After.Skip(min).Take(20)) + "|" + move.Kind;
                    for (var b = 0; b < bounds.Length; b++)
                        if (bump <= bounds[b].B && holes <= bounds[b].K) seen[b].Add(key);
                }
                for (var b = 0; b < bounds.Length; b++) totals[b] += seen[b].Count;
            }
        }
        Console.WriteLine($"samples={samples} rawMovesPerState={raw / (double)samples:F1}");
        for (var b = 0; b < bounds.Length; b++)
            Console.WriteLine($"B<={bounds[b].B} k<={bounds[b].K}: distinct in-range successors per state={totals[b] / (double)samples:F1}");
    }
}
