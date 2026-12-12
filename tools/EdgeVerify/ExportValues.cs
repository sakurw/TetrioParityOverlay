// Exports exact pilot DP values with board features, for learning-curve experiments (research doc §9).
// Record (little endian): 10 x int8 relative column heights, int16 roof bits, int8 H, int8 hold,
// int8 bump, int16 bag set bits (0 for iid), int8 flags (1 = replay-board state), 5 x float32 P_1..P_5.
// mode "iid": pilot B7, i.i.d. pieces, hold T-or-not. mode "bag": subset bump <= 4, full bag, full hold.
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static void ExportValues(string transPath, string boardsPath, string mode, string outPath, int samples, int threads)
    {
        var g = Load(transPath);
        BagModel m;
        if (mode == "bag") { g = Subset(g, 4); m = new BagModel { G = g, Bag = MakeBag("full"), FullHold = true }; }
        else m = new BagModel { G = g, Bag = MakeBag("iid"), FullHold = false };
        const int maxN = 5;
        var layers = new float[maxN + 1][];
        layers[0] = new float[m.Size]; Array.Fill(layers[0], 1f);
        for (var n = 1; n <= maxN; n++)
        {
            layers[n] = new float[m.Size];
            if (mode == "bag") BagLayerOrdered(m, layers[n], layers[n - 1], threads);
            else BagLayer(m, layers[n], layers[n - 1], threads, out _);
            Console.WriteLine($"layer {n} done");
        }
        var heights = new sbyte[g.Shapes.Length][];
        var roofs = new short[g.Shapes.Length];
        var bumps = new sbyte[g.Shapes.Length];
        for (var s = 0; s < g.Shapes.Length; s++)
        {
            var key = g.Shapes[s];
            roofs[s] = (short)(key & 0x3FF);
            var idx = key >> 10;
            var hs = new int[10];
            for (var x = 0; x < 9; x++) { hs[x + 1] = hs[x] + (int)(idx % Base) - Clip; idx /= Base; }
            var min = hs.Min();
            heights[s] = hs.Select(v => (sbyte)(v - min)).ToArray();
            bumps[s] = (sbyte)Enumerable.Range(0, 9).Sum(x => Math.Abs(hs[x + 1] - hs[x]));
        }
        var rng = new Random(21);
        using var w = new BinaryWriter(File.Create(outPath));
        void Write(long i, byte flag)
        {
            var b = (int)(i % m.Bag.Count);
            var rest = i / m.Bag.Count;
            var hold = (int)(rest % m.NH); rest /= m.NH;
            var h = (int)(rest % Heights);
            var s = (int)(rest / Heights);
            foreach (var v in heights[s]) w.Write(v);
            w.Write(roofs[s]); w.Write((sbyte)h); w.Write((sbyte)hold); w.Write(bumps[s]);
            w.Write((short)(mode == "bag" ? b + 1 : 0)); w.Write(flag);
            for (var n = 1; n <= maxN; n++) w.Write(layers[n][i]);
        }
        for (var k = 0; k < samples; k++) Write((long)(rng.NextDouble() * m.Size), 0);
        var replay = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var key = Abstract(rows, out var min);
            if (!g.Index.TryGetValue(key, out var s) || min >= Heights) continue;
            for (var hold = 0; hold < m.NH; hold++)
                for (var b = 0; b < m.Bag.Count; b++) { Write(m.Idx(s, min, hold, b), 1); replay++; }
        }
        Console.WriteLine($"exported samples={samples} replay={replay}");
    }
}
