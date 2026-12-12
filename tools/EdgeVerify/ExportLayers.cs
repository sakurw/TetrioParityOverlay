// Exports the whole exact pilot DP and its transition graph as flat arrays, for display-accuracy
// experiments in Python (research doc §10.7): a value network evaluated through a few plies of exact
// expectimax over this graph, compared with the exact values.
// mode "iid": pilot B7, i.i.d. pieces, hold T-or-not. mode "bag": subset bump <= 4, full bag, full hold.
// Files written to outDir (little endian, raw):
//   layers.f32   maxN x Size float32, index = (n-1) * Size + BagModel.Idx(s, h, hold, b)
//   offsets.i32  Shapes*7+1 int32 (transitions of shape s, piece p: offsets[s*7+p] .. offsets[s*7+p+1])
//   next.i32 / dh.i8 / maxy.i8 / kind.u8   per transition
//   shapes.bin   per shape: 10 x int8 relative heights, int16 roof bits, int8 bump
//   meta.json    sizes and constants
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static void ExportLayers(string transPath, string mode, string outDir, int maxN, int threads)
    {
        var g = Load(transPath);
        BagModel m;
        if (mode == "bag") { g = Subset(g, 4); m = new BagModel { G = g, Bag = MakeBag("full"), FullHold = true }; }
        else m = new BagModel { G = g, Bag = MakeBag("iid"), FullHold = false };
        Directory.CreateDirectory(outDir);
        var prev = new float[m.Size]; Array.Fill(prev, 1f);
        using (var lw = new BinaryWriter(File.Create(Path.Combine(outDir, "layers.f32"))))
        {
            for (var n = 1; n <= maxN; n++)
            {
                var cur = new float[m.Size];
                if (mode == "bag") BagLayerOrdered(m, cur, prev, threads);
                else BagLayer(m, cur, prev, threads, out _);
                const int chunk = 1 << 22;
                for (long i = 0; i < cur.LongLength; i += chunk)
                {
                    var count = (int)Math.Min(chunk, cur.LongLength - i);
                    lw.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(cur.AsSpan((int)i, count)));
                }
                prev = cur;
                Console.WriteLine($"layer {n} done");
            }
        }
        void WriteArray<T>(string name, T[] a) where T : struct
        {
            using var w = File.Create(Path.Combine(outDir, name));
            w.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan()));
        }
        WriteArray("offsets.i32", g.Offsets);
        WriteArray("next.i32", g.Next);
        WriteArray("dh.i8", g.DH);
        WriteArray("maxy.i8", g.MaxY);
        WriteArray("kind.u8", g.Kind);
        using (var sw = new BinaryWriter(File.Create(Path.Combine(outDir, "shapes.bin"))))
        {
            for (var s = 0; s < g.Shapes.Length; s++)
            {
                var key = g.Shapes[s];
                var idx = key >> 10;
                var hs = new int[10];
                for (var x = 0; x < 9; x++) { hs[x + 1] = hs[x] + (int)(idx % Base) - Clip; idx /= Base; }
                var min = hs.Min();
                foreach (var v in hs) sw.Write((sbyte)(v - min));
                sw.Write((short)(key & 0x3FF));
                sw.Write((sbyte)Enumerable.Range(0, 9).Sum(x => Math.Abs(hs[x + 1] - hs[x])));
            }
        }
        var meta = new JsonObject
        {
            ["mode"] = mode, ["shapes"] = g.Shapes.Length, ["transitions"] = g.Next.Length, ["heights"] = Heights,
            ["ceiling"] = Ceiling, ["nh"] = m.NH, ["bag_count"] = m.Bag.Count, ["size"] = m.Size, ["max_n"] = maxN, ["t_index"] = TIndex,
        };
        File.WriteAllText(Path.Combine(outDir, "meta.json"), meta.ToJsonString());
        Console.WriteLine(meta.ToJsonString());
    }
}
