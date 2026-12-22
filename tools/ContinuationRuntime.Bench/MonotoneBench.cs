using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

/// <summary>
/// monotone &lt;repo&gt; &lt;out.json&gt; --model &lt;queue model dir&gt; [--threads N] [--deep-states N]
/// Which correction of a net output with P_n &lt; P_{n+1} is closest to a better estimate of the same state?
/// States = the children of the 546 E1 starts. Reference 1: one exact backup of the raw net. Reference 2: two backups
/// (inner beam 4) on a subset. Errors are averaged over the violating states only.
/// </summary>
internal static class MonotoneBench
{
    private static readonly ContinuationMonotone[] Rules =
        [ContinuationMonotone.None, ContinuationMonotone.Raise, ContinuationMonotone.Lower, ContinuationMonotone.Average];

    public static JsonObject Run(string repo, string modelDir, int threads, int deepStates)
    {
        var model = ContinuationQueueModel.Load(modelDir);
        if (model.Outputs != 5) throw new ArgumentException("only for nets with P_1..P_5");
        var moves = new ContinuationMoveGenerator(ContinuationQueueModel.TableFor(model.RulesId));
        var search = new ContinuationQueueRootSearch(model, moves) { NetMonotone = ContinuationMonotone.None };
        var options = new ContinuationSearchOptions(Threads: threads, Precision: ContinuationNetPrecision.Fp32, InnerBeam: 4);
        var states = new List<(ushort[] Rows, int Hold, int G0, int[] Queue)>();
        var data = File.ReadAllBytes(Path.Combine(repo, "tools", "ContinuationRuntime.Tests", "Fixtures", "e1-states.bin"));
        for (var at = 4; at < data.Length; at += 50)
        {
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(data, at + 2 * y);
            int hold = (sbyte)data[at + 40], bag = BitConverter.ToInt16(data, at + 41), current = data[at + 43];
            var queue = Enumerable.Range(44, 5).Select(j => (int)data[at + j]).ToArray();
            var g1 = ContinuationQueueModel.BagAfter(bag, current);
            void Add(int piece, int after)
            {
                var list = new List<ContinuationMove>();
                moves.Generate(rows, piece, list);
                foreach (var m in list)
                {
                    var r = new ushort[40];
                    m.After.Rows(r);
                    states.Add((r, after, g1, queue));
                }
            }
            Add(current, hold);
            if (hold == 7) states.Add((rows, ContinuationQueueModel.HoldLocked + current, g1, queue));
            else if (hold != current) Add(hold, current);
        }
        var raw = search.AfterstateValues(states, 0, options);
        bool Bad(int i) => Enumerable.Range(0, 4).Any(n => raw[i * 5 + n] < raw[i * 5 + n + 1]);
        var bad = Enumerable.Range(0, states.Count).Where(Bad).ToArray();
        var gaps = bad.Select(i => Enumerable.Range(0, 4).Max(n => (double)raw[i * 5 + n + 1] - raw[i * 5 + n])).Order().ToArray();
        var result = new JsonObject
        {
            ["model"] = model.ModelId, ["states"] = states.Count, ["violating_states"] = bad.Length,
            ["violation_median"] = gaps.Length > 0 ? gaps[gaps.Length / 2] : 0, ["violation_max"] = gaps.Length > 0 ? gaps[^1] : 0,
            ["one_backup"] = Compare(bad, 1),
            ["two_backups"] = Compare(bad.Where((_, k) => k % Math.Max(1, bad.Length / Math.Max(1, deepStates)) == 0).ToArray(), 2),
        };
        return result;

        JsonObject Compare(int[] sel, int backups)
        {
            var j = new JsonObject { ["states"] = sel.Length };
            if (sel.Length == 0) return j;
            var refs = new List<float>();
            foreach (var part in sel.Chunk(backups == 1 ? 64 : 4))
                refs.AddRange(search.AfterstateValues(part.Select(i => states[i]).ToArray(), backups, options));
            foreach (var rule in Rules)
            {
                double abs = 0, sq = 0, sum = 0;
                var count = 0;
                for (var k = 0; k < sel.Length; k++)
                {
                    var v = raw.AsSpan(sel[k] * 5, 5).ToArray();
                    var before = v.ToArray();
                    ContinuationMonotoneCorrection.Apply(v, rule);
                    for (var n = 0; n < 5; n++)
                    {
                        // only the values that belong to a pair in the wrong order
                        if (!(n > 0 && before[n] > before[n - 1] || n < 4 && before[n] < before[n + 1])) continue;
                        var d = (double)v[n] - refs[k * 5 + n];
                        abs += Math.Abs(d); sq += d * d; sum += d; count++;
                    }
                }
                j[rule.ToString()] = new JsonObject { ["mae"] = abs / count, ["rmse"] = Math.Sqrt(sq / count), ["bias"] = sum / count, ["values"] = count };
            }
            return j;
        }
    }
}
