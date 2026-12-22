using System.Globalization;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

/// <summary>
/// reliability-dump &lt;model folder&gt; &lt;states.bin&gt; &lt;out.tsv&gt; [threads]: what ContinuationReliabilityModel sees for every state, for benchmarks/reliability_fit.py.
/// States: 49-byte records as in benchmarks/acceptance_app. The display search without a time limit (no step is cut) and the proof of the
/// display (60 ms, 2 threads). index; P_1..P_5 of every step; lo_1..lo_5; hi_1..hi_5; P_1..P_5 as shown. Lines already there are skipped.
/// reliability-check (same arguments; the model folder needs "reliability"): the shipped estimate with the time limit of the display, for
/// benchmarks/reliability_test.py. index; for n = 1..5: shown, class, low, high; 1 = cut. hold 8 + piece = HOLD already used.
/// </summary>
internal static class ReliabilityDump
{
    public static int Run(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var search = ContinuationQueueRootSearch.Load(args[1]);
        search.WarmUp();
        using var prover = new ContinuationProver(ContinuationQueueRootSearch.LoadOrderNet(args[1]) ?? throw new InvalidDataException("no order net"));
        prover.WarmUp(2);
        using var certified = new ContinuationCertifiedEvaluator(search, prover, new ContinuationCertifiedOptions { Proof = new ContinuationProofOptions(60, 2) });
        var check = args[0] == "reliability-check";
        var reliability = check ? ContinuationReliabilityModel.Load(args[1]) ?? throw new InvalidDataException("no reliability in model.json") : null;
        var options = search.DisplayFor(1) with { BudgetMilliseconds = check ? ContinuationQueueRootSearch.DisplayBudgetMilliseconds : 60_000, Threads = args.Length > 4 ? int.Parse(args[4]) : 4 };
        var data = File.ReadAllBytes(args[2]);
        var done = File.Exists(args[3]) ? File.ReadLines(args[3]).Select(l => int.Parse(l.Split('\t')[0])).ToHashSet() : [];
        using var output = new StreamWriter(args[3], append: true) { AutoFlush = true };
        for (var i = 0; i < data.Length / 49; i++)
        {
            if (done.Contains(i)) continue;
            var d = data.AsSpan(49 * i, 49);
            var rows = new ushort[ContinuationValueConstants.RowCount];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(d[(2 * y)..]);
            var request = new ContinuationRootRequest(rows, d[41], d[40] >= 8 ? d[40] - 8 : d[40], d[40] >= 8, [d[42], d[43], d[44], d[45], d[46]], [d[48]]);
            var r = certified.Evaluate(request, options, CancellationToken.None);
            if (reliability is not null)
            {
                var e = reliability.Estimate(request, r, certified.LastProof)!;
                output.WriteLine(string.Join('\t', [$"{i}", .. Enumerable.Range(1, 5).SelectMany(n => new[] { r.Mean[n].ToString("R"), $"{(int)e[n - 1].Class}", e[n - 1].Low.ToString("R"), e[n - 1].High.ToString("R") }), r.IsCut ? "1" : "0"]));
                continue;
            }
            var bounds = (certified.LastProof ?? throw new InvalidOperationException("no proof", certified.LastError)).Bounds;
            var steps = r.Steps.Count > 0 ? r.Steps : Enumerable.Repeat(new ContinuationSearchStep(0, 0, r.Mean), 3).ToArray(); // no placement: all 0
            if (steps.Count == 4) steps = [steps[0], steps[1], steps[3]]; // the wider last step takes the place of the full one
            output.WriteLine(string.Join('\t', [$"{i}", .. steps.SelectMany(s => s.Mean.ToArray()).Select(v => v.ToString("R")), .. bounds.Select(b => b.Lo.ToString("R")), .. bounds.Select(b => b.Hi.ToString("R")), .. r.Mean.ToArray().Select(v => v.ToString("R"))]));
        }
        return 0;
    }
}
