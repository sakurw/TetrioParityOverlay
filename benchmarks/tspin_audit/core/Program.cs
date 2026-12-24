// Check of TSpinCompleteCore: check <states.tsv> <out.jsonl> <plans.jsonl> <most> [hold known 0|1 = 1]
// out: per position the counters, ms, and per k the number of finds and of distinct slots (full / all) within k, for the comparison
// with the counting run of benchmarks/tspin_audit/fast. plans: every way as cells, for the replay by benchmarks/tspin_audit/truth "verify".
using System.Diagnostics;
using System.Globalization;
using System.Text;
using TetrioParity.ContinuationRuntime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var most = int.Parse(args[4]);
var holdKnown = args.Length <= 5 || args[5] != "0";
using var output = new StreamWriter(args[2]);
using var plans = new StreamWriter(args[3]);
using var core = new TSpinCompleteCore();
if (args[0] == "cancel")
{
    // cancel <states.tsv> <out.jsonl> <plans (not written)> <most> <cancel after ms>: how long Run takes to return after the cancellation
    var after = double.Parse(args[5]);
    var late = new List<double>();
    var doneAt = new List<int>();
    foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
    {
        var f = line.Split('\t');
        var rows = new ushort[40];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        var root = new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray());
        using var cts = new CancellationTokenSource();
        var clock = Stopwatch.StartNew();
        var timer = new Thread(() => { while (clock.Elapsed.TotalMilliseconds < after) Thread.SpinWait(50); cts.Cancel(); });
        timer.Start();
        var done = core.Run(root, most, new Sink(), new Free(), cts.Token);
        var ms = clock.Elapsed.TotalMilliseconds;
        timer.Join();
        if (done < most) { late.Add(ms - after); doneAt.Add(done); }
    }
    late.Sort();
    output.WriteLine($"{{\"cancelled\":{late.Count},\"ms_after_cancel_median\":{(late.Count > 0 ? late[late.Count / 2] : 0):F3},\"ms_after_cancel_max\":{(late.Count > 0 ? late[^1] : 0):F3}}}");
    Console.WriteLine($"cancelled runs {late.Count}: ms from cancel to return median {(late.Count > 0 ? late[late.Count / 2] : 0):F3}, max {(late.Count > 0 ? late[^1] : 0):F3}");
    return;
}
foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
{
    var f = line.Split('\t');
    var rows = new ushort[40];
    var r = f[1].Split(',');
    for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
    var root = new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", holdKnown, f[5].Split(',').Select(byte.Parse).ToArray());
    var sink = new Sink();
    var clock = Stopwatch.StartNew();
    var done = core.Run(root, most, sink, new Free(), CancellationToken.None);
    var ms = clock.Elapsed.TotalMilliseconds;
    var perK = new List<string>();
    for (var k = 1; k <= done; k++)
    {
        var within = sink.Finds.Where(x => x.Placements <= k).ToArray();
        string Slots(Func<TSpinFind, bool> pick) => within.Where(pick).Select(x => { var w = x.Way[x.Placements - 1]; return (w.Rotation, w.X, w.Y, x.Lines); }).Distinct().Count().ToString();
        perK.Add($"[{within.Length},{Slots(x => x.Kind == 2)},{Slots(_ => true)},{within.Select(x => x.Way[0]).Distinct().Count()}]");
    }
    var w = core.LastRun;
    output.WriteLine($"{{\"i\":{f[0]},\"done\":{done},\"ms\":{ms:F2},\"completes\":[{string.Join(',', sink.Completes)}],\"order_ok\":{(sink.OrderOk ? "true" : "false")},\"work\":[{w.Searches},{w.Children},{w.SlotTests},{w.TSearches},{w.StoredMost},{w.Told}],\"k\":[{string.Join(',', perK)}],\"facts\":[{string.Join(',', Enumerable.Range(0, 16).Select(b => sink.Finds.Count(x => (int)x.Facts == b)))}]}}");
    var text = new StringBuilder($"{{\"i\":{f[0]},\"plans\":[");
    for (var j = 0; j < sink.Finds.Count; j++)
    {
        var find = sink.Finds[j];
        if (j > 0) text.Append(',');
        text.Append("{\"steps\":[");
        for (var s = 0; s < find.Placements; s++)
        {
            var (piece, rot, x, y, hold, _) = find.Way[s];
            var cells = ContinuationMoveGenerator.LocalCells(piece, rot);
            text.Append($"{(s > 0 ? "," : "")}{{\"p\":{piece},\"hold\":{(hold ? "true" : "false")},\"cells\":[{string.Join(',', cells.Select(c => $"[{x + c.X},{y + c.Y}]"))}]}}");
        }
        text.Append($"],\"lines\":{find.Lines},\"mini\":{(find.Kind == 1 ? "true" : "false")},\"facts\":{(int)find.Facts}}}");
    }
    plans.WriteLine(text.Append("]}").ToString());
}

sealed class Sink : ITSpinSink
{
    public readonly List<TSpinFind> Finds = [];
    public readonly List<int> Completes = [];
    public bool OrderOk = true;
    public void Found(ReadOnlySpan<TSpinFind> finds)
    {
        foreach (var f in finds)
        {
            // nothing may come for a number of placements that was already called complete
            if (Completes.Count > 0 && f.Placements <= Completes[^1]) OrderOk = false;
            Finds.Add(f);
        }
    }
    public void Complete(int placements)
    {
        if (placements != (Completes.Count == 0 ? 1 : Completes[^1] + 1)) OrderOk = false;
        Completes.Add(placements);
    }
}

sealed class Free : ITSpinBudget
{
    public int Workers => 1;
    public void WaitForChange(CancellationToken token) => token.WaitHandle.WaitOne(1);
}
