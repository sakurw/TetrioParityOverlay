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
// threads of the core: environment variable TSPIN_CORE_THREADS (default 1)
using var core = new TSpinCompleteCore(int.Parse(Environment.GetEnvironmentVariable("TSPIN_CORE_THREADS") ?? "1"));
if (args[0] == "cancel")
{
    // cancel <states.tsv> <out.jsonl> <plans (not written)> <most> <cancel after ms>: how long Run takes to return after the cancellation
    var after = double.Parse(args[5]);
    var late = new List<double>();
    var doneAt = new List<int>();
    if (args.Length > 6 && args[6] == "warm")
    {
        // every code path compiled before the measurement: 40 full runs to 4 placements
        foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0).Take(40))
        {
            var f = line.Split('\t');
            var rows = new ushort[40];
            var r = f[1].Split(',');
            for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
            core.Run(new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray()), 4, new Sink(), new Free(), CancellationToken.None);
        }
        Thread.Sleep(500); // the background compiler finishes its better versions
    }
    foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
    {
        var f = line.Split('\t');
        var rows = new ushort[40];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        var root = new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray());
        using var cts = new CancellationTokenSource();
        var (gc0, pause0) = (GC.CollectionCount(0), GC.GetTotalPauseDuration());
        var clock = Stopwatch.StartNew();
        var timer = new Thread(() => { while (clock.Elapsed.TotalMilliseconds < after) Thread.SpinWait(50); cts.Cancel(); });
        timer.Start();
        var done = core.Run(root, most, new Sink(), new Free(), cts.Token);
        var ms = clock.Elapsed.TotalMilliseconds;
        timer.Join();
        if (done < most)
        {
            late.Add(ms - after); doneAt.Add(done);
            // a late return: how much of the run was garbage collection (the pause may lie anywhere in the run)
            if (ms - after > 2) Console.WriteLine($"  late {ms - after:F1} ms at position {f[0]}: collections in the run {GC.CollectionCount(0) - gc0}, paused {(GC.GetTotalPauseDuration() - pause0).TotalMilliseconds:F1} ms");
        }
    }
    late.Sort();
    output.WriteLine($"{{\"cancelled\":{late.Count},\"ms_after_cancel_median\":{(late.Count > 0 ? late[late.Count / 2] : 0):F3},\"ms_after_cancel_max\":{(late.Count > 0 ? late[^1] : 0):F3}}}");
    Console.WriteLine($"collections in all: gen0 {GC.CollectionCount(0)}, gen1 {GC.CollectionCount(1)}, gen2 {GC.CollectionCount(2)}, paused {GC.GetTotalPauseDuration().TotalMilliseconds:F1} ms; over 2 ms: {late.Count(x => x > 2)}");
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
    output.WriteLine($"{{\"i\":{f[0]},\"done\":{done},\"ms\":{ms:F2},\"completes\":[{string.Join(',', sink.Completes)}],\"order_ok\":{(sink.OrderOk ? "true" : "false")},\"work\":[{w.Searches},{w.Children},{w.SlotTests},{w.TSearches},{w.Pieces * 64},{w.Told},{w.Skipped},{core.LastSearches.Passes},{core.LastSearches.Early}],\"k\":[{string.Join(',', perK)}],\"facts\":[{string.Join(',', Enumerable.Range(0, 16).Select(b => sink.Finds.Count(x => (int)x.Facts == b)))}]}}");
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
        lock (Finds)
        foreach (var f in finds)
        {
            // nothing may come for a number of placements that was already called complete
            if (Completes.Count > 0 && f.Placements <= Completes[^1]) OrderOk = false;
            Finds.Add(f);
        }
    }
    public void Complete(int placements)
    {
        lock (Finds)
        { if (placements != (Completes.Count == 0 ? 1 : Completes[^1] + 1)) OrderOk = false; }
        lock (Finds) Completes.Add(placements);
    }
}

sealed class Free : ITSpinBudget
{
    // TSPIN_BUDGET=toggle: the allowed number changes all the time (all, 1, none), to test that paused workers lose nothing
    private static readonly bool Toggle = Environment.GetEnvironmentVariable("TSPIN_BUDGET") == "toggle";
    private static readonly Stopwatch Clock = Stopwatch.StartNew();
    public int Workers => !Toggle ? 64 : (Clock.ElapsedTicks * 1000 / Stopwatch.Frequency % 7) switch { < 3 => 64, < 6 => 1, _ => 0 };
    public void WaitForChange(CancellationToken token) => token.WaitHandle.WaitOne(1);
}
