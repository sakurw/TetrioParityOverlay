// Check of TSpinCompleteCore: check <states.tsv> <out.jsonl> <plans.jsonl> <most> [hold known 0|1 = 1]
// out: per position the counters, ms, and per k the number of finds and of distinct slots (full / all) within k, for the comparison
// with the counting run of benchmarks/tspin_audit/fast. plans: every way as cells, for the replay by benchmarks/tspin_audit/truth "verify".
using System.Diagnostics;
using System.Globalization;
using System.Text;
using TetrioParity.ContinuationRuntime;
#if A1
using Core = TetrioParity.ContinuationRuntime.TSpinCompleteCoreA1; // A1: the last setup piece only where it can matter (-p:DefineConstants=A1)
#elif NEXT
using Core = TetrioParity.ContinuationRuntime.TSpinCompleteCoreNext; // the version after the frozen hand-over (build with -p:DefineConstants=NEXT)
#else
using Core = TetrioParity.ContinuationRuntime.TSpinCompleteCore;
#endif

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var most = int.Parse(args[4]);
var holdKnown = args.Length <= 5 || args[5] != "0";
using var output = new StreamWriter(args[2]);
using var plans = new StreamWriter(args[3]);
#if A1
static string Diag(Core core) => $"\"layers\":[{string.Join(',', core.LastLayers.Select(l => $"[{l.K},{l.Boards},{(l.StreamedEarly ? 1 : 0)},{l.Bytes >> 20}]"))}],\"overflow\":{(core.LastOverflow ? 1 : 0)},\"peak_mb\":{core.LastPeakBytes >> 20},\"placements\":{core.LastA1.Placements},\"made\":{core.LastA1.Made},\"witness_made\":{core.LastA1.WitnessMade},\"parent_floods\":{core.LastA1.ParentFloods},\"derive_ms\":{core.LastA1.DeriveMs:F2}";
#elif NEXT
static string Diag(Core core) => string.Join(',', core.LastDiag.Select(e => $"\"{e.Key}\":{e.Value}"));
#else
static string Diag(Core core) => "";
#endif
// threads of the core: environment variable TSPIN_CORE_THREADS (default 1)
using var core = new Core(int.Parse(Environment.GetEnvironmentVariable("TSPIN_CORE_THREADS") ?? "1"));
#if A1
if (args[0] == "presearch")
{
    // presearch <pairs.tsv> <out.jsonl> <unused> <most> <top N>: the prototype of searching the next positions while the piece falls.
    // pairs: line 2j = a position, 2j + 1 = the position the player really made of it. Per pair: the search of the position (ms, finds),
    // its distinct first placements in the order of the view without the net (ways within 3 placements first, then the better kind,
    // then fewer placements, then more lines, then no line clear on the way); for the first N of them the search of the position after
    // them (one NEXT piece fewer is known there); which of them is the position the player made; and the search of that real next
    // position with all its pieces (ms, finds, and how many of its units the search with one piece fewer has).
    var top = int.Parse(args[5]);
    static TSpinRoot Read(string line)
    {
        var f = line.Split('\t');
        var rows = new ushort[40];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        return new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray());
    }
    static HashSet<(int, int, int, int, bool, int, int, int, int, int, int)> UnitsOf(Sink sink) => sink.Finds.Select(x =>
    {
        var (a, t) = (x.Way[0], x.Way[x.Placements - 1]);
        return (a.Piece, a.Rotation, a.X, a.Y, a.UsesHold, t.Rotation, t.X, t.Y, (int)x.Kind, (int)x.Lines, (int)x.Facts);
    }).ToHashSet();
    var all = File.ReadLines(args[1]).Where(l => l.Length > 0).ToArray();
    for (var j = 0; j + 1 < all.Length; j += 2)
    {
        var (root, real) = (Read(all[j]), Read(all[j + 1]));
        var sink = new Sink();
        var clock = Stopwatch.StartNew();
        core.Run(root, most, sink, new Free(), CancellationToken.None);
        var nowMs = clock.Elapsed.TotalMilliseconds;
        // the best way per first placement, in the order of the view
        var firsts = new Dictionary<(int Piece, int Rotation, int X, int Y, bool Hold), (int Far, int Rank, int Placements, int Lines, int Clears)>();
        foreach (var x in sink.Finds)
        {
            var a = x.Way[0];
            var rank = x.Kind < 2 ? 1 : x.Lines >= 2 ? 3 : 2;
            var key = (x.Placements <= 3 ? 0 : 1, -rank, (int)x.Placements, -(int)x.Lines, (x.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0);
            var id = (a.Piece, a.Rotation, a.X, a.Y, a.UsesHold);
            if (!firsts.TryGetValue(id, out var old) || key.CompareTo(old) < 0) firsts[id] = key;
        }
        var order = firsts.OrderBy(e => e.Value).ThenBy(e => e.Key).Select(e => e.Key).ToList();
        var text = new StringBuilder($"{{\"j\":{j / 2},\"now_ms\":{nowMs:F2},\"finds\":{sink.Finds.Count},\"firsts\":{order.Count},\"t_now\":{(sink.Finds.Any(x => x.Placements == 1) ? "true" : "false")}");
        var (hit, at) = (-1, 0);
        var pre = new List<string>();
        HashSet<(int, int, int, int, bool, int, int, int, int, int, int)>? preUnits = null;
        foreach (var id in order)
        {
            // the position after this placement: the board, and what is in hand, in HOLD and in the queue then
            var rows = (ushort[])root.Rows.Clone();
            foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(id.Piece, id.Rotation)) rows[id.Y + dy] |= (ushort)(1 << (id.X + dx));
            var kept = rows.Where(r => r != 1023).ToArray();
            var after = new ushort[40];
            kept.CopyTo(after, 0);
            var next = root.Next.ToArray();
            var (cur, hold, skip) = !id.Hold ? (next[0], root.Hold, 1) : root.Hold < 7 ? (next[0], root.Current, 1) : (next[1], root.Current, 2);
            var same = after.AsSpan(0, 20).SequenceEqual(real.Rows.AsSpan(0, 20)) && cur == real.Current && hold == real.Hold;
            if (same) hit = at;
            if (at < top)
            {
                var child = new TSpinRoot(after, cur, hold, false, true, next[skip..]);
                var s2 = new Sink();
                clock.Restart();
                core.Run(child, most, s2, new Free(), CancellationToken.None);
                pre.Add($"[{clock.Elapsed.TotalMilliseconds:F2},{s2.Finds.Count},{next.Length - skip}]");
                if (same) preUnits = UnitsOf(s2);
            }
            at++;
        }
        var s3 = new Sink();
        clock.Restart();
        core.Run(real, most, s3, new Free(), CancellationToken.None);
        var realMs = clock.Elapsed.TotalMilliseconds;
        var realUnits = UnitsOf(s3);
        text.Append($",\"hit\":{hit},\"pre\":[{string.Join(',', pre)}],\"real_ms\":{realMs:F2},\"real_units\":{realUnits.Count},\"real_units_k4\":{s3.Finds.Count(x => x.Placements <= 4)},\"pre_units\":{(preUnits is null ? -1 : preUnits.Count)},\"pre_units_in_real\":{(preUnits is null ? -1 : preUnits.Count(realUnits.Contains))}}}");
        output.WriteLine(text.ToString());
    }
    return;
}
if (args[0] is "rules" or "rules-find")
{
    // rules <cases.tsv> <out (a line per case)> <unused> <unused>: the tests of A1's rules. A case = name, switch bit, most, then a position as
    // in the states file. With every rule on, A1 must tell the units of the run that makes every placement; with the case's rule
    // switched off (TSpinCompleteCoreA1.TestOff) it must lose some - else the case does not test its rule.
    // rules-find <states.tsv> <out> <unused> <most> <switch bit>: positions on which switching the rule off loses units (to choose cases from)
    static HashSet<(((int, int, int, int, bool), (int, int, int), int, int, int), int)> Units(Core core, TSpinRoot root, int most, bool a1, int off)
    {
        (Core.UseA1, Core.TestOff) = (a1, off);
        var sink = new Sink();
        core.Run(root, most, sink, new Free(), CancellationToken.None);
        (Core.UseA1, Core.TestOff) = (true, 0);
        // the unit: first placement with its HOLD, the T's place, kind, lines, facts - with the fewest placements told for it
        var units = new Dictionary<((int, int, int, int, bool), (int, int, int), int, int, int), int>();
        foreach (var x in sink.Finds)
        {
            var (a, t) = (x.Way[0], x.Way[x.Placements - 1]);
            var key = ((a.Piece, a.Rotation, a.X, a.Y, a.UsesHold), (t.Rotation, t.X, t.Y), (int)x.Kind, (int)x.Lines, (int)x.Facts);
            units[key] = Math.Min(units.GetValueOrDefault(key, 99), x.Placements);
        }
        return units.Select(u => (u.Key, u.Value)).ToHashSet();
    }
    static TSpinRoot Root(string[] f, int at)
    {
        var rows = new ushort[40];
        var r = f[at + 1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        return new TSpinRoot(rows, byte.Parse(f[at + 2]), byte.Parse(f[at + 3]), f[at + 4] != "0", true, f[at + 5].Split(',').Select(byte.Parse).ToArray());
    }
    // the tests run on one thread: which units a switched-off rule loses depends on the order of the work
    using var one = new Core(1);
    var failed = 0;
    foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0 && l[0] != '#'))
    {
        var f = line.Split('\t');
        if (args[0] == "rules-find")
        {
            var bit = int.Parse(args[5]);
            var root = Root(f, 0);
            var (all, on, off) = (Units(core, root, most, false, 0), Units(core, root, most, true, 0), Units(core, root, most, true, bit));
            if (!off.SetEquals(all)) output.WriteLine($"{f[0]}\tunits {all.Count}\tlost {all.Except(off).Count()}\textra {off.Except(all).Count()}\trules on equal {on.SetEquals(all)}\t{line}");
            continue;
        }
        var (name, sw, caseMost) = (f[0], int.Parse(f[1]), int.Parse(f[2]));
        var position = Root(f, 3);
        var (reference, withRules, without) = (Units(one, position, caseMost, false, 0), Units(one, position, caseMost, true, 0), Units(one, position, caseMost, true, sw));
        var ok = withRules.SetEquals(reference) && !without.SetEquals(reference);
        if (!ok) failed++;
        var text = $"{(ok ? "passed" : "FAILED")}\t{name}\tunits {reference.Count}, with all rules: {(withRules.SetEquals(reference) ? "equal" : "DIFFERENT")}, with the rule off: lost {reference.Except(without).Count()}, extra {without.Except(reference).Count()}";
        output.WriteLine(text);
        Console.WriteLine(text);
    }
    if (args[0] == "rules") Console.WriteLine(failed == 0 ? "all rule tests passed" : $"{failed} rule tests FAILED");
    Environment.ExitCode = failed == 0 ? 0 : 1;
    return;
}
if (args[0] == "ab")
{
    // ab <states.tsv> <out.jsonl> <plans (not written)> <most> <rounds>: the same core with and without A1 in turn on every position (old, new,
    // new, old, ...), so that both see the same load of the machine; out: the fastest ms of each and the numbers of finds
    var rounds = int.Parse(args[5]);
    foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
    {
        var f = line.Split('\t');
        var rows = new ushort[40];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        var root = new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray());
        var best = new[] { double.MaxValue, double.MaxValue };
        var sum = new double[2];
        var finds = new int[2];
        for (var round = 0; round < rounds; round++)
            for (var half = 0; half < 2; half++)
            {
                var which = (round + half) % 2;
                Core.UseA1 = which == 1;
                var sink = new Sink();
                var clock = Stopwatch.StartNew();
                core.Run(root, most, sink, new Free(), CancellationToken.None);
                var ms = clock.Elapsed.TotalMilliseconds;
                best[which] = Math.Min(best[which], ms);
                sum[which] += ms;
                finds[which] = sink.Finds.Count;
            }
        output.WriteLine($"{{\"i\":{f[0]},\"old_ms\":{best[0]:F2},\"new_ms\":{best[1]:F2},\"old_mean\":{sum[0] / rounds:F2},\"new_mean\":{sum[1] / rounds:F2},\"old_finds\":{finds[0]},\"new_finds\":{finds[1]}}}");
    }
    return;
}
#endif
if (args[0] == "describe")
{
    // describe <states.tsv> <out.jsonl> <plans (not written)> <most> <essential pieces of stage 1>: every find of the complete core gets its
    // essential placements and group from TSpinPatternSearch.Describe; out: finds, microseconds per find, groups, finds by number of
    // essential setup pieces, and how the groups meet those of stage 1 on the same position
    var essential = int.Parse(args[5]);
    var search = new TSpinPatternSearch();
    foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
    {
        var f = line.Split('\t');
        var rows = new ushort[40];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        var root = new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray());
        var sink = new Sink();
        core.Run(root, most, sink, new Free(), CancellationToken.None);
        var clock = Stopwatch.StartNew();
        var groups = new Dictionary<uint, int>();            // group -> fewest essential setup pieces among its finds
        var fullGroups = new HashSet<uint>();
        var byCount = new int[8];
        var bad = 0;
        foreach (var x in sink.Finds)
        {
            var (bits, group) = search.Describe(root, x);
            var setups = System.Numerics.BitOperations.PopCount(bits) - 1;
            if ((bits >> (x.Placements - 1) & 1) == 0 || bits >> x.Placements != 0) bad++;
            byCount[setups]++;
            groups[group] = Math.Min(groups.GetValueOrDefault(group, 99), setups);
            if (x.Kind == 2) fullGroups.Add(group);
        }
        var us = sink.Finds.Count == 0 ? 0 : clock.Elapsed.TotalMilliseconds * 1000 / sink.Finds.Count;
        var patterns = new PatternSink();
        search.Run(root, most, essential, patterns, CancellationToken.None);
        var stage = patterns.Patterns.Select(x => x.Group).ToHashSet();
        var small = groups.Where(g => g.Value <= essential).Select(g => g.Key).ToHashSet();
        output.WriteLine($"{{\"i\":{f[0]},\"finds\":{sink.Finds.Count},\"us_per_find\":{us:F1},\"groups\":{groups.Count},\"full_groups\":{fullGroups.Count},\"units_full\":{sink.Finds.Count(x => x.Kind == 2)},\"bad\":{bad},\"by_setups\":[{string.Join(',', byCount)}],\"groups_small\":{small.Count},\"stage_groups\":{stage.Count},\"both\":{small.Count(stage.Contains)}}}");
    }
    return;
}
if (args[0] == "patterns")
{
    // patterns <states.tsv> <out.jsonl> <plans.jsonl> <most> <essential pieces>: stage 1 (TSpinPatternSearch). out: ms, counters, the patterns as
    // [rotation, x, y, lines, kind, placements, essential pieces, group]; plans: every way as cells for the replay by the truth tool
    var essential = int.Parse(args[5]);
    var search = new TSpinPatternSearch();
    var (describeAll, describeSame, describeSmaller) = (0, 0, 0);
    foreach (var line in File.ReadLines(args[1]).Where(l => l.Length > 0))
    {
        var f = line.Split('\t');
        var rows = new ushort[40];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        var root = new TSpinRoot(rows, byte.Parse(f[2]), byte.Parse(f[3]), f[4] != "0", true, f[5].Split(',').Select(byte.Parse).ToArray());
        var sink = new PatternSink();
        var clock = Stopwatch.StartNew();
        var done = search.Run(root, most, essential, sink, CancellationToken.None);
        var ms = clock.Elapsed.TotalMilliseconds;
        var w = search.LastRun;
        // Describe (made for the finds of the complete core) must give a pattern's own essential placements and group back
        foreach (var x in sink.Patterns)
        {
            var (bits, group) = search.Describe(root, new TSpinFind(x.Way, x.Placements, x.Kind, x.Lines, x.Facts));
            describeAll++;
            if (bits == x.Essential && group == x.Group) describeSame++;
            else if ((bits & ~x.Essential) == 0) describeSmaller++;
        }
        output.WriteLine($"{{\"i\":{f[0]},\"complete\":{(done >= most ? "true" : "false")},\"ms\":{ms:F2},\"work\":[{w.Boards},{w.Found},{w.Minimal},{w.Real},{w.Replays}],\"groups\":{sink.Patterns.Select(x => x.Group).Distinct().Count()},\"real\":[{string.Join(',', sink.Patterns.Select(x => { var t = x.Way[x.Placements - 1]; return $"[{t.Rotation},{t.X},{t.Y},{x.Lines},{x.Kind},{x.Placements},{System.Numerics.BitOperations.PopCount(x.Essential) - 1},{x.Group}]"; }))}]}}");
        var text = new StringBuilder($"{{\"i\":{f[0]},\"plans\":[");
        for (var j = 0; j < sink.Patterns.Count; j++)
        {
            var find = sink.Patterns[j];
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
    Console.WriteLine($"Describe on the patterns' own ways: {describeAll}, same essential placements and group {describeSame}, a part of them {describeSmaller}");
    return;
}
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
    // when the last new slot was told: every slot (T placement, lines, kind), the full ones, the doubles and triples; 0 = there is none
    double LastNew(Func<TSpinFind, bool> pick)
    {
        var first = new Dictionary<(int, int, int, int, int), double>();
        for (var j = 0; j < sink.Finds.Count; j++)
        {
            var x = sink.Finds[j];
            if (!pick(x)) continue;
            var t = x.Way[x.Placements - 1];
            first.TryAdd((t.Rotation, t.X, t.Y, x.Lines, x.Kind), sink.At[j]);
        }
        return first.Count == 0 ? 0 : first.Values.Max();
    }
    var slotMs = $"[{LastNew(_ => true):F2},{LastNew(x => x.Kind == 2):F2},{LastNew(x => x.Kind == 2 && x.Lines >= 2):F2}]";
    output.WriteLine($"{{\"i\":{f[0]},\"done\":{done},\"ms\":{ms:F2},\"completes\":[{string.Join(',', sink.Completes)}],\"order_ok\":{(sink.OrderOk ? "true" : "false")},\"work\":[{w.Searches},{w.Children},{w.SlotTests},{w.TSearches},{w.Pieces * 64},{w.Told},{w.Skipped},{core.LastSearches.Passes},{core.LastSearches.Early}],\"k\":[{string.Join(',', perK)}],\"facts\":[{string.Join(',', Enumerable.Range(0, 16).Select(b => sink.Finds.Count(x => (int)x.Facts == b)))}],\"profile\":[{core.LastProfile.Finals:F2},{core.LastProfile.Expand:F2},{core.LastProfile.Merge:F2},{core.LastProfile.SetupSearch:F2},{core.LastProfile.SlotTest:F2},{core.LastProfile.ToldCheck:F2},{core.LastProfile.TSearch:F2},{core.LastProfile.Tell:F2},{core.LastProfile.Work:F2}],\"outcome\":[{core.LastOutcome.None},{core.LastOutcome.NoSource},{core.LastOutcome.NoNew}],\"diag\":{{{Diag(core)}}},\"slot_ms\":{slotMs},\"complete_ms\":[{string.Join(',', sink.CompleteAt.Select(v => v.ToString("F2")))}]}}");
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
#if A1
if (Environment.GetEnvironmentVariable("TSPIN_CORE_PROFILE") == "1") Console.WriteLine("derivation ms (parent, rows, near places, candidates): " + core.DeriveProfile);
#endif

static partial class Extra
{
}

sealed class Sink : ITSpinSink
{
    public readonly List<TSpinFind> Finds = [];
    public readonly List<double> At = [];          // ms since the start of the run, per find
    public readonly List<double> CompleteAt = [];  // ms of each Complete
    public readonly Stopwatch Clock = Stopwatch.StartNew();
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
            At.Add(Clock.Elapsed.TotalMilliseconds);
        }
    }
    public void Complete(int placements)
    {
        lock (Finds)
        { if (placements != (Completes.Count == 0 ? 1 : Completes[^1] + 1)) OrderOk = false; }
        lock (Finds) { Completes.Add(placements); CompleteAt.Add(Clock.Elapsed.TotalMilliseconds); }
    }
}

sealed class PatternSink : ITSpinPatternSink
{
    public readonly List<TSpinPattern> Patterns = [];
    public void Found(ReadOnlySpan<TSpinPattern> patterns) => Patterns.AddRange(patterns);
    public void Complete(int placements) { }
}

sealed class Free : ITSpinBudget
{
    // TSPIN_BUDGET=toggle: the allowed number changes all the time (all, 1, none), to test that paused workers lose nothing
    private static readonly bool Toggle = Environment.GetEnvironmentVariable("TSPIN_BUDGET") == "toggle";
    private static readonly Stopwatch Clock = Stopwatch.StartNew();
    public int Workers => !Toggle ? 64 : (Clock.ElapsedTicks * 1000 / Stopwatch.Frequency % 7) switch { < 3 => 64, < 6 => 1, _ => 0 };
    public void WaitForChange(CancellationToken token) => token.WaitHandle.WaitOne(1);
}
