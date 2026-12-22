// Windowless evaluator for benchmarks/value_consistency.py (docs/VALUE_CONSISTENCY_20261223.md). One position at a time: search 4 threads and
// proof 2 threads side by side, the construction of ContinuationProbabilityFeature.LoadEvaluator (proof 60 ms, order net of the model folder).
//   play  <model> <states.bin> <out.jsonl> <aim> <hours> <seed> [first] [end]   self-play from every state; the move is the one the search picks for P_need
//   human <model> <pairs.bin>  <out.jsonl> <hours>                              value before a human move and after it, for every piece that can be revealed
//   frame <model> <states.bin> <out.jsonl> <hours>                              what the display shows for one position: first value, final value, cut or not
//   again <model> <list.bin>   <out.jsonl> <proof ms>                           both values without a time limit, with a long proof
//   plan  <model> <list.bin>   <out.jsonl> <draws>                              the line behind the value played blindly, against looking again after every reveal; the need is in the used byte (bit 1..3)
//   check <model> <states.bin> <count>                                          Choose == Evaluate, moves == the plain generator
// State record: 50 bytes = u16 rows[20], hold (7 = empty), current, next[5], bag left after next[4], bag left before next[0], hold used.
// play and human search WITHOUT the 80 ms limit (the value of an idle PC, not of today's load); frame uses the limit.
// Output values are per position: v shown, r search alone, l / h proven bounds, each P_1..P_5.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using TetrioParity.ContinuationRuntime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.BelowNormal;
const int Size = 50;
var search = (ContinuationQueueRootSearch)ContinuationEvaluatorFactory.Load(args[1]);
search.WarmUp();
if (search.RulesId != ContinuationProver.RulesId) throw new InvalidOperationException("other rules");
using var prover = new ContinuationProver(ContinuationQueueRootSearch.LoadOrderNet(args[1]) ?? throw new InvalidDataException("no order net"));
var proofOptions = new ContinuationProofOptions(BudgetMilliseconds: 60, Threads: 2);
prover.WarmUp(proofOptions.Threads);
var display = search.DisplayFor(1);
var whole = display with { BudgetMilliseconds = 0, WidestBeam = 0 };
var data = File.ReadAllBytes(args[2]);
Console.WriteLine($"{search.ModelId} {display}");

var clock = Stopwatch.StartNew();
if (args[0] == "check") return Check(int.Parse(args[3]));
var path = args[3];
var written = File.Exists(path) ? File.ReadLines(path).Select(l => int.Parse(l.AsSpan(6, l.IndexOf(',') - 6))).ToHashSet() : [];
using var output = new StreamWriter(path, append: true) { AutoFlush = false };
bool TimeUp(double hours) => clock.Elapsed.TotalHours > hours || File.Exists(Path.Combine(Path.GetDirectoryName(path)!, "STOP"));
switch (args[0])
{
    case "play": Play(int.Parse(args[4]), double.Parse(args[5]), int.Parse(args[6]), args.Length > 7 ? int.Parse(args[7]) : 0, args.Length > 8 ? int.Parse(args[8]) : int.MaxValue); break;
    case "human": Human(double.Parse(args[4])); break;
    case "frame": Frame(double.Parse(args[4])); break;
    case "again": Again(double.Parse(args[4])); break;
    case "plan": Plan(int.Parse(args[4])); break;
    default: throw new ArgumentException(args[0]);
}
return 0;

void Play(int aim, double hours, int seed, int first, int end)
{
    for (var g = first; g < Math.Min(end, data.Length / Size) && !TimeUp(hours); g++)
    {
        if (written.Contains(g)) continue;
        var random = new Random(seed * 1_000_003 + g);
        var x = Position.Read(data.AsSpan(Size * g, Size));
        var (need, lines) = (aim, new StringBuilder());
        var now = Value(x);
        for (var step = 0; step < 400; step++)
        {
            var move = now.Choice.Moves[need - 1];
            var line = new StringBuilder($"{{\"g\":  {g},\"t\":{step},\"need\":{need},\"s\":\"{x.Hex()}\",").Append(now.Json());
            if (move is null)
            {
                lines.Append(line).Append(",\"end\":0}\n");
                break;
            }
            var left = need - (move.Kind != 0 ? 1 : 0);
            line.Append($",\"kind\":{move.Kind}");
            if (left == 0)
            {
                lines.Append(line).Append(",\"end\":1}\n");
                break;
            }
            // positions that are proven at 1 are common and say little: every fourth is averaged over all reveals (weight 4)
            var sure = now.Lo[need - 1] >= 1;
            var full = !sure || random.Next(4) == 0;
            var pieces = x.Reveals();
            var real = pieces[random.Next(pieces.Length)];
            line.Append($",\"w\":{(sure ? 4 : 1)},\"full\":{(full ? 1 : 0)},\"p\":{real},\"after\":[");
            (Position X, Found V)? next = null;
            var comma = false;
            foreach (var p in pieces)
            {
                if (!full && p != real) continue;
                var y = x.After(move, p);
                var v = Value(y);
                line.Append(comma ? "," : "").Append($"{{\"p\":{p},").Append(v.Json()).Append('}');
                comma = true;
                if (p == real) next = (y, v);
            }
            lines.Append(line).Append("]}\n");
            (x, now, need) = (next!.Value.X, next.Value.V, left);
        }
        output.Write(lines);
        output.Flush(); // whole games only
        Console.WriteLine($"{clock.Elapsed.TotalMinutes:F1} min game {g}");
    }
}

// pair record: state before (50 bytes), then rows[20], hold, hold used after the human move, kind 0..4 (T-spin), stratum
void Human(double hours)
{
    const int pair = Size + 44;
    for (var i = 0; i < data.Length / pair && !TimeUp(hours); i++)
    {
        if (written.Contains(i)) continue;
        var r = data.AsSpan(pair * i, pair);
        var x = Position.Read(r);
        var rows = new ushort[ContinuationValueConstants.RowCount];
        for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(r[(Size + 2 * y)..]);
        var (hold, locked, spin) = ((int)r[Size + 40], r[Size + 41] != 0, r[Size + 42] != 0);
        var found = search.RootMoves(x.Request(), whole).Where(m => m.Hold == hold && m.Locked == locked && m.Kind != 0 == spin && m.Rows.AsSpan().SequenceEqual(rows)).ToArray();
        var line = new StringBuilder($"{{\"i\":  {i},\"s\":\"{x.Hex()}\"");
        if (found.Length == 0) line.Append(",\"legal\":0}");
        else
        {
            var before = Value(x);
            line.Append($",\"legal\":1,\"kind\":{found[0].Kind},").Append(before.Json());
            var best = before.Choice.Moves.Select(m => m is not null && m.Hold == hold && m.Locked == locked && m.Rows.AsSpan().SequenceEqual(rows) ? "1" : "0");
            line.Append($",\"same\":[{string.Join(',', best)}],\"after\":[");
            if (before.Shown.Any(v => v < 1)) // 1 cannot rise
                line.AppendJoin(',', x.Reveals().Select(p => $"{{\"p\":{p},{Value(x.After(found[0], p)).Json()}}}"));
            line.Append("]}");
        }
        output.WriteLine(line);
        output.Flush();
    }
}

void Frame(double hours)
{
    using var certified = new ContinuationCertifiedEvaluator(search, prover, new ContinuationCertifiedOptions { Proof = proofOptions });
    for (var i = 0; i < data.Length / Size && !TimeUp(hours); i++)
    {
        if (written.Contains(i)) continue;
        var x = Position.Read(data.AsSpan(Size * i, Size));
        var line = new StringBuilder($"{{\"i\":  {i},\"s\":\"{x.Hex()}\",\"runs\":[");
        for (var run = 0; run < 2; run++) // the second one finds what the first one proved in the table
        {
            float[]? early = null;
            var (started, at) = (Stopwatch.GetTimestamp(), 0.0);
            var result = certified.Evaluate(x.Request(), display, u => { early = u.Mean.ToArray(); at = Stopwatch.GetElapsedTime(started).TotalMilliseconds; }, CancellationToken.None);
            var ms = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            line.Append(run > 0 ? "," : "").Append($"{{\"early\":{(early is null ? "null" : Json(early))},\"atms\":{at:F1},\"v\":{Json(result.Mean.ToArray())},\"ms\":{ms:F1},\"cut\":{(result.IsCut ? 1 : 0)},\"depth\":{result.DepthUsed},\"beam\":{result.Beam},\"proof\":{(certified.LastProof is null ? 0 : 1)}}}");
        }
        line.Append("],\"whole\":{").Append(Value(x).Json()).Append('}');
        if (!x.Used && x.Hold < 7 && x.Hold != x.Current) line.Append(",\"held\":{").Append(Value(x with { Current = x.Hold, Hold = x.Current, Used = true }).Json()).Append('}');
        if (i % 5 == 0)
        {
            var bags = Enumerable.Range(1, 127).Where(b => ContinuationRootRequest.IsConsistent(b, x.Next)).ToArray();
            if (bags.Length is > 1 and <= 8)
            {
                var many = certified.Evaluate(x.Request() with { RemainingBagHypotheses = bags }, search.DisplayFor(bags.Length) with { BudgetMilliseconds = 0 }, CancellationToken.None);
                line.Append($",\"bags\":{{\"count\":{bags.Length},\"v\":{Json(many.Mean.ToArray())},\"min\":{Json(many.Min.ToArray())},\"max\":{Json(many.Max.ToArray())}}}");
            }
        }
        output.WriteLine(line.Append('}'));
        output.Flush();
    }
}

void Again(double milliseconds)
{
    for (var i = 0; i < data.Length / Size; i++)
    {
        if (written.Contains(i)) continue;
        var x = Position.Read(data.AsSpan(Size * i, Size));
        var usual = Value(x);
        var wide = search.Choose(x.Request(), whole with { Beam = 96, Leaves = 128 });
        prover.Clear();
        var proof = prover.Prove(x.Request(), new ContinuationProofOptions(milliseconds, 5), CancellationToken.None);
        output.WriteLine($"{{\"i\":  {i},\"s\":\"{x.Hex()}\",{usual.Json()},\"wide\":{Json(wide.Values)},\"L\":{Json(proof.Bounds.Select(b => (float)b.Lo))},\"H\":{Json(proof.Bounds.Select(b => (float)b.Hi))}}}");
        output.Flush();
        prover.Clear();
    }
}

// The value V of a position is the net value of one leaf: 6 placements on, nothing seen beyond the 5 NEXT pieces. Here that leaf is reached with
// several random draws of the 5 pieces (paired: the same draws for the player that looks again), and valued by the display search again.
void Plan(int draws)
{
    for (var i = 0; i < data.Length / Size; i++)
    {
        if (written.Contains(i)) continue;
        var raw = data.AsSpan(Size * i, Size).ToArray();
        var need = raw[49] >> 1;
        raw[49] &= 1;
        var x = Position.Read(raw);
        var random = new Random(77_000_003 + i);
        var value = search.Choose(x.Request(), whole).Values[need - 1];
        // the line: every step searches with the pieces known at the start only
        var (at, known, tail, left) = (x, x.Next.ToList(), x.Tail, need);
        var chain = new List<float>();
        while (left > 0)
        {
            var c = search.Choose(at.Request() with { Next = known.ToArray() }, whole);
            chain.Add(c.Values[left - 1]);
            var m = c.Moves[left - 1];
            if (m is null) { left = -1; break; }
            if (m.Kind != 0) left--;
            if (known.Count == 0) { at = at with { Rows = m.Rows, Hold = m.Hold, Used = m.Locked }; break; }
            at = at with { Rows = m.Rows, Hold = m.Hold, Current = known[0], Bag = Position.Left(at.Bag, known[0]), Used = m.Locked };
            known.RemoveAt(0);
        }
        var (blind, again) = (new List<float>(), new List<float[]>());
        for (var d = 0; d < draws; d++)
        {
            var q = new int[6];
            var g = tail;
            for (var k = 0; k < 6; k++)
            {
                var from = Enumerable.Range(0, 7).Where(p => (g >> p & 1) != 0).ToArray();
                q[k] = from[random.Next(from.Length)];
                g = Position.Left(g, q[k]);
            }
            blind.Add(left == 0 ? 1 : left < 0 ? 0 : search.Choose(new Position(at.Rows, at.Hold, q[0], q[1..], g, Position.Left(tail, q[0]), at.Used).Request(), whole).Values[left - 1]);
            // the usual player over the same 6 placements
            var (y, n, path) = (x, need, new List<float>());
            foreach (var p in q)
            {
                var m = search.Choose(y.Request(), whole).Moves[n - 1];
                if (m is null) { path.Add(0); break; }
                if (m.Kind != 0) n--;
                if (n == 0) { path.Add(1); break; }
                y = y.After(m, p);
                path.Add(search.Choose(y.Request(), whole).Values[n - 1]);
            }
            while (path.Count < 6) path.Add(path[^1]);
            again.Add([.. path]);
        }
        output.WriteLine($"{{\"i\":  {i},\"need\":{need},\"v\":{Json([value])},\"chain\":{Json(chain)},\"left\":{left},\"blind\":{Json(blind)},\"again\":[{string.Join(',', again.Select(Json))}]}}");
        output.Flush();
    }
}

int Check(int count)
{
    var plain = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
    var (worst, moves) = (0.0, 0);
    for (var i = 0; i < count; i++)
    {
        var x = Position.Read(data.AsSpan(Size * i, Size));
        var a = search.Choose(x.Request(), whole).Values;
        var b = search.Evaluate(x.Request(), whole, CancellationToken.None).Mean.ToArray();
        for (var n = 0; n < 5; n++) worst = Math.Max(worst, Math.Abs(a[n] - b[n]));
        var expected = new HashSet<string>();
        foreach (var (piece, hold) in x.Used || x.Hold == 7 || x.Hold == x.Current ? [(x.Current, x.Hold)] : new[] { (x.Current, x.Hold), (x.Hold, x.Current) })
        {
            var found = new List<ContinuationMove>();
            plain.Generate(x.Rows, piece, found);
            foreach (var m in found) { var rows = new ushort[40]; m.After.Rows(rows); expected.Add($"{string.Join(',', rows)} {hold} False {m.Kind}"); }
        }
        if (x.Hold == 7 && !x.Used) expected.Add($"{string.Join(',', x.Rows)} {x.Current} True 0");
        var got = search.RootMoves(x.Request(), whole).Select(m => $"{string.Join(',', m.Rows)} {m.Hold} {m.Locked} {m.Kind}").ToHashSet();
        if (!got.SetEquals(expected)) throw new InvalidOperationException($"state {i}: other moves ({got.Count}, {expected.Count})");
        moves += got.Count;
    }
    Console.WriteLine($"{count} states: largest difference Choose - Evaluate {worst:E1}; {moves} root moves equal to the plain generator");
    return worst == 0 ? 0 : 1;
}

Found Value(Position x)
{
    var request = x.Request();
    var proving = Task.Run(() => prover.Prove(request, proofOptions, CancellationToken.None));
    var choice = search.Choose(request, whole);
    var proof = proving.Result;
    var shown = proof.Clamp(ContinuationProbabilities.FromSpan(choice.Values)).ToArray();
    return new Found(shown, choice, proof.Bounds.Select(b => b.Lo).ToArray(), proof.Bounds.Select(b => b.Hi).ToArray());
}

static string Json(IEnumerable<float> v) => "[" + string.Join(',', v.Select(x => Math.Round((double)x, 6).ToString("R"))) + "]";

internal sealed record Found(float[] Shown, ContinuationQueueRootSearch.Choice Choice, double[] Lo, double[] Hi)
{
    // lower bounds rounded down, upper ones up
    public string Json() => $"\"v\":{A(Shown.Select(x => (double)x))},\"r\":{A(Choice.Values.Select(x => (double)x))},\"l\":{A(Lo.Select(x => Math.Floor(x * 1e6) / 1e6))},\"h\":{A(Hi.Select(x => Math.Ceiling(x * 1e6) / 1e6))}";
    private static string A(IEnumerable<double> v) => "[" + string.Join(',', v.Select(x => Math.Round(x, 6).ToString("R"))) + "]";
}

internal sealed record Position(ushort[] Rows, int Hold, int Current, int[] Next, int Tail, int Bag, bool Used)
{
    public static Position Read(ReadOnlySpan<byte> r)
    {
        var rows = new ushort[ContinuationValueConstants.RowCount];
        for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(r[(2 * y)..]);
        return new Position(rows, r[40], r[41], [r[42], r[43], r[44], r[45], r[46]], r[47], r[48], r[49] != 0);
    }

    public ContinuationRootRequest Request() => new(Rows, Current, Hold, Used, Next, [Bag]);

    public int[] Reveals() => Enumerable.Range(0, 7).Where(p => (Tail >> p & 1) != 0).ToArray();

    /// <summary>The position after the move, with p as the new last NEXT piece.</summary>
    public Position After(ContinuationQueueRootSearch.ChosenMove m, int p) =>
        new(m.Rows, m.Hold, Next[0], [.. Next[1..], p], Left(Tail, p), Left(Bag, Next[0]), m.Locked);

    public string Hex()
    {
        var b = new byte[50];
        for (var y = 0; y < 20; y++) BitConverter.TryWriteBytes(b.AsSpan(2 * y), Rows[y]);
        (b[40], b[41], b[47], b[48], b[49]) = ((byte)Hold, (byte)Current, (byte)Tail, (byte)Bag, (byte)(Used ? 1 : 0));
        for (var i = 0; i < 5; i++) b[42 + i] = (byte)Next[i];
        return Convert.ToHexString(b);
    }

    public static int Left(int bag, int p) => (bag & ~(1 << p)) is var g && g != 0 ? g : 127;
}
