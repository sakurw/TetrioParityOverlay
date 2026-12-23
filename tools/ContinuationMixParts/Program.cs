using System.Globalization;
using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

// ContinuationMixParts <model folder> <states.bin> <out.tsv> [threads = 4]
// The two inputs of the shown value (model.json, "logit-mix-1") for every state: the maximum of the search and the net value of the chosen move, for the
// narrow and the wide step, P_1..P_5 each. One line per state: index, then per P_n max24, child24, max64, child64 (the widths are those of the model).
// The runtime is used as it is: the formula is replaced by one that returns the net value alone, or switched off for the maximum. Where the maximum is 1
// the formula shows 1 whatever the move's value is, and 1 is written for both. States: 49 bytes, as for reliability-dump.
// Below normal priority; no time limit, so the values do not depend on the load of the PC.
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length < 3) { Console.Error.WriteLine("ContinuationMixParts <model folder> <states.bin> <out.tsv> [threads]"); return 2; }
System.Diagnostics.Process.GetCurrentProcess().PriorityClass = System.Diagnostics.ProcessPriorityClass.BelowNormal;
var search = ContinuationQueueRootSearch.Load(args[0]);
search.WarmUp();
var model = search.ShownValue ?? throw new InvalidDataException("the model has no shownValue");
int[] widths = [model.Beam, model.Wide?.Beam ?? throw new InvalidDataException("the model has no wide step")];
var display = search.DisplayFor(1) with { BudgetMilliseconds = 60_000, RootMonotone = ContinuationMonotone.None, Threads = args.Length > 3 ? int.Parse(args[3]) : 4, WidestBeam = 0 };
var child = widths.Select(w => ContinuationShownValue.Parse(new JsonObject
{
    ["formula"] = ContinuationShownValue.Formula, ["clip"] = 1e-9, ["beam"] = w, ["depth"] = model.Depth,
    ["coefficients"] = new JsonArray([.. Enumerable.Range(0, 5).Select(_ => (JsonNode)new JsonArray(0.0, 0.0, 1.0))]),
})).ToArray();
var formula = typeof(ContinuationQueueRootSearch).GetProperty(nameof(ContinuationQueueRootSearch.ShownValue))!;
var data = File.ReadAllBytes(args[1]);
if (data.Length % 49 != 0) throw new InvalidDataException("states: 49 bytes each");
using var output = new StreamWriter(args[2]);
for (var i = 0; i < data.Length / 49; i++)
{
    var d = data.AsSpan(49 * i, 49);
    var rows = new ushort[ContinuationValueConstants.RowCount];
    for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(d[(2 * y)..]);
    var request = new ContinuationRootRequest(rows, d[41], d[40] & 7, d[40] >= 8, [d[42], d[43], d[44], d[45], d[46]], [d[48]]);
    var values = new float[4][];
    for (var k = 0; k < 2; k++)
    {
        var options = display with { Beam = widths[k] };
        values[2 * k] = Values(options with { Mix = false });
        formula.SetValue(search, child[k]);
        values[2 * k + 1] = Values(options with { Mix = true });
    }
    output.WriteLine($"{i}\t" + string.Join('\t', Enumerable.Range(0, 5).SelectMany(n => values.Select(v => v[n].ToString("R")))));

    float[] Values(ContinuationSearchOptions o)
    {
        var p = search.Evaluate(request, o, CancellationToken.None).Mean;
        return [.. Enumerable.Range(1, 5).Select(n => (float)p[n])];
    }
}
return 0;
