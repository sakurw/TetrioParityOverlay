using TetrioParity.ContinuationRuntime;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.OverlayRender;

/// <param name="Name">File name.</param>
/// <param name="Feature">The row is switched on.</param>
/// <param name="Tooltip">Also draw the tooltip.</param>
internal sealed record RenderState(string Name, ContinuationProbabilityTelemetry? Telemetry, bool Feature = true, bool Tooltip = false);

/// <summary>What the row can show. The texts come from the code of the app wherever it makes them.</summary>
internal static class States
{
    private const string Method = "候補32ずつ・先読み3 · Fp32 · 評価 1843";

    public static IEnumerable<RenderState> All()
    {
        yield return new("00-off", null, Feature: false);
        yield return new("01-waiting", null, Tooltip: true);
        yield return new("02-computing-bags", new(1, 1, 1, ContinuationProbabilityState.Computing, null) { BagHypotheses = 3 });
        yield return new("03-no-model", ContinuationProbabilityTelemetry.Unavailable(1, 1, 1, "モデルなし"), Tooltip: true);
        foreach (var (name, reason) in new[] { ("queue", "NEXT が 3 個見えるのを待機中"), ("bags", "袋の位置を確認中"), ("next", "NEXT変化 / 確定待ち"), ("failed", "継続確率の計算に失敗") })
            yield return new($"04-wait-{name}", ContinuationProbabilityTelemetry.Unavailable(1, 1, 1, reason));

        ContinuationProbabilities one = new(1, 1, 1, 1, 1), mid = new(1f, 0.98f, 0.91f, 0.73f, 0.44f), low = new(0.62f, 0.31f, 0.12f, 0.04f, 0f);
        yield return new("10-all-one", Trust(Done(one, High) with { Proven = [1, 2, 3], }, "PPPSS"), Tooltip: true);
        yield return new("11-mid-proven", Trust(Done(mid, Middle) with { Proven = [1] }, "PAARR"), Tooltip: true);
        yield return new("12-provisional", Trust(Done(mid, Middle) with { IsProvisional = true }, "SAARR"));
        yield return new("13-cut", Trust(Cut(Done(mid, Middle) with { Proven = [], Detail = Method + " · 時間切れ（途中までの値）", Elapsed = TimeSpan.FromMilliseconds(81.3) }), "ARRRR"), Tooltip: true);
        yield return new("14-low", Trust(Done(low, Low) with { Proven = [], SearchDeadEnds = 12 }, "RRRRA"));
        yield return new("15-dead-end", Done(default, Low) with { Proven = [1, 2, 3, 4, 5], IsDeadEnd = true, HoldUsed = true, Current = CellKind.T, BoardHeight = 9 }, Tooltip: true);
        yield return new("20-bags-hidden", Done(mid, Middle, 7) with { PMin = new(0.98f, 0.9f, 0.7f, 0.41f, 0.12f), PMax = new(1f, 1f, 0.97f, 0.9f, 0.71f), Proven = [] }, Tooltip: true);
        yield return new("21-bags-mean", Trust(Done(mid, Middle, 3) with { PMin = new(1f, 0.97f, 0.90f, 0.72f, 0.43f), PMax = new(1f, 0.98f, 0.92f, 0.74f, 0.45f), Proven = [1] }, "PAARR"));
        // every mark, every value at its widest, every metric and every line of the tooltip
        yield return new("30-longest", Trust(Done(mid, High with { PerBag = [High, High with { Within = [.. Enumerable.Repeat(0.6, 14)] }] }, 8) with
        {
            PMin = new(1f, 0.97f, 0.90f, 0.72f, 0.43f), PMax = new(1f, 0.98f, 0.92f, 0.74f, 0.45f), Proven = [1], HoldUsed = true, SearchDeadEnds = 3,
            Detail = Method + " · 時間切れ（途中までの値）", ModelId = "m6-run9-m94-final-evals41",
        }, "PRRRR"), Tooltip: true);
        yield return new("31-longest-one-bag", Trust(Done(one, High) with { Proven = [], HoldUsed = true, SearchDeadEnds = 3 }, "RRRRR"));
        yield return new("32-widest-row", Trust(Done(one, High, 8) with { Proven = [], HoldUsed = true, SearchDeadEnds = 3 }, "RRRRR"));
    }

    /// <summary>By reflection for the same reason as Trust: a build without the mark says 完了.</summary>
    private static ContinuationProbabilityTelemetry Cut(ContinuationProbabilityTelemetry telemetry)
    {
        var copy = telemetry with { };
        typeof(ContinuationProbabilityTelemetry).GetProperty("IsCut")?.SetValue(copy, true);
        return copy;
    }

    // values of m6_evals: at least n T-spins, attack, next kind, within k turns, large ones, use of the next T
    private static readonly ContinuationMetrics High = Values(1.0, 0.8, 0.97, 0.8), Middle = Values(0.88, 0.8, 0.93, 0.5), Low = Values(0.5, 0.3, 0.4, 0.1);

    private static ContinuationMetrics Values(double decay, double kind, double soon, double next) => new(
        [.. Enumerable.Range(1, 10).Select(n => Math.Pow(decay, n - 1))], [.. Enumerable.Range(1, 10).Select(n => 4.3 * n)],
        [0.04, 0.1, kind, 0.04], [.. Enumerable.Range(1, 14).Select(k => Math.Min(soon, k / 7.0 * soon))], [0.94, 0.88], next);

    private static ContinuationProbabilityTelemetry Done(ContinuationProbabilities p, ContinuationMetrics metrics, int bags = 1) =>
        new(1, 1, 1, ContinuationProbabilityState.Completed, null)
        {
            P = p, PMin = p, PMax = p, BagHypotheses = bags, Current = CellKind.S, BoardHeight = 6,
            Definition = QueueNetDefinition, ModelId = "m6-run9-m94", RulesId = ContinuationProver.RulesId, Detail = Method, Elapsed = TimeSpan.FromMilliseconds(63.4),
            ExtraMetrics = ContinuationMetricList.Create(metrics, p, p, null), MetricsNote = ContinuationMetricList.Note,
        };

    /// <summary>Definition does not use the search, so no net has to be loaded for it.</summary>
    private static string QueueNetDefinition { get; } = new QueueNetContinuationEvaluator(null!, _ => null!).Definition;

    /// <summary>
    /// Adds the reliability of P_1..P_5 when the build has it (docs/patches/reliability-20261223.patch): P proven, S settled, A approximate,
    /// R rough. By reflection, so that the tool builds with and without it.
    /// </summary>
    private static ContinuationProbabilityTelemetry Trust(ContinuationProbabilityTelemetry telemetry, string classes)
    {
        if (typeof(ContinuationProbabilityTelemetry).GetProperty("Reliability") is not { } property) return telemetry;
        var item = property.PropertyType.GetGenericArguments()[0];
        var kind = item.GetProperty("Class")!.PropertyType;
        var list = Array.CreateInstance(item, 5);
        for (var n = 1; n <= 5; n++)
        {
            double value = telemetry.P!.Value[n], width = classes[n - 1] switch { 'P' or 'S' => 0, 'A' => 0.03, _ => 0.18 };
            var name = classes[n - 1] switch { 'P' => "Proven", 'S' => "Settled", 'A' => "Approximate", _ => "Rough" };
            list.SetValue(Activator.CreateInstance(item, Enum.Parse(kind, name), Math.Max(0, value - width), Math.Min(1, value + width)), n - 1);
        }
        var copy = telemetry with { };
        property.SetValue(copy, list);
        return copy;
    }
}
