using TetrioParity.Search.Evaluation;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

public sealed record ImmediateTSpinClearDiagnostics(int ClearCount, TSpinStageCounters Stages,
    int CandidateRetained, int CandidateDisplayed);

/// <summary>Logical source-plan counts; shared geometry is searched only once.</summary>
public sealed record ImmediateTSpinSourceDiagnostics(PieceFlowHoldAction Source, int SourcePlans,
    TSpinStageCounters? Stages, int CandidateRetained, int CandidateDisplayed,
    IReadOnlyList<ImmediateTSpinClearDiagnostics> ByClearCount);

public sealed record ImmediateTSpinDiagnostics(bool IsComplete,
    IReadOnlyList<ImmediateTSpinSourceDiagnostics> Sources)
{
    public int SourcePlans => Sources.Sum(source => source.SourcePlans);
    public static ImmediateTSpinDiagnostics NotStarted { get; } = new(false, []);

    /// <summary>Compact detail/structured-log view; not emitted on every progress slice.</summary>
    public string Describe() => string.Join("; ", Sources.Select(source =>
        $"{source.Source}:plans={source.SourcePlans},locks={source.Stages?.ReachableLocks.ToString() ?? "?"}," +
        $"rotation={source.Stages?.RotationEndedLocks.ToString() ?? "?"},spin={source.Stages?.SpinValid.ToString() ?? "?"}," +
        $"clear={source.Stages?.ClearValid.ToString() ?? "?"},parity={source.Stages?.ParityEvaluated.ToString() ?? "?"}," +
        $"retained={source.CandidateRetained},displayed={source.CandidateDisplayed}," +
        "by-clear=[" + string.Join("/", source.ByClearCount.Select(item =>
            $"{item.ClearCount}:locks={item.Stages.ReachableLocks},rotation={item.Stages.RotationEndedLocks}," +
            $"spin={item.Stages.SpinValid},clear={item.Stages.ClearValid},parity={item.Stages.ParityEvaluated}," +
            $"retained={item.CandidateRetained},displayed={item.CandidateDisplayed}")) + "]"));
}

internal static class ImmediateTSpinDiagnosticProjection
{
    internal static ImmediateTSpinDiagnostics Create(SameCurrentTSpinSearchResult? evaluation,
        IReadOnlyList<PieceFlowHoldAction> actions, IEnumerable<RankedTerminalPath> retained,
        IReadOnlyList<RankedFirstMove> displayed, bool complete)
    {
        var immediate = retained.Where(path => path.Construction.ActualTotalPieceCount == 1).ToArray();
        return new(complete && (evaluation?.IsComplete ?? true), Array.AsReadOnly(actions.Select(action =>
        {
            var paths = immediate.Where(path => path.Construction.Steps[0].HoldAction == action).ToArray();
            var shown = displayed.Where(move => move.BestPath.Construction.ActualTotalPieceCount == 1 &&
                move.BestPath.Construction.Steps[0].HoldAction == action).ToArray();
            return new ImmediateTSpinSourceDiagnostics(action, 1, evaluation?.StageCounters,
                paths.Length, shown.Length, Array.AsReadOnly((evaluation?.ClearStageCounters ?? [])
                    .Select(count => new ImmediateTSpinClearDiagnostics(count.ClearCount, count.Stages,
                        paths.Count(path => path.Construction.ActualClearCount == count.ClearCount),
                        shown.Count(move => move.BestPath.Construction.ActualClearCount == count.ClearCount))).ToArray()));
        }).ToArray()));
    }
}
