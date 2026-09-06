using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Planning;

/// <summary>Known-plan exhaustion and full movement/HOLD scope are distinct facts.</summary>
public sealed record TwoPieceExactDiagnostics(int Plans, long CompletedPlans, bool KnownPlansExhausted,
    bool IsComplete, long WorkItems, long ReachabilityCalls, long CacheHits, long ReachableStates,
    long SetupLocks, long IntermediateClearPrunes, long TerminalLocks, long RotationEnded,
    long SpinValid, long ClearValid, long ParityEvaluated, long EmittedCandidates, TimeSpan Elapsed)
{
    internal static TwoPieceExactDiagnostics? Create(TwoPieceExactLayer? layer) => layer is null ? null : new(
        layer.PlanCount, layer.CompletedPlans, layer.IsComplete,
        layer.IsComplete && layer.FlowAnalysis.Status != PieceFlowAnalysisStatus.Incomplete,
        layer.States, layer.ReachabilityCalls, layer.CacheHits, layer.ReachableStates,
        layer.SetupLocks, layer.IntermediateClearPrunes, layer.TerminalLocks, layer.RotationEnded,
        layer.SpinValid, layer.ClearValid, layer.ParityEvaluated, layer.EmittedCandidates, layer.Elapsed);

    internal static SearchLayerMetrics ProjectLayer(TwoPieceExactLayer layer) => new(2, layer.PlanCount,
        0, null, 0, 0, layer.SetupLocks - layer.IntermediateClearPrunes - layer.InvalidSetupPrunes,
        layer.OrderedVerifications, layer.ClearValid, layer.ExactParityCandidates, layer.DistinctFirstMoves,
        layer.CacheHits, null, 0, layer.Elapsed,
        layer.IsComplete && layer.FlowAnalysis.Status != PieceFlowAnalysisStatus.Incomplete);
}
