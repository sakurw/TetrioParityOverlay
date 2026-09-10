using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Planning;
using TetrioParity.Tracking;
using TetrioParity.Tetrio.Vision;

namespace TetrioParity.Desktop.Live;

/// <summary>Serialized application state. Components share this object; the view receives immutable projections.</summary>
internal sealed class LiveAnalysisRuntime
{
    internal RealtimeAnalysisHost? LiveHost;
    internal IInputSource? LiveInputSource;
    internal BoardSnapshot Board = new();
    internal AnalysisSnapshot? Snapshot;
    internal DeterministicBoardTracker? BoardTracker;
    internal CausalPieceFlowHistory? PieceFlowHistory;
    internal long LastCommittedBoardAtTicks = long.MinValue;
    internal CheckerboardParityAnalyzer? ParityAnalyzer;
    internal AuthoritativeBoardCommitGate? BoardCommitGate;
    internal TetrioVisionSessionState? VisionSessionState;
    internal long LiveVisionSessionId;
    internal long LiveLayoutRevision;
    internal long LastGameEpochBoundaryAtTicks = long.MinValue;
    internal long LiveResetAtTicks = long.MinValue;
    internal double LiveBoardConfidence;
    internal double LiveNextConfidence;
    internal IReadOnlyList<CellKind> LiveNextQueue = Array.Empty<CellKind>();
    internal long LastAcceptedNextForDecisionTicks = long.MinValue;
    internal bool HistoryReseedPending;
    internal bool HistoryReseedResetsPieceFlow = true;
    internal LatestDecisionAnalysisCoordinator? DecisionCoordinator;
    internal AuthoritativeSearchLock? LastDecisionLockBoundary;
    internal readonly ICommittedTerrainTransitionAnalyzer CommittedTerrainTransitionAnalyzer = new CommittedTerrainTransitionAnalyzer();
    internal string BoardPipeline = "未接続";
    internal string InputPipeline = "未接続";
    internal string NextConfidence = "—";
    internal string Status = "未接続";
    internal string Description = "";
}

internal sealed record LiveSearchConfiguration(int MaxTotalPieces, PersistentSearchOptions Options, int MinimumLineClearCount = 0);

internal sealed record LiveViewState(BoardSnapshot Board, AnalysisSnapshot? Analysis, CausalPieceFlowSnapshot? PieceFlow,
    string BoardPipeline, string InputPipeline, string NextConfidence, string Status, string Description)
{
    internal static LiveViewState From(LiveAnalysisRuntime state) => new(state.Board, state.Snapshot,
        state.PieceFlowHistory?.Snapshot, state.BoardPipeline, state.InputPipeline, state.NextConfidence, state.Status, state.Description);
}
