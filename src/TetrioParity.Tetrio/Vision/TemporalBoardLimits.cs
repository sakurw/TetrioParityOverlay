using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

internal static class TemporalBoardLimits
{
    internal const int Columns = 10;
    internal const int Rows = 20;
    internal const int CellCount = Columns * Rows;
    internal const int MaxRecoveryDepth = 3;
    internal const int MaxRecoveryStates = 8192;
    internal const int MaxRawHistoryFrames = 360;
    internal const int MaxInferenceJournalEntries = 64;
    internal const int MaxUnresolvedFramesBeforeRebootstrap = 8;
    internal const int RebootstrapConsensusFrames = 3;
    internal const int MaxRebootstrapPendingLocks = 16;
    internal const int MaxGarbageRiseRows = Rows - 1;
    internal const int TransientSinglePieceTopBandRows = 6;
    internal const int MaxBootstrapBoardHypotheses = 256;

    internal static readonly IReadOnlyDictionary<TetrominoKind, (int X, int Y)[][]> Orientations =
        CreateOrientations();

    internal static readonly long UnknownHoldQueueWindowTicks =
        (long)(Stopwatch.Frequency * 0.075);
    internal static readonly long MinimumUnresolvedDurationTicks =
        (long)(Stopwatch.Frequency * 0.05);
    internal static readonly long MaxRecoverySearchDurationTicks =
        (long)(Stopwatch.Frequency * 0.035);
}
