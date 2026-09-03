using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;

namespace TetrioParity.Core.Analysis;

/// <summary>
/// Recounts a locked board in an explicit parity frame without selecting an
/// axis or reference row from the terrain.
/// </summary>
public interface IFrameAwareParityAnalyzer
{
    /// <summary>Returns the detailed left/right recount for the frame.</summary>
    ParityAnalysis Analyze(BoardSnapshot board, ParityFrame frame);

    /// <summary>Returns raw differences ordered even-width side, odd-width side.</summary>
    PtVector AnalyzeRaw(BoardSnapshot board, ParityFrame frame);
}
