using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;

namespace TetrioParity.Engine;

/// <summary>
/// A single, deterministic reducer is the ordering boundary for future capture,
/// recognition and input adapters. The mock drives it synchronously; a production
/// host can feed the same reducer from a bounded Channel.
/// </summary>
public sealed class AnalysisReducer
{
    private readonly CheckerboardParityAnalyzer _analyzer;
    private ParityEvaluation? _evaluation;
    private IReadOnlyList<CellKind> _nextQueue = Array.Empty<CellKind>();
    private double _boardConfidence;
    private double _nextConfidence;
    private InputSignal? _lastInput;
    private SyncState _syncState = SyncState.Mock;

    public AnalysisReducer(CheckerboardParityAnalyzer? analyzer = null)
    {
        _analyzer = analyzer ?? new CheckerboardParityAnalyzer();
    }

    public AnalysisSnapshot Reduce(RuntimeEvent runtimeEvent)
    {
        ArgumentNullException.ThrowIfNull(runtimeEvent);

        switch (runtimeEvent)
        {
            case BoardObserved boardObserved:
                _evaluation = _analyzer.Evaluate(boardObserved.Observation.Board);
                _boardConfidence = ClampConfidence(boardObserved.Observation.Confidence);
                break;

            case NextObserved nextObserved:
                _nextQueue = nextObserved.Observation.Pieces.ToArray();
                _nextConfidence = ClampConfidence(nextObserved.Observation.Confidence);
                break;

            case InputObserved inputObserved:
                _lastInput = inputObserved.Signal;
                break;

            case RuntimeSuspended:
                _syncState = SyncState.Suspended;
                break;
        }

        if (runtimeEvent is not RuntimeSuspended)
        {
            _syncState = ResolveSyncState();
        }

        return new AnalysisSnapshot(
            _evaluation?.Parity,
            _nextQueue,
            CombinedConfidence(),
            _syncState,
            _lastInput,
            runtimeEvent.TimestampTicks)
        {
            BoardAxisColumn = _evaluation?.AxisColumn,
            BoardReferenceRow = _evaluation?.ReferenceRow,
        };
    }

    private SyncState ResolveSyncState()
    {
        if (_evaluation is null)
        {
            return SyncState.Unsynced;
        }

        var confidence = CombinedConfidence();
        if (confidence < 0.70)
        {
            return SyncState.Recovering;
        }

        return SyncState.Mock;
    }

    private double CombinedConfidence()
    {
        if (_evaluation is null)
        {
            return 0;
        }

        return _nextQueue.Count == 0
            ? _boardConfidence
            : Math.Min(_boardConfidence, _nextConfidence);
    }

    private static double ClampConfidence(double value) => Math.Clamp(value, 0, 1);
}
