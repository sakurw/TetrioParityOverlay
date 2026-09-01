using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Vision;

public sealed class TetrioNextQueueRecognizer : IPieceClassifier
{
    private readonly ColorPieceClassifier _classifier;
    private readonly TetrioLayoutLocator _locator;
    private readonly TetrioVisionSessionState _state;
    private TetrominoKind[] _accepted = [];
    private TetrominoKind[] _challenger = [];
    private int _challengerFrames;
    private int _failedFrames;
    private long _sessionId;

    public TetrioNextQueueRecognizer(
        ColorPieceClassifier classifier,
        TetrioVisionSessionState state)
    {
        _classifier = classifier ?? throw new ArgumentNullException(nameof(classifier));
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _locator = new TetrioLayoutLocator(classifier);
    }

    public ValueTask<NextObservation?> ClassifyNextAsync(
        CapturedFrame frame,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var sessionId = _state.GetSessionId();
        if (_sessionId != sessionId)
        {
            ResetForSession(sessionId);
        }

        var bootstrap = _state.GetBootstrapState(sessionId);
        if (!bootstrap.IsCurrentSession || frame.TimestampTicks < bootstrap.RestartAtTicks)
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        var pixels = new BgraFrame(frame.Bgra32.Span, frame.Width, frame.Height, frame.Stride);
        var layout = _state.GetLayout();
        if (layout is null || !layout.MatchesFrame(frame.Width, frame.Height) || _failedFrames >= 12)
        {
            if (!_locator.TryLocate(pixels, out layout) || layout is null)
            {
                _failedFrames++;
                return ValueTask.FromResult<NextObservation?>(null);
            }

            if (!_state.TrySetLayout(layout, sessionId))
            {
                return ValueTask.FromResult<NextObservation?>(null);
            }

            _failedFrames = 0;
        }

        Span<TetrominoKind> queue = stackalloc TetrominoKind[5];
        var confidence = 1f;
        for (var index = 0; index < layout.NextSlots.Count; index++)
        {
            var result = _classifier.ClassifyRoi(pixels, layout.NextSlots[index]);
            if (!result.IsAccepted)
            {
                _failedFrames++;
                return ValueTask.FromResult<NextObservation?>(null);
            }

            queue[index] = result.Kind;
            confidence = MathF.Min(confidence, result.Confidence);
        }

        _failedFrames = 0;
        if (bootstrap.RestartPending)
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        if (!ShouldAccept(queue, confidence))
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        if (!_state.TryAcceptQueue(queue, sessionId, out var queueRevision))
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        _accepted = queue.ToArray();
        _challenger = [];
        _challengerFrames = 0;

        var pieces = _accepted.Select(ToCellKind).ToArray();
        return ValueTask.FromResult<NextObservation?>(new NextObservation(
            pieces,
            confidence,
            frame.TimestampTicks,
            _classifier.Profile.ProfileId,
            queueRevision,
            sessionId));
    }

    private void ResetForSession(long sessionId)
    {
        _sessionId = sessionId;
        _accepted = [];
        _challenger = [];
        _challengerFrames = 0;
        _failedFrames = 0;
    }

    private bool ShouldAccept(ReadOnlySpan<TetrominoKind> queue, float confidence)
    {
        if (_accepted.Length == 0)
        {
            if (confidence >= 0.68f)
            {
                return true;
            }

            if (!_challenger.AsSpan().SequenceEqual(queue))
            {
                _challenger = queue.ToArray();
                _challengerFrames = 1;
                return false;
            }

            return ++_challengerFrames >= 2 && confidence >= 0.62f;
        }

        if (queue.SequenceEqual(_accepted))
        {
            _challenger = [];
            _challengerFrames = 0;
            return false;
        }

        var isSingleShift = _accepted.AsSpan(1, 4).SequenceEqual(queue[..4]);
        if (isSingleShift && confidence >= 0.68f)
        {
            return true;
        }

        if (!_challenger.AsSpan().SequenceEqual(queue))
        {
            _challenger = queue.ToArray();
            _challengerFrames = 1;
            return false;
        }

        _challengerFrames++;
        return _challengerFrames >= 2 && confidence >= 0.66f;
    }

    private static CellKind ToCellKind(TetrominoKind kind) => kind switch
    {
        TetrominoKind.I => CellKind.I,
        TetrominoKind.J => CellKind.J,
        TetrominoKind.L => CellKind.L,
        TetrominoKind.O => CellKind.O,
        TetrominoKind.S => CellKind.S,
        TetrominoKind.T => CellKind.T,
        TetrominoKind.Z => CellKind.Z,
        _ => CellKind.Empty,
    };
}
