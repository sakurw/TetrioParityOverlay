using System.Diagnostics;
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
    private long _layoutRevision = -1;
    private long _lastLayoutSearchAtTicks = long.MinValue;
    private long _lastPublishedAtTicks = long.MinValue;
    private bool _lastLayoutSearchSucceeded;
    private bool _queueMatchedThisFrame;
    internal int LayoutSearchCount { get; private set; }

    // Scene geometry changes much less often than NEXT. Re-scan at 20 Hz so a
    // newly visible left board wins within 50 ms without doing a full-frame
    // connected-component search on every captured frame.
    internal static readonly long LayoutRefreshIntervalTicks =
        Math.Max(1, Stopwatch.Frequency / 20);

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
        _queueMatchedThisFrame = false;
        var observedSession = _state.GetSessionId();
        var result = ClassifyFrame(frame, cancellationToken);
        if (!cancellationToken.IsCancellationRequested)
            _state.ReportSceneFrame(frame.TimestampTicks, observedSession,
                _queueMatchedThisFrame || _lastLayoutSearchSucceeded);
        return result;
    }

    private ValueTask<NextObservation?> ClassifyFrame(CapturedFrame frame, CancellationToken cancellationToken)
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
        var layoutState = _state.GetLayoutState();
        if (layoutState.SessionId != sessionId)
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        SynchronizeLayoutRevision(layoutState.Revision);
        var layout = layoutState.Layout;
        var searchedThisFrame = false;
        var mustLocate = layout is null || !layout.MatchesFrame(frame.Width, frame.Height);
        var refreshDue = IsPeriodicRefreshDue(frame.TimestampTicks);
        if (refreshDue || (mustLocate && _failedFrames == 0))
        {
            searchedThisFrame = true;
            if (!TryRefreshLayout(pixels, frame.TimestampTicks, sessionId, out var refreshed))
            {
                if (mustLocate)
                {
                    _failedFrames++;
                    return ValueTask.FromResult<NextObservation?>(null);
                }
            }
            else
            {
                layout = refreshed;
            }
        }

        if (layout is null || !layout.MatchesFrame(frame.Width, frame.Height))
        {
            _failedFrames++;
            return ValueTask.FromResult<NextObservation?>(null);
        }

        Span<TetrominoKind> queue = stackalloc TetrominoKind[5];
        if (!TryClassifyQueue(pixels, layout, queue, out var confidence))
        {
            // A moved or replaced scene should recover on its first failed queue
            // frame. During a prolonged menu/animation, subsequent heavy searches
            // remain bounded by the periodic 50 ms cadence.
            if (!searchedThisFrame && _failedFrames == 0)
            {
                searchedThisFrame = true;
                if (TryRefreshLayout(
                        pixels,
                        frame.TimestampTicks,
                        sessionId,
                        out var refreshed) &&
                    TryClassifyQueue(pixels, refreshed, queue, out confidence))
                {
                    layout = refreshed;
                    goto QueueRecognized;
                }
            }

            _failedFrames++;
            return ValueTask.FromResult<NextObservation?>(null);
        }

QueueRecognized:
        _queueMatchedThisFrame = true;
        _failedFrames = 0;
        if (bootstrap.RestartPending)
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        var refreshUnchanged = _accepted.AsSpan().SequenceEqual(queue) && confidence >= 0.62f &&
            _lastPublishedAtTicks != long.MinValue &&
            frame.TimestampTicks - _lastPublishedAtTicks >= LayoutRefreshIntervalTicks;
        if (!ShouldAccept(queue, confidence) && !refreshUnchanged)
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        if (!_state.TryAcceptQueue(
                queue,
                sessionId,
                _layoutRevision,
                out var queueRevision))
        {
            return ValueTask.FromResult<NextObservation?>(null);
        }

        _accepted = queue.ToArray();
        _lastPublishedAtTicks = frame.TimestampTicks;
        _challenger = [];
        _challengerFrames = 0;

        var pieces = _accepted.Select(ToCellKind).ToArray();
        return ValueTask.FromResult<NextObservation?>(new NextObservation(
            pieces,
            confidence,
            frame.TimestampTicks,
            _classifier.Profile.ProfileId,
            queueRevision,
            sessionId,
            _layoutRevision,
            frame.CaptureCompletedAtTicks));
    }

    private void ResetForSession(long sessionId)
    {
        _sessionId = sessionId;
        _layoutRevision = -1;
        _lastLayoutSearchAtTicks = long.MinValue;
        _lastPublishedAtTicks = long.MinValue;
        _lastLayoutSearchSucceeded = false;
        LayoutSearchCount = 0;
        _accepted = [];
        _challenger = [];
        _challengerFrames = 0;
        _failedFrames = 0;
    }

    private void SynchronizeLayoutRevision(long layoutRevision)
    {
        if (_layoutRevision == layoutRevision)
        {
            return;
        }

        _layoutRevision = layoutRevision;
        _accepted = [];
        _challenger = [];
        _challengerFrames = 0;
        _failedFrames = 0;
    }

    private bool IsPeriodicRefreshDue(long frameTimestampTicks)
    {
        if (_lastLayoutSearchAtTicks == long.MinValue ||
            frameTimestampTicks < _lastLayoutSearchAtTicks)
        {
            return true;
        }

        return frameTimestampTicks - _lastLayoutSearchAtTicks >=
            LayoutRefreshIntervalTicks;
    }

    private bool TryRefreshLayout(
        BgraFrame pixels,
        long frameTimestampTicks,
        long sessionId,
        out TetrioScreenLayout layout)
    {
        _lastLayoutSearchAtTicks = frameTimestampTicks;
        _lastLayoutSearchSucceeded = false;
        LayoutSearchCount++;
        if (!_locator.TryLocate(pixels, out var candidate, _state.GetManualBoardRegion()) || candidate is null ||
            !_state.TrySetLayout(
                candidate,
                sessionId,
                out var effectiveLayout,
                out var layoutRevision,
                out _))
        {
            layout = null!;
            return false;
        }

        SynchronizeLayoutRevision(layoutRevision);
        _lastLayoutSearchSucceeded = true;
        layout = effectiveLayout;
        return true;
    }

    private bool TryClassifyQueue(
        BgraFrame pixels,
        TetrioScreenLayout layout,
        Span<TetrominoKind> queue,
        out float confidence)
    {
        confidence = 1f;
        if (layout.NextSlots.Count != queue.Length)
        {
            return false;
        }

        for (var index = 0; index < layout.NextSlots.Count; index++)
        {
            var result = _classifier.ClassifyRoi(pixels, layout.NextSlots[index]);
            if (!result.IsAccepted)
            {
                return false;
            }

            queue[index] = result.Kind;
            confidence = MathF.Min(confidence, result.Confidence);
        }

        return true;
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
