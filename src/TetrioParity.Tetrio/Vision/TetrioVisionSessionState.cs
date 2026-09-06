using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Vision;

public sealed class TetrioVisionSessionState
{
    private const int LayoutChangeConfirmationCount = 3;

    private readonly object _gate = new();
    private readonly VisionSceneContinuityTracker _sceneContinuity = new();

    public VisionSceneContinuity GetSceneContinuity()
    { lock (_gate) return _sceneContinuity.Snapshot(_sessionId, _layoutRevision); }

    internal void ReportSceneFrame(long timestampTicks, long expectedSessionId, bool hasGameplayLayout)
    {
        lock (_gate)
        {
            if (expectedSessionId == _sessionId && timestampTicks >= _restartAtTicks)
                _sceneContinuity.Observe(timestampTicks, _sessionId, _layoutRevision, hasGameplayLayout);
        }
    }
    private ManualBoardRegion? _manualBoardRegion;

    public ManualBoardRegion? GetManualBoardRegion() { lock (_gate) return _manualBoardRegion; }

    public long SetManualBoardRegion(ManualBoardRegion? region, long notBeforeTicks = long.MinValue)
    {
        region?.Validate();
        lock (_gate)
        {
            _manualBoardRegion = region;
            var session = Reset(); // New geometry cannot inherit the old board or player's flow.
            _restartAtTicks = notBeforeTicks;
            return session;
        }
    }
    private CellKind? _knownCurrent;
    private long _knownCurrentAt = long.MinValue;
    private long _knownCurrentSession;
    private long _knownCurrentLayout;

    public void PublishKnownCurrent(CellKind? kind, long timestampTicks, long sessionId)
    {
        lock (_gate)
        {
            if (sessionId != _sessionId || timestampTicks < _knownCurrentAt && _knownCurrentSession == sessionId) return;
            _knownCurrent = kind;
            _knownCurrentAt = timestampTicks;
            _knownCurrentSession = sessionId;
            _knownCurrentLayout = _layoutRevision;
        }
    }

    internal TetrominoKind GetKnownCurrent(long frameTimestampTicks, long sessionId)
    {
        lock (_gate)
        {
            if (sessionId != _sessionId || sessionId != _knownCurrentSession ||
                _knownCurrentLayout != _layoutRevision || frameTimestampTicks < _knownCurrentAt)
                return TetrominoKind.Unknown;
            return _knownCurrent switch
            {
                CellKind.I => TetrominoKind.I, CellKind.O => TetrominoKind.O,
                CellKind.T => TetrominoKind.T, CellKind.S => TetrominoKind.S,
                CellKind.Z => TetrominoKind.Z, CellKind.J => TetrominoKind.J,
                CellKind.L => TetrominoKind.L, _ => TetrominoKind.Unknown,
            };
        }
    }
    private readonly Queue<InputBoundary> _inputBoundaries = new();
    private readonly Queue<InputBoundary> _tentativeRestartBoundaries = new();
    private readonly Queue<BoardFrameEvidence> _boardFrameEvidence = new();
    private TetrioScreenLayout? _layout;
    private TetrioScreenLayout? _pendingLayoutChange;
    private int _pendingLayoutChangeFrames;
    private long _layoutRevision;
    private long _samplingGeometryRevision;
    private TetrominoKind[] _nextQueue = [];
    private long _queueRevision;
    private long _sessionId = 1;
    private bool _restartBootstrapPending;
    private bool _restartFirstLockPending;
    private bool _restartInputReady;
    private int _restartReadyFrameCount;
    private long _restartLastReadinessTimestamp = long.MinValue;
    private long _restartRejectedInputAtTicks = long.MinValue;
    private long _restartLastRecoveryFrameTimestamp = long.MinValue;
    private int _restartRejectedInputFrames;
    private bool _postRestartVisualQuarantine;
    private bool _knownEmptyBoard;
    private long _restartAtTicks = long.MinValue;
    private long _nextBoundaryId;
    private long _nextCaptureSequence;
    private CellKind[]? _latestVisibleCells;
    private CellKind[]? _preRestartVisibleCells;

    public long GetSessionId()
    {
        lock (_gate)
        {
            return _sessionId;
        }
    }

    public TetrioScreenLayout? GetLayout()
    {
        lock (_gate)
        {
            return _layout;
        }
    }

    public bool IsCurrentObservationContext(long sessionId, long layoutRevision, long timestampTicks)
    {
        lock (_gate)
        {
            return sessionId == _sessionId && layoutRevision == _layoutRevision &&
                timestampTicks >= _restartAtTicks;
        }
    }

    internal VisionLayoutState GetLayoutState()
    {
        lock (_gate)
        {
            return new VisionLayoutState(
                _layout,
                _layoutRevision,
                _samplingGeometryRevision,
                _sessionId);
        }
    }

    public void SetLayout(TetrioScreenLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        lock (_gate)
        {
            if (_manualBoardRegion is { } manual &&
                (!manual.MatchesFrame(layout.FrameWidth, layout.FrameHeight) || layout.Board != manual.Board)) return;
            ClearPendingLayoutChange();
            SetLayoutCore(layout);
        }
    }

    internal bool TrySetLayout(
        TetrioScreenLayout layout,
        long expectedSessionId,
        out TetrioScreenLayout effectiveLayout,
        out long layoutRevision,
        out bool changed)
    {
        ArgumentNullException.ThrowIfNull(layout);
        lock (_gate)
        {
            if (_sessionId != expectedSessionId || _manualBoardRegion is { } manual &&
                (!manual.MatchesFrame(layout.FrameWidth, layout.FrameHeight) || layout.Board != manual.Board))
            {
                effectiveLayout = layout;
                layoutRevision = _layoutRevision;
                changed = false;
                return false;
            }

            changed = TrySetObservedLayoutCore(layout);
            effectiveLayout = _layout!;
            layoutRevision = _layoutRevision;
            return true;
        }
    }

    private bool TrySetObservedLayoutCore(TetrioScreenLayout layout)
    {
        if (_layout is null ||
            (IsEquivalentLayout(_layout, layout) && SamplingGeometryIsClose(_layout, layout)))
        {
            ClearPendingLayoutChange();
            return SetLayoutCore(layout);
        }

        // Apply the same confirmation to cell-sized sampling shifts within one
        // playfield. Identity equivalence alone does not prove cell alignment:
        // immediately accepting it can shift all 200 samples and lose history.
        // A single grid search can momentarily lock on to an internal grid or
        // another player's field while NEXT is animating. Do not destroy board,
        // NEXT and CURRENT lineage until the same distinct leftmost field has
        // been found in three independent layout searches.
        if (_pendingLayoutChange is null ||
            !IsEquivalentLayout(_pendingLayoutChange, layout) ||
            !SamplingGeometryIsClose(_pendingLayoutChange, layout))
        {
            _pendingLayoutChange = layout;
            _pendingLayoutChangeFrames = 1;
            return false;
        }

        _pendingLayoutChange = layout;
        _pendingLayoutChangeFrames++;
        if (_pendingLayoutChangeFrames < LayoutChangeConfirmationCount)
        {
            return false;
        }

        ClearPendingLayoutChange();
        return SetLayoutCore(layout);
    }

    private void ClearPendingLayoutChange()
    {
        _pendingLayoutChange = null;
        _pendingLayoutChangeFrames = 0;
    }

    private static bool SamplingGeometryIsClose(TetrioScreenLayout left, TetrioScreenLayout right)
    {
        var tolerance = MathF.Max(1.5f, MathF.Min(left.CellSize, right.CellSize) * 0.15f);
        return Math.Abs(left.Board.X - right.Board.X) <= tolerance &&
            Math.Abs(left.Board.Y - right.Board.Y) <= tolerance &&
            Math.Abs(left.Board.Right - right.Board.Right) <= tolerance &&
            Math.Abs(left.Board.Bottom - right.Board.Bottom) <= tolerance;
    }

    private bool SetLayoutCore(TetrioScreenLayout layout)
    {
        var previous = _layout;
        if (previous is not null && IsEquivalentLayout(previous, layout))
        {
            // The same playfield can alternate between a board+NEXT detection and
            // an independently proven board-only detection while NEXT animates.
            // That is a capability change, not a player/layout change, so keep the
            // visual lineage and retain (or acquire) the usable NEXT rectangles.
            var hasCompleteNextGeometry = layout.NextSlots.Count == 5;
            var upgradesBoardOnlyLayout = previous.NextSlots.Count == 0;
            if (hasCompleteNextGeometry &&
                (upgradesBoardOnlyLayout || layout.Confidence >= previous.Confidence))
            {
                // A complete re-detection carries a coherent board+NEXT geometry.
                // Refresh the sampling rectangles without advancing the identity
                // revision or clearing queue lineage. Keeping the old rectangles
                // after accepting up to sub-cell refinement drift can otherwise
                // sample grid boundaries instead of cell centres.
                var boardSamplingGeometryChanged =
                    previous.Board != layout.Board;
                _layout = layout;
                if (boardSamplingGeometryChanged)
                {
                    // Identity remains stable, but cells sampled with the old
                    // rectangles cannot be consumed under the refined geometry.
                    _samplingGeometryRevision++;
                    _boardFrameEvidence.Clear();
                    _latestVisibleCells = null;
                }
            }

            return false;
        }

        _layout = layout;
        _layoutRevision++;
        _samplingGeometryRevision++;
        _boardFrameEvidence.Clear();
        _latestVisibleCells = null;

        if (previous is not null)
        {
            // A geometry change can also mean that the selected player changed.
            // Never carry queue or input lineage from the old board into the new one.
            _nextQueue = [];
            _queueRevision++;
            _inputBoundaries.Clear();
            _tentativeRestartBoundaries.Clear();
        }

        return true;
    }

    private static bool IsEquivalentLayout(
        TetrioScreenLayout left,
        TetrioScreenLayout right)
    {
        if (!left.MatchesFrame(right.FrameWidth, right.FrameHeight) ||
            left.Board.Width <= 0 ||
            right.Board.Width <= 0)
        {
            return false;
        }

        var maximumCellSize = MathF.Max(left.CellSize, right.CellSize);

        // Keep this identity threshold aligned with TetrioLayoutLocator's
        // duplicate suppression. NEXT-derived and grid-only refinements of the
        // same 10x20 field can legitimately disagree by a fraction of one cell.
        // Treating that measurement jitter as a player switch cleared the queue
        // lineage and repeatedly made CURRENT unknown. A genuinely different
        // side-by-side field is many cells away and remains a hard revision
        // boundary.
        var positionTolerance = MathF.Max(2f, maximumCellSize * 2.0f);
        var cellSizeTolerance = MathF.Max(0.75f, maximumCellSize * 0.25f);
        if (MathF.Abs(left.CellSize - right.CellSize) > cellSizeTolerance ||
            MathF.Abs(left.Board.X - right.Board.X) > positionTolerance ||
            MathF.Abs(left.Board.Y - right.Board.Y) > positionTolerance)
        {
            return false;
        }

        // NEXT rectangles are deliberately excluded. A board-only locator result
        // has no NEXT slots, and transient NEXT animation must not make the same
        // board appear to be a different player. The previously accepted full
        // layout remains in use unless a board-only layout is upgraded to full.
        return true;
    }

    public (TetrominoKind[] Queue, long Revision, long SessionId) GetQueueState()
    {
        lock (_gate)
        {
            return ((TetrominoKind[])_nextQueue.Clone(), _queueRevision, _sessionId);
        }
    }

    internal bool TryGetQueueState(
        long expectedSessionId,
        long expectedLayoutRevision,
        out TetrominoKind[] queue,
        out long queueRevision)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                _layoutRevision != expectedLayoutRevision)
            {
                queue = [];
                queueRevision = _queueRevision;
                return false;
            }

            queue = (TetrominoKind[])_nextQueue.Clone();
            queueRevision = _queueRevision;
            return true;
        }
    }

    internal long AcceptQueue(ReadOnlySpan<TetrominoKind> queue)
    {
        lock (_gate)
        {
            return UpdateQueueCore(queue);
        }
    }

    internal bool TryAcceptQueue(
        ReadOnlySpan<TetrominoKind> queue,
        long expectedSessionId,
        out long queueRevision)
    {
        lock (_gate)
        {
            return TryAcceptQueueCore(
                queue,
                expectedSessionId,
                _layoutRevision,
                out queueRevision);
        }
    }

    internal bool TryAcceptQueue(
        ReadOnlySpan<TetrominoKind> queue,
        long expectedSessionId,
        long expectedLayoutRevision,
        out long queueRevision)
    {
        lock (_gate)
        {
            return TryAcceptQueueCore(
                queue,
                expectedSessionId,
                expectedLayoutRevision,
                out queueRevision);
        }
    }

    private bool TryAcceptQueueCore(
        ReadOnlySpan<TetrominoKind> queue,
        long expectedSessionId,
        long expectedLayoutRevision,
        out long queueRevision)
    {
        if (_sessionId != expectedSessionId ||
            _layoutRevision != expectedLayoutRevision ||
            _restartBootstrapPending)
        {
            queueRevision = _queueRevision;
            return false;
        }

        queueRevision = UpdateQueueCore(queue);
        return true;
    }

    private long UpdateQueueCore(ReadOnlySpan<TetrominoKind> queue)
    {
        if (_queueRevision == 0 || !queue.SequenceEqual(_nextQueue))
        {
            _nextQueue = queue.ToArray();
            _queueRevision++;
        }
        return _queueRevision;
    }

    public bool ObserveInput(InputSignal signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.IsRepeat) return false;
        if (signal.Transition != KeyTransition.Down ||
            signal.Action is not (GameAction.HardDrop or GameAction.Hold))
        {
            return true;
        }

        lock (_gate)
        {
            if (signal.TimestampTicks < _restartAtTicks) return false;
            if (_restartBootstrapPending && !_restartInputReady)
            {
                // Retry animations can still receive keyboard callbacks while the
                // game ignores them. Keep each callback tentative: it becomes a real
                // visual boundary only after fresh pixels prove a legal lock from the
                // authoritative empty V1.
                _tentativeRestartBoundaries.Enqueue(new InputBoundary(
                    ++_nextBoundaryId,
                    signal.Action,
                    signal.TimestampTicks));
                if (_restartRejectedInputAtTicks == long.MinValue)
                {
                    _restartRejectedInputAtTicks = signal.TimestampTicks;
                    _restartLastRecoveryFrameTimestamp = long.MinValue;
                    _restartRejectedInputFrames = 0;
                }

                while (_tentativeRestartBoundaries.Count > 256)
                {
                    _tentativeRestartBoundaries.Dequeue();
                }

                return false;
            }

            _inputBoundaries.Enqueue(new InputBoundary(
                ++_nextBoundaryId,
                signal.Action,
                signal.TimestampTicks));
            if (_restartBootstrapPending && signal.Action == GameAction.HardDrop)
            {
                // Retry is already the authoritative empty-board boundary. If the
                // player locks before an empty render is captured, retain the input
                // and recover that first placement directly from empty V1.
                _restartFirstLockPending = true;
            }

            while (_inputBoundaries.Count > 256)
            {
                _inputBoundaries.Dequeue();
            }

            return true;
        }
    }

    internal bool TryUpdateRestartInputReadiness(
        bool isReadyFrame,
        long frameTimestampTicks,
        long expectedSessionId)
    {
        lock (_gate)
        {
            return UpdateRestartInputReadinessCore(
                isReadyFrame,
                frameTimestampTicks,
                expectedSessionId);
        }
    }

    internal bool TryUpdateRestartInputReadiness(
        ReadOnlySpan<CellKind> cells,
        double confidence,
        long frameTimestampTicks,
        long expectedSessionId)
    {
        var layoutState = GetLayoutState();
        return TryUpdateRestartInputReadiness(
            cells,
            confidence,
            frameTimestampTicks,
            expectedSessionId,
            layoutState.SamplingGeometryRevision);
    }

    internal bool TryUpdateRestartInputReadiness(
        ReadOnlySpan<CellKind> cells,
        double confidence,
        long frameTimestampTicks,
        long expectedSessionId,
        long expectedSamplingGeometryRevision)
    {
        if (cells.Length != 200)
        {
            throw new ArgumentException("Expected 200 visible board cells.", nameof(cells));
        }

        var isReadyFrame = confidence >= 0.70 &&
            TetrioBoardRecognizer.IsKnownEmptyRestartFrame(cells);
        var isUnambiguouslyEmpty = true;
        foreach (var cell in cells)
        {
            if (cell != CellKind.Empty)
            {
                isUnambiguouslyEmpty = false;
                break;
            }
        }

        lock (_gate)
        {
            if (_samplingGeometryRevision != expectedSamplingGeometryRevision)
            {
                return false;
            }

            var differsFromPreRestart = _preRestartVisibleCells is null ||
                !_preRestartVisibleCells.AsSpan().SequenceEqual(cells);
            return UpdateRestartInputReadinessCore(
                isReadyFrame && (isUnambiguouslyEmpty || differsFromPreRestart),
                frameTimestampTicks,
                expectedSessionId);
        }
    }

    private bool UpdateRestartInputReadinessCore(
        bool isReadyFrame,
        long frameTimestampTicks,
        long expectedSessionId)
    {
        if (_sessionId != expectedSessionId ||
            !_restartBootstrapPending ||
            _restartFirstLockPending ||
            frameTimestampTicks < _restartAtTicks)
        {
            return false;
        }

        if (frameTimestampTicks <= _restartLastReadinessTimestamp)
        {
            return _restartInputReady;
        }

        _restartLastReadinessTimestamp = frameTimestampTicks;
        _restartReadyFrameCount = isReadyFrame
            ? _restartReadyFrameCount + 1
            : 0;
        _restartInputReady = _restartReadyFrameCount >= 2;
        if (_restartInputReady)
        {
            ResetTentativeRestartInputTracking();
        }

        return _restartInputReady;
    }

    internal bool TryPromoteTentativeRestartBoundaries(
        ReadOnlySpan<CellKind> cells,
        double confidence,
        long frameTimestampTicks,
        long expectedSessionId)
    {
        if (cells.Length != 200)
        {
            throw new ArgumentException("Expected 200 visible board cells.", nameof(cells));
        }

        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                !_restartBootstrapPending ||
                _restartFirstLockPending ||
                _restartInputReady ||
                confidence < 0.70 ||
                frameTimestampTicks < _restartAtTicks ||
                TetrioBoardRecognizer.IsKnownEmptyRestartFrame(cells))
            {
                return false;
            }

            InputBoundary? provenLock = null;
            foreach (var boundary in _tentativeRestartBoundaries)
            {
                if (boundary.TimestampTicks > frameTimestampTicks)
                {
                    break;
                }

                if (boundary.Action == GameAction.HardDrop)
                {
                    // Only the newest eligible Hard Drop can have produced this
                    // first visible placement. Older Retry-animation callbacks remain
                    // unproven and must never become extra lock boundaries.
                    provenLock = boundary;
                }
            }

            if (provenLock is null || !LooksLikeFreshFirstPlacement(cells))
            {
                return false;
            }

            while (_tentativeRestartBoundaries.Count > 0)
            {
                var boundary = _tentativeRestartBoundaries.Dequeue();
                if (boundary.Id == provenLock.Value.Id ||
                    boundary.TimestampTicks > frameTimestampTicks)
                {
                    _inputBoundaries.Enqueue(boundary);
                }
            }

            while (_inputBoundaries.Count > 256)
            {
                _inputBoundaries.Dequeue();
            }

            _restartFirstLockPending = true;
            ResetTentativeRestartInputTracking();
            return true;
        }
    }

    internal bool ShouldQuarantinePostRestartBoard(
        ReadOnlySpan<CellKind> cells,
        long expectedSessionId)
    {
        if (cells.Length != 200)
        {
            throw new ArgumentException("Expected 200 visible board cells.", nameof(cells));
        }

        lock (_gate)
        {
            if (_sessionId != expectedSessionId || !_postRestartVisualQuarantine)
            {
                return false;
            }

            var isEmpty = true;
            foreach (var cell in cells)
            {
                if (cell == CellKind.Empty)
                {
                    continue;
                }

                isEmpty = false;
                break;
            }

            if (isEmpty)
            {
                _postRestartVisualQuarantine = false;
                _preRestartVisibleCells = null;
                return false;
            }

            if (IsSubsetOfPreRestartFrame(cells))
            {
                return true;
            }

            _postRestartVisualQuarantine = false;
            _preRestartVisibleCells = null;
            return false;
        }
    }

    private bool LooksLikeFreshFirstPlacement(ReadOnlySpan<CellKind> cells)
    {
        var occupied = 0;
        var novel = 0;
        for (var index = 0; index < cells.Length; index++)
        {
            var cell = cells[index];
            if (cell == CellKind.Empty)
            {
                continue;
            }

            if (cell == CellKind.Garbage)
            {
                return false;
            }

            occupied++;
            if (_preRestartVisibleCells is null ||
                _preRestartVisibleCells[index] != cell)
            {
                novel++;
            }
        }

        return occupied is >= 4 and <= 12 &&
               (_preRestartVisibleCells is null || novel >= 4);
    }

    private bool IsSubsetOfPreRestartFrame(ReadOnlySpan<CellKind> cells)
    {
        if (_preRestartVisibleCells is null)
        {
            return false;
        }

        for (var index = 0; index < cells.Length; index++)
        {
            if (cells[index] != CellKind.Empty &&
                _preRestartVisibleCells[index] != cells[index])
            {
                return false;
            }
        }

        return true;
    }

    internal bool TryRecordBoardFrameEvidence(
        ReadOnlySpan<CellKind> cells,
        double confidence,
        long captureStartedAtTicks,
        long captureCompletedAtTicks,
        long expectedSessionId)
    {
        var layoutState = GetLayoutState();
        return TryRecordBoardFrameEvidence(
            cells,
            confidence,
            captureStartedAtTicks,
            captureCompletedAtTicks,
            expectedSessionId,
            layoutState.Revision,
            layoutState.SamplingGeometryRevision);
    }

    internal bool TryRecordBoardFrameEvidence(
        ReadOnlySpan<CellKind> cells,
        double confidence,
        long captureStartedAtTicks,
        long captureCompletedAtTicks,
        long expectedSessionId,
        long expectedLayoutRevision)
    {
        var layoutState = GetLayoutState();
        return TryRecordBoardFrameEvidence(
            cells,
            confidence,
            captureStartedAtTicks,
            captureCompletedAtTicks,
            expectedSessionId,
            expectedLayoutRevision,
            layoutState.SamplingGeometryRevision);
    }

    internal bool TryRecordBoardFrameEvidence(
        ReadOnlySpan<CellKind> cells,
        double confidence,
        long captureStartedAtTicks,
        long captureCompletedAtTicks,
        long expectedSessionId,
        long expectedLayoutRevision,
        long expectedSamplingGeometryRevision)
    {
        if (cells.Length != 200)
        {
            throw new ArgumentException("Expected 200 visible board cells.", nameof(cells));
        }

        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                _layoutRevision != expectedLayoutRevision ||
                _samplingGeometryRevision != expectedSamplingGeometryRevision ||
                captureStartedAtTicks < _restartAtTicks)
            {
                return false;
            }

            var snapshot = cells.ToArray();
            _latestVisibleCells = snapshot;
            _boardFrameEvidence.Enqueue(new BoardFrameEvidence(
                ++_nextCaptureSequence,
                captureStartedAtTicks,
                captureCompletedAtTicks,
                _layoutRevision,
                _samplingGeometryRevision,
                snapshot,
                confidence));
            while (_boardFrameEvidence.Count > 360)
            {
                _boardFrameEvidence.Dequeue();
            }

            return true;
        }
    }

    internal BoardFrameEvidence[] TakeBoardFrameEvidence(
        long upToCaptureStartedAtTicks,
        long expectedSessionId)
    {
        var layoutState = GetLayoutState();
        return TakeBoardFrameEvidence(
            upToCaptureStartedAtTicks,
            expectedSessionId,
            layoutState.Revision,
            layoutState.SamplingGeometryRevision);
    }

    internal BoardFrameEvidence[] TakeBoardFrameEvidence(
        long upToCaptureStartedAtTicks,
        long expectedSessionId,
        long expectedLayoutRevision)
    {
        var layoutState = GetLayoutState();
        return TakeBoardFrameEvidence(
            upToCaptureStartedAtTicks,
            expectedSessionId,
            expectedLayoutRevision,
            layoutState.SamplingGeometryRevision);
    }

    internal BoardFrameEvidence[] TakeBoardFrameEvidence(
        long upToCaptureStartedAtTicks,
        long expectedSessionId,
        long expectedLayoutRevision,
        long expectedSamplingGeometryRevision)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                _layoutRevision != expectedLayoutRevision ||
                _samplingGeometryRevision != expectedSamplingGeometryRevision)
            {
                return [];
            }

            var result = new List<BoardFrameEvidence>();
            while (_boardFrameEvidence.Count > 0 &&
                   _boardFrameEvidence.Peek().CaptureStartedAtTicks <=
                   upToCaptureStartedAtTicks)
            {
                var evidence = _boardFrameEvidence.Dequeue();
                if (evidence.LayoutRevision == expectedLayoutRevision &&
                    evidence.SamplingGeometryRevision ==
                    expectedSamplingGeometryRevision)
                {
                    result.Add(evidence);
                }
            }

            return result.ToArray();
        }
    }
    internal VisualBoundaryEvent[] TakeBoundaryEvents(
        long frameTimestampTicks,
        long expectedSessionId)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId)
            {
                return [];
            }

            var events = new List<VisualBoundaryEvent>();
            // Never attach an input that happened after capture started to this
            // already-frozen image. The former +50 ms look-ahead consumed future
            // Hard Drops and made later visual transitions lose their boundary.
            while (_inputBoundaries.Count > 0 &&
                   _inputBoundaries.Peek().TimestampTicks <= frameTimestampTicks)
            {
                var boundary = _inputBoundaries.Dequeue();
                var hint = boundary.Action switch
                {
                    GameAction.HardDrop => VisualBoundaryHint.Lock,
                    GameAction.Hold => VisualBoundaryHint.Hold,
                    _ => VisualBoundaryHint.Unknown,
                };
                if (hint != VisualBoundaryHint.Unknown)
                {
                    events.Add(new VisualBoundaryEvent(
                        boundary.Id,
                        hint,
                        boundary.TimestampTicks));
                }
            }

            return events.ToArray();
        }
    }

    public long Reset(long notBeforeTicks = long.MinValue)
    {
        lock (_gate)
        {
            _layout = _manualBoardRegion?.ToLayout();
            ClearPendingLayoutChange();
            _layoutRevision++;
            _samplingGeometryRevision++;
            _nextQueue = [];
            _queueRevision = 0;
            _inputBoundaries.Clear();
            _boardFrameEvidence.Clear();
            _nextCaptureSequence = 0;
            _latestVisibleCells = null;
            _preRestartVisibleCells = null;
            _postRestartVisualQuarantine = false;
            _restartBootstrapPending = false;
            _restartFirstLockPending = false;
            _restartInputReady = false;
            _restartReadyFrameCount = 0;
            _restartLastReadinessTimestamp = long.MinValue;
            ResetTentativeRestartInputTracking();
            _knownEmptyBoard = false;
            _restartAtTicks = notBeforeTicks;
            return ++_sessionId;
        }
    }

    public long ResetForRetry(long retryTimestampTicks)
    {
        lock (_gate)
        {
            if (retryTimestampTicks < _restartAtTicks) return _sessionId;
            // Automatic mode makes a fresh leftmost decision. A user's explicit
            // visible-cell rectangle survives Retry but never scales on resize.
            _layout = _manualBoardRegion?.ToLayout();
            ClearPendingLayoutChange();
            _layoutRevision++;
            _samplingGeometryRevision++;
            _nextQueue = [];
            _queueRevision = 0;
            _inputBoundaries.Clear();
            _boardFrameEvidence.Clear();
            _nextCaptureSequence = 0;
            _preRestartVisibleCells = _latestVisibleCells is null
                ? null
                : (CellKind[])_latestVisibleCells.Clone();
            _latestVisibleCells = null;
            _postRestartVisualQuarantine = false;
            _restartBootstrapPending = true;
            _restartFirstLockPending = false;
            _restartInputReady = false;
            _restartReadyFrameCount = 0;
            _restartLastReadinessTimestamp = long.MinValue;
            ResetTentativeRestartInputTracking();
            _knownEmptyBoard = true;
            _restartAtTicks = retryTimestampTicks;
            return ++_sessionId;
        }
    }

    internal VisionBootstrapState GetBootstrapState(long expectedSessionId)
    {
        lock (_gate)
        {
            return new VisionBootstrapState(
                _sessionId == expectedSessionId,
                _restartBootstrapPending,
                _restartFirstLockPending,
                _knownEmptyBoard,
                _restartAtTicks);
        }
    }

    public bool IsRestartBootstrapPending(long expectedSessionId)
    {
        lock (_gate)
        {
            return _sessionId == expectedSessionId && _restartBootstrapPending;
        }
    }
    internal bool TryCompleteRestartBootstrap(long expectedSessionId)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                !_restartBootstrapPending ||
                _restartFirstLockPending ||
                !_restartInputReady)
            {
                return false;
            }

            _restartBootstrapPending = false;
            _restartInputReady = false;
            _restartReadyFrameCount = 0;
            _restartLastReadinessTimestamp = long.MinValue;
            ResetTentativeRestartInputTracking();
            _postRestartVisualQuarantine = false;
            _preRestartVisibleCells = null;
            return true;
        }
    }

    internal bool ShouldExitRestartBootstrapForHistoryRecovery(
        long frameTimestampTicks,
        long expectedSessionId)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                !_restartBootstrapPending ||
                _restartFirstLockPending ||
                _restartInputReady ||
                _restartRejectedInputAtTicks == long.MinValue ||
                frameTimestampTicks < _restartRejectedInputAtTicks)
            {
                return false;
            }

            if (frameTimestampTicks <= _restartLastRecoveryFrameTimestamp)
            {
                return false;
            }

            _restartLastRecoveryFrameTimestamp = frameTimestampTicks;
            _restartRejectedInputFrames++;
            return _restartRejectedInputFrames >= 4 &&
                   frameTimestampTicks - _restartRejectedInputAtTicks >=
                   MinimumRejectedInputRecoveryTicks;
        }
    }
    internal bool TryExitRestartBootstrapForHistoryRecovery(long expectedSessionId)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId || !_restartBootstrapPending)
            {
                return false;
            }

            _restartBootstrapPending = false;
            _restartFirstLockPending = false;
            _restartInputReady = false;
            _restartReadyFrameCount = 0;
            _restartLastReadinessTimestamp = long.MinValue;
            _postRestartVisualQuarantine = _preRestartVisibleCells is not null;
            ResetTentativeRestartInputTracking();
            if (!_postRestartVisualQuarantine)
            {
                _preRestartVisibleCells = null;
            }
            return true;
        }
    }
    internal bool TryCompleteRestartBootstrapAfterPlacement(long expectedSessionId)
    {
        lock (_gate)
        {
            if (_sessionId != expectedSessionId ||
                !_restartBootstrapPending ||
                !_restartFirstLockPending)
            {
                return false;
            }

            _restartBootstrapPending = false;
            _restartFirstLockPending = false;
            _restartInputReady = false;
            _restartReadyFrameCount = 0;
            _restartLastReadinessTimestamp = long.MinValue;
            ResetTentativeRestartInputTracking();
            _postRestartVisualQuarantine = false;
            _preRestartVisibleCells = null;
            return true;
        }
    }

    private void ResetTentativeRestartInputTracking()
    {
        _restartRejectedInputAtTicks = long.MinValue;
        _restartLastRecoveryFrameTimestamp = long.MinValue;
        _restartRejectedInputFrames = 0;
        _tentativeRestartBoundaries.Clear();
    }

    private static readonly long MinimumRejectedInputRecoveryTicks =
        (long)(Stopwatch.Frequency * 0.05);
    private readonly record struct InputBoundary(
        long Id,
        GameAction Action,
        long TimestampTicks);
}

internal readonly record struct VisionBootstrapState(
    bool IsCurrentSession,
    bool RestartPending,
    bool FirstLockPending,
    bool KnownEmptyBoard,
    long RestartAtTicks);

internal enum VisualBoundaryHint
{
    Unknown,
    Lock,
    Hold,
}

internal sealed record BoardFrameEvidence(
    long CaptureSequence,
    long CaptureStartedAtTicks,
    long CaptureCompletedAtTicks,
    long LayoutRevision,
    long SamplingGeometryRevision,
    CellKind[] Cells,
    double Confidence);
internal readonly record struct VisionLayoutState(
    TetrioScreenLayout? Layout,
    long Revision,
    long SamplingGeometryRevision,
    long SessionId);
internal readonly record struct VisualBoundaryEvent(
    long Id,
    VisualBoundaryHint Hint,
    long TimestampTicks);
