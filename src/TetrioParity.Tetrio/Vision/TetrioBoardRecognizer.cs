using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Vision;

/// <summary>
/// Samples the auto-located 10x20 grid and reconciles it with NEXT revisions.
/// Normal locks are published on the first complete frame; only ambiguous render
/// transitions fall back to consecutive-frame consensus.
/// </summary>
public sealed class TetrioBoardRecognizer : IBoardRecognizer, IFrameCaptureObserver
{
    private const int Columns = 10;
    private const int Rows = 20;
    private const int FastSampleGridSize = 5;
    private const int MinimumWinnerSamples = 4;
    private const int MinimumWinnerMargin = 2;
    private const int RestartSpawnBandRows = 6;

    private static readonly IReadOnlyDictionary<CellKind, (int X, int Y)[][]>
        RestartOrientations = CreateRestartOrientations();
    private readonly ColorPieceClassifier _classifier;
    private readonly TetrioVisionSessionState _state;
    private TemporalBoardTracker _tracker = new();
    private long _trackerSessionId;
    private long _trackerLayoutRevision = -1;


    public TetrioBoardRecognizer(
        ColorPieceClassifier classifier,
        TetrioVisionSessionState state)
    {
        _classifier = classifier ?? throw new ArgumentNullException(nameof(classifier));
        _state = state ?? throw new ArgumentNullException(nameof(state));
    }

    public void ObserveCapturedFrame(CapturedFrame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        var sessionId = _state.GetSessionId();
        var bootstrap = _state.GetBootstrapState(sessionId);
        if (!bootstrap.IsCurrentSession || frame.TimestampTicks < bootstrap.RestartAtTicks)
        {
            return;
        }

        var layoutState = _state.GetLayoutState();
        var layout = layoutState.Layout;
        if (layoutState.SessionId != sessionId || layout is null ||
            !layout.MatchesFrame(frame.Width, frame.Height))
        {
            return;
        }

        var pixels = new BgraFrame(frame.Bgra32.Span, frame.Width, frame.Height, frame.Stride);
        var (cells, confidence) = ReadCells(pixels, layout);
        if (!_state.TryRecordBoardFrameEvidence(
                cells,
                confidence,
                frame.TimestampTicks,
                frame.CaptureCompletedAtTicks > 0
                    ? frame.CaptureCompletedAtTicks
                    : frame.TimestampTicks,
                sessionId,
                layoutState.Revision,
                layoutState.SamplingGeometryRevision))
        {
            return;
        }

        if (bootstrap.RestartPending && !bootstrap.FirstLockPending)
        {
            _state.TryUpdateRestartInputReadiness(
                cells,
                confidence,
                frame.TimestampTicks,
                sessionId,
                layoutState.SamplingGeometryRevision);
        }
    }

    public ValueTask<BoardObservation?> RecognizeAsync(
        CapturedFrame frame,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var sessionId = _state.GetSessionId();
        var bootstrap = _state.GetBootstrapState(sessionId);
        if (!bootstrap.IsCurrentSession || frame.TimestampTicks < bootstrap.RestartAtTicks)
        {
            return ValueTask.FromResult<BoardObservation?>(null);
        }

        var layoutState = _state.GetLayoutState();
        var layout = layoutState.Layout;
        if (layoutState.SessionId != sessionId || layout is null ||
            !layout.MatchesFrame(frame.Width, frame.Height))
        {
            return ValueTask.FromResult<BoardObservation?>(null);
        }

        var evidence = _state.TakeBoardFrameEvidence(
            frame.TimestampTicks,
            sessionId,
            layoutState.Revision,
            layoutState.SamplingGeometryRevision);
        var currentEvidence = evidence.LastOrDefault(sample =>
            sample.CaptureStartedAtTicks == frame.TimestampTicks);
        CellKind[] raw;
        double colorConfidence;
        if (currentEvidence is not null)
        {
            raw = currentEvidence.Cells;
            colorConfidence = currentEvidence.Confidence;
        }
        else
        {
            var pixels = new BgraFrame(
                frame.Bgra32.Span,
                frame.Width,
                frame.Height,
                frame.Stride);
            (raw, colorConfidence) = ReadCells(pixels, layout);
        }

        var sessionChanged = _trackerSessionId != sessionId;
        var layoutChanged = !sessionChanged &&
            _trackerLayoutRevision != layoutState.Revision;
        if (sessionChanged || layoutChanged)
        {
            _tracker = new TemporalBoardTracker(bootstrap.KnownEmptyBoard);
            _trackerSessionId = sessionId;
            _trackerLayoutRevision = layoutState.Revision;
        }

        if (layoutChanged)
        {
            // The selected visual player changed without a game-session change.
            // Explicitly break the old visual revision chain before the new
            // tracker starts again at V1; otherwise the desktop commit gate would
            // reject the new board as stale forever.
            return ValueTask.FromResult<BoardObservation?>(new BoardObservation(
                new BoardSnapshot(),
                0,
                frame.TimestampTicks,
                "tetrio-grid-lineage-v6:layout-changed-history-lost",
                Evidence: BoardEvidenceKind.HistoryLost,
                QueueEpoch: 0,
                ParentBoardRevision: 0,
                BoardRevision: 0,
                SessionId: sessionId,
                PlacementCount: 0));
        }

        if (!bootstrap.RestartPending &&
            _state.ShouldQuarantinePostRestartBoard(raw, sessionId))
        {
            return ValueTask.FromResult<BoardObservation?>(null);
        }

        if (!bootstrap.RestartPending || bootstrap.FirstLockPending)
        {
            foreach (var historical in evidence)
            {
                if (currentEvidence is not null &&
                    historical.CaptureSequence == currentEvidence.CaptureSequence)
                {
                    continue;
                }

                _tracker.RecordRawHistory(
                    historical.Cells,
                    historical.CaptureStartedAtTicks);
            }
        }

        TemporalBoardResult? tracked;
        long queueRevision;
        if (bootstrap.RestartPending)
        {
            if (!bootstrap.FirstLockPending)
            {
                var restartInputReady = _state.TryUpdateRestartInputReadiness(
                    raw,
                    colorConfidence,
                    frame.TimestampTicks,
                    sessionId,
                    layoutState.SamplingGeometryRevision);
                if (restartInputReady)
                {
                    if (!_state.TryCompleteRestartBootstrap(sessionId))
                    {
                        return ValueTask.FromResult<BoardObservation?>(null);
                    }

                    // Empty V1 was already committed atomically at Retry. This frame
                    // is only a freshness barrier and never seeds locked cells.
                    return ValueTask.FromResult<BoardObservation?>(null);
                }

                var promotedTentativeLock =
                    _state.TryPromoteTentativeRestartBoundaries(
                        raw,
                        colorConfidence,
                        frame.TimestampTicks,
                        sessionId);
                if (!promotedTentativeLock)
                {
                    if (!_state.ShouldExitRestartBootstrapForHistoryRecovery(
                            frame.TimestampTicks,
                            sessionId) ||
                        !_state.TryExitRestartBootstrapForHistoryRecovery(sessionId))
                    {
                        return ValueTask.FromResult<BoardObservation?>(null);
                    }

                    // The Retry boundary itself remains the only trusted V1. Do not
                    // seed this arbitrary animation/ghost frame; announce bounded
                    // history loss and wait for a fresh visual boundary from empty.
                    _tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
                    if (_state.GetSessionId() != sessionId)
                    {
                        return ValueTask.FromResult<BoardObservation?>(null);
                    }

                    return ValueTask.FromResult<BoardObservation?>(new BoardObservation(
                        new BoardSnapshot(),
                        0,
                        frame.TimestampTicks,
                        "tetrio-grid-lineage-v6:retry-readiness-history-lost",
                        Evidence: BoardEvidenceKind.HistoryLost,
                        QueueEpoch: 0,
                        ParentBoardRevision: 1,
                        BoardRevision: 1,
                        SessionId: sessionId,
                        PlacementCount: 0));
                }
            }

            var bufferedBoundaries = _state.TakeBoundaryEvents(
                frame.TimestampTicks,
                sessionId);
            tracked = _tracker.Observe(
                raw,
                [],
                queueRevision: 0,
                bufferedBoundaries,
                frame.TimestampTicks);
            queueRevision = 0;
            if (tracked is null)
            {
                return ValueTask.FromResult<BoardObservation?>(null);
            }

            if (tracked.Mode is "history-lost" or "history-lost-hidden-rows")
            {
                if (!_state.TryExitRestartBootstrapForHistoryRecovery(sessionId))
                {
                    return ValueTask.FromResult<BoardObservation?>(null);
                }
            }
            else if (tracked.PlacementCount <= 0 ||
                     !_state.TryCompleteRestartBootstrapAfterPlacement(sessionId))
            {
                return ValueTask.FromResult<BoardObservation?>(null);
            }
        }
        else
        {
            if (!_state.TryGetQueueState(
                    sessionId,
                    layoutState.Revision,
                    out var queue,
                    out var revision))
            {
                return ValueTask.FromResult<BoardObservation?>(null);
            }

            queueRevision = revision;
            var boundaryEvents = _state.TakeBoundaryEvents(
                frame.TimestampTicks,
                sessionId);
            tracked = _tracker.Observe(
                raw,
                queue,
                queueRevision,
                boundaryEvents,
                frame.TimestampTicks);
            if (tracked is null)
            {
                return ValueTask.FromResult<BoardObservation?>(null);
            }
        }

        var finalLayoutState = _state.GetLayoutState();
        if (finalLayoutState.SessionId != sessionId ||
            finalLayoutState.Revision != layoutState.Revision ||
            finalLayoutState.SamplingGeometryRevision !=
                layoutState.SamplingGeometryRevision)
        {
            return ValueTask.FromResult<BoardObservation?>(null);
        }

        var board = ToBoardSnapshot(tracked.Cells);
        var confidence = Math.Clamp(
            (0.58 * layout.Confidence) +
            (0.22 * colorConfidence) +
            (0.20 * tracked.Confidence),
            0,
            1);
        var observation = new BoardObservation(
            board,
            confidence,
            tracked.ObservedAtTicks > 0
                ? tracked.ObservedAtTicks
                : frame.TimestampTicks,
            $"tetrio-grid-lineage-v6:{tracked.Mode}",
            tracked.ClearedRowsBeforeCollapse,
            tracked.Mode switch
            {
                "initial-consensus" => BoardEvidenceKind.InitialConsensus,
                "history-resync-consensus" => BoardEvidenceKind.StableConsensus,
                "history-lost" or "history-lost-hidden-rows" =>
                    BoardEvidenceKind.HistoryLost,
                "placement-reconciled" or
                "placement-sequence-reconciled" or
                "placement-garbage-reconciled" =>
                    BoardEvidenceKind.LegalPlacement,
                "garbage-rise-reconciled" => BoardEvidenceKind.GarbageRise,
                _ => BoardEvidenceKind.Unspecified,
            },
            queueRevision,
            tracked.ParentBoardRevision,
            tracked.BoardRevision,
            sessionId,
            tracked.PlacementCount,
            tracked.GarbageRowsAdded)
        {
            PlacementCandidates = ToBoardPlacementCandidates(tracked),
            CurrentPieceEvidence = tracked.CurrentPieceKind == TetrominoKind.Unknown
                ? null
                : new CurrentPieceEvidence(
                    ToCellKind(tracked.CurrentPieceKind),
                    CurrentPieceEvidenceSource.RenderedActiveGhostPair,
                    0.96),
        };
        return ValueTask.FromResult<BoardObservation?>(observation);
    }

    internal static bool IsKnownEmptyRestartFrame(ReadOnlySpan<CellKind> raw)
    {
        if (raw.Length != Columns * Rows)
        {
            return false;
        }

        var occupiedCount = 0;
        var onlyKind = CellKind.Empty;
        foreach (var cell in raw)
        {
            if (cell == CellKind.Empty)
            {
                continue;
            }

            if (cell == CellKind.Garbage)
            {
                return false;
            }

            if (onlyKind == CellKind.Empty)
            {
                onlyKind = cell;
            }
            else if (cell != onlyKind)
            {
                return false;
            }

            occupiedCount++;
        }

        if (occupiedCount == 0)
        {
            return true;
        }

        if (occupiedCount is not (4 or 8) ||
            !RestartOrientations.TryGetValue(onlyKind, out var orientations))
        {
            return false;
        }

        var placements = new List<RestartPiecePixels>();
        for (var orientationIndex = 0;
             orientationIndex < orientations.Length;
             orientationIndex++)
        {
            var orientation = orientations[orientationIndex];
            var width = orientation.Max(static point => point.X) + 1;
            var height = orientation.Max(static point => point.Y) + 1;
            for (var y = 0; y <= Rows - height; y++)
            {
                for (var x = 0; x <= Columns - width; x++)
                {
                    var indices = orientation
                        .Select(point => ((y + point.Y) * Columns) + x + point.X)
                        .ToArray();
                    var allMatch = true;
                    foreach (var index in indices)
                    {
                        if (raw[index] == onlyKind)
                        {
                            continue;
                        }

                        allMatch = false;
                        break;
                    }

                    if (allMatch)
                    {
                        placements.Add(new RestartPiecePixels(
                            orientationIndex,
                            x,
                            indices,
                            indices.Any(static index =>
                                index / Columns < RestartSpawnBandRows)));
                    }
                }
            }
        }

        if (occupiedCount == 4)
        {
            // A lone ghost on the floor is indistinguishable from an old locked
            // piece. Require the actual spawned piece in the top band.
            return placements.Any(static placement => placement.TouchesSpawnBand);
        }

        foreach (var active in placements.Where(static placement => placement.TouchesSpawnBand))
        {
            foreach (var ghost in placements)
            {
                if (active.OrientationIndex != ghost.OrientationIndex ||
                    active.OriginX != ghost.OriginX ||
                    active.Indices.Any(ghost.Indices.Contains))
                {
                    continue;
                }

                // Both candidates are subsets of the eight observed cells, so two
                // disjoint tetrominoes cover the frame exactly.
                return true;
            }
        }

        return false;
    }

    private static IReadOnlyDictionary<CellKind, (int X, int Y)[][]>
        CreateRestartOrientations()
    {
        var seeds = new Dictionary<CellKind, (int X, int Y)[]>
        {
            [CellKind.I] = [(0, 0), (1, 0), (2, 0), (3, 0)],
            [CellKind.J] = [(0, 1), (0, 0), (1, 0), (2, 0)],
            [CellKind.L] = [(2, 1), (0, 0), (1, 0), (2, 0)],
            [CellKind.O] = [(0, 0), (1, 0), (0, 1), (1, 1)],
            [CellKind.S] = [(1, 1), (2, 1), (0, 0), (1, 0)],
            [CellKind.T] = [(1, 1), (0, 0), (1, 0), (2, 0)],
            [CellKind.Z] = [(0, 1), (1, 1), (1, 0), (2, 0)],
        };

        var result = new Dictionary<CellKind, (int X, int Y)[][]>();
        foreach (var (kind, seed) in seeds)
        {
            var orientations = new List<(int X, int Y)[]>();
            var current = seed;
            for (var turn = 0; turn < 4; turn++)
            {
                var minimumX = current.Min(static point => point.X);
                var minimumY = current.Min(static point => point.Y);
                var normalized = current
                    .Select(point => (point.X - minimumX, point.Y - minimumY))
                    .OrderBy(static point => point.Item2)
                    .ThenBy(static point => point.Item1)
                    .ToArray();
                if (!orientations.Any(existing => existing.SequenceEqual(normalized)))
                {
                    orientations.Add(normalized);
                }

                current = normalized
                    .Select(static point => (-point.Item2, point.Item1))
                    .ToArray();
            }

            result[kind] = orientations.ToArray();
        }

        return result;
    }

    private readonly record struct RestartPiecePixels(
        int OrientationIndex,
        int OriginX,
        int[] Indices,
        bool TouchesSpawnBand);
    private (CellKind[] Cells, double Confidence) ReadCells(
        BgraFrame frame,
        TetrioScreenLayout layout)
    {
        var cells = new CellKind[Columns * Rows];
        var cellWidth = layout.Board.Width / (float)Columns;
        var cellHeight = layout.Board.Height / (float)Rows;
        var confidenceSum = 0f;
        var coloredCells = 0;

        for (var row = 0; row < Rows; row++)
        {
            for (var column = 0; column < Columns; column++)
            {
                var left = layout.Board.X + (column * cellWidth);
                var top = layout.Board.Y + (row * cellHeight);
                var insetX = MathF.Max(1f, cellWidth * 0.22f);
                var insetY = MathF.Max(1f, cellHeight * 0.22f);
                var roi = ClampRectangle(
                    (int)MathF.Round(left + insetX),
                    (int)MathF.Round(top + insetY),
                    Math.Max(1, (int)MathF.Round(cellWidth - (2f * insetX))),
                    Math.Max(1, (int)MathF.Round(cellHeight - (2f * insetY))),
                    frame.Width,
                    frame.Height);
                var result = ClassifyCellFast(frame, roi);
                var kind = result.IsAccepted
                    ? result.Kind
                    : LooksLikeGarbage(frame, roi)
                        ? CellKind.Garbage
                        : CellKind.Empty;

                cells[(row * Columns) + column] = kind;
                if (kind is not CellKind.Empty and not CellKind.Garbage)
                {
                    confidenceSum += result.Confidence;
                    coloredCells++;
                }
            }
        }

        RejectSparseGarbage(cells);
        var confidence = coloredCells == 0 ? 1.0 : confidenceSum / coloredCells;
        return (cells, confidence);
    }

    private CellColorMatch ClassifyCellFast(BgraFrame frame, PixelRect roi)
    {
        Span<int> hits = stackalloc int[7];
        Span<float> confidenceSums = stackalloc float[7];
        Span<PixelSamplePoint> samplePoints = stackalloc PixelSamplePoint[
            FastSampleGridSize * FastSampleGridSize];
        var sampleCount = FillFastSamplePoints(roi, samplePoints);

        for (var sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++)
        {
            var point = samplePoints[sampleIndex];
            var match = _classifier.ClassifyPixelFast(frame.GetPixel(point.X, point.Y));
            if (!match.IsMatch)
            {
                continue;
            }

            var profileIndex = ToColorIndex(match.Kind);
            hits[profileIndex]++;
            confidenceSums[profileIndex] += match.Confidence;
        }

        var winnerIndex = 0;
        var runnerUpHits = 0;
        for (var index = 1; index < hits.Length; index++)
        {
            if (hits[index] > hits[winnerIndex])
            {
                runnerUpHits = hits[winnerIndex];
                winnerIndex = index;
            }
            else
            {
                runnerUpHits = Math.Max(runnerUpHits, hits[index]);
            }
        }

        var winnerHits = hits[winnerIndex];
        if (winnerHits < MinimumWinnerSamples || winnerHits - runnerUpHits < MinimumWinnerMargin)
        {
            return CellColorMatch.NoMatch;
        }

        var meanPixelConfidence = confidenceSums[winnerIndex] / winnerHits;
        var evidence = winnerHits / (float)sampleCount;
        var dominance = (winnerHits - runnerUpHits) / (float)winnerHits;
        var confidence = Math.Clamp(
            (0.55f * meanPixelConfidence) + (0.30f * evidence) + (0.15f * dominance),
            0f,
            1f);
        return new CellColorMatch(
            ToCellKind(TetrominoKindExtensions.All[winnerIndex]),
            confidence);
    }

    internal static int FillFastSamplePoints(
        PixelRect roi,
        Span<PixelSamplePoint> destination)
    {
        var sampleColumns = Math.Min(FastSampleGridSize, roi.Width);
        var sampleRows = Math.Min(FastSampleGridSize, roi.Height);
        var sampleCount = sampleColumns * sampleRows;
        if (destination.Length < sampleCount)
        {
            throw new ArgumentException("The sample destination is too small.", nameof(destination));
        }

        var sampleIndex = 0;
        for (var yIndex = 0; yIndex < sampleRows; yIndex++)
        {
            var y = roi.Y + ((((yIndex * 2) + 1) * roi.Height) / (sampleRows * 2));
            for (var xIndex = 0; xIndex < sampleColumns; xIndex++)
            {
                var x = roi.X + ((((xIndex * 2) + 1) * roi.Width) / (sampleColumns * 2));
                destination[sampleIndex++] = new PixelSamplePoint(x, y);
            }
        }

        return sampleCount;
    }

    private static void RejectSparseGarbage(CellKind[] cells)
    {
        for (var row = 0; row < Rows; row++)
        {
            var garbageCount = 0;
            for (var column = 0; column < Columns; column++)
            {
                garbageCount += cells[(row * Columns) + column] == CellKind.Garbage ? 1 : 0;
            }

            if (garbageCount >= 5)
            {
                continue;
            }

            for (var column = 0; column < Columns; column++)
            {
                var index = (row * Columns) + column;
                if (cells[index] == CellKind.Garbage)
                {
                    cells[index] = CellKind.Empty;
                }
            }
        }
    }

    private static bool LooksLikeGarbage(BgraFrame frame, PixelRect roi)
    {
        var lumaSum = 0f;
        var chromaSum = 0f;
        var samples = 0;
        for (var yIndex = 0; yIndex < 3; yIndex++)
        {
            var y = roi.Y + (((yIndex * 2) + 1) * roi.Height / 6);
            for (var xIndex = 0; xIndex < 3; xIndex++)
            {
                var x = roi.X + (((xIndex * 2) + 1) * roi.Width / 6);
                var pixel = frame.GetPixel(
                    Math.Clamp(x, roi.X, roi.Right - 1),
                    Math.Clamp(y, roi.Y, roi.Bottom - 1));
                var maximum = Math.Max(pixel.R, Math.Max(pixel.G, pixel.B));
                var minimum = Math.Min(pixel.R, Math.Min(pixel.G, pixel.B));
                lumaSum += (0.2126f * pixel.R) + (0.7152f * pixel.G) + (0.0722f * pixel.B);
                chromaSum += maximum == 0 ? 0f : (maximum - minimum) / (float)maximum;
                samples++;
            }
        }

        var meanLuma = lumaSum / samples;
        var meanChroma = chromaSum / samples;
        return meanLuma is >= 52f and <= 225f && meanChroma <= 0.18f;
    }

    private static BoardSnapshot ToBoardSnapshot(CellKind[] cells)
    {
        var board = new BoardSnapshot();
        for (var row = 0; row < Rows; row++)
        {
            var boardY = Rows - 1 - row;
            for (var column = 0; column < Columns; column++)
            {
                var kind = cells[(row * Columns) + column];
                if (kind != CellKind.Empty)
                {
                    board = board.WithCell(column, boardY, kind);
                }
            }
        }

        return board;
    }

    internal static IReadOnlyList<BoardPlacementCandidate>
        ToBoardPlacementCandidates(TemporalBoardResult tracked)
    {
        ArgumentNullException.ThrowIfNull(tracked);
        if (tracked.PlacementCount != 1 ||
            tracked.GarbageRowsAdded != 0 ||
            tracked.PlacementCandidates.Count == 0)
        {
            return Array.Empty<BoardPlacementCandidate>();
        }

        var candidates = new List<BoardPlacementCandidate>(
            tracked.PlacementCandidates.Count);
        foreach (var provenance in tracked.PlacementCandidates)
        {
            if (provenance.GarbageRowsAdded != 0)
            {
                return Array.Empty<BoardPlacementCandidate>();
            }

            var piece = ToCellKind(provenance.Piece);
            if (piece == CellKind.Empty)
            {
                return Array.Empty<BoardPlacementCandidate>();
            }

            var cells = provenance.PlacedCells
                .Select(static cell =>
                    new TetrioParity.Core.ParityTracking.GridPoint(cell.X, cell.Y))
                .ToArray();
            _ = TetrominoGeometry.TryResolvePose(
                piece,
                cells,
                EvidenceConfidence.VisualExact,
                out var poseEvidence);
            candidates.Add(new BoardPlacementCandidate(
                ToBottomOriginBoardSnapshot(provenance.BeforeBottomCells),
                ToBottomOriginBoardSnapshot(provenance.AfterCollapseBottomCells),
                piece,
                cells,
                provenance.ClearedRowsBeforeCollapse,
                poseEvidence));
        }

        return Array.AsReadOnly(candidates.ToArray());
    }

    private static BoardSnapshot ToBottomOriginBoardSnapshot(
        IReadOnlyList<CellKind> bottomCells)
    {
        if (bottomCells.Count != Columns * Rows)
        {
            throw new ArgumentException(
                $"A visible bottom-origin board requires {Columns * Rows} cells.",
                nameof(bottomCells));
        }

        var board = new BoardSnapshot();
        for (var y = 0; y < Rows; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                var kind = bottomCells[(y * Columns) + x];
                if (kind != CellKind.Empty)
                {
                    board = board.WithCell(x, y, kind);
                }
            }
        }

        return board;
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

    private static int ToColorIndex(TetrominoKind kind) => kind switch
    {
        TetrominoKind.Z => 0,
        TetrominoKind.L => 1,
        TetrominoKind.O => 2,
        TetrominoKind.S => 3,
        TetrominoKind.I => 4,
        TetrominoKind.J => 5,
        TetrominoKind.T => 6,
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    private readonly record struct CellColorMatch(CellKind Kind, float Confidence)
    {
        internal bool IsAccepted => Kind != CellKind.Empty;

        internal static CellColorMatch NoMatch => new(CellKind.Empty, 0f);
    }

    private static PixelRect ClampRectangle(
        int x,
        int y,
        int width,
        int height,
        int frameWidth,
        int frameHeight)
    {
        var left = Math.Clamp(x, 0, frameWidth - 1);
        var top = Math.Clamp(y, 0, frameHeight - 1);
        var right = Math.Clamp(x + width, left + 1, frameWidth);
        var bottom = Math.Clamp(y + height, top + 1, frameHeight);
        return new PixelRect(left, top, right - left, bottom - top);
    }
}
