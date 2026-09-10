using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Vision;
using TetrioParity.Vision.Color;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Bounded ROI evidence only; layout discovery remains owned by NEXT.</summary>
public sealed class TetrioHoldRecognizer : IHoldRecognizer
{
    private const int GridColumns = 16;
    private const int GridRows = 12;
    private const byte MinimumAlpha = 192;
    private readonly TetrioVisionSessionState _state;
    private readonly TetrioHoldRecognizerOptions _options;
    private readonly ColorPieceClassifier _classifier;
    private readonly ColorPieceClassifier _layoutEvidenceClassifier;
    private long _sessionId;
    private long _layoutRevision = -1;
    private long _samplingRevision = -1;
    private PixelRect? _holdSlot;
    private long _lastFrameAtTicks = long.MinValue;
    private long _lastPublishedAtTicks = long.MinValue;
    private HoldFrameEvidence? _challenger;
    private HoldFrameEvidence? _accepted;
    private int _challengerFrames;

    public TetrioHoldRecognizer(MinoColorProfile profile, TetrioVisionSessionState state,
        TetrioHoldRecognizerOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(profile);
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _options = options ?? new TetrioHoldRecognizerOptions();
        _options.Validate();
        _classifier = new ColorPieceClassifier(MinoHoldProfileFactory.Create(profile),
            new ColorPieceClassifierOptions
            {
                MinimumAlpha = MinimumAlpha,
                LuminanceWeight = 0.3f,
                MinimumPixelRadius = 0.05f,
                MaximumPixelDistance = 0.07f,
                MinimumEvidenceSamples = _options.MinimumPieceSamples,
                MinimumConfidence = _options.MinimumPieceConfidence,
            });
        _layoutEvidenceClassifier = new ColorPieceClassifier(profile);
    }

    public long SampledFrameCount { get; private set; }
    public long EmptyLayoutValidationCount { get; private set; }
    public long PublishedObservationCount { get; private set; }
    public long TotalRecognitionElapsedTicks { get; private set; }
    public long LastRecognitionElapsedTicks { get; private set; }
    public long MaximumRecognitionElapsedTicks { get; private set; }
    public long SilhouetteClassificationCount { get; private set; }
    public long SilhouettePieceCount { get; private set; }
    internal HoldSilhouetteEvidence LastSilhouetteEvidence { get; private set; }
    internal ColorClassification LastColorClassification { get; private set; }
    internal (int WinnerSamples, int SolidSamples) LastFootprintSamples { get; private set; }

    public ValueTask<HoldObservation?> RecognizeHoldAsync(CapturedFrame frame,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(frame);
        var started = Stopwatch.GetTimestamp();
        try
        {
            return ValueTask.FromResult(Recognize(frame, cancellationToken));
        }
        catch (OperationCanceledException)
        {
            ClearChallenger();
            throw;
        }
        finally
        {
            LastRecognitionElapsedTicks = Stopwatch.GetTimestamp() - started;
            TotalRecognitionElapsedTicks += LastRecognitionElapsedTicks;
            MaximumRecognitionElapsedTicks = Math.Max(MaximumRecognitionElapsedTicks,
                LastRecognitionElapsedTicks);
        }
    }

    private HoldObservation? Recognize(CapturedFrame frame, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var context = _state.GetLayoutState();
        var layout = context.Layout;
        SynchronizeContext(context);
        if (frame.TimestampTicks <= _lastFrameAtTicks)
        {
            ClearChallenger();
            return null;
        }
        if (_lastFrameAtTicks != long.MinValue &&
            frame.TimestampTicks - _lastFrameAtTicks > _options.MaximumEvidenceGapTicks)
            ClearChallenger();
        _lastFrameAtTicks = frame.TimestampTicks;

        if (layout is null || !layout.MatchesFrame(frame.Width, frame.Height) ||
            !float.IsFinite(layout.Confidence) || layout.Confidence < _options.MinimumLayoutConfidence ||
            layout.HoldSlot is not { } hold || !TetrioHoldSlotGeometry.IsValid(layout, hold) ||
            !_state.IsCurrentObservationContext(context.SessionId, context.Revision, frame.TimestampTicks))
        {
            ClearChallenger();
            return null;
        }

        var pixels = new BgraFrame(frame.Bgra32.Span, frame.Width, frame.Height, frame.Stride);
        SampledFrameCount++;
        var evidence = Sample(pixels, layout, hold, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        if (evidence is not { } candidate || !IsStillCurrent(context, frame.TimestampTicks))
        {
            ClearChallenger();
            return null;
        }

        if (_challenger is not { } prior || !Stable(prior, candidate))
        {
            _challenger = candidate;
            _challengerFrames = 1;
            return null;
        }
        _challenger = candidate;
        _challengerFrames = Math.Min(_challengerFrames + 1, _options.RequiredStableFrames);
        if (_challengerFrames < _options.RequiredStableFrames) return null;

        var unchanged = _accepted is { } accepted && SameState(accepted, candidate);
        if (unchanged && _lastPublishedAtTicks != long.MinValue &&
            frame.TimestampTicks - _lastPublishedAtTicks < _options.RefreshIntervalTicks)
            return null;

        cancellationToken.ThrowIfCancellationRequested();
        if (!IsStillCurrent(context, frame.TimestampTicks))
        {
            ClearChallenger();
            return null;
        }
        _accepted = candidate;
        _lastPublishedAtTicks = frame.TimestampTicks;
        PublishedObservationCount++;
        return new HoldObservation(candidate.State, candidate.Piece, candidate.Confidence,
            frame.TimestampTicks, _classifier.Profile.ProfileId, context.Revision,
            context.SessionId, frame.CaptureCompletedAtTicks);
    }

    private HoldFrameEvidence? Sample(BgraFrame frame, TetrioScreenLayout layout,
        PixelRect hold, CancellationToken cancellationToken)
    {
        LastColorClassification = default;
        LastFootprintSamples = default;
        LastSilhouetteEvidence = default;
        Span<PixelSamplePoint> chromaticPoints = stackalloc PixelSamplePoint[GridColumns * GridRows];
        Span<PixelSamplePoint> normalizedPoints = stackalloc PixelSamplePoint[GridColumns * GridRows];
        Span<byte> normalizedPixels = stackalloc byte[GridColumns * GridRows * 4];
        var columns = Math.Min(GridColumns, hold.Width);
        var rows = Math.Min(GridRows, hold.Height);
        var sampleCount = columns * rows;
        var opaque = 0;
        var chromatic = 0;
        var background = 0;
        var sumL = 0f;
        var sumL2 = 0f;
        var sumA = 0f;
        var sumB = 0f;
        var pieceL = 0f;
        var pieceA = 0f;
        var pieceB = 0f;
        for (var row = 0; row < rows; row++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var y = hold.Y + (2 * row + 1) * hold.Height / (2 * rows);
            for (var column = 0; column < columns; column++)
            {
                var x = hold.X + (2 * column + 1) * hold.Width / (2 * columns);
                var pixel = frame.GetPixel(x, y);
                if (pixel.A < MinimumAlpha) continue;
                opaque++;
                var color = OklabColor.FromBgra(pixel);
                sumL += color.L;
                sumL2 += color.L * color.L;
                sumA += color.A;
                sumB += color.B;
                if (color.L <= _options.MaximumEmptyLuminance &&
                    color.Chroma <= _options.MaximumEmptyChroma) background++;
                if (color.Chroma <= _options.MaximumEmptyChroma) continue;
                chromaticPoints[chromatic] = new PixelSamplePoint(x, y);
                normalizedPoints[chromatic] = new PixelSamplePoint(chromatic, 0);
                var normalized = MinoHoldProfileFactory.NormalizeBrightness(pixel);
                normalizedPixels[chromatic * 4] = normalized.B;
                normalizedPixels[chromatic * 4 + 1] = normalized.G;
                normalizedPixels[chromatic * 4 + 2] = normalized.R;
                normalizedPixels[chromatic * 4 + 3] = normalized.A;
                chromatic++;
                pieceL += color.L;
                pieceA += color.A;
                pieceB += color.B;
            }
        }

        if (opaque < _options.MinimumOpaqueSamples ||
            opaque < sampleCount * _options.MinimumOpaqueFraction) return null;
        var colorFraction = (float)chromatic / opaque;
        if (chromatic >= _options.MinimumPieceSamples)
        {
            var normalizedFrame = new BgraFrame(normalizedPixels[..(chromatic * 4)], chromatic, 1, chromatic * 4);
            var result = _classifier.ClassifySamples(normalizedFrame, normalizedPoints[..chromatic]);
            LastColorClassification = result;
            var fraction = (float)result.EvidenceSamples / opaque;
            if (result.IsAccepted && result.ScoreMargin >= _options.MinimumPieceScoreMargin &&
                fraction >= _options.MinimumPieceFraction && fraction <= _options.MaximumPieceFraction &&
                HasPieceFootprint(frame, hold, layout.CellSize, chromaticPoints[..chromatic],
                    result.Kind, out var centerX, out var centerY))
                return new HoldFrameEvidence(HoldVisualState.Piece, ToCellKind(result.Kind),
                    result.Confidence, new OklabColor(pieceL / chromatic, pieceA / chromatic,
                        pieceB / chromatic), fraction, centerX, centerY);
        }

        // Colour evidence can be plentiful yet miss the skin model because of dimming,
        // neutral tint, animation, or a partially achromatic preview. Geometry remains
        // independently useful. A piece silhouette is already constrained to the
        // current session/layout and a valid HOLD ROI, then requires a unique template
        // and temporal stability before publication. Do not couple that evidence to
        // NEXT[0]: immediately after HOLD, NEXT can animate or be temporarily colourless.
        SilhouetteClassificationCount++;
        var silhouette = HoldSilhouetteClassifier.Classify(frame, hold, layout.CellSize, cancellationToken);
        LastSilhouetteEvidence = silhouette;
        if (silhouette.HasForeground)
        {
            if (silhouette.Piece is not { } piece) return null;
            SilhouettePieceCount++;
            return new HoldFrameEvidence(HoldVisualState.Piece, piece, silhouette.Confidence,
                new OklabColor(silhouette.Luminance, 0, 0), silhouette.Fraction, silhouette.CenterX, silhouette.CenterY);
        }

        var mean = new OklabColor(sumL / opaque, sumA / opaque, sumB / opaque);
        var luminanceStdDev = MathF.Sqrt(MathF.Max(0, sumL2 / opaque - mean.L * mean.L));
        if (colorFraction > _options.MaximumEmptyColorFraction ||
            background < opaque * _options.MinimumEmptyBackgroundFraction ||
            luminanceStdDev > _options.MaximumEmptyLuminanceStdDev) return null;

        // Positive evidence that this cached panel still belongs to a visible
        // game, not a menu fade. This is one bounded ROI, never layout discovery.
        EmptyLayoutValidationCount++;
        if (!TryVisibleNext(frame, layout, cancellationToken, out var nextConfidence)) return null;
        return new HoldFrameEvidence(HoldVisualState.Empty, null,
            Math.Min(nextConfidence, (float)background / opaque), mean, colorFraction, 0.5f, 0.5f);
    }

    private bool TryVisibleNext(BgraFrame frame, TetrioScreenLayout layout, CancellationToken cancellationToken, out double confidence)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var next = _layoutEvidenceClassifier.ClassifyRoi(frame, layout.NextSlots[0]);
        confidence = next.Confidence;
        return next.IsAccepted && next.Confidence >= 0.68f && next.EvidenceSamples >= 12;
    }

    private bool HasPieceFootprint(BgraFrame frame, PixelRect hold, float cell,
        ReadOnlySpan<PixelSamplePoint> points, TetrominoKind kind, out float centerX, out float centerY)
    {
        var minimumX = int.MaxValue;
        var minimumY = int.MaxValue;
        var maximumX = int.MinValue;
        var maximumY = int.MinValue;
        var winnerSamples = 0;
        var solidSamples = 0;
        var inset = Math.Max(1, (int)MathF.Round(cell * 0.1f));
        foreach (var point in points)
        {
            var pixel = frame.GetPixel(point.X, point.Y);
            var match = _classifier.ClassifyPixel(MinoHoldProfileFactory.NormalizeBrightness(pixel));
            if (match.Candidate != kind || match.Distance > 0.05f) continue;
            winnerSamples++;
            minimumX = Math.Min(minimumX, point.X);
            minimumY = Math.Min(minimumY, point.Y);
            maximumX = Math.Max(maximumX, point.X);
            maximumY = Math.Max(maximumY, point.Y);
            var color = OklabColor.FromBgra(pixel);
            if (point.X - inset >= hold.X && point.X + inset < hold.Right &&
                point.Y - inset >= hold.Y && point.Y + inset < hold.Bottom &&
                IsSolidNeighbor(frame.GetPixel(point.X - inset, point.Y), color) &&
                IsSolidNeighbor(frame.GetPixel(point.X + inset, point.Y), color) &&
                IsSolidNeighbor(frame.GetPixel(point.X, point.Y - inset), color) &&
                IsSolidNeighbor(frame.GetPixel(point.X, point.Y + inset), color)) solidSamples++;
        }
        centerX = winnerSamples == 0 ? 0 : ((minimumX + maximumX) * 0.5f - hold.X) / hold.Width;
        centerY = winnerSamples == 0 ? 0 : ((minimumY + maximumY) * 0.5f - hold.Y) / hold.Height;
        LastFootprintSamples = (winnerSamples, solidSamples);
        // This validates scale and thick, compact colour evidence, never derives
        // identity from a tetromino template. Full panels, labels and edge bleed fail.
        return winnerSamples >= _options.MinimumPieceSamples && solidSamples >= 12 &&
            solidSamples >= winnerSamples * 0.35f &&
            minimumX > hold.X + hold.Width * 0.03f && maximumX < hold.Right - hold.Width * 0.03f &&
            minimumY > hold.Y + hold.Height * 0.03f && maximumY < hold.Bottom - hold.Height * 0.03f &&
            maximumX - minimumX + 1 >= hold.Width * 0.25f && maximumX - minimumX + 1 <= cell * 4.35f &&
            maximumY - minimumY + 1 >= hold.Height * 0.2f && maximumY - minimumY + 1 <= cell * 2.25f;
    }

    private bool IsSolidNeighbor(Bgra32 pixel, OklabColor center)
    {
        if (pixel.A < MinimumAlpha) return false;
        var color = OklabColor.FromBgra(pixel);
        return color.Chroma > _options.MaximumEmptyChroma && color.Distance(center, 0.3f) <= 0.07f;
    }

    private void SynchronizeContext(VisionLayoutState context)
    {
        var hold = context.Layout?.HoldSlot;
        if (_sessionId == context.SessionId && _layoutRevision == context.Revision &&
            _samplingRevision == context.SamplingGeometryRevision && _holdSlot == hold) return;

        var sameLayoutIdentity = _sessionId == context.SessionId &&
            _layoutRevision == context.Revision;
        var compatibleSamplingRefresh = sameLayoutIdentity &&
            _holdSlot is { } previousHold && hold is { } currentHold &&
            context.Layout is { } layout &&
            HoldGeometryIsClose(previousHold, currentHold, layout.CellSize);
        _sessionId = context.SessionId;
        _layoutRevision = context.Revision;
        _samplingRevision = context.SamplingGeometryRevision;
        _holdSlot = hold;

        if (compatibleSamplingRefresh)
        {
            // NEXT periodically refines the same playfield by a pixel or two.
            // That advances board sampling geometry but does not change HOLD
            // identity. Evidence is expressed as normalized HOLD coordinates,
            // so keep its temporal chain across only these bounded refinements.
            return;
        }

        _accepted = null;
        _lastPublishedAtTicks = long.MinValue;
        ClearChallenger();
        // The capture clock is monotonic across sessions; keep its high-water mark.
    }

    private static bool HoldGeometryIsClose(PixelRect left, PixelRect right, float cellSize)
    {
        if (!float.IsFinite(cellSize) || cellSize <= 0) return false;
        var tolerance = MathF.Max(1.5f, cellSize * 0.15f);
        return Math.Abs(left.X - right.X) <= tolerance &&
            Math.Abs(left.Y - right.Y) <= tolerance &&
            Math.Abs(left.Right - right.Right) <= tolerance &&
            Math.Abs(left.Bottom - right.Bottom) <= tolerance;
    }

    private bool IsStillCurrent(VisionLayoutState expected, long timestamp)
    {
        if (!_state.IsCurrentObservationContext(expected.SessionId, expected.Revision, timestamp)) return false;
        var current = _state.GetLayoutState();
        return current.SessionId == expected.SessionId && current.Revision == expected.Revision &&
            current.SamplingGeometryRevision == expected.SamplingGeometryRevision &&
            current.Layout?.HoldSlot == expected.Layout?.HoldSlot;
    }

    private bool Stable(HoldFrameEvidence left, HoldFrameEvidence right) =>
        SameState(left, right) && left.MeanColor.Distance(right.MeanColor, 1f) <=
            _options.MaximumStableColorDistance && MathF.Abs(left.EvidenceFraction - right.EvidenceFraction) <=
            _options.MaximumStableEvidenceFractionDelta &&
            MathF.Abs(left.CenterX - right.CenterX) <= _options.MaximumStableCentroidDelta &&
            MathF.Abs(left.CenterY - right.CenterY) <= _options.MaximumStableCentroidDelta;

    private static bool SameState(HoldFrameEvidence left, HoldFrameEvidence right) =>
        left.State == right.State && left.Piece == right.Piece;

    private void ClearChallenger()
    {
        _challenger = null;
        _challengerFrames = 0;
    }

    private static CellKind ToCellKind(TetrominoKind kind) => kind switch
    {
        TetrominoKind.I => CellKind.I, TetrominoKind.O => CellKind.O,
        TetrominoKind.T => CellKind.T, TetrominoKind.S => CellKind.S,
        TetrominoKind.Z => CellKind.Z, TetrominoKind.J => CellKind.J,
        TetrominoKind.L => CellKind.L, _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    private readonly record struct HoldFrameEvidence(HoldVisualState State, CellKind? Piece,
        double Confidence, OklabColor MeanColor, float EvidenceFraction, float CenterX, float CenterY);
}
