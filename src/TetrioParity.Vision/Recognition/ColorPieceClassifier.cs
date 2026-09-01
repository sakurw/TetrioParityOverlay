using TetrioParity.Vision.Color;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;

namespace TetrioParity.Vision.Recognition;

public sealed record ColorPieceClassifierOptions
{
    public byte MinimumAlpha { get; init; } = 72;

    public float LuminanceWeight { get; init; } = 0.45f;

    public float MinimumPixelRadius { get; init; } = 0.05f;

    public float DispersionMultiplier { get; init; } = 3.25f;

    public float MaximumPixelDistance { get; init; } = 0.18f;

    public int MinimumEvidenceSamples { get; init; } = 1;

    public float MinimumConfidence { get; init; } = 0.62f;

    public int GridColumns { get; init; } = 12;

    public int GridRows { get; init; } = 12;

    public float GridInsetFraction { get; init; } = 0.04f;

    internal void Validate()
    {
        if (!float.IsFinite(LuminanceWeight) || LuminanceWeight <= 0f || LuminanceWeight > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(LuminanceWeight));
        }

        if (!float.IsFinite(MinimumPixelRadius) || MinimumPixelRadius <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumPixelRadius));
        }

        if (!float.IsFinite(DispersionMultiplier) || DispersionMultiplier <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(DispersionMultiplier));
        }

        if (!float.IsFinite(MaximumPixelDistance) || MaximumPixelDistance < MinimumPixelRadius)
        {
            throw new ArgumentOutOfRangeException(nameof(MaximumPixelDistance));
        }

        if (MinimumEvidenceSamples <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumEvidenceSamples));
        }

        if (!float.IsFinite(MinimumConfidence) || MinimumConfidence < 0f || MinimumConfidence > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumConfidence));
        }

        if (GridColumns <= 0 || GridRows <= 0 || checked(GridColumns * GridRows) > 1024)
        {
            throw new ArgumentOutOfRangeException(nameof(GridColumns));
        }

        if (!float.IsFinite(GridInsetFraction) || GridInsetFraction < 0f || GridInsetFraction >= 0.5f)
        {
            throw new ArgumentOutOfRangeException(nameof(GridInsetFraction));
        }
    }
}

/// <summary>
/// A scale-independent NEXT classifier. It uses only learned skin colors; no
/// template, outline, connected-component or tetromino-shape assumption is made.
/// </summary>
public sealed class ColorPieceClassifier
{
    private readonly MinoColorProfile _profile;
    private readonly ColorPieceClassifierOptions _options;
    private readonly Lazy<uint[]> _fiveBitLookup;

    public ColorPieceClassifier(
        MinoColorProfile profile,
        ColorPieceClassifierOptions? options = null)
    {
        _profile = profile ?? throw new ArgumentNullException(nameof(profile));
        _options = options ?? new ColorPieceClassifierOptions();
        _options.Validate();
        _fiveBitLookup = new Lazy<uint[]>(
            BuildFiveBitLookup,
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public MinoColorProfile Profile => _profile;

    /// <summary>
    /// Exact single-pixel classification using the same profile-derived radius
    /// and confidence gate as ROI recognition.
    /// </summary>
    public PixelColorMatch ClassifyPixel(Bgra32 pixel)
    {
        if (pixel.A < _options.MinimumAlpha)
        {
            return PixelColorMatch.NoMatch;
        }

        var color = OklabColor.FromBgra(pixel);
        Span<float> similarities = stackalloc float[7];
        var bestIndex = 0;
        var bestDistance = float.PositiveInfinity;

        for (var modelIndex = 0; modelIndex < 7; modelIndex++)
        {
            var model = _profile.GetModel(modelIndex);
            var distance = DistanceToNearestPrototype(color, model);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                bestIndex = modelIndex;
            }

            var radius = AcceptanceRadius(model);
            var normalizedDistance = distance / radius;
            if (normalizedDistance < 1f)
            {
                var remainder = 1f - (normalizedDistance * normalizedDistance);
                similarities[modelIndex] = remainder * remainder;
            }
        }

        var bestSimilarity = similarities[bestIndex];
        var secondSimilarity = 0f;
        for (var modelIndex = 0; modelIndex < 7; modelIndex++)
        {
            if (modelIndex != bestIndex)
            {
                secondSimilarity = MathF.Max(secondSimilarity, similarities[modelIndex]);
            }
        }

        var candidate = TetrominoKindExtensions.All[bestIndex];
        var bestRadius = AcceptanceRadius(_profile.GetModel(bestIndex));
        var closeness = Math.Clamp(1f - (bestDistance / bestRadius), 0f, 1f);
        var margin = bestSimilarity > 0f
            ? Math.Clamp((bestSimilarity - secondSimilarity) / bestSimilarity, 0f, 1f)
            : 0f;
        var confidence = (0.65f * closeness) + (0.35f * margin);
        var accepted = bestDistance <= bestRadius && confidence >= _options.MinimumConfidence;

        return new PixelColorMatch(
            accepted ? candidate : TetrominoKind.Unknown,
            candidate,
            confidence,
            bestDistance);
    }

    /// <summary>
    /// Quantized RGB555 lookup for wide palette masks. The first call builds a
    /// 32,768-entry table; alpha is still checked at full precision.
    /// </summary>
    public PixelColorMatch ClassifyPixelFast(Bgra32 pixel)
    {
        if (pixel.A < _options.MinimumAlpha)
        {
            return PixelColorMatch.NoMatch;
        }

        var lookupIndex = ((pixel.R >> 3) << 10) | ((pixel.G >> 3) << 5) | (pixel.B >> 3);
        return UnpackPixelMatch(_fiveBitLookup.Value[lookupIndex]);
    }

    /// <summary>Builds the RGB555 table ahead of capture so its cost never lands on the first frame.</summary>
    public void WarmPixelLookup() => _ = _fiveBitLookup.Value;

    /// <summary>Samples a normalized grid, making classification independent of the ROI's pixel size.</summary>
    public ColorClassification ClassifyRoi(BgraFrame frame, PixelRect roi)
    {
        frame.Validate(roi, nameof(roi));

        var sampleCount = checked(_options.GridColumns * _options.GridRows);
        Span<PixelSamplePoint> points = stackalloc PixelSamplePoint[sampleCount];
        var pointIndex = 0;
        var availableFraction = 1f - (2f * _options.GridInsetFraction);

        for (var row = 0; row < _options.GridRows; row++)
        {
            var normalizedY = _options.GridInsetFraction +
                (((row + 0.5f) / _options.GridRows) * availableFraction);
            var y = roi.Y + Math.Clamp((int)(normalizedY * roi.Height), 0, roi.Height - 1);

            for (var column = 0; column < _options.GridColumns; column++)
            {
                var normalizedX = _options.GridInsetFraction +
                    (((column + 0.5f) / _options.GridColumns) * availableFraction);
                var x = roi.X + Math.Clamp((int)(normalizedX * roi.Width), 0, roi.Width - 1);
                points[pointIndex++] = new PixelSamplePoint(x, y);
            }
        }

        return ClassifySamples(frame, points);
    }

    /// <summary>Uses caller-selected points expressed relative to the current ROI.</summary>
    public ColorClassification ClassifyRoi(
        BgraFrame frame,
        PixelRect roi,
        ReadOnlySpan<NormalizedSamplePoint> samplePoints)
    {
        frame.Validate(roi, nameof(roi));
        if (samplePoints.IsEmpty)
        {
            throw new ArgumentException("At least one sample point is required.", nameof(samplePoints));
        }

        Span<PixelSamplePoint> absolutePoints = samplePoints.Length <= 512
            ? stackalloc PixelSamplePoint[samplePoints.Length]
            : new PixelSamplePoint[samplePoints.Length];

        for (var index = 0; index < samplePoints.Length; index++)
        {
            var point = samplePoints[index];
            var x = roi.X + Math.Clamp((int)MathF.Round(point.X * (roi.Width - 1)), 0, roi.Width - 1);
            var y = roi.Y + Math.Clamp((int)MathF.Round(point.Y * (roi.Height - 1)), 0, roi.Height - 1);
            absolutePoints[index] = new PixelSamplePoint(x, y, point.Weight);
        }

        return ClassifySamples(frame, absolutePoints);
    }

    /// <summary>Classifies arbitrary absolute sample points from a BGRA capture.</summary>
    public ColorClassification ClassifySamples(
        BgraFrame frame,
        ReadOnlySpan<PixelSamplePoint> samplePoints)
    {
        if (samplePoints.IsEmpty)
        {
            throw new ArgumentException("At least one sample point is required.", nameof(samplePoints));
        }

        Span<float> scores = stackalloc float[7];
        Span<float> winnerDistanceSums = stackalloc float[7];
        Span<float> winnerWeights = stackalloc float[7];
        Span<int> winnerHits = stackalloc int[7];
        Span<float> distances = stackalloc float[7];
        var samplesConsidered = 0;

        foreach (var point in samplePoints)
        {
            if ((uint)point.X >= (uint)frame.Width || (uint)point.Y >= (uint)frame.Height)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(samplePoints),
                    $"Sample ({point.X}, {point.Y}) is outside the frame.");
            }

            var pixel = frame.GetPixelUnchecked(point.X, point.Y);
            if (pixel.A < _options.MinimumAlpha)
            {
                continue;
            }

            samplesConsidered++;
            var color = OklabColor.FromBgra(pixel);
            var bestIndex = -1;
            var bestDistance = float.PositiveInfinity;

            for (var modelIndex = 0; modelIndex < 7; modelIndex++)
            {
                var model = _profile.GetModel(modelIndex);
                var distance = DistanceToNearestPrototype(color, model);
                distances[modelIndex] = distance;

                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    bestIndex = modelIndex;
                }
            }

            var bestModel = _profile.GetModel(bestIndex);
            var bestRadius = AcceptanceRadius(bestModel);
            if (bestDistance > bestRadius)
            {
                continue;
            }

            winnerDistanceSums[bestIndex] += bestDistance * point.Weight;
            winnerWeights[bestIndex] += point.Weight;
            winnerHits[bestIndex]++;

            for (var modelIndex = 0; modelIndex < 7; modelIndex++)
            {
                var radius = AcceptanceRadius(_profile.GetModel(modelIndex));
                var normalizedDistance = distances[modelIndex] / radius;
                if (normalizedDistance >= 1f)
                {
                    continue;
                }

                // Compact-support likelihood: far-away background contributes exactly zero.
                var remainder = 1f - (normalizedDistance * normalizedDistance);
                scores[modelIndex] += point.Weight * remainder * remainder;
            }
        }

        var scoreTotal = 0f;
        for (var index = 0; index < 7; index++)
        {
            scoreTotal += scores[index];
        }

        if (scoreTotal <= float.Epsilon)
        {
            return ColorClassification.NoEvidence(samplesConsidered);
        }

        Span<float> probabilities = stackalloc float[7];
        var topIndex = 0;
        var secondIndex = 1;
        for (var index = 0; index < 7; index++)
        {
            probabilities[index] = scores[index] / scoreTotal;
            if (probabilities[index] > probabilities[topIndex])
            {
                secondIndex = topIndex;
                topIndex = index;
            }
            else if (index != topIndex && probabilities[index] > probabilities[secondIndex])
            {
                secondIndex = index;
            }
        }

        if (topIndex == secondIndex)
        {
            secondIndex = topIndex == 0 ? 1 : 0;
        }

        // Ensure secondIndex is truly the runner-up when topIndex changed late in the scan.
        var secondProbability = 0f;
        for (var index = 0; index < 7; index++)
        {
            if (index != topIndex)
            {
                secondProbability = MathF.Max(secondProbability, probabilities[index]);
            }
        }

        var candidate = TetrominoKindExtensions.All[topIndex];
        var topProbability = probabilities[topIndex];
        var margin = MathF.Max(0f, topProbability - secondProbability);
        var meanDistance = winnerWeights[topIndex] > 0f
            ? winnerDistanceSums[topIndex] / winnerWeights[topIndex]
            : AcceptanceRadius(_profile.GetModel(topIndex));
        var closeness = Math.Clamp(
            1f - (meanDistance / AcceptanceRadius(_profile.GetModel(topIndex))),
            0f,
            1f);
        var evidenceQuality = 1f - MathF.Exp(-winnerHits[topIndex] / 2f);
        var confidence = Math.Clamp(
            (0.32f * closeness) +
            (0.35f * margin) +
            (0.20f * topProbability) +
            (0.13f * evidenceQuality),
            0f,
            1f);

        var acceptedKind = winnerHits[topIndex] >= _options.MinimumEvidenceSamples &&
            confidence >= _options.MinimumConfidence
            ? candidate
            : TetrominoKind.Unknown;

        return new ColorClassification(
            acceptedKind,
            candidate,
            confidence,
            margin,
            winnerHits[topIndex],
            samplesConsidered,
            meanDistance,
            PieceScoreDistribution.FromNormalized(probabilities));
    }

    private float DistanceToNearestPrototype(OklabColor color, PieceColorModel model)
    {
        var bestSquared = float.PositiveInfinity;
        foreach (var prototype in model.PrototypeSpan)
        {
            bestSquared = MathF.Min(
                bestSquared,
                color.DistanceSquared(prototype, _options.LuminanceWeight));
        }

        return MathF.Sqrt(bestSquared);
    }

    private float AcceptanceRadius(PieceColorModel model) => Math.Clamp(
        model.Dispersion * _options.DispersionMultiplier,
        _options.MinimumPixelRadius,
        _options.MaximumPixelDistance);

    private uint[] BuildFiveBitLookup()
    {
        var lookup = new uint[32 * 32 * 32];
        for (var red = 0; red < 32; red++)
        {
            var redByte = QuantizedBinCenter(red);
            for (var green = 0; green < 32; green++)
            {
                var greenByte = QuantizedBinCenter(green);
                for (var blue = 0; blue < 32; blue++)
                {
                    var blueByte = QuantizedBinCenter(blue);
                    var index = (red << 10) | (green << 5) | blue;
                    lookup[index] = PackPixelMatch(ClassifyPixel(Bgra32.FromRgba(
                        redByte,
                        greenByte,
                        blueByte)));
                }
            }
        }

        return lookup;
    }

    private uint PackPixelMatch(PixelColorMatch match)
    {
        var confidence = (byte)Math.Clamp(
            (int)MathF.Round(match.Confidence * byte.MaxValue),
            0,
            byte.MaxValue);
        var normalizedDistance = float.IsFinite(match.Distance)
            ? Math.Clamp(match.Distance / _options.MaximumPixelDistance, 0f, 1f)
            : 1f;
        var distance = (ushort)Math.Clamp(
            (int)MathF.Round(normalizedDistance * ushort.MaxValue),
            0,
            ushort.MaxValue);

        return (uint)match.Kind |
            ((uint)match.Candidate << 4) |
            ((uint)confidence << 8) |
            ((uint)distance << 16);
    }

    private PixelColorMatch UnpackPixelMatch(uint packed)
    {
        var kind = (TetrominoKind)(packed & 0x0f);
        var candidate = (TetrominoKind)((packed >> 4) & 0x0f);
        var confidence = ((packed >> 8) & 0xff) / 255f;
        var distance = ((packed >> 16) & 0xffff) / 65535f * _options.MaximumPixelDistance;
        return new PixelColorMatch(kind, candidate, confidence, distance);
    }

    private static byte QuantizedBinCenter(int fiveBitValue) =>
        (byte)((fiveBitValue << 3) | 0b0000_0100);
}
