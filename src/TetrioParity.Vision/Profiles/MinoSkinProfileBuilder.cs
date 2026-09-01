using TetrioParity.Vision.Color;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Vision.Profiles;

public sealed record MinoSkinProfileBuilderOptions
{
    public string ProfileId { get; init; } = "tetrio-connected";

    public float TileInsetFraction { get; init; } = 0.125f;

    public int SampleStepPixels { get; init; } = 2;

    public byte MinimumAlpha { get; init; } = 96;

    public int PrototypeCount { get; init; } = 3;

    public float OutlierTrimFraction { get; init; } = 0.08f;

    public float LuminanceWeight { get; init; } = 0.45f;

    public float MinimumDispersion { get; init; } = 0.012f;

    public int MinimumSamplesPerPiece { get; init; } = 64;

    internal void Validate()
    {
        if (string.IsNullOrWhiteSpace(ProfileId))
        {
            throw new ArgumentException("A profile ID is required.", nameof(ProfileId));
        }

        if (!float.IsFinite(TileInsetFraction) || TileInsetFraction < 0f || TileInsetFraction >= 0.45f)
        {
            throw new ArgumentOutOfRangeException(nameof(TileInsetFraction));
        }

        if (SampleStepPixels <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(SampleStepPixels));
        }

        if (PrototypeCount is < 1 or > 5)
        {
            throw new ArgumentOutOfRangeException(nameof(PrototypeCount));
        }

        if (!float.IsFinite(OutlierTrimFraction) || OutlierTrimFraction < 0f || OutlierTrimFraction >= 0.4f)
        {
            throw new ArgumentOutOfRangeException(nameof(OutlierTrimFraction));
        }

        if (!float.IsFinite(LuminanceWeight) || LuminanceWeight <= 0f || LuminanceWeight > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(LuminanceWeight));
        }

        if (!float.IsFinite(MinimumDispersion) || MinimumDispersion <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumDispersion));
        }

        if (MinimumSamplesPerPiece < PrototypeCount)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumSamplesPerPiece));
        }
    }
}

/// <summary>
/// Learns piece colors directly from decoded skin pixels. It deliberately does
/// not decode PNGs, so the core remains dependency-free and can accept WPF,
/// Windows Imaging Component, ImageSharp or another caller-owned decoder.
/// </summary>
public static class MinoSkinProfileBuilder
{
    public static MinoColorProfile Build(
        BgraFrame atlas,
        MinoSkinLayout? layout = null,
        MinoSkinProfileBuilderOptions? options = null)
    {
        layout ??= MinoSkinLayout.StandardConnected1024;
        options ??= new MinoSkinProfileBuilderOptions();
        options.Validate();

        var models = new PieceColorModel[7];
        foreach (var group in layout.Groups)
        {
            var groupRectangle = layout.ToPixelRect(group);
            atlas.Validate(groupRectangle, nameof(layout));
            var samples = CollectSamples(atlas, group, layout.TileSize, options);

            if (samples.Count < options.MinimumSamplesPerPiece)
            {
                throw new InvalidOperationException(
                    $"The {group.Kind} skin group yielded only {samples.Count} usable pixels.");
            }

            models[group.Kind.ToProfileIndex()] = BuildModel(group.Kind, samples, options);
        }

        var minimumSeparation = float.PositiveInfinity;
        for (var first = 0; first < models.Length; first++)
        {
            for (var second = first + 1; second < models.Length; second++)
            {
                minimumSeparation = MathF.Min(
                    minimumSeparation,
                    models[first].Representative.Distance(
                        models[second].Representative,
                        options.LuminanceWeight));
            }
        }

        return new MinoColorProfile(options.ProfileId, models, minimumSeparation);
    }

    private static List<OklabColor> CollectSamples(
        BgraFrame atlas,
        SkinGroupRegion group,
        int tileSize,
        MinoSkinProfileBuilderOptions options)
    {
        var inset = Math.Max(1, (int)MathF.Round(tileSize * options.TileInsetFraction));
        var samplesPerTileAxis = Math.Max(1, (tileSize - (2 * inset)) / options.SampleStepPixels);
        var estimatedCount = checked(group.TileWidth * group.TileHeight * samplesPerTileAxis * samplesPerTileAxis);
        var samples = new List<OklabColor>(estimatedCount);

        for (var tileY = 0; tileY < group.TileHeight; tileY++)
        {
            var top = checked((group.TileY + tileY) * tileSize);
            for (var tileX = 0; tileX < group.TileWidth; tileX++)
            {
                var left = checked((group.TileX + tileX) * tileSize);
                var bottom = top + tileSize - inset;
                var right = left + tileSize - inset;

                for (var y = top + inset; y < bottom; y += options.SampleStepPixels)
                {
                    for (var x = left + inset; x < right; x += options.SampleStepPixels)
                    {
                        var pixel = atlas.GetPixelUnchecked(x, y);
                        if (pixel.A >= options.MinimumAlpha)
                        {
                            samples.Add(OklabColor.FromBgra(pixel));
                        }
                    }
                }
            }
        }

        return samples;
    }

    private static PieceColorModel BuildModel(
        TetrominoKind kind,
        List<OklabColor> sourceSamples,
        MinoSkinProfileBuilderOptions options)
    {
        var initialCenter = Median(sourceSamples.ToArray());
        var retained = sourceSamples.ToArray();
        Array.Sort(
            retained,
            (left, right) => left.DistanceSquared(initialCenter, options.LuminanceWeight)
                .CompareTo(right.DistanceSquared(initialCenter, options.LuminanceWeight)));

        var keepCount = Math.Max(
            options.MinimumSamplesPerPiece,
            (int)MathF.Round(retained.Length * (1f - options.OutlierTrimFraction)));
        if (keepCount < retained.Length)
        {
            Array.Resize(ref retained, keepCount);
        }

        var representative = Median(retained);
        Array.Sort(retained, static (left, right) => left.L.CompareTo(right.L));

        var prototypes = new OklabColor[options.PrototypeCount];
        for (var prototypeIndex = 0; prototypeIndex < prototypes.Length; prototypeIndex++)
        {
            var start = (retained.Length * prototypeIndex) / prototypes.Length;
            var end = (retained.Length * (prototypeIndex + 1)) / prototypes.Length;
            prototypes[prototypeIndex] = Median(retained.AsSpan(start, end - start));
        }

        var distances = new float[retained.Length];
        for (var sampleIndex = 0; sampleIndex < retained.Length; sampleIndex++)
        {
            var bestSquared = float.PositiveInfinity;
            foreach (var prototype in prototypes)
            {
                bestSquared = MathF.Min(
                    bestSquared,
                    retained[sampleIndex].DistanceSquared(prototype, options.LuminanceWeight));
            }

            distances[sampleIndex] = MathF.Sqrt(bestSquared);
        }

        Array.Sort(distances);
        var percentileIndex = Math.Min(distances.Length - 1, (int)(distances.Length * 0.90f));
        var dispersion = MathF.Max(options.MinimumDispersion, distances[percentileIndex]);

        return new PieceColorModel(
            kind,
            representative,
            prototypes,
            dispersion,
            sourceSamples.Count);
    }

    private static OklabColor Median(ReadOnlySpan<OklabColor> samples)
    {
        if (samples.IsEmpty)
        {
            throw new ArgumentException("At least one color sample is required.", nameof(samples));
        }

        var lightness = new float[samples.Length];
        var greenRed = new float[samples.Length];
        var blueYellow = new float[samples.Length];

        for (var index = 0; index < samples.Length; index++)
        {
            lightness[index] = samples[index].L;
            greenRed[index] = samples[index].A;
            blueYellow[index] = samples[index].B;
        }

        Array.Sort(lightness);
        Array.Sort(greenRed);
        Array.Sort(blueYellow);

        return new OklabColor(
            MedianSorted(lightness),
            MedianSorted(greenRed),
            MedianSorted(blueYellow));
    }

    private static float MedianSorted(float[] values)
    {
        var middle = values.Length / 2;
        return values.Length % 2 == 0
            ? (values[middle - 1] + values[middle]) * 0.5f
            : values[middle];
    }
}
