using System.Diagnostics;

namespace TetrioParity.Tetrio.Vision;

/// <summary>HOLD-only gates. They do not alter NEXT or board classification.</summary>
public sealed record TetrioHoldRecognizerOptions
{
    public int RequiredStableFrames { get; init; } = 2;
    public long RefreshIntervalTicks { get; init; } = Math.Max(1, Stopwatch.Frequency / 20);
    public long MaximumEvidenceGapTicks { get; init; } = Math.Max(1, Stopwatch.Frequency / 4);
    public int MinimumOpaqueSamples { get; init; } = 96;
    public int MinimumPieceSamples { get; init; } = 20;
    public float MinimumPieceFraction { get; init; } = 0.10f;
    public float MaximumPieceFraction { get; init; } = 0.46f;
    public float MinimumPieceConfidence { get; init; } = 0.72f;
    public float MinimumPieceScoreMargin { get; init; } = 0.55f;
    public float MinimumLayoutConfidence { get; init; } = 0.55f;
    public float MinimumOpaqueFraction { get; init; } = 0.94f;
    public float MaximumEmptyColorFraction { get; init; } = 0.015f;
    public float MinimumEmptyBackgroundFraction { get; init; } = 0.98f;
    public float MaximumEmptyLuminance { get; init; } = 0.32f;
    public float MaximumEmptyChroma { get; init; } = 0.035f;
    public float MaximumEmptyLuminanceStdDev { get; init; } = 0.012f;
    public float MaximumStableColorDistance { get; init; } = 0.035f;
    public float MaximumStableEvidenceFractionDelta { get; init; } = 0.06f;
    public float MaximumStableCentroidDelta { get; init; } = 0.08f;

    internal void Validate()
    {
        if (RequiredStableFrames is < 2 or > 8 || RefreshIntervalTicks <= 0 ||
            MaximumEvidenceGapTicks <= 0 || MinimumOpaqueSamples is < 1 or > 192 ||
            MinimumPieceSamples is < 1 or > 192)
            throw new ArgumentOutOfRangeException(nameof(RequiredStableFrames));

        ReadOnlySpan<float> fractions = [MinimumPieceFraction, MaximumPieceFraction, MinimumPieceConfidence,
            MinimumPieceScoreMargin, MinimumLayoutConfidence, MinimumOpaqueFraction,
            MaximumEmptyColorFraction, MinimumEmptyBackgroundFraction, MaximumEmptyLuminance,
            MaximumEmptyChroma, MaximumEmptyLuminanceStdDev, MaximumStableColorDistance,
            MaximumStableEvidenceFractionDelta, MaximumStableCentroidDelta];
        foreach (var fraction in fractions)
            if (!float.IsFinite(fraction) || fraction < 0 || fraction > 1)
                throw new ArgumentOutOfRangeException(nameof(MinimumPieceConfidence));
        if (MinimumPieceFraction <= MaximumEmptyColorFraction || MinimumOpaqueFraction <= 0 ||
            MinimumEmptyBackgroundFraction <= 0 || MaximumStableColorDistance <= 0 ||
            MaximumPieceFraction <= MinimumPieceFraction || MaximumStableCentroidDelta <= 0)
            throw new ArgumentOutOfRangeException(nameof(MinimumPieceFraction));
    }
}
