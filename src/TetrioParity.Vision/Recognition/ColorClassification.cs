namespace TetrioParity.Vision.Recognition;

/// <summary>A fixed-size probability distribution that does not allocate in the capture loop.</summary>
public readonly record struct PieceScoreDistribution(
    float Z,
    float L,
    float O,
    float S,
    float I,
    float J,
    float T)
{
    public float this[TetrominoKind kind] => kind switch
    {
        TetrominoKind.Z => Z,
        TetrominoKind.L => L,
        TetrominoKind.O => O,
        TetrominoKind.S => S,
        TetrominoKind.I => I,
        TetrominoKind.J => J,
        TetrominoKind.T => T,
        _ => 0f,
    };

    public static PieceScoreDistribution Empty => default;

    public static PieceScoreDistribution OneHot(TetrominoKind kind)
    {
        if (!kind.IsPlayable())
        {
            return Empty;
        }

        Span<float> values = stackalloc float[7];
        values[kind.ToProfileIndex()] = 1f;
        return FromNormalized(values);
    }

    internal static PieceScoreDistribution FromNormalized(ReadOnlySpan<float> values)
    {
        if (values.Length < 7)
        {
            throw new ArgumentException("Seven scores are required.", nameof(values));
        }

        return new PieceScoreDistribution(
            values[0], values[1], values[2], values[3], values[4], values[5], values[6]);
    }
}

/// <summary>
/// A raw color decision. Candidate is always the best color hypothesis; Kind is
/// Unknown when evidence or confidence did not pass the configured acceptance gate.
/// </summary>
public readonly record struct ColorClassification(
    TetrominoKind Kind,
    TetrominoKind Candidate,
    float Confidence,
    float ScoreMargin,
    int EvidenceSamples,
    int SamplesConsidered,
    float MeanDistance,
    PieceScoreDistribution Probabilities)
{
    public bool IsAccepted => Kind.IsPlayable();

    public static ColorClassification Accepted(TetrominoKind kind, float confidence)
    {
        if (!kind.IsPlayable())
        {
            throw new ArgumentOutOfRangeException(nameof(kind));
        }

        if (!float.IsFinite(confidence) || confidence < 0f || confidence > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(confidence));
        }

        return new ColorClassification(
            kind,
            kind,
            confidence,
            1f,
            1,
            1,
            0f,
            PieceScoreDistribution.OneHot(kind));
    }

    internal static ColorClassification NoEvidence(int samplesConsidered = 0) => new(
        TetrominoKind.Unknown,
        TetrominoKind.Unknown,
        0f,
        0f,
        0,
        samplesConsidered,
        float.PositiveInfinity,
        PieceScoreDistribution.Empty);
}

/// <summary>A single-pixel palette match used by automatic ROI localization.</summary>
public readonly record struct PixelColorMatch(
    TetrominoKind Kind,
    TetrominoKind Candidate,
    float Confidence,
    float Distance)
{
    public bool IsMatch => Kind.IsPlayable();

    internal static PixelColorMatch NoMatch => new(
        TetrominoKind.Unknown,
        TetrominoKind.Unknown,
        0f,
        float.PositiveInfinity);
}
