using TetrioParity.Vision.Recognition;

namespace TetrioParity.Vision.Temporal;

public sealed record ImmediateMinoStabilizerOptions
{
    public float MinimumObservationConfidence { get; init; } = 0.56f;

    /// <summary>A differing observation at or above this value switches on that same call.</summary>
    public float ImmediateSwitchConfidence { get; init; } = 0.80f;

    public float RelativeSwitchMargin { get; init; } = 0.10f;

    public float ChallengerEvidenceThreshold { get; init; } = 1.20f;

    public TimeSpan EvidenceHalfLife { get; init; } = TimeSpan.FromMilliseconds(120);

    public TimeSpan StateConfidenceHalfLife { get; init; } = TimeSpan.FromMilliseconds(400);

    public TimeSpan StaleAfter { get; init; } = TimeSpan.FromMilliseconds(350);

    internal void Validate()
    {
        ValidateProbability(MinimumObservationConfidence, nameof(MinimumObservationConfidence));
        ValidateProbability(ImmediateSwitchConfidence, nameof(ImmediateSwitchConfidence));
        ValidateProbability(RelativeSwitchMargin, nameof(RelativeSwitchMargin));

        if (ImmediateSwitchConfidence < MinimumObservationConfidence)
        {
            throw new ArgumentException("Immediate switch confidence must pass the observation gate.");
        }

        if (!float.IsFinite(ChallengerEvidenceThreshold) || ChallengerEvidenceThreshold <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(ChallengerEvidenceThreshold));
        }

        if (EvidenceHalfLife <= TimeSpan.Zero || StateConfidenceHalfLife <= TimeSpan.Zero || StaleAfter <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(EvidenceHalfLife));
        }
    }

    private static void ValidateProbability(float value, string name)
    {
        if (!float.IsFinite(value) || value < 0f || value > 1f)
        {
            throw new ArgumentOutOfRangeException(name);
        }
    }
}

public readonly record struct StabilizedMinoObservation(
    TetrominoKind Kind,
    float Confidence,
    bool Changed,
    bool RetainedPrevious,
    TimeSpan Timestamp);

/// <summary>
/// Confidence hysteresis without a fixed debounce window. A clear NEXT change
/// is published on its first frame; only ambiguous one-frame disagreements wait.
/// </summary>
public sealed class ImmediateMinoStabilizer
{
    private readonly ImmediateMinoStabilizerOptions _options;
    private TetrominoKind _current;
    private float _currentConfidence;
    private TetrominoKind _challenger;
    private float _challengerEvidence;
    private TimeSpan _lastTimestamp;
    private TimeSpan _lastAcceptedTimestamp;
    private bool _hasTimestamp;

    public ImmediateMinoStabilizer(ImmediateMinoStabilizerOptions? options = null)
    {
        _options = options ?? new ImmediateMinoStabilizerOptions();
        _options.Validate();
    }

    public TetrominoKind Current => _current;

    public void Reset()
    {
        _current = TetrominoKind.Unknown;
        _currentConfidence = 0f;
        _challenger = TetrominoKind.Unknown;
        _challengerEvidence = 0f;
        _lastTimestamp = default;
        _lastAcceptedTimestamp = default;
        _hasTimestamp = false;
    }

    public StabilizedMinoObservation Update(ColorClassification observation, TimeSpan timestamp)
    {
        if (timestamp < TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(timestamp));
        }

        if (_hasTimestamp && timestamp < _lastTimestamp)
        {
            throw new ArgumentException("Observation timestamps must be monotonic.", nameof(timestamp));
        }

        var elapsed = _hasTimestamp ? timestamp - _lastTimestamp : TimeSpan.Zero;
        _hasTimestamp = true;
        _lastTimestamp = timestamp;
        Decay(elapsed);

        if (!observation.IsAccepted || observation.Confidence < _options.MinimumObservationConfidence)
        {
            if (_current.IsPlayable() && timestamp - _lastAcceptedTimestamp <= _options.StaleAfter)
            {
                return new StabilizedMinoObservation(_current, _currentConfidence, false, true, timestamp);
            }

            var changedToUnknown = _current.IsPlayable();
            _current = TetrominoKind.Unknown;
            _currentConfidence = 0f;
            return new StabilizedMinoObservation(_current, 0f, changedToUnknown, false, timestamp);
        }

        var candidate = observation.Kind;
        if (candidate == _current)
        {
            _currentConfidence = MathF.Max(
                observation.Confidence,
                _currentConfidence + ((1f - _currentConfidence) * observation.Confidence * 0.25f));
            _lastAcceptedTimestamp = timestamp;
            ClearChallenger();
            return new StabilizedMinoObservation(_current, _currentConfidence, false, false, timestamp);
        }

        var switchImmediately = !_current.IsPlayable() ||
            observation.Confidence >= _options.ImmediateSwitchConfidence ||
            observation.Confidence >= _currentConfidence + _options.RelativeSwitchMargin;

        if (switchImmediately)
        {
            return SwitchTo(candidate, observation.Confidence, timestamp);
        }

        if (_challenger != candidate)
        {
            _challenger = candidate;
            _challengerEvidence = 0f;
        }

        var normalizedEvidence = Math.Clamp(
            (observation.Confidence - _options.MinimumObservationConfidence) /
            MathF.Max(0.001f, 1f - _options.MinimumObservationConfidence),
            0f,
            1f);
        _challengerEvidence += normalizedEvidence;

        if (_challengerEvidence >= _options.ChallengerEvidenceThreshold)
        {
            return SwitchTo(candidate, observation.Confidence, timestamp);
        }

        return new StabilizedMinoObservation(_current, _currentConfidence, false, true, timestamp);
    }

    private StabilizedMinoObservation SwitchTo(
        TetrominoKind candidate,
        float confidence,
        TimeSpan timestamp)
    {
        var changed = candidate != _current;
        _current = candidate;
        _currentConfidence = confidence;
        _lastAcceptedTimestamp = timestamp;
        ClearChallenger();
        return new StabilizedMinoObservation(_current, _currentConfidence, changed, false, timestamp);
    }

    private void Decay(TimeSpan elapsed)
    {
        if (elapsed <= TimeSpan.Zero)
        {
            return;
        }

        _currentConfidence *= HalfLifeFactor(elapsed, _options.StateConfidenceHalfLife);
        _challengerEvidence *= HalfLifeFactor(elapsed, _options.EvidenceHalfLife);
    }

    private static float HalfLifeFactor(TimeSpan elapsed, TimeSpan halfLife) =>
        MathF.Pow(0.5f, (float)(elapsed.TotalSeconds / halfLife.TotalSeconds));

    private void ClearChallenger()
    {
        _challenger = TetrominoKind.Unknown;
        _challengerEvidence = 0f;
    }
}
