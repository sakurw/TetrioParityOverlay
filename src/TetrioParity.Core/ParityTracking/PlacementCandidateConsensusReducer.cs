namespace TetrioParity.Core.ParityTracking;

/// <summary>
/// Reduces every plausible locked-placement result without selecting a
/// candidate by ordering.
/// </summary>
public interface IPlacementCandidateConsensusReducer
{
    /// <summary>
    /// Returns a fail-closed consensus across all placement candidates and all
    /// target recounts carried by those candidates.
    /// </summary>
    TransitionConsensus Reduce(IReadOnlyList<TerrainTransitionResult> results);
}

/// <summary>
/// Validates each placement candidate through the single-result reducer, then
/// compares every directly recounted target state in one shared target frame.
/// </summary>
public sealed class PlacementCandidateConsensusReducer : IPlacementCandidateConsensusReducer
{
    private readonly ITransitionConsensusReducer _singleResultReducer;

    /// <summary>Creates a reducer backed by the canonical single-result validator.</summary>
    public PlacementCandidateConsensusReducer(
        ITransitionConsensusReducer? singleResultReducer = null)
    {
        _singleResultReducer = singleResultReducer ?? new TransitionConsensusReducer();
    }

    /// <inheritdoc />
    public TransitionConsensus Reduce(IReadOnlyList<TerrainTransitionResult> results)
    {
        ArgumentNullException.ThrowIfNull(results);
        if (results.Count == 0)
        {
            return Unknown("Placement-candidate consensus requires at least one result.");
        }

        var singleResultConsensus = new TransitionConsensus[results.Count];
        for (var index = 0; index < results.Count; index++)
        {
            var result = results[index];
            if (result is null)
            {
                return Unknown("Placement-candidate consensus cannot include a null result.");
            }

            singleResultConsensus[index] = _singleResultReducer.Reduce(result);
        }

        if (results.Any(result =>
                result.ScopeStatus != TransitionScopeStatus.ExactAffine ||
                result.Targets.Count == 0 ||
                result.Targets.Any(target =>
                    target.ScopeStatus != TransitionScopeStatus.ExactAffine ||
                    target.TargetParity is null)) ||
            singleResultConsensus.Any(consensus =>
                consensus.Status == TransitionConsensusStatus.Unknown))
        {
            return Unknown(
                "Every placement candidate must have exact, internally consistent target recounts.");
        }

        var targets = results.SelectMany(result => result.Targets).ToArray();
        var sharedFrame = targets[0].TargetFrame;
        if (targets.Any(target => target.TargetFrame != sharedFrame))
        {
            return Unknown(
                "Every placement candidate must be evaluated in the same target frame.");
        }

        var rawStates = targets
            .Select(target => FrameRebaseResolver.ToRaw(target.TargetParity!))
            .ToArray();
        var projectedStates = rawStates.Select(PttProjection.Project).ToArray();
        if (rawStates.All(state => state == rawStates[0]))
        {
            return new(
                TransitionConsensusStatus.Confirmed,
                rawStates[0],
                projectedStates[0],
                projectedStates[0].Group,
                null);
        }

        if (projectedStates.All(state => state.Group == projectedStates[0].Group))
        {
            return new(
                TransitionConsensusStatus.GroupConfirmed,
                null,
                null,
                projectedStates[0].Group,
                "All placement candidates remain in one PTT group but have different phases.");
        }

        return new(
            TransitionConsensusStatus.Conditional,
            null,
            null,
            null,
            "Exact placement candidates lead to different PTT groups; present every condition.");
    }

    private static TransitionConsensus Unknown(string diagnostic) => new(
        TransitionConsensusStatus.Unknown,
        null,
        null,
        null,
        diagnostic);
}
