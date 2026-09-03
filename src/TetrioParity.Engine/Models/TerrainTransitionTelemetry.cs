using System.Collections.ObjectModel;
using TetrioParity.Core.ParityTracking;

namespace TetrioParity.Engine.Models;

/// <summary>
/// Immutable post-commit result of evaluating every authoritative placement
/// interpretation through the unified terrain-transition engine.
/// </summary>
public sealed class TerrainTransitionTelemetry
{
    /// <summary>
    /// Creates telemetry with one positionally matching result for every
    /// retained placement interpretation.
    /// </summary>
    public TerrainTransitionTelemetry(
        IReadOnlyList<LockedPlacementTransition> placementTransitions,
        IReadOnlyList<TerrainTransitionResult> results,
        TransitionConsensus consensus,
        ParityFrame? canonicalFrame)
    {
        ArgumentNullException.ThrowIfNull(placementTransitions);
        ArgumentNullException.ThrowIfNull(results);
        Consensus = consensus ?? throw new ArgumentNullException(nameof(consensus));
        if (placementTransitions.Count != results.Count)
        {
            throw new ArgumentException(
                "Each placement transition must have exactly one matching result.",
                nameof(results));
        }

        if (placementTransitions.Any(static placement => placement is null))
        {
            throw new ArgumentException(
                "Placement transitions cannot contain null.",
                nameof(placementTransitions));
        }

        if (results.Any(static result => result is null))
        {
            throw new ArgumentException("Results cannot contain null.", nameof(results));
        }

        PlacementTransitions = new ReadOnlyCollection<LockedPlacementTransition>(
            placementTransitions.ToArray());
        Results = new ReadOnlyCollection<TerrainTransitionResult>(results.ToArray());
        CanonicalFrame = canonicalFrame;
    }

    /// <summary>Gets every authoritative placement interpretation.</summary>
    public IReadOnlyList<LockedPlacementTransition> PlacementTransitions { get; }

    /// <summary>
    /// Gets one engine result per placement interpretation, in matching order.
    /// Results are canonical-frame evaluations when <see cref="CanonicalFrame"/>
    /// is set; otherwise they are fail-closed probe results.
    /// </summary>
    public IReadOnlyList<TerrainTransitionResult> Results { get; }

    /// <summary>Gets consensus across every retained placement interpretation.</summary>
    public TransitionConsensus Consensus { get; }

    /// <summary>
    /// Gets the shared event frame used for the final pass, or null when a safe
    /// common frame could not be established.
    /// </summary>
    public ParityFrame? CanonicalFrame { get; }
}
