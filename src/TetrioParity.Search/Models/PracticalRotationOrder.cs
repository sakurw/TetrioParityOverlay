using TetrioParity.Core.Gameplay;

namespace TetrioParity.Search.Models;

/// <summary>Search traversal/display preference, never a reachability or parity rule.</summary>
public static class PracticalRotationOrder
{
    public static IReadOnlyList<RotationState> Values { get; } = Array.AsReadOnly(
        new[] { RotationState.Reverse, RotationState.Right, RotationState.Left, RotationState.Spawn });

    public static int Priority(RotationState rotation) => rotation switch
    {
        RotationState.Reverse => 0,
        RotationState.Right or RotationState.Left => 1,
        RotationState.Spawn => 2,
        _ => 3,
    };
}
