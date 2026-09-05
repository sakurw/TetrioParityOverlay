using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Reachability;

/// <summary>
/// Search-board boundary for the authoritative Core movement graph. Keeping
/// the edge-labelled BFS in Core prevents detection and search from drifting.
/// </summary>
public interface ISearchReachableLockEnumerator
{
    ReachabilityEnumeration Enumerate(
        SearchBoard board,
        CellKind piece,
        MovementRuleProfile movementRules,
        CancellationToken cancellationToken = default);
}

public sealed class SearchBoardReachableLockEnumerator : ISearchReachableLockEnumerator
{
    private readonly IReachableLockEnumerator _inner;

    public SearchBoardReachableLockEnumerator(IReachableLockEnumerator? inner = null)
    {
        _inner = inner ?? new ReachableLockEnumerator();
    }

    /// <summary>
    /// Gets whether this adapter delegates to the built-in Core reachability
    /// implementation. Separate adapters over that immutable implementation
    /// have identical enumeration semantics and may safely share cache entries.
    /// </summary>
    internal bool UsesDefaultInner => _inner is ReachableLockEnumerator;

    public ReachabilityEnumeration Enumerate(
        SearchBoard board,
        CellKind piece,
        MovementRuleProfile movementRules,
        CancellationToken cancellationToken = default)
    {
        var result = _inner.Enumerate(
            board.ToBoardSnapshot(),
            piece,
            movementRules,
            cancellationToken);
        return new ReachabilityEnumeration(piece,
            result.Locks.OrderBy(static item => PracticalRotationOrder.Priority(item.Pose.Rotation))
                .ThenBy(static item => item.Pose.OriginY).ThenBy(static item => item.Pose.OriginX),
            result.ReachableStateCount);
    }
}
