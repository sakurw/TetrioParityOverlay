using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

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

    public ReachabilityEnumeration Enumerate(
        SearchBoard board,
        CellKind piece,
        MovementRuleProfile movementRules,
        CancellationToken cancellationToken = default) =>
        _inner.Enumerate(
            board.ToBoardSnapshot(),
            piece,
            movementRules,
            cancellationToken);
}
