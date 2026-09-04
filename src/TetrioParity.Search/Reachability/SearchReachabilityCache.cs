using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Reachability;

/// <summary>
/// Small request-scoped cache for expensive reachability enumerations.
/// Insertion stops at the fixed capacity; a miss is always recomputed, so
/// cache pressure cannot change search correctness or completeness.
/// </summary>
internal sealed class SearchReachabilityCache
{
    private readonly int _capacity;
    private readonly Dictionary<CacheKey, ReachabilityEnumeration> _entries;

    public SearchReachabilityCache(int capacity)
    {
        if (capacity <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(capacity));
        }

        _capacity = capacity;
        _entries = new Dictionary<CacheKey, ReachabilityEnumeration>(capacity);
    }

    public bool TryGet(
        SearchBoard board,
        CellKind piece,
        string movementProfileId,
        out ReachabilityEnumeration result) =>
        _entries.TryGetValue(
            new CacheKey(board, piece, movementProfileId),
            out result!);

    public void TryAdd(
        SearchBoard board,
        CellKind piece,
        string movementProfileId,
        ReachabilityEnumeration result)
    {
        ArgumentNullException.ThrowIfNull(result);
        if (_entries.Count >= _capacity)
        {
            return;
        }

        _entries.TryAdd(new CacheKey(board, piece, movementProfileId), result);
    }

    public ReachabilityEnumeration GetOrEnumerate(
        SearchBoard board,
        CellKind piece,
        MovementRuleProfile movementRules,
        ISearchReachableLockEnumerator reachability,
        CancellationToken cancellationToken,
        out bool cacheHit)
    {
        ArgumentNullException.ThrowIfNull(movementRules);
        ArgumentNullException.ThrowIfNull(reachability);
        cancellationToken.ThrowIfCancellationRequested();
        if (TryGet(board, piece, movementRules.Id, out var cached))
        {
            cacheHit = true;
            return cached;
        }

        var result = reachability.Enumerate(
            board,
            piece,
            movementRules,
            cancellationToken);
        TryAdd(board, piece, movementRules.Id, result);
        cacheHit = false;
        return result;
    }

    private readonly record struct CacheKey(
        SearchBoard Board,
        CellKind Piece,
        string MovementProfileId);
}
