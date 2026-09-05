using System.Runtime.CompilerServices;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Reachability;

/// <summary>
/// Request-scoped cache for expensive reachability enumerations. The legacy
/// entry-count constructor retains stop-admission behavior, while the byte
/// constructor uses least-recently-used eviction. A miss is always recomputed,
/// so cache pressure cannot change search correctness or completeness.
/// </summary>
internal sealed class SearchReachabilityCache
{
    private const long EntryInfrastructureBytes = 512;
    private const long EnumerationInfrastructureBytes = 256;
    private const long LockPayloadBytes = 256;
    private const long RotationEdgePayloadBytes = 384;

    private static readonly object DefaultEnumeratorSemantics = new();
    private static readonly object LegacyProviderSemantics = new();
    private static readonly object LegacyEnumeratorSemantics = new();

    private readonly int? _entryCapacity;
    private readonly bool _evictOnPressure;
    private readonly Dictionary<CacheKey, CacheEntry> _entries;
    private readonly LinkedList<CacheKey> _leastRecentlyUsed = [];

    public SearchReachabilityCache(int capacity)
    {
        if (capacity <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(capacity));
        }

        _entryCapacity = capacity;
        _evictOnPressure = false;
        CapacityBytes = long.MaxValue;
        _entries = new Dictionary<CacheKey, CacheEntry>(capacity);
    }

    public SearchReachabilityCache(long maxEstimatedBytes)
    {
        if (maxEstimatedBytes < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxEstimatedBytes));
        }

        _entryCapacity = null;
        _evictOnPressure = true;
        CapacityBytes = maxEstimatedBytes;
        _entries = [];
    }

    public int Count => _entries.Count;

    public long EstimatedRetainedBytes { get; private set; }

    public long CapacityBytes { get; }

    public long Hits { get; private set; }

    public long Misses { get; private set; }

    public long Evictions { get; private set; }

    public bool TryGet(
        SearchBoard board,
        CellKind piece,
        string movementProfileId,
        out ReachabilityEnumeration result) =>
        TryGet(CreateLegacyKey(board, piece, movementProfileId), out result);

    public void TryAdd(
        SearchBoard board,
        CellKind piece,
        string movementProfileId,
        ReachabilityEnumeration result)
    {
        ArgumentNullException.ThrowIfNull(result);
        TryAdd(CreateLegacyKey(board, piece, movementProfileId), result);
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

        var isCacheable = TryCreateKey(
            board,
            piece,
            movementRules,
            reachability,
            out var key);
        if (isCacheable && TryGet(key, out var cached))
        {
            cacheHit = true;
            return cached;
        }

        if (!isCacheable)
        {
            Misses = IncrementSaturated(Misses);
        }

        var result = reachability.Enumerate(
            board,
            piece,
            movementRules,
            cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        if (isCacheable)
        {
            TryAdd(key, result);
        }

        cacheHit = false;
        return result;
    }

    /// <summary>Clears entries and lifetime statistics for this cache instance.</summary>
    public void Clear()
    {
        _entries.Clear();
        _leastRecentlyUsed.Clear();
        EstimatedRetainedBytes = 0;
        Hits = 0;
        Misses = 0;
        Evictions = 0;
    }

    private bool TryGet(CacheKey key, out ReachabilityEnumeration result)
    {
        if (_entries.TryGetValue(key, out var entry))
        {
            Touch(entry);
            Hits = IncrementSaturated(Hits);
            result = entry.Result;
            return true;
        }

        Misses = IncrementSaturated(Misses);
        result = null!;
        return false;
    }

    private void TryAdd(CacheKey key, ReachabilityEnumeration result)
    {
        ArgumentNullException.ThrowIfNull(result);
        if (_entries.ContainsKey(key))
        {
            return;
        }

        var estimatedBytes = EstimateRetainedBytes(key, result);
        if (_evictOnPressure)
        {
            if (estimatedBytes > CapacityBytes)
            {
                return;
            }

            while (_entries.Count > 0 &&
                   EstimatedRetainedBytes > CapacityBytes - estimatedBytes)
            {
                EvictLeastRecentlyUsed();
            }
        }
        else if (_entries.Count >= _entryCapacity!.Value)
        {
            return;
        }

        var node = _leastRecentlyUsed.AddLast(key);
        _entries.Add(key, new CacheEntry(result, estimatedBytes, node));
        EstimatedRetainedBytes = AddSaturated(
            EstimatedRetainedBytes,
            estimatedBytes);
    }

    private void Touch(CacheEntry entry)
    {
        if (entry.RecencyNode.List is null ||
            ReferenceEquals(_leastRecentlyUsed.Last, entry.RecencyNode))
        {
            return;
        }

        _leastRecentlyUsed.Remove(entry.RecencyNode);
        _leastRecentlyUsed.AddLast(entry.RecencyNode);
    }

    private void EvictLeastRecentlyUsed()
    {
        var oldest = _leastRecentlyUsed.First;
        if (oldest is null)
        {
            return;
        }

        _leastRecentlyUsed.RemoveFirst();
        if (_entries.Remove(oldest.Value, out var removed))
        {
            EstimatedRetainedBytes -= removed.EstimatedBytes;
            Evictions = IncrementSaturated(Evictions);
        }
    }

    private static bool TryCreateKey(
        SearchBoard board,
        CellKind piece,
        MovementRuleProfile movementRules,
        ISearchReachableLockEnumerator reachability,
        out CacheKey key)
    {
        // Unknown providers may expose mutable tables behind a stable object.
        // Bypassing them is preferable to a false hit with different semantics.
        if (movementRules.KickProvider is not SrsKickProvider kickProvider)
        {
            key = default;
            return false;
        }

        var enumeratorSemantics =
            reachability is SearchBoardReachableLockEnumerator adapter &&
            adapter.UsesDefaultInner
                ? DefaultEnumeratorSemantics
                : reachability;
        key = new CacheKey(
            board,
            piece,
            movementRules.Id,
            movementRules.Allow180,
            movementRules.SupportsTetrioSpinRecognition,
            kickProvider.ProfileId,
            (int)kickProvider.Variant,
            TetrominoGeometry.SpawnX,
            TetrominoGeometry.SpawnY,
            new ReferenceIdentity(kickProvider),
            new ReferenceIdentity(enumeratorSemantics),
            IsLegacy: false);
        return true;
    }

    private static CacheKey CreateLegacyKey(
        SearchBoard board,
        CellKind piece,
        string movementProfileId) =>
        new(
            board,
            piece,
            movementProfileId,
            Allow180: false,
            SupportsTetrioSpinRecognition: false,
            KickProfileId: string.Empty,
            KickVariant: -1,
            TetrominoGeometry.SpawnX,
            TetrominoGeometry.SpawnY,
            new ReferenceIdentity(LegacyProviderSemantics),
            new ReferenceIdentity(LegacyEnumeratorSemantics),
            IsLegacy: true);

    private static long EstimateRetainedBytes(
        CacheKey key,
        ReachabilityEnumeration result)
    {
        var bytes = AddSaturated(
            EntryInfrastructureBytes,
            EnumerationInfrastructureBytes);
        bytes = AddSaturated(bytes, EstimateStringBytes(key.MovementProfileId));
        bytes = AddSaturated(bytes, EstimateStringBytes(key.KickProfileId));
        foreach (var reachableLock in result.Locks)
        {
            bytes = AddSaturated(bytes, LockPayloadBytes);
            bytes = AddSaturated(
                bytes,
                MultiplySaturated(
                    reachableLock.RotationEndEdges.Count,
                    RotationEdgePayloadBytes));
        }

        return bytes;
    }

    private static long EstimateStringBytes(string? value) =>
        value is null
            ? 0
            : AddSaturated(64, MultiplySaturated(value.Length, sizeof(char)));

    private static long AddSaturated(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0
            ? 0
            : left > long.MaxValue / right
                ? long.MaxValue
                : left * right;

    private static long IncrementSaturated(long value) =>
        value == long.MaxValue ? long.MaxValue : value + 1;

    private sealed record CacheEntry(
        ReachabilityEnumeration Result,
        long EstimatedBytes,
        LinkedListNode<CacheKey> RecencyNode);

    private readonly record struct CacheKey(
        SearchBoard Board,
        CellKind Piece,
        string MovementProfileId,
        bool Allow180,
        bool SupportsTetrioSpinRecognition,
        string KickProfileId,
        int KickVariant,
        int SpawnX,
        int SpawnY,
        ReferenceIdentity KickProviderIdentity,
        ReferenceIdentity EnumeratorIdentity,
        bool IsLegacy);

    private readonly struct ReferenceIdentity : IEquatable<ReferenceIdentity>
    {
        private readonly object? _instance;

        public ReferenceIdentity(object instance)
        {
            _instance = instance ?? throw new ArgumentNullException(nameof(instance));
        }

        public bool Equals(ReferenceIdentity other) =>
            ReferenceEquals(_instance, other._instance);

        public override bool Equals(object? obj) =>
            obj is ReferenceIdentity other && Equals(other);

        public override int GetHashCode() =>
            _instance is null ? 0 : RuntimeHelpers.GetHashCode(_instance);
    }
}
