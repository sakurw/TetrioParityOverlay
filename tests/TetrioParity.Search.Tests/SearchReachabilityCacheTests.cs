using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Reachability;

internal static class SearchReachabilityCacheTests
{
    public static void Register(Action<string, Action> run)
    {
        run("byte cache evicts LRU and touches hits", LruTouchAndEviction);
        run("byte cache rejects oversized payloads", SizeCapAndOversized);
        run("cache key isolates movement semantics", MovementSemantics);
        run("cache key includes full board", ChangedBoard);
        run("cancellation never inserts a result", CancellationNeverInserts);
        run("custom enumerators use reference identity", CustomEnumeratorIdentity);
        run("default Core wrappers share semantics", DefaultWrappersShare);
        run("legacy count capacity stops admission", LegacyCountCapacity);
        run("legacy string API remains compatible", LegacyStringApi);
    }

    private static void LruTouchAndEviction()
    {
        var unit = EmptyEntrySize();
        var cache = new SearchReachabilityCache(checked(unit * 2));
        var source = new CountingEnumerator();
        var a = SearchBoard.Empty;
        var b = a.WithCell(0, 0);
        var c = a.WithCell(1, 0);

        Get(cache, a, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var aMiss);
        Get(cache, b, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var bMiss);
        Get(cache, a, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var aTouch);
        Get(cache, c, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var cMiss);
        Get(cache, a, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var aHit);
        Get(cache, b, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var bEvicted);

        Require(!aMiss && !bMiss && aTouch && !cMiss && aHit && !bEvicted,
            "Unexpected LRU hit sequence.");
        Equal(1, source.CallsFor(a, CellKind.T));
        Equal(2, source.CallsFor(b, CellKind.T));
        Equal(1, source.CallsFor(c, CellKind.T));
        Equal(2, cache.Count);
        Equal(2L, cache.Hits);
        Equal(4L, cache.Misses);
        Equal(2L, cache.Evictions);
        Require(cache.EstimatedRetainedBytes <= cache.CapacityBytes,
            "Retained estimate exceeded capacity.");
    }

    private static void SizeCapAndOversized()
    {
        var cache = new SearchReachabilityCache(EmptyEntrySize());
        var source = new CountingEnumerator(
            static (piece, _) => Result(piece, lockCount: 16));
        Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, source, out var first);
        Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, source, out var second);

        Require(!first && !second, "Oversized payload was cached.");
        Equal(2, source.TotalCalls);
        Equal(0, cache.Count);
        Equal(0L, cache.EstimatedRetainedBytes);

        var admitted = new SearchReachabilityCache(long.MaxValue);
        Get(admitted, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, new CountingEnumerator(), out _);
        Require(admitted.Count == 1 && admitted.EstimatedRetainedBytes > 0,
            "Probe entry was not admitted.");
        admitted.Clear();
        Equal(0, admitted.Count);
        Equal(0L, admitted.EstimatedRetainedBytes);
        Equal(0L, admitted.Hits);
        Equal(0L, admitted.Misses);
        Equal(0L, admitted.Evictions);
    }

    private static void MovementSemantics()
    {
        var provider = new SrsKickProvider(SrsKickVariant.Srs);
        var profiles = new[]
        {
            new MovementRuleProfile("same", provider, true, true),
            new MovementRuleProfile("same", provider, false, true),
            new MovementRuleProfile("same", provider, true, false),
            new MovementRuleProfile("same", new SrsKickProvider(SrsKickVariant.Srs), true, true),
            new MovementRuleProfile("same", new SrsKickProvider(SrsKickVariant.SrsPlus), true, true),
        };
        var cache = new SearchReachabilityCache(long.MaxValue);
        var source = new CountingEnumerator();
        foreach (var profile in profiles)
        {
            Get(cache, SearchBoard.Empty, CellKind.T, profile, source, out var hit);
            Require(!hit, "Different movement semantics produced a false hit.");
        }

        foreach (var profile in profiles)
        {
            Get(cache, SearchBoard.Empty, CellKind.T, profile, source, out var hit);
            Require(hit, "Identical movement semantics missed.");
        }

        Equal(profiles.Length, source.TotalCalls);
        Equal(profiles.Length, cache.Count);

        var mutable = new DirectOnlyKickProvider("same");
        var custom = new MovementRuleProfile("same", mutable);
        Get(cache, SearchBoard.Empty, CellKind.T, custom, source, out var customFirst);
        mutable.Revision++;
        Get(cache, SearchBoard.Empty, CellKind.T, custom, source, out var customSecond);
        Require(!customFirst && !customSecond,
            "Non-built-in mutable provider was cached.");
        Equal(profiles.Length + 2, source.TotalCalls);
        Equal(profiles.Length, cache.Count);
    }

    private static void ChangedBoard()
    {
        var cache = new SearchReachabilityCache(long.MaxValue);
        var source = new CountingEnumerator();
        var original = SearchBoard.Empty;
        var changed = original.WithCell(9, 39);
        Get(cache, original, CellKind.I, MovementRuleProfile.TetrioSrsPlus, source, out var a);
        Get(cache, changed, CellKind.I, MovementRuleProfile.TetrioSrsPlus, source, out var b);
        Get(cache, original, CellKind.I, MovementRuleProfile.TetrioSrsPlus, source, out var repeat);
        Require(!a && !b && repeat, "Full board occupancy was not isolated.");
        Equal(2, source.TotalCalls);
    }

    private static void CancellationNeverInserts()
    {
        var cache = new SearchReachabilityCache(long.MaxValue);
        var beforeSource = new CountingEnumerator();
        using (var before = new CancellationTokenSource())
        {
            before.Cancel();
            Throws<OperationCanceledException>(() => Get(cache, SearchBoard.Empty, CellKind.T,
                MovementRuleProfile.TetrioSrsPlus, beforeSource, out _, before.Token));
        }
        Equal(0, beforeSource.TotalCalls);
        Equal(0, cache.Count);

        using var after = new CancellationTokenSource();
        var afterSource = new CountingEnumerator(afterEnumeration: after.Cancel);
        Throws<OperationCanceledException>(() => Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, afterSource, out _, after.Token));
        Equal(1, afterSource.TotalCalls);
        Equal(0, cache.Count);

        var retry = new CountingEnumerator();
        Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, retry, out var retryHit);
        Require(!retryHit && retry.TotalCalls == 1,
            "Canceled result leaked into the cache.");
    }

    private static void CustomEnumeratorIdentity()
    {
        var cache = new SearchReachabilityCache(long.MaxValue);
        var first = new EqualButDistinctEnumerator();
        var second = new EqualButDistinctEnumerator();
        Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, first, out var firstMiss);
        Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, second, out var secondMiss);
        Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, first, out var firstHit);
        Require(!firstMiss && !secondMiss && firstHit,
            "Custom enumerator identity collided.");
        Equal(1, first.Calls);
        Equal(1, second.Calls);
        Equal(2, cache.Count);
    }

    private static void DefaultWrappersShare()
    {
        var cache = new SearchReachabilityCache(long.MaxValue);
        var first = Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            new SearchBoardReachableLockEnumerator(), out var firstHit);
        var second = Get(cache, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            new SearchBoardReachableLockEnumerator(), out var secondHit);
        Require(!firstHit && secondHit && ReferenceEquals(first, second),
            "Equivalent default Core wrappers did not share.");
        Equal(1, cache.Count);
    }

    private static void LegacyCountCapacity()
    {
        var cache = new SearchReachabilityCache(capacity: 2);
        var source = new CountingEnumerator();
        var first = SearchBoard.Empty;
        var second = first.WithCell(0, 0);
        var overflow = first.WithCell(1, 0);
        Get(cache, first, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out _);
        Get(cache, second, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out _);
        Get(cache, overflow, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var miss1);
        Get(cache, overflow, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var miss2);
        Get(cache, first, CellKind.T, MovementRuleProfile.TetrioSrsPlus, source, out var hit);
        Require(!miss1 && !miss2 && hit, "Legacy admission semantics changed.");
        Equal(2, source.CallsFor(overflow, CellKind.T));
        Equal(1, source.CallsFor(first, CellKind.T));
        Equal(2, cache.Count);
        Equal(0L, cache.Evictions);
        Equal(long.MaxValue, cache.CapacityBytes);
    }

    private static void LegacyStringApi()
    {
        var cache = new SearchReachabilityCache(capacity: 1);
        var first = Result(CellKind.T);
        cache.TryAdd(SearchBoard.Empty, CellKind.T, "legacy", first);
        cache.TryAdd(SearchBoard.Empty.WithCell(0, 0), CellKind.I,
            "legacy", Result(CellKind.I));
        Require(cache.TryGet(SearchBoard.Empty, CellKind.T, "legacy", out var cached) &&
                ReferenceEquals(first, cached), "Legacy API did not round-trip.");
        Require(!cache.TryGet(SearchBoard.Empty.WithCell(0, 0), CellKind.I,
            "legacy", out _), "Legacy API exceeded count capacity.");
    }

    private static long EmptyEntrySize()
    {
        var probe = new SearchReachabilityCache(long.MaxValue);
        Get(probe, SearchBoard.Empty, CellKind.T,
            MovementRuleProfile.TetrioSrsPlus, new CountingEnumerator(), out _);
        Require(probe.EstimatedRetainedBytes > 0, "Empty entry had no estimate.");
        return probe.EstimatedRetainedBytes;
    }

    private static ReachabilityEnumeration Get(SearchReachabilityCache cache,
        SearchBoard board, CellKind piece, MovementRuleProfile rules,
        ISearchReachableLockEnumerator source, out bool hit,
        CancellationToken cancellationToken = default) =>
        cache.GetOrEnumerate(board, piece, rules, source, cancellationToken, out hit);

    private static ReachabilityEnumeration Result(CellKind piece, int lockCount = 0) =>
        new(piece, Enumerable.Range(0, lockCount).Select(index =>
            new ReachableLockPose(TetrominoGeometry.CreatePose(piece,
                RotationState.Spawn, index % 7, index / 7), [])), lockCount);

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
    }

    private static void Require(bool value, string reason)
    {
        if (!value) throw new InvalidOperationException(reason);
    }

    private static void Throws<TException>(Action action) where TException : Exception
    {
        try { action(); }
        catch (TException) { return; }
        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private sealed class CountingEnumerator : ISearchReachableLockEnumerator
    {
        private readonly Func<CellKind, SearchBoard, ReachabilityEnumeration> _factory;
        private readonly Action? _afterEnumeration;
        private readonly Dictionary<(SearchBoard, CellKind), int> _calls = [];

        public CountingEnumerator(
            Func<CellKind, SearchBoard, ReachabilityEnumeration>? factory = null,
            Action? afterEnumeration = null)
        {
            _factory = factory ?? (static (piece, _) => Result(piece));
            _afterEnumeration = afterEnumeration;
        }

        public int TotalCalls { get; private set; }
        public int CallsFor(SearchBoard board, CellKind piece) =>
            _calls.GetValueOrDefault((board, piece));

        public ReachabilityEnumeration Enumerate(SearchBoard board, CellKind piece,
            MovementRuleProfile movementRules, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            TotalCalls++;
            _calls[(board, piece)] = CallsFor(board, piece) + 1;
            var result = _factory(piece, board);
            _afterEnumeration?.Invoke();
            return result;
        }
    }

    private sealed class EqualButDistinctEnumerator : ISearchReachableLockEnumerator
    {
        public int Calls { get; private set; }
        public ReachabilityEnumeration Enumerate(SearchBoard board, CellKind piece,
            MovementRuleProfile movementRules, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Calls++;
            return Result(piece);
        }
        public override bool Equals(object? obj) => obj is EqualButDistinctEnumerator;
        public override int GetHashCode() => 0;
    }

    private sealed class DirectOnlyKickProvider(string profileId) : IRotationKickProvider
    {
        private static readonly IReadOnlyList<RotationKickAttempt> Attempts =
            [new RotationKickAttempt(KickOffset.Zero, 0, null)];
        public string ProfileId { get; } = profileId;
        public int Revision { get; set; }
        public IReadOnlyList<RotationKickAttempt> GetKickAttempts(
            CellKind piece, RotationState from, RotationState to) => Attempts;
    }
}
