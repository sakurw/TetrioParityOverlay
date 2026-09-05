using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Structural;

internal static partial class PlacementCatalogCacheTests
{
    private static readonly AutoConstructionEnvelope StandardEnvelope =
        new(0, 8, 0, 7);

    public static void Register(Action<string, Action> run)
    {
        run("placement catalog cache keys exact board piece and envelope", KeyIsolationAndGoalReuse);
        run("placement catalog preserves goal filtering order and diagnostics", GoalFilteringAndLegacyOrder);
        run("placement catalog cache is byte bounded LRU", LruAndCapacityBypass);
        run("placement catalog cancellation never admits partial entries", CancellationNeverAdmitsPartial);
        run("placement catalog indexes equal brute force", IndexesMatchBruteForce);
    }

    private static void KeyIsolationAndGoalReuse()
    {
        var cache = new PlacementCatalogCache(long.MaxValue);
        var board = SearchBoard.Empty;
        var first = CreateCatalog(board, StandardEnvelope, SearchBitboard.Empty, cache);
        var firstPlacements = first.Catalog.Get(CellKind.J);
        var forbidden = firstPlacements[firstPlacements.Count / 2].Mask;
        var changedGoal = CreateCatalog(board, StandardEnvelope, forbidden, cache);
        var filtered = changedGoal.Catalog.Get(CellKind.J);

        Equal(1, cache.Count);
        Equal(1L, cache.Hits);
        Equal(1L, cache.Misses);
        SequenceEqual(
            firstPlacements.Where(placement => !placement.Mask.Intersects(forbidden)),
            filtered);

        var changedBoard = board.WithCell(9, 39);
        _ = CreateCatalog(
            changedBoard,
            StandardEnvelope,
            SearchBitboard.Empty,
            cache).Catalog.Get(CellKind.J);
        _ = CreateCatalog(
            board,
            StandardEnvelope with { MaxXExclusive = 7 },
            SearchBitboard.Empty,
            cache).Catalog.Get(CellKind.J);
        _ = CreateCatalog(
            board,
            StandardEnvelope,
            SearchBitboard.Empty,
            cache).Catalog.Get(CellKind.I);

        Equal(4, cache.Count);
        Equal(1L, cache.Hits);
        Equal(4L, cache.Misses);
        Require(cache.EstimatedRetainedBytes > 0 &&
                cache.EstimatedRetainedBytes <= cache.CapacityBytes,
            "Exact-key cache retained-size accounting was invalid.");

        cache.Clear();
        Equal(0, cache.Count);
        Equal(0L, cache.EstimatedRetainedBytes);
        Equal(0L, cache.Hits);
        Equal(0L, cache.Misses);
        Equal(0L, cache.Evictions);
    }

    private static void GoalFilteringAndLegacyOrder()
    {
        var cache = new PlacementCatalogCache(long.MaxValue);
        var empty = CreateCatalog(
            SearchBoard.Empty,
            StandardEnvelope,
            SearchBitboard.Empty,
            cache);
        var unfiltered = empty.Catalog.Get(CellKind.L);
        Require(unfiltered.Count > 0, "Empty-envelope fixture had no L placements.");
        var forbidden = unfiltered[unfiltered.Count / 3].Mask;
        var filteredCatalog = CreateCatalog(
            SearchBoard.Empty,
            StandardEnvelope,
            forbidden,
            cache);
        var filtered = filteredCatalog.Catalog.Get(CellKind.L);

        SequenceEqual(
            unfiltered.Where(placement => !placement.Mask.Intersects(forbidden)),
            filtered);
        Require(filtered.All(placement =>
                    !placement.Mask.Intersects(forbidden) &&
                    placement.Key == StructuralKeys.Placement(
                        placement.Piece,
                        placement.Mask)),
            "Goal RequiredEmpty or legacy placement Key filtering changed.");
        SequenceEqual(
            filtered
                .OrderBy(placement => PracticalRotationOrder.Priority(placement.Rotation))
                .ThenBy(placement => placement.OriginY)
                .ThenBy(placement => placement.OriginX),
            filtered);
        Equal(filtered.Count, filtered.Select(placement => placement.Mask).Distinct().Count());
        Equal((long)filtered.Count, filteredCatalog.Context.CanonicalPlacements);
        Require(filteredCatalog.Catalog.EstimatedMemoryBytes > 512,
            "Local filtered catalog did not account for retained base/index state.");

        var rowBoard = SearchBoard.Empty;
        for (var x = 0; x < 6; x++)
        {
            rowBoard = rowBoard.WithCell(x, 0);
        }

        var rowEnvelope = new AutoConstructionEnvelope(0, 10, 0, 4);
        var baseEntry = PlacementCatalogEntry.Create(
            rowBoard,
            CellKind.I,
            rowEnvelope,
            static () => { });
        var invalid = baseEntry.GetByPiece(CellKind.I)
            .Where(entry => new SearchBoard(
                rowBoard.Occupancy | entry.Placement.Mask).HasFullRows)
            .ToArray();
        Require(invalid.Length > 0,
            "Full-row fixture had no base placement requiring late filtering.");
        var rowCatalog = CreateCatalog(
            rowBoard,
            rowEnvelope,
            SearchBitboard.Empty,
            new PlacementCatalogCache(long.MaxValue));
        var actual = rowCatalog.Catalog.Get(CellKind.I);
        var expected = baseEntry.GetByPiece(CellKind.I)
            .Where(entry => !new SearchBoard(
                rowBoard.Occupancy | entry.Placement.Mask).HasFullRows)
            .Select(entry => entry.Placement);
        SequenceEqual(expected, actual);
        Equal(
            invalid.Sum(entry => (long)entry.GenerationMultiplicity),
            rowCatalog.Context.FullRowPrunes);
    }

    private static void LruAndCapacityBypass()
    {
        var probe = new PlacementCatalogCache(long.MaxValue);
        _ = CreateCatalog(
            SearchBoard.Empty,
            StandardEnvelope,
            SearchBitboard.Empty,
            probe).Catalog.Get(CellKind.S);
        var unit = probe.EstimatedRetainedBytes;
        Require(unit > 0, "Placement entry had no retained-size estimate.");

        var cache = new PlacementCatalogCache(checked(unit * 2));
        var a = SearchBoard.Empty;
        var b = a.WithCell(9, 39);
        var c = a.WithCell(8, 39);
        Get(cache, a, CellKind.S);
        Get(cache, b, CellKind.S);
        Get(cache, a, CellKind.S);
        Get(cache, c, CellKind.S);
        Get(cache, a, CellKind.S);
        Get(cache, b, CellKind.S);

        Equal(2, cache.Count);
        Equal(2L, cache.Hits);
        Equal(4L, cache.Misses);
        Equal(2L, cache.Evictions);
        Require(cache.EstimatedRetainedBytes <= cache.CapacityBytes,
            "LRU placement cache exceeded its byte ceiling.");

        var oversized = new PlacementCatalogCache(unit - 1);
        Get(oversized, a, CellKind.S);
        Get(oversized, a, CellKind.S);
        Equal(0, oversized.Count);
        Equal(2L, oversized.Misses);
        Equal(0L, oversized.EstimatedRetainedBytes);

        var disabled = new PlacementCatalogCache(0);
        Get(disabled, a, CellKind.S);
        Get(disabled, a, CellKind.S);
        Equal(0, disabled.Count);
        Equal(2L, disabled.Misses);
        Equal(0L, disabled.Hits);
    }
}

internal static partial class PlacementCatalogCacheTests
{
    private static void CancellationNeverAdmitsPartial()
    {
        var cache = new PlacementCatalogCache(long.MaxValue);
        using (var cancelledBefore = new CancellationTokenSource())
        {
            cancelledBefore.Cancel();
            var catalog = CreateCatalog(
                SearchBoard.Empty,
                StandardEnvelope,
                SearchBitboard.Empty,
                cache,
                cancelledBefore.Token);
            Throws<OperationCanceledException>(() => catalog.Catalog.Get(CellKind.T));
        }

        Equal(0, cache.Count);

        using (var cancelledDuring = new CancellationTokenSource())
        {
            var token = cancelledDuring.Token;
            var checks = 0;
            void Check()
            {
                if (Interlocked.Increment(ref checks) == 12)
                {
                    cancelledDuring.Cancel();
                }

                token.ThrowIfCancellationRequested();
            }

            Throws<OperationCanceledException>(() => cache.GetOrCreate(
                SearchBoard.Empty,
                CellKind.T,
                StandardEnvelope,
                () => PlacementCatalogEntry.Create(
                    SearchBoard.Empty,
                    CellKind.T,
                    StandardEnvelope,
                    Check),
                Check,
                out _));
        }

        Equal(0, cache.Count);

        using (var cancelledAfter = new CancellationTokenSource())
        {
            var token = cancelledAfter.Token;
            Throws<OperationCanceledException>(() => cache.GetOrCreate(
                SearchBoard.Empty,
                CellKind.T,
                StandardEnvelope,
                () =>
                {
                    var complete = PlacementCatalogEntry.Create(
                        SearchBoard.Empty,
                        CellKind.T,
                        StandardEnvelope,
                        static () => { });
                    cancelledAfter.Cancel();
                    return complete;
                },
                token.ThrowIfCancellationRequested,
                out _));
        }

        Equal(0, cache.Count);
        Get(cache, SearchBoard.Empty, CellKind.T);
        Equal(1, cache.Count);
        Require(cache.Misses >= 3,
            "Canceled placement attempts produced a false cache hit.");
    }

    private static void IndexesMatchBruteForce()
    {
        var board = SearchBoard.Empty.WithCell(0, 0).WithCell(7, 0);
        var forbidden = SearchBitboard.Empty.WithCell(3, 3);
        var fixture = CreateCatalog(
            board,
            StandardEnvelope,
            forbidden,
            new PlacementCatalogCache(long.MaxValue));
        const CellKind piece = CellKind.J;
        var all = fixture.Catalog.Get(piece);
        var indexed = fixture.Catalog.GetIndexed(piece);
        Require(all.Count > 0 && all.Count == indexed.Count,
            "Indexed fixture did not expose the filtered piece list.");
        SequenceEqual(all, indexed.Select(entry => entry.Placement));

        for (var y = StandardEnvelope.MinY; y < StandardEnvelope.MaxYExclusive; y++)
        {
            for (var x = StandardEnvelope.MinX; x < StandardEnvelope.MaxXExclusive; x++)
            {
                SequenceEqual(
                    all.Where(placement => placement.Mask.IsOccupied(x, y)),
                    fixture.Catalog.GetCovering(piece, x, y));
            }
        }

        var touchQueries = new[]
        {
            SearchBitboard.Empty,
            SearchBitboard.Empty.WithCell(2, 2),
            SearchBitboard.Empty.WithCell(5, 1).WithCell(6, 4),
            indexed[indexed.Count / 2].Placement.Mask,
        };
        foreach (var query in touchQueries)
        {
            SequenceEqual(
                all.Where(placement =>
                    ConstructionRelevanceValidator.MasksTouch(
                        placement.Mask,
                        query)),
                fixture.Catalog.GetTouching(piece, query));
        }

        var rowSignatures = indexed
            .SelectMany(entry => entry.RowContributions)
            .Distinct()
            .ToArray();
        foreach (var signature in rowSignatures)
        {
            SequenceEqual(
                all.Where(placement =>
                    placement.Mask.GetRowMask(signature.Row) == signature.Columns),
                fixture.Catalog.GetByRowSignature(
                    piece,
                    signature.Row,
                    signature.Columns));
        }

        foreach (var signature in indexed
                     .Select(entry => (entry.SupportFootprint, entry.TouchesFloor))
                     .Distinct())
        {
            SequenceEqual(
                indexed.Where(entry =>
                        entry.SupportFootprint == signature.SupportFootprint &&
                        entry.TouchesFloor == signature.TouchesFloor)
                    .Select(entry => entry.Placement),
                fixture.Catalog.GetBySupportFootprint(
                    piece,
                    signature.SupportFootprint,
                    signature.TouchesFloor));
        }

        var supportQueries = new[]
        {
            SearchBitboard.Empty,
            SearchBitboard.Empty.WithCell(2, 0),
            SearchBitboard.Empty.WithCell(4, 2).WithCell(6, 3),
        };
        foreach (var support in supportQueries)
        {
            SequenceEqual(
                indexed.Where(entry =>
                        entry.TouchesFloor ||
                        entry.SupportFootprint.Intersects(support))
                    .Select(entry => entry.Placement),
                fixture.Catalog.GetSupportedBy(piece, support));
        }

        Require(fixture.Catalog.GetTouching(piece, touchQueries[2])
                    .Select(placement => placement.Mask)
                    .Distinct()
                    .Count() ==
                fixture.Catalog.GetTouching(piece, touchQueries[2]).Count,
            "Multi-cell touching lookup emitted duplicate placements.");
    }

    private static CatalogFixture CreateCatalog(
        SearchBoard board,
        AutoConstructionEnvelope envelope,
        SearchBitboard forbidden,
        PlacementCatalogCache cache,
        CancellationToken cancellationToken = default)
    {
        var context = new StructuralSearchContext(
            new SearchBudget(
                MaxVisitedStates: 1_000_000,
                MaxResults: 100_000,
                MaxMemoEntries: 100_000),
            cancellationToken);
        return new CatalogFixture(
            new CanonicalPlacementCatalog(
                board,
                envelope,
                forbidden,
                context,
                cache),
            context);
    }

    private static void Get(
        PlacementCatalogCache cache,
        SearchBoard board,
        CellKind piece) =>
        _ = CreateCatalog(
            board,
            StandardEnvelope,
            SearchBitboard.Empty,
            cache).Catalog.Get(piece);

    private static void SequenceEqual(
        IEnumerable<CanonicalPlacement> expected,
        IEnumerable<CanonicalPlacement> actual)
    {
        var expectedKeys = expected.Select(static placement => placement.Key).ToArray();
        var actualKeys = actual.Select(static placement => placement.Key).ToArray();
        if (!expectedKeys.SequenceEqual(actualKeys, StringComparer.Ordinal))
        {
            throw new InvalidOperationException(
                $"Placement sequences differ. Expected {string.Join(',', expectedKeys)}; " +
                $"actual {string.Join(',', actualKeys)}.");
        }
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException(
                $"Expected {expected}; actual {actual}.");
        }
    }

    private static void Require(bool condition, string reason)
    {
        if (!condition)
        {
            throw new InvalidOperationException(reason);
        }
    }

    private static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException(
            $"Expected {typeof(TException).Name}.");
    }

    private sealed record CatalogFixture(
        CanonicalPlacementCatalog Catalog,
        StructuralSearchContext Context);
}
