using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Structural;

internal readonly record struct CanonicalPlacementRowContribution(
    int Row,
    ushort Columns);

/// <summary>
/// Immutable geometry and lookup metadata for one canonical occupied mask.
/// GenerationMultiplicity preserves diagnostics when rotation aliases collapse
/// to the same canonical mask.
/// </summary>
internal sealed class CanonicalPlacementIndexEntry
{
    private readonly IReadOnlyList<CanonicalPlacementRowContribution> _rows;

    internal CanonicalPlacementIndexEntry(
        CanonicalPlacement placement,
        int ordinal,
        int generationMultiplicity)
    {
        if (ordinal < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(ordinal));
        }

        if (generationMultiplicity <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(generationMultiplicity));
        }

        Placement = placement;
        Ordinal = ordinal;
        GenerationMultiplicity = generationMultiplicity;
        _rows = Array.AsReadOnly(placement.Mask.GetOccupiedCells()
            .Select(static cell => cell.Y)
            .Distinct()
            .Order()
            .Select(row => new CanonicalPlacementRowContribution(
                row,
                placement.Mask.GetRowMask(row)))
            .ToArray());
        TouchingFootprint = ConstructionRelevanceValidator.ExpandOrthogonally(
            placement.Mask);

        var support = SearchBitboard.Empty;
        var touchesFloor = false;
        foreach (var cell in placement.Mask.GetOccupiedCells())
        {
            if (cell.Y == 0)
            {
                touchesFloor = true;
            }
            else if (!placement.Mask.IsOccupied(cell.X, cell.Y - 1))
            {
                support = support.WithCell(cell.X, cell.Y - 1);
            }
        }

        SupportFootprint = support;
        TouchesFloor = touchesFloor;
    }

    public CanonicalPlacement Placement { get; }

    public IReadOnlyList<CanonicalPlacementRowContribution> RowContributions =>
        _rows;

    public SearchBitboard TouchingFootprint { get; }

    public SearchBitboard SupportFootprint { get; }

    public bool TouchesFloor { get; }

    internal int Ordinal { get; }

    internal int GenerationMultiplicity { get; }
}

/// <summary>
/// Immutable base catalog. It depends only on exact board occupancy, piece, and
/// construction envelope; goal-specific forbidden/full-row filters are absent.
/// </summary>
internal sealed partial class PlacementCatalogEntry
{
    private const long EntryInfrastructureBytes = 2_048;
    private const long PlacementPayloadBytes = 1_024;
    private const long IndexReferenceBytes = 64;
    private const long IndexBucketBytes = 192;
    private const long RowContributionBytes = 96;

    private readonly IReadOnlyList<CanonicalPlacementIndexEntry> _placements;
    private readonly IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacementIndexEntry>> _byPiece;
    private readonly IReadOnlyDictionary<CellIndexKey, IReadOnlyList<CanonicalPlacementIndexEntry>> _covering;
    private readonly IReadOnlyDictionary<CellIndexKey, IReadOnlyList<CanonicalPlacementIndexEntry>> _touching;
    private readonly IReadOnlyDictionary<RowSignatureKey, IReadOnlyList<CanonicalPlacementIndexEntry>> _rowSignatures;
    private readonly IReadOnlyDictionary<SupportFootprintKey, IReadOnlyList<CanonicalPlacementIndexEntry>> _supportFootprints;
    private readonly IReadOnlyDictionary<CellIndexKey, IReadOnlyList<CanonicalPlacementIndexEntry>> _supportingCells;
    private readonly IReadOnlyList<CanonicalPlacementIndexEntry> _floorSupported;

    private PlacementCatalogEntry(
        SearchBoard board,
        CellKind piece,
        AutoConstructionEnvelope envelope,
        CanonicalPlacementIndexEntry[] placements)
    {
        Board = board;
        Piece = piece;
        Envelope = envelope;
        _placements = Array.AsReadOnly(placements);

        var byPiece = new Dictionary<CellKind, List<CanonicalPlacementIndexEntry>>();
        var covering = new Dictionary<CellIndexKey, List<CanonicalPlacementIndexEntry>>();
        var touching = new Dictionary<CellIndexKey, List<CanonicalPlacementIndexEntry>>();
        var rowSignatures = new Dictionary<RowSignatureKey, List<CanonicalPlacementIndexEntry>>();
        var supportFootprints = new Dictionary<SupportFootprintKey, List<CanonicalPlacementIndexEntry>>();
        var supportingCells = new Dictionary<CellIndexKey, List<CanonicalPlacementIndexEntry>>();
        var floorSupported = new List<CanonicalPlacementIndexEntry>();
        foreach (var entry in placements)
        {
            Add(byPiece, entry.Placement.Piece, entry);
            foreach (var cell in entry.Placement.Mask.GetOccupiedCells())
            {
                Add(covering, new CellIndexKey(entry.Placement.Piece, cell.X, cell.Y), entry);
            }

            foreach (var cell in entry.TouchingFootprint.GetOccupiedCells())
            {
                Add(touching, new CellIndexKey(entry.Placement.Piece, cell.X, cell.Y), entry);
            }

            foreach (var contribution in entry.RowContributions)
            {
                Add(rowSignatures, new RowSignatureKey(
                    entry.Placement.Piece,
                    contribution.Row,
                    contribution.Columns), entry);
            }

            Add(supportFootprints, new SupportFootprintKey(
                entry.Placement.Piece,
                entry.SupportFootprint,
                entry.TouchesFloor), entry);
            foreach (var cell in entry.SupportFootprint.GetOccupiedCells())
            {
                Add(supportingCells, new CellIndexKey(
                    entry.Placement.Piece,
                    cell.X,
                    cell.Y), entry);
            }

            if (entry.TouchesFloor)
            {
                floorSupported.Add(entry);
            }
        }

        _byPiece = Freeze(byPiece);
        _covering = Freeze(covering);
        _touching = Freeze(touching);
        _rowSignatures = Freeze(rowSignatures);
        _supportFootprints = Freeze(supportFootprints);
        _supportingCells = Freeze(supportingCells);
        _floorSupported = Array.AsReadOnly(floorSupported.ToArray());
        EstimatedMemoryBytes = EstimateMemory(
            placements,
            byPiece,
            covering,
            touching,
            rowSignatures,
            supportFootprints,
            supportingCells,
            floorSupported.Count);
    }

    internal SearchBoard Board { get; }

    internal CellKind Piece { get; }

    internal AutoConstructionEnvelope Envelope { get; }

    internal IReadOnlyList<CanonicalPlacementIndexEntry> Placements =>
        _placements;

    internal long EstimatedMemoryBytes { get; }

    internal static PlacementCatalogEntry Create(
        SearchBoard board,
        CellKind piece,
        AutoConstructionEnvelope envelope,
        Action checkCancellation)
    {
        ArgumentNullException.ThrowIfNull(checkCancellation);
        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentException("Expected a tetromino.", nameof(piece));
        }

        var byMask = new Dictionary<SearchBitboard, MutablePlacement>();
        foreach (var rotation in PracticalRotationOrder.Values)
        {
            checkCancellation();
            var local = TetrominoGeometry.GetLocalCells(piece, rotation);
            var minLocalX = local.Min(static cell => cell.X);
            var maxLocalX = local.Max(static cell => cell.X);
            var minLocalY = local.Min(static cell => cell.Y);
            var maxLocalY = local.Max(static cell => cell.Y);
            var minOriginX = envelope.MinX - minLocalX;
            var maxOriginX = envelope.MaxXExclusive - 1 - maxLocalX;
            var minOriginY = envelope.MinY - minLocalY;
            var maxOriginY = envelope.MaxYExclusive - 1 - maxLocalY;

            for (var originY = minOriginY; originY <= maxOriginY; originY++)
            {
                checkCancellation();
                for (var originX = minOriginX; originX <= maxOriginX; originX++)
                {
                    checkCancellation();
                    var mask = SearchBitboard.Empty;
                    foreach (var cell in local)
                    {
                        mask = mask.WithCell(originX + cell.X, originY + cell.Y);
                    }

                    if (mask.Intersects(board.Occupancy))
                    {
                        continue;
                    }

                    if (byMask.TryGetValue(mask, out var existing))
                    {
                        existing.GenerationMultiplicity++;
                        continue;
                    }

                    byMask.Add(mask, new MutablePlacement(new CanonicalPlacement(
                        piece,
                        rotation,
                        originX,
                        originY,
                        mask,
                        StructuralKeys.Placement(piece, mask))));
                }
            }
        }

        var ordered = byMask.Values
            .OrderBy(static item => PracticalRotationOrder.Priority(
                item.Placement.Rotation))
            .ThenBy(static item => item.Placement.OriginY)
            .ThenBy(static item => item.Placement.OriginX)
            .ToArray();
        var indexed = new CanonicalPlacementIndexEntry[ordered.Length];
        for (var index = 0; index < ordered.Length; index++)
        {
            checkCancellation();
            indexed[index] = new CanonicalPlacementIndexEntry(
                ordered[index].Placement,
                index,
                ordered[index].GenerationMultiplicity);
        }

        return new PlacementCatalogEntry(board, piece, envelope, indexed);
    }
}

internal sealed partial class PlacementCatalogEntry
{
    internal IReadOnlyList<CanonicalPlacementIndexEntry> GetByPiece(CellKind piece) =>
        _byPiece.TryGetValue(piece, out var placements) ? placements : [];

    internal IReadOnlyList<CanonicalPlacementIndexEntry> GetCovering(
        CellKind piece,
        int x,
        int y) =>
        _covering.TryGetValue(new CellIndexKey(piece, x, y), out var placements)
            ? placements
            : [];

    internal IReadOnlyList<CanonicalPlacementIndexEntry> GetTouching(
        CellKind piece,
        SearchBitboard mask) =>
        UnionCellIndex(_touching, piece, mask);

    internal IReadOnlyList<CanonicalPlacementIndexEntry> GetByRowSignature(
        CellKind piece,
        int row,
        ushort columns) =>
        _rowSignatures.TryGetValue(
            new RowSignatureKey(piece, row, columns),
            out var placements)
                ? placements
                : [];

    internal IReadOnlyList<CanonicalPlacementIndexEntry> GetBySupportFootprint(
        CellKind piece,
        SearchBitboard footprint,
        bool touchesFloor) =>
        _supportFootprints.TryGetValue(
            new SupportFootprintKey(piece, footprint, touchesFloor),
            out var placements)
                ? placements
                : [];

    internal IReadOnlyList<CanonicalPlacementIndexEntry> GetSupportedBy(
        CellKind piece,
        SearchBitboard occupied)
    {
        var included = new bool[_placements.Count];
        foreach (var entry in _floorSupported)
        {
            if (entry.Placement.Piece == piece)
            {
                included[entry.Ordinal] = true;
            }
        }

        foreach (var cell in occupied.GetOccupiedCells())
        {
            if (!_supportingCells.TryGetValue(
                    new CellIndexKey(piece, cell.X, cell.Y),
                    out var placements))
            {
                continue;
            }

            foreach (var entry in placements)
            {
                included[entry.Ordinal] = true;
            }
        }

        return SelectIncluded(piece, included);
    }

    private IReadOnlyList<CanonicalPlacementIndexEntry> UnionCellIndex(
        IReadOnlyDictionary<CellIndexKey, IReadOnlyList<CanonicalPlacementIndexEntry>> index,
        CellKind piece,
        SearchBitboard cells)
    {
        var included = new bool[_placements.Count];
        foreach (var cell in cells.GetOccupiedCells())
        {
            if (!index.TryGetValue(
                    new CellIndexKey(piece, cell.X, cell.Y),
                    out var placements))
            {
                continue;
            }

            foreach (var entry in placements)
            {
                included[entry.Ordinal] = true;
            }
        }

        return SelectIncluded(piece, included);
    }

    private IReadOnlyList<CanonicalPlacementIndexEntry> SelectIncluded(
        CellKind piece,
        IReadOnlyList<bool> included)
    {
        var result = new List<CanonicalPlacementIndexEntry>();
        foreach (var entry in _placements)
        {
            if (entry.Placement.Piece == piece && included[entry.Ordinal])
            {
                result.Add(entry);
            }
        }

        return Array.AsReadOnly(result.ToArray());
    }

    private static void Add<TKey>(
        Dictionary<TKey, List<CanonicalPlacementIndexEntry>> target,
        TKey key,
        CanonicalPlacementIndexEntry entry)
        where TKey : notnull
    {
        if (!target.TryGetValue(key, out var values))
        {
            values = [];
            target.Add(key, values);
        }

        values.Add(entry);
    }

    private static IReadOnlyDictionary<TKey, IReadOnlyList<CanonicalPlacementIndexEntry>> Freeze<TKey>(
        Dictionary<TKey, List<CanonicalPlacementIndexEntry>> source)
        where TKey : notnull =>
        source.ToDictionary(
            static pair => pair.Key,
            static pair => (IReadOnlyList<CanonicalPlacementIndexEntry>)
                Array.AsReadOnly(pair.Value.ToArray()));

    private static long EstimateMemory(
        IReadOnlyList<CanonicalPlacementIndexEntry> placements,
        IReadOnlyDictionary<CellKind, List<CanonicalPlacementIndexEntry>> byPiece,
        IReadOnlyDictionary<CellIndexKey, List<CanonicalPlacementIndexEntry>> covering,
        IReadOnlyDictionary<CellIndexKey, List<CanonicalPlacementIndexEntry>> touching,
        IReadOnlyDictionary<RowSignatureKey, List<CanonicalPlacementIndexEntry>> rows,
        IReadOnlyDictionary<SupportFootprintKey, List<CanonicalPlacementIndexEntry>> footprints,
        IReadOnlyDictionary<CellIndexKey, List<CanonicalPlacementIndexEntry>> supports,
        int floorReferences)
    {
        var bytes = EntryInfrastructureBytes;
        foreach (var entry in placements)
        {
            bytes = AddSaturated(bytes, PlacementPayloadBytes);
            bytes = AddSaturated(bytes, EstimateStringBytes(entry.Placement.Key));
            bytes = AddSaturated(bytes, MultiplySaturated(
                entry.RowContributions.Count,
                RowContributionBytes));
        }

        bytes = AddIndexEstimate(bytes, byPiece);
        bytes = AddIndexEstimate(bytes, covering);
        bytes = AddIndexEstimate(bytes, touching);
        bytes = AddIndexEstimate(bytes, rows);
        bytes = AddIndexEstimate(bytes, footprints);
        bytes = AddIndexEstimate(bytes, supports);
        return AddSaturated(bytes, MultiplySaturated(
            floorReferences,
            IndexReferenceBytes));
    }

    private static long AddIndexEstimate<TKey>(
        long bytes,
        IReadOnlyDictionary<TKey, List<CanonicalPlacementIndexEntry>> index)
        where TKey : notnull
    {
        bytes = AddSaturated(bytes, MultiplySaturated(index.Count, IndexBucketBytes));
        foreach (var bucket in index.Values)
        {
            bytes = AddSaturated(bytes, MultiplySaturated(
                bucket.Count,
                IndexReferenceBytes));
        }

        return bytes;
    }

    private static long EstimateStringBytes(string value) =>
        AddSaturated(64, MultiplySaturated(value.Length, sizeof(char)));

    private static long AddSaturated(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0
            ? 0
            : left > long.MaxValue / right
                ? long.MaxValue
                : left * right;

    private sealed class MutablePlacement(CanonicalPlacement placement)
    {
        public CanonicalPlacement Placement { get; } = placement;

        public int GenerationMultiplicity { get; set; } = 1;
    }

    private readonly record struct CellIndexKey(CellKind Piece, int X, int Y);

    private readonly record struct RowSignatureKey(
        CellKind Piece,
        int Row,
        ushort Columns);

    private readonly record struct SupportFootprintKey(
        CellKind Piece,
        SearchBitboard Footprint,
        bool TouchesFloor);
}

/// <summary>
/// Byte-bounded least-recently-used cache for immutable base placement catalogs.
/// A miss is always recomputed, so eviction or bypass cannot change coverage.
/// </summary>
internal sealed class PlacementCatalogCache
{
    private const long CacheEntryInfrastructureBytes = 512;

    private readonly Dictionary<PlacementCatalogCacheKey, CacheEntry> _entries = [];
    private readonly LinkedList<PlacementCatalogCacheKey> _leastRecentlyUsed = [];

    public PlacementCatalogCache(long maxEstimatedBytes)
    {
        if (maxEstimatedBytes < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxEstimatedBytes));
        }

        CapacityBytes = maxEstimatedBytes;
    }

    public int Count => _entries.Count;

    public long CapacityBytes { get; }

    public long EstimatedRetainedBytes { get; private set; }

    public long Hits { get; private set; }

    public long Misses { get; private set; }

    public long Evictions { get; private set; }

    internal PlacementCatalogEntry GetOrCreate(
        SearchBoard board,
        CellKind piece,
        AutoConstructionEnvelope envelope,
        Func<PlacementCatalogEntry> factory,
        Action checkCancellation,
        out bool cacheHit)
    {
        ArgumentNullException.ThrowIfNull(factory);
        ArgumentNullException.ThrowIfNull(checkCancellation);
        checkCancellation();
        var key = new PlacementCatalogCacheKey(board, piece, envelope);
        if (_entries.TryGetValue(key, out var cached))
        {
            Touch(cached);
            Hits = IncrementSaturated(Hits);
            cacheHit = true;
            return cached.Catalog;
        }

        Misses = IncrementSaturated(Misses);
        var created = factory() ?? throw new InvalidOperationException(
            "A placement catalog factory returned null.");
        checkCancellation();
        if (created.Board != board ||
            created.Piece != piece ||
            created.Envelope != envelope)
        {
            throw new InvalidOperationException(
                "A placement catalog factory returned a different exact key.");
        }

        cacheHit = false;
        TryAdd(key, created);
        return created;
    }

    public void Clear()
    {
        _entries.Clear();
        _leastRecentlyUsed.Clear();
        EstimatedRetainedBytes = 0;
        Hits = 0;
        Misses = 0;
        Evictions = 0;
    }

    private void TryAdd(
        PlacementCatalogCacheKey key,
        PlacementCatalogEntry catalog)
    {
        if (_entries.ContainsKey(key))
        {
            return;
        }

        var estimatedBytes = AddSaturated(
            CacheEntryInfrastructureBytes,
            catalog.EstimatedMemoryBytes);
        if (estimatedBytes > CapacityBytes)
        {
            return;
        }

        while (_entries.Count > 0 &&
               EstimatedRetainedBytes > CapacityBytes - estimatedBytes)
        {
            EvictLeastRecentlyUsed();
        }

        var node = _leastRecentlyUsed.AddLast(key);
        _entries.Add(key, new CacheEntry(catalog, estimatedBytes, node));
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

    private static long AddSaturated(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long IncrementSaturated(long value) =>
        value == long.MaxValue ? long.MaxValue : value + 1;

    private sealed record CacheEntry(
        PlacementCatalogEntry Catalog,
        long EstimatedBytes,
        LinkedListNode<PlacementCatalogCacheKey> RecencyNode);

    private readonly record struct PlacementCatalogCacheKey(
        SearchBoard Board,
        CellKind Piece,
        AutoConstructionEnvelope Envelope);
}
