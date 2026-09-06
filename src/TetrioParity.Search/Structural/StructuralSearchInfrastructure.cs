using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Structural;

internal readonly record struct CanonicalPlacement(
    CellKind Piece,
    RotationState Rotation,
    int OriginX,
    int OriginY,
    SearchBitboard Mask,
    string Key);

internal readonly record struct StructuralPieceCounts(
    byte I,
    byte J,
    byte L,
    byte O,
    byte S,
    byte T,
    byte Z)
{
    public int Total => I + J + L + O + S + T + Z;

    public ulong Packed =>
        I |
        ((ulong)J << 4) |
        ((ulong)L << 8) |
        ((ulong)O << 12) |
        ((ulong)S << 16) |
        ((ulong)T << 20) |
        ((ulong)Z << 24);

    public int Get(CellKind piece) => piece switch
    {
        CellKind.I => I,
        CellKind.J => J,
        CellKind.L => L,
        CellKind.O => O,
        CellKind.S => S,
        CellKind.T => T,
        CellKind.Z => Z,
        _ => throw new ArgumentOutOfRangeException(nameof(piece)),
    };

    public StructuralPieceCounts Remove(CellKind piece)
    {
        if (Get(piece) == 0)
        {
            throw new InvalidOperationException($"No remaining {piece} occurrence.");
        }

        return piece switch
        {
            CellKind.I => this with { I = (byte)(I - 1) },
            CellKind.J => this with { J = (byte)(J - 1) },
            CellKind.L => this with { L = (byte)(L - 1) },
            CellKind.O => this with { O = (byte)(O - 1) },
            CellKind.S => this with { S = (byte)(S - 1) },
            CellKind.T => this with { T = (byte)(T - 1) },
            CellKind.Z => this with { Z = (byte)(Z - 1) },
            _ => throw new ArgumentOutOfRangeException(nameof(piece)),
        };
    }

    public static StructuralPieceCounts From(IEnumerable<PieceOccurrence> occurrences)
    {
        ArgumentNullException.ThrowIfNull(occurrences);
        var counts = new byte[StructuralPlacementHelpers.PlayablePieces.Count];
        foreach (var occurrence in occurrences)
        {
            counts[StructuralPlacementHelpers.PieceSlot(occurrence.Piece)]++;
        }

        return new StructuralPieceCounts(
            counts[0],
            counts[1],
            counts[2],
            counts[3],
            counts[4],
            counts[5],
            counts[6]);
    }
}

internal sealed class StructuralSearchContext
{
    private readonly CancellationToken _cancellationToken;

    public StructuralSearchContext(
        SearchBudget budget,
        CancellationToken cancellationToken)
    {
        Budget = budget.Validate();
        _cancellationToken = cancellationToken;
    }

    public SearchBudget Budget { get; }
    internal CancellationToken CancellationToken => _cancellationToken;

    public StructuralSearchStopReason StopReason { get; private set; } =
        StructuralSearchStopReason.Complete;

    public bool IsStopped => StopReason != StructuralSearchStopReason.Complete;

    public long LineFillStates { get; private set; }

    public long ScaffoldStates { get; private set; }

    public long TranspositionHits { get; private set; }

    public long MemoEntries { get; private set; }

    public long CanonicalPlacements { get; private set; }

    public long LineFillPartials { get; private set; }

    public long StructuralCandidates { get; private set; }

    public long FullRowPrunes { get; private set; }

    public long RelevancePrunes { get; private set; }
    private long _redundancyPrunes;
    private long _rotationChecks, _rotationPrunes, _rotationRemoved, _capacityChecks, _capacityPrunes, _inconclusive;

    public void RecordRotationPruning(bool pruned, int removed)
    { _rotationChecks++; _rotationPrunes += pruned ? 1 : 0; _rotationRemoved += removed; }

    public void RecordCapacityPruning(SafeFeasibilityResult result)
    {
        _capacityChecks++;
        _capacityPrunes += result.CanPrune ? 1 : 0;
        _inconclusive += result.Status == SafeFeasibilityStatus.Inconclusive ? 1 : 0;
    }

    public void CheckCancellation() => _cancellationToken.ThrowIfCancellationRequested();

    public bool VisitLineFill()
    {
        if (!TryVisit())
        {
            return false;
        }

        LineFillStates++;
        return true;
    }

    public bool VisitScaffold()
    {
        if (!TryVisit())
        {
            return false;
        }

        ScaffoldStates++;
        return true;
    }

    public bool IsMemoized<T>(HashSet<T> memo, T key)
    {
        if (!Budget.EnableMemoization || !memo.Contains(key))
        {
            return false;
        }

        TranspositionHits++;
        return true;
    }

    public bool TryRemember<T>(HashSet<T> memo, T key)
    {
        if (!Budget.EnableMemoization || memo.Contains(key))
        {
            return true;
        }

        if (MemoEntries >= Budget.MaxMemoEntries)
        {
            // Memoization is optional (the uncached solver is exact too).
            // Saturation must stop admission, not search: continue uncached
            // under the independent state/result/time limits. No evicted or
            // unrecorded state is ever treated as already explored.
            return true;
        }

        memo.Add(key);
        MemoEntries++;
        return true;
    }

    public bool TryEnter<T>(HashSet<T> memo, T key)
    {
        if (!Budget.EnableMemoization)
        {
            return true;
        }

        if (memo.Contains(key))
        {
            TranspositionHits++;
            return false;
        }

        return TryRemember(memo, key);
    }

    public bool CanPublishResult(int existingResultCount)
    {
        CheckCancellation();
        if (existingResultCount < Budget.MaxResults)
        {
            return true;
        }

        Stop(StructuralSearchStopReason.ResultBudgetExceeded);
        return false;
    }

    public void RecordCanonicalPlacements(int count) => CanonicalPlacements += count;

    public void RecordLineFillPartial() => LineFillPartials++;

    public void RecordStructuralCandidate() => StructuralCandidates++;

    public void RecordFullRowPrune() => FullRowPrunes++;

    public void RecordRelevancePrune(ConstructionRelevanceStatus reason)
    {
        RelevancePrunes++;
        if (reason == ConstructionRelevanceStatus.RedundantPlacement) _redundancyPrunes++;
    }

    public StructuralSearchDiagnostics CreateDiagnostics() => new(
        LineFillStates,
        ScaffoldStates,
        TranspositionHits,
        MemoEntries,
        CanonicalPlacements,
        LineFillPartials,
        StructuralCandidates,
        FullRowPrunes,
        RelevancePrunes)
        { Pruning = new(_rotationChecks, _rotationPrunes, _rotationRemoved, _capacityChecks,
            _capacityPrunes, _inconclusive, IntermediateClearPrunes: FullRowPrunes, RedundancyPrunes: _redundancyPrunes) };

    private bool TryVisit()
    {
        CheckCancellation();
        if (IsStopped)
        {
            return false;
        }

        if (LineFillStates + ScaffoldStates >= Budget.MaxVisitedStates)
        {
            Stop(StructuralSearchStopReason.StateBudgetExceeded);
            return false;
        }

        return true;
    }

    private void Stop(StructuralSearchStopReason reason)
    {
        if (!IsStopped)
        {
            StopReason = reason;
        }
    }
}

internal sealed class CanonicalPlacementCatalog
{
    private readonly SearchBoard _board;
    private readonly AutoConstructionEnvelope _envelope;
    private readonly SearchBitboard _forbidden;
    private readonly StructuralSearchContext _context;
    private readonly PlacementCatalogCache _sharedCache;
    private readonly Dictionary<CellKind, FilteredPieceCatalog> _cache = [];

    public CanonicalPlacementCatalog(
        SearchBoard board,
        AutoConstructionEnvelope envelope,
        SearchBitboard forbidden,
        StructuralSearchContext context,
        PlacementCatalogCache? sharedCache = null)
    {
        _board = board;
        _envelope = envelope;
        _forbidden = forbidden;
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _sharedCache = sharedCache ?? new PlacementCatalogCache(0);
    }

    /// <summary>
    /// Conservative ownership estimate. A shared base may also be charged by
    /// its cache; double accounting is intentional when enforcing hard ceilings.
    /// </summary>
    public long EstimatedMemoryBytes { get; private set; } = 512;

    public IReadOnlyList<CanonicalPlacement> Get(CellKind piece) =>
        GetLocal(piece).Placements;

    public IReadOnlyList<CanonicalPlacementIndexEntry> GetIndexed(CellKind piece) =>
        GetLocal(piece).Indexed;

    public IReadOnlyList<CanonicalPlacement> GetCovering(
        CellKind piece,
        int x,
        int y)
    {
        if ((uint)x >= SearchBitboard.Width)
        {
            throw new ArgumentOutOfRangeException(nameof(x));
        }

        if ((uint)y >= SearchBitboard.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(y));
        }

        var local = GetLocal(piece);
        return Filter(
            local.Base.GetCovering(piece, x, y),
            local.AllowedMasks);
    }

    public IReadOnlyList<CanonicalPlacement> GetTouching(
        CellKind piece,
        SearchBitboard mask)
    {
        var local = GetLocal(piece);
        return Filter(local.Base.GetTouching(piece, mask), local.AllowedMasks);
    }

    public IReadOnlyList<CanonicalPlacement> GetByRowSignature(
        CellKind piece,
        int row,
        ushort columns)
    {
        if ((uint)row >= SearchBitboard.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(row));
        }

        if ((columns & ~0x03FF) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(columns));
        }

        var local = GetLocal(piece);
        return Filter(
            local.Base.GetByRowSignature(piece, row, columns),
            local.AllowedMasks);
    }

    public IReadOnlyList<CanonicalPlacement> GetBySupportFootprint(
        CellKind piece,
        SearchBitboard footprint,
        bool touchesFloor = false)
    {
        var local = GetLocal(piece);
        return Filter(
            local.Base.GetBySupportFootprint(piece, footprint, touchesFloor),
            local.AllowedMasks);
    }

    public IReadOnlyList<CanonicalPlacement> GetSupportedBy(
        CellKind piece,
        SearchBitboard occupied)
    {
        var local = GetLocal(piece);
        return Filter(
            local.Base.GetSupportedBy(piece, occupied),
            local.AllowedMasks);
    }

    private FilteredPieceCatalog GetLocal(CellKind piece)
    {
        if (_cache.TryGetValue(piece, out var cached))
        {
            return cached;
        }

        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentException("Expected a tetromino.", nameof(piece));
        }

        var baseCatalog = _sharedCache.GetOrCreate(
            _board,
            piece,
            _envelope,
            () => PlacementCatalogEntry.Create(
                _board,
                piece,
                _envelope,
                _context.CheckCancellation),
            _context.CheckCancellation,
            out _);
        var placements = new List<CanonicalPlacement>();
        var indexed = new List<CanonicalPlacementIndexEntry>();
        var allowed = new HashSet<SearchBitboard>();
        foreach (var entry in baseCatalog.GetByPiece(piece))
        {
            _context.CheckCancellation();
            var placement = entry.Placement;
            if (placement.Mask.Intersects(_forbidden))
            {
                continue;
            }

            if (new SearchBoard(_board.Occupancy | placement.Mask).HasFullRows)
            {
                for (var alias = 0; alias < entry.GenerationMultiplicity; alias++)
                {
                    _context.RecordFullRowPrune();
                }

                continue;
            }

            placements.Add(placement);
            indexed.Add(entry);
            allowed.Add(placement.Mask);
        }

        cached = new FilteredPieceCatalog(
            baseCatalog,
            Array.AsReadOnly(placements.ToArray()),
            Array.AsReadOnly(indexed.ToArray()),
            allowed);
        _cache.Add(piece, cached);
        _context.RecordCanonicalPlacements(cached.Placements.Count);
        EstimatedMemoryBytes = AddSaturated(
            EstimatedMemoryBytes,
            AddSaturated(
                baseCatalog.EstimatedMemoryBytes,
                AddSaturated(
                    512,
                    MultiplySaturated(baseCatalog.Placements.Count, 256))));
        return cached;
    }

    private static IReadOnlyList<CanonicalPlacement> Filter(
        IReadOnlyList<CanonicalPlacementIndexEntry> candidates,
        IReadOnlySet<SearchBitboard> allowed)
    {
        if (candidates.Count == 0)
        {
            return [];
        }

        return Array.AsReadOnly(candidates
            .Where(candidate => allowed.Contains(candidate.Placement.Mask))
            .Select(static candidate => candidate.Placement)
            .ToArray());
    }

    private static long AddSaturated(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0
            ? 0
            : left > long.MaxValue / right
                ? long.MaxValue
                : left * right;

    private sealed record FilteredPieceCatalog(
        PlacementCatalogEntry Base,
        IReadOnlyList<CanonicalPlacement> Placements,
        IReadOnlyList<CanonicalPlacementIndexEntry> Indexed,
        IReadOnlySet<SearchBitboard> AllowedMasks);
}

internal static class StructuralPlacementHelpers
{
    public static IReadOnlyList<CellKind> PlayablePieces { get; } =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];

    public static int PieceSlot(CellKind piece) => piece switch
    {
        CellKind.I => 0,
        CellKind.J => 1,
        CellKind.L => 2,
        CellKind.O => 3,
        CellKind.S => 4,
        CellKind.T => 5,
        CellKind.Z => 6,
        _ => throw new ArgumentOutOfRangeException(nameof(piece)),
    };

    public static IReadOnlyList<PlacedPieceTemplate> AssignOccurrences(
        IEnumerable<CanonicalPlacement> placements,
        IReadOnlyList<PieceOccurrence> occurrences)
    {
        ArgumentNullException.ThrowIfNull(placements);
        ArgumentNullException.ThrowIfNull(occurrences);
        var result = new List<PlacedPieceTemplate>();
        foreach (var piece in PlayablePieces)
        {
            var geometries = placements
                .Where(placement => placement.Piece == piece)
                .OrderBy(static placement => placement.Key, StringComparer.Ordinal)
                .ToArray();
            var identities = occurrences
                .Where(occurrence => occurrence.Piece == piece)
                .OrderBy(static occurrence => occurrence.Index)
                .ToArray();
            if (geometries.Length > identities.Length)
            {
                throw new InvalidOperationException(
                    $"More {piece} geometries than setup occurrences.");
            }

            for (var index = 0; index < geometries.Length; index++)
            {
                var geometry = geometries[index];
                var template = new PlacedPieceTemplate(
                    identities[index],
                    geometry.Rotation,
                    geometry.OriginX,
                    geometry.OriginY);
                if (template.Mask != geometry.Mask)
                {
                    throw new InvalidOperationException("Canonical placement mask changed.");
                }

                result.Add(template);
            }
        }

        return result
            .OrderBy(static placement => placement.Occurrence.Index)
            .ToArray();
    }

    public static IReadOnlyList<PieceOccurrence> RemainingOccurrences(
        IReadOnlyList<PieceOccurrence> all,
        IReadOnlyList<PlacedPieceTemplate> used)
    {
        var usedIds = used.Select(static placement => placement.Occurrence.Index).ToHashSet();
        return all
            .Where(occurrence => !usedIds.Contains(occurrence.Index))
            .OrderBy(static occurrence => occurrence.Index)
            .ToArray();
    }

    public static CanonicalPlacement ToCanonical(PlacedPieceTemplate placement) => new(
        placement.Piece,
        placement.Rotation,
        placement.OriginX,
        placement.OriginY,
        placement.Mask,
        placement.PlacementKey);

    public static SearchBitboard Union(IEnumerable<CanonicalPlacement> placements)
    {
        var result = SearchBitboard.Empty;
        foreach (var placement in placements)
        {
            result |= placement.Mask;
        }

        return result;
    }

    public static string PlacementSetKey(IEnumerable<CanonicalPlacement> placements) =>
        string.Join(
            "|",
            placements.Select(static placement => placement.Key)
                .Order(StringComparer.Ordinal));
}
