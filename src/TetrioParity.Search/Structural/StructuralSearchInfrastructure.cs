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

    public void RecordRelevancePrune() => RelevancePrunes++;

    public StructuralSearchDiagnostics CreateDiagnostics() => new(
        LineFillStates,
        ScaffoldStates,
        TranspositionHits,
        MemoEntries,
        CanonicalPlacements,
        LineFillPartials,
        StructuralCandidates,
        FullRowPrunes,
        RelevancePrunes);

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
    private readonly Dictionary<CellKind, IReadOnlyList<CanonicalPlacement>> _cache = [];

    public CanonicalPlacementCatalog(
        SearchBoard board,
        AutoConstructionEnvelope envelope,
        SearchBitboard forbidden,
        StructuralSearchContext context)
    {
        _board = board;
        _envelope = envelope;
        _forbidden = forbidden;
        _context = context;
    }

    public IReadOnlyList<CanonicalPlacement> Get(CellKind piece)
    {
        if (_cache.TryGetValue(piece, out var cached))
        {
            return cached;
        }

        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentException("Expected a tetromino.", nameof(piece));
        }

        var byMask = new Dictionary<SearchBitboard, CanonicalPlacement>();
        foreach (var rotation in PracticalRotationOrder.Values)
        {
            _context.CheckCancellation();
            var local = TetrominoGeometry.GetLocalCells(piece, rotation);
            var minLocalX = local.Min(static cell => cell.X);
            var maxLocalX = local.Max(static cell => cell.X);
            var minLocalY = local.Min(static cell => cell.Y);
            var maxLocalY = local.Max(static cell => cell.Y);
            var minOriginX = _envelope.MinX - minLocalX;
            var maxOriginX = _envelope.MaxXExclusive - 1 - maxLocalX;
            var minOriginY = _envelope.MinY - minLocalY;
            var maxOriginY = _envelope.MaxYExclusive - 1 - maxLocalY;

            for (var originY = minOriginY; originY <= maxOriginY; originY++)
            {
                _context.CheckCancellation();
                for (var originX = minOriginX; originX <= maxOriginX; originX++)
                {
                    var mask = SearchBitboard.Empty;
                    foreach (var cell in local)
                    {
                        mask = mask.WithCell(originX + cell.X, originY + cell.Y);
                    }

                    if (mask.Intersects(_board.Occupancy) ||
                        mask.Intersects(_forbidden))
                    {
                        continue;
                    }

                    if (new SearchBoard(_board.Occupancy | mask).HasFullRows)
                    {
                        _context.RecordFullRowPrune();
                        continue;
                    }

                    byMask.TryAdd(
                        mask,
                        new CanonicalPlacement(
                            piece,
                            rotation,
                            originX,
                            originY,
                            mask,
                            StructuralKeys.Placement(piece, mask)));
                }
            }
        }

        cached = byMask.Values
            .OrderBy(static placement => PracticalRotationOrder.Priority(placement.Rotation))
            .ThenBy(static placement => placement.OriginY)
            .ThenBy(static placement => placement.OriginX)
            .ToArray();
        _cache.Add(piece, cached);
        _context.RecordCanonicalPlacements(cached.Count);
        return cached;
    }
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
