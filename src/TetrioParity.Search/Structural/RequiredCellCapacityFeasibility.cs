using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Structural;

/// <summary>
/// A complete or over-approximating placement domain for one physical occurrence.
/// A sampled/truncated domain MUST set IsComplete=false and cannot justify pruning.
/// </summary>
public sealed record PieceCoverageDomain(PieceOccurrence Occurrence,
    IReadOnlyList<SearchBitboard> CandidateMasks, bool IsComplete);

/// <summary>
/// Capacitated occurrence-to-cell matching, deliberately forgetting correlations
/// between cells from different placements and collisions between future pieces.
/// Failure of this relaxation is a proof; success is not a construction witness.
/// </summary>
public static class RequiredCellCapacityFeasibility
{
    public static SafeFeasibilityResult Check(SearchBitboard requiredOccupied, SearchBitboard occupied,
        IReadOnlyList<PieceCoverageDomain> domains, CancellationToken cancellationToken = default,
        long maxWork = 50_000)
    {
        ArgumentNullException.ThrowIfNull(domains);
        cancellationToken.ThrowIfCancellationRequested();
        var work = new FeasibilityWork(maxWork, cancellationToken);
        if (!work.TryVisit()) return work.Result(SafeFeasibilityStatus.Inconclusive);
        if (domains.Count > 6 || domains.Any(domain => domain is null || !domain.IsComplete ||
                domain.CandidateMasks is null || !TetrominoGeometry.IsTetromino(domain.Occurrence.Piece)) ||
            domains.Select(domain => domain.Occurrence.Index).Distinct().Count() != domains.Count)
            return work.Result(SafeFeasibilityStatus.Inconclusive);

        var missing = requiredOccupied & ~occupied;
        var cells = missing.GetOccupiedCells();
        if (cells.Count == 0) return work.Result(SafeFeasibilityStatus.Possible);
        if (cells.Count > 4 * domains.Count) return work.Result(SafeFeasibilityStatus.Impossible);

        var unions = new SearchBitboard[domains.Count];
        var capacity = new int[domains.Count];
        for (var index = 0; index < domains.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var shared = -1;
            for (var previous = 0; previous < index; previous++)
                if (ReferenceEquals(domains[index].CandidateMasks, domains[previous].CandidateMasks)) { shared = previous; break; }
            if (shared >= 0)
            {
                unions[index] = unions[shared];
                capacity[index] = capacity[shared];
                continue; // Share domain scanning, never the physical source capacity.
            }
            foreach (var mask in domains[index].CandidateMasks)
            {
                if (!work.TryVisit()) return work.Result(SafeFeasibilityStatus.Inconclusive);
                if (mask.OccupiedCount != 4) return work.Result(SafeFeasibilityStatus.Inconclusive);
                if (occupied.Intersects(mask)) continue;
                var contribution = mask & missing;
                unions[index] |= contribution;
                capacity[index] = Math.Max(capacity[index], contribution.OccupiedCount);
            }
        }
        if (capacity.Sum() < cells.Count) return work.Result(SafeFeasibilityStatus.Impossible);

        // Source -> physical occurrence (maximum single-placement contribution)
        // -> each potentially coverable required cell -> sink (unit capacity).
        var source = 0;
        var firstCell = 1 + domains.Count;
        var sink = firstCell + cells.Count;
        var residual = new int[sink + 1, sink + 1];
        for (var index = 0; index < domains.Count; index++)
        {
            residual[source, 1 + index] = capacity[index];
            for (var cellIndex = 0; cellIndex < cells.Count; cellIndex++)
                if (unions[index].IsOccupied(cells[cellIndex].X, cells[cellIndex].Y))
                    residual[1 + index, firstCell + cellIndex] = 1;
        }
        for (var index = 0; index < cells.Count; index++) residual[firstCell + index, sink] = 1;

        var flow = 0;
        while (flow < cells.Count)
        {
            var predecessor = Enumerable.Repeat(-1, sink + 1).ToArray();
            predecessor[source] = source;
            var frontier = new Queue<int>();
            frontier.Enqueue(source);
            while (frontier.Count != 0 && predecessor[sink] < 0)
            {
                if (!work.TryVisit()) return work.Result(SafeFeasibilityStatus.Inconclusive);
                var from = frontier.Dequeue();
                for (var to = 0; to <= sink; to++)
                {
                    if (predecessor[to] >= 0 || residual[from, to] == 0) continue;
                    predecessor[to] = from;
                    frontier.Enqueue(to);
                }
            }
            if (predecessor[sink] < 0) return work.Result(SafeFeasibilityStatus.Impossible);
            for (var to = sink; to != source; to = predecessor[to])
            {
                var from = predecessor[to];
                residual[from, to]--;
                residual[to, from]++;
            }
            flow++;
        }
        return work.Result(SafeFeasibilityStatus.Possible);
    }

    internal static SafeFeasibilityResult Check(SearchBitboard requiredOccupied, SearchBitboard occupied,
        StructuralPieceCounts remaining, CanonicalPlacementCatalog catalog,
        CancellationToken cancellationToken = default, long maxWork = 50_000)
    {
        ArgumentNullException.ThrowIfNull(catalog);
        cancellationToken.ThrowIfCancellationRequested();
        if (maxWork < 0) throw new ArgumentOutOfRangeException(nameof(maxWork));
        if (maxWork == 0 || remaining.Total > 6) return new(SafeFeasibilityStatus.Inconclusive, 0);
        var missingCount = (requiredOccupied & ~occupied).OccupiedCount;
        if (missingCount == 0) return new(SafeFeasibilityStatus.Possible, 1);
        if (missingCount > 4 * remaining.Total) return new(SafeFeasibilityStatus.Impossible, 1);
        var domains = new List<PieceCoverageDomain>();
        foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
        {
            if (remaining.Get(piece) == 0) continue;
            cancellationToken.ThrowIfCancellationRequested();
            // CanonicalPlacementCatalog is exhaustive in its declared envelope;
            // never substitute a sampled, relevance-pruned or budgeted stream.
            var masks = new CanonicalMaskView(catalog.Get(piece));
            for (var occurrence = 0; occurrence < remaining.Get(piece); occurrence++)
                domains.Add(new(new PieceOccurrence(domains.Count, piece), masks, IsComplete: true));
        }
        return Check(requiredOccupied, occupied, domains, cancellationToken, maxWork);
    }

    private sealed class CanonicalMaskView(IReadOnlyList<CanonicalPlacement> placements) : IReadOnlyList<SearchBitboard>
    {
        public int Count => placements.Count;
        public SearchBitboard this[int index] => placements[index].Mask;
        public IEnumerator<SearchBitboard> GetEnumerator()
        {
            foreach (var placement in placements) yield return placement.Mask;
        }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
