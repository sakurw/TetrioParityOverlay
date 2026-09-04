using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Goals;

public enum PieceSpecificLineFillLowerBoundStatus
{
    Exact,
    ProvenImpossible,
    InconclusiveBudget,
}

public readonly record struct PieceSpecificLineFillLowerBoundResult(
    PieceSpecificLineFillLowerBoundStatus Status,
    int? MinimumPieces,
    int ConsumedEntries)
{
    public static PieceSpecificLineFillLowerBoundResult Exact(
        int minimumPieces,
        int consumedEntries)
    {
        if (minimumPieces < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(minimumPieces));
        }

        return new(
            PieceSpecificLineFillLowerBoundStatus.Exact,
            minimumPieces,
            consumedEntries);
    }

    public static PieceSpecificLineFillLowerBoundResult ProvenImpossible(
        int consumedEntries) =>
        new(
            PieceSpecificLineFillLowerBoundStatus.ProvenImpossible,
            null,
            consumedEntries);

    public static PieceSpecificLineFillLowerBoundResult InconclusiveBudget(
        int consumedEntries) =>
        new(
            PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget,
            null,
            consumedEntries);
}

public interface IPieceSpecificLineFillLowerBound
{
    /// <summary>
    /// Returns the exact minimum for a relaxed piece-specific line-cover
    /// problem, or null when even that relaxation cannot cover the cells.
    /// This legacy boundary remains available to custom implementations.
    /// </summary>
    int? Calculate(
        SearchBoard board,
        SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask,
        IReadOnlyList<CellKind> setupPieces);
}

public interface IBoundedPieceSpecificLineFillLowerBound
    : IPieceSpecificLineFillLowerBound
{
    PieceSpecificLineFillLowerBoundResult CalculateBounded(
        SearchBoard board,
        SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask,
        IReadOnlyList<CellKind> setupPieces,
        int maxEntries,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Dynamic program over concrete piece occurrences and their canonical line
/// intersection signatures. Inter-piece overlap is deliberately relaxed, so
/// an exact result is a safe lower bound for the later structural solver.
/// Budget exhaustion is explicitly inconclusive and must never prove a goal
/// impossible.
/// </summary>
public sealed class PieceSpecificLineFillLowerBound
    : IBoundedPieceSpecificLineFillLowerBound
{
    public const int DefaultMaxEntries = 4096;

    public int? Calculate(
        SearchBoard board,
        SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask,
        IReadOnlyList<CellKind> setupPieces)
    {
        var result = CalculateBounded(
            board,
            requiredLineMask,
            forbiddenMask,
            setupPieces,
            int.MaxValue,
            CancellationToken.None);
        return result.Status switch
        {
            PieceSpecificLineFillLowerBoundStatus.Exact =>
                result.MinimumPieces,
            PieceSpecificLineFillLowerBoundStatus.ProvenImpossible =>
                null,
            PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget =>
                throw new InvalidOperationException(
                    "The unbounded compatibility calculation exhausted its entry range."),
            _ => throw new InvalidOperationException(
                $"Unsupported line-fill lower-bound status {result.Status}."),
        };
    }

    public PieceSpecificLineFillLowerBoundResult CalculateBounded(
        SearchBoard board,
        SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask,
        IReadOnlyList<CellKind> setupPieces,
        int maxEntries,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(setupPieces);
        if (maxEntries <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxEntries));
        }

        cancellationToken.ThrowIfCancellationRequested();
        var missing = requiredLineMask & ~board.Occupancy;
        if (missing.OccupiedCount == 0)
        {
            return PieceSpecificLineFillLowerBoundResult.Exact(
                minimumPieces: 0,
                consumedEntries: 0);
        }

        var entryBudget = new EntryBudget(maxEntries);
        var occupiedOrForbidden = board.Occupancy | forbiddenMask;
        if (!entryBudget.TryConsume())
        {
            return PieceSpecificLineFillLowerBoundResult.InconclusiveBudget(
                entryBudget.Consumed);
        }

        var best = new Dictionary<SearchBitboard, int>(capacity: 1)
        {
            [SearchBitboard.Empty] = 0,
        };

        foreach (var piece in setupPieces)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!TetrominoGeometry.IsTetromino(piece))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(setupPieces),
                    piece,
                    "Expected tetromino occurrences.");
            }

            if (!TryGenerateSignatures(
                    piece,
                    missing,
                    occupiedOrForbidden,
                    entryBudget,
                    cancellationToken,
                    out var signatures))
            {
                return PieceSpecificLineFillLowerBoundResult.InconclusiveBudget(
                    entryBudget.Consumed);
            }

            var orderedBest = best
                .OrderBy(static entry => entry.Key.StableHash64)
                .ToArray();
            var next = new Dictionary<SearchBitboard, int>(orderedBest.Length);
            foreach (var state in orderedBest)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!entryBudget.TryConsume())
                {
                    return PieceSpecificLineFillLowerBoundResult.InconclusiveBudget(
                        entryBudget.Consumed);
                }

                next.Add(state.Key, state.Value);
            }

            foreach (var state in orderedBest)
            {
                cancellationToken.ThrowIfCancellationRequested();
                foreach (var signature in signatures)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var covered = state.Key | signature;
                    var count = state.Value + 1;
                    if (next.TryGetValue(covered, out var existing))
                    {
                        if (count < existing)
                        {
                            next[covered] = count;
                        }

                        continue;
                    }

                    if (!entryBudget.TryConsume())
                    {
                        return PieceSpecificLineFillLowerBoundResult.InconclusiveBudget(
                            entryBudget.Consumed);
                    }

                    next.Add(covered, count);
                }
            }

            best = next;
        }

        return best.TryGetValue(missing, out var minimum)
            ? PieceSpecificLineFillLowerBoundResult.Exact(
                minimum,
                entryBudget.Consumed)
            : PieceSpecificLineFillLowerBoundResult.ProvenImpossible(
                entryBudget.Consumed);
    }

    private static bool TryGenerateSignatures(
        CellKind piece,
        SearchBitboard missing,
        SearchBitboard occupiedOrForbidden,
        EntryBudget entryBudget,
        CancellationToken cancellationToken,
        out IReadOnlyList<SearchBitboard> signatures)
    {
        var distinct = new HashSet<SearchBitboard>();
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            cancellationToken.ThrowIfCancellationRequested();
            var local = TetrominoGeometry.GetLocalCells(piece, rotation);
            var minLocalX = local.Min(static cell => cell.X);
            var maxLocalX = local.Max(static cell => cell.X);
            var minLocalY = local.Min(static cell => cell.Y);
            var maxLocalY = local.Max(static cell => cell.Y);
            for (var originY = -minLocalY;
                 originY <= SearchBitboard.Height - 1 - maxLocalY;
                 originY++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                for (var originX = -minLocalX;
                     originX <= SearchBitboard.Width - 1 - maxLocalX;
                     originX++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var placement = SearchBitboard.Empty;
                    foreach (var cell in local)
                    {
                        placement = placement.WithCell(
                            originX + cell.X,
                            originY + cell.Y);
                    }

                    if (placement.Intersects(occupiedOrForbidden))
                    {
                        continue;
                    }

                    var signature = placement & missing;
                    if (signature.OccupiedCount == 0 ||
                        distinct.Contains(signature))
                    {
                        continue;
                    }

                    if (!entryBudget.TryConsume())
                    {
                        signatures = Array.Empty<SearchBitboard>();
                        return false;
                    }

                    distinct.Add(signature);
                }
            }
        }

        signatures = distinct
            .OrderBy(static signature => signature.StableHash64)
            .ToArray();
        return true;
    }

    private sealed class EntryBudget(int maximum)
    {
        public int Consumed { get; private set; }

        public bool TryConsume()
        {
            if (Consumed >= maximum)
            {
                return false;
            }

            Consumed++;
            return true;
        }
    }
}
