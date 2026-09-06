using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Goals;

/// <summary>Reuses proved row-contribution DP results; incomplete work is never cached as a negative.</summary>
internal sealed class CachedPieceSpecificLineFillLowerBound : IBoundedPieceSpecificLineFillLowerBound
{
    private readonly PieceSpecificLineFillLowerBound _source = new();
    private readonly Dictionary<Key, PieceSpecificLineFillLowerBoundResult> _entries = [];
    private readonly Queue<Key> _admission = [];
    internal long Hits { get; private set; }
    internal long EstimatedMemoryBytes => 512L + _entries.Count * 768L;

    public int? Calculate(SearchBoard board, SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask, IReadOnlyList<CellKind> setupPieces)
    {
        var result = CalculateBounded(board, requiredLineMask, forbiddenMask, setupPieces, int.MaxValue);
        return result.Status switch
        {
            PieceSpecificLineFillLowerBoundStatus.Exact => result.MinimumPieces,
            PieceSpecificLineFillLowerBoundStatus.ProvenImpossible => null,
            _ => throw new InvalidOperationException("An incomplete line-signature search cannot prove impossibility."),
        };
    }

    public PieceSpecificLineFillLowerBoundResult CalculateBounded(SearchBoard board, SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask, IReadOnlyList<CellKind> setupPieces, int maxEntries,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(setupPieces);
        if (maxEntries <= 0) throw new ArgumentOutOfRangeException(nameof(maxEntries));
        cancellationToken.ThrowIfCancellationRequested();
        var key = new Key(board, requiredLineMask, forbiddenMask, PieceMultiset.From(setupPieces));
        if (_entries.TryGetValue(key, out var cached)) { Hits++; return cached with { ConsumedEntries = 0 }; }
        var result = _source.CalculateBounded(board, requiredLineMask, forbiddenMask, setupPieces, maxEntries, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        if (result.Status != PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget)
        {
            if (_entries.Count == 512) _entries.Remove(_admission.Dequeue());
            _entries.Add(key, result);
            _admission.Enqueue(key);
        }
        return result;
    }

    private readonly record struct Key(SearchBoard Board, SearchBitboard Required, SearchBitboard Forbidden, PieceMultiset Pieces);
}
