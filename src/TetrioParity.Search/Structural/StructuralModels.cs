using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Structural;

public readonly record struct PieceOccurrence
{
    public PieceOccurrence(int index, CellKind piece)
    {
        if (index is < 0 or > 5)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }

        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentException("A setup occurrence must be a tetromino.", nameof(piece));
        }

        Index = index;
        Piece = piece;
    }

    /// <summary>
    /// Stable identity for subset bookkeeping. It is not a required placement
    /// turn; equal-kind templates remain freely exchangeable during ordering.
    /// </summary>
    public int Index { get; }

    public CellKind Piece { get; }
}

public sealed class PlacedPieceTemplate
{
    private readonly IReadOnlyList<GameplayGridPoint> _cells;

    public PlacedPieceTemplate(
        PieceOccurrence occurrence,
        RotationState rotation,
        int originX,
        int originY)
    {
        var cells = TetrominoGeometry.GetAbsoluteCells(
            occurrence.Piece,
            rotation,
            originX,
            originY);
        if (cells.Any(static cell =>
                (uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height))
        {
            throw new ArgumentOutOfRangeException(
                nameof(originX),
                "Every placement cell must be inside the 10x40 board.");
        }

        var mask = SearchBitboard.Empty;
        foreach (var cell in cells)
        {
            mask = mask.WithCell(cell.X, cell.Y);
        }

        Occurrence = occurrence;
        Rotation = rotation;
        OriginX = originX;
        OriginY = originY;
        Mask = mask;
        _cells = Array.AsReadOnly(cells);
        PlacementKey = StructuralKeys.Placement(occurrence.Piece, mask);
    }

    public PieceOccurrence Occurrence { get; }

    public CellKind Piece => Occurrence.Piece;

    public RotationState Rotation { get; }

    public int OriginX { get; }

    public int OriginY { get; }

    public SearchBitboard Mask { get; }

    public IReadOnlyList<GameplayGridPoint> Cells => _cells;

    /// <summary>Exact geometry key. The occurrence index is intentionally excluded.</summary>
    public string PlacementKey { get; }
}

public sealed class PartialConstruction
{
    private readonly IReadOnlyList<PlacedPieceTemplate> _placements;
    private readonly IReadOnlyList<PieceOccurrence> _remainingOccurrences;

    public PartialConstruction(
        IEnumerable<PlacedPieceTemplate> placements,
        SearchBoard board,
        IEnumerable<PieceOccurrence> remainingOccurrences)
    {
        ArgumentNullException.ThrowIfNull(placements);
        ArgumentNullException.ThrowIfNull(remainingOccurrences);
        _placements = Array.AsReadOnly(placements
            .OrderBy(static placement => placement.PlacementKey, StringComparer.Ordinal)
            .ToArray());
        _remainingOccurrences = Array.AsReadOnly(remainingOccurrences
            .OrderBy(static occurrence => occurrence.Index)
            .ToArray());
        Board = board;
    }

    public IReadOnlyList<PlacedPieceTemplate> Placements => _placements;

    public SearchBoard Board { get; }

    public IReadOnlyList<PieceOccurrence> RemainingOccurrences => _remainingOccurrences;
}

public sealed class StructuralConstruction
{
    private readonly IReadOnlyList<PlacedPieceTemplate> _placements;

    public StructuralConstruction(
        IEnumerable<PlacedPieceTemplate> placements,
        SearchBoard setupBoard)
    {
        ArgumentNullException.ThrowIfNull(placements);
        var copy = placements
            .OrderBy(static placement => placement.Occurrence.Index)
            .ToArray();
        if (copy.Select(static placement => placement.Occurrence.Index).Distinct().Count() !=
            copy.Length)
        {
            throw new ArgumentException(
                "Each setup occurrence must appear at most once.",
                nameof(placements));
        }

        _placements = Array.AsReadOnly(copy);
        SetupBoard = setupBoard;
        StableKey = string.Join(
            "|",
            copy.Select(static placement => placement.PlacementKey)
                .Order(StringComparer.Ordinal));
    }

    public IReadOnlyList<PlacedPieceTemplate> Placements => _placements;

    /// <summary>Board immediately before the terminal T is placed.</summary>
    public SearchBoard SetupBoard { get; }

    /// <summary>Exact placement-set key, canonical under same-kind occurrence exchange.</summary>
    public string StableKey { get; }
}

public sealed record SearchBudget(
    long MaxVisitedStates = 250_000,
    int MaxResults = 10_000,
    int MaxMemoEntries = 100_000,
    bool EnableMemoization = true)
{
    public SearchBudget Validate()
    {
        if (MaxVisitedStates <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxVisitedStates));
        }

        if (MaxResults <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxResults));
        }

        if (MaxMemoEntries < 0 || (EnableMemoization && MaxMemoEntries == 0))
        {
            throw new ArgumentOutOfRangeException(nameof(MaxMemoEntries));
        }

        return this;
    }
}

public enum StructuralSearchStopReason
{
    Complete,
    StateBudgetExceeded,
    ResultBudgetExceeded,
    MemoryBudgetExceeded,
}

public sealed record StructuralSearchDiagnostics(
    long LineFillStates,
    long ScaffoldStates,
    long TranspositionHits,
    long MemoEntries,
    long CanonicalPlacements,
    long LineFillPartials,
    long StructuralCandidates,
    long FullRowPrunes,
    long RelevancePrunes)
{
    public TetrioParity.Search.Models.SafePruningMetrics Pruning { get; init; } = new();
}

public sealed class StructuralSearchResult
{
    private readonly IReadOnlyList<StructuralConstruction> _constructions;

    public StructuralSearchResult(
        IEnumerable<StructuralConstruction> constructions,
        StructuralSearchStopReason stopReason,
        StructuralSearchDiagnostics diagnostics)
    {
        ArgumentNullException.ThrowIfNull(constructions);
        _constructions = Array.AsReadOnly(constructions
            .OrderBy(static construction => construction.StableKey, StringComparer.Ordinal)
            .ToArray());
        StopReason = stopReason;
        Diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
    }

    public IReadOnlyList<StructuralConstruction> Constructions => _constructions;

    public StructuralSearchStopReason StopReason { get; }

    public bool IsComplete => StopReason == StructuralSearchStopReason.Complete;

    public StructuralSearchDiagnostics Diagnostics { get; }
}

public sealed record StructuralSearchRequest
{
    public StructuralSearchRequest(
        SearchBoard board,
        TSpinGoal goal,
        SearchBudget? budget = null)
    {
        Board = board;
        Goal = goal ?? throw new ArgumentNullException(nameof(goal));
        Budget = (budget ?? new SearchBudget()).Validate();
        if (goal.SetupPieceCount is < 0 or > 6)
        {
            throw new ArgumentException(
                "Structural search supports zero through six setup pieces.",
                nameof(goal));
        }
    }

    public SearchBoard Board { get; }

    public TSpinGoal Goal { get; }

    public SearchBudget Budget { get; }

    internal PlacementCatalogCache? CatalogCache { get; init; }
    public bool RequireConstructionRelevance { get; init; } = true;
}

public interface ILineFillExactCoverSolver
{
    IEnumerable<PartialConstruction> Solve(
        SearchBoard board,
        TSpinGoal goal,
        IReadOnlyList<PieceOccurrence> setupPieces,
        SearchBudget budget,
        CancellationToken cancellationToken);
}

public interface IScaffoldAndRoofSolver
{
    IEnumerable<StructuralConstruction> Solve(
        SearchBoard board,
        TSpinGoal goal,
        PartialConstruction lineFill,
        IReadOnlyList<PieceOccurrence> setupPieces,
        SearchBudget budget,
        CancellationToken cancellationToken);
}

public interface IStructuralExactSolver
{
    StructuralSearchResult Solve(
        StructuralSearchRequest request,
        CancellationToken cancellationToken = default);
}

internal static class StructuralKeys
{
    public static string Placement(CellKind piece, SearchBitboard mask) =>
        $"{piece}:{Mask(mask)}";

    public static string Mask(SearchBitboard mask)
    {
        Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
        mask.CopyWordsTo(words);
        return string.Join(
            "-",
            words.ToArray().Select(static word => word.ToString("X16")));
    }
}
