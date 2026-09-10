using System.Numerics;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Planning;

namespace TetrioParity.Search.Structural;

/// <summary>
/// BFWS f2=(w_h,h) with singleton novelty, or alternation of (w,g) and (h,g) queues.
/// h is unfilled target cells. Atoms are added occupied cells and remaining piece
/// counts. Novelty only orders construction states; it never certifies or prunes.
/// ABS uses unpartitioned novelty and two queues, not the full LAMA planner.
/// Structural roofs, exact gameplay verification and final CLEAR rank are shared.
/// </summary>
internal sealed class NoveltyLineFillCursor : ILineFillSearchCursor
{
    private readonly SearchBoard _board;
    private readonly TSpinGoal _goal;
    private readonly IReadOnlyList<PieceOccurrence> _pieces;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly StructuralSearchContext _context;
    private readonly bool _alternate;
    private readonly SearchResearchCounters _counters;
    private readonly HashSet<(int Partition, int Atom)> _seenAtoms = [];
    private readonly HashSet<CompactPlacementSet> _emitted = [];
    private readonly HashSet<Node> _open = [];
    private PriorityQueue<Node, (int, int, long)> _novelty = new();
    private PriorityQueue<Node, (int, int, long)> _heuristic = new();
    private Node? _expanding;
    private long _serial;
    private bool _heuristicTurn;

    internal NoveltyLineFillCursor(SearchBoard board, TSpinGoal goal, IReadOnlyList<PieceOccurrence> pieces,
        CanonicalPlacementCatalog catalog, StructuralSearchContext context, bool alternate,
        SearchResearchCounters counters)
    {
        _board = board; _goal = goal; _pieces = pieces; _catalog = catalog;
        _context = context; _alternate = alternate; _counters = counters;
        if (!board.HasFullRows && !goal.RequiredEmpty.Intersects(board.Occupancy))
            Enqueue(new(goal.Core.LineRequiredMask & ~board.Occupancy, SearchBitboard.Empty,
                StructuralPieceCounts.From(pieces), [], StructuralFeasibilityPruning.InitialRotations(goal)));
    }

    public bool IsComplete => _expanding is null && _open.Count == 0;
    public long EstimatedMemoryBytes => 4096L + _seenAtoms.Count * 64L + _emitted.Count * 2048L +
        _open.Sum(n => 512L + n.Selected.Length * 128L) + _open.Count * 48L +
        // Count stale queue references too; conservative double accounting is intentional.
        _novelty.UnorderedItems.Sum(i => 64L + (!_open.Contains(i.Element) ? 512L + i.Element.Selected.Length * 128L : 0)) +
        _heuristic.UnorderedItems.Sum(i => 64L + (!_open.Contains(i.Element) ? 512L + i.Element.Selected.Length * 128L : 0)) +
        (_expanding is { } n ? 512L + n.Selected.Length * 128L + (n.Choices?.Count ?? 0) * 192L : 0);

    public PartialConstruction? Step()
    {
        if (IsComplete) return null;
        if (_expanding is null)
        {
            var useHeuristic = _alternate && _heuristicTurn;
            if (_alternate) _heuristicTurn = !_heuristicTurn;
            var queue = useHeuristic ? _heuristic : _novelty;
            Node? current = null;
            while (queue.TryDequeue(out var candidate, out _))
                if (_open.Remove(candidate)) { current = candidate; break; }
            if (current is null) throw new InvalidOperationException("Research frontier lost a live node.");
            if (useHeuristic) _counters.HeuristicSelections++; else _counters.NoveltySelections++;
            _context.VisitLineFill();
            current.RotationBits = StructuralFeasibilityPruning.SurvivingRotations(_goal,
                _board.Occupancy | current.Added, current.RotationBits, _context);
            if (current.RotationBits.IsZero) return null;
            if (current.Required.OccupiedCount == 0)
            {
                if (!_emitted.Add(CompactPlacementSet.Create(current.Selected))) return null;
                var assigned = StructuralPlacementHelpers.AssignOccurrences(current.Selected, _pieces);
                _context.RecordLineFillPartial();
                return new PartialConstruction(assigned, new SearchBoard(_board.Occupancy | current.Added),
                    StructuralPlacementHelpers.RemainingOccurrences(_pieces, assigned));
            }
            if (current.Remaining.Total == 0 ||
                !StructuralFeasibilityPruning.HasCapacity(current.Required, _board.Occupancy | current.Added,
                    current.Remaining, _catalog, _context)) return null;
            current.Choices = IndexedStructuralMrv.LineFill(_board, _catalog, current.Required, current.Added,
                current.Remaining, _context);
            _expanding = current;
            return null;
        }
        var parent = _expanding;
        if (parent.NextChoice >= parent.Choices!.Count) { _expanding = null; return null; }
        var choice = parent.Choices[parent.NextChoice++];
        if (choice.Placement.Mask.Intersects(parent.Added)) return null;
        var added = parent.Added | choice.Placement.Mask;
        if (new SearchBoard(_board.Occupancy | added).HasFullRows)
        { _context.RecordFullRowPrune(); return null; }
        Enqueue(new(parent.Required & ~choice.Placement.Mask, added,
            parent.Remaining.Remove(choice.Piece), parent.Selected.Append(choice.Placement).ToArray(), parent.RotationBits));
        return null;
    }

    private void Enqueue(Node node)
    {
        var h = node.Required.OccupiedCount;
        var partition = _alternate ? 0 : h;
        var novel = false;
        foreach (var cell in node.Added.GetOccupiedCells())
            novel |= _seenAtoms.Add((partition, cell.Y * SearchBitboard.Width + cell.X));
        var counts = node.Remaining.Packed;
        for (var slot = 0; slot < 7; slot++)
            novel |= _seenAtoms.Add((partition, SearchBitboard.CellCount + slot * 8 + (int)((counts >> (4 * slot)) & 15)));
        // At most 400 occupied-cell + 7*7 count atoms per partition. No eviction.
        node.Novelty = novel ? 1 : 2;
        node.Serial = _serial++;
        _counters.Evaluations++;
        if (novel) _counters.Novel++;
        _open.Add(node);
        _novelty.Enqueue(node, (node.Novelty, _alternate ? node.Selected.Length : h, node.Serial));
        if (_alternate) _heuristic.Enqueue(node, (h, node.Selected.Length, node.Serial));
        if (_alternate && (_novelty.Count > 2 * _open.Count + 256 || _heuristic.Count > 2 * _open.Count + 256))
        {
            _novelty = new(_open.Select(n => (n, (n.Novelty, n.Selected.Length, n.Serial))));
            _heuristic = new(_open.Select(n => (n, (n.Required.OccupiedCount, n.Selected.Length, n.Serial))));
        }
    }

    private sealed class Node(SearchBitboard required, SearchBitboard added, StructuralPieceCounts remaining,
        CanonicalPlacement[] selected, BigInteger rotationBits)
    {
        internal SearchBitboard Required { get; } = required;
        internal SearchBitboard Added { get; } = added;
        internal StructuralPieceCounts Remaining { get; } = remaining;
        internal CanonicalPlacement[] Selected { get; } = selected;
        internal BigInteger RotationBits { get; set; } = rotationBits;
        internal IReadOnlyList<LineFillExactCoverSolver.LineFillChoice>? Choices { get; set; }
        internal int NextChoice { get; set; }
        internal int Novelty { get; set; }
        internal long Serial { get; set; }
    }
}
