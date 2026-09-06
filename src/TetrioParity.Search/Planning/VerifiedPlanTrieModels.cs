using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>A verified original-root path together with its consumed setup prefix.</summary>
public sealed record VerifiedTerminalSuffix
{
    public VerifiedTerminalSuffix(RankedTerminalPath path, int consumedPlacements)
    {
        Path = path ?? throw new ArgumentNullException(nameof(path));
        if (consumedPlacements < 0 || consumedPlacements >= path.Construction.Steps.Count)
            throw new ArgumentOutOfRangeException(nameof(consumedPlacements));
        ConsumedPlacements = consumedPlacements;
    }
    public RankedTerminalPath Path { get; }
    public int ConsumedPlacements { get; }
}

/// <summary>One exact state shared by every verified prefix that reaches it.</summary>
public sealed class VerifiedPlanNode
{
    private readonly Dictionary<VerifiedMoveKey, VerifiedPlanNode> _children = [];
    private readonly List<VerifiedTerminalSuffix> _terminalSuffixes = [];
    private readonly ReadOnlyCollection<VerifiedTerminalSuffix> _terminalSuffixView;

    internal VerifiedPlanNode(VerifiedPlanStateKey state)
    { State = state; _terminalSuffixView = _terminalSuffixes.AsReadOnly(); }
    public int ChildCount => _children.Count;
    public IReadOnlyList<VerifiedTerminalSuffix> TerminalSuffixes => _terminalSuffixView;
    internal VerifiedPlanStateKey State { get; }
    internal IReadOnlyDictionary<VerifiedMoveKey, VerifiedPlanNode> Children => _children;

    internal bool AddChild(VerifiedMoveKey move, VerifiedPlanNode child)
    {
        if (_children.TryGetValue(move, out var existing))
        {
            if (!ReferenceEquals(existing, child))
                throw new InvalidOperationException("The same verified move reached two different exact states.");
            return false;
        }
        _children.Add(move, child);
        return true;
    }
    internal void AddSuffix(VerifiedTerminalSuffix suffix) => _terminalSuffixes.Add(suffix);
}

/// <summary>
/// Detached cumulative snapshot. SharedPrefixHits reuse an existing labeled edge;
/// TranspositionHits add a NEW edge into an already canonical node. DuplicatePaths
/// are repeated complete gameplay identities and allocate no nodes or suffixes.
/// These counters describe positive storage, not coverage or proof completeness.
/// </summary>
public sealed record VerifiedPlanTrieMetrics(long CanonicalNodes, long Edges,
    long SharedPrefixHits, long TranspositionHits, long DuplicatePaths, long Paths,
    long TerminalSuffixReferences);

internal readonly record struct VerifiedPlanStateKey(SearchBoard Board,
    string OriginalKnownQueue, int NextIndex, CellKind? CurrentPiece, CellKind? HeldPiece,
    HoldKnowledge HoldKnowledge, bool HoldAvailable, int LockedPieceCount,
    TSpinSearchOptions Scope, SearchRuleKey Rules, SearchObjective Objective, ConstructionPolicy Policy)
{
    internal VerifiedPlanStateKey Advance(SearchBoard board, PieceFlowState flow) => this with
    {
        Board = board, NextIndex = flow.NextIndex, CurrentPiece = flow.Current,
        HeldPiece = flow.HeldPiece, HoldKnowledge = flow.HoldKnowledge,
        HoldAvailable = flow.HoldAvailable, LockedPieceCount = flow.LockedPieceCount,
    };
}

internal readonly record struct VerifiedMoveKey(CellKind Piece, PieceFlowHoldAction HoldAction,
    SearchBitboard PlacedCells, RotationState Rotation, int OriginX, int OriginY);
