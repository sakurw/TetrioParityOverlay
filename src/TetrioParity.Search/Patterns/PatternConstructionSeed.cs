using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Patterns;

/// <summary>Finite offline input, not a trusted template or a second kernel model.
/// Existing placement/Core pose types hold source-board coordinates. Occurrence
/// indexes name the supplied lock order, which is checked before normalization.</summary>
public sealed record PatternConstructionSeed(string Id, SearchBoard Board,
    IReadOnlyList<NormalizedPlacement> Placements, PlacementPoseEvidence Terminal,
    IReadOnlyList<int> ClearRows)
{
    public int TotalPieceCount => Placements.Count + 1;
    public ConstructionPolicy Policy => Placements.Count(placement => placement.IsParking) switch
    {
        0 => ConstructionPolicy.StrictRelevant,
        1 => ConstructionPolicy.ExactOneParking,
        2 => ConstructionPolicy.HeuristicTwoParking,
        _ => throw new ArgumentException("At most two explicit parking occurrences are supported."),
    };
}

public sealed record PatternSourceReceipt(string PatternId, string SeedId, int TotalPieces,
    int ClearCount, ConstructionPolicy Policy);
