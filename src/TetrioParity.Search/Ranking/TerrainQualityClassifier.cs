using TetrioParity.Core.Domain;

namespace TetrioParity.Search.Ranking;

public interface ITerrainQualityClassifier
{
    TerrainQuality Classify(ParityAnalysis parity);
}

/// <summary>
/// Applies the parity-tracking acceptance sets to a directly recounted state.
/// Even-width residues 0/1/3 and odd-width residues 0/1 are accepted.
/// </summary>
public sealed class TerrainQualityClassifier : ITerrainQualityClassifier
{
    public TerrainQuality Classify(ParityAnalysis parity)
    {
        ArgumentNullException.ThrowIfNull(parity);
        var evenAccepted = parity.EvenWidthSide.Residue is 0 or 1 or 3;
        var oddAccepted = parity.OddWidthSide.Residue is 0 or 1;
        return (evenAccepted, oddAccepted) switch
        {
            (true, true) => TerrainQuality.Balanced,
            (true, false) or (false, true) => TerrainQuality.OneSideDisturbed,
            _ => TerrainQuality.BothSidesDisturbed,
        };
    }
}
