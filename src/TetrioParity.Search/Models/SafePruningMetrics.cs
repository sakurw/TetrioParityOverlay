namespace TetrioParity.Search.Models;

/// <summary>Measured necessary-condition checks. Inconclusive work never counts as a proof prune.</summary>
public sealed record SafePruningMetrics(long RotationChecks = 0, long RotationPrunes = 0,
    long RotationAlternativesRemoved = 0, long CapacityChecks = 0, long CapacityPrunes = 0,
    long Inconclusive = 0, long SupportChecks = 0, long SupportPrunes = 0,
    long PieceFlowChecks = 0, long PieceFlowPrunes = 0, long LineSignatureQueries = 0,
    long LineSignatureCacheHits = 0, long LineSignaturePrunes = 0,
    long IntermediateClearPrunes = 0, long RedundancyPrunes = 0)
{
    public static SafePruningMetrics operator +(SafePruningMetrics a, SafePruningMetrics b) => new(
        a.RotationChecks + b.RotationChecks, a.RotationPrunes + b.RotationPrunes,
        a.RotationAlternativesRemoved + b.RotationAlternativesRemoved,
        a.CapacityChecks + b.CapacityChecks, a.CapacityPrunes + b.CapacityPrunes,
        a.Inconclusive + b.Inconclusive, a.SupportChecks + b.SupportChecks, a.SupportPrunes + b.SupportPrunes,
        a.PieceFlowChecks + b.PieceFlowChecks, a.PieceFlowPrunes + b.PieceFlowPrunes,
        a.LineSignatureQueries + b.LineSignatureQueries, a.LineSignatureCacheHits + b.LineSignatureCacheHits,
        a.LineSignaturePrunes + b.LineSignaturePrunes,
        a.IntermediateClearPrunes + b.IntermediateClearPrunes, a.RedundancyPrunes + b.RedundancyPrunes);
}
