using TetrioParity.Search.Models;

namespace TetrioParity.Search.Planning;

/// <summary>Conservative compatibility projection for the existing one-shot facade.</summary>
public static class SearchCoverageMapping
{
    public static SearchCoverageStatus FromLegacy(SearchCompleteness completeness) => completeness switch
    {
        SearchCompleteness.CompleteAutoScope => SearchCoverageStatus.CompleteInScope,
        SearchCompleteness.CertifiedBest => SearchCoverageStatus.CertifiedBest,
        SearchCompleteness.CertifiedTopK => SearchCoverageStatus.CertifiedTopK,
        // This certificate does not prove the returned presentation tie set.
        SearchCompleteness.CertifiedParityMax5 => SearchCoverageStatus.HighQualitySet,
        SearchCompleteness.NoReachableTargetT => SearchCoverageStatus.NoReachableTargetT,
        SearchCompleteness.UnknownCurrentPiece or SearchCompleteness.UnknownHold or
            SearchCompleteness.UnknownQueueSuffix => SearchCoverageStatus.UnknownPieceFlow,
        SearchCompleteness.NodeLimitReached or SearchCompleteness.TimeLimitReached or
            SearchCompleteness.MemoryLimitReached => SearchCoverageStatus.ResourceLimited,
        SearchCompleteness.CancelledByNewerContext => SearchCoverageStatus.Superseded,
        SearchCompleteness.UnsupportedMovementRules or SearchCompleteness.UnsupportedSpinRules =>
            SearchCoverageStatus.UnsupportedRules,
        _ => throw new ArgumentOutOfRangeException(nameof(completeness)),
    };
}
