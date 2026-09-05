using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;

internal static partial class PersistentSearchTests
{
    public static void Register(Action<string, Action> run)
    {
        run("anytime compatibility separates coverage from verification", CoverageCompatibility);
        run("anytime request carries explicit objective without removing one-shot facade", ObjectiveCompatibility);
        run("immediate candidates carry exact generator provenance", ImmediateProvenance);
        RegisterPoolTests(run);
    }

    private static void CoverageCompatibility()
    {
        foreach (var legacy in Enum.GetValues<SearchCompleteness>())
            True(Enum.IsDefined(SearchCoverageMapping.FromLegacy(legacy)));
        Equal(SearchCoverageStatus.ResourceLimited, SearchCoverageMapping.FromLegacy(SearchCompleteness.TimeLimitReached));
        Equal(SearchCoverageStatus.HighQualitySet, SearchCoverageMapping.FromLegacy(SearchCompleteness.CertifiedParityMax5));
        True(new CandidateProvenance(CandidateGeneratorKind.HeuristicPortfolio).IsHeuristic);
        True(!CandidateProvenance.GoalDirectedDfs.IsHeuristic);
        True(!new CandidateProvenance(CandidateGeneratorKind.PatternDatabase).IsHeuristic);
    }

    private static void ObjectiveCompatibility()
    {
        foreach (var objective in Enum.GetValues<SearchObjective>())
        {
            var request = new GoalDirectedSearchRequest(SearchBoard.Empty,
                new PieceFlowInput(CellKind.I, Enumerable.Repeat(CellKind.I, 8)),
                MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins,
                new TSpinSearchOptions(MaxTotalPieces: 1), objective: objective);
            Equal(objective, request.Objective);
            var result = new GoalDirectedTSpinSearch().Search(request);
            Equal(objective, result.Objective);
            Equal(SearchCoverageStatus.NoReachableTargetT, result.CoverageStatus);
            True(!result.IsBestCertified && !result.IsTopFiveCertified);
        }
    }

    private static void ImmediateProvenance()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z..."));
        var result = new GoalDirectedTSpinSearch().Search(new GoalDirectedSearchRequest(board,
            new PieceFlowInput(CellKind.T, []), MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 1)));
        True(result.TopCandidates.Count > 0);
        foreach (var move in result.TopCandidates)
        {
            Equal(CandidateVerificationStatus.FullyVerified, move.BestPath.VerificationStatus);
            Equal(CandidateGeneratorKind.SameCurrentExact, move.BestPath.Provenance.GeneratorKind);
        }
    }

    private static void True(bool condition)
    {
        if (!condition) throw new InvalidOperationException("Expected true.");
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
    }
}
