using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using static AuthoritativeCommitTerrainTests;
using static AuthoritativeCommitInputEvidenceTests;
using static AuthoritativeCommitVisualEvidenceTests;
using static AuthoritativeCommitOrderingTests;

internal static class AuthoritativeBoardCommitGateTests
{
    internal static void RunAll()
    {
        var tests = new Action[]
        {
            HardDropKeepsLastCommittedBoardUntilPixelsCatchUp,
            BoardEvidenceBeforeHardDropCallbackIsBuffered,
            GarbageRiseCommitsWithoutPendingLock,
            GarbageRiseCommitsWithoutConsumingPendingLock,
            StaleAndInvalidGarbageRiseCannotAdvanceLineage,
            LegalPlacementAfterGarbageRiseConsumesPendingLock,
            LegalVisualEvidenceCanCorrectWrongInputPrediction,
            LineClearCommitsBoardAndRowsAtomically,
            LegalVisualLineClearOverridesConflictingPrediction,
            ConfirmedTsdCarriesImmutableEngineReadyEvidence,
            MissingVisualClearRowsSuppressesPlacementEvidence,
            MixedGarbageAndMultiPlacementSuppressPlacementEvidence,
            ConsecutiveTPredictionsRetainGenerationSpecificEvidence,
            CandidateSpecificInputEvidenceIsNotCopiedAcrossVisualAlternatives,
            HighRotateHardDropEvidenceRebasesToReachableVisualEdge,
            HighRotateHardDropTstRemainsConfirmedEndToEnd,
            VisualTssCandidateFlowsThroughUnifiedEngine,
            VisualOnlyLockAcceptsCandidateScopedReplayEvidence,
            ExternalEvidenceRequiresExactFreshContext,
            RejectedCandidateEvidenceReasonsReachAnalyzer,
            UnsupportedGateMovementProfileNeverTrustsEvidence,
            AmbiguousVisualCandidatesArePreservedWithoutFirstSelection,
            UnsafeVisualCandidatesFailClosed,
            FourRapidLocksCommitInGenerationOrder,
            LegalLineageCommitsOldestOfMultiplePendingLocks,
            MultiPlacementSpanConsumesAllPendingLocks,
            MultiPlacementSpanLeavesFuturePendingLock,
            VisualTransitionsCommitBeforeLateInputCallbacks,
            NaturalVisualLockDoesNotStealLaterHardDrop,
            MissingParentWaitsAndThenDrainsInOrder,
            MissingParentHasFiniteObservationBudget,
            StaleVisualTransitionCannotConsumePendingLock,
        };
        var failures = new List<Exception>();
        foreach (var test in tests)
        {
            try
            {
                test();
            }
            catch (Exception exception)
            {
                failures.Add(new InvalidOperationException($"{test.Method.Name}: {exception.Message}"));
            }
        }

        if (failures.Count > 0)
        {
            throw new AggregateException(failures);
        }

        Console.WriteLine("PASS authoritative board commit gate (32 scenarios)");
    }

}
