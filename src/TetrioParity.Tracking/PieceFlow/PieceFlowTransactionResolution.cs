namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Publishes acceptance only when every surviving interpretation agrees and supplies evidence.</summary>
internal static class PieceFlowTransactionResolution
{
    internal static ReplayState Resolve(ReplayState state, long timestamp)
    {
        var transactions = state.Transactions.Select(transaction =>
        {
            if (transaction.IsClosed) return transaction;
            var choices = state.Hypotheses.Select(item =>
                item.HoldChoices.FirstOrDefault(choice => choice.IntentId == transaction.IntentId)).ToArray();
            if (choices.Any(choice => choice is null))
            {
                if (!state.InformationLost) return transaction;
                return transaction with { Status = HoldTransactionStatus.Ambiguous,
                    Evidence = transaction.Evidence | HoldTransactionEvidence.HypothesisCollapse,
                    UpdatedAtTicks = timestamp, IsClosed = state.LastAuthoritativeLockAt > transaction.InputTimestampTicks };
            }
            var concrete = choices.Select(choice => choice!).ToArray();
            var kinds = concrete.Select(choice => choice.Kind).Distinct().ToArray();
            var evidence = concrete.Aggregate(transaction.Evidence, (value, choice) => value | choice.Evidence);
            var allClosed = concrete.All(choice => choice.Closed);
            var allProven = concrete.All(choice => choice.Evidence != HoldTransactionEvidence.None || choice.Closed);
            var status = kinds.Length == 1 && allProven
                ? kinds[0] == HoldTransitionKind.Ignored ? HoldTransactionStatus.Rejected : HoldTransactionStatus.Accepted
                : allClosed || evidence != HoldTransactionEvidence.None ? HoldTransactionStatus.Ambiguous
                : HoldTransactionStatus.StillPending;
            var closed = allClosed || status is HoldTransactionStatus.Accepted or HoldTransactionStatus.Rejected;
            return transaction with { Status = status, Evidence = evidence, IsClosed = closed,
                UpdatedAtTicks = status != transaction.Status || evidence != transaction.Evidence || closed != transaction.IsClosed
                    ? timestamp : transaction.UpdatedAtTicks };
        }).ToArray();
        var activeIds = transactions.Where(item => !item.IsClosed).Select(item => item.IntentId).ToHashSet();
        return state with
        {
            Transactions = transactions,
            Hypotheses = state.Hypotheses.Select(item => item with
                { HoldChoices = item.HoldChoices.Where(choice => activeIds.Contains(choice.IntentId)).ToArray() }).ToArray(),
            Phase = state.Phase == GameEpochPhase.AwaitingInitialVisualState && transactions.Any(item => item.Status == HoldTransactionStatus.Accepted)
                ? GameEpochPhase.Playing : state.Phase,
        };
    }
}
