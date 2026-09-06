using System.Diagnostics;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>One-shot budget adapter; the exact cursor itself is also used by persistent sessions.</summary>
internal static class ExactShallowSearchIntegration
{
    internal static void AdvanceDiscovery(GoalDirectedSearchRequest request, long started,
        TwoPieceExactLayer? two, GoalDirectedDiscoveryWork work, CandidatePool pool,
        ISet<string> evaluated, CancellationToken token)
    {
        var useTwo = two is { IsComplete: false };
        while (!work.IsComplete || two is { IsComplete: false })
        {
            token.ThrowIfCancellationRequested();
            var time = Remaining(request, started);
            var states = request.StructuralBudget.MaxVisitedStates - work.StructuralStates - (two?.States ?? 0);
            var results = request.StructuralBudget.MaxResults - work.StructuralResults - (two?.EmittedCandidates ?? 0);
            if (time <= TimeSpan.Zero || states <= 0 || results <= 0) return;
            var quantum = new SearchSliceBudget(time < TimeSpan.FromMilliseconds(8) ? time : TimeSpan.FromMilliseconds(8),
                Math.Min(states, 512), (int)Math.Min(results, 8), 8);
            if (two is { IsComplete: false } && (useTwo || work.IsComplete))
                two.Advance(quantum, path => { pool.Add(path); evaluated.Add(path.GameplayPathKey); }, token);
            else
                work.Advance(quantum, pool, evaluated, token);
            useTwo = !useTwo;
        }
    }

    internal static SearchLayerExploration ExploreLayer(GoalDirectedSearchRequest request, long started,
        TwoPieceExactLayer layer, SearchBudgetLedger ledger, Action<RankedTerminalPath> retain, CancellationToken token)
    {
        var paths = new List<RankedTerminalPath>();
        var remaining = Remaining(request, started);
        var statesBefore = layer.States;
        var candidatesBefore = layer.EmittedCandidates;
        try
        {
            if (remaining > TimeSpan.Zero && ledger.TryCreateRemainingBudget(out var budget))
                layer.Advance(new SearchSliceBudget(remaining, budget.MaxVisitedStates,
                    budget.MaxResults, long.MaxValue), path => { retain(path); paths.Add(path); }, token);
        }
        finally { ledger.ConsumeExactMovement(layer.States - statesBefore, layer.EmittedCandidates - candidatesBefore); }
        // IsComplete on the cursor means known geometry was exhausted. The caller
        // separately checks all HOLD/queue branches before making a scope proof.
        return new(paths, TwoPieceExactDiagnostics.ProjectLayer(layer) with { Completed = layer.IsComplete },
            layer.IsComplete ? null : !ledger.TryCreateRemainingBudget(out _)
                ? SearchCompleteness.NodeLimitReached : SearchCompleteness.TimeLimitReached);
    }

    private static TimeSpan Remaining(GoalDirectedSearchRequest request, long started) =>
        request.TimeLimit is { } limit ? limit - Stopwatch.GetElapsedTime(started) : TimeSpan.MaxValue;
}
