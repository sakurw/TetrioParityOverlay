using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

internal static class DynamicDepthExpansionTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("ReviewUnlimited enables CLEAR-stagnation depth expansion by default", Options);
        run("CLEAR stagnation ignores count-only changes and resets on semantic Top-5 improvement", Ranking);
        run("dynamic depth activation preserves scheduler work and opens Layer 7 once", Scheduler);
        run("production AMHA remains starvation-free across dynamic depth activation", ProductionAmha);
    }

    private static void Options()
    {
        foreach (var profile in Enum.GetValues<SearchExecutionProfile>())
        {
            var options = PersistentSearchOptions.ForProfile(profile).Validate();
            if (profile == SearchExecutionProfile.ReviewUnlimited)
            {
                Require(options.DynamicDepthExpansion == new DynamicDepthExpansionOptions(),
                    "ReviewUnlimited dynamic depth defaults changed unexpectedly.");
                Require(options.SchedulingMode == GoalWorkSchedulingMode.AnytimeMultiHeuristic,
                    "ReviewUnlimited did not enable the production AMHA scheduler.");
            }
            else
            {
                Require(options.DynamicDepthExpansion is null,
                    $"{profile} unexpectedly enabled dynamic depth expansion.");
                Require(options.SchedulingMode == GoalWorkSchedulingMode.LegacyMultiQueue,
                    $"{profile} unexpectedly changed scheduler policy.");
            }
        }
    }

    private static void Ranking()
    {
        var best = Rank(clears: 3, holes: 0);
        var middle = Rank(clears: 2, holes: 0);
        var second = Rank(clears: 1, holes: 0);
        var improvedSecond = middle;
        var tracker = new ClearRankStagnationTracker(100);
        tracker.Initialize([best, second]);

        Require(!tracker.Observe([best, second, second], 40), "A count-only Top-5 extension reset or triggered incorrectly.");
        Require(tracker.WorkSinceImprovement == 40, "Count-only movement changed stagnation work.");
        Require(!tracker.Observe([best, improvedSecond], 40), "A semantic Top-5 improvement triggered expansion.");
        Require(tracker.WorkSinceImprovement == 0, "Semantic Top-5 improvement did not reset stagnation.");
        Require(!ClearRankStagnationTracker.SemanticImprovement([middle, middle], [best, second]),
            "A lower-rank improvement overrode a worse higher-rank position; Top-5 comparison must be lexicographic.");
        Require(!tracker.Observe([best, improvedSecond], 99), "Expansion triggered before the exact work threshold.");
        Require(tracker.Observe([best, improvedSecond], 1), "Expansion did not trigger at the exact work threshold.");

        var empty = new ClearRankStagnationTracker(10);
        empty.Initialize([]);
        Require(!empty.Observe([best], 9) && empty.WorkSinceImprovement == 0,
            "The first semantic rank should establish a new ranking baseline.");
    }

    private static void Scheduler()
    {
        var scheduler = new GoalWorkScheduler([new(5, 3), new(6, 2), new(7, 3)], initialActiveDepth: 6);
        for (var i = 0; i < 8; i++)
        {
            Require(scheduler.TryNext(out var key) && key.TotalPieceCount <= 6, "Layer 7 opened before activation.");
            scheduler.ReportWork(key, 17, 0, 0, false);
        }
        var states = scheduler.BucketMetrics.Sum(metric => metric.States);
        Require(scheduler.ActivateDepth(7), "Layer 7 did not activate.");
        Require(scheduler.BucketMetrics.Sum(metric => metric.States) == states, "Activation discarded previous scheduler work.");
        Require(scheduler.TryNext(out var next) && next.TotalPieceCount == 7, "Layer 7 was not serviced after activation.");
        Require(!scheduler.ActivateDepth(7), "Layer 7 activated more than once.");
    }

    private static void ProductionAmha()
    {
        SearchBucketKey[] keys =
        [
            new(4, 1, 1), new(4, 2, 2), new(5, 3, 3), new(6, 1, 4),
            new(6, 2, 5), new(6, 3, 6), new(7, 1, 7), new(7, 2, 8), new(7, 3, 9),
        ];
        var scheduler = new GoalWorkScheduler(keys, initialActiveDepth: 6,
            schedulingMode: GoalWorkSchedulingMode.AnytimeMultiHeuristic);

        for (var i = 0; i < 240; i++)
        {
            Require(scheduler.TryNext(out var key, out _) && key.TotalPieceCount <= 6,
                "Production AMHA serviced Layer 7 before activation.");
            scheduler.ReportWork(key, 17, i % 7 == 0 ? 1 : 0, i % 13 == 0 ? 1 : 0, false);
        }

        var before = scheduler.BucketMetrics.ToDictionary(metric => metric.Key, metric => metric.Reports);
        Require(before.Where(pair => pair.Key.TotalPieceCount <= 6).All(pair => pair.Value > 1),
            "Production AMHA starved an eligible bucket after initial coverage.");
        Require(before.Where(pair => pair.Key.TotalPieceCount == 7).All(pair => pair.Value == 0),
            "Inactive Layer 7 accumulated work before activation.");

        Require(scheduler.ActivateDepth(7), "Production AMHA failed to activate Layer 7.");
        for (var i = 0; i < 240; i++)
        {
            Require(scheduler.TryNext(out var key, out _), "Production AMHA unexpectedly ran out of work.");
            scheduler.ReportWork(key, 17, 0, 0, false);
        }

        var after = scheduler.BucketMetrics.ToDictionary(metric => metric.Key, metric => metric.Reports);
        Require(keys.All(key => after[key] > before.GetValueOrDefault(key)),
            "Production AMHA permanently starved work after Layer 7 activation.");
    }

    private static ParityRank Rank(int clears, int holes) =>
        new(true, TerrainQuality.Balanced, 6, clears, false, holes);

    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
