using TetrioParity.Search.Planning;

internal static class GoalWorkSchedulerTests
{
    public static void Register(Action<string, Action> run)
    {
        run("scheduler initially covers every depth at its highest clear", InitialDepthCoverage);
        run("scheduler preserves weighted TST TSD single shares", WeightedMinimumShares);
        run("scheduler is deterministic for identical feedback", DeterministicFeedback);
        run("heavy unfinished bucket cannot starve other work", HeavyBucketDoesNotStarve);
        run("completed scheduler bucket is never selected again", CompletedBucketIsRemoved);
        run("scheduler selects 128 512 and 2048 state quanta", StateQuantumProgression);
    }

    private static void InitialDepthCoverage()
    {
        var keys = Enumerable.Range(1, 7)
            .SelectMany(static depth => new[]
            {
                new SearchBucketKey(depth, 1),
                new SearchBucketKey(depth, 3),
                new SearchBucketKey(depth, 2),
            })
            .Reverse()
            .ToArray();
        var scheduler = new GoalWorkScheduler(keys);
        var firstPass = new List<SearchBucketKey>();

        for (var index = 0; index < 7; index++)
        {
            True(scheduler.TryNext(out var key));
            firstPass.Add(key);
            scheduler.ReportWork(key, 128, 0, 0, completed: false);
        }

        SequenceEqual(Enumerable.Range(1, 7), firstPass.Select(static key => key.TotalPieceCount));
        True(firstPass.All(static key => key.TargetClearCount == 3));
    }

    private static void WeightedMinimumShares()
    {
        SearchBucketKey[] keys =
        [
            new(1, 1),
            new(1, 2),
            new(1, 3),
        ];
        var scheduler = new GoalWorkScheduler(keys);
        scheduler.SetClearClassCounts(new Dictionary<int, int>
        {
            [1] = 10,
            [2] = 10,
            [3] = 10,
        });
        var selections = new Dictionary<int, int>
        {
            [1] = 0,
            [2] = 0,
            [3] = 0,
        };

        for (var index = 0; index < 900; index++)
        {
            True(scheduler.TryNext(out var key));
            selections[key.TargetClearCount]++;
            scheduler.ReportWork(key, 256, 0, 0, completed: false);
        }

        True(selections[3] > selections[2]);
        True(selections[2] > selections[1]);
        True(selections[1] > 0);
    }

    private static void DeterministicFeedback()
    {
        var keys = Enumerable.Range(1, 5)
            .SelectMany(static depth => new[]
            {
                new SearchBucketKey(depth, 3, SetupPieceMultiset: (ulong)depth),
                new SearchBucketKey(depth, 2, OrientationClass: depth % 2),
                new SearchBucketKey(depth, 1, PivotBand: depth),
            })
            .ToArray();
        var first = new GoalWorkScheduler(keys);
        var second = new GoalWorkScheduler(keys.Reverse());
        var clearCounts = new Dictionary<int, int> { [1] = 6, [2] = 1, [3] = 0 };
        first.SetClearClassCounts(clearCounts);
        second.SetClearClassCounts(clearCounts);

        for (var index = 0; index < 240; index++)
        {
            True(first.TryNext(out var firstKey));
            True(second.TryNext(out var secondKey));
            Equal(firstKey, secondKey);

            var states = 64L + firstKey.TotalPieceCount * 37L + index % 7;
            var newPaths = (index + firstKey.TargetClearCount) % 11 == 0 ? 1 : 0;
            var newFirstMoves = (index + firstKey.TotalPieceCount) % 17 == 0 ? 1 : 0;
            var nearComplete = index % 29 == 0;
            first.ReportWork(firstKey, states, newPaths, newFirstMoves, completed: false, nearComplete);
            second.ReportWork(secondKey, states, newPaths, newFirstMoves, completed: false, nearComplete);
        }

        SequenceEqual(first.BucketMetrics, second.BucketMetrics);
    }

    private static void HeavyBucketDoesNotStarve()
    {
        var heavy = new SearchBucketKey(1, 3);
        var keys = Enumerable.Range(1, 7)
            .Select(static depth => new SearchBucketKey(depth, 3))
            .Append(new SearchBucketKey(1, 1))
            .ToArray();
        var scheduler = new GoalWorkScheduler(keys);
        var visited = new HashSet<SearchBucketKey>();

        for (var index = 0; index < 240; index++)
        {
            True(scheduler.TryNext(out var key));
            visited.Add(key);
            if (key == heavy)
            {
                scheduler.ReportWork(key, 1_000_000, 0, 0, completed: false);
            }
            else
            {
                scheduler.ReportWork(key, 128, 0, index % 31 == 0 ? 1 : 0, completed: false);
            }
        }

        True(keys.All(visited.Contains));
        True(scheduler.BucketMetrics
            .Where(metrics => metrics.Key != heavy)
            .All(static metrics => metrics.Quanta > 1));
    }

    private static void CompletedBucketIsRemoved()
    {
        var completed = new SearchBucketKey(1, 3);
        var remaining = new SearchBucketKey(2, 3);
        var scheduler = new GoalWorkScheduler([remaining, completed]);

        True(scheduler.TryNext(out var first));
        Equal(completed, first);
        scheduler.ReportWork(first, 64, 1, 1, completed: true);

        for (var index = 0; index < 50; index++)
        {
            True(scheduler.TryNext(out var next));
            Equal(remaining, next);
            scheduler.ReportWork(next, 128, 0, 0, completed: false);
        }

        var completedMetrics = scheduler.BucketMetrics.Single(metrics => metrics.Key == completed);
        True(completedMetrics.Completed);
        Equal(1L, completedMetrics.Quanta);
    }

    private static void StateQuantumProgression()
    {
        var key = new SearchBucketKey(3, 3);
        var scheduler = new GoalWorkScheduler([key]);

        Equal(GoalWorkScheduler.InitialStateQuantum, scheduler.GetStateQuantum(key));
        True(scheduler.TryNext(out var first));
        Equal(key, first);
        Equal(GoalWorkScheduler.InitialStateQuantum, scheduler.GetStateQuantum(key));
        scheduler.ReportWork(key, 128, 1, 0, completed: false);
        Equal(GoalWorkScheduler.ProductiveStateQuantum, scheduler.GetStateQuantum(key));

        True(scheduler.TryNext(out var resumed));
        Equal(key, resumed);
        scheduler.ReportWork(key, 512, 0, 0, completed: false, nearComplete: true);
        Equal(GoalWorkScheduler.NearCompleteStateQuantum, scheduler.GetStateQuantum(key));

        var metrics = scheduler.BucketMetrics.Single();
        Equal(2L, metrics.Quanta);
        Equal(2L, metrics.Reports);
        Equal(640L, metrics.States);
        Equal(1L, metrics.NewPaths);
        True(metrics.NearComplete);
    }

    private static void True(bool condition)
    {
        if (!condition) throw new InvalidOperationException("Expected true.");
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"Expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }
}
