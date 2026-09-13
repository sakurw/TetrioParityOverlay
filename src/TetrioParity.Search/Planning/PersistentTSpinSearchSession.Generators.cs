using System.Diagnostics;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Planning;

public sealed partial class PersistentTSpinSearchSession
{
    private HeuristicPortfolioWork? _heuristics;
    private int _nextGenerator = 3;
    private readonly Dictionary<CandidateGeneratorKind, GeneratorCounters> _generatorSchedule = [];

    private IReadOnlyList<GeneratorSchedulingMetrics> GeneratorScheduleMetrics => _generatorSchedule
        .OrderBy(pair => pair.Key).Select(pair => new GeneratorSchedulingMetrics(pair.Key,
            pair.Value.Quanta, pair.Value.Elapsed, pair.Value.States, pair.Value.Results,
            pair.Value.Ordered, pair.Value.NewPaths)).ToArray();

    /// <summary>
    /// Persistent RR between two-piece exact, structural, pattern, prefix/kernel, beam-stack and heuristic work. The structural lane gets
    /// a larger quantum, while even one-state slices rotate to the next generator.
    /// Exact-only execution retains the original unsplit call and proof frontier.
    /// Auxiliary exhaustion is never interpreted as exact-scope completion.
    /// </summary>
    private void AdvanceDiscoveryGenerators(SearchSliceBudget budget, long sliceStarted,
        long initialStates, long initialResults, long initialOrdered, CancellationToken token)
    {
        var noProgress = 0;
        while (CanContinue)
        {
            var time = budget.TimeQuantum - Stopwatch.GetElapsedTime(sliceStarted);
            var states = Math.Min(budget.StructuralStateQuantum - (TotalStates - initialStates),
                Options.HasUnlimitedCumulativeWork ? long.MaxValue : Options.CumulativeStateLimit - TotalStates);
            var results = budget.StructuralResultQuantum - (TotalStructuralResults - initialResults);
            var ordered = Math.Min(budget.OrderedVerificationQuantum - (TotalOrderedVerifications - initialOrdered),
                Options.HasUnlimitedCumulativeWork ? long.MaxValue : Options.CumulativeOrderedLimit - TotalOrderedVerifications);
            if (time <= TimeSpan.Zero || states <= 0 || results <= 0 || ordered <= 0) return;
            var slot = NextRunnable();
            if (slot < 0) return;
            _nextGenerator = (slot + 1) % 6;
            var auxiliaryActive = _patterns is { IsComplete: false } || _heuristics is { IsExhausted: false } ||
                _twoPiece is { IsComplete: false } || _prefixKernel is { IsExhausted: false } || _beamStack is { IsExhausted: false };
            var maximumTime = TimeSpan.FromMilliseconds(slot switch { 0 => 20, 3 => 8, _ => 5 });
            var quantum = slot == 0 && !auxiliaryActive
                ? new SearchSliceBudget(time, states, (int)results, ordered)
                : new SearchSliceBudget(time < maximumTime ? time : maximumTime,
                    Math.Min(slot == 0 ? 512 : 64, states), (int)Math.Min(slot == 0 ? 8 : 4, results),
                    Math.Min(slot == 0 ? 8 : 2, ordered));
            var beforeStates = TotalStates;
            var beforeResults = TotalStructuralResults;
            var beforeOrdered = TotalOrderedVerifications;
            var beforePaths = _evaluated.Count;
            var started = Stopwatch.GetTimestamp();
            var kind = slot switch { 1 => CandidateGeneratorKind.PatternDatabase,
                2 => CandidateGeneratorKind.HeuristicPortfolio, 3 => CandidateGeneratorKind.TwoPieceExact,
                4 => CandidateGeneratorKind.OrderedPrefixKernel,
                5 => CandidateGeneratorKind.BeamStack,
                _ => CandidateGeneratorKind.GoalDirectedDfs };
            try
            {
                switch (slot)
                {
                    case 0: _work!.Advance(quantum, CandidatePool, _evaluated, token); break;
                    case 1: _patterns!.Advance(quantum, CandidatePool, _evaluated, VerifiedPlans.Add, token); break;
                    case 2: _heuristics!.Advance(quantum, CandidatePool, _evaluated, VerifiedPlans.Add, token); break;
                    case 3: _twoPiece!.Advance(quantum, path =>
                    {
                        if (!MeetsMinimumLineClearCount(path)) return;
                        CandidatePool.Add(path);
                        if (_evaluated.Add(path.GameplayPathKey)) VerifiedPlans.Add(path);
                    }, token); break;
                    case 4: _prefixKernel!.Advance(quantum, CandidatePool, _evaluated, VerifiedPlans.Add, token); break;
                    case 5: _beamStack!.Advance(quantum, CandidatePool, _evaluated, VerifiedPlans.Add, token); break;
                }
            }
            finally
            {
                if (!_generatorSchedule.TryGetValue(kind, out var counter)) _generatorSchedule.Add(kind, counter = new());
                counter.Quanta++;
                counter.Elapsed += Stopwatch.GetElapsedTime(started);
                counter.States += TotalStates - beforeStates;
                counter.Results += TotalStructuralResults - beforeResults;
                counter.Ordered += TotalOrderedVerifications - beforeOrdered;
                counter.NewPaths += _evaluated.Count - beforePaths;
            }
            CheckCeilings();
            if (slot == 0 && !auxiliaryActive) return;
            noProgress = beforeStates == TotalStates && beforeResults == TotalStructuralResults &&
                beforeOrdered == TotalOrderedVerifications ? noProgress + 1 : 0;
            if (noProgress >= 6) return;
        }
    }

    private int NextRunnable()
    {
        for (var offset = 0; offset < 6; offset++)
        {
            var slot = (_nextGenerator + offset) % 6;
            if (slot switch { 0 => _work is { IsComplete: false }, 1 => _patterns is { IsComplete: false },
                2 => _heuristics is { IsExhausted: false }, 3 => _twoPiece is { IsComplete: false },
                4 => _prefixKernel is { IsExhausted: false }, _ => _beamStack is { IsExhausted: false } }) return slot;
        }
        return -1;
    }

    private sealed class GeneratorCounters
    { public long Quanta, States, Results, Ordered, NewPaths; public TimeSpan Elapsed; }
}
