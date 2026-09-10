using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

public sealed record CandidatePoolOptions(
    int DisplayCount = 5,
    int InternalCapacity = 64,
    int PerClearClassCapacity = 16,
    int PerFirstMoveTerminalCapacity = 6)
{
    public CandidatePoolOptions Validate()
    {
        if (DisplayCount != 5 || InternalCapacity < DisplayCount ||
            PerClearClassCapacity <= 0 || PerFirstMoveTerminalCapacity <= 0)
            throw new ArgumentOutOfRangeException(nameof(InternalCapacity), "Invalid candidate retention limits.");
        return this;
    }
}

public sealed record CandidatePoolEntry(
    RankedTerminalPath Path,
    IReadOnlyList<CandidateProvenance> Provenances);

public readonly record struct CandidatePoolChange(
    bool NewPath, bool NewFirstMove, bool BestImproved, bool Retained, int Evictions);

/// <summary>
/// Bounded, provenance-free gameplay deduplication. Reservations affect retention only:
/// the current best five first moves are protected before any diversity reservation.
/// Candidate counts alone never supply a coverage certificate or stop condition.
/// </summary>
public sealed class CandidatePool
{
    private readonly Dictionary<string, CandidatePoolEntry> _entries = new(StringComparer.Ordinal);
    private IReadOnlyList<RankedTerminalPath> _paths = Array.Empty<RankedTerminalPath>();

    public CandidatePool(CandidatePoolOptions? options = null) =>
        Options = (options ?? new CandidatePoolOptions()).Validate();

    public CandidatePoolOptions Options { get; }
    public IReadOnlyList<RankedTerminalPath> Paths => _paths;
    public IReadOnlyCollection<CandidatePoolEntry> Entries => _entries.Values;
    public int Count => _entries.Count;
    public long Version { get; private set; }
    public long EvictedPaths { get; private set; }
    public FirstMoveAggregationResult Aggregate() => new FirstMoveAggregator().Aggregate(_paths);
    public IReadOnlyList<RankedFirstMove> TopCandidates => Aggregate().TakeTop(Options.DisplayCount);

    public CandidateRetentionMetrics GetMetrics()
    {
        var distinct = _paths.Select(path => path.FirstMove).Distinct().Count();
        return new(Count, Options.InternalCapacity, Math.Min(Options.DisplayCount, distinct), distinct,
            _paths.Count(path => path.Construction.ActualClearCount == 3),
            _paths.Count(path => path.Construction.ActualClearCount == 2),
            _paths.Count(path => path.Construction.ActualClearCount == 1 && path.Construction.BestClassification == TSpinClassification.Full),
            _paths.Count(path => path.Construction.ActualClearCount == 1 && path.Construction.BestClassification == TSpinClassification.Mini),
            _paths.Count(path => path.Rank.IsQualityConfirmed),
            _paths.Count(path => path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine), EvictedPaths)
        {
            GeneratorSources = _entries.Values.SelectMany(entry => entry.Provenances
                .Select(source => source.GeneratorKind).Distinct()).GroupBy(kind => kind).OrderBy(group => group.Key)
                .Select(group => new CandidateGeneratorPathCount(group.Key, group.Count())).ToArray(),
        };
    }

    /// <summary>Add discovery evidence to a retained exact path without changing multiplicity or rank.</summary>
    public bool AddProvenance(string gameplayPathKey, CandidateProvenance provenance)
    {
        ArgumentNullException.ThrowIfNull(provenance);
        if (!_entries.TryGetValue(gameplayPathKey, out var entry) || entry.Provenances.Contains(provenance)) return false;
        _entries[gameplayPathKey] = entry with { Provenances = Array.AsReadOnly(entry.Provenances.Append(provenance).ToArray()) };
        Version++;
        return true;
    }

    public CandidatePoolChange Add(RankedTerminalPath path)
    {
        ArgumentNullException.ThrowIfNull(path);
        if (path.VerificationStatus != CandidateVerificationStatus.FullyVerified)
            throw new ArgumentException("Only exactly verified paths may be published.", nameof(path));

        var previousBest = _paths.FirstOrDefault();
        if (_entries.TryGetValue(path.GameplayPathKey, out var duplicate))
        {
            if (!duplicate.Provenances.Contains(path.Provenance))
            {
                _entries[path.GameplayPathKey] = duplicate with
                {
                    Provenances = Array.AsReadOnly(duplicate.Provenances.Append(path.Provenance).ToArray()),
                };
                Version++;
            }
            return new(false, false, false, true, 0);
        }

        var newFirstMove = !_paths.Any(item => item.FirstMove == path.FirstMove);
        _entries.Add(path.GameplayPathKey, new CandidatePoolEntry(path,
            Array.AsReadOnly(new[] { path.Provenance })));
        var ranked = _entries.Values.OrderBy(entry => entry.Path, TerminalPathPresentationComparer.Instance).ToArray();
        var retained = new HashSet<string>(StringComparer.Ordinal);
        var perFirstMove = new Dictionary<FirstMoveKey, int>();

        void Keep(CandidatePoolEntry entry)
        {
            if (retained.Count >= Options.InternalCapacity || retained.Contains(entry.Path.GameplayPathKey)) return;
            var count = perFirstMove.GetValueOrDefault(entry.Path.FirstMove);
            if (count >= Options.PerFirstMoveTerminalCapacity) return;
            retained.Add(entry.Path.GameplayPathKey);
            perFirstMove[entry.Path.FirstMove] = count + 1;
        }

        // Retention must never let a lower-ranked reserve displace a displayed winner.
        foreach (var best in ranked.DistinctBy(entry => entry.Path.FirstMove).Take(Options.DisplayCount)) Keep(best);
        foreach (var clearCount in new[] { 3, 2, 1 })
        {
            var sameClear = ranked.Where(entry => entry.Path.Construction.ActualClearCount == clearCount).ToArray();
            var reserve = sameClear.DistinctBy(entry => entry.Path.FirstMove)
                .Concat(sameClear).DistinctBy(entry => entry.Path.GameplayPathKey)
                .Take(Options.PerClearClassCapacity);
            foreach (var entry in reserve) Keep(entry);
        }
        foreach (var generator in Enum.GetValues<CandidateGeneratorKind>())
        {
            var representative = ranked.FirstOrDefault(entry =>
                entry.Provenances.Any(source => source.GeneratorKind == generator));
            if (representative is not null) Keep(representative);
        }
        foreach (var entry in ranked.DistinctBy(entry => entry.Path.FirstMove)) Keep(entry);
        foreach (var entry in ranked) Keep(entry);

        var evicted = ranked.Where(entry => !retained.Contains(entry.Path.GameplayPathKey)).ToArray();
        foreach (var entry in evicted) _entries.Remove(entry.Path.GameplayPathKey);
        EvictedPaths += evicted.Length;
        var survived = retained.Contains(path.GameplayPathKey);
        if (survived)
        {
            _paths = Array.AsReadOnly(ranked.Where(entry => retained.Contains(entry.Path.GameplayPathKey))
                .Select(entry => entry.Path).ToArray());
            Version++;
        }
        var improved = survived && (previousBest is null ||
            LineClearFirstParityRankComparer.Instance.Compare(_paths[0].Rank, previousBest.Rank) < 0);
        return new(true, newFirstMove, improved, survived, evicted.Length);
    }
}
