using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Patterns;

namespace TetrioParity.Search.Goals;

/// <summary>
/// A potential final rotation, not a reachability proof. Reuses the pattern
/// witness/ Core edge representation and adds monotone empty/support demands.
/// </summary>
public sealed class FinalRotationAlternative
{
    internal FinalRotationAlternative(NormalizedRotationWitness witness, SearchBitboard before,
        SearchBitboard after, IEnumerable<SearchBitboard> earlierKickMustHit, SearchBitboard supportAny,
        bool floorSupport)
    {
        Witness = witness;
        RequiredEmptyBefore = before;
        RequiredEmptyAfter = after;
        EarlierKickMustHit = Array.AsReadOnly(earlierKickMustHit.ToArray());
        SupportAny = supportAny;
        HasFloorSupport = floorSupport;
    }

    public NormalizedRotationWitness Witness { get; }
    public ReachabilityPose PreRotationPose => new(Witness.FromRotation, Witness.FromOriginX, Witness.FromOriginY);
    public ReachabilityPose TerminalPose => new(Witness.ToRotation, Witness.ToOriginX, Witness.ToOriginY);
    public SearchBitboard RequiredEmptyBefore { get; }
    public SearchBitboard RequiredEmptyAfter { get; }
    /// <summary>Each earlier in-board kick test needs at least one occupied cell; wall-invalid tests are already satisfied.</summary>
    public IReadOnlyList<SearchBitboard> EarlierKickMustHit { get; }
    /// <summary>At least one external cell directly below the terminal must support it, unless it rests on the floor.</summary>
    public SearchBitboard SupportAny { get; }
    public bool HasFloorSupport { get; }

    internal bool CanSurvive(SearchBitboard occupied, bool finalBoard)
    {
        var empty = RequiredEmptyBefore | RequiredEmptyAfter;
        if (empty.Intersects(occupied)) return false;
        foreach (var blocking in EarlierKickMustHit)
        {
            if (blocking.Intersects(occupied)) continue;
            // A currently legal earlier kick may be blocked by future setup cells.
            // It is permanently legal only if every possible blocker must stay empty.
            if (finalBoard || (blocking & ~empty).OccupiedCount == 0) return false;
        }
        return !finalBoard || HasFloorSupport || SupportAny.Intersects(occupied);
    }
}

/// <summary>Complete finite predecessor/kick alternatives for one T pose and movement profile.</summary>
public sealed class FinalRotationAlternativeSet
{
    private FinalRotationAlternativeSet(IEnumerable<FinalRotationAlternative> alternatives)
    {
        Alternatives = Array.AsReadOnly(alternatives.ToArray());
        AllBits = (BigInteger.One << Alternatives.Count) - BigInteger.One;
        // Exact serialization of complete conditions, not a hash-only memo identity.
        Key = string.Join(";", Alternatives.Select(item =>
            $"{item.Witness.MovementProfileId.Length}:{item.Witness.MovementProfileId}:" +
            $"{(byte)item.Witness.FromRotation},{item.Witness.FromOriginX},{item.Witness.FromOriginY}," +
            $"{(byte)item.Witness.ToRotation},{item.Witness.ToOriginX},{item.Witness.ToOriginY}," +
            $"{(byte)item.Witness.EdgeKind},{item.Witness.OverallAttemptIndex},{item.Witness.DirectExcludedIndex}," +
            $"{item.Witness.KickOffsetX},{item.Witness.KickOffsetY}:" +
            string.Join("/", item.EarlierKickMustHit.Select(mask =>
                string.Join(",", mask.GetOccupiedCells().Select(cell => cell.Y * SearchBitboard.Width + cell.X).Order())))));
    }

    public IReadOnlyList<FinalRotationAlternative> Alternatives { get; }
    public BigInteger AllBits { get; }
    public string Key { get; }
    public long EstimatedMemoryBytes => 512L + Key.Length * 2L + Alternatives.Sum(item =>
        768L + item.EarlierKickMustHit.Count * 96L);

    public BigInteger SurvivingBits(SearchBitboard occupied, BigInteger previous, bool finalBoard = false)
    {
        var surviving = previous & AllBits;
        for (var index = 0; index < Alternatives.Count; index++)
        {
            var bit = BigInteger.One << index;
            if ((surviving & bit) != 0 && !Alternatives[index].CanSurvive(occupied, finalBoard)) surviving &= ~bit;
        }
        return surviving;
    }

    public static FinalRotationAlternativeSet Create(PlacementPoseEvidence terminal, MovementRuleProfile movement)
    {
        ArgumentNullException.ThrowIfNull(terminal);
        ArgumentNullException.ThrowIfNull(movement);
        if (terminal.Piece != CellKind.T) throw new ArgumentException("Final T rotation requires a T pose.", nameof(terminal));
        if (!movement.IsSupportedTetrioRecognitionProfile)
            throw new ArgumentException("Unsupported movement cannot declare a complete alternative set.", nameof(movement));
        if (!TryMask(terminal.Rotation, terminal.OriginX, terminal.OriginY, out var after))
            throw new ArgumentException("The terminal must stay inside the board.", nameof(terminal));
        var support = SearchBitboard.Empty;
        var floor = false;
        foreach (var cell in terminal.Cells)
        {
            floor |= cell.Y == 0;
            if (cell.Y > 0 && !after.IsOccupied(cell.X, cell.Y - 1)) support = support.WithCell(cell.X, cell.Y - 1);
        }
        var result = new List<FinalRotationAlternative>();
        foreach (var delta in movement.Allow180 ? new[] { 1, -1, 2 } : new[] { 1, -1 })
        {
            var from = (RotationState)(((int)terminal.Rotation - delta + 4) & 3);
            var kind = delta switch { 1 => ReachabilityEdgeKind.RotateClockwise,
                -1 => ReachabilityEdgeKind.RotateCounterClockwise, _ => ReachabilityEdgeKind.Rotate180 };
            var attempts = movement.KickProvider.GetKickAttempts(CellKind.T, from, terminal.Rotation).ToArray();
            for (var index = 0; index < attempts.Length; index++)
            {
                var attempt = attempts[index];
                var x = terminal.OriginX - attempt.Offset.X;
                var y = terminal.OriginY - attempt.Offset.Y;
                if (!TryMask(from, x, y, out var before)) continue;
                var earlier = new List<SearchBitboard>();
                for (var previous = 0; previous < index; previous++)
                    if (TryMask(terminal.Rotation, x + attempts[previous].Offset.X,
                        y + attempts[previous].Offset.Y, out var blocker)) earlier.Add(blocker);
                var edge = new RotationEndEdge(new(from, x, y),
                    new(terminal.Rotation, terminal.OriginX, terminal.OriginY), kind,
                    new RotationKickEvidence(movement.KickProvider.ProfileId,
                        new RotationTransition(from, terminal.Rotation), attempt));
                var alternative = new FinalRotationAlternative(NormalizedRotationWitness.FromRotationEndEdge(edge),
                    before, after, earlier, support, floor);
                // This test uses no present-board obstacle or guessed future support.
                if (alternative.CanSurvive(SearchBitboard.Empty, finalBoard: false)) result.Add(alternative);
            }
        }
        return new(result);
    }

    private static bool TryMask(RotationState rotation, int x, int y, out SearchBitboard mask)
    {
        mask = SearchBitboard.Empty;
        foreach (var cell in TetrominoGeometry.GetAbsoluteCells(CellKind.T, rotation, x, y))
        {
            if ((uint)cell.X >= SearchBitboard.Width || (uint)cell.Y >= SearchBitboard.Height) return false;
            mask = mask.WithCell(cell.X, cell.Y);
        }
        return true;
    }
}

/// <summary>Bounded geometry-only sharing; changing the movement instance invalidates the cache.</summary>
internal sealed class FinalRotationAlternativeCatalog
{
    private readonly Dictionary<TerminalPoseKey, FinalRotationAlternativeSet> _entries = [];
    private readonly Queue<TerminalPoseKey> _admission = [];
    private MovementRuleProfile? _profile;
    internal long EstimatedMemoryBytes => 512L + _entries.Values.Sum(item => item.EstimatedMemoryBytes);
    internal FinalRotationAlternativeSet Get(PlacementPoseEvidence pose, MovementRuleProfile movement)
    {
        if (!ReferenceEquals(_profile, movement)) { _entries.Clear(); _admission.Clear(); _profile = movement; }
        var key = TerminalPoseKey.From(pose);
        if (_entries.TryGetValue(key, out var existing)) return existing;
        var created = FinalRotationAlternativeSet.Create(pose, movement);
        if (_entries.Count == 256) _entries.Remove(_admission.Dequeue());
        _entries.Add(key, created);
        _admission.Enqueue(key);
        return created;
    }
}
