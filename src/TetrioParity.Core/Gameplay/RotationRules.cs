using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Gameplay;

/// <summary>A directed rotation between two SRS orientation states.</summary>
public readonly record struct RotationTransition(RotationState From, RotationState To)
{
    public int ClockwiseQuarterTurns => ((int)To - (int)From + 4) % 4;

    public bool IsHalfTurn => ClockwiseQuarterTurns == 2;
}

/// <summary>A kick translation in bottom-up board coordinates.</summary>
public readonly record struct KickOffset(int X, int Y)
{
    public static KickOffset Zero { get; } = new(0, 0);

    public static implicit operator KickOffset((int X, int Y) value) => new(value.X, value.Y);
}

/// <summary>
/// One ordered rotation test. TETR.IO stores a zero-based ordinal that excludes
/// the direct test; both ordinals are retained to prevent the historical
/// fifth-test/off-by-one ambiguity.
/// </summary>
public readonly record struct RotationKickAttempt
{
    public RotationKickAttempt(
        KickOffset offset,
        int overallAttemptIndex,
        int? directExcludedIndex)
    {
        if (overallAttemptIndex < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(overallAttemptIndex));
        }

        if (overallAttemptIndex == 0)
        {
            if (directExcludedIndex is not null || offset != KickOffset.Zero)
            {
                throw new ArgumentException("The direct attempt must be index 0 with zero offset.");
            }
        }
        else if (directExcludedIndex != overallAttemptIndex - 1)
        {
            throw new ArgumentException(
                "A non-direct attempt's direct-excluded index must equal overall index minus one.");
        }

        Offset = offset;
        OverallAttemptIndex = overallAttemptIndex;
        DirectExcludedIndex = directExcludedIndex;
    }

    public RotationKickAttempt(
        int overallAttemptIndex,
        int? directExcludedIndex,
        KickOffset offset)
        : this(offset, overallAttemptIndex, directExcludedIndex)
    {
    }

    public KickOffset Offset { get; }

    public int OverallAttemptIndex { get; }

    public int? DirectExcludedIndex { get; }

    public int KickIndex => OverallAttemptIndex;

    public bool IsDirect => OverallAttemptIndex == 0;
}

/// <summary>Movement-profile-qualified proof of the successful final rotation test.</summary>
public sealed record RotationKickEvidence(
    string MovementProfileId,
    RotationTransition Transition,
    RotationKickAttempt Attempt)
{
    public RotationState From => Transition.From;

    public RotationState To => Transition.To;

    public KickOffset Offset => Attempt.Offset;

    public int OverallAttemptIndex => Attempt.OverallAttemptIndex;

    public int? DirectExcludedIndex => Attempt.DirectExcludedIndex;
}

public interface IRotationKickProvider
{
    string ProfileId { get; }

    IReadOnlyList<RotationKickAttempt> GetKickAttempts(
        CellKind piece,
        RotationState from,
        RotationState to);
}

public enum SrsKickVariant : byte
{
    Srs,
    SrsPlus,
}

/// <summary>
/// Ordered SRS/SRS+ tests used by TETR.IO. Returned lists include the direct
/// test at index 0; source kick ordinals in <see cref="RotationKickAttempt"/>
/// deliberately exclude it.
/// </summary>
public sealed class SrsKickProvider : IRotationKickProvider
{
    public const string TetrioSrsProfileId = "tetrio:SRS";
    public const string TetrioSrsPlusProfileId = "tetrio:SRS+";

    private static readonly IReadOnlyList<RotationKickAttempt> DirectOnly =
        new ReadOnlyCollection<RotationKickAttempt>(
            [new RotationKickAttempt(KickOffset.Zero, 0, null)]);

    private static readonly IReadOnlyDictionary<RotationTransition, KickOffset[]> Jlstz =
        new Dictionary<RotationTransition, KickOffset[]>
        {
            [new(RotationState.Spawn, RotationState.Right)] = [(-1, 0), (-1, 1), (0, -2), (-1, -2)],
            [new(RotationState.Right, RotationState.Spawn)] = [(1, 0), (1, -1), (0, 2), (1, 2)],
            [new(RotationState.Right, RotationState.Reverse)] = [(1, 0), (1, -1), (0, 2), (1, 2)],
            [new(RotationState.Reverse, RotationState.Right)] = [(-1, 0), (-1, 1), (0, -2), (-1, -2)],
            [new(RotationState.Reverse, RotationState.Left)] = [(1, 0), (1, 1), (0, -2), (1, -2)],
            [new(RotationState.Left, RotationState.Reverse)] = [(-1, 0), (-1, -1), (0, 2), (-1, 2)],
            [new(RotationState.Left, RotationState.Spawn)] = [(-1, 0), (-1, -1), (0, 2), (-1, 2)],
            [new(RotationState.Spawn, RotationState.Left)] = [(1, 0), (1, 1), (0, -2), (1, -2)],
            [new(RotationState.Spawn, RotationState.Reverse)] = [(0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)],
            [new(RotationState.Right, RotationState.Left)] = [(1, 0), (1, 2), (1, 1), (0, 2), (0, 1)],
            [new(RotationState.Reverse, RotationState.Spawn)] = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)],
            [new(RotationState.Left, RotationState.Right)] = [(-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)],
        };

    private static readonly IReadOnlyDictionary<RotationTransition, KickOffset[]> StandardI =
        new Dictionary<RotationTransition, KickOffset[]>
        {
            [new(RotationState.Spawn, RotationState.Right)] = [(-2, 0), (1, 0), (-2, -1), (1, 2)],
            [new(RotationState.Right, RotationState.Spawn)] = [(2, 0), (-1, 0), (2, 1), (-1, -2)],
            [new(RotationState.Right, RotationState.Reverse)] = [(-1, 0), (2, 0), (-1, 2), (2, -1)],
            [new(RotationState.Reverse, RotationState.Right)] = [(1, 0), (-2, 0), (1, -2), (-2, 1)],
            [new(RotationState.Reverse, RotationState.Left)] = [(2, 0), (-1, 0), (2, 1), (-1, -2)],
            [new(RotationState.Left, RotationState.Reverse)] = [(-2, 0), (1, 0), (-2, -1), (1, 2)],
            [new(RotationState.Left, RotationState.Spawn)] = [(1, 0), (-2, 0), (1, -2), (-2, 1)],
            [new(RotationState.Spawn, RotationState.Left)] = [(-1, 0), (2, 0), (-1, -2), (2, 1)],
        };

    private static readonly IReadOnlyDictionary<RotationTransition, KickOffset[]> SrsPlusI =
        new Dictionary<RotationTransition, KickOffset[]>
        {
            [new(RotationState.Spawn, RotationState.Right)] = [(1, 0), (-2, 0), (-2, -1), (1, 2)],
            [new(RotationState.Right, RotationState.Spawn)] = [(-1, 0), (2, 0), (-1, -2), (2, 1)],
            [new(RotationState.Right, RotationState.Reverse)] = [(-1, 0), (2, 0), (-1, 2), (2, -1)],
            [new(RotationState.Reverse, RotationState.Right)] = [(-2, 0), (1, 0), (-2, 1), (1, -2)],
            [new(RotationState.Reverse, RotationState.Left)] = [(2, 0), (-1, 0), (2, 1), (-1, -2)],
            [new(RotationState.Left, RotationState.Reverse)] = [(1, 0), (-2, 0), (1, 2), (-2, -1)],
            [new(RotationState.Left, RotationState.Spawn)] = [(1, 0), (-2, 0), (1, -2), (-2, 1)],
            [new(RotationState.Spawn, RotationState.Left)] = [(-1, 0), (2, 0), (2, -1), (-1, 2)],
            [new(RotationState.Spawn, RotationState.Reverse)] = [(0, 1)],
            [new(RotationState.Right, RotationState.Left)] = [(1, 0)],
            [new(RotationState.Reverse, RotationState.Spawn)] = [(0, -1)],
            [new(RotationState.Left, RotationState.Right)] = [(-1, 0)],
        };

    public SrsKickProvider(SrsKickVariant variant = SrsKickVariant.SrsPlus)
    {
        Variant = variant;
    }

    public SrsKickVariant Variant { get; }

    public string ProfileId => Variant == SrsKickVariant.SrsPlus
        ? TetrioSrsPlusProfileId
        : TetrioSrsProfileId;

    public IReadOnlyList<RotationKickAttempt> GetKickAttempts(
        CellKind piece,
        RotationState from,
        RotationState to)
    {
        if (!TetrominoGeometry.IsTetromino(piece))
        {
            throw new ArgumentOutOfRangeException(nameof(piece), piece, "Expected a tetromino kind.");
        }

        if (piece == CellKind.O || from == to)
        {
            return DirectOnly;
        }

        var transition = new RotationTransition(from, to);
        var table = piece switch
        {
            CellKind.I when Variant == SrsKickVariant.SrsPlus => SrsPlusI,
            CellKind.I => StandardI,
            _ => Jlstz,
        };

        return table.TryGetValue(transition, out var offsets)
            ? BuildAttempts(offsets)
            : DirectOnly;
    }

    public IReadOnlyList<KickOffset> GetKicks(
        CellKind piece,
        RotationState from,
        RotationState to) =>
        GetKickAttempts(piece, from, to).Select(attempt => attempt.Offset).ToArray();

    public bool TryGetAttempt(
        CellKind piece,
        RotationState from,
        RotationState to,
        int overallAttemptIndex,
        out RotationKickAttempt attempt)
    {
        var attempts = GetKickAttempts(piece, from, to);
        if ((uint)overallAttemptIndex < (uint)attempts.Count)
        {
            attempt = attempts[overallAttemptIndex];
            return true;
        }

        attempt = default;
        return false;
    }

    private static IReadOnlyList<RotationKickAttempt> BuildAttempts(KickOffset[] offsets)
    {
        var result = new RotationKickAttempt[offsets.Length + 1];
        result[0] = new RotationKickAttempt(KickOffset.Zero, 0, null);
        for (var index = 0; index < offsets.Length; index++)
        {
            result[index + 1] = new RotationKickAttempt(offsets[index], index + 1, index);
        }

        return new ReadOnlyCollection<RotationKickAttempt>(result);
    }
}

/// <summary>Selected movement semantics for search and recognition.</summary>
public sealed record MovementRuleProfile
{
    public MovementRuleProfile(
        string id,
        IRotationKickProvider kickProvider,
        bool allow180 = true,
        bool supportsTetrioSpinRecognition = false)
    {
        if (string.IsNullOrWhiteSpace(id))
        {
            throw new ArgumentException("A movement profile id is required.", nameof(id));
        }

        Id = id;
        KickProvider = kickProvider ?? throw new ArgumentNullException(nameof(kickProvider));
        Allow180 = allow180;
        SupportsTetrioSpinRecognition = supportsTetrioSpinRecognition;
    }

    public string Id { get; }

    public IRotationKickProvider KickProvider { get; }

    public bool Allow180 { get; }

    /// <summary>
    /// Gets whether this provider explicitly opts into TETR.IO spin
    /// recognition. Generic movement profiles remain usable without being
    /// silently interpreted as TETR.IO.
    /// </summary>
    public bool SupportsTetrioSpinRecognition { get; }

    /// <summary>
    /// Gets whether recognition can make TETR.IO-specific claims from this
    /// explicitly opted-in kick table. Built-in SRS providers also require a
    /// valid variant; generic providers are never silently treated as TETR.IO.
    /// </summary>
    public bool IsSupportedTetrioRecognitionProfile =>
        SupportsTetrioSpinRecognition &&
        string.Equals(Id, KickProvider.ProfileId, StringComparison.Ordinal) &&
        (KickProvider is not SrsKickProvider provider ||
         Enum.IsDefined(provider.Variant));

    public static MovementRuleProfile TetrioSrs { get; } = new(
        SrsKickProvider.TetrioSrsProfileId,
        new SrsKickProvider(SrsKickVariant.Srs),
        allow180: true,
        supportsTetrioSpinRecognition: true);

    public static MovementRuleProfile TetrioSrsPlus { get; } = new(
        SrsKickProvider.TetrioSrsPlusProfileId,
        new SrsKickProvider(SrsKickVariant.SrsPlus),
        allow180: true,
        supportsTetrioSpinRecognition: true);
}
