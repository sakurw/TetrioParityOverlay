using TetrioParity.Core.Domain;

namespace TetrioParity.Tracking;

public readonly record struct RotationTransition(RotationState From, RotationState To);

public readonly record struct KickOffset(int X, int Y)
{
    public static implicit operator KickOffset((int X, int Y) value) => new(value.X, value.Y);
}

public interface IRotationKickProvider
{
    IReadOnlyList<KickOffset> GetKicks(
        CellKind piece,
        RotationState from,
        RotationState to);
}

/// <summary>
/// Guideline SRS for quarter turns. Half turns are deliberately configurable:
/// TETR.IO rooms can select different kicksets, so silently assuming one table
/// would be less reliable than selecting the observed room profile explicitly.
/// </summary>
public sealed class SrsKickProvider : IRotationKickProvider
{
    private static readonly KickOffset[] Identity = [(0, 0)];

    private static readonly IReadOnlyDictionary<RotationTransition, KickOffset[]> Jlstz =
        new Dictionary<RotationTransition, KickOffset[]>
        {
            [new(RotationState.Spawn, RotationState.Right)] = [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
            [new(RotationState.Right, RotationState.Spawn)] = [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
            [new(RotationState.Right, RotationState.Reverse)] = [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
            [new(RotationState.Reverse, RotationState.Right)] = [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
            [new(RotationState.Reverse, RotationState.Left)] = [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
            [new(RotationState.Left, RotationState.Reverse)] = [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
            [new(RotationState.Left, RotationState.Spawn)] = [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
            [new(RotationState.Spawn, RotationState.Left)] = [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
        };

    private static readonly IReadOnlyDictionary<RotationTransition, KickOffset[]> I =
        new Dictionary<RotationTransition, KickOffset[]>
        {
            [new(RotationState.Spawn, RotationState.Right)] = [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],
            [new(RotationState.Right, RotationState.Spawn)] = [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],
            [new(RotationState.Right, RotationState.Reverse)] = [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],
            [new(RotationState.Reverse, RotationState.Right)] = [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],
            [new(RotationState.Reverse, RotationState.Left)] = [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],
            [new(RotationState.Left, RotationState.Reverse)] = [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],
            [new(RotationState.Left, RotationState.Spawn)] = [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],
            [new(RotationState.Spawn, RotationState.Left)] = [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],
        };

    private readonly IReadOnlyDictionary<RotationTransition, IReadOnlyList<KickOffset>> _halfTurns;

    public SrsKickProvider(
        IReadOnlyDictionary<RotationTransition, IReadOnlyList<KickOffset>>? halfTurns = null)
    {
        _halfTurns = halfTurns ?? new Dictionary<RotationTransition, IReadOnlyList<KickOffset>>();
    }

    public IReadOnlyList<KickOffset> GetKicks(
        CellKind piece,
        RotationState from,
        RotationState to)
    {
        if (piece == CellKind.O || from == to)
        {
            return Identity;
        }

        var transition = new RotationTransition(from, to);
        if (((int)to - (int)from + 4) % 4 == 2)
        {
            return _halfTurns.TryGetValue(transition, out var configured)
                ? configured
                : Identity;
        }

        var table = piece == CellKind.I ? I : Jlstz;
        return table.TryGetValue(transition, out var kicks) ? kicks : Identity;
    }
}
