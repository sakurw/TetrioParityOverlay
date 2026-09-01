namespace TetrioParity.Vision;

/// <summary>The seven tetrominoes in the order used by the TETR.IO connected skin atlas.</summary>
public enum TetrominoKind : byte
{
    Unknown = 0,
    Z = 1,
    L = 2,
    O = 3,
    S = 4,
    I = 5,
    J = 6,
    T = 7,
}

public static class TetrominoKindExtensions
{
    private static readonly TetrominoKind[] PlayableKinds =
        [TetrominoKind.Z, TetrominoKind.L, TetrominoKind.O, TetrominoKind.S,
         TetrominoKind.I, TetrominoKind.J, TetrominoKind.T];

    public static ReadOnlySpan<TetrominoKind> All => PlayableKinds;

    public static bool IsPlayable(this TetrominoKind kind) =>
        kind is >= TetrominoKind.Z and <= TetrominoKind.T;

    internal static int ToProfileIndex(this TetrominoKind kind) => kind switch
    {
        TetrominoKind.Z => 0,
        TetrominoKind.L => 1,
        TetrominoKind.O => 2,
        TetrominoKind.S => 3,
        TetrominoKind.I => 4,
        TetrominoKind.J => 5,
        TetrominoKind.T => 6,
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "A playable tetromino is required."),
    };

    internal static byte ToMask(this TetrominoKind kind) =>
        checked((byte)(1 << kind.ToProfileIndex()));
}
