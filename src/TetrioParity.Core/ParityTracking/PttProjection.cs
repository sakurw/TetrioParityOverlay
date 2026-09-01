namespace TetrioParity.Core.ParityTracking;

/// <summary>Identifies the two parity-transition groups.</summary>
public enum PttGroup
{
    /// <summary>Contains projected states q=0 and q=1.</summary>
    GroupA,

    /// <summary>Contains projected states q=2 and q=3.</summary>
    GroupB,
}

/// <summary>
/// Stores the four-state projection q together with its group and phase.
/// </summary>
public readonly record struct ProjectedParity
{
    /// <summary>Creates a projected state from a canonical residue in 0..3.</summary>
    /// <param name="q">Canonical q residue.</param>
    public ProjectedParity(int q)
    {
        if ((uint)q > 3u)
        {
            throw new ArgumentOutOfRangeException(
                nameof(q),
                q,
                "Projected q must be a residue in 0..3.");
        }

        Q = q;
    }

    /// <summary>Gets q=(p_even+p_odd) mod 4.</summary>
    public int Q { get; }

    /// <summary>Gets GroupA for q=0/1 and GroupB for q=2/3.</summary>
    public PttGroup Group => Q < 2 ? PttGroup.GroupA : PttGroup.GroupB;

    /// <summary>Gets the phase within the group, equal to q modulo two.</summary>
    public int Phase => Q & 1;

    /// <summary>Gets the compact A0/A1/B0/B1 state name.</summary>
    public string StateName => $"{(Group == PttGroup.GroupA ? 'A' : 'B')}{Phase}";
}

/// <summary>
/// Represents the signed affine action q' = Sign*q + Offset (mod 4).
/// </summary>
public readonly record struct ProjectedTransform
{
    private readonly bool _isNegative;

    /// <summary>Creates a validated signed affine transform.</summary>
    /// <param name="sign">Either +1 or -1.</param>
    /// <param name="offset">Canonical offset residue in 0..3.</param>
    public ProjectedTransform(int sign, int offset)
    {
        if (sign is not (1 or -1))
        {
            throw new ArgumentOutOfRangeException(
                nameof(sign),
                sign,
                "Projected sign must be +1 or -1.");
        }

        if ((uint)offset > 3u)
        {
            throw new ArgumentOutOfRangeException(
                nameof(offset),
                offset,
                "Projected offset must be a residue in 0..3.");
        }

        _isNegative = sign < 0;
        Offset = offset;
    }

    /// <summary>Gets +1 for no row flip or -1 for a row flip.</summary>
    public int Sign => _isNegative ? -1 : 1;

    /// <summary>Gets sigma=(z_even+z_odd) mod 4.</summary>
    public int Offset { get; }
}

/// <summary>
/// Names the four projected transform classes that are valid only when the
/// selected pre/post frame yields a row flip.
/// </summary>
public enum TstOddFrameClass
{
    /// <summary>P: q'=1-q; always preserves the PTT group.</summary>
    P,

    /// <summary>X: q'=3-q; always exchanges the PTT group.</summary>
    X,

    /// <summary>E: q'=-q; preserves the group on even q.</summary>
    E,

    /// <summary>O: q'=2-q; preserves the group on odd q.</summary>
    O,
}

/// <summary>
/// Projects raw parity states and PT transforms onto the four q states and the
/// eight signed affine transforms acting on them.
/// </summary>
public static class PttProjection
{
    /// <summary>Projects a raw vector to q, group and phase.</summary>
    public static ProjectedParity Project(PtVector state)
    {
        var q = PtAlgebra.Modulo4(
            PtAlgebra.Modulo4(state.Even) +
            PtAlgebra.Modulo4(state.Odd));
        return new ProjectedParity(q);
    }

    /// <summary>
    /// Projects a PT transform to q'=Sign*q+Offset (mod 4). SideSwap vanishes
    /// under this projection because it does not change the component sum.
    /// </summary>
    public static ProjectedTransform Project(PtTransform transform)
    {
        var reduced = PtAlgebra.ReduceModulo4(transform);
        var sign = reduced.LinearPart.HasFlag(V4Element.RowFlip) ? -1 : 1;
        var offset = PtAlgebra.Modulo4(
            reduced.Translation.Even + reduced.Translation.Odd);
        return new ProjectedTransform(sign, offset);
    }

    /// <summary>Applies a projected transform to a projected state.</summary>
    public static ProjectedParity Apply(
        ProjectedTransform transform,
        ProjectedParity state)
    {
        Validate(transform);
        return new ProjectedParity(PtAlgebra.Modulo4(
            (transform.Sign * state.Q) + transform.Offset));
    }

    /// <summary>
    /// Composes projected transforms as <c>after(before(q))</c>.
    /// </summary>
    public static ProjectedTransform Compose(
        ProjectedTransform after,
        ProjectedTransform before)
    {
        Validate(after);
        Validate(before);
        return new ProjectedTransform(
            after.Sign * before.Sign,
            PtAlgebra.Modulo4(
                after.Offset + (after.Sign * before.Offset)));
    }

    /// <summary>Returns the inverse signed affine transform.</summary>
    public static ProjectedTransform Inverse(ProjectedTransform transform)
    {
        Validate(transform);
        return new ProjectedTransform(
            transform.Sign,
            PtAlgebra.Modulo4(-transform.Sign * transform.Offset));
    }

    /// <summary>
    /// Converts a row-flipped projected transform to its P/X/E/O class.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// Thrown when <paramref name="transform"/> has Sign=+1.
    /// </exception>
    public static TstOddFrameClass ToTstOddFrameClass(
        ProjectedTransform transform)
    {
        if (!TryToTstOddFrameClass(transform, out var result))
        {
            throw new InvalidOperationException(
                "P/X/E/O aliases require a projected transform with Sign=-1.");
        }

        return result;
    }

    /// <summary>
    /// Tries to convert a projected transform to P/X/E/O. Sign=+1 returns
    /// <see langword="false"/> because those aliases do not apply.
    /// </summary>
    public static bool TryToTstOddFrameClass(
        ProjectedTransform transform,
        out TstOddFrameClass result)
    {
        Validate(transform);
        if (transform.Sign != -1)
        {
            result = default;
            return false;
        }

        result = transform.Offset switch
        {
            1 => TstOddFrameClass.P,
            3 => TstOddFrameClass.X,
            0 => TstOddFrameClass.E,
            2 => TstOddFrameClass.O,
            _ => throw new InvalidOperationException(
                "A validated projected offset must be in 0..3."),
        };
        return true;
    }

    /// <summary>Creates the signed affine transform for a P/X/E/O class.</summary>
    public static ProjectedTransform FromTstOddFrameClass(
        TstOddFrameClass value) => value switch
        {
            TstOddFrameClass.P => new ProjectedTransform(-1, 1),
            TstOddFrameClass.X => new ProjectedTransform(-1, 3),
            TstOddFrameClass.E => new ProjectedTransform(-1, 0),
            TstOddFrameClass.O => new ProjectedTransform(-1, 2),
            _ => throw new ArgumentOutOfRangeException(
                nameof(value),
                value,
                "Unknown P/X/E/O class."),
        };

    private static void Validate(ProjectedTransform transform)
    {
        if (transform.Sign is not (1 or -1) ||
            (uint)transform.Offset > 3u)
        {
            throw new ArgumentOutOfRangeException(
                nameof(transform),
                transform,
                "Projected transforms require Sign=+1/-1 and Offset=0..3.");
        }
    }
}
