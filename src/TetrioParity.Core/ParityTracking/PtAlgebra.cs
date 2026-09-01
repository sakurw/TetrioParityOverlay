namespace TetrioParity.Core.ParityTracking;

/// <summary>
/// Implements the parity-tracking group action, composition and inverse.
/// Raw methods operate on signed integers. Methods whose names contain
/// <c>Modulo4</c> are the only operations that reduce values to residues.
/// </summary>
public static class PtAlgebra
{
    private const V4Element DefinedLinearBits =
        V4Element.RowFlip | V4Element.SideSwap;

    /// <summary>Gets the identity transform.</summary>
    public static PtTransform Identity { get; } = new(
        PtVector.Zero,
        V4Element.Identity);

    /// <summary>
    /// Applies <paramref name="transform"/> to <paramref name="state"/> as
    /// <c>z + (-1)^rowFlip * SwapIfNeeded(state)</c>.
    /// </summary>
    public static PtVector Apply(PtTransform transform, PtVector state)
    {
        ValidateLinearPart(transform.LinearPart, nameof(transform));
        return Add(
            transform.Translation,
            ApplyLinear(transform.LinearPart, state));
    }

    /// <summary>
    /// Composes two transforms in application order. The returned transform is
    /// <paramref name="after"/> after <paramref name="before"/>, or
    /// <c>after(before(state))</c>.
    /// </summary>
    public static PtTransform Compose(
        PtTransform after,
        PtTransform before)
    {
        ValidateLinearPart(after.LinearPart, nameof(after));
        ValidateLinearPart(before.LinearPart, nameof(before));

        var translatedBefore = ApplyLinear(
            after.LinearPart,
            before.Translation);
        var linearPart = (V4Element)(
            (int)after.LinearPart ^ (int)before.LinearPart);
        return new PtTransform(
            Add(after.Translation, translatedBefore),
            linearPart);
    }

    /// <summary>Returns the raw integer inverse of a transform.</summary>
    public static PtTransform Inverse(PtTransform transform)
    {
        ValidateLinearPart(transform.LinearPart, nameof(transform));
        var inverseTranslation = Negate(
            ApplyLinear(transform.LinearPart, transform.Translation));
        return new PtTransform(inverseTranslation, transform.LinearPart);
    }

    /// <summary>Reduces both vector components to residues in <c>0..3</c>.</summary>
    public static PtVector ReduceModulo4(PtVector vector) => new(
        Modulo4(vector.Even),
        Modulo4(vector.Odd));

    /// <summary>
    /// Reduces only the translation of a transform to residues in <c>0..3</c>.
    /// The V4 component is preserved.
    /// </summary>
    public static PtTransform ReduceModulo4(PtTransform transform)
    {
        ValidateLinearPart(transform.LinearPart, nameof(transform));
        return transform with
        {
            Translation = ReduceModulo4(transform.Translation),
        };
    }

    /// <summary>
    /// Applies a transform in PT4 and returns a vector whose components are in
    /// <c>0..3</c>.
    /// </summary>
    public static PtVector ApplyModulo4(
        PtTransform transform,
        PtVector state)
    {
        var reducedTransform = ReduceModulo4(transform);
        var reducedState = ReduceModulo4(state);
        return ReduceModulo4(Apply(reducedTransform, reducedState));
    }

    /// <summary>
    /// Composes two transforms in PT4 as <c>after(before(state))</c> and reduces
    /// the resulting translation to <c>0..3</c>.
    /// </summary>
    public static PtTransform ComposeModulo4(
        PtTransform after,
        PtTransform before) =>
        ReduceModulo4(Compose(
            ReduceModulo4(after),
            ReduceModulo4(before)));

    /// <summary>Returns the inverse of a PT4 transform.</summary>
    public static PtTransform InverseModulo4(PtTransform transform) =>
        ReduceModulo4(Inverse(ReduceModulo4(transform)));

    /// <summary>Returns the canonical modulo-four residue in <c>0..3</c>.</summary>
    public static int Modulo4(int value)
    {
        var residue = value % 4;
        return residue < 0 ? residue + 4 : residue;
    }

    private static PtVector ApplyLinear(
        V4Element linearPart,
        PtVector vector)
    {
        var result = linearPart.HasFlag(V4Element.SideSwap)
            ? new PtVector(vector.Odd, vector.Even)
            : vector;
        return linearPart.HasFlag(V4Element.RowFlip)
            ? Negate(result)
            : result;
    }

    private static PtVector Add(PtVector left, PtVector right) => new(
        checked(left.Even + right.Even),
        checked(left.Odd + right.Odd));

    private static PtVector Negate(PtVector value) => new(
        checked(-value.Even),
        checked(-value.Odd));

    private static void ValidateLinearPart(
        V4Element linearPart,
        string parameterName)
    {
        if ((linearPart & ~DefinedLinearBits) != 0)
        {
            throw new ArgumentOutOfRangeException(
                parameterName,
                linearPart,
                "Only RowFlip and SideSwap are valid V4 flags.");
        }
    }
}
