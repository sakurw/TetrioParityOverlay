using TetrioParity.Vision.Pixels;

namespace TetrioParity.Vision.Color;

/// <summary>
/// A perceptually approximately uniform OKLab color. Keeping the profile in
/// this space makes one threshold useful across red, yellow, green and blue skins.
/// </summary>
public readonly record struct OklabColor(float L, float A, float B)
{
    public float Chroma => MathF.Sqrt((A * A) + (B * B));

    public static OklabColor FromBgra(Bgra32 pixel)
    {
        var red = SrgbToLinear(pixel.R / 255f);
        var green = SrgbToLinear(pixel.G / 255f);
        var blue = SrgbToLinear(pixel.B / 255f);

        var l = (0.4122214708f * red) + (0.5363325363f * green) + (0.0514459929f * blue);
        var m = (0.2119034982f * red) + (0.6806995451f * green) + (0.1073969566f * blue);
        var s = (0.0883024619f * red) + (0.2817188376f * green) + (0.6299787005f * blue);

        var lRoot = MathF.Cbrt(l);
        var mRoot = MathF.Cbrt(m);
        var sRoot = MathF.Cbrt(s);

        return new OklabColor(
            (0.2104542553f * lRoot) + (0.7936177850f * mRoot) - (0.0040720468f * sRoot),
            (1.9779984951f * lRoot) - (2.4285922050f * mRoot) + (0.4505937099f * sRoot),
            (0.0259040371f * lRoot) + (0.7827717662f * mRoot) - (0.8086757660f * sRoot));
    }

    public float DistanceSquared(OklabColor other, float luminanceWeight = 0.45f)
    {
        var deltaL = (L - other.L) * luminanceWeight;
        var deltaA = A - other.A;
        var deltaB = B - other.B;
        return (deltaL * deltaL) + (deltaA * deltaA) + (deltaB * deltaB);
    }

    public float Distance(OklabColor other, float luminanceWeight = 0.45f) =>
        MathF.Sqrt(DistanceSquared(other, luminanceWeight));

    private static float SrgbToLinear(float value) => value <= 0.04045f
        ? value / 12.92f
        : MathF.Pow((value + 0.055f) / 1.055f, 2.4f);
}
