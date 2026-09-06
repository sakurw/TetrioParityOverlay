using TetrioParity.Vision.Color;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Vision.Profiles;

/// <summary>Independent HOLD prototypes; the board/NEXT profile is never mutated.</summary>
public static class MinoHoldProfileFactory
{
    public static MinoColorProfile Create(MinoColorProfile source)
    {
        ArgumentNullException.ThrowIfNull(source);
        ReadOnlySpan<float> brightnessVariants = [1f, 0.85f, 0.7f, 0.55f, 0.4f, 0.3f];
        var models = new PieceColorModel[7];
        foreach (var model in source.Models)
        {
            var prototypes = new OklabColor[model.Prototypes.Count * brightnessVariants.Length];
            var index = 0;
            foreach (var prototype in model.Prototypes)
            {
                var pixel = ToSrgb(prototype);
                foreach (var brightness in brightnessVariants)
                    prototypes[index++] = OklabColor.FromBgra(NormalizeBrightness(
                        Bgra32.FromRgba(Scale(pixel.R, brightness), Scale(pixel.G, brightness),
                            Scale(pixel.B, brightness))));
            }

            models[model.Kind.ToProfileIndex()] = new PieceColorModel(model.Kind,
                OklabColor.FromBgra(NormalizeBrightness(ToSrgb(model.Representative))),
                prototypes, model.Dispersion, model.SourceSampleCount);
        }

        var minimumSeparation = float.PositiveInfinity;
        for (var first = 0; first < models.Length; first++)
        for (var second = first + 1; second < models.Length; second++)
            minimumSeparation = MathF.Min(minimumSeparation,
                models[first].Representative.Distance(models[second].Representative));
        return new MinoColorProfile(source.ProfileId + ":hold-dim-v1", models, minimumSeparation);
    }

    /// <summary>
    /// Removes renderer brightness from the colour decision without changing hue.
    /// Callers must reject neutral/dark background before normalization.
    /// </summary>
    public static Bgra32 NormalizeBrightness(Bgra32 pixel)
    {
        var maximum = Math.Max(pixel.R, Math.Max(pixel.G, pixel.B));
        if (maximum == 0) return pixel;
        var scale = 192f / maximum;
        return Bgra32.FromRgba(Scale(pixel.R, scale), Scale(pixel.G, scale), Scale(pixel.B, scale), pixel.A);
    }

    private static byte Scale(byte channel, float factor) =>
        (byte)Math.Clamp((int)MathF.Round(channel * factor), 0, 255);

    private static Bgra32 ToSrgb(OklabColor color)
    {
        // Inverse OKLab to linear RGB, followed by the sRGB transfer function.
        // Dimming sRGB channels matches the renderer and preserves skin hue;
        // merely shifting L would make dark orange/yellow and blue/purple drift.
        var lRoot = color.L + 0.3963377774f * color.A + 0.2158037573f * color.B;
        var mRoot = color.L - 0.1055613458f * color.A - 0.0638541728f * color.B;
        var sRoot = color.L - 0.0894841775f * color.A - 1.2914855480f * color.B;
        var l = lRoot * lRoot * lRoot;
        var m = mRoot * mRoot * mRoot;
        var s = sRoot * sRoot * sRoot;
        return Bgra32.FromRgba(
            Encode(4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s),
            Encode(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s),
            Encode(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s));
    }

    private static byte Encode(float linear)
    {
        linear = Math.Clamp(linear, 0f, 1f);
        var srgb = linear <= 0.0031308f ? 12.92f * linear :
            1.055f * MathF.Pow(linear, 1f / 2.4f) - 0.055f;
        return (byte)Math.Clamp((int)MathF.Round(srgb * 255), 0, 255);
    }
}
