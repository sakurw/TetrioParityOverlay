using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;

namespace TetrioParity.Desktop;

internal static class SkinProfileLoader
{
    internal static MinoColorProfile Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        using var stream = File.OpenRead(path);
        var decoder = BitmapDecoder.Create(
            stream,
            BitmapCreateOptions.PreservePixelFormat,
            BitmapCacheOption.OnLoad);
        var source = decoder.Frames[0];
        BitmapSource bgra = source.Format == PixelFormats.Bgra32
            ? source
            : new FormatConvertedBitmap(source, PixelFormats.Bgra32, null, 0);

        var stride = checked(bgra.PixelWidth * 4);
        var pixels = GC.AllocateUninitializedArray<byte>(checked(stride * bgra.PixelHeight));
        bgra.CopyPixels(pixels, stride, 0);

        var atlas = new BgraFrame(pixels, bgra.PixelWidth, bgra.PixelHeight, stride);
        return MinoSkinProfileBuilder.Build(
            atlas,
            MinoSkinLayout.StandardConnected1024,
            new MinoSkinProfileBuilderOptions { ProfileId = Path.GetFileName(path) });
    }
}
