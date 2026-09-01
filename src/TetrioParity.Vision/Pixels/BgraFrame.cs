namespace TetrioParity.Vision.Pixels;

/// <summary>A single pixel in byte-order BGRA.</summary>
public readonly record struct Bgra32(byte B, byte G, byte R, byte A = byte.MaxValue)
{
    public static Bgra32 FromRgba(byte r, byte g, byte b, byte a = byte.MaxValue) =>
        new(b, g, r, a);
}

/// <summary>An integer rectangle whose right and bottom edges are exclusive.</summary>
public readonly record struct PixelRect(int X, int Y, int Width, int Height)
{
    public int Right => checked(X + Width);

    public int Bottom => checked(Y + Height);

    public bool Contains(int x, int y) =>
        x >= X && y >= Y && x < Right && y < Bottom;
}

/// <summary>
/// A zero-copy view over a positive-stride BGRA32 image. The span only needs to
/// include the visible bytes of the final row; trailing final-row padding is optional.
/// </summary>
public readonly ref struct BgraFrame
{
    private readonly ReadOnlySpan<byte> _pixels;

    public BgraFrame(ReadOnlySpan<byte> pixels, int width, int height, int stride)
    {
        if (width <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width));
        }

        if (height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(height));
        }

        var visibleRowBytes = checked(width * 4);
        if (stride < visibleRowBytes)
        {
            throw new ArgumentOutOfRangeException(nameof(stride), "Stride must contain a full BGRA row.");
        }

        var requiredLength = checked(((long)(height - 1) * stride) + visibleRowBytes);
        if (pixels.Length < requiredLength)
        {
            throw new ArgumentException("The pixel buffer is shorter than the declared frame.", nameof(pixels));
        }

        _pixels = pixels;
        Width = width;
        Height = height;
        Stride = stride;
    }

    public int Width { get; }

    public int Height { get; }

    public int Stride { get; }

    public ReadOnlySpan<byte> Pixels => _pixels;

    public Bgra32 GetPixel(int x, int y)
    {
        if ((uint)x >= (uint)Width || (uint)y >= (uint)Height)
        {
            throw new ArgumentOutOfRangeException(nameof(x), $"Pixel ({x}, {y}) is outside the frame.");
        }

        return GetPixelUnchecked(x, y);
    }

    internal Bgra32 GetPixelUnchecked(int x, int y)
    {
        var offset = (y * Stride) + (x * 4);
        return new Bgra32(
            _pixels[offset],
            _pixels[offset + 1],
            _pixels[offset + 2],
            _pixels[offset + 3]);
    }

    public void Validate(PixelRect rectangle, string parameterName = "rectangle")
    {
        if (rectangle.Width <= 0 || rectangle.Height <= 0 ||
            rectangle.X < 0 || rectangle.Y < 0 ||
            rectangle.Right > Width || rectangle.Bottom > Height)
        {
            throw new ArgumentOutOfRangeException(
                parameterName,
                rectangle,
                "The rectangle must be non-empty and entirely inside the frame.");
        }
    }
}

/// <summary>A weighted absolute pixel coordinate.</summary>
public readonly record struct PixelSamplePoint
{
    public PixelSamplePoint(int x, int y, float weight = 1f)
    {
        if (!float.IsFinite(weight) || weight <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(weight));
        }

        X = x;
        Y = y;
        Weight = weight;
    }

    public int X { get; }

    public int Y { get; }

    public float Weight { get; }
}

/// <summary>A weighted point relative to an ROI. X and Y are in the inclusive range 0..1.</summary>
public readonly record struct NormalizedSamplePoint
{
    public NormalizedSamplePoint(float x, float y, float weight = 1f)
    {
        if (!float.IsFinite(x) || x < 0f || x > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(x));
        }

        if (!float.IsFinite(y) || y < 0f || y > 1f)
        {
            throw new ArgumentOutOfRangeException(nameof(y));
        }

        if (!float.IsFinite(weight) || weight <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(weight));
        }

        X = x;
        Y = y;
        Weight = weight;
    }

    public float X { get; }

    public float Y { get; }

    public float Weight { get; }
}
