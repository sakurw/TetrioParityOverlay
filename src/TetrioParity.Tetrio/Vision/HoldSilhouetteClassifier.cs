using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Vision;

internal readonly record struct HoldSilhouetteEvidence(bool HasForeground, CellKind? Piece,
    float Confidence, float Luminance, float Fraction, float CenterX, float CenterY);

/// <summary>Achromatic HOLD preview geometry only, using the shared spawn shapes.</summary>
internal static class HoldSilhouetteClassifier
{
    private const int MaximumColumns = 64, MaximumRows = 48;
    private static readonly Template[] Templates = CreateTemplates();

    internal static HoldSilhouetteEvidence Classify(BgraFrame frame, PixelRect slot, float cellSize,
        CancellationToken cancellationToken)
    {
        var columns = Math.Min(MaximumColumns, slot.Width);
        var rows = Math.Min(MaximumRows, slot.Height);
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        var borderCount = 0;
        for (var y = 0; y < rows; y++)
        for (var x = 0; x < columns; x++)
        {
            if (x != 0 && y != 0 && x != columns - 1 && y != rows - 1) continue;
            var pixel = Pixel(frame, slot, columns, rows, x, y);
            if (pixel.A < 192) return default;
            histogram[Luminance(pixel)]++;
            borderCount++;
        }
        var background = 0; var cumulative = 0;
        while (background < 255 && (cumulative += histogram[background]) < (borderCount + 1) / 2) background++;
        var uniformBorder = 0;
        for (var value = Math.Max(0, background - 6); value <= Math.Min(255, background + 6); value++)
            uniformBorder += histogram[value];
        // A clipped piece, label at the ROI edge or transitioning panel is not an empty panel.
        if (uniformBorder < borderCount * 0.94f) return new(HasForeground: true, null, 0, 0, 0, 0, 0);

        Span<byte> foreground = stackalloc byte[MaximumColumns * MaximumRows];
        foreground.Clear();
        var count = 0; var luminance = 0L; var contrast = 0L;
        var minX = columns; var minY = rows; var maxX = -1; var maxY = -1;
        for (var y = 0; y < rows; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (var x = 0; x < columns; x++)
            {
                var pixel = Pixel(frame, slot, columns, rows, x, y);
                var value = Luminance(pixel);
                if (pixel.A < 192) return new(true, null, 0, 0, 0, 0, 0);
                var spread = Math.Max(pixel.R, Math.Max(pixel.G, pixel.B)) - Math.Min(pixel.R, Math.Min(pixel.G, pixel.B));
                if (Math.Abs(value - background) < 5 || spread > 18) continue;
                foreground[y * columns + x] = 1;
                count++; luminance += value; contrast += Math.Abs(value - background);
                minX = Math.Min(minX, x); minY = Math.Min(minY, y);
                maxX = Math.Max(maxX, x); maxY = Math.Max(maxY, y);
            }
        }
        if (count == 0) return default;
        var evidence = new HoldSilhouetteEvidence(true, null, 0, (float)luminance / count / 255,
            (float)count / (columns * rows), (minX + maxX + 1f) / (2 * columns), (minY + maxY + 1f) / (2 * rows));
        if (contrast < count * 10L || evidence.Fraction is < 0.08f or > 0.48f || minX < 1 || minY < 1 ||
            maxX >= columns - 1 || maxY >= rows - 1) return evidence;

        var matches = 0;
        Span<int> samples = stackalloc int[8];
        Span<int> solid = stackalloc int[8];
        foreach (var template in Templates)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var insetX = cellSize * 0.05f * columns / slot.Width;
            var insetY = cellSize * 0.05f * rows / slot.Height;
            var left = minX - insetX; var top = minY - insetY;
            var pitchX = (maxX - minX + 1 + 2 * insetX) / template.Columns;
            var pitchY = (maxY - minY + 1 + 2 * insetY) / template.Rows;
            var scaleX = pitchX * slot.Width / columns / cellSize;
            var scaleY = pitchY * slot.Height / rows / cellSize;
            if (scaleX is < 0.84f or > 1.16f || scaleY is < 0.84f or > 1.16f ||
                Math.Abs(scaleX - scaleY) > 0.20f) continue;

            samples.Clear(); solid.Clear();
            var unexpected = 0;
            for (var y = minY; y <= maxY; y++)
            for (var x = minX; x <= maxX; x++)
            {
                var localX = (x + 0.5f - left) / pitchX;
                var localY = (y + 0.5f - top) / pitchY;
                var cellX = (int)MathF.Floor(localX); var cellY = (int)MathF.Floor(localY);
                if (cellX < 0 || cellX >= template.Columns || cellY < 0 || cellY >= template.Rows)
                { unexpected += foreground[y * columns + x]; continue; }
                var index = cellY * template.Columns + cellX;
                if ((template.Mask & (1 << index)) == 0) unexpected += foreground[y * columns + x];
                var fractionX = localX - cellX; var fractionY = localY - cellY;
                // Cell rims may be dark, bevelled or separated by skin gridlines.
                if (fractionX is < 0.22f or > 0.78f || fractionY is < 0.22f or > 0.78f) continue;
                samples[index]++; solid[index] += foreground[y * columns + x];
            }
            if (unexpected > count * 0.08f) continue;
            var score = 1f;
            for (var index = 0; index < template.Columns * template.Rows; index++)
            {
                if (samples[index] < 2) { score = 0; break; }
                var filled = (float)solid[index] / samples[index];
                if ((template.Mask & (1 << index)) != 0) score = Math.Min(score, filled);
                else if (filled > 0.12f) { score = 0; break; }
            }
            if (score < 0.72f) continue;
            matches++;
            evidence = evidence with { Piece = template.Kind, Confidence = Math.Min(0.97f, score) };
        }
        // No arbitrary winner when more than one geometry fits.
        return matches == 1 ? evidence : evidence with { Piece = null, Confidence = 0 };
    }

    private static Bgra32 Pixel(BgraFrame frame, PixelRect slot, int columns, int rows, int x, int y) =>
        frame.GetPixel(slot.X + (2 * x + 1) * slot.Width / (2 * columns),
            slot.Y + (2 * y + 1) * slot.Height / (2 * rows));

    private static int Luminance(Bgra32 pixel) => (77 * pixel.R + 150 * pixel.G + 29 * pixel.B) >> 8;

    private static Template[] CreateTemplates() => new[] { CellKind.I, CellKind.J, CellKind.L,
        CellKind.O, CellKind.S, CellKind.T, CellKind.Z }.Select(kind =>
        {
            var cells = TetrominoGeometry.GetLocalCells(kind, RotationState.Spawn);
            var minX = cells.Min(cell => cell.X); var maxY = cells.Max(cell => cell.Y);
            var width = cells.Max(cell => cell.X) - minX + 1;
            var height = maxY - cells.Min(cell => cell.Y) + 1;
            var mask = cells.Aggregate(0, (bits, cell) => bits | (1 << ((maxY - cell.Y) * width + cell.X - minX)));
            return new Template(kind, width, height, mask);
        }).ToArray();

    private sealed record Template(CellKind Kind, int Columns, int Rows, int Mask);
}
