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
    private const int MaximumSamples = MaximumColumns * MaximumRows;
    private const int MaximumAchromaticSpread = 24;
    private static readonly Template[] Templates = CreateTemplates();

    internal static HoldSilhouetteEvidence Classify(BgraFrame frame, PixelRect slot, float cellSize,
        CancellationToken cancellationToken)
    {
        var columns = Math.Min(MaximumColumns, slot.Width);
        var rows = Math.Min(MaximumRows, slot.Height);
        var sampleCount = columns * rows;
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        Span<byte> luminances = stackalloc byte[MaximumSamples];
        Span<byte> spreads = stackalloc byte[MaximumSamples];
        var achromatic = 0;
        for (var y = 0; y < rows; y++)
        for (var x = 0; x < columns; x++)
        {
            var pixel = Pixel(frame, slot, columns, rows, x, y);
            if (pixel.A < 192) return new(true, null, 0, 0, 0, 0, 0);
            var index = y * columns + x;
            var value = Luminance(pixel);
            var spread = Math.Max(pixel.R, Math.Max(pixel.G, pixel.B)) -
                Math.Min(pixel.R, Math.Min(pixel.G, pixel.B));
            luminances[index] = (byte)value;
            spreads[index] = (byte)spread;
            if (spread > MaximumAchromaticSpread) continue;
            histogram[value]++;
            achromatic++;
        }
        if (achromatic < sampleCount * 0.60f) return new(true, null, 0, 0, 0, 0, 0);

        // HOLD skins commonly leave an achromatic bevel/glow around the cached slot. The
        // dominant luminance across the ROI is more stable than requiring a nearly uniform
        // border because the actual four-mino silhouette is a minority of the slot area.
        var background = DominantLuminance(histogram);
        var noise = MedianAbsoluteDeviation(histogram, achromatic, background);
        var contrastThreshold = Math.Clamp(7 + noise * 2, 7, 16);

        Span<byte> foreground = stackalloc byte[MaximumSamples];
        foreground.Clear();
        var rawCount = 0;
        var weakContrastCount = 0;
        for (var y = 0; y < rows; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (var x = 0; x < columns; x++)
            {
                var index = y * columns + x;
                if (spreads[index] > MaximumAchromaticSpread) continue;
                var pixelContrast = Math.Abs(luminances[index] - background);
                if (pixelContrast >= 5) weakContrastCount++;
                if (pixelContrast < contrastThreshold) continue;
                foreground[index] = 1;
                rawCount++;
            }
        }
        // A faint used-HOLD silhouette must remain "unknown occupied evidence" rather
        // than falling through to Empty. Stronger contrast is required before assigning
        // a tetromino identity, but a coherent amount of weak contrast is enough to stop
        // the empty-panel path from fabricating an unused HOLD.
        if (rawCount == 0)
            return weakContrastCount >= sampleCount * 0.04f
                ? new(true, null, 0, 0, (float)weakContrastCount / sampleCount, 0, 0)
                : default;

        // Bridge one/two sampled-pixel seams introduced by mino bevels, then retain only
        // the dominant interior component. Edge-connected bevels and neighboring panels
        // therefore cannot expand the tetromino bounding box.
        Span<byte> bridge = stackalloc byte[MaximumSamples];
        bridge.Clear();
        for (var y = 0; y < rows; y++)
        for (var x = 0; x < columns; x++)
        {
            if (foreground[y * columns + x] == 0) continue;
            for (var dy = -1; dy <= 1; dy++)
            for (var dx = -1; dx <= 1; dx++)
            {
                var nx = x + dx; var ny = y + dy;
                if ((uint)nx < (uint)columns && (uint)ny < (uint)rows)
                    bridge[ny * columns + nx] = 1;
            }
        }
        Span<ushort> labels = stackalloc ushort[MaximumSamples];
        labels.Clear();
        Span<int> queue = stackalloc int[MaximumSamples];
        var components = SelectDominantComponent(foreground, bridge, labels, queue, columns, rows);
        if (components.BestId == 0)
            return components.EdgeForegroundCount > sampleCount * 0.18f
                ? new(true, null, 0, 0, (float)rawCount / sampleCount, 0, 0)
                : default;

        var count = 0; var luminance = 0L; var contrast = 0L;
        var minX = columns; var minY = rows; var maxX = -1; var maxY = -1;
        for (var y = 0; y < rows; y++)
        for (var x = 0; x < columns; x++)
        {
            var index = y * columns + x;
            if (foreground[index] == 0 || labels[index] != components.BestId)
            {
                foreground[index] = 0;
                continue;
            }
            count++;
            luminance += luminances[index];
            contrast += Math.Abs(luminances[index] - background);
            minX = Math.Min(minX, x); minY = Math.Min(minY, y);
            maxX = Math.Max(maxX, x); maxY = Math.Max(maxY, y);
        }
        if (count == 0) return default;
        var evidence = new HoldSilhouetteEvidence(true, null, 0, (float)luminance / count / 255,
            (float)count / (columns * rows), (minX + maxX + 1f) / (2 * columns), (minY + maxY + 1f) / (2 * rows));
        if (components.SecondInteriorCount > Math.Max(6, count * 0.20f) ||
            contrast < count * 9L || evidence.Fraction is < 0.055f or > 0.50f || minX < 1 || minY < 1 ||
            maxX >= columns - 1 || maxY >= rows - 1) return evidence;

        var matches = 0;
        Span<int> samples = stackalloc int[8];
        Span<int> solid = stackalloc int[8];
        foreach (var template in Templates)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var insetX = cellSize * 0.08f * columns / slot.Width;
            var insetY = cellSize * 0.08f * rows / slot.Height;
            var left = minX - insetX; var top = minY - insetY;
            var pitchX = (maxX - minX + 1 + 2 * insetX) / template.Columns;
            var pitchY = (maxY - minY + 1 + 2 * insetY) / template.Rows;
            var scaleX = pitchX * slot.Width / columns / cellSize;
            var scaleY = pitchY * slot.Height / rows / cellSize;
            if (scaleX is < 0.78f or > 1.24f || scaleY is < 0.78f or > 1.24f ||
                Math.Abs(scaleX - scaleY) > 0.24f) continue;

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
                if (fractionX is < 0.18f or > 0.82f || fractionY is < 0.18f or > 0.82f) continue;
                samples[index]++; solid[index] += foreground[y * columns + x];
            }
            if (unexpected > count * 0.12f) continue;
            var filledMinimum = 1f;
            var emptyMaximum = 0f;
            var complete = true;
            for (var index = 0; index < template.Columns * template.Rows; index++)
            {
                if (samples[index] < 2) { complete = false; break; }
                var filled = (float)solid[index] / samples[index];
                if ((template.Mask & (1 << index)) != 0) filledMinimum = Math.Min(filledMinimum, filled);
                else emptyMaximum = Math.Max(emptyMaximum, filled);
            }
            if (!complete || filledMinimum < 0.64f || emptyMaximum > 0.18f) continue;
            var score = Math.Clamp(filledMinimum * 0.82f + (1 - emptyMaximum) * 0.18f -
                (float)unexpected / Math.Max(1, count) * 0.20f, 0, 1);
            matches++;
            evidence = evidence with { Piece = template.Kind, Confidence = Math.Min(0.97f, score) };
        }
        // No arbitrary winner when more than one geometry fits.
        return matches == 1 ? evidence : evidence with { Piece = null, Confidence = 0 };
    }

    private static int DominantLuminance(ReadOnlySpan<int> histogram)
    {
        var bestCenter = 0; var bestCount = -1;
        for (var center = 0; center < histogram.Length; center++)
        {
            var count = 0;
            for (var value = Math.Max(0, center - 2); value <= Math.Min(255, center + 2); value++)
                count += histogram[value];
            if (count <= bestCount) continue;
            bestCount = count;
            bestCenter = center;
        }
        var weighted = 0; var total = 0;
        for (var value = Math.Max(0, bestCenter - 2); value <= Math.Min(255, bestCenter + 2); value++)
        {
            weighted += value * histogram[value];
            total += histogram[value];
        }
        return total == 0 ? bestCenter : (int)MathF.Round((float)weighted / total);
    }

    private static int MedianAbsoluteDeviation(ReadOnlySpan<int> histogram, int count, int center)
    {
        var target = (count + 1) / 2;
        var cumulative = 0;
        for (var deviation = 0; deviation <= 255; deviation++)
        {
            var lower = center - deviation;
            var upper = center + deviation;
            if (lower >= 0) cumulative += histogram[lower];
            if (deviation != 0 && upper <= 255) cumulative += histogram[upper];
            if (cumulative >= target) return deviation;
        }
        return 0;
    }

    private static ComponentSelection SelectDominantComponent(ReadOnlySpan<byte> foreground,
        ReadOnlySpan<byte> bridge, Span<ushort> labels, Span<int> queue, int columns, int rows)
    {
        ushort componentId = 0, bestId = 0;
        var best = 0; var second = 0; var edge = 0;
        for (var start = 0; start < columns * rows; start++)
        {
            if (bridge[start] == 0 || labels[start] != 0) continue;
            componentId++;
            var head = 0; var tail = 0; var count = 0; var touchesEdge = false;
            labels[start] = componentId;
            queue[tail++] = start;
            while (head < tail)
            {
                var index = queue[head++];
                var x = index % columns; var y = index / columns;
                if (foreground[index] != 0)
                {
                    count++;
                    touchesEdge |= x == 0 || y == 0 || x == columns - 1 || y == rows - 1;
                }
                for (var dy = -1; dy <= 1; dy++)
                for (var dx = -1; dx <= 1; dx++)
                {
                    if (dx == 0 && dy == 0) continue;
                    var nx = x + dx; var ny = y + dy;
                    if ((uint)nx >= (uint)columns || (uint)ny >= (uint)rows) continue;
                    var next = ny * columns + nx;
                    if (bridge[next] == 0 || labels[next] != 0) continue;
                    labels[next] = componentId;
                    queue[tail++] = next;
                }
            }
            if (count == 0) continue;
            if (touchesEdge)
            {
                edge += count;
                continue;
            }
            if (count > best)
            {
                second = best;
                best = count;
                bestId = componentId;
            }
            else second = Math.Max(second, count);
        }
        return new(bestId, best, second, edge);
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
    private readonly record struct ComponentSelection(ushort BestId, int BestInteriorCount,
        int SecondInteriorCount, int EdgeForegroundCount);
}
