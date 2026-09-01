using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Vision;

/// <summary>
/// Locates the five vertically arranged NEXT color components and derives the
/// centered 10x20 playfield. Piece identity is never inferred from geometry.
/// </summary>
public sealed class TetrioLayoutLocator
{
    private readonly ColorPieceClassifier _classifier;

    public TetrioLayoutLocator(ColorPieceClassifier classifier)
    {
        _classifier = classifier ?? throw new ArgumentNullException(nameof(classifier));
        _classifier.WarmPixelLookup();
    }

    public bool TryLocate(BgraFrame frame, out TetrioScreenLayout? layout)
    {
        var searchLeft = Math.Clamp((int)(frame.Width * 0.56f), 0, frame.Width - 1);
        var searchRight = Math.Clamp((int)(frame.Width * 0.80f), searchLeft + 1, frame.Width);
        var searchTop = Math.Clamp((int)(frame.Height * 0.10f), 0, frame.Height - 1);
        var searchBottom = Math.Clamp((int)(frame.Height * 0.78f), searchTop + 1, frame.Height);
        var search = new PixelRect(
            searchLeft,
            searchTop,
            searchRight - searchLeft,
            searchBottom - searchTop);

        var components = FindColorComponents(frame, search);
        var frameHeight = frame.Height;
        var candidates = components
            .Where(component => TryEstimateCellSize(component, frameHeight, out _))
            .OrderBy(component => component.CenterY)
            .ToArray();

        Sequence? best = null;
        for (var start = 0; start <= candidates.Length - 5; start++)
        {
            for (var end = start + 4; end < candidates.Length; end++)
            {
                var window = candidates[start..(end + 1)];
                if (window.Length > 9)
                {
                    break;
                }

                var selected = SelectFiveSequence(window, frame.Height);
                if (selected is not null && (best is null || selected.Score > best.Score))
                {
                    best = selected;
                }
            }
        }

        if (best is null)
        {
            layout = null;
            return false;
        }

        var cellSize = best.CellSize;
        var nextCenterX = best.Components.Average(component => component.CenterX);
        var inferredBoardCenterX = nextCenterX - (7.85f * cellSize);
        var frameCenterX = frame.Width * 0.5f;
        var boardCenterX = MathF.Abs(inferredBoardCenterX - frameCenterX) <= 2.5f * cellSize
            ? (0.75f * frameCenterX) + (0.25f * inferredBoardCenterX)
            : inferredBoardCenterX;

        var boardBottom = FindBoardBottom(frame, boardCenterX, cellSize);
        var refinedGrid = RefineBoardGrid(frame, boardCenterX, boardBottom, cellSize);
        cellSize = refinedGrid.CellSize;
        boardCenterX = refinedGrid.Left + (5f * cellSize);
        boardBottom = FindBoardBottom(frame, boardCenterX, cellSize);
        var boardLeft = (int)MathF.Round(refinedGrid.Left);
        var boardTop = (int)MathF.Round(boardBottom - (20f * cellSize));
        var boardRight = (int)MathF.Round(refinedGrid.Left + (10f * cellSize));
        var board = ClampRectangle(
            boardLeft,
            boardTop,
            boardRight - boardLeft,
            (int)MathF.Round(20f * cellSize),
            frame.Width,
            frame.Height);

        if (board.Width < 10 || board.Height < 20)
        {
            layout = null;
            return false;
        }

        var firstCenterY = best.InterceptY;
        var slotWidth = Math.Max(8, (int)MathF.Round(cellSize * 5f));
        var slotHeight = Math.Max(8, (int)MathF.Round(cellSize * 2.55f));
        var slots = new PixelRect[5];
        for (var index = 0; index < slots.Length; index++)
        {
            var centerY = firstCenterY + (index * best.Spacing);
            slots[index] = ClampRectangle(
                (int)MathF.Round(nextCenterX - (slotWidth * 0.5f)),
                (int)MathF.Round(centerY - (slotHeight * 0.5f)),
                slotWidth,
                slotHeight,
                frame.Width,
                frame.Height);
        }

        layout = new TetrioScreenLayout(
            frame.Width,
            frame.Height,
            cellSize,
            board,
            slots,
            Math.Clamp(best.Score, 0f, 1f));
        return true;
    }

    private List<ColorComponent> FindColorComponents(BgraFrame frame, PixelRect region)
    {
        var labels = GC.AllocateUninitializedArray<byte>(checked(region.Width * region.Height));
        for (var y = 0; y < region.Height; y++)
        {
            for (var x = 0; x < region.Width; x++)
            {
                var kind = _classifier.ClassifyPixelFast(frame.GetPixel(region.X + x, region.Y + y)).Kind;
                labels[(y * region.Width) + x] = (byte)kind;
            }
        }

        var queue = GC.AllocateUninitializedArray<int>(labels.Length);
        var components = new List<ColorComponent>();
        for (var index = 0; index < labels.Length; index++)
        {
            var label = labels[index];
            if (label == 0)
            {
                continue;
            }

            var head = 0;
            var tail = 0;
            queue[tail++] = index;
            labels[index] = 0;
            var area = 0;
            var minX = int.MaxValue;
            var minY = int.MaxValue;
            var maxX = int.MinValue;
            var maxY = int.MinValue;

            while (head < tail)
            {
                var current = queue[head++];
                var x = current % region.Width;
                var y = current / region.Width;
                area++;
                minX = Math.Min(minX, x);
                minY = Math.Min(minY, y);
                maxX = Math.Max(maxX, x);
                maxY = Math.Max(maxY, y);

                Visit(x - 1, y);
                Visit(x + 1, y);
                Visit(x, y - 1);
                Visit(x, y + 1);
            }

            var width = maxX - minX + 1;
            var height = maxY - minY + 1;
            if (area >= 20 && width >= 4 && height >= 4)
            {
                components.Add(new ColorComponent(
                    (TetrominoKind)label,
                    region.X + minX,
                    region.Y + minY,
                    width,
                    height,
                    area));
            }

            void Visit(int x, int y)
            {
                if ((uint)x >= (uint)region.Width || (uint)y >= (uint)region.Height)
                {
                    return;
                }

                var neighbor = (y * region.Width) + x;
                if (labels[neighbor] == label)
                {
                    labels[neighbor] = 0;
                    queue[tail++] = neighbor;
                }
            }
        }

        return components;
    }

    private static Sequence? SelectFiveSequence(ColorComponent[] components, int frameHeight)
    {
        if (components.Length < 5)
        {
            return null;
        }

        Sequence? best = null;
        var indices = new int[5];
        Search(0, 0);
        return best;

        void Search(int depth, int nextIndex)
        {
            if (depth == indices.Length)
            {
                Evaluate();
                return;
            }

            for (var index = nextIndex; index <= components.Length - (indices.Length - depth); index++)
            {
                indices[depth] = index;
                Search(depth + 1, index + 1);
            }
        }

        void Evaluate()
        {
            var selected = indices.Select(index => components[index]).ToArray();
            var cellSizes = new float[5];
            for (var index = 0; index < selected.Length; index++)
            {
                if (!TryEstimateCellSize(selected[index], frameHeight, out cellSizes[index]))
                {
                    return;
                }
            }

            Array.Sort(cellSizes);
            var cellSize = cellSizes[2];
            if (cellSizes[4] > cellSize * 1.28f || cellSizes[0] < cellSize * 0.72f)
            {
                return;
            }

            var centerSpread = selected.Max(component => component.CenterX) -
                selected.Min(component => component.CenterX);
            if (centerSpread > cellSize * 1.4f)
            {
                return;
            }

            var spacingSum = 0f;
            for (var index = 1; index < selected.Length; index++)
            {
                var gap = selected[index].CenterY - selected[index - 1].CenterY;
                if (gap < cellSize * 2.15f || gap > cellSize * 4.3f)
                {
                    return;
                }

                spacingSum += gap;
            }

            var spacing = spacingSum / 4f;
            cellSize = MathF.Max(cellSize, spacing / 3f);
            var residual = 0f;
            for (var index = 0; index < selected.Length; index++)
            {
                residual += MathF.Abs(selected[index].CenterY - (selected[0].CenterY + (index * spacing)));
            }

            var spacingScore = 1f - Math.Clamp(residual / (cellSize * 3f), 0f, 1f);
            var xScore = 1f - Math.Clamp(centerSpread / (cellSize * 1.4f), 0f, 1f);
            var fillScore = selected.Average(component => component.FillRatio);
            var score = (0.45f * spacingScore) + (0.35f * xScore) + (0.20f * fillScore);
            if (best is null || score > best.Score)
            {
                best = new Sequence(selected, cellSize, selected[0].CenterY, spacing, score);
            }
        }
    }

    private static bool TryEstimateCellSize(
        ColorComponent component,
        int frameHeight,
        out float cellSize)
    {
        var (columns, rows) = component.Kind switch
        {
            TetrominoKind.I => (4f, 1f),
            TetrominoKind.O => (2f, 2f),
            _ => (3f, 2f),
        };
        var fromWidth = component.Width / columns;
        var fromHeight = component.Height / rows;
        cellSize = (fromWidth + fromHeight) * 0.5f;
        var mismatch = MathF.Abs(fromWidth - fromHeight) / MathF.Max(1f, cellSize);
        return cellSize >= Math.Max(4f, frameHeight / 180f) &&
            cellSize <= frameHeight / 12f &&
            mismatch <= 0.38f &&
            component.FillRatio >= 0.20f;
    }

    private static (float Left, float CellSize) RefineBoardGrid(
        BgraFrame frame,
        float roughCenterX,
        float roughBottom,
        float roughCellSize)
    {
        var roughLeft = roughCenterX - (5f * roughCellSize);
        var searchLeft = Math.Clamp((int)MathF.Floor(roughLeft - (1.5f * roughCellSize)), 0, frame.Width - 2);
        var searchRight = Math.Clamp((int)MathF.Ceiling(roughLeft + (1.5f * roughCellSize)), searchLeft + 1, frame.Width - 2);
        var edgeLeft = Math.Clamp((int)MathF.Floor(searchLeft), 0, frame.Width - 2);
        var edgeRight = Math.Clamp((int)MathF.Ceiling(searchRight + (11f * roughCellSize)), edgeLeft + 1, frame.Width - 2);
        var top = Math.Clamp((int)MathF.Round(roughBottom - (20f * roughCellSize)), 0, frame.Height - 2);
        var bottom = Math.Clamp((int)MathF.Round(roughBottom), top + 1, frame.Height - 1);
        var verticalStep = Math.Max(1, (bottom - top) / 220);
        var edges = new float[edgeRight - edgeLeft + 1];

        for (var x = edgeLeft; x <= edgeRight; x++)
        {
            var sum = 0f;
            var samples = 0;
            for (var y = top; y < bottom; y += verticalStep)
            {
                sum += MathF.Abs(Luma(frame.GetPixel(x + 1, y)) - Luma(frame.GetPixel(x, y)));
                samples++;
            }

            edges[x - edgeLeft] = samples == 0 ? 0f : sum / samples;
        }

        var bestLeft = roughLeft;
        var bestCell = roughCellSize;
        var bestScore = float.NegativeInfinity;
        for (var scaleIndex = -16; scaleIndex <= 16; scaleIndex++)
        {
            var candidateCell = roughCellSize * (1f + (scaleIndex * 0.005f));
            for (var candidateLeft = searchLeft; candidateLeft <= searchRight; candidateLeft++)
            {
                var score = 0f;
                var valid = true;
                for (var boundary = 0; boundary <= 10; boundary++)
                {
                    var x = (int)MathF.Round(candidateLeft + (boundary * candidateCell));
                    if (x < edgeLeft || x > edgeRight)
                    {
                        valid = false;
                        break;
                    }

                    score += edges[x - edgeLeft];
                }

                if (!valid)
                {
                    continue;
                }

                score -= 0.8f * MathF.Abs(candidateLeft - roughLeft) / MathF.Max(1f, roughCellSize);
                score -= 0.6f * MathF.Abs(candidateCell - roughCellSize) / MathF.Max(1f, roughCellSize);
                if (score > bestScore)
                {
                    bestScore = score;
                    bestLeft = candidateLeft;
                    bestCell = candidateCell;
                }
            }
        }

        return (bestLeft, bestCell);
    }

    private static float FindBoardBottom(BgraFrame frame, float centerX, float cellSize)
    {
        var left = Math.Clamp((int)MathF.Round(centerX - (5.1f * cellSize)), 0, frame.Width - 1);
        var right = Math.Clamp((int)MathF.Round(centerX + (5.1f * cellSize)), left + 1, frame.Width);
        var predicted = (frame.Height * 0.5f) + (9.45f * cellSize);
        var top = Math.Clamp((int)MathF.Round(predicted - (2.2f * cellSize)), 1, frame.Height - 2);
        var bottom = Math.Clamp((int)MathF.Round(predicted + (2.2f * cellSize)), top + 1, frame.Height - 2);
        var sampleStep = Math.Max(1, (right - left) / 160);
        var bestY = (int)MathF.Round(predicted);
        var bestScore = float.NegativeInfinity;

        for (var y = top; y <= bottom; y++)
        {
            var edge = 0f;
            var samples = 0;
            for (var x = left; x < right; x += sampleStep)
            {
                edge += MathF.Abs(Luma(frame.GetPixel(x, y + 1)) - Luma(frame.GetPixel(x, y)));
                samples++;
            }

            var normalizedEdge = samples == 0 ? 0f : edge / samples;
            var positionPenalty = 1.5f * MathF.Abs(y - predicted) / MathF.Max(1f, cellSize);
            var score = normalizedEdge - positionPenalty;
            if (score > bestScore)
            {
                bestScore = score;
                bestY = y + 1;
            }
        }

        return bestY;
    }

    private static float Luma(Bgra32 pixel) =>
        (0.0722f * pixel.B) + (0.7152f * pixel.G) + (0.2126f * pixel.R);

    private static PixelRect ClampRectangle(
        int x,
        int y,
        int width,
        int height,
        int frameWidth,
        int frameHeight)
    {
        var left = Math.Clamp(x, 0, frameWidth - 1);
        var top = Math.Clamp(y, 0, frameHeight - 1);
        var right = Math.Clamp(x + width, left + 1, frameWidth);
        var bottom = Math.Clamp(y + height, top + 1, frameHeight);
        return new PixelRect(left, top, right - left, bottom - top);
    }

    private sealed record ColorComponent(
        TetrominoKind Kind,
        int X,
        int Y,
        int Width,
        int Height,
        int Area)
    {
        internal float CenterX => X + ((Width - 1) * 0.5f);
        internal float CenterY => Y + ((Height - 1) * 0.5f);
        internal float FillRatio => Area / (float)(Width * Height);
    }

    private sealed record Sequence(
        ColorComponent[] Components,
        float CellSize,
        float InterceptY,
        float Spacing,
        float Score);
}
