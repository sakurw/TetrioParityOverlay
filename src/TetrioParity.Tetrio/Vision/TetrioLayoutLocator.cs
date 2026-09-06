using System.Buffers;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Vision;

/// <summary>
/// Locates 10x20 playfields from either a five-piece vertical NEXT column or
/// independently proven grid geometry. When multiple playfields are visible,
/// the leftmost valid one is selected. Piece identity is never inferred from
/// geometry.
/// </summary>
public sealed class TetrioLayoutLocator
{
    private const int MaximumSizedComponents = 1_024;
    private const int MaximumSequenceSearchNodesPerAnchor = 2_048;
    private const int MaximumSequencesPerAnchor = 16;
    private const int MaximumBoardBottomSeeds = 64;
    private const float MinimumBoardBottomSeedEdge = 4f;
    private const int MinimumSupportedVerticalGridLines = 8;
    private const int MinimumSupportedHorizontalGridLines = 14;
    private readonly ColorPieceClassifier _classifier;

    public TetrioLayoutLocator(ColorPieceClassifier classifier)
    {
        _classifier = classifier ?? throw new ArgumentNullException(nameof(classifier));
        _classifier.WarmPixelLookup();
    }

    public bool TryLocate(BgraFrame frame, out TetrioScreenLayout? layout, ManualBoardRegion? manualRegion = null)
    {
        manualRegion?.Validate();
        if (manualRegion is not null && !manualRegion.MatchesFrame(frame.Width, frame.Height))
        {
            layout = null;
            return false;
        }
        var searchTop = Math.Clamp((int)(frame.Height * 0.06f), 0, frame.Height - 1);
        var searchBottom = Math.Clamp((int)(frame.Height * 0.90f), searchTop + 1, frame.Height);
        var search = new PixelRect(
            0,
            searchTop,
            frame.Width,
            searchBottom - searchTop);

        var components = FindColorComponents(frame, search);
        var frameHeight = frame.Height;
        var candidates = components
            .Select(component => TryEstimateCellSize(component, frameHeight, out var cellSize)
                ? new SizedComponent(component, cellSize)
                : null)
            .Where(component => component is not null)
            .Select(component => component!)
            .OrderByDescending(component => component.Component.FillRatio)
            .ThenByDescending(component => component.Component.Area)
            .Take(MaximumSizedComponents)
            .OrderBy(component => component.CenterY)
            .ToArray();

        var layouts = new List<TetrioScreenLayout>();
        foreach (var sequence in FindFiveSequences(candidates, frame.Height))
        {
            if (sequence.Score < 0.55f ||
                !TryCreateLayout(frame, sequence, out var candidateLayout, manualRegion) ||
                candidateLayout is null)
            {
                continue;
            }

            AddOrReplaceDuplicate(layouts, candidateLayout);
        }

        if (manualRegion is not null)
        {
            // User-defined cells need no floor inference. NEXT still requires
            // five real colour components adjacent to this particular board.
            layout = layouts.OrderByDescending(candidate => candidate.Confidence).FirstOrDefault()
                ?? manualRegion.ToLayout();
            return true;
        }

        // A replay or analysis scene can show a field whose NEXT column is
        // hidden or not rendered. Keep NEXT-derived layouts as the preferred
        // form for the same board, but independently verify complete 10x20
        // grids so such a field still participates in the leftmost choice.
        foreach (var boardOnlyLayout in FindIndependentBoardLayouts(frame))
        {
            AddOrReplaceDuplicate(layouts, boardOnlyLayout);
        }

        if (layouts.Count == 0)
        {
            layout = null;
            return false;
        }

        layout = layouts
            .OrderBy(candidate => candidate.Board.X)
            .ThenByDescending(candidate => candidate.Confidence)
            .First();
        return true;
    }

    private static IReadOnlyList<TetrioScreenLayout> FindIndependentBoardLayouts(
        BgraFrame frame)
    {
        var layouts = new List<TetrioScreenLayout>();
        foreach (var seed in FindBoardBottomSeeds(frame))
        {
            if (TryCreateIndependentBoardLayout(frame, seed, out var layout) &&
                layout is not null)
            {
                AddOrReplaceDuplicate(layouts, layout);
            }
        }

        return layouts;
    }

    private static bool TryCreateIndependentBoardLayout(
        BgraFrame frame,
        BoardBottomSeed seed,
        out TetrioScreenLayout? layout)
    {
        var roughCellSize = seed.Width / 10f;
        var minimumCellSize = Math.Max(4f, frame.Height / 180f);
        if (roughCellSize < minimumCellSize ||
            roughCellSize > frame.Height / 20f)
        {
            layout = null;
            return false;
        }

        var predictedBottom = (frame.Height * 0.5f) + (9.45f * roughCellSize);
        if (MathF.Abs(seed.Bottom - predictedBottom) > 2.2f * roughCellSize)
        {
            layout = null;
            return false;
        }

        var roughCenterX = seed.Left + (seed.Width * 0.5f);
        var refinedGrid = RefineBoardGrid(
            frame,
            roughCenterX,
            seed.Bottom,
            roughCellSize);
        if (refinedGrid.EdgeStrength < 1f || refinedGrid.SupportedEdges < 2)
        {
            layout = null;
            return false;
        }

        LatticeEvidence? best = null;
        // The seed is the measured edge itself; anti-aliasing can move it by a
        // pixel or two, but searching a cell-sized band multiplies validation
        // cost on UI-heavy frames without adding useful geometry evidence.
        const int bottomRadius = 2;
        for (var bottom = seed.Bottom - bottomRadius;
             bottom <= seed.Bottom + bottomRadius;
             bottom++)
        {
            var evidence = MeasureBoardLattice(
                frame,
                refinedGrid.Left,
                bottom,
                refinedGrid.CellSize);
            if (evidence is not null &&
                evidence.IsAccepted &&
                (best is null || evidence.Score > best.Score))
            {
                best = evidence;
            }
        }

        if (best is null)
        {
            layout = null;
            return false;
        }

        var boardLeft = (int)MathF.Round(refinedGrid.Left);
        var boardTop = (int)MathF.Round(best.Bottom - (20f * refinedGrid.CellSize));
        var boardRight = (int)MathF.Round(refinedGrid.Left + (10f * refinedGrid.CellSize));
        var boardBottom = (int)MathF.Round(best.Bottom);
        if (boardLeft < 0 || boardTop < 0 || boardRight > frame.Width ||
            boardBottom > frame.Height || boardRight <= boardLeft ||
            boardBottom <= boardTop)
        {
            layout = null;
            return false;
        }

        // Empty slots deliberately mean "board geometry only". Synthesizing a
        // NEXT ROI could classify unrelated coloured UI as a queue. The board
        // recognizer can still sample and safely resynchronize this field, while
        // the NEXT recognizer fails closed until an observed board+NEXT layout is
        // selected.
        layout = new TetrioScreenLayout(
            frame.Width,
            frame.Height,
            refinedGrid.CellSize,
            new PixelRect(
                boardLeft,
                boardTop,
                boardRight - boardLeft,
                boardBottom - boardTop),
            [],
            Math.Clamp(0.52f + (best.Score * 0.28f), 0.52f, 0.80f));
        return true;
    }

    private static IReadOnlyList<BoardBottomSeed> FindBoardBottomSeeds(BgraFrame frame)
    {
        var seeds = new List<BoardBottomSeed>();
        var xStep = Math.Clamp(frame.Width / 1_920, 1, 3);
        var minimumCellSize = Math.Max(4f, frame.Height / 180f);
        var minimumWidth = Math.Max(40, (int)MathF.Floor(minimumCellSize * 9.6f));
        var maximumWidth = Math.Min(frame.Width, (int)MathF.Ceiling(frame.Height * 0.54f));
        var minimumBottom = Math.Max(1, (int)MathF.Floor(minimumCellSize * 20f));

        for (var y = minimumBottom - 1; y < frame.Height - 1; y++)
        {
            var runStart = -1;
            var lastStrongX = -1;
            var weakSamples = 0;
            var edgeSum = 0f;
            var edgeSamples = 0;
            for (var x = 0; x < frame.Width - 1; x += xStep)
            {
                var edge = MathF.Abs(
                    Luma(frame.GetPixel(x, y + 1)) -
                    Luma(frame.GetPixel(x, y)));
                if (edge >= MinimumBoardBottomSeedEdge)
                {
                    if (runStart < 0)
                    {
                        runStart = x;
                    }

                    lastStrongX = x;
                    weakSamples = 0;
                    edgeSum += edge;
                    edgeSamples++;
                    continue;
                }

                if (runStart < 0 || ++weakSamples <= 1)
                {
                    continue;
                }

                AddBoardBottomSeed(
                    seeds,
                    runStart,
                    lastStrongX + xStep,
                    y + 1,
                    edgeSamples == 0 ? 0f : edgeSum / edgeSamples,
                    minimumWidth,
                    maximumWidth);
                runStart = -1;
                lastStrongX = -1;
                weakSamples = 0;
                edgeSum = 0f;
                edgeSamples = 0;
            }

            if (runStart >= 0)
            {
                AddBoardBottomSeed(
                    seeds,
                    runStart,
                    lastStrongX + xStep,
                    y + 1,
                    edgeSamples == 0 ? 0f : edgeSum / edgeSamples,
                    minimumWidth,
                    maximumWidth);
            }
        }

        // A real TETR.IO lower border is a strong continuous edge. Bound exact
        // lattice validation to the strongest seeds so unrelated UI separators
        // cannot stall the sequential NEXT-before-board real-time host.
        return seeds
            .OrderByDescending(seed => seed.EdgeStrength)
            .Take(MaximumBoardBottomSeeds)
            .OrderBy(seed => seed.Left)
            .ToArray();
    }

    private static void AddBoardBottomSeed(
        List<BoardBottomSeed> seeds,
        int left,
        int right,
        int bottom,
        float edgeStrength,
        int minimumWidth,
        int maximumWidth)
    {
        var width = right - left;
        if (width < minimumWidth || width > maximumWidth)
        {
            return;
        }

        var candidate = new BoardBottomSeed(left, bottom, width, edgeStrength);
        for (var index = 0; index < seeds.Count; index++)
        {
            var existing = seeds[index];
            var tolerance = Math.Max(3f, MathF.Max(existing.Width, width) * 0.04f);
            if (MathF.Abs(existing.Left - left) > tolerance ||
                MathF.Abs(existing.Width - width) > tolerance)
            {
                continue;
            }

            // Grid rows share the same horizontal run. The lowest one is the
            // only possible bottom of a fully visible 20-row board.
            if (bottom > existing.Bottom ||
                (bottom == existing.Bottom && edgeStrength > existing.EdgeStrength))
            {
                seeds[index] = candidate;
            }

            return;
        }

        seeds.Add(candidate);
    }

    private static LatticeEvidence? MeasureBoardLattice(
        BgraFrame frame,
        float left,
        int bottom,
        float cellSize)
    {
        var top = (int)MathF.Round(bottom - (20f * cellSize));
        var right = (int)MathF.Round(left + (10f * cellSize));
        var roundedLeft = (int)MathF.Round(left);
        if (roundedLeft < 0 || top < 0 || right > frame.Width ||
            bottom > frame.Height || right <= roundedLeft || bottom <= top)
        {
            return null;
        }

        Span<float> vertical = stackalloc float[11];
        Span<float> horizontal = stackalloc float[21];
        var verticalSum = 0f;
        var horizontalSum = 0f;
        for (var boundary = 0; boundary <= 10; boundary++)
        {
            var x = (int)MathF.Round(left + (boundary * cellSize));
            vertical[boundary] = MeasureVerticalEdge(frame, x, top, bottom);
            verticalSum += vertical[boundary];
        }

        for (var boundary = 0; boundary <= 20; boundary++)
        {
            var y = (int)MathF.Round(top + (boundary * cellSize));
            horizontal[boundary] = MeasureHorizontalEdge(
                frame,
                y,
                roundedLeft,
                right);
            horizontalSum += horizontal[boundary];
        }

        var verticalOffSum = 0f;
        for (var column = 0; column < 10; column++)
        {
            var x = (int)MathF.Round(left + ((column + 0.5f) * cellSize));
            verticalOffSum += MeasureVerticalEdge(frame, x, top, bottom);
        }

        var horizontalOffSum = 0f;
        for (var row = 0; row < 20; row++)
        {
            var y = (int)MathF.Round(top + ((row + 0.5f) * cellSize));
            horizontalOffSum += MeasureHorizontalEdge(
                frame,
                y,
                roundedLeft,
                right);
        }

        var verticalAverage = verticalSum / vertical.Length;
        var horizontalAverage = horizontalSum / horizontal.Length;
        var verticalOffAverage = verticalOffSum / 10f;
        var horizontalOffAverage = horizontalOffSum / 20f;
        var verticalThreshold = MathF.Max(1f, verticalOffAverage + 0.75f);
        var horizontalThreshold = MathF.Max(1f, horizontalOffAverage + 0.75f);
        var supportedVertical = 0;
        var supportedHorizontal = 0;
        for (var index = 0; index < vertical.Length; index++)
        {
            supportedVertical += vertical[index] >= verticalThreshold ? 1 : 0;
        }

        for (var index = 0; index < horizontal.Length; index++)
        {
            supportedHorizontal += horizontal[index] >= horizontalThreshold ? 1 : 0;
        }

        var contrast = ((verticalAverage - verticalOffAverage) +
            (horizontalAverage - horizontalOffAverage)) * 0.5f;
        var outerEdgesSupported =
            vertical[0] >= verticalThreshold &&
            vertical[10] >= verticalThreshold &&
            horizontal[0] >= horizontalThreshold &&
            horizontal[20] >= horizontalThreshold;
        // A periodic grid can still look complete when shifted one whole row:
        // hidden rows extend it above the field and footer lines extend it below.
        // The bottom row must contain vertical cell divisions, and those same
        // divisions must stop below the floor. Global averages cannot prove this.
        var bandMargin = Math.Max(2, (int)MathF.Round(cellSize * 0.25f));
        var bottomBand = CountBandGridLines(frame, left, cellSize,
            bottom - (int)MathF.Round(cellSize) + bandMargin, bottom - bandMargin);
        var belowBand = CountBandGridLines(frame, left, cellSize,
            bottom + bandMargin, bottom + (int)MathF.Round(cellSize) - bandMargin);
        var gridEndsAtFloor = bottomBand.Inner >= 1 && bottomBand.Walls == 2 && belowBand.Walls < 2 &&
            belowBand.Inner <= Math.Max(2, bottomBand.Inner / 2);
        var hasGrid =
            supportedVertical >= MinimumSupportedVerticalGridLines &&
            supportedHorizontal >= MinimumSupportedHorizontalGridLines &&
            contrast >= 0.75f;
        var accepted = outerEdgesSupported && hasGrid && gridEndsAtFloor;
        var completeness = ((supportedVertical / 11f) +
            (supportedHorizontal / 21f)) * 0.5f;
        var contrastScore = Math.Clamp(contrast / 8f, 0f, 1f);
        var score = (0.65f * completeness) + (0.35f * contrastScore);
        return new LatticeEvidence(bottom, score, accepted, hasGrid);
    }

    private static (int Inner, int Walls) CountBandGridLines(BgraFrame frame, float left, float cellSize, int top, int bottom)
    {
        if (top < 0 || bottom > frame.Height || bottom <= top) return (0, 0);
        var off = 0f;
        for (var column = 0; column < 10; column++)
            off += MeasureVerticalEdge(frame, (int)MathF.Round(left + (column + 0.5f) * cellSize), top, bottom);
        var threshold = MathF.Max(1f, off / 10f + 0.75f);
        var supported = 0;
        var walls = 0;
        for (var column = 0; column <= 10; column++)
            if (MeasureVerticalEdge(frame, (int)MathF.Round(left + column * cellSize), top, bottom) >= threshold)
            {
                if (column is 0 or 10) walls++; else supported++;
            }
        return (supported, walls);
    }

    private static float MeasureVerticalEdge(
        BgraFrame frame,
        int x,
        int top,
        int bottom)
    {
        var sampleStep = Math.Max(1, (bottom - top) / 64);
        var sum = 0f;
        var samples = 0;
        for (var y = top; y < bottom; y += sampleStep)
        {
            var strongest = 0f;
            for (var offset = -2; offset <= 1; offset++)
            {
                var edgeX = Math.Clamp(x + offset, 0, frame.Width - 2);
                strongest = MathF.Max(
                    strongest,
                    MathF.Abs(
                        Luma(frame.GetPixel(edgeX + 1, y)) -
                        Luma(frame.GetPixel(edgeX, y))));
            }

            sum += strongest;
            samples++;
        }

        return samples == 0 ? 0f : sum / samples;
    }

    private static float MeasureHorizontalEdge(
        BgraFrame frame,
        int y,
        int left,
        int right)
    {
        var sampleStep = Math.Max(1, (right - left) / 48);
        var sum = 0f;
        var samples = 0;
        for (var x = left; x < right; x += sampleStep)
        {
            var strongest = 0f;
            for (var offset = -2; offset <= 1; offset++)
            {
                var edgeY = Math.Clamp(y + offset, 0, frame.Height - 2);
                strongest = MathF.Max(
                    strongest,
                    MathF.Abs(
                        Luma(frame.GetPixel(x, edgeY + 1)) -
                        Luma(frame.GetPixel(x, edgeY))));
            }

            sum += strongest;
            samples++;
        }

        return samples == 0 ? 0f : sum / samples;
    }

    private static bool TryCreateLayout(
        BgraFrame frame,
        Sequence sequence,
        out TetrioScreenLayout? layout,
        ManualBoardRegion? manualRegion = null)
    {
        var cellSize = sequence.CellSize;
        var nextCenterX = sequence.Components.Average(component => component.CenterX);
        if (manualRegion is not null)
        {
            var pinned = manualRegion.ToLayout();
            var expectedNextX = pinned.Board.X + 12.85f * pinned.CellSize;
            var expectedFirstY = pinned.Board.Y + 3f * pinned.CellSize;
            if (MathF.Abs(nextCenterX - expectedNextX) > 1.25f * pinned.CellSize ||
                MathF.Abs(sequence.InterceptY - expectedFirstY) > 1.5f * pinned.CellSize ||
                MathF.Abs(sequence.CellSize - pinned.CellSize) > 0.25f * pinned.CellSize)
            {
                layout = null;
                return false;
            }
            return TryCreateNextSlots(frame, sequence, nextCenterX, pinned.CellSize, pinned.Board, out layout);
        }
        var inferredBoardCenterX = nextCenterX - (7.85f * cellSize);
        var boardCenterX = inferredBoardCenterX;

        var bottomEvidence = FindBoardBottom(frame, boardCenterX, cellSize);
        var boardBottom = bottomEvidence.Bottom;
        var refinedGrid = RefineBoardGrid(frame, boardCenterX, boardBottom, cellSize);
        cellSize = refinedGrid.CellSize;
        boardCenterX = refinedGrid.Left + (5f * cellSize);
        bottomEvidence = FindBoardBottom(frame, boardCenterX, cellSize, verifyLattice: true);
        boardBottom = bottomEvidence.Bottom;
        var boardLeft = (int)MathF.Round(refinedGrid.Left);
        var boardTop = (int)MathF.Round(boardBottom - (20f * cellSize));
        var boardRight = (int)MathF.Round(refinedGrid.Left + (10f * cellSize));
        var boardHeight = (int)MathF.Round(20f * cellSize);
        var boardWidth = boardRight - boardLeft;
        if (boardLeft < 0 || boardTop < 0 || boardRight > frame.Width ||
            boardTop + boardHeight > frame.Height || boardWidth < 10 || boardHeight < 20 ||
            refinedGrid.EdgeStrength < 1f || refinedGrid.SupportedEdges < 2 ||
            bottomEvidence.EdgeStrength < 1f)
        {
            layout = null;
            return false;
        }

        var board = new PixelRect(boardLeft, boardTop, boardWidth, boardHeight);
        return TryCreateNextSlots(frame, sequence, nextCenterX, cellSize, board, out layout);
    }

    private static bool TryCreateNextSlots(BgraFrame frame, Sequence sequence,
        float nextCenterX, float cellSize, PixelRect board, out TetrioScreenLayout? layout)
    {
        var firstCenterY = sequence.InterceptY;
        var slotWidth = Math.Max(8, (int)MathF.Round(cellSize * 5f));
        var slotHeight = Math.Max(8, (int)MathF.Round(cellSize * 2.55f));
        var slots = new PixelRect[5];
        for (var index = 0; index < slots.Length; index++)
        {
            var centerY = firstCenterY + (index * sequence.Spacing);
            var slotLeft = (int)MathF.Round(nextCenterX - (slotWidth * 0.5f));
            var slotTop = (int)MathF.Round(centerY - (slotHeight * 0.5f));
            if (slotLeft < 0 || slotTop < 0 || slotLeft + slotWidth > frame.Width ||
                slotTop + slotHeight > frame.Height)
            {
                layout = null;
                return false;
            }

            slots[index] = new PixelRect(slotLeft, slotTop, slotWidth, slotHeight);
        }

        layout = new TetrioScreenLayout(
            frame.Width,
            frame.Height,
            cellSize,
            board,
            slots,
            Math.Clamp(sequence.Score, 0f, 1f));
        layout = layout with { HoldSlot = TetrioHoldSlotGeometry.Derive(layout) };
        return true;
    }

    private static IEnumerable<Sequence> FindFiveSequences(
        SizedComponent[] components,
        int frameHeight)
    {
        if (components.Length < 5)
        {
            return [];
        }

        var sequences = new List<Sequence>();
        var selected = new SizedComponent[5];
        var visitedNodesForAnchor = 0;
        var sequencesForAnchor = 0;
        for (var start = 0; start <= components.Length - selected.Length; start++)
        {
            // Give every possible first NEXT component its own bounded quota.
            // A noisy column near the top must not exhaust one global budget and
            // starve a later, genuinely leftmost board before grid validation.
            visitedNodesForAnchor = 0;
            sequencesForAnchor = 0;
            selected[0] = components[start];
            Search(depth: 1, nextIndex: start + 1);
        }

        return sequences;

        void Search(int depth, int nextIndex)
        {
            if (++visitedNodesForAnchor > MaximumSequenceSearchNodesPerAnchor ||
                sequencesForAnchor >= MaximumSequencesPerAnchor)
            {
                return;
            }

            if (depth == selected.Length)
            {
                var sequence = EvaluateSequence(selected, frameHeight);
                if (sequence is not null)
                {
                    sequences.Add(sequence);
                    sequencesForAnchor++;
                }

                return;
            }

            var previous = selected[depth - 1];
            var anchor = selected[0];
            var minimumGap = MathF.Min(previous.CellSize, anchor.CellSize) * 2.15f;
            var maximumGap = MathF.Max(previous.CellSize, anchor.CellSize) * 4.3f;
            for (var index = nextIndex; index < components.Length; index++)
            {
                var candidate = components[index];
                var gap = candidate.CenterY - previous.CenterY;
                if (gap < minimumGap)
                {
                    continue;
                }

                if (gap > maximumGap)
                {
                    break;
                }

                if (candidate.CellSize < anchor.CellSize * 0.72f ||
                    candidate.CellSize > anchor.CellSize * 1.28f ||
                    MathF.Abs(candidate.CenterX - anchor.CenterX) >
                        MathF.Max(candidate.CellSize, anchor.CellSize) * 1.4f)
                {
                    continue;
                }

                selected[depth] = candidate;
                Search(depth + 1, index + 1);
            }
        }
    }

    private static Sequence? EvaluateSequence(
        IReadOnlyList<SizedComponent> components,
        int frameHeight)
    {
        if (components.Count != 5)
        {
            return null;
        }

        var selected = components.Select(component => component.Component).ToArray();
        var cellSizes = components.Select(component => component.CellSize).ToArray();
        for (var index = 0; index < selected.Length; index++)
        {
            if (!TryEstimateCellSize(selected[index], frameHeight, out cellSizes[index]))
            {
                return null;
            }
        }

        Array.Sort(cellSizes);
        var cellSize = cellSizes[2];
        if (cellSizes[4] > cellSize * 1.28f || cellSizes[0] < cellSize * 0.72f)
        {
            return null;
        }

        var centerSpread = selected.Max(component => component.CenterX) -
            selected.Min(component => component.CenterX);
        if (centerSpread > cellSize * 1.4f)
        {
            return null;
        }

        var spacingSum = 0f;
        for (var index = 1; index < selected.Length; index++)
        {
            var gap = selected[index].CenterY - selected[index - 1].CenterY;
            if (gap < cellSize * 2.15f || gap > cellSize * 4.3f)
            {
                return null;
            }

            spacingSum += gap;
        }

        var spacing = spacingSum / 4f;
        cellSize = MathF.Max(cellSize, spacing / 3f);
        var residual = 0f;
        for (var index = 0; index < selected.Length; index++)
        {
            residual += MathF.Abs(selected[index].CenterY -
                (selected[0].CenterY + (index * spacing)));
        }

        var spacingScore = 1f - Math.Clamp(residual / (cellSize * 3f), 0f, 1f);
        var xScore = 1f - Math.Clamp(centerSpread / (cellSize * 1.4f), 0f, 1f);
        var fillScore = selected.Average(component => component.FillRatio);
        var score = (0.45f * spacingScore) + (0.35f * xScore) + (0.20f * fillScore);
        return new Sequence(selected, cellSize, selected[0].CenterY, spacing, score);
    }

    private static void AddOrReplaceDuplicate(
        List<TetrioScreenLayout> layouts,
        TetrioScreenLayout candidate)
    {
        for (var index = 0; index < layouts.Count; index++)
        {
            var existing = layouts[index];
            var tolerance = MathF.Max(existing.CellSize, candidate.CellSize) * 0.75f;
            if (MathF.Abs(existing.Board.X - candidate.Board.X) > tolerance ||
                MathF.Abs(existing.Board.Y - candidate.Board.Y) > tolerance ||
                MathF.Abs(existing.CellSize - candidate.CellSize) > tolerance * 0.25f)
            {
                continue;
            }

            var candidateHasObservedNext = candidate.NextSlots.Count == 5;
            var existingHasObservedNext = existing.NextSlots.Count == 5;
            if ((candidateHasObservedNext && !existingHasObservedNext) ||
                (candidateHasObservedNext == existingHasObservedNext &&
                    candidate.Confidence > existing.Confidence))
            {
                layouts[index] = candidate;
            }

            return;
        }

        layouts.Add(candidate);
    }

    private List<ColorComponent> FindColorComponents(BgraFrame frame, PixelRect region)
    {
        // NEXT blocks are many pixels wide even at the smallest supported 4K
        // layout. Sampling every second source pixel there cuts the full-frame
        // classification and pooled workspace by roughly 4x without changing
        // the component coordinates returned to the geometry verifier.
        var sampleStep = Math.Clamp(frame.Height / 1_080, 1, 4);
        var sampleWidth = (region.Width + sampleStep - 1) / sampleStep;
        var sampleHeight = (region.Height + sampleStep - 1) / sampleStep;
        var pixelCount = checked(sampleWidth * sampleHeight);
        var labels = ArrayPool<byte>.Shared.Rent(pixelCount);
        var queue = ArrayPool<int>.Shared.Rent(pixelCount);
        var components = new List<ColorComponent>();
        try
        {
            for (var y = 0; y < sampleHeight; y++)
            {
                var sourceY = region.Y + Math.Min(y * sampleStep, region.Height - 1);
                for (var x = 0; x < sampleWidth; x++)
                {
                    var sourceX = region.X + Math.Min(x * sampleStep, region.Width - 1);
                    var kind = _classifier.ClassifyPixelFast(
                        frame.GetPixel(sourceX, sourceY)).Kind;
                    labels[(y * sampleWidth) + x] = (byte)kind;
                }
            }

            for (var index = 0; index < pixelCount; index++)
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
                    var x = current % sampleWidth;
                    var y = current / sampleWidth;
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

                var width = (maxX - minX + 1) * sampleStep;
                var height = (maxY - minY + 1) * sampleStep;
                var scaledArea = area * sampleStep * sampleStep;
                if (scaledArea >= 20 && width >= 4 && height >= 4)
                {
                    components.Add(new ColorComponent(
                        (TetrominoKind)label,
                        region.X + (minX * sampleStep),
                        region.Y + (minY * sampleStep),
                        width,
                        height,
                        scaledArea));
                }

                void Visit(int x, int y)
                {
                    if ((uint)x >= (uint)sampleWidth || (uint)y >= (uint)sampleHeight)
                    {
                        return;
                    }

                    var neighbor = (y * sampleWidth) + x;
                    if (labels[neighbor] == label)
                    {
                        labels[neighbor] = 0;
                        queue[tail++] = neighbor;
                    }
                }
            }

            return components;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(labels);
            ArrayPool<int>.Shared.Return(queue);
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

    private static (float Left, float CellSize, float EdgeStrength, int SupportedEdges) RefineBoardGrid(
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

        var edgeStrength = 0f;
        var supportedEdges = 0;
        for (var boundary = 0; boundary <= 10; boundary++)
        {
            var x = (int)MathF.Round(bestLeft + (boundary * bestCell));
            if (x >= edgeLeft && x <= edgeRight)
            {
                var strength = edges[x - edgeLeft];
                edgeStrength += strength;
                supportedEdges += strength >= 1f ? 1 : 0;
            }
        }

        return (bestLeft, bestCell, edgeStrength / 11f, supportedEdges);
    }

    private static (float Bottom, float EdgeStrength) FindBoardBottom(
        BgraFrame frame,
        float centerX,
        float cellSize,
        bool verifyLattice = false)
    {
        var left = Math.Clamp((int)MathF.Round(centerX - (5.1f * cellSize)), 0, frame.Width - 1);
        var right = Math.Clamp((int)MathF.Round(centerX + (5.1f * cellSize)), left + 1, frame.Width);
        var predicted = (frame.Height * 0.5f) + (9.45f * cellSize);
        var top = Math.Clamp((int)MathF.Round(predicted - (2.2f * cellSize)), 1, frame.Height - 2);
        var bottom = Math.Clamp((int)MathF.Round(predicted + (2.2f * cellSize)), top + 1, frame.Height - 2);
        var sampleStep = Math.Max(1, (right - left) / 160);
        var bestY = (int)MathF.Round(predicted);
        var bestScore = float.NegativeInfinity;
        var bestEdgeStrength = 0f;
        var candidates = verifyLattice ? new List<(int Bottom, float Edge, float Score)>() : null;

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
            if (normalizedEdge >= 1f)
            {
                candidates?.Add((y + 1, normalizedEdge, score));
            }
            if (score > bestScore)
            {
                bestScore = score;
                bestY = y + 1;
                bestEdgeStrength = normalizedEdge;
            }
        }

        if (candidates is not null)
        {
            // A coloured stack/garbage edge is much brighter than the actual
            // floor. Require the corresponding complete 10x20 lattice before
            // letting brightness select a different row. Bound this refinement
            // independently of frame size and retain the border-only fallback
            // for skins with no visible internal grid.
            var bestLatticeScore = float.NegativeInfinity;
            var sawGrid = false;
            foreach (var candidate in candidates.OrderByDescending(item => item.Score).Take(24))
            {
                var lattice = MeasureBoardLattice(frame, centerX - 5f * cellSize,
                    candidate.Bottom, cellSize);
                sawGrid |= lattice?.HasGrid ?? false;
                if (lattice is not { IsAccepted: true }) continue;
                var score = lattice.Score -
                    0.001f * MathF.Abs(candidate.Bottom - predicted) / MathF.Max(1f, cellSize);
                if (score <= bestLatticeScore) continue;
                bestLatticeScore = score;
                bestY = candidate.Bottom;
                bestEdgeStrength = candidate.Edge;
            }
            // A visible grid with no proven termination is ambiguous, not a
            // border-only skin: do not fall back to a bright stack/footer edge.
            if (sawGrid && float.IsNegativeInfinity(bestLatticeScore)) bestEdgeStrength = 0;
        }

        return (bestY, bestEdgeStrength);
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

    private sealed record SizedComponent(ColorComponent Component, float CellSize)
    {
        internal float CenterX => Component.CenterX;
        internal float CenterY => Component.CenterY;
    }

    private sealed record Sequence(
        ColorComponent[] Components,
        float CellSize,
        float InterceptY,
        float Spacing,
        float Score);

    private sealed record BoardBottomSeed(
        int Left,
        int Bottom,
        int Width,
        float EdgeStrength);

    private sealed record LatticeEvidence(
        int Bottom,
        float Score,
        bool IsAccepted,
        bool HasGrid);
}
