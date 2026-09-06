using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Derives HOLD only from a measured NEXT column belonging to this board.</summary>
internal static class TetrioHoldSlotGeometry
{
    // Supported layout assumption: HOLD and NEXT0 share their cell-relative Y.
    // Other UI arrangements require a separately validated layout profile.
    private const float HoldVerticalOffsetCells = 0f;

    internal static PixelRect? Derive(TetrioScreenLayout layout)
    {
        var cell = layout.CellSize;
        if (!float.IsFinite(cell) || cell < 4 || layout.NextSlots.Count != 5 ||
            !Inside(layout.Board, layout.FrameWidth, layout.FrameHeight) ||
            MathF.Abs(layout.Board.Width / cell - 10) > 0.6f ||
            MathF.Abs(layout.Board.Height / cell - 20) > 0.8f)
            return null;

        var first = layout.NextSlots[0];
        if (first.Width / cell is < 3.8f or > 6f ||
            first.Height / cell is < 1.8f or > 3.4f ||
            !Inside(first, layout.FrameWidth, layout.FrameHeight))
            return null;

        var nextX = first.X + first.Width * 0.5f;
        var nextY = first.Y + first.Height * 0.5f;
        if (MathF.Abs(nextX - (layout.Board.X + 12.85f * cell)) > 1.25f * cell ||
            MathF.Abs(nextY - (layout.Board.Y + 3f * cell)) > 1.5f * cell)
            return null;

        // Integer mirror avoids round-off asymmetry between the two side panels.
        var x = (long)layout.Board.X * 2 + layout.Board.Width - first.X - first.Width;
        var y = (long)first.Y + (int)MathF.Round(HoldVerticalOffsetCells * cell);
        if (x < 0 || x > int.MaxValue || y < 0 || y > int.MaxValue) return null;
        var hold = new PixelRect((int)x, (int)y, first.Width, first.Height);
        if (!Inside(hold, layout.FrameWidth, layout.FrameHeight) || Overlaps(hold, layout.Board))
            return null;

        foreach (var next in layout.NextSlots)
            if (!Inside(next, layout.FrameWidth, layout.FrameHeight) ||
                Overlaps(next, layout.Board) || Overlaps(hold, next)) return null;
        return hold;
    }

    internal static bool IsValid(TetrioScreenLayout layout, PixelRect hold) =>
        Derive(layout) is { } expected && expected == hold;

    private static bool Inside(PixelRect rect, int width, int height) =>
        rect.Width > 0 && rect.Height > 0 && rect.X >= 0 && rect.Y >= 0 &&
        (long)rect.X + rect.Width <= width && (long)rect.Y + rect.Height <= height;

    private static bool Overlaps(PixelRect left, PixelRect right) =>
        (long)left.X < (long)right.X + right.Width &&
        (long)right.X < (long)left.X + left.Width &&
        (long)left.Y < (long)right.Y + right.Height &&
        (long)right.Y < (long)left.Y + left.Height;
}
