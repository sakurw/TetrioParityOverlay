using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Ports;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;

/// <summary>Immutable synthetic pixels, using the real skin and shared Core geometry.</summary>
internal sealed class HoldVisionFixture
{
    internal const int Width = 1280, Height = 720, Cell = 20;
    internal static readonly CellKind[] ExpectedNext = [CellKind.S, CellKind.O, CellKind.Z, CellKind.I, CellKind.T];
    private static readonly Bgra32 Background = Bgra32.FromRgba(17, 20, 25);

    internal HoldVisionFixture(HoldVisionSkin skin, CellKind? held, float brightness, bool achromatic = false)
    {
        Id = held is { } piece ? $"{piece}-{(int)MathF.Round(brightness * 100)}pct{(achromatic ? "-gray" : "")}" : "empty";
        Held = held; Brightness = brightness; Achromatic = achromatic; Profile = skin.Profile;
        Pixels = new byte[Width * Height * 4];
        var slots = Enumerable.Range(0, 5).Select(index => new PixelRect(627, 154 + index * 60, 100, 51)).ToArray();
        var layout = new TetrioScreenLayout(Width, Height, Cell, new(420, 120, 200, 400), slots, 0.98f);
        Layout = layout with { HoldSlot = TetrioHoldSlotGeometry.Derive(layout) };
        if (Layout.HoldSlot is null) throw new InvalidOperationException("The shared HOLD geometry rejected the fixture.");
        Fill(new(0, 0, Width, Height), Background);
        Fill(Layout.Board, Bgra32.FromRgba(12, 10, 10));
        Fill(new(Layout.Board.X - 2, Layout.Board.Bottom - 1, Layout.Board.Width + 4, 2), Bgra32.FromRgba(220, 220, 220));
        // Three cells of each color: no complete grounded same-color tetromino
        // can be mistaken for an active==ghost bootstrap hypothesis. The real
        // board recognizer can establish consensus without fabricated CURRENT.
        ExpectedBoard = BoardSnapshot.FromBottomRows("IJLOSTZ...", "JLOSTZI...", "LOSTZIJ...");
        for (var y = 0; y < 20; y++)
        for (var x = 0; x < 10; x++)
            if (ExpectedBoard[x, y] != CellKind.Empty)
                Fill(new(Layout.Board.X + x * Cell + 1, Layout.Board.Bottom - (y + 1) * Cell + 1, Cell - 2, Cell - 2),
                    skin.Colors[ExpectedBoard[x, y]]);
        for (var index = 0; index < ExpectedNext.Length; index++)
            DrawPiece(Layout.NextSlots[index], ExpectedNext[index], skin.Colors[ExpectedNext[index]]);
        if (held is { } kind)
        {
            var color = skin.Colors[kind];
            if (achromatic)
            {
                var gray = (byte)((77 * color.R + 150 * color.G + 29 * color.B) >> 8);
                color = Bgra32.FromRgba(gray, gray, gray);
            }
            DrawPiece(Layout.HoldSlot.Value, kind, Bgra32.FromRgba(
                (byte)MathF.Round(color.R * brightness), (byte)MathF.Round(color.G * brightness), (byte)MathF.Round(color.B * brightness)));
        }
        PixelSha256 = Convert.ToHexString(SHA256.HashData(Pixels));
    }

    internal string Id { get; }
    internal CellKind? Held { get; }
    internal float Brightness { get; }
    internal bool Achromatic { get; }
    internal MinoColorProfile Profile { get; }
    internal byte[] Pixels { get; }
    internal string PixelSha256 { get; }
    internal TetrioScreenLayout Layout { get; }
    internal BoardSnapshot ExpectedBoard { get; }
    internal CapturedFrame Frame(long ticks) => new(Pixels, Width, Height, Width * 4, ticks, ticks);
    internal TetrioVisionSessionState CreateState()
    {
        var state = new TetrioVisionSessionState();
        state.SetLayout(Layout);
        return state;
    }
    internal object Receipt() => new { Id, Held, Brightness, Achromatic, PixelSha256, Layout,
        Next = ExpectedNext, BoardRowsBottomUp = Enumerable.Range(0, 20)
            .Select(y => string.Concat(Enumerable.Range(0, 10).Select(x => ExpectedBoard[x, y] == CellKind.Empty ? "." : ExpectedBoard[x, y].ToString()))).ToArray() };

    private void DrawPiece(PixelRect slot, CellKind kind, Bgra32 color)
    {
        var cells = TetrominoGeometry.GetLocalCells(kind, RotationState.Spawn);
        var minX = cells.Min(cell => cell.X); var maxX = cells.Max(cell => cell.X);
        var minY = cells.Min(cell => cell.Y); var maxY = cells.Max(cell => cell.Y);
        var left = slot.X + (slot.Width - (maxX - minX + 1) * Cell) / 2;
        var top = slot.Y + (slot.Height - (maxY - minY + 1) * Cell) / 2;
        foreach (var cell in cells)
            Fill(new(left + (cell.X - minX) * Cell + 1, top + (maxY - cell.Y) * Cell + 1, Cell - 2, Cell - 2), color);
    }
    private void Fill(PixelRect rect, Bgra32 color)
    {
        for (var y = rect.Y; y < rect.Bottom; y++)
        for (var x = rect.X; x < rect.Right; x++)
        {
            var offset = (y * Width + x) * 4;
            Pixels[offset] = color.B; Pixels[offset + 1] = color.G;
            Pixels[offset + 2] = color.R; Pixels[offset + 3] = color.A;
        }
    }
}

internal sealed record HoldVisionSkin(string Path, string AssetSha256, string DecodedBgraSha256,
    MinoColorProfile Profile, IReadOnlyDictionary<CellKind, Bgra32> Colors)
{
    internal static HoldVisionSkin Load()
    {
        string? path = null;
        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        for (var directory = new DirectoryInfo(start); directory is not null; directory = directory.Parent)
        {
            var candidate = System.IO.Path.Combine(directory.FullName, "assets", "skins", "mino_skin.png");
            if (File.Exists(candidate)) { path = candidate; break; }
        }
        if (path is null) throw new FileNotFoundException("Run inside the repository containing assets/skins/mino_skin.png.");
        var png = File.ReadAllBytes(path);
        var pixels = DecodeFixtureRgbaPng(png, out var width, out var height);
        var atlas = new BgraFrame(pixels, width, height, width * 4);
        var profile = MinoSkinProfileBuilder.Build(atlas, MinoSkinLayout.StandardConnected1024,
            new MinoSkinProfileBuilderOptions { ProfileId = System.IO.Path.GetFileName(path) });
        var colors = new Dictionary<CellKind, Bgra32>();
        foreach (var group in MinoSkinLayout.StandardConnected1024.Groups)
            colors.Add(Enum.Parse<CellKind>(group.Kind.ToString()), atlas.GetPixel((group.TileX + 1) * 64 + 32, group.TileY * 64 + 32));
        return new(path, Convert.ToHexString(SHA256.HashData(png)), Convert.ToHexString(SHA256.HashData(pixels)), profile, colors);
    }

    // Fixture adapter only, outside every timed/allocation region. It accepts the
    // checked-in non-interlaced RGBA8 atlas, NOT arbitrary production images.
    private static byte[] DecodeFixtureRgbaPng(byte[] png, out int width, out int height)
    {
        ReadOnlySpan<byte> signature = [137, 80, 78, 71, 13, 10, 26, 10];
        if (png.Length < 33 || !png.AsSpan(0, 8).SequenceEqual(signature)) throw new InvalidDataException("Invalid PNG signature.");
        width = 0; height = 0; var ended = false;
        using var compressed = new MemoryStream();
        for (var offset = 8; offset < png.Length;)
        {
            if (offset > png.Length - 12) throw new InvalidDataException("Truncated PNG chunk.");
            var length = BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(offset, 4));
            if (length < 0 || length > png.Length - offset - 12) throw new InvalidDataException("Invalid PNG chunk length.");
            var type = png.AsSpan(offset + 4, 4); var data = png.AsSpan(offset + 8, length);
            var crc = BinaryPrimitives.ReadUInt32BigEndian(png.AsSpan(offset + 8 + length, 4));
            if (Crc(png.AsSpan(offset + 4, length + 4)) != crc) throw new InvalidDataException("PNG CRC mismatch.");
            if (type.SequenceEqual("IHDR"u8))
            {
                if (offset != 8 || length != 13 || data[8] != 8 || data[9] != 6 || data[10] != 0 || data[11] != 0 || data[12] != 0)
                    throw new InvalidDataException("Fixture requires non-interlaced RGBA8 PNG.");
                width = BinaryPrimitives.ReadInt32BigEndian(data[..4]); height = BinaryPrimitives.ReadInt32BigEndian(data.Slice(4, 4));
                if (width != 1024 || height != 1024) throw new InvalidDataException("Fixture requires the standard 1024 x 1024 atlas.");
            }
            else if (type.SequenceEqual("IDAT"u8)) compressed.Write(data);
            else if (type.SequenceEqual("IEND"u8)) { if (length != 0) throw new InvalidDataException("Invalid IEND."); ended = true; break; }
            offset += length + 12;
        }
        if (!ended || width == 0 || compressed.Length == 0) throw new InvalidDataException("Incomplete PNG.");
        var stride = checked(width * 4); var filtered = new byte[checked((stride + 1) * height)];
        compressed.Position = 0;
        using (var zlib = new ZLibStream(compressed, CompressionMode.Decompress, leaveOpen: true))
        { zlib.ReadExactly(filtered); if (zlib.ReadByte() != -1) throw new InvalidDataException("Unexpected PNG payload length."); }
        var rgba = new byte[checked(stride * height)];
        for (var y = 0; y < height; y++)
        {
            var filter = filtered[y * (stride + 1)];
            for (var x = 0; x < stride; x++)
            {
                var at = y * stride + x;
                var left = x >= 4 ? rgba[at - 4] : 0;
                var up = y > 0 ? rgba[at - stride] : 0;
                var upperLeft = x >= 4 && y > 0 ? rgba[at - stride - 4] : 0;
                var predictor = filter switch { 0 => 0, 1 => left, 2 => up, 3 => (left + up) / 2,
                    4 => Paeth(left, up, upperLeft), _ => throw new InvalidDataException("Unknown PNG filter.") };
                rgba[at] = unchecked((byte)(filtered[y * (stride + 1) + 1 + x] + predictor));
            }
        }
        for (var at = 0; at < rgba.Length; at += 4) (rgba[at], rgba[at + 2]) = (rgba[at + 2], rgba[at]);
        return rgba;
    }
    private static int Paeth(int left, int up, int upperLeft)
    {
        var estimate = left + up - upperLeft;
        var a = Math.Abs(estimate - left); var b = Math.Abs(estimate - up); var c = Math.Abs(estimate - upperLeft);
        return a <= b && a <= c ? left : b <= c ? up : upperLeft;
    }
    private static uint Crc(ReadOnlySpan<byte> data)
    {
        var crc = uint.MaxValue;
        foreach (var value in data)
        {
            crc ^= value;
            for (var bit = 0; bit < 8; bit++) crc = (crc >> 1) ^ ((crc & 1) != 0 ? 0xEDB88320u : 0);
        }
        return ~crc;
    }
}
