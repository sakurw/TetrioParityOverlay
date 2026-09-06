using System.Globalization;
using Microsoft.VisualBasic.FileIO;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Patterns;

public sealed record TfdbPage(int CsvRow, string FumenId, string FumenPage, SearchBoard Board,
    bool HadGarbageCells, string? Rejection);
public sealed record TfdbPageReceipt(int CsvRow, string FumenId, string FumenPage, string Status,
    IReadOnlyList<string> PatternIds);
public sealed record TfdbPatternOrigin(string PatternId, int CsvRow, string FumenId, string FumenPage,
    int SourceOccupiedCells, int MinimizedOccupiedCells, int WindowWidth, int WindowHeight);
public sealed record TfdbImportProgress(int ProcessedRows, int TotalRows, int UniqueBoards, int AddedPatterns);
public sealed record TfdbImportResult(PatternDatabase Database, int SourceRows, int UniqueBoards, int DuplicateBoardRows,
    int InvalidRows, int EmptyBoards, int PreexistingFullRowBoards, int NoImmediateSpinBoards,
    int BoardsWithImmediateSpin, int VerifiedSourceOutcomes, int MinimizationCalls, int CachedSourceShapes, int DuplicateShapeOutcomes,
    int ExistingShapeOutcomes, int RepeatedImportedShapeOutcomes,
    int AddedPatterns, int RowsWithGarbageCells, IReadOnlyList<TfdbPageReceipt> Pages,
    IReadOnlyList<TfdbPatternOrigin> Origins);

/// <summary>TFDB field.string() CSV: top-down 10-column playable field followed by one garbage row at y=-1.</summary>
public static class TfdbPatternImporter
{
    public static IReadOnlyList<TfdbPage> Read(TextReader reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        using var parser = new TextFieldParser(reader) { HasFieldsEnclosedInQuotes = true, TrimWhiteSpace = false };
        parser.SetDelimiters(",");
        var header = parser.ReadFields() ?? throw new InvalidDataException("CSV header is missing.");
        if (header.Length > 64) throw new InvalidDataException("Too many CSV columns.");
        header[0] = header[0].TrimStart('\uFEFF');
        var data = Array.IndexOf(header, "FumenPage01");
        if (data < 0) data = Array.IndexOf(header, "FumenPageCode01");
        var id = Array.IndexOf(header, "FumenId"); var page = Array.IndexOf(header, "FumenPage");
        if (data < 0 || id < 0 || page < 0 || header.Distinct(StringComparer.Ordinal).Count() != header.Length)
            throw new InvalidDataException("CSV needs unique FumenId, FumenPage and FumenPage01 (or FumenPageCode01) columns.");
        var result = new List<TfdbPage>();
        var rowNumber = 1;
        while (!parser.EndOfData)
        {
            if (result.Count >= 100_000) throw new InvalidDataException("At most 100,000 CSV pages are supported.");
            rowNumber++;
            string[]? fields;
            try { fields = parser.ReadFields(); }
            catch (MalformedLineException)
            {
                result.Add(new(rowNumber, "", "", SearchBoard.Empty, false, "MalformedCsv")); continue;
            }
            if (fields is null || fields.Length != header.Length)
            { result.Add(new(rowNumber, "", "", SearchBoard.Empty, false, "WrongColumnCount")); continue; }
            var fumenId = fields[id]; var fumenPage = fields[page]; var bits = fields[data];
            if (!long.TryParse(fumenId, NumberStyles.None, CultureInfo.InvariantCulture, out var numericId) || numericId <= 0 ||
                !int.TryParse(fumenPage, NumberStyles.None, CultureInfo.InvariantCulture, out var numericPage) || numericPage <= 0)
            { result.Add(new(rowNumber, fumenId[..Math.Min(32, fumenId.Length)], fumenPage[..Math.Min(32, fumenPage.Length)],
                SearchBoard.Empty, false, "InvalidIdentity")); continue; }
            if (bits.Length is < 10 or > 410 || bits.Length % 10 != 0 || bits.Any(bit => bit is not ('0' or '1')))
            { result.Add(new(rowNumber, fumenId, fumenPage, SearchBoard.Empty, false, "InvalidBoardBits")); continue; }
            var garbage = bits.AsSpan(bits.Length - 10).Contains('1');
            var playableRows = bits.Length / 10 - 1;
            var mask = SearchBitboard.Empty;
            for (var top = 0; top < playableRows; top++)
            for (var x = 0; x < 10; x++)
                if (bits[top * 10 + x] == '1') mask = mask.WithCell(x, playableRows - 1 - top);
            result.Add(new(rowNumber, fumenId, fumenPage, new(mask), garbage, null));
        }
        return result.AsReadOnly();
    }

    public static TfdbImportResult Import(IReadOnlyList<TfdbPage> pages, PatternDatabase original,
        Action<TfdbImportProgress>? progress = null, CancellationToken token = default)
    {
        ArgumentNullException.ThrowIfNull(pages); ArgumentNullException.ThrowIfNull(original);
        var shapes = original.Patterns.GroupBy(ImmediateTSpinPatternExtractor.ShapeKey, StringComparer.Ordinal)
            .ToDictionary(group => group.Key, group => group.First(), StringComparer.Ordinal);
        var existingAliases = new List<(TSpinConstructionTemplate Shape, TSpinConstructionTemplate Original)>();
        foreach (var pattern in original.Patterns.Where(pattern => pattern.Placements.Count == 0))
        {
            var minimal = ImmediateTSpinPatternExtractor.MinimizeExisting(pattern, token) ?? pattern;
            shapes.TryAdd(ImmediateTSpinPatternExtractor.ShapeKey(minimal), pattern);
            existingAliases.Add((minimal, pattern));
        }
        var additions = new List<TSpinConstructionTemplate>();
        var originalIds = original.Patterns.Select(pattern => pattern.PatternId).ToHashSet(StringComparer.Ordinal);
        var receipts = new List<TfdbPageReceipt>(); var origins = new List<TfdbPatternOrigin>();
        var seen = new Dictionary<SearchBoard, string[]>();
        var minimized = new Dictionary<string, MinimizedTSpinPattern>(StringComparer.Ordinal);
        var duplicateBoards = 0; var invalid = 0; var empty = 0; var full = 0; var noSpin = 0;
        var spinBoards = 0; var outcomes = 0; var duplicateShapes = 0; var garbageRows = 0;
        var existingOutcomes = 0; var repeatedOutcomes = 0;
        var minimizationCalls = 0;
        foreach (var page in pages)
        {
            token.ThrowIfCancellationRequested();
            if (page.HadGarbageCells) garbageRows++;
            string status; string[] ids = [];
            if (page.Rejection is { } error) { invalid++; status = error; }
            else if (seen.TryGetValue(page.Board, out var previous))
            { duplicateBoards++; status = "DuplicateBoard"; ids = previous; }
            else
            {
                if (page.Board.OccupiedCount == 0) { empty++; status = "EmptyBoard"; }
                else if (page.Board.HasFullRows) { full++; status = "PreexistingFullRows"; }
                else
                {
                    var proofs = ImmediateTSpinPatternExtractor.Find(page.Board, token);
                    outcomes += proofs.Count;
                    if (proofs.Count == 0) { noSpin++; status = "NoImmediateLineClearingTSpin"; }
                    else
                    {
                        spinBoards++; status = "VerifiedImmediateTSpin"; var rowIds = new HashSet<string>(StringComparer.Ordinal);
                        foreach (var proof in proofs)
                        {
                            var raw = ImmediateTSpinPatternExtractor.Normalize(proof);
                            var rawKey = ImmediateTSpinPatternExtractor.ShapeKey(raw);
                            if (!minimized.TryGetValue(rawKey, out var minimal))
                            {
                                minimal = ImmediateTSpinPatternExtractor.Minimize(proof, token);
                                minimizationCalls++;
                                // Bound retained proof payload independently of input size.
                                if (minimized.Count < 4096) minimized.Add(rawKey, minimal);
                            }
                            var shape = minimal.Template;
                            var key = ImmediateTSpinPatternExtractor.ShapeKey(shape);
                            var existing = shapes.GetValueOrDefault(key) ??
                                existingAliases.FirstOrDefault(alias => Covers(alias.Shape, shape)).Original;
                            if (existing is not null)
                            {
                                duplicateShapes++;
                                if (originalIds.Contains(existing.PatternId)) existingOutcomes++; else repeatedOutcomes++;
                                rowIds.Add(existing.PatternId); continue;
                            }
                            shapes.Add(key, shape); additions.Add(shape); rowIds.Add(shape.PatternId);
                            origins.Add(new(shape.PatternId, page.CsvRow, page.FumenId, page.FumenPage,
                                minimal.OriginalOccupiedCells, minimal.Proof.Board.OccupiedCount, shape.WindowWidth, shape.WindowHeight));
                        }
                        ids = rowIds.Order(StringComparer.Ordinal).ToArray();
                    }
                }
                seen.Add(page.Board, ids);
            }
            receipts.Add(new(page.CsvRow, page.FumenId, page.FumenPage, status, ids));
            if (receipts.Count % 500 == 0 || receipts.Count == pages.Count)
                progress?.Invoke(new(receipts.Count, pages.Count, seen.Count, additions.Count));
        }
        var database = PatternDatabaseEditor.AddTemplates(original, additions);
        return new(database, pages.Count, seen.Count, duplicateBoards, invalid, empty, full, noSpin,
            spinBoards, outcomes, minimizationCalls, minimized.Count, duplicateShapes, existingOutcomes, repeatedOutcomes, additions.Count, garbageRows,
            receipts.AsReadOnly(), origins.AsReadOnly());
    }

    // A more general existing shape already covers this local condition. Witness
    // alternatives are intentionally not distinct shapes; runtime re-proves them.
    private static bool Covers(TSpinConstructionTemplate existing, TSpinConstructionTemplate candidate)
    {
        foreach (var target in new[] { candidate, PatternNormalizer.ReflectTemplate(candidate) })
        {
            if (existing.Policy != target.Policy || existing.Classification != target.Classification ||
                existing.Terminal.Rotation != target.Terminal.Rotation || !existing.Rules.Equals(target.Rules) ||
                existing.SourceWindowTouchesFloor != target.SourceWindowTouchesFloor) continue;
            var ex = existing.Terminal.OriginX; var ey = existing.Terminal.OriginY;
            var tx = target.Terminal.OriginX; var ty = target.Terminal.OriginY;
            if (!existing.ActualClearRows.Select(row => row - ey).SequenceEqual(target.ActualClearRows.Select(row => row - ty))) continue;
            bool Contains(SearchBitboard required, SearchBitboard actual) => required.GetOccupiedCells().All(cell =>
            {
                var x = cell.X - ex + tx; var y = cell.Y - ey + ty;
                return x is >= 0 and < 10 && y is >= 0 and < 40 && actual.IsOccupied(x, y);
            });
            if (Contains(existing.RequiredExistingSupport, target.RequiredExistingSupport) &&
                Contains(existing.RequiredEmpty, target.RequiredEmpty)) return true;
        }
        return false;
    }
}
