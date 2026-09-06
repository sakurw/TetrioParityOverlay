using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Patterns;

/// <summary>Human-readable inspection and verified, additive authoring of pattern packs.</summary>
public static class PatternDatabaseEditor
{
    private const long PayloadLimit = 64L * 1024 * 1024;
    private static readonly MovementRuleProfile Movement = MovementRuleProfile.TetrioSrsPlus;
    private static readonly SpinRuleProfile Spin = SpinRuleProfile.TetrioAllMiniPlus;

    public static PatternDatabase Load(string? path)
    {
        using var stream = path is null
            ? typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(PatternDatabaseSource.DefaultEmbeddedResourceName)
                ?? throw new InvalidDataException("内蔵 Pattern DB が見つかりません。")
            : File.OpenRead(path);
        if (stream.CanSeek && stream.Length > PayloadLimit + 64)
            throw new InvalidDataException("Pattern DB は 64 MiB 以下である必要があります。");
        return PatternDatabaseCodec.Read(stream, PayloadLimit);
    }

    public static PatternDatabase CreateEmpty() => new(
        PatternDatabaseFormat.CurrentSchemaVersion,
        new("manual-patterns-v1", "Manually verified patterns; no finite seed grammar completeness claim.",
            Hash("manual-empty-v1"), 1, [1], [RotationState.Spawn], 1, 1,
            PatternRuleSignature.From(Movement, Spin), ConstructionPolicy.StrictRelevant),
        new("manual-editor-v1", "manual", 1, 1), false, []);

    public static TSpinConstructionTemplate CreateFromManual(string boardTopDown, string stepsText,
        ConstructionPolicy policy, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!Enum.IsDefined(policy)) throw new ArgumentOutOfRangeException(nameof(policy));
        var initial = ParseBoard(boardTopDown);
        var steps = ParseSteps(stepsText);
        var parking = steps.Count(step => step.Parking);
        var maximum = policy switch { ConstructionPolicy.ExactOneParking => 1,
            ConstructionPolicy.HeuristicTwoParking => 2, _ => 0 };
        if (parking > maximum)
            throw new ArgumentException($"{policy} では park 指定は最大 {maximum} 個です。");
        // The selected policy is a maximum; the stored proof describes the actual count.
        var actualPolicy = parking switch { 1 => ConstructionPolicy.ExactOneParking,
            2 => ConstructionPolicy.HeuristicTwoParking, _ => ConstructionPolicy.StrictRelevant };
        var board = initial;
        var reachability = new SearchBoardReachableLockEnumerator();
        for (var index = 0; index < steps.Length; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var pose = steps[index].Pose;
            if (!reachability.Enumerate(board, pose.Piece, Movement, cancellationToken).Locks
                .Any(item => SamePose(item.Pose, pose)))
                throw new ArgumentException($"手順 {index + 1}: 指定順で {pose.Piece} {pose.Rotation} {pose.OriginX} {pose.OriginY} に到達して固定できません。");
            if (index == steps.Length - 1) break;
            board = new SearchBoard(board.Occupancy | Mask(pose));
            if (board.HasFullRows)
                throw new ArgumentException($"手順 {index + 1}: 終端 T より前のライン消去は登録できません。");
        }
        var terminal = steps[^1].Pose;
        var simulation = new LockedPlacementSimulator().Simulate(board.ToBoardSnapshot(), CellKind.T,
            terminal.Cells.Select(cell => new GridPoint(cell.X, cell.Y)).ToArray());
        if (!simulation.IsValid || simulation.ClearedRows.Count is < 1 or > 3)
            throw new ArgumentException("最後の T で 1〜3 行が消える必要があります。");
        var plan = new PieceFlowPlan(steps.Select((step, index) =>
            new PieceTurn(index, step.Pose.Piece, PieceFlowHoldAction.None)), steps.Length - 1);
        var templates = steps.Take(steps.Length - 1).Select((step, index) =>
            new PlacedPieceTemplate(new(index, step.Pose.Piece), step.Pose.Rotation,
                step.Pose.OriginX, step.Pose.OriginY)).ToArray();
        var parkingIds = steps.Select((step, index) => (step, index))
            .Where(item => item.step.Parking).Select(item => item.index).ToArray();
        var parkingPieces = PieceMultiset.From(steps.Where(step => step.Parking).Select(step => step.Pose.Piece));
        var carrier = GoalPlanBinding.CreateStructuralPlan(plan, parkingPieces);
        var verifier = new OrderedConstructionVerifier();
        foreach (var structuralGoal in new TerminalTGoalGenerator().GenerateForClearCount(
            initial, carrier, Movement, Spin, simulation.ClearedRows.Count, cancellationToken))
        {
            if (!SamePose(structuralGoal.TerminalT, terminal)) continue;
            var goal = new GoalPlanBinding(structuralGoal.Geometry, [plan], parkingPieces).FullGoal(plan);
            var result = verifier.VerifyWithOptions(initial, goal, templates, plan, Movement, Spin,
                new(ParkingOccurrenceIds: parkingIds), cancellationToken);
            var proof = result.Constructions.FirstOrDefault(candidate =>
                candidate.TerminalKind == OrderedTerminalKind.PlannedGoal &&
                SamePose(candidate.TerminalPose, terminal) && candidate.BeforeTerminalBoard == board &&
                candidate.Simulation.ClearedRows.SequenceEqual(simulation.ClearedRows));
            if (proof is null) continue;
            // Ordered verification merges equivalent prefixes and non-T pose labels.
            // Every input pose was independently proved, in input order, above.
            var exactSteps = steps.Select((step, index) => new OrderedPlacementStep(index,
                PieceFlowHoldAction.None, step.Pose, index < templates.Length ? templates[index] : null)
                { IsParking = step.Parking }).ToArray();
            var exact = new VerifiedOrderedConstruction(OrderedTerminalKind.PlannedGoal, goal,
                exactSteps, board, proof.Routes, simulation);
            return PatternNormalizer.FromVerified(initial, exact, Movement, Spin, actualPolicy);
        }
        throw new ArgumentException("指定配置の回転終端 T-Spin、構造条件、または関連性を証明できません。不要な setup は park を付け、許可するポリシーを選択してください。座標と終端姿勢も確認してください。");
    }

    public static PatternDatabase AddTemplates(PatternDatabase database,
        IEnumerable<TSpinConstructionTemplate> templates)
    {
        ArgumentNullException.ThrowIfNull(database);
        ArgumentNullException.ThrowIfNull(templates);
        var merged = database.Patterns.ToDictionary(pattern => pattern.PatternId, StringComparer.Ordinal);
        foreach (var pattern in templates)
        {
            ArgumentNullException.ThrowIfNull(pattern);
            if (pattern.SchemaVersion != database.SchemaVersion || !pattern.Rules.Equals(database.Scope.Rules))
                throw new ArgumentException("追加パターンの schema または移動・spin 規則が DB と一致しません。");
            merged.TryAdd(pattern.PatternId, pattern);
            if (merged.Count > PatternDatabaseCodec.MaxPatternCount)
                throw new ArgumentException("Pattern DB は最大 100,000 件です。");
        }
        if (merged.Count == database.Patterns.Count) return database;
        var all = merged.Values.ToArray();
        var scope = new PatternGenerationScope("manual-patterns-v1",
            "Union of imported and manually verified templates; no seed grammar completeness claim. " +
            "SeedSetChecksum is an editor provenance digest, not an exhaustive seed set.",
            Hash(database.Scope.SeedSetChecksum + "\n" + string.Join('\n', merged.Keys.Order(StringComparer.Ordinal))),
            all.Max(pattern => pattern.Placements.Count + 1), all.Select(pattern => pattern.ClearCount),
            all.Select(pattern => pattern.Terminal.Rotation), all.Max(pattern => pattern.WindowWidth),
            all.Max(pattern => pattern.WindowHeight), database.Scope.Rules,
            all.Max(pattern => pattern.Policy));
        return new(database.SchemaVersion, scope,
            new("manual-editor-v1", "manual", 1, all.Length), false, all);
    }

    /// <summary>Inspection JSON, not an unchecked import format. Coordinates are normalized.</summary>
    public static string ExportJson(PatternDatabase database)
    {
        ArgumentNullException.ThrowIfNull(database);
        var options = new JsonSerializerOptions { WriteIndented = true };
        options.Converters.Add(new JsonStringEnumConverter());
        return JsonSerializer.Serialize(new
        {
            Format = "Pattern DB inspection v1 (read-only; not a manual-input roundtrip)",
            Coordinates = "Normalized local coordinates; x grows right, y grows up; mask rows are y=39..0.",
            database.SchemaVersion, database.Scope, database.GenerationOptions,
            database.PatternScopeComplete, database.Checksum, PatternCount = database.Patterns.Count,
            Patterns = database.Patterns.Select(pattern => new
            {
                pattern.PatternId, pattern.SchemaVersion, pattern.Policy, pattern.Classification,
                pattern.ClearCount, pattern.ActualClearRows, pattern.WindowWidth, pattern.WindowHeight,
                pattern.SourceWindowTouchesFloor, pattern.Rules,
                Terminal = new { Piece = "T", pattern.Terminal.Rotation, pattern.Terminal.OriginX,
                    pattern.Terminal.OriginY, pattern.Terminal.FinalRotationWitnesses,
                    Mask = DescribeMask(pattern.Terminal.Mask) },
                SetupPieces = Enum.GetValues<CellKind>().Where(TetrominoGeometry.IsTetromino)
                    .ToDictionary(piece => piece.ToString(), piece => pattern.SetupPieces.Get(piece)),
                // Canonical placements are a set, not a playback order. SupportOrder is partial.
                Placements = pattern.Placements.Select(placement => new { placement.OccurrenceIndex,
                    placement.Piece, placement.Rotation, placement.OriginX, placement.OriginY,
                    placement.IsParking, Mask = DescribeMask(placement.Mask) }),
                pattern.SupportOrder,
                AddedCells = DescribeMask(pattern.AddedCells),
                RequiredExistingSupport = DescribeMask(pattern.RequiredExistingSupport),
                RequiredEmpty = DescribeMask(pattern.RequiredEmpty),
            }),
        }, options);
    }

    public static void Save(PatternDatabase database, string path, bool overwrite = false)
    {
        ArgumentNullException.ThrowIfNull(database);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var target = Path.GetFullPath(path);
        if (!overwrite && File.Exists(target)) throw new IOException("保存先は既に存在します。上書きを明示するか別名で保存してください。");
        using var encoded = new MemoryStream();
        PatternDatabaseCodec.Write(encoded, database, maxPayloadBytes: PayloadLimit);
        encoded.Position = 0;
        _ = PatternDatabaseCodec.Read(encoded, PayloadLimit);
        var temporary = Path.Combine(Path.GetDirectoryName(target)!, ".pattern-" + Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            using (var output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                encoded.Position = 0;
                encoded.CopyTo(output);
                output.Flush(flushToDisk: true);
            }
            if (overwrite && File.Exists(target)) File.Replace(temporary, target, null);
            else File.Move(temporary, target, overwrite: false);
        }
        finally { if (File.Exists(temporary)) File.Delete(temporary); }
    }

    private static SearchBoard ParseBoard(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > 4096) throw new ArgumentException("盤面入力が長すぎます。");
        var rows = text.Trim('\r', '\n').Replace("\r\n", "\n").Split('\n');
        if (rows.Length is < 1 or > 40 || rows.Any(row => row.Length != 10 || row.Any(cell => cell is not ('#' or '.'))))
            throw new ArgumentException("盤面は上から下へ 1〜40 行、各行 10 文字で #（既存）と .（空）を指定してください。");
        var board = SearchBoard.Empty;
        for (var row = 0; row < rows.Length; row++)
        for (var x = 0; x < 10; x++)
            if (rows[row][x] == '#') board = board.WithCell(x, rows.Length - row - 1);
        if (board.HasFullRows) throw new ArgumentException("初期盤面に既に埋まった行があります。");
        return board;
    }

    private static ManualStep[] ParseSteps(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > 4096) throw new ArgumentException("手順入力が長すぎます。");
        var lines = text.Trim().Replace("\r\n", "\n").Split('\n');
        if (lines.Length is < 1 or > 7) throw new ArgumentException("手順は終端 T を含め 1〜7 行です。");
        var result = new ManualStep[lines.Length];
        for (var index = 0; index < lines.Length; index++)
        {
            var parts = lines[index].Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length is < 4 or > 5 ||
                !Enum.GetNames<CellKind>().Contains(parts[0], StringComparer.OrdinalIgnoreCase) ||
                !Enum.TryParse<CellKind>(parts[0], true, out var piece) || !TetrominoGeometry.IsTetromino(piece) ||
                !Enum.GetNames<RotationState>().Contains(parts[1], StringComparer.OrdinalIgnoreCase) ||
                !Enum.TryParse<RotationState>(parts[1], true, out var rotation) ||
                !int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out var x) ||
                !int.TryParse(parts[3], NumberStyles.Integer, CultureInfo.InvariantCulture, out var y) ||
                x is < -4 or > 10 || y is < -4 or > 40 ||
                parts.Length == 5 && !parts[4].Equals("park", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException($"手順 {index + 1}: ミノ 回転 原点X 原点Y [park] の形式で入力してください。例: T Reverse 6 0");
            var pose = TetrominoGeometry.CreatePose(piece, rotation, x, y);
            if (pose.Cells.Any(cell => cell.X is < 0 or >= 10 || cell.Y is < 0 or >= 40))
                throw new ArgumentException($"手順 {index + 1}: ミノのセルが 10×40 の盤面外です。");
            result[index] = new(pose, parts.Length == 5);
        }
        if (result[^1].Pose.Piece != CellKind.T || result[^1].Parking)
            throw new ArgumentException("最後の手順は park を付けない T にしてください。");
        return result;
    }

    private static object DescribeMask(SearchBitboard mask) => new
    {
        RowsTopDown = Enumerable.Range(0, 40).Reverse().Select(y =>
            string.Concat(Enumerable.Range(0, 10).Select(x => mask.IsOccupied(x, y) ? '#' : '.'))).ToArray(),
        OccupiedCells = mask.GetOccupiedCells().Select(cell => new { cell.X, cell.Y }).ToArray(),
    };
    private static SearchBitboard Mask(PlacementPoseEvidence pose)
    {
        var mask = SearchBitboard.Empty;
        foreach (var cell in pose.Cells) mask = mask.WithCell(cell.X, cell.Y);
        return mask;
    }
    private static bool SamePose(PlacementPoseEvidence left, PlacementPoseEvidence right) =>
        left.Piece == right.Piece && left.Rotation == right.Rotation &&
        left.OriginX == right.OriginX && left.OriginY == right.OriginY;
    private static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    private sealed record ManualStep(PlacementPoseEvidence Pose, bool Parking);
}
