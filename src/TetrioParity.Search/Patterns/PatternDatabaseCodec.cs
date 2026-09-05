using System.Buffers;
using System.Diagnostics.CodeAnalysis;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Patterns;

/// <summary>
/// Deterministic, versioned pattern-pack codec. Every length and collection is
/// bounded before allocation and the SHA256 covers the uncompressed payload.
/// </summary>
public static class PatternDatabaseCodec
{
    public const long DefaultMaxPayloadBytes = 256L * 1024 * 1024;
    public const long MaxCompressedBytes = 64L * 1024 * 1024;
    public const int MaxPatternCount = 100_000;
    public const int MaxStringBytes = 4 * 1024;
    public const int MaxWitnessesPerPattern = 64;
    public const int MaxSpinUpgradeRules = 128;

    private const int ContainerVersion = 1;
    private const byte BrotliFlag = 1;
    private static readonly byte[] Magic = Encoding.ASCII.GetBytes("TPDBv001");
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    public static void Write(
        Stream destination,
        PatternDatabase database,
        bool useBrotli = true,
        long maxPayloadBytes = DefaultMaxPayloadBytes)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentNullException.ThrowIfNull(database);
        if (!destination.CanWrite)
            throw new ArgumentException("Destination stream is not writable.", nameof(destination));
        ValidatePayloadLimit(maxPayloadBytes);
        ValidateForWrite(database);

        byte[] payload;
        using (var memory = new MemoryStream())
        using (var bounded = new BoundedWriteStream(memory, maxPayloadBytes))
        using (var writer = new BinaryWriter(bounded, StrictUtf8, leaveOpen: true))
        {
            WritePayload(writer, database);
            writer.Flush();
            payload = memory.ToArray();
        }

        byte[] stored;
        if (useBrotli)
        {
            using var compressed = new MemoryStream();
            using (var boundedCompressed = new BoundedWriteStream(
                       compressed, MaxCompressedBytes))
            using (var brotli = new BrotliStream(
                       boundedCompressed, CompressionLevel.Optimal, leaveOpen: true))
            {
                brotli.Write(payload);
            }
            stored = compressed.ToArray();
            if (stored.LongLength > MaxCompressedBytes)
                throw new InvalidDataException(
                    $"Compressed pattern payload exceeds {MaxCompressedBytes} bytes.");
        }
        else
        {
            stored = payload;
        }

        if (stored.LongLength == 0 || stored.LongLength > maxPayloadBytes)
            throw new InvalidDataException("Stored pattern payload is outside the configured limit.");

        var digest = SHA256.HashData(payload);
        using var header = new BinaryWriter(destination, StrictUtf8, leaveOpen: true);
        header.Write(Magic);
        header.Write(ContainerVersion);
        header.Write(useBrotli ? BrotliFlag : (byte)0);
        header.Write((byte)0);
        header.Write((byte)0);
        header.Write((byte)0);
        header.Write((long)payload.Length);
        header.Write((long)stored.Length);
        header.Write(digest);
        header.Write(stored);
        header.Flush();
    }

    public static PatternDatabase Read(
        Stream source,
        long maxPayloadBytes = DefaultMaxPayloadBytes)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (!source.CanRead)
            throw new ArgumentException("Source stream is not readable.", nameof(source));
        ValidatePayloadLimit(maxPayloadBytes);

        try
        {
            using var reader = new BinaryReader(source, StrictUtf8, leaveOpen: true);
            var magic = ReadExactly(reader, Magic.Length);
            if (!magic.AsSpan().SequenceEqual(Magic))
                throw new InvalidDataException("Pattern database magic is invalid.");
            if (reader.ReadInt32() != ContainerVersion)
                throw new InvalidDataException("Pattern database container version is unsupported.");
            var flags = reader.ReadByte();
            if ((flags & ~BrotliFlag) != 0)
                throw new InvalidDataException("Pattern database flags are unsupported.");
            if (reader.ReadByte() != 0 || reader.ReadByte() != 0 || reader.ReadByte() != 0)
                throw new InvalidDataException("Pattern database reserved header bytes are nonzero.");

            var payloadLength = reader.ReadInt64();
            var storedLength = reader.ReadInt64();
            if (payloadLength <= 0 || payloadLength > maxPayloadBytes ||
                payloadLength > int.MaxValue)
                throw new InvalidDataException("Uncompressed payload length is outside the configured limit.");
            var storedLimit = (flags & BrotliFlag) != 0
                ? Math.Min(maxPayloadBytes, MaxCompressedBytes)
                : maxPayloadBytes;
            if (storedLength <= 0 || storedLength > storedLimit ||
                storedLength > int.MaxValue)
                throw new InvalidDataException("Stored payload length is outside the configured limit.");
            if ((flags & BrotliFlag) == 0 && storedLength != payloadLength)
                throw new InvalidDataException("An uncompressed payload has inconsistent lengths.");

            var expectedDigest = ReadExactly(reader, SHA256.HashSizeInBytes);
            var stored = ReadExactly(reader, checked((int)storedLength));
            if (source.ReadByte() != -1)
                throw new InvalidDataException("Trailing bytes follow the pattern database payload.");

            var payload = (flags & BrotliFlag) != 0
                ? Decompress(stored, payloadLength, maxPayloadBytes)
                : stored;
            var actualDigest = SHA256.HashData(payload);
            if (!CryptographicOperations.FixedTimeEquals(expectedDigest, actualDigest))
                throw new InvalidDataException("Pattern database SHA256 integrity check failed.");

            PatternDatabase database;
            using (var payloadStream = new MemoryStream(payload, writable: false))
            using (var payloadReader = new BinaryReader(
                       payloadStream, StrictUtf8, leaveOpen: true))
            {
                database = ReadPayload(payloadReader);
                if (payloadStream.Position != payloadStream.Length)
                    throw new InvalidDataException("Trailing data exists inside the pattern payload.");
            }
            var checksum = new PatternChecksumMetadata(
                "SHA256", Convert.ToHexString(actualDigest).ToLowerInvariant());
            return database.WithChecksum(checksum);
        }
        catch (InvalidDataException)
        {
            throw;
        }
        catch (EndOfStreamException exception)
        {
            throw new InvalidDataException("Pattern database is truncated.", exception);
        }
        catch (DecoderFallbackException exception)
        {
            throw new InvalidDataException("Pattern database contains invalid UTF-8.", exception);
        }
        catch (Exception exception) when (exception is
                   ArgumentException or
                   ArithmeticException or
                   NotSupportedException)
        {
            throw new InvalidDataException("Pattern database payload is malformed.", exception);
        }
    }

    public static bool TryLoad(
        string path,
        [NotNullWhen(true)] out PatternDatabase? database,
        out string reason,
        long maxPayloadBytes = DefaultMaxPayloadBytes)
    {
        database = null;
        reason = string.Empty;
        try
        {
            using var stream = new FileStream(
                path, FileMode.Open, FileAccess.Read, FileShare.Read);
            database = Read(stream, maxPayloadBytes);
            return true;
        }
        catch (Exception exception) when (exception is
                   IOException or
                   InvalidDataException or
                   UnauthorizedAccessException or
                   ArgumentException or
                   NotSupportedException or
                   CryptographicException)
        {
            reason = exception.Message;
            return false;
        }
    }

    private static byte[] Decompress(
        byte[] stored,
        long declaredLength,
        long maxPayloadBytes)
    {
        if (declaredLength <= 0 || declaredLength > maxPayloadBytes ||
            declaredLength > int.MaxValue)
            throw new InvalidDataException("Brotli payload declaration exceeds its limit.");
        var result = new byte[checked((int)declaredLength)];
        using var decoder = new BrotliDecoder();
        var status = decoder.Decompress(
            stored,
            result,
            out var consumed,
            out var written);
        if (status != OperationStatus.Done ||
            consumed != stored.Length ||
            written != result.Length)
            throw new InvalidDataException(
                "Brotli payload is malformed, trailing, or length-inconsistent.");
        return result;
    }

    private static void WritePayload(BinaryWriter writer, PatternDatabase database)
    {
        writer.Write(database.SchemaVersion);
        WriteString(writer, database.Scope.ScopeId);
        WriteString(writer, database.Scope.Description);
        WriteString(writer, database.Scope.SeedSetChecksum);
        writer.Write(database.Scope.MaxTotalPieces);
        WriteCount(writer, database.Scope.ClearCounts.Count);
        foreach (var clear in database.Scope.ClearCounts)
            writer.Write(clear);
        WriteCount(writer, database.Scope.TerminalOrientations.Count);
        foreach (var orientation in database.Scope.TerminalOrientations)
            writer.Write((byte)orientation);
        writer.Write(database.Scope.MaxWindowWidth);
        writer.Write(database.Scope.MaxWindowHeight);
        WriteRules(writer, database.Scope.Rules);
        writer.Write((byte)database.Scope.Policy);

        WriteString(writer, database.GenerationOptions.GeneratorVersion);
        WriteString(writer, database.GenerationOptions.SourceRevision);
        writer.Write(database.GenerationOptions.MaxVisitedStates);
        writer.Write(database.GenerationOptions.MaxResults);
        WriteBoolean(writer, database.GenerationOptions.NormalizeReflections);
        WriteBoolean(writer, database.PatternScopeComplete);

        WriteCount(writer, database.Patterns.Count);
        foreach (var pattern in database.Patterns)
            WritePattern(writer, pattern);
    }

    private static PatternDatabase ReadPayload(BinaryReader reader)
    {
        var schemaVersion = reader.ReadInt32();
        if (schemaVersion != PatternDatabaseFormat.CurrentSchemaVersion)
            throw new InvalidDataException("Pattern database schema is unsupported.");

        var scopeId = ReadString(reader);
        var description = ReadString(reader);
        var seedChecksum = ReadString(reader);
        var maxTotalPieces = ReadBoundedInt32(reader, 1, 7, "scope max pieces");
        var clearCount = ReadCount(reader, 3, "scope clear-count list");
        var clears = new int[clearCount];
        for (var index = 0; index < clears.Length; index++)
            clears[index] = ReadBoundedInt32(reader, 1, 3, "scope clear count");
        var orientationCount = ReadCount(reader, 4, "scope orientation list");
        var orientations = new RotationState[orientationCount];
        for (var index = 0; index < orientations.Length; index++)
            orientations[index] = ReadEnumByte<RotationState>(reader, "terminal orientation");
        var maxWindowWidth = ReadBoundedInt32(
            reader, 1, SearchBitboard.Width, "scope window width");
        var maxWindowHeight = ReadBoundedInt32(
            reader, 1, SearchBitboard.Height, "scope window height");
        var scopeRules = ReadRules(reader);
        var scopePolicy = ReadEnumByte<ConstructionPolicy>(reader, "scope policy");
        var scope = new PatternGenerationScope(
            scopeId, description, seedChecksum, maxTotalPieces,
            clears, orientations, maxWindowWidth, maxWindowHeight,
            scopeRules, scopePolicy);

        var options = new PatternGenerationOptions(
            ReadString(reader),
            ReadString(reader),
            ReadPositiveInt64(reader, "maximum visited states"),
            ReadBoundedInt32(reader, 1, int.MaxValue, "maximum results"),
            ReadBoolean(reader));
        var scopeComplete = ReadBoolean(reader);

        var patternCount = ReadCount(reader, MaxPatternCount, "pattern list");
        var patterns = new TSpinConstructionTemplate[patternCount];
        for (var index = 0; index < patterns.Length; index++)
            patterns[index] = ReadPattern(reader, schemaVersion);
        return new PatternDatabase(
            schemaVersion, scope, options, scopeComplete, patterns);
    }

    private static void WritePattern(
        BinaryWriter writer,
        TSpinConstructionTemplate pattern)
    {
        writer.Write(pattern.SchemaVersion);
        WriteString(writer, pattern.PatternId);
        writer.Write((byte)pattern.Terminal.Rotation);
        writer.Write(pattern.Terminal.OriginX);
        writer.Write(pattern.Terminal.OriginY);
        WriteCount(writer, pattern.Terminal.FinalRotationWitnesses.Count);
        foreach (var witness in pattern.Terminal.FinalRotationWitnesses)
        {
            writer.Write((byte)witness.FromRotation);
            writer.Write(witness.FromOriginX);
            writer.Write(witness.FromOriginY);
            writer.Write((byte)witness.ToRotation);
            writer.Write(witness.ToOriginX);
            writer.Write(witness.ToOriginY);
            writer.Write((byte)witness.EdgeKind);
            WriteString(writer, witness.MovementProfileId);
            writer.Write(witness.OverallAttemptIndex);
            writer.Write(witness.DirectExcludedIndex ?? -1);
            writer.Write(witness.KickOffsetX);
            writer.Write(witness.KickOffsetY);
        }
        WriteMask(writer, pattern.AddedCells);
        WriteMask(writer, pattern.RequiredExistingSupport);
        WriteMask(writer, pattern.RequiredEmpty);
        writer.Write(pattern.SetupPieces.Packed);
        WriteCount(writer, pattern.Placements.Count);
        foreach (var placement in pattern.Placements)
        {
            writer.Write(placement.OccurrenceIndex);
            writer.Write((byte)placement.Piece);
            writer.Write((byte)placement.Rotation);
            writer.Write(placement.OriginX);
            writer.Write(placement.OriginY);
            WriteBoolean(writer, placement.IsParking);
        }
        WriteCount(writer, pattern.SupportOrder.Dependencies.Count);
        foreach (var dependency in pattern.SupportOrder.Dependencies)
        {
            writer.Write(dependency.BeforePlacementIndex);
            writer.Write(dependency.AfterPlacementIndex);
        }
        WriteCount(writer, pattern.ActualClearRows.Count);
        foreach (var row in pattern.ActualClearRows)
            writer.Write(row);
        writer.Write((byte)pattern.Classification);
        writer.Write((byte)pattern.Policy);
        writer.Write(pattern.WindowWidth);
        writer.Write(pattern.WindowHeight);
        WriteBoolean(writer, pattern.SourceWindowTouchesFloor);
        WriteRules(writer, pattern.Rules);
    }

    private static TSpinConstructionTemplate ReadPattern(
        BinaryReader reader,
        int databaseSchema)
    {
        var schema = reader.ReadInt32();
        if (schema != databaseSchema || schema != PatternDatabaseFormat.CurrentSchemaVersion)
            throw new InvalidDataException("Pattern schema does not match the database schema.");
        var id = ReadString(reader);
        if (!IsSha256Hex(id))
            throw new InvalidDataException("PatternId is not a lowercase SHA256 digest.");
        var terminalRotation = ReadEnumByte<RotationState>(reader, "terminal rotation");
        var terminalX = reader.ReadInt32();
        var terminalY = reader.ReadInt32();
        var witnessCount = ReadCount(reader, MaxWitnessesPerPattern, "terminal witnesses");
        if (witnessCount == 0)
            throw new InvalidDataException("A pattern requires a final-rotation witness.");
        var witnesses = new NormalizedRotationWitness[witnessCount];
        for (var index = 0; index < witnesses.Length; index++)
        {
            var fromRotation = ReadEnumByte<RotationState>(reader, "witness from rotation");
            var fromX = reader.ReadInt32();
            var fromY = reader.ReadInt32();
            var toRotation = ReadEnumByte<RotationState>(reader, "witness to rotation");
            var toX = reader.ReadInt32();
            var toY = reader.ReadInt32();
            var edge = ReadEnumByte<ReachabilityEdgeKind>(reader, "witness edge");
            var profile = ReadString(reader);
            var overall = ReadBoundedInt32(reader, 0, 127, "witness attempt index");
            var excluded = reader.ReadInt32();
            if (excluded < -1 || excluded > 127)
                throw new InvalidDataException("Witness excluded-kick index is invalid.");
            var kickX = ReadBoundedInt32(reader, -64, 64, "witness kick x");
            var kickY = ReadBoundedInt32(reader, -64, 64, "witness kick y");
            witnesses[index] = new NormalizedRotationWitness(
                fromRotation, fromX, fromY,
                toRotation, toX, toY,
                edge, profile, overall,
                excluded < 0 ? null : excluded,
                kickX, kickY);
        }
        var terminal = new NormalizedTerminalPose(
            terminalRotation, terminalX, terminalY, witnesses);
        var added = ReadMask(reader);
        var support = ReadMask(reader);
        var empty = ReadMask(reader);
        var packed = reader.ReadUInt64();
        ValidatePackedMultiset(packed);
        var setupPieces = new PieceMultiset(packed);
        var placementCount = ReadCount(reader, 6, "normalized placements");
        var placements = new NormalizedPlacement[placementCount];
        for (var index = 0; index < placements.Length; index++)
        {
            placements[index] = new NormalizedPlacement(
                ReadBoundedInt32(reader, 0, 5, "placement occurrence"),
                ReadEnumByte<CellKind>(reader, "placement piece"),
                ReadEnumByte<RotationState>(reader, "placement rotation"),
                reader.ReadInt32(),
                reader.ReadInt32(),
                ReadBoolean(reader));
        }
        var dependencyCount = ReadCount(reader, 36, "support dependencies");
        var dependencies = new SupportDependency[dependencyCount];
        for (var index = 0; index < dependencies.Length; index++)
        {
            dependencies[index] = new SupportDependency(
                reader.ReadInt32(), reader.ReadInt32());
        }
        var supportOrder = new SupportPartialOrder(placementCount, dependencies);
        var clearCount = ReadCount(reader, 3, "actual clear rows");
        var rows = new int[clearCount];
        for (var index = 0; index < rows.Length; index++)
            rows[index] = ReadBoundedInt32(
                reader, 0, SearchBitboard.Height - 1, "actual clear row");
        var classification = ReadEnumByte<TSpinClassification>(
            reader, "T-spin classification");
        var policy = ReadEnumByte<ConstructionPolicy>(reader, "construction policy");
        var width = ReadBoundedInt32(
            reader, 1, SearchBitboard.Width, "pattern window width");
        var height = ReadBoundedInt32(
            reader, 1, SearchBitboard.Height, "pattern window height");
        var touchesFloor = ReadBoolean(reader);
        var rules = ReadRules(reader);
        return new TSpinConstructionTemplate(
            schema, id, terminal, added, support, empty,
            setupPieces, placements, supportOrder, rows,
            classification, policy, width, height, touchesFloor, rules);
    }

    private static void WriteRules(BinaryWriter writer, PatternRuleSignature rules)
    {
        WriteString(writer, rules.MovementProfileId);
        WriteString(writer, rules.KickProviderProfileId);
        writer.Write((byte)rules.KickVariant);
        WriteBoolean(writer, rules.Allow180);
        WriteBoolean(writer, rules.SupportsTetrioSpinRecognition);
        writer.Write(rules.SpawnX);
        writer.Write(rules.SpawnY);
        WriteString(writer, rules.SpinProfileId);
        writer.Write((byte)rules.SpinRecognitionRule);
        writer.Write((byte)rules.MiniPolicy);
        WriteCount(writer, rules.SpinUpgradeRules.Count);
        foreach (var rule in rules.SpinUpgradeRules)
        {
            WriteString(writer, rule.MovementProfileId);
            writer.Write((byte)rule.From);
            writer.Write((byte)rule.To);
            writer.Write(rule.DirectExcludedKickIndex);
            writer.Write(rule.OffsetX);
            writer.Write(rule.OffsetY);
        }
    }

    private static PatternRuleSignature ReadRules(BinaryReader reader)
    {
        var movementId = ReadString(reader);
        var providerId = ReadString(reader);
        var variant = ReadEnumByte<SrsKickVariant>(reader, "SRS kick variant");
        var allow180 = ReadBoolean(reader);
        var recognizes = ReadBoolean(reader);
        var spawnX = ReadBoundedInt32(reader, -64, 64, "spawn x");
        var spawnY = ReadBoundedInt32(reader, -64, 64, "spawn y");
        var spinId = ReadString(reader);
        var recognition = ReadEnumByte<SpinRecognitionRule>(reader, "spin recognition rule");
        var mini = ReadEnumByte<MiniPolicy>(reader, "mini policy");
        var count = ReadCount(reader, MaxSpinUpgradeRules, "spin upgrade rules");
        var upgrades = new PatternSpinUpgradeRule[count];
        for (var index = 0; index < upgrades.Length; index++)
        {
            upgrades[index] = new PatternSpinUpgradeRule(
                ReadString(reader),
                ReadEnumByte<RotationState>(reader, "upgrade from rotation"),
                ReadEnumByte<RotationState>(reader, "upgrade to rotation"),
                ReadBoundedInt32(reader, 0, 127, "upgrade kick index"),
                ReadBoundedInt32(reader, -64, 64, "upgrade x offset"),
                ReadBoundedInt32(reader, -64, 64, "upgrade y offset"));
        }
        return new PatternRuleSignature(
            movementId, providerId, variant, allow180, recognizes,
            spawnX, spawnY,
            spinId, recognition, mini, upgrades);
    }

    private static void WriteMask(BinaryWriter writer, SearchBitboard mask)
    {
        Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
        mask.CopyWordsTo(words);
        foreach (var word in words)
            writer.Write(word);
    }

    private static SearchBitboard ReadMask(BinaryReader reader)
    {
        Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
        for (var index = 0; index < words.Length; index++)
            words[index] = reader.ReadUInt64();
        const ulong validLastWordBits = (1UL << 16) - 1;
        if ((words[^1] & ~validLastWordBits) != 0)
            throw new InvalidDataException("Bitboard contains cells outside 10x40.");
        var result = SearchBitboard.Empty;
        for (var bit = 0; bit < SearchBitboard.CellCount; bit++)
        {
            if ((words[bit >> 6] & (1UL << (bit & 63))) != 0)
                result = result.WithCell(bit % SearchBitboard.Width, bit / SearchBitboard.Width);
        }
        return result;
    }

    private static void ValidateForWrite(PatternDatabase database)
    {
        if (database.SchemaVersion != PatternDatabaseFormat.CurrentSchemaVersion)
            throw new InvalidDataException("Only the current pattern schema can be written.");
        if (database.Patterns.Count > MaxPatternCount)
            throw new InvalidDataException("Pattern count exceeds the codec limit.");
        ValidateString(database.Scope.ScopeId);
        ValidateString(database.Scope.Description);
        ValidateString(database.Scope.SeedSetChecksum);
        ValidateRules(database.Scope.Rules);
        ValidateString(database.GenerationOptions.GeneratorVersion);
        ValidateString(database.GenerationOptions.SourceRevision);
        foreach (var pattern in database.Patterns)
        {
            ValidateString(pattern.PatternId);
            if (pattern.Terminal.FinalRotationWitnesses.Count is 0 or > MaxWitnessesPerPattern)
                throw new InvalidDataException("Terminal witness count exceeds the codec limit.");
            foreach (var witness in pattern.Terminal.FinalRotationWitnesses)
                ValidateString(witness.MovementProfileId);
            if (pattern.Placements.Count > 6 ||
                pattern.SupportOrder.Dependencies.Count > 36)
                throw new InvalidDataException("Pattern construction exceeds codec limits.");
            ValidatePackedMultiset(pattern.SetupPieces.Packed);
            ValidateRules(pattern.Rules);
        }
    }

    private static void ValidateRules(PatternRuleSignature rules)
    {
        ValidateString(rules.MovementProfileId);
        ValidateString(rules.KickProviderProfileId);
        ValidateString(rules.SpinProfileId);
        if (rules.SpinUpgradeRules.Count > MaxSpinUpgradeRules)
            throw new InvalidDataException("Spin-upgrade count exceeds the codec limit.");
        foreach (var rule in rules.SpinUpgradeRules)
            ValidateString(rule.MovementProfileId);
    }

    private static void ValidatePackedMultiset(ulong packed)
    {
        if ((packed >> 28) != 0)
            throw new InvalidDataException("Piece multiset contains unsupported bits.");
        var total = 0;
        for (var slot = 0; slot < 7; slot++)
        {
            var count = (int)((packed >> (slot * 4)) & 15);
            if (count > 6)
                throw new InvalidDataException("Piece multiset count is invalid.");
            total += count;
        }
        if (total > 6)
            throw new InvalidDataException("Piece multiset exceeds six setup pieces.");
    }

    private static void ValidateString(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        if (StrictUtf8.GetByteCount(value) > MaxStringBytes)
            throw new InvalidDataException("A pattern string exceeds the codec limit.");
    }

    private static void WriteString(BinaryWriter writer, string value)
    {
        ValidateString(value);
        var bytes = StrictUtf8.GetBytes(value);
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    private static string ReadString(BinaryReader reader)
    {
        var length = ReadCount(reader, MaxStringBytes, "UTF-8 string");
        return StrictUtf8.GetString(ReadExactly(reader, length));
    }

    private static byte[] ReadExactly(BinaryReader reader, int count)
    {
        var value = reader.ReadBytes(count);
        if (value.Length != count)
            throw new EndOfStreamException();
        return value;
    }

    private static void WriteBoolean(BinaryWriter writer, bool value) =>
        writer.Write(value ? (byte)1 : (byte)0);

    private static bool ReadBoolean(BinaryReader reader) => reader.ReadByte() switch
    {
        0 => false,
        1 => true,
        _ => throw new InvalidDataException("Boolean value is invalid."),
    };

    private static void WriteCount(BinaryWriter writer, int count) => writer.Write(count);

    private static int ReadCount(BinaryReader reader, int maximum, string name) =>
        ReadBoundedInt32(reader, 0, maximum, name);

    private static int ReadBoundedInt32(
        BinaryReader reader,
        int minimum,
        int maximum,
        string name)
    {
        var value = reader.ReadInt32();
        if (value < minimum || value > maximum)
            throw new InvalidDataException($"{name} is outside its allowed range.");
        return value;
    }

    private static long ReadPositiveInt64(BinaryReader reader, string name)
    {
        var value = reader.ReadInt64();
        if (value <= 0)
            throw new InvalidDataException($"{name} must be positive.");
        return value;
    }

    private static T ReadEnumByte<T>(BinaryReader reader, string name)
        where T : struct, Enum
    {
        var value = (T)Enum.ToObject(typeof(T), reader.ReadByte());
        if (!Enum.IsDefined(value))
            throw new InvalidDataException($"{name} is unknown.");
        return value;
    }

    private static bool IsSha256Hex(string value) =>
        value.Length == 64 &&
        value.All(static character =>
            character is >= '0' and <= '9' or >= 'a' and <= 'f');

    private static void ValidatePayloadLimit(long maxPayloadBytes)
    {
        if (maxPayloadBytes <= 0 || maxPayloadBytes > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(maxPayloadBytes));
    }

    private sealed class BoundedWriteStream : Stream
    {
        private readonly Stream _inner;
        private readonly long _limit;

        public BoundedWriteStream(Stream inner, long limit)
        {
            _inner = inner;
            _limit = limit;
        }

        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => _inner.Length;
        public override long Position
        {
            get => _inner.Position;
            set => throw new NotSupportedException();
        }

        public override void Flush() => _inner.Flush();
        public override int Read(byte[] buffer, int offset, int count) =>
            throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) =>
            throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count)
        {
            EnsureCapacity(count);
            _inner.Write(buffer, offset, count);
        }

        public override void Write(ReadOnlySpan<byte> buffer)
        {
            EnsureCapacity(buffer.Length);
            _inner.Write(buffer);
        }

        public override void WriteByte(byte value)
        {
            EnsureCapacity(1);
            _inner.WriteByte(value);
        }

        private void EnsureCapacity(int count)
        {
            if (count < 0 || _inner.Position > _limit - count)
                throw new InvalidDataException("Pattern payload exceeds the configured limit.");
        }
    }
}
