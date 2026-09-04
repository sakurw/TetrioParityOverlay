using System.Numerics;

namespace TetrioParity.Search.Bitboards;

/// <summary>
/// Immutable occupancy mask for the complete 10 x 40 TETR.IO playfield.
/// Bits are laid out row-major with y=0 at the floor.
/// </summary>
public readonly struct SearchBitboard : IEquatable<SearchBitboard>
{
    public const int Width = 10;
    public const int Height = 40;
    public const int CellCount = Width * Height;
    public const int WordCount = 7;

    private const ulong RowBits = (1UL << Width) - 1;
    private const ulong LastWordBits = (1UL << (CellCount - (64 * (WordCount - 1)))) - 1;

    private readonly ulong _word0;
    private readonly ulong _word1;
    private readonly ulong _word2;
    private readonly ulong _word3;
    private readonly ulong _word4;
    private readonly ulong _word5;
    private readonly ulong _word6;

    private SearchBitboard(
        ulong word0,
        ulong word1,
        ulong word2,
        ulong word3,
        ulong word4,
        ulong word5,
        ulong word6)
    {
        _word0 = word0;
        _word1 = word1;
        _word2 = word2;
        _word3 = word3;
        _word4 = word4;
        _word5 = word5;
        _word6 = word6 & LastWordBits;
    }

    public static SearchBitboard Empty => default;

    public int OccupiedCount =>
        BitOperations.PopCount(_word0) +
        BitOperations.PopCount(_word1) +
        BitOperations.PopCount(_word2) +
        BitOperations.PopCount(_word3) +
        BitOperations.PopCount(_word4) +
        BitOperations.PopCount(_word5) +
        BitOperations.PopCount(_word6);

    /// <summary>A deterministic content hash suitable for in-process search keys.</summary>
    public ulong StableHash64
    {
        get
        {
            const ulong offsetBasis = 14695981039346656037UL;
            const ulong prime = 1099511628211UL;
            var hash = offsetBasis;
            for (var index = 0; index < WordCount; index++)
            {
                hash ^= GetWord(index);
                hash *= prime;
            }

            return hash;
        }
    }

    public bool IsOccupied(int x, int y)
    {
        var bitIndex = GetBitIndex(x, y);
        return (GetWord(bitIndex >> 6) & (1UL << (bitIndex & 63))) != 0;
    }

    public SearchBitboard WithCell(int x, int y, bool occupied = true)
    {
        var bitIndex = GetBitIndex(x, y);
        var wordIndex = bitIndex >> 6;
        var bit = 1UL << (bitIndex & 63);
        var current = GetWord(wordIndex);
        var updated = occupied ? current | bit : current & ~bit;
        return current == updated ? this : WithWord(wordIndex, updated);
    }

    public ushort GetRowMask(int y)
    {
        ValidateRow(y);
        var bitIndex = y * Width;
        var wordIndex = bitIndex >> 6;
        var shift = bitIndex & 63;
        var row = GetWord(wordIndex) >> shift;
        if (shift > 64 - Width && wordIndex + 1 < WordCount)
        {
            row |= GetWord(wordIndex + 1) << (64 - shift);
        }

        return (ushort)(row & RowBits);
    }

    public bool IsRowFull(int y) => GetRowMask(y) == RowBits;

    public bool Intersects(SearchBitboard other) =>
        ((_word0 & other._word0) |
         (_word1 & other._word1) |
         (_word2 & other._word2) |
         (_word3 & other._word3) |
         (_word4 & other._word4) |
         (_word5 & other._word5) |
         (_word6 & other._word6)) != 0;

    public bool ContainsAll(SearchBitboard other) => (this & other) == other;

    public IReadOnlyList<SearchCell> GetOccupiedCells()
    {
        var cells = new SearchCell[OccupiedCount];
        var target = 0;
        for (var wordIndex = 0; wordIndex < WordCount; wordIndex++)
        {
            var word = GetWord(wordIndex);
            while (word != 0)
            {
                var bitInWord = BitOperations.TrailingZeroCount(word);
                var bitIndex = (wordIndex * 64) + bitInWord;
                if (bitIndex < CellCount)
                {
                    cells[target++] = new SearchCell(bitIndex % Width, bitIndex / Width);
                }

                word &= word - 1;
            }
        }

        return Array.AsReadOnly(cells);
    }

    public void CopyWordsTo(Span<ulong> destination)
    {
        if (destination.Length < WordCount)
        {
            throw new ArgumentException($"At least {WordCount} words are required.", nameof(destination));
        }

        for (var index = 0; index < WordCount; index++)
        {
            destination[index] = GetWord(index);
        }
    }

    public static SearchBitboard operator |(SearchBitboard left, SearchBitboard right) => new(
        left._word0 | right._word0,
        left._word1 | right._word1,
        left._word2 | right._word2,
        left._word3 | right._word3,
        left._word4 | right._word4,
        left._word5 | right._word5,
        left._word6 | right._word6);

    public static SearchBitboard operator &(SearchBitboard left, SearchBitboard right) => new(
        left._word0 & right._word0,
        left._word1 & right._word1,
        left._word2 & right._word2,
        left._word3 & right._word3,
        left._word4 & right._word4,
        left._word5 & right._word5,
        left._word6 & right._word6);

    public static SearchBitboard operator ^(SearchBitboard left, SearchBitboard right) => new(
        left._word0 ^ right._word0,
        left._word1 ^ right._word1,
        left._word2 ^ right._word2,
        left._word3 ^ right._word3,
        left._word4 ^ right._word4,
        left._word5 ^ right._word5,
        left._word6 ^ right._word6);

    public static SearchBitboard operator ~(SearchBitboard value) => new(
        ~value._word0,
        ~value._word1,
        ~value._word2,
        ~value._word3,
        ~value._word4,
        ~value._word5,
        ~value._word6);

    public bool Equals(SearchBitboard other) =>
        _word0 == other._word0 &&
        _word1 == other._word1 &&
        _word2 == other._word2 &&
        _word3 == other._word3 &&
        _word4 == other._word4 &&
        _word5 == other._word5 &&
        _word6 == other._word6;

    public override bool Equals(object? obj) => obj is SearchBitboard other && Equals(other);

    public override int GetHashCode()
    {
        var hash = StableHash64;
        return HashCode.Combine((int)hash, (int)(hash >> 32));
    }

    public static bool operator ==(SearchBitboard left, SearchBitboard right) => left.Equals(right);

    public static bool operator !=(SearchBitboard left, SearchBitboard right) => !left.Equals(right);

    private static int GetBitIndex(int x, int y)
    {
        if ((uint)x >= Width)
        {
            throw new ArgumentOutOfRangeException(nameof(x));
        }

        if ((uint)y >= Height)
        {
            throw new ArgumentOutOfRangeException(nameof(y));
        }

        return (y * Width) + x;
    }

    private static void ValidateRow(int y)
    {
        if ((uint)y >= Height)
        {
            throw new ArgumentOutOfRangeException(nameof(y));
        }
    }

    private ulong GetWord(int index) => index switch
    {
        0 => _word0,
        1 => _word1,
        2 => _word2,
        3 => _word3,
        4 => _word4,
        5 => _word5,
        6 => _word6,
        _ => throw new ArgumentOutOfRangeException(nameof(index)),
    };

    private SearchBitboard WithWord(int index, ulong value) => index switch
    {
        0 => new(value, _word1, _word2, _word3, _word4, _word5, _word6),
        1 => new(_word0, value, _word2, _word3, _word4, _word5, _word6),
        2 => new(_word0, _word1, value, _word3, _word4, _word5, _word6),
        3 => new(_word0, _word1, _word2, value, _word4, _word5, _word6),
        4 => new(_word0, _word1, _word2, _word3, value, _word5, _word6),
        5 => new(_word0, _word1, _word2, _word3, _word4, value, _word6),
        6 => new(_word0, _word1, _word2, _word3, _word4, _word5, value),
        _ => throw new ArgumentOutOfRangeException(nameof(index)),
    };
}

public readonly record struct SearchCell(int X, int Y);
