// Contract between the complete T-spin enumerator (the core) and the engine: the core finds everything and tells it as it goes, the engine keeps all of it and the
// view sorts and filters. Rules: ContinuationRulesTable.TetrioCorrected, spawn (3, 20), a piece with a cell at row >= 20 is a dead end.
namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// Rows: 40, bit x, y = 0 at the bottom, no full row. Hold: 0..6 or 7 (empty). HoldUsed: not again for this piece. HoldKnown = false: nobody knows what is in HOLD, no way uses
/// it. Next: the visible pieces, 0..7 of them; nothing after them is ever assumed.
/// </summary>
public sealed record TSpinRoot(ushort[] Rows, byte Current, byte Hold, bool HoldUsed, bool HoldKnown, byte[] Next);

[Flags]
public enum TSpinFacts : byte
{
    None = 0,
    /// <summary>HOLD is pressed somewhere on the way.</summary>
    Hold = 1,
    /// <summary>A placement before the T-spin clears a line.</summary>
    SetupClear = 2,
    /// <summary>A T is one of the placements before the T-spin.</summary>
    SetupT = 4,
    /// <summary>A placement before the T-spin can not be dropped straight down in its rotation.</summary>
    Tuck = 8,
}

/// <summary>
/// The way, one placement in 16 bits, the first one lowest: piece (3), rotation (2), X + 3 (4), Y + 3 (5), HOLD pressed before it (1), clears a line (1). X, Y: origin of the
/// box as in ContinuationMoveGenerator.LocalCells, on the board as it is then. A placement is its four cells: when I, S, Z or O rest on the same cells in several rotations,
/// it has the name of the lowest one in which it can rest there. Nothing of the search has to stay alive to read it.
/// </summary>
public readonly record struct TSpinWay(ulong Low, ulong High)
{
    public const int Most = 8;

    public (int Piece, int Rotation, int X, int Y, bool UsesHold, bool Clears) this[int i]
    {
        get
        {
            var v = (int)((i < 4 ? Low : High) >> 16 * (i & 3) & 0xFFFF);
            return (v & 7, v >> 3 & 3, (v >> 5 & 15) - 3, (v >> 9 & 31) - 3, (v >> 14 & 1) != 0, (v >> 15) != 0);
        }
    }

    public TSpinWay With(int i, int piece, int rotation, int x, int y, bool usesHold, bool clears)
    {
        var v = (ulong)(uint)(piece | rotation << 3 | x + 3 << 5 | y + 3 << 9 | (usesHold ? 1 << 14 : 0) | (clears ? 1 << 15 : 0)) << 16 * (i & 3);
        var keep = ~(0xFFFFUL << 16 * (i & 3));
        return i < 4 ? this with { Low = Low & keep | v } : this with { High = High & keep | v };
    }
}

/// <summary>
/// One T-spin: its slot (the last placement of Way), the first placement, and the facts of one way to it. Kind: 1 mini, 2 full. Lines: 1..3. Placements: the T included.
/// The unit is (first placement with its HOLD, slot, Kind, Lines, Facts): told once, with the fewest placements for exactly these facts. So a filter on any of them loses nothing.
/// </summary>
public readonly record struct TSpinFind(TSpinWay Way, byte Placements, byte Kind, byte Lines, TSpinFacts Facts);

/// <summary>Called by the threads of the core, several at a time; has to be quick and must not block.</summary>
public interface ITSpinSink
{
    /// <summary>New units, in batches: at least every 5 ms while there are any. A unit may come again with fewer placements, never with more.</summary>
    void Found(ReadOnlySpan<TSpinFind> finds);

    /// <summary>Every unit with at most this many placements was told (after the last Found of it). From 1 upwards.</summary>
    void Complete(int placements);
}

/// <summary>What the search may use at this moment; asked by each worker between pieces of work of at most 1 ms.</summary>
public interface ITSpinBudget
{
    /// <summary>Workers that may run now. A worker with a higher number waits (without spinning) until the number rises or the search is cancelled.</summary>
    int Workers { get; }

    /// <summary>Returns when Workers may have changed, or the token is cancelled.</summary>
    void WaitForChange(CancellationToken token);
}

/// <summary>
/// One position at a time. Run returns when every line of the visible pieces was looked at, or `most` placements are complete, or the token is cancelled (within 2 ms; what was
/// told until then stays right). It may take over what it knows when the root is the last one after one more placement, the last one after a HOLD press, or the last one again
/// with larger `most`; it then still tells everything of the new root. Threads: made once by the core, below normal priority, at most `threads`.
/// </summary>
public interface ITSpinCore : IDisposable
{
    /// <returns>Complete up to this many placements.</returns>
    int Run(TSpinRoot root, int most, ITSpinSink sink, ITSpinBudget budget, CancellationToken token);

    /// <summary>Gives memory back down to about this many bytes; between two runs only. In a run the core stays below MaxBytes and rather completes fewer placements.</summary>
    void Trim(long bytes);

    long MaxBytes { get; set; }
}
