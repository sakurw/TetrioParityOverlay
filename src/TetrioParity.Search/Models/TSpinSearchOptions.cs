namespace TetrioParity.Search.Models;

/// <summary>
/// Defines the bounded construction model. The terminal T counts toward the
/// total, so at most six setup pieces are searched.
/// </summary>
public sealed record TSpinSearchOptions(
    int MaxTotalPieces = 7,
    int ResultLimit = 5,
    bool AllowIntermediateLineClears = false,
    bool RequireConstructionRelevance = true,
    bool IncludeTSpinZeroAsTerminal = false,
    int MinimumLineClearCount = 0)
{
    public const int MinimumTotalPieces = 1;
    public const int MaximumTotalPieces = 7;
    public const int RequiredResultLimit = 5;

    public int MaxSetupPieces => MaxTotalPieces - 1;

    public TSpinSearchOptions Validate()
    {
        if (MaxTotalPieces is < MinimumTotalPieces or > MaximumTotalPieces)
        {
            throw new ArgumentOutOfRangeException(
                nameof(MaxTotalPieces),
                MaxTotalPieces,
                "Total pieces must include the terminal T and be in 1..7.");
        }

        if (ResultLimit != RequiredResultLimit)
        {
            throw new ArgumentOutOfRangeException(
                nameof(ResultLimit),
                ResultLimit,
                "This version certifies exactly five distinct first moves.");
        }

        if (AllowIntermediateLineClears)
        {
            throw new ArgumentException(
                "Intermediate line clears are outside this search model.",
                nameof(AllowIntermediateLineClears));
        }

        if (MinimumLineClearCount is < 0 or > 4)
        {
            throw new ArgumentOutOfRangeException(nameof(MinimumLineClearCount));
        }

        return this;
    }
}
