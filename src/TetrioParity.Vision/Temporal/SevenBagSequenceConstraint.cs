namespace TetrioParity.Vision.Temporal;

/// <summary>
/// Optional validator for newly appended NEXT pieces. It starts at an unknown
/// position inside a bag and therefore never assumes an initial bag boundary.
/// Invalid observations leave the existing hypotheses untouched, enabling resync.
/// </summary>
public sealed class SevenBagSequenceConstraint
{
    private const byte FullBag = 0b0111_1111;
    private bool[] _possibleUsedMasks = CreateInitialHypotheses();

    public int HypothesisCount => _possibleUsedMasks.Count(static possible => possible);

    public void Reset() => _possibleUsedMasks = CreateInitialHypotheses();

    public bool IsAllowed(TetrominoKind kind)
    {
        if (!kind.IsPlayable())
        {
            return false;
        }

        var pieceMask = kind.ToMask();
        for (var usedMask = 0; usedMask < FullBag; usedMask++)
        {
            if (_possibleUsedMasks[usedMask] && (usedMask & pieceMask) == 0)
            {
                return true;
            }
        }

        return false;
    }

    public IReadOnlyList<TetrominoKind> AllowedNext()
    {
        var allowed = new List<TetrominoKind>(7);
        foreach (var kind in TetrominoKindExtensions.All)
        {
            if (IsAllowed(kind))
            {
                allowed.Add(kind);
            }
        }

        return allowed;
    }

    public bool TryObserve(TetrominoKind kind)
    {
        if (!kind.IsPlayable())
        {
            return false;
        }

        var pieceMask = kind.ToMask();
        var nextHypotheses = new bool[128];
        var any = false;

        for (var usedMask = 0; usedMask < FullBag; usedMask++)
        {
            if (!_possibleUsedMasks[usedMask] || (usedMask & pieceMask) != 0)
            {
                continue;
            }

            var nextMask = (byte)(usedMask | pieceMask);
            if (nextMask == FullBag)
            {
                nextMask = 0;
            }

            nextHypotheses[nextMask] = true;
            any = true;
        }

        if (any)
        {
            _possibleUsedMasks = nextHypotheses;
        }

        return any;
    }

    private static bool[] CreateInitialHypotheses()
    {
        var hypotheses = new bool[128];
        // Any proper subset can be the already-consumed prefix of an unseen shuffled bag.
        for (var usedMask = 0; usedMask < FullBag; usedMask++)
        {
            hypotheses[usedMask] = true;
        }

        return hypotheses;
    }
}
