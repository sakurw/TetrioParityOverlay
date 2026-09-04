using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Goals;

public interface IPieceSpecificLineFillLowerBound
{
    /// <summary>
    /// Returns the exact minimum for a relaxed piece-specific line-cover
    /// problem, or null when even that relaxation cannot cover the cells.
    /// </summary>
    int? Calculate(
        SearchBoard board,
        SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask,
        IReadOnlyList<CellKind> setupPieces);
}

/// <summary>
/// Dynamic program over concrete piece occurrences and their canonical line
/// intersection signatures. Inter-piece overlap is deliberately relaxed, so
/// the result is a safe lower bound for the later exact structural solver.
/// </summary>
public sealed class PieceSpecificLineFillLowerBound : IPieceSpecificLineFillLowerBound
{
    public int? Calculate(
        SearchBoard board,
        SearchBitboard requiredLineMask,
        SearchBitboard forbiddenMask,
        IReadOnlyList<CellKind> setupPieces)
    {
        ArgumentNullException.ThrowIfNull(setupPieces);
        var missing = requiredLineMask & ~board.Occupancy;
        if (missing.OccupiedCount == 0)
        {
            return 0;
        }

        var occupiedOrForbidden = board.Occupancy | forbiddenMask;
        var best = new Dictionary<SearchBitboard, int>
        {
            [SearchBitboard.Empty] = 0,
        };

        foreach (var piece in setupPieces)
        {
            if (!TetrominoGeometry.IsTetromino(piece))
            {
                throw new ArgumentOutOfRangeException(nameof(setupPieces), piece, "Expected tetromino occurrences.");
            }

            var signatures = GenerateSignatures(piece, missing, occupiedOrForbidden);
            var next = new Dictionary<SearchBitboard, int>(best);
            foreach (var state in best)
            {
                foreach (var signature in signatures)
                {
                    var covered = state.Key | signature;
                    var count = state.Value + 1;
                    if (!next.TryGetValue(covered, out var existing) || count < existing)
                    {
                        next[covered] = count;
                    }
                }
            }

            best = next;
        }

        return best.TryGetValue(missing, out var minimum) ? minimum : null;
    }

    private static IReadOnlyList<SearchBitboard> GenerateSignatures(
        CellKind piece,
        SearchBitboard missing,
        SearchBitboard occupiedOrForbidden)
    {
        var signatures = new HashSet<SearchBitboard>();
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var local = TetrominoGeometry.GetLocalCells(piece, rotation);
            var minLocalX = local.Min(static cell => cell.X);
            var maxLocalX = local.Max(static cell => cell.X);
            var minLocalY = local.Min(static cell => cell.Y);
            var maxLocalY = local.Max(static cell => cell.Y);
            for (var originY = -minLocalY;
                 originY <= SearchBitboard.Height - 1 - maxLocalY;
                 originY++)
            {
                for (var originX = -minLocalX;
                     originX <= SearchBitboard.Width - 1 - maxLocalX;
                     originX++)
                {
                    var placement = SearchBitboard.Empty;
                    foreach (var cell in local)
                    {
                        placement = placement.WithCell(
                            originX + cell.X,
                            originY + cell.Y);
                    }

                    if (placement.Intersects(occupiedOrForbidden))
                    {
                        continue;
                    }

                    var signature = placement & missing;
                    if (signature.OccupiedCount != 0)
                    {
                        signatures.Add(signature);
                    }
                }
            }
        }

        return signatures
            .OrderBy(static signature => signature.StableHash64)
            .ToArray();
    }
}
