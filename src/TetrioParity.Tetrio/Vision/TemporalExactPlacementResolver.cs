using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalPlacementEnumeration;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the exact placement resolver stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalExactPlacementResolver
{
    internal static bool TryReconcileExactNoClearSequence(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        IReadOnlyList<TetrominoKind> lockedKinds,
        int placementCount,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen)
    {
        reconciledScreen = [];
        var acceptedOccupied = acceptedScreen.Count(static cell =>
            cell != CellKind.Empty);
        var rawOccupied = rawScreen.Count(static cell =>
            cell != CellKind.Empty);
        if (rawOccupied - acceptedOccupied != placementCount * 4)
        {
            return false;
        }

        var states = new List<CellKind[]>
        {
            (CellKind[])acceptedScreen.Clone(),
        };
        var remainingExpansionBudget = MaxRecoveryStates;
        for (var step = 0; step < placementCount; step++)
        {
            var nextByKey = new Dictionary<string, CellKind[]>(StringComparer.Ordinal);
            foreach (var state in states)
            {
                if (!TryEnumeratePlacementOutcomes(
                        state,
                        lockedKinds[step],
                        recoveryDeadlineTicks,
                        ref remainingExpansionBudget,
                        out var outcomes))
                {
                    return false;
                }

                foreach (var outcome in outcomes)
                {
                    if (outcome.ClearedRows.Length > 0 ||
                        !IsBoardSubsetOfRaw(outcome.Cells, rawScreen))
                    {
                        continue;
                    }

                    nextByKey.TryAdd(SequenceKey(
                        new SequenceCandidate(outcome.Cells, [])), outcome.Cells);
                }
            }

            states = nextByKey.Values.ToList();
            if (states.Count == 0)
            {
                return false;
            }
        }

        var exact = states.FirstOrDefault(candidate =>
            candidate.AsSpan().SequenceEqual(rawScreen));
        if (exact is null)
        {
            return false;
        }

        reconciledScreen = exact;
        return true;
    }

    internal static bool TryReconcileExactSingleNoClearPlacement(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        TetrominoKind lockedKind,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen,
        out IReadOnlyList<VisualPlacementProvenance> placementCandidates)
    {
        reconciledScreen = [];
        placementCandidates = Array.Empty<VisualPlacementProvenance>();
        var acceptedOccupied = acceptedScreen.Count(static cell =>
            cell != CellKind.Empty);
        var rawOccupied = rawScreen.Count(static cell =>
            cell != CellKind.Empty);
        if (rawOccupied - acceptedOccupied != 4)
        {
            return false;
        }

        var acceptedBottom = FlipToBottomOrigin(acceptedScreen);
        var group = new PlacementProvenanceGroup();
        var kinds = lockedKind != TetrominoKind.Unknown && Orientations.ContainsKey(lockedKind)
            ? new[] { lockedKind }
            : TetrominoKindExtensions.All.ToArray();
        foreach (var candidateKind in kinds)
        {
            var orientations = Orientations[candidateKind];
            for (var orientationIndex = 0;
                 orientationIndex < orientations.Length;
                 orientationIndex++)
            {
                var orientation = orientations[orientationIndex];
                var width = orientation.Max(static point => point.X) + 1;
                var height = orientation.Max(static point => point.Y) + 1;
                for (var y = 0; y <= Rows - height; y++)
                {
                    for (var x = 0; x <= Columns - width; x++)
                    {
                        if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
                        {
                            return false;
                        }

                        if (!CanLockAt(acceptedBottom, orientation, x, y))
                        {
                            continue;
                        }

                        var placement = PlaceAndClear(
                            acceptedBottom,
                            orientation,
                            x,
                            y,
                            candidateKind);
                        if (placement.ClearedRows.Length != 0)
                        {
                            continue;
                        }

                        var candidateScreen = FlipToScreenOrigin(placement.Cells);
                        if (!candidateScreen.AsSpan().SequenceEqual(rawScreen))
                        {
                            continue;
                        }

                        group.Add(
                            candidateKind,
                            orientationIndex,
                            x,
                            y,
                            orientation,
                            acceptedBottom,
                            placement.Cells,
                            placement.ClearedRows);
                    }
                }
            }
        }

        placementCandidates = group.Publish();
        if (placementCandidates.Count == 0)
        {
            return false;
        }

        reconciledScreen = (CellKind[])rawScreen.Clone();
        return true;
    }

    internal static bool IsBoardSubsetOfRaw(
        ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw)
    {
        for (var index = 0; index < CellCount; index++)
        {
            if (candidate[index] != CellKind.Empty &&
                candidate[index] != raw[index])
            {
                return false;
            }
        }

        return true;
    }
}
