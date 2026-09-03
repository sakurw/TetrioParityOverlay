using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

namespace TetrioParity.Tracking;

/// <summary>
/// Evaluates terrain transitions only after the authoritative commit gate has
/// accepted one visual board transition.
/// </summary>
public interface ICommittedTerrainTransitionAnalyzer
{
    /// <summary>
    /// Returns null for commits that do not prove a rotation-ended three-corner
    /// T-spin, and fail-closed telemetry when an eligible spin cannot support a
    /// safe parity conclusion.
    /// </summary>
    TerrainTransitionTelemetry? Analyze(BoardCommitResult commit);
}

/// <summary>
/// Runs every retained T-placement interpretation through one probe pass and,
/// when all probes establish the same event frame, one canonical target pass.
/// </summary>
public sealed class CommittedTerrainTransitionAnalyzer : ICommittedTerrainTransitionAnalyzer
{
    private static readonly IReadOnlyList<ParityFrame> NoTargetFrames =
        Array.Empty<ParityFrame>();

    private readonly IUnifiedTerrainTransitionEngine _engine;
    private readonly IPlacementCandidateConsensusReducer _consensusReducer;

    /// <summary>Creates an analyzer with replaceable pure engine components.</summary>
    public CommittedTerrainTransitionAnalyzer(
        IUnifiedTerrainTransitionEngine? engine = null,
        IPlacementCandidateConsensusReducer? consensusReducer = null)
    {
        _engine = engine ?? new UnifiedTerrainTransitionEngine();
        _consensusReducer = consensusReducer ?? new PlacementCandidateConsensusReducer();
    }

    /// <inheritdoc />
    public TerrainTransitionTelemetry? Analyze(BoardCommitResult commit)
    {
        ArgumentNullException.ThrowIfNull(commit);
        var placements = commit.PlacementTransitions;
        if (!IsEligible(commit, placements))
        {
            return null;
        }

        // Probe all candidates before trusting any cross-candidate boundary.
        // This intentionally ignores the legacy singular PlacementTransition.
        var probes = placements
            .Select(placement => _engine.Analyze(
                new TerrainTransitionRequest(placement, NoTargetFrames)))
            .ToArray();

        var boundaryDiagnostic = ValidateCommitBoundary(commit, placements);
        if (boundaryDiagnostic is not null)
        {
            return Unknown(placements, probes, boundaryDiagnostic);
        }

        if (!TryResolveCommonEventFrame(probes, out var canonicalFrame, out var probeDiagnostic))
        {
            return Unknown(placements, probes, probeDiagnostic);
        }

        var targetFrames = new[] { canonicalFrame };
        var results = placements
            .Select(placement => _engine.Analyze(
                new TerrainTransitionRequest(placement, targetFrames)))
            .ToArray();
        var consensus = _consensusReducer.Reduce(results);
        return new TerrainTransitionTelemetry(
            placements,
            results,
            consensus,
            canonicalFrame);
    }

    private static bool IsEligible(
        BoardCommitResult commit,
        IReadOnlyList<LockedPlacementTransition> placements) =>
        commit.IsCommitted &&
        commit.Board is not null &&
        (commit.Outcome is BoardCommitOutcome.ConfirmedPrediction or
            BoardCommitOutcome.AcceptedLegalRecovery) &&
        placements.Count > 0 &&
        placements.All(IsTSpinPlacement);

    private static bool IsTSpinPlacement(LockedPlacementTransition? placement)
    {
        if (placement is null ||
            placement.Piece != CellKind.T ||
            placement.ClearedRows.Count is < 1 or > 3 ||
            placement.SpinEvidence?.LastSuccessfulActionWasRotation != true ||
            placement.SpinEvidence.IsMini == true ||
            placement.SpinEvidence.FinalRotationQuarterTurns is not { } rotation ||
            !TryFindTPivot(placement.PlacedCells, out var pivot))
        {
            return false;
        }

        var occupiedCorners = 0;
        foreach (var (deltaX, deltaY) in CornerOffsets)
        {
            var x = pivot.X + deltaX;
            var y = pivot.Y + deltaY;
            if (IsOccupiedOrWall(placement.BeforeBoard, x, y))
            {
                occupiedCorners++;
            }
        }

        if (occupiedCorners < 3)
        {
            return false;
        }

        var frontCorners = GetFrontCornerOffsets(rotation);
        var occupiedFrontCorners = frontCorners.Count(offset =>
            IsOccupiedOrWall(
                placement.BeforeBoard,
                pivot.X + offset.X,
                pivot.Y + offset.Y));

        // TETR.IO's 2-corner rule: both facing corners make a full T-spin.
        // The fifth SRS kick (zero-based index 4) upgrades the otherwise-mini
        // result to a full spin.
        return occupiedFrontCorners == 2 ||
               placement.SpinEvidence.KickIndex == 4;
    }

    private static bool IsOccupiedOrWall(BoardSnapshot board, int x, int y) =>
        x < 0 || x >= board.Width ||
        y < 0 || y >= board.Height ||
        board.IsOccupied(x, y);

    private static (int X, int Y)[] GetFrontCornerOffsets(int quarterTurns) =>
        (((quarterTurns % 4) + 4) % 4) switch
        {
            0 => [(-1, 1), (1, 1)],
            1 => [(1, 1), (1, -1)],
            2 => [(-1, -1), (1, -1)],
            3 => [(-1, 1), (-1, -1)],
            _ => throw new UnreachableException(),
        };

    private static bool TryFindTPivot(
        IReadOnlyList<CoreGridPoint> cells,
        out CoreGridPoint pivot)
    {
        foreach (var candidate in cells)
        {
            var adjacent = cells.Count(other =>
                other != candidate &&
                Math.Abs(other.X - candidate.X) +
                Math.Abs(other.Y - candidate.Y) == 1);
            if (adjacent == 3)
            {
                pivot = candidate;
                return true;
            }
        }

        pivot = default;
        return false;
    }

    private static readonly (int X, int Y)[] CornerOffsets =
        [(-1, -1), (1, -1), (-1, 1), (1, 1)];

    private static string? ValidateCommitBoundary(
        BoardCommitResult commit,
        IReadOnlyList<LockedPlacementTransition> placements)
    {
        var committedBoard = commit.Board!;
        if (placements.Any(placement =>
                !OccupancyEquals(placement.AfterBoard, committedBoard)))
        {
            return "A placement post-board does not match the committed board occupancy.";
        }

        var committedClears = NormalizeRows(commit.ClearedRowsBeforeCollapse);
        if (placements.Any(placement =>
                !NormalizeRows(placement.ClearedRows).SequenceEqual(committedClears)))
        {
            return "A placement clear-row set does not match the committed clear rows.";
        }

        var firstBefore = placements[0].BeforeBoard;
        if (placements.Skip(1).Any(placement =>
                !OccupancyEquals(placement.BeforeBoard, firstBefore)))
        {
            return "Placement interpretations do not share one before-board occupancy.";
        }

        return null;
    }

    private static bool TryResolveCommonEventFrame(
        IReadOnlyList<TerrainTransitionResult> probes,
        out ParityFrame canonicalFrame,
        out string diagnostic)
    {
        canonicalFrame = default;
        diagnostic = string.Empty;
        if (probes.Any(result =>
                result.ScopeStatus != TransitionScopeStatus.ExactAffine ||
                result.EventFrame is null))
        {
            diagnostic =
                "Every placement candidate must establish an exact event frame before consensus.";
            return false;
        }

        var resolvedFrame = probes[0].EventFrame!.Value;
        if (probes.Skip(1).Any(result => result.EventFrame!.Value != resolvedFrame))
        {
            diagnostic = "Placement candidates do not share one canonical event frame.";
            canonicalFrame = default;
            return false;
        }

        canonicalFrame = resolvedFrame;
        return true;
    }

    private static TerrainTransitionTelemetry Unknown(
        IReadOnlyList<LockedPlacementTransition> placements,
        IReadOnlyList<TerrainTransitionResult> results,
        string diagnostic) =>
        new(
            placements,
            results,
            new TransitionConsensus(
                TransitionConsensusStatus.Unknown,
                null,
                null,
                null,
                diagnostic),
            null);

    private static int[] NormalizeRows(IReadOnlyList<int> rows) =>
        rows.Order().ToArray();

    private static bool OccupancyEquals(BoardSnapshot left, BoardSnapshot right)
    {
        if (left.Width != right.Width || left.Height != right.Height)
        {
            return false;
        }

        for (var y = 0; y < left.Height; y++)
        {
            for (var x = 0; x < left.Width; x++)
            {
                if (left.IsOccupied(x, y) != right.IsOccupied(x, y))
                {
                    return false;
                }
            }
        }

        return true;
    }
}
