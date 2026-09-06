using System.Diagnostics;
using System.Globalization;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Heuristics;

/// <summary>Canonical request/plan/goal identity and deterministic restart tickets.</summary>
internal static class HeuristicPortfolioIdentity
{
    internal static ulong DeriveRootSeed(
        GoalDirectedSearchRequest request,
        ulong salt)
    {
        var hash = new StableHasher();
        hash.Add("TetrioParity.HeuristicPortfolio.v1");
        hash.Add(request.InitialBoard.Occupancy);
        hash.Add(request.PieceFlow.CurrentPiece);
        hash.Add(request.PieceFlow.NextQueue.Count);
        foreach (var piece in request.PieceFlow.NextQueue) hash.Add((int)piece);
        hash.Add((int)request.PieceFlow.HoldKnowledge);
        hash.Add(request.PieceFlow.HeldPiece);
        hash.Add(request.PieceFlow.HoldAvailable);
        hash.Add(request.MovementRules.Id);
        hash.Add(request.MovementRules.KickProvider.ProfileId);
        hash.Add(request.MovementRules.Allow180);
        hash.Add(request.MovementRules.SupportsTetrioSpinRecognition);
        hash.Add(TetrominoGeometry.SpawnX);
        hash.Add(TetrominoGeometry.SpawnY);
        foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
        foreach (var from in Enum.GetValues<RotationState>())
        foreach (var to in Enum.GetValues<RotationState>())
        {
            if (from == to) continue;
            hash.Add((int)piece);
            hash.Add((int)from);
            hash.Add((int)to);
            var attempts = request.MovementRules.KickProvider.GetKickAttempts(
                piece,
                from,
                to);
            if (attempts is null)
                throw new NotSupportedException("A kick provider returned a null table.");
            hash.Add(attempts.Count);
            foreach (var attempt in attempts)
            {
                hash.Add(attempt.Offset.X);
                hash.Add(attempt.Offset.Y);
                hash.Add(attempt.OverallAttemptIndex);
                hash.Add(attempt.DirectExcludedIndex);
            }
        }
        hash.Add(request.SpinRules.Id);
        hash.Add((int)request.SpinRules.RecognitionRule);
        hash.Add((int)request.SpinRules.MiniPolicy);
        var upgrades = request.SpinRules.UpgradeRules
            .Select(static rule => rule is null
                ? "<null>"
                : string.Join(
                    ":",
                    rule.MovementProfileId,
                    ((int)rule.Transition.From).ToString(CultureInfo.InvariantCulture),
                    ((int)rule.Transition.To).ToString(CultureInfo.InvariantCulture),
                    rule.DirectExcludedKickIndex.ToString(CultureInfo.InvariantCulture),
                    rule.RequiredOffset.X.ToString(CultureInfo.InvariantCulture),
                    rule.RequiredOffset.Y.ToString(CultureInfo.InvariantCulture)))
            .Order(StringComparer.Ordinal)
            .ToArray();
        hash.Add(upgrades.Length);
        foreach (var upgrade in upgrades) hash.Add(upgrade);
        hash.Add(request.SearchOptions.MaxTotalPieces);
        hash.Add(request.SearchOptions.ResultLimit);
        hash.Add(request.SearchOptions.AllowIntermediateLineClears);
        hash.Add(request.SearchOptions.RequireConstructionRelevance);
        hash.Add(request.SearchOptions.IncludeTSpinZeroAsTerminal);
        hash.Add(request.TopKOptions.ResultLimit);
        hash.Add(request.TopKOptions.AllowParityMaxTieSubsetStop);
        hash.Add(request.TopKOptions.EnableLayerBoundaryTopKCertification);
        hash.Add(request.StructuralBudget.MaxVisitedStates);
        hash.Add(request.StructuralBudget.MaxResults);
        hash.Add(request.StructuralBudget.MaxMemoEntries);
        hash.Add(request.StructuralBudget.EnableMemoization);
        hash.Add(request.KnownEventAxisColumn);
        hash.Add(request.TimeLimit?.Ticks);
        hash.Add((int)request.Objective);
        hash.Add(salt);
        return hash.Finish();
    }

    internal static ulong HashPlan(PieceFlowPlan plan)
    {
        var hash = new StableHasher();
        hash.Add(plan.TerminalTurnIndex);
        hash.Add((int)plan.TerminalPrerequisite);
        hash.Add(plan.Turns.Count);
        foreach (var turn in plan.Turns)
        {
            hash.Add(turn.TurnIndex);
            hash.Add((int)turn.Piece);
            hash.Add((int)turn.HoldAction);
        }
        return hash.Finish();
    }

    internal static string PlanIdentity(PieceFlowPlan plan) =>
        string.Join(
            ";",
            plan.Turns.Select(static turn => string.Join(
                ":",
                turn.TurnIndex.ToString(CultureInfo.InvariantCulture),
                ((int)turn.Piece).ToString(CultureInfo.InvariantCulture),
                ((int)turn.HoldAction).ToString(CultureInfo.InvariantCulture)))) +
        "|T=" + plan.TerminalTurnIndex.ToString(CultureInfo.InvariantCulture) +
        "|P=" + ((int)plan.TerminalPrerequisite).ToString(CultureInfo.InvariantCulture);

    internal static ulong StableGoalHash(HeuristicGoalKey key)
    {
        var hash = new StableHasher();
        hash.Add((int)key.Terminal.Rotation);
        hash.Add(key.Terminal.OriginX);
        hash.Add(key.Terminal.OriginY);
        hash.Add(key.TargetRows);
        hash.Add(key.LineRequired);
        hash.Add(key.RequiredOccupied);
        hash.Add(key.RequiredEmpty);
        hash.Add(key.CornerMask);
        hash.Add(key.CoreMask);
        hash.Add(key.SetupPieces.Packed);
        hash.Add(key.Envelope.MinX);
        hash.Add(key.Envelope.MaxXExclusive);
        hash.Add(key.Envelope.MinY);
        hash.Add(key.Envelope.MaxYExclusive);
        hash.Add(key.MinLineFill);
        hash.Add(key.LowerAxis);
        return hash.Finish();
    }

    internal static ulong Mix(ulong value)
    {
        value ^= value >> 30;
        value *= 0xBF58476D1CE4E5B9UL;
        value ^= value >> 27;
        value *= 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }

    internal static void Rotate<T>(T[] values, int offset)
    {
        if (values.Length < 2 || offset % values.Length == 0) return;
        offset %= values.Length;
        Array.Reverse(values, 0, offset);
        Array.Reverse(values, offset, values.Length - offset);
        Array.Reverse(values);
    }

    internal static long SaturatingAdd(long left, long right) =>
        right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;

    internal static int CompareGoalKeys(HeuristicGoalKey left, HeuristicGoalKey right)
    {
        var result = ((int)left.Terminal.Rotation).CompareTo((int)right.Terminal.Rotation);
        if (result != 0) return result;
        result = left.Terminal.OriginX.CompareTo(right.Terminal.OriginX);
        if (result != 0) return result;
        result = left.Terminal.OriginY.CompareTo(right.Terminal.OriginY);
        if (result != 0) return result;
        result = left.TargetRows.CompareTo(right.TargetRows);
        if (result != 0) return result;
        foreach (var pair in new[]
        {
            (left.LineRequired, right.LineRequired),
            (left.RequiredOccupied, right.RequiredOccupied),
            (left.RequiredEmpty, right.RequiredEmpty),
            (left.CornerMask, right.CornerMask),
            (left.CoreMask, right.CoreMask),
        })
        {
            result = CompareBitboards(pair.Item1, pair.Item2);
            if (result != 0) return result;
        }
        result = left.SetupPieces.Packed.CompareTo(right.SetupPieces.Packed);
        if (result != 0) return result;
        result = left.Envelope.MinX.CompareTo(right.Envelope.MinX);
        if (result != 0) return result;
        result = left.Envelope.MaxXExclusive.CompareTo(right.Envelope.MaxXExclusive);
        if (result != 0) return result;
        result = left.Envelope.MinY.CompareTo(right.Envelope.MinY);
        if (result != 0) return result;
        result = left.Envelope.MaxYExclusive.CompareTo(right.Envelope.MaxYExclusive);
        if (result != 0) return result;
        result = left.MinLineFill.CompareTo(right.MinLineFill);
        return result != 0
            ? result
            : Nullable.Compare(left.LowerAxis, right.LowerAxis);
    }

    internal static int CompareBitboards(
        SearchBitboard left,
        SearchBitboard right)
    {
        Span<ulong> leftWords = stackalloc ulong[SearchBitboard.WordCount];
        Span<ulong> rightWords = stackalloc ulong[SearchBitboard.WordCount];
        left.CopyWordsTo(leftWords);
        right.CopyWordsTo(rightWords);
        for (var index = SearchBitboard.WordCount - 1; index >= 0; index--)
        {
            var result = leftWords[index].CompareTo(rightWords[index]);
            if (result != 0) return result;
        }
        return 0;
    }

    private sealed class StableHasher
    {
        private const ulong Prime = 1099511628211UL;
        private ulong _value = 14695981039346656037UL;

        public void Add(bool value) => Add(value ? 1 : 0);
        public void Add(int value) => Add(unchecked((uint)value));
        public void Add(int? value)
        {
            Add(value.HasValue);
            if (value.HasValue) Add(value.GetValueOrDefault());
        }
        public void Add(long value) => Add(unchecked((ulong)value));
        public void Add(long? value)
        {
            Add(value.HasValue);
            if (value.HasValue) Add(value.GetValueOrDefault());
        }
        public void Add(uint value)
        {
            for (var shift = 0; shift < 32; shift += 8)
                AddByte((byte)(value >> shift));
        }
        public void Add(ulong value)
        {
            for (var shift = 0; shift < 64; shift += 8)
                AddByte((byte)(value >> shift));
        }
        public void Add(CellKind? value)
        {
            Add(value.HasValue);
            if (value.HasValue) Add((int)value.GetValueOrDefault());
        }
        public void Add(string value)
        {
            ArgumentNullException.ThrowIfNull(value);
            var bytes = Encoding.UTF8.GetBytes(value);
            Add(bytes.Length);
            foreach (var item in bytes) AddByte(item);
        }
        public void Add(SearchBitboard value)
        {
            Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
            value.CopyWordsTo(words);
            foreach (var word in words) Add(word);
        }
        public ulong Finish() => Mix(_value);
        private void AddByte(byte value)
        {
            _value ^= value;
            _value *= Prime;
        }
    }
}

internal readonly record struct HeuristicGoalKey(
    TerminalPoseKey Terminal,
    ulong TargetRows,
    SearchBitboard LineRequired,
    SearchBitboard RequiredOccupied,
    SearchBitboard RequiredEmpty,
    SearchBitboard CornerMask,
    SearchBitboard CoreMask,
    PieceMultiset SetupPieces,
    AutoConstructionEnvelope Envelope,
    int MinLineFill,
    int? LowerAxis)
{
    public static HeuristicGoalKey From(TSpinGoal goal) => new(
        TerminalPoseKey.From(goal.TerminalT),
        goal.TargetClearRows.Aggregate(
            0UL,
            static (rows, row) => rows | (1UL << row)),
        goal.Core.LineRequiredMask,
        goal.RequiredOccupied,
        goal.RequiredEmpty,
        goal.CornerMask,
        goal.CoreMask,
        PieceMultiset.FromPlan(goal.PieceFlowPlan),
        goal.Envelope,
        goal.MinLineFillPieces,
        goal.LowerBandAxisColumn);
}
