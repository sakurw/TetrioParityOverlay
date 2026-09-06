using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Cheap bounded positive hint cache. All projections are deliberately confined
/// to scheduling: none is sent to a verifier, rank, no-good or completeness test.
/// </summary>
internal sealed class GoalWorkHintBuilder(GoalDirectedSearchRequest request,
    PatternDatabaseIndex? patternIndex = null, ConstructionPolicy policy = ConstructionPolicy.StrictRelevant)
{
    private const int Capacity = 256;
    private readonly Dictionary<HintKey, GoalWorkHints> _cache = [];
    private readonly Queue<HintKey> _admission = [];
    private readonly DirectTerrainEvaluator _terrain = new();
    internal long EstimatedMemoryBytes => 1024L + _cache.Count * 1024L +
        _cache.Keys.Sum(key => (key.Rotations?.Length ?? 0) * 2L);

    internal GoalWorkHints Create(TSpinGoal goal, CancellationToken token = default)
    {
        token.ThrowIfCancellationRequested();
        var key = new HintKey(goal.TerminalT.Rotation, goal.TerminalT.OriginX, goal.TerminalT.OriginY,
            goal.TargetClearRows.Aggregate(0UL, (rows, row) => rows | (1UL << row)),
            goal.Core.LineRequiredMask, goal.RequiredOccupied, goal.RequiredEmpty, goal.Geometry.SetupPieceMultiset,
            goal.Core.FinalRotationAlternatives?.Key);
        if (_cache.TryGetValue(key, out var cached)) return cached;
        var missing = (goal.Core.LineRequiredMask & ~request.InitialBoard.Occupancy).OccupiedCount;
        int? rotations = null;
        if (goal.Core.FinalRotationAlternatives is { } alternatives)
        {
            var bits = alternatives.SurvivingBits(request.InitialBoard.Occupancy, alternatives.AllBits);
            var count = 0;
            while (bits > 0) { if (!bits.IsEven) count++; bits >>= 1; }
            rotations = count;
        }
        var projected = request.InitialBoard.Occupancy | goal.RequiredOccupied;
        foreach (var cell in goal.TerminalT.Cells) projected = projected.WithCell(cell.X, cell.Y);
        var collapsed = SearchBitboard.Empty;
        var removed = 0;
        for (var y = 0; y < SearchBitboard.Height; y++)
        {
            if ((key.Rows & (1UL << y)) != 0) { removed++; continue; }
            for (var x = 0; x < SearchBitboard.Width; x++)
                if (projected.IsOccupied(x, y)) collapsed = collapsed.WithCell(x, y - removed);
        }
        var board = new SearchBoard(collapsed).ToBoardSnapshot();
        var parity = _terrain.Evaluate(board).Parity;
        int? potential = parity is null ? null : Math.Abs(parity.Left.Difference) + Math.Abs(parity.Right.Difference);
        var hints = new GoalWorkHints(missing, rotations, PostSpinHoleCounter.Count(board), potential,
            PatternMatches: MatchPatterns(goal, token));
        token.ThrowIfCancellationRequested();
        while (_cache.Count >= Capacity) _cache.Remove(_admission.Dequeue());
        _cache.Add(key, hints);
        _admission.Enqueue(key);
        return hints;
    }

    private int? MatchPatterns(TSpinGoal goal, CancellationToken token)
    {
        if (patternIndex is null) return null;
        PatternRuleSignature rules;
        try { rules = PatternRuleSignature.From(request.MovementRules, request.SpinRules); }
        catch (NotSupportedException) { return null; }
        var count = 0;
        foreach (var variant in patternIndex.Find(goal.Geometry.SetupPieceMultiset, rules, policy))
        {
            token.ThrowIfCancellationRequested();
            var template = variant.PreparedTemplate;
            if (template.Terminal.Rotation != goal.TerminalT.Rotation || template.ClearCount != goal.TargetClearRows.Count) continue;
            var dx = goal.TerminalT.OriginX - template.Terminal.OriginX;
            var dy = goal.TerminalT.OriginY - template.Terminal.OriginY;
            if (!PatternNormalizer.TryTransform(template, dx, dy, reflect: false, out var embedding)) continue;
            if (!embedding!.TargetClearRows.SequenceEqual(goal.TargetClearRows) ||
                !PatternCandidateWork.MatchesBoard(request.InitialBoard, embedding) || embedding.AddedCells.Intersects(goal.RequiredEmpty) ||
                !(request.InitialBoard.Occupancy | embedding.AddedCells).ContainsAll(goal.RequiredOccupied)) continue;
            count++;
        }
        return count;
    }

    private readonly record struct HintKey(TetrioParity.Core.Gameplay.RotationState Rotation, int X, int Y,
        ulong Rows, SearchBitboard Line, SearchBitboard Occupied, SearchBitboard Empty, PieceMultiset Pieces, string? Rotations);
}
