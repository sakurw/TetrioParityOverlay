using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

internal sealed record FixtureProofReceipt(string Scenario, int TotalPieces, int ExpectedClearCount,
    int MatchingGoals, int StructurallyEligibleGoals, IReadOnlyList<string> StructuralStatuses,
    int VerifiedPaths, int StrictEligibleVerifiedPaths, IReadOnlyList<string> GameplayKeys, IReadOnlyList<string> Diagnostics);

internal static class AnytimeFixtureVerification
{
    internal static IReadOnlyList<FixtureProofReceipt> Verify() => AnytimeBenchmarkCorpus.Create()
        .Where(scenario => scenario.Witness is not null).Select(Verify).ToArray();

    internal static FixtureProofReceipt Verify(AnytimeScenario scenario)
    {
        var witness = scenario.Witness!;
        var plan = new PieceFlowAnalyzer().Analyze(scenario.Flow, witness.Setup.Count + 1).Plans.First(plan =>
            plan.TotalPieceCount == witness.Setup.Count + 1 && plan.Turns.All(turn => turn.HoldAction == PieceFlowHoldAction.None) &&
            plan.Turns.Take(witness.Setup.Count).Select(turn => turn.Piece).SequenceEqual(witness.Setup.Select(piece => piece.Piece)));
        var placements = witness.Setup.Select((piece, index) => Resolve(piece, index)).ToArray();
        var terminalMask = AnytimeBenchmarkCorpus.Mask(TetrominoGeometry.GetAbsoluteCells(CellKind.T,
            witness.Rotation, witness.OriginX, witness.OriginY));
        var goals = new TerminalTGoalGenerator().GenerateForClearCount(scenario.Board, plan,
            AnytimeBenchmarkCorpus.Movement(scenario), SpinRuleProfile.TetrioAllMiniPlus, witness.ClearCount,
            CancellationToken.None).Where(goal => AnytimeBenchmarkCorpus.Mask(goal.TerminalT.Cells) == terminalMask).ToArray();
        var verified = new List<VerifiedOrderedConstruction>();
        var diagnostics = new List<string>();
        var structural = new List<string>();
        var eligible = 0;
        var strictVerified = new HashSet<string>(StringComparer.Ordinal);
        foreach (var goal in goals)
        {
            var relevance = new ConstructionRelevanceValidator().Validate(scenario.Board, goal, placements);
            var inEnvelope = placements.All(placement => placement.Cells.All(cell => goal.Envelope.Contains(cell.X, cell.Y)));
            structural.Add(inEnvelope ? relevance.Status.ToString() : "OutsideEnvelope");
            if (inEnvelope && relevance.IsValid) eligible++;
            var result = new OrderedConstructionVerifier().Verify(scenario.Board, goal, placements, plan,
                AnytimeBenchmarkCorpus.Movement(scenario), SpinRuleProfile.TetrioAllMiniPlus);
            verified.AddRange(result.Constructions.Where(path => path.ActualTotalPieceCount == witness.Setup.Count + 1 &&
                path.ActualClearCount == witness.ClearCount));
            if (inEnvelope && relevance.IsValid)
                foreach (var path in result.Constructions.Where(path => path.ActualTotalPieceCount == witness.Setup.Count + 1 && path.ActualClearCount == witness.ClearCount))
                    strictVerified.Add(path.GameplayPathKey);
            if (result.Constructions.Count == 0) diagnostics.Add(result.Diagnostics.ToString()!);
        }
        return new(scenario.Id, witness.Setup.Count + 1, witness.ClearCount, goals.Length, eligible, structural.Distinct().ToArray(),
            verified.Select(path => path.GameplayPathKey).Distinct().Count(), strictVerified.Count,
            verified.Select(path => path.GameplayPathKey).Distinct().ToArray(), diagnostics);
    }

    private static PlacedPieceTemplate Resolve(WitnessPlacement placement, int occurrence)
    {
        var target = AnytimeBenchmarkCorpus.Mask(placement.Cells);
        foreach (var rotation in Enum.GetValues<RotationState>())
        for (var y = -2; y < 40; y++)
        for (var x = -2; x < 10; x++)
        {
            var cells = TetrominoGeometry.GetAbsoluteCells(placement.Piece, rotation, x, y);
            if (cells.Any(cell => cell.X is < 0 or >= 10 || cell.Y is < 0 or >= 40)) continue;
            if (AnytimeBenchmarkCorpus.Mask(cells) == target) return new(new(occurrence, placement.Piece), rotation, x, y);
        }
        throw new InvalidOperationException($"Fixture piece {placement.Piece} has no tetromino pose.");
    }
}
