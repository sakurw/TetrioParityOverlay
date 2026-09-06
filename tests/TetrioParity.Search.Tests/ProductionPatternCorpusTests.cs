using System.Globalization;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;

internal static class ProductionPatternCorpusTests
{
    public static void Register(Action<string, Action> run)
    {
        run("production corpus has deterministic finite grammar and separate provisional inputs", FiniteDeterministicGrammar);
        run("production corpus covers all declared depths clears and parking policies", DeclaredCoverage);
        run("production corpus inputs preserve exact occupancy order and grounded parking", GeometryAndOrder);
        run("production mothers prove real strict five six seven TSD and seven TST", RealDeepWitnesses);
        run("production corpus parking witnesses pass actual ordered Core verification", RealParkingWitnesses);
    }

    private static void FiniteDeterministicGrammar()
    {
        var first = ProductionPatternCorpus.Create();
        var provisional = ProductionPatternCorpus.Create(provisionalTwoParking: true);
        Require(first.Count == ProductionPatternCorpus.DefaultCandidateCount && first.Count == 5040,
            "Default finite grammar count changed without a new receipt.");
        Require(provisional.Count == ProductionPatternCorpus.ProvisionalCandidateCount && provisional.Count == 2320,
            "Provisional finite grammar count changed without a new receipt.");
        Require(first.Concat(provisional).Select(seed => seed.Id).Distinct(StringComparer.Ordinal).Count() == 7360,
            "Seed IDs are not unique across policy packs.");
        Require(first.All(seed => seed.Placements.Count(placement => placement.IsParking) <= 1) &&
            provisional.All(seed => seed.Placements.Count(placement => placement.IsParking) == 2),
            "Two-parking input leaked into the exact production pack.");
        var priorCulture = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("ar-SA");
            var second = ProductionPatternCorpus.Create();
            for (var index = 0; index < first.Count; index++)
            {
                var left = first[index];
                var right = second[index];
                Require(left.Id == right.Id && left.Board == right.Board &&
                    left.Placements.SequenceEqual(right.Placements) && left.ClearRows.SequenceEqual(right.ClearRows) &&
                    SamePose(left.Terminal, right.Terminal), "Grammar depends on current culture or hidden mutable state.");
            }
        }
        finally { CultureInfo.CurrentCulture = priorCulture; }
        Require(first is ICollection<PatternConstructionSeed> { IsReadOnly: true } &&
            first.All(seed => seed.Placements is ICollection<NormalizedPlacement> { IsReadOnly: true } &&
                seed.ClearRows is ICollection<int> { IsReadOnly: true }), "Corpus exposes mutable collections.");
    }

    private static void DeclaredCoverage()
    {
        var seeds = ProductionPatternCorpus.Create();
        Require(seeds.Count(seed => seed.Placements.All(placement => !placement.IsParking)) == 2512,
            "Strict subset count changed.");
        Require(seeds.Count(seed => seed.Placements.Any(placement => placement.IsParking)) == 2528,
            "One-parking subset count changed.");
        foreach (var clearCount in new[] { 2, 3 })
        for (var total = 2; total <= 7; total++)
        foreach (var parkingCount in new[] { 0, 1 })
            Require(seeds.Any(seed => seed.ClearRows.Count == clearCount && seed.Placements.Count + 1 == total &&
                seed.Placements.Count(placement => placement.IsParking) == parkingCount),
                $"Missing declared candidate bucket clear={clearCount}, total={total}, parking={parkingCount}.");
        foreach (var family in new[] { "tsd-six", "tsd-seven", "tst-seven" })
            Require(seeds.Where(seed => seed.Id.StartsWith(family + "/", StringComparison.Ordinal))
                .Select(seed => seed.Id.Split('/')[1]).Distinct(StringComparer.Ordinal).Count() == 16,
                "A mother family omitted a roof decoration.");
    }

    private static void GeometryAndOrder()
    {
        foreach (var seed in ProductionPatternCorpus.Create().Concat(ProductionPatternCorpus.Create(true)))
        {
            Require(seed.Placements.Count is >= 1 and <= 6 && seed.Terminal.Piece == CellKind.T && !seed.Board.HasFullRows,
                "Seed has an invalid total count, terminal kind, or initially full row.");
            var current = seed.Board;
            var encounteredParking = false;
            for (var index = 0; index < seed.Placements.Count; index++)
            {
                var placement = seed.Placements[index];
                Require(placement.OccurrenceIndex == index && !current.Occupancy.Intersects(placement.Mask),
                    "Input order is not contiguous or a placement collides with earlier cells.");
                Require(!encounteredParking || placement.IsParking, "Parking is not an ordered suffix.");
                encounteredParking |= placement.IsParking;
                if (placement.IsParking)
                    Require(placement.Piece == CellKind.O && placement.Mask.GetOccupiedCells().Any(cell =>
                        cell.Y == 0 || current.IsOccupied(cell.X, cell.Y - 1)), "Parking O has no floor or actual support.");
                current = new(current.Occupancy | placement.Mask);
                Require(!current.HasFullRows, "A seed clears a row before its terminal T.");
            }
            var terminal = Mask(seed.Terminal);
            Require(!current.Occupancy.Intersects(terminal), "Terminal cells collide with initial or setup cells.");
            current = new(current.Occupancy | terminal);
            Require(Enumerable.Range(0, SearchBitboard.Height).Where(current.IsRowFull).SequenceEqual(seed.ClearRows),
                "Declared rows differ from the actual terminal occupancy.");
        }
    }

    private static void RealDeepWitnesses()
    {
        var seeds = ProductionPatternCorpus.Create();
        foreach (var (id, total, clear) in new[]
        {
            ("tsd-six/d00/s1e/strict", 5, 2),
            ("tsd-six/d00/s1f/strict", 6, 2),
            ("tsd-seven/d00/s3f/strict", 7, 2),
            ("tst-seven/d00/s3f/strict", 7, 3),
        })
        {
            var template = Prove(seeds.Single(seed => seed.Id == id), ConstructionPolicy.StrictRelevant);
            Require(template.Placements.Count + 1 == total && template.ClearCount == clear &&
                template.Policy == ConstructionPolicy.StrictRelevant && template.Terminal.FinalRotationWitnesses.Count > 0,
                "A deep mother lacks real Core strict proof.");
        }
    }

    private static void RealParkingWitnesses()
    {
        var exact = ProductionPatternCorpus.Create();
        foreach (var id in new[] { "tsd-six/d00/s00/one-parking", "tsd-six/d00/s1f/one-parking",
            "tst-seven/d00/s00/one-parking" })
        {
            var template = Prove(exact.Single(seed => seed.Id == id), ConstructionPolicy.ExactOneParking);
            Require(template.Policy == ConstructionPolicy.ExactOneParking && template.Placements.Count(piece => piece.IsParking) == 1,
                "One-parking proof changed its policy.");
        }
        var provisional = ProductionPatternCorpus.Create(true);
        foreach (var id in new[] { "tsd-six/d00/s00/two-parking", "tsd-six/d00/s0f/two-parking",
            "tst-seven/d00/s00/two-parking" })
        {
            var template = Prove(provisional.Single(seed => seed.Id == id), ConstructionPolicy.HeuristicTwoParking);
            Require(template.Policy == ConstructionPolicy.HeuristicTwoParking && template.Placements.Count(piece => piece.IsParking) == 2,
                "Two-parking witness was relabeled as an exact policy.");
        }
    }

    private static TSpinConstructionTemplate Prove(PatternConstructionSeed seed, ConstructionPolicy policy)
    {
        var height = Math.Max(1, seed.Board.GetOccupiedCells().Select(cell => cell.Y + 1).DefaultIfEmpty(0).Max());
        var board = string.Join('\n', Enumerable.Range(0, height).Reverse().Select(y =>
            new string(Enumerable.Range(0, SearchBitboard.Width).Select(x => seed.Board.IsOccupied(x, y) ? '#' : '.').ToArray())));
        var steps = seed.Placements.Select(piece => string.Create(CultureInfo.InvariantCulture,
            $"{piece.Piece} {piece.Rotation} {piece.OriginX} {piece.OriginY}{(piece.IsParking ? " park" : "")}"));
        var terminal = string.Create(CultureInfo.InvariantCulture,
            $"T {seed.Terminal.Rotation} {seed.Terminal.OriginX} {seed.Terminal.OriginY}");
        using var cancellation = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        return PatternDatabaseEditor.CreateFromManual(board, string.Join('\n', steps.Append(terminal)), policy, cancellation.Token);
    }

    private static SearchBitboard Mask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in pose.Cells) result = result.WithCell(cell.X, cell.Y);
        return result;
    }

    private static bool SamePose(PlacementPoseEvidence left, PlacementPoseEvidence right) =>
        left.Piece == right.Piece && left.Rotation == right.Rotation &&
        left.OriginX == right.OriginX && left.OriginY == right.OriginY;

    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
