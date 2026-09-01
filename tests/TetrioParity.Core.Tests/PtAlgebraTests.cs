using System.Text.Json;
using TetrioParity.Core.ParityTracking;

internal static class PtAlgebraTests
{
    internal static void Register(TestSuite suite)
    {
        suite.Run("PT raw action and explicit modulo remain separate", RawActionAndModulo);
        suite.Run("PT compose order and inverse match sequential action", ComposeAndInverse);
        suite.Run("PT4 has all 64 group elements", ExhaustivePt4GroupLaws);
        suite.Run("PT4 action and q projection preserve composition", ExhaustiveActionAndProjection);
        suite.Run("TSD transitions match the handoff JSON", TsdTransitionsMatchJson);
        suite.Run("P X E O maps match JSON and require row flip", PxeoMapsMatchJson);
    }

    private static void RawActionAndModulo()
    {
        var state = new PtVector(5, -2);
        var transform = new PtTransform(
            new PtVector(-3, 7),
            V4Element.RowFlip | V4Element.SideSwap);

        Assert.Equal(new PtVector(-1, 2), PtAlgebra.Apply(transform, state));

        var moduloCases = new Dictionary<int, int>
        {
            [-5] = 3,
            [-4] = 0,
            [-1] = 3,
            [0] = 0,
            [3] = 3,
            [4] = 0,
            [5] = 1,
        };
        foreach (var (raw, expected) in moduloCases)
        {
            Assert.Equal(expected, PtAlgebra.Modulo4(raw));
        }

        var rawTranslation = new PtTransform(
            new PtVector(4, 0),
            V4Element.Identity);
        Assert.False(rawTranslation == PtAlgebra.Identity);
        Assert.Equal(PtAlgebra.Identity, PtAlgebra.ReduceModulo4(rawTranslation));
        AssertThrows<ArgumentOutOfRangeException>(() => PtAlgebra.Apply(
            new PtTransform(PtVector.Zero, (V4Element)4),
            PtVector.Zero));
    }

    private static void ComposeAndInverse()
    {
        var state = new PtVector(13, 17);
        var before = new PtTransform(
            new PtVector(7, 11),
            V4Element.RowFlip);
        var after = new PtTransform(
            new PtVector(3, 5),
            V4Element.RowFlip | V4Element.SideSwap);
        var composed = PtAlgebra.Compose(after, before);

        Assert.Equal(
            new PtTransform(new PtVector(-8, -2), V4Element.SideSwap),
            composed);
        Assert.Equal(
            new PtVector(9, 11),
            PtAlgebra.Apply(composed, state));
        Assert.Equal(
            PtAlgebra.Apply(after, PtAlgebra.Apply(before, state)),
            PtAlgebra.Apply(composed, state));
        Assert.False(
            PtAlgebra.Compose(before, after) == composed);

        var transform = new PtTransform(
            new PtVector(2, -3),
            V4Element.RowFlip | V4Element.SideSwap);
        var inverse = PtAlgebra.Inverse(transform);
        Assert.Equal(
            new PtTransform(
                new PtVector(-3, 2),
                V4Element.RowFlip | V4Element.SideSwap),
            inverse);
        Assert.Equal(PtAlgebra.Identity, PtAlgebra.Compose(transform, inverse));
        Assert.Equal(PtAlgebra.Identity, PtAlgebra.Compose(inverse, transform));
        Assert.Equal(state, PtAlgebra.Apply(inverse, PtAlgebra.Apply(transform, state)));
    }

    private static void ExhaustivePt4GroupLaws()
    {
        var elements = EnumeratePt4();
        var elementSet = elements.ToHashSet();
        Assert.Equal(64, elements.Length);
        Assert.Equal(64, elementSet.Count);

        foreach (var element in elements)
        {
            Assert.Equal(
                element,
                PtAlgebra.ComposeModulo4(PtAlgebra.Identity, element));
            Assert.Equal(
                element,
                PtAlgebra.ComposeModulo4(element, PtAlgebra.Identity));
            var inverse = PtAlgebra.InverseModulo4(element);
            Assert.Equal(
                PtAlgebra.Identity,
                PtAlgebra.ComposeModulo4(element, inverse));
            Assert.Equal(
                PtAlgebra.Identity,
                PtAlgebra.ComposeModulo4(inverse, element));

            foreach (var other in elements)
            {
                var product = PtAlgebra.ComposeModulo4(element, other);
                if (!elementSet.Contains(product))
                {
                    throw new InvalidOperationException(
                        $"PT4 is not closed for {element} after {other}.");
                }
            }
        }

        foreach (var first in elements)
        {
            foreach (var second in elements)
            {
                foreach (var third in elements)
                {
                    var left = PtAlgebra.ComposeModulo4(
                        first,
                        PtAlgebra.ComposeModulo4(second, third));
                    var right = PtAlgebra.ComposeModulo4(
                        PtAlgebra.ComposeModulo4(first, second),
                        third);
                    if (left != right)
                    {
                        throw new InvalidOperationException(
                            $"PT4 associativity failed for {first}, {second}, {third}.");
                    }
                }
            }
        }
    }

    private static void ExhaustiveActionAndProjection()
    {
        var elements = EnumeratePt4();
        var states = EnumerateStates();
        var projectionCounts = new Dictionary<ProjectedTransform, int>();
        foreach (var transform in elements)
        {
            var projectedTransform = PttProjection.Project(transform);
            projectionCounts[projectedTransform] =
                projectionCounts.GetValueOrDefault(projectedTransform) + 1;
            foreach (var state in states)
            {
                var fullResult = PtAlgebra.ApplyModulo4(transform, state);
                var projectedResult = PttProjection.Apply(
                    projectedTransform,
                    PttProjection.Project(state));
                Assert.Equal(PttProjection.Project(fullResult), projectedResult);
            }
        }

        Assert.Equal(8, projectionCounts.Count);
        Assert.True(projectionCounts.Values.All(count => count == 8));

        foreach (var after in elements)
        {
            foreach (var before in elements)
            {
                var composed = PtAlgebra.ComposeModulo4(after, before);
                Assert.Equal(
                    PttProjection.Project(composed),
                    PttProjection.Compose(
                        PttProjection.Project(after),
                        PttProjection.Project(before)));

                foreach (var state in states)
                {
                    var expected = PtAlgebra.ApplyModulo4(
                        after,
                        PtAlgebra.ApplyModulo4(before, state));
                    var actual = PtAlgebra.ApplyModulo4(composed, state);
                    if (expected != actual)
                    {
                        throw new InvalidOperationException(
                            $"Action composition failed for {after}, {before}, {state}.");
                    }
                }
            }
        }

        var unswapped = new PtTransform(PtVector.Zero, V4Element.Identity);
        var swapped = new PtTransform(PtVector.Zero, V4Element.SideSwap);
        Assert.Equal(PttProjection.Project(unswapped), PttProjection.Project(swapped));
        Assert.False(
            PtAlgebra.ApplyModulo4(unswapped, new PtVector(0, 1)) ==
            PtAlgebra.ApplyModulo4(swapped, new PtVector(0, 1)));
    }

    private static void TsdTransitionsMatchJson()
    {
        using var document = LoadTransitionTable();
        Assert.Equal(1, document.RootElement.GetProperty("schemaVersion").GetInt32());
        var symbolMap = document.RootElement.GetProperty("symbolMap");
        string[] symbols = ["α", "β", "γ", "δ"];
        for (var residue = 0; residue < symbols.Length; residue++)
        {
            Assert.Equal(
                symbols[residue],
                symbolMap.GetProperty(residue.ToString()).GetString()!);
        }

        var statesJson = document.RootElement.GetProperty("states");
        Assert.Equal(16, statesJson.GetArrayLength());
        var seenStates = new HashSet<PtVector>();
        var seenNames = new HashSet<string>(StringComparer.Ordinal);
        var evenTsd = new PtTransform(
            new PtVector(1, -1),
            V4Element.Identity);
        var oddTsd = new PtTransform(
            new PtVector(1, 0),
            V4Element.RowFlip);

        foreach (var entry in statesJson.EnumerateArray())
        {
            var state = new PtVector(
                entry.GetProperty("evenResidue").GetInt32(),
                entry.GetProperty("oddResidue").GetInt32());
            var name = entry.GetProperty("name").GetString()!;
            Assert.True(seenStates.Add(state));
            Assert.True(seenNames.Add(name));
            Assert.Equal(StateName(state), name);

            var projection = PttProjection.Project(state);
            Assert.Equal(entry.GetProperty("q").GetInt32(), projection.Q);
            Assert.Equal(entry.GetProperty("phase").GetInt32(), projection.Phase);
            Assert.Equal(
                entry.GetProperty("pttGroup").GetString()!,
                projection.Group == PttGroup.GroupA ? "A" : "B");
            Assert.Equal(
                entry.GetProperty("quality").GetString()!,
                QualityName(state));

            var evenNext = PtAlgebra.ApplyModulo4(evenTsd, state);
            var oddNext = PtAlgebra.ApplyModulo4(oddTsd, state);
            Assert.Equal(
                entry.GetProperty("tsdEvenNext").GetString()!,
                StateName(evenNext));
            Assert.Equal(
                entry.GetProperty("tsdOddNext").GetString()!,
                StateName(oddNext));
            Assert.Equal(projection.Group, PttProjection.Project(evenNext).Group);
            Assert.Equal(projection.Group, PttProjection.Project(oddNext).Group);
        }

        var evenFourth = PtAlgebra.Identity;
        for (var index = 0; index < 4; index++)
        {
            evenFourth = PtAlgebra.ComposeModulo4(evenTsd, evenFourth);
        }

        Assert.Equal(PtAlgebra.Identity, evenFourth);
        Assert.Equal(
            PtAlgebra.Identity,
            PtAlgebra.ComposeModulo4(oddTsd, oddTsd));
        Assert.Equal(
            TstOddFrameClass.P,
            PttProjection.ToTstOddFrameClass(PttProjection.Project(oddTsd)));
    }

    private static void PxeoMapsMatchJson()
    {
        using var document = LoadTransitionTable();
        var classes = document.RootElement.GetProperty("tstOddFrameClasses");
        Assert.Equal(4, classes.EnumerateObject().Count());
        foreach (var property in classes.EnumerateObject())
        {
            var expectedClass = Enum.Parse<TstOddFrameClass>(property.Name);
            var transform = PttProjection.FromTstOddFrameClass(expectedClass);
            Assert.Equal(-1, transform.Sign);
            Assert.Equal(
                expectedClass,
                PttProjection.ToTstOddFrameClass(transform));
            Assert.True(PttProjection.TryToTstOddFrameClass(
                transform,
                out var roundTrip));
            Assert.Equal(expectedClass, roundTrip);

            var map = property.Value.GetProperty("map");
            var preserved = 0;
            var exchanged = 0;
            for (var q = 0; q < 4; q++)
            {
                var before = new ProjectedParity(q);
                var after = PttProjection.Apply(transform, before);
                Assert.Equal(map.GetProperty(q.ToString()).GetInt32(), after.Q);
                if (before.Group == after.Group)
                {
                    preserved++;
                }
                else
                {
                    exchanged++;
                }

                Assert.Equal(
                    before,
                    PttProjection.Apply(transform, after));
            }

            var expectedPreserved = expectedClass switch
            {
                TstOddFrameClass.P => 4,
                TstOddFrameClass.X => 0,
                _ => 2,
            };
            Assert.Equal(expectedPreserved, preserved);
            Assert.Equal(4 - expectedPreserved, exchanged);
        }

        for (var offset = 0; offset < 4; offset++)
        {
            var nonFlipped = new ProjectedTransform(1, offset);
            Assert.False(PttProjection.TryToTstOddFrameClass(
                nonFlipped,
                out _));
            AssertThrows<InvalidOperationException>(() =>
                PttProjection.ToTstOddFrameClass(nonFlipped));
        }

        var projectedIdentity = new ProjectedTransform(1, 0);
        foreach (var sign in new[] { 1, -1 })
        {
            for (var offset = 0; offset < 4; offset++)
            {
                var transform = new ProjectedTransform(sign, offset);
                var inverse = PttProjection.Inverse(transform);
                Assert.Equal(
                    projectedIdentity,
                    PttProjection.Compose(transform, inverse));
                Assert.Equal(
                    projectedIdentity,
                    PttProjection.Compose(inverse, transform));
            }
        }

        AssertThrows<ArgumentOutOfRangeException>(() =>
            _ = new ProjectedTransform(0, 0));
        AssertThrows<ArgumentOutOfRangeException>(() =>
            _ = new ProjectedTransform(1, 4));
        AssertThrows<ArgumentOutOfRangeException>(() =>
            _ = new ProjectedParity(-1));
        Assert.Equal(projectedIdentity, default(ProjectedTransform));
        Assert.Equal(
            new ProjectedParity(3),
            PttProjection.Apply(default, new ProjectedParity(3)));
    }

    private static PtTransform[] EnumeratePt4() =>
        (from even in Enumerable.Range(0, 4)
         from odd in Enumerable.Range(0, 4)
         from rowFlip in Enumerable.Range(0, 2)
         from sideSwap in Enumerable.Range(0, 2)
         select new PtTransform(
             new PtVector(even, odd),
             (rowFlip == 1 ? V4Element.RowFlip : V4Element.Identity) |
             (sideSwap == 1 ? V4Element.SideSwap : V4Element.Identity)))
        .ToArray();

    private static PtVector[] EnumerateStates() =>
        (from even in Enumerable.Range(0, 4)
         from odd in Enumerable.Range(0, 4)
         select new PtVector(even, odd))
        .ToArray();

    private static JsonDocument LoadTransitionTable()
    {
        var path = Path.Combine(
            AppContext.BaseDirectory,
            "TestData",
            "parity_transition_tables.json");
        return JsonDocument.Parse(File.ReadAllText(path));
    }

    private static string StateName(PtVector state)
    {
        string[] symbols = ["α", "β", "γ", "δ"];
        var reduced = PtAlgebra.ReduceModulo4(state);
        return symbols[reduced.Even] + symbols[reduced.Odd];
    }

    private static string QualityName(PtVector state)
    {
        var evenAccepted = state.Even is 0 or 1 or 3;
        var oddAccepted = state.Odd is 0 or 1;
        return (evenAccepted, oddAccepted) switch
        {
            (true, true) => "balanced",
            (false, false) => "both-disturbed",
            _ => "one-side-disturbed",
        };
    }

    private static void AssertThrows<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException(
            $"Expected {typeof(TException).Name}.");
    }
}
