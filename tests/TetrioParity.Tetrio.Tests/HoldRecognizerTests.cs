using System.Buffers;
using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Tests;

internal static class HoldRecognizerTests
{
    private const int Width = 1280;
    private const int Height = 720;
    private static readonly Bgra32 Background = Bgra32.FromRgba(17, 20, 25);
    private static readonly IReadOnlyDictionary<TetrominoKind, (int X, int Y)[]> Shapes =
        new Dictionary<TetrominoKind, (int X, int Y)[]>
        {
            [TetrominoKind.I] = [(0, 0), (1, 0), (2, 0), (3, 0)],
            [TetrominoKind.O] = [(0, 0), (1, 0), (0, 1), (1, 1)],
            [TetrominoKind.T] = [(1, 0), (0, 1), (1, 1), (2, 1)],
            [TetrominoKind.S] = [(1, 0), (2, 0), (0, 1), (1, 1)],
            [TetrominoKind.Z] = [(0, 0), (1, 0), (1, 1), (2, 1)],
            [TetrominoKind.J] = [(0, 0), (0, 1), (1, 1), (2, 1)],
            [TetrominoKind.L] = [(2, 0), (0, 1), (1, 1), (2, 1)],
        };

    internal static void Run(MinoColorProfile profile, BgraFrame atlas)
    {
        var colors = new Dictionary<TetrominoKind, Bgra32>();
        foreach (var group in MinoSkinLayout.StandardConnected1024.Groups)
            colors[group.Kind] = atlas.GetPixel((group.TileX + 1) * 64 + 32, group.TileY * 64 + 32);
        ProfileIsolation(profile, colors);
        BrightAndDimPieces(profile, colors);
        AchromaticPiecesAndEmptyTransitions(profile, colors);
        AchromaticRobustness(profile, colors);
        SilhouettePieceSurvivesNextTransition(profile, colors);
        SilhouettePieceSurvivesEquivalentLayoutRefresh(profile, colors);
        EmptyNeedsPositiveEvidence(profile, colors);
        RejectUiAndAnimation(profile, colors);
        GeometryAndNeighborIsolation(profile, colors);
        TemporalContextAndRefresh(profile, colors);
        CancellationAndStalePublication(profile, colors);
        SharedLayoutAndMetadata(profile, colors);
        Console.WriteLine("PASS HOLD bright/dim seven-piece, empty, UI/animation, context/refresh, cancellation and shared-layout contracts");
    }

    private static void AchromaticPiecesAndEmptyTransitions(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        foreach (var shade in new byte[] { 40, 75, 130, 210 })
        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors);
            DrawPiece(fixture.Pixels, fixture.Hold, kind, Bgra32.FromRgba(shade, shade, shade));
            Assert(fixture.Observe(1) is null, $"Grey {kind}/{shade} bypassed two-frame stability.");
            var observation = fixture.Observe(2);
            Assert(observation?.State == HoldVisualState.Piece && observation.Piece == ToCellKind(kind),
                $"Grey {kind}/{shade} was not distinguished from Empty: {fixture.Recognizer.LastSilhouetteEvidence}.");
            Assert(fixture.Recognizer.SilhouettePieceCount == 2 && fixture.Recognizer.EmptyLayoutValidationCount == 0,
                "Grey piece was treated as an empty-panel observation.");
        }

        foreach (var cell in new[] { 8, 12, 16, 20, 28 })
        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors, cell);
            DrawPiece(fixture.Pixels, fixture.Hold, kind, Bgra32.FromRgba(85, 85, 85), cell: cell);
            Assert(fixture.Observe(1) is null && fixture.Observe(2)?.Piece == ToCellKind(kind),
                $"Grey {kind} failed at preview cell size {cell}: {fixture.Recognizer.LastSilhouetteEvidence}.");
        }

        var transition = new Fixture(profile, colors);
        Assert(transition.Observe(1) is null && transition.Observe(2)?.State == HoldVisualState.Empty,
            "Initial never-used HOLD was not empty.");
        DrawPiece(transition.Pixels, transition.Hold, TetrominoKind.T, Bgra32.FromRgba(75, 75, 75));
        Assert(transition.Observe(20) is null && transition.Observe(21)?.Piece == CellKind.T,
            "Empty to used achromatic HOLD did not stabilize as occupied T.");
        transition.SetPiece(TetrominoKind.T);
        Assert(transition.Observe(30) is null && transition.Observe(31)?.Piece == CellKind.T,
            "Grey-to-colour transition changed identity or bypassed stability.");
        transition.FillHold(Background);
        Assert(transition.Observe(40) is null && transition.Observe(41)?.State == HoldVisualState.Empty,
            "A genuinely cleared HOLD panel did not recover to Empty.");

        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors);
            DrawPiece(fixture.Pixels, fixture.Hold, kind, Bgra32.FromRgba(24, 24, 24));
            Assert(fixture.Observe(1) is null && fixture.Observe(2) is null,
                $"Low-contrast uncertain {kind} became Empty or a guessed piece.");
        }
        var invalid = new Fixture(profile, colors);
        DrawPiece(invalid.Pixels, invalid.Hold, TetrominoKind.T, Bgra32.FromRgba(75, 75, 75));
        // Remove the upper T cell: three blocks must not be scaled into an I.
        var top = invalid.Hold.Y + (invalid.Hold.Height - 40) / 2;
        Fill(invalid.Pixels, new PixelRect(invalid.Hold.X + 40, top, 20, 20), Background);
        Assert(invalid.Observe(1) is null && invalid.Observe(2) is null,
            "A three-cell silhouette was scaled into a tetromino.");
        Console.WriteLine("PASS HOLD achromatic seven-shape matching, never-used empty/occupied transitions, uncertain and partial shape rejection");
    }

    private static void AchromaticRobustness(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors);
            DrawHoldEdgeBevel(fixture.Pixels, fixture.Hold);
            DrawPieceWithGlow(fixture.Pixels, fixture.Hold, kind,
                Bgra32.FromRgba(58, 58, 58), Bgra32.FromRgba(33, 33, 33),
                offsetX: 3, cell: 18);
            Assert(fixture.Observe(1) is null && fixture.Observe(2)?.Piece == ToCellKind(kind),
                $"Bevel/glow grey {kind} was not recognized: {fixture.Recognizer.LastSilhouetteEvidence}.");
        }

        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors);
            DrawPiece(fixture.Pixels, fixture.Hold, kind, Bgra32.FromRgba(32, 32, 32),
                offsetX: -3, cell: 18);
            Assert(fixture.Observe(1) is null && fixture.Observe(2)?.Piece == ToCellKind(kind),
                $"Weak used-HOLD grey {kind} was lost: {fixture.Recognizer.LastSilhouetteEvidence}.");
        }

        var colourMiss = new Fixture(profile, colors);
        DrawPiece(colourMiss.Pixels, colourMiss.Hold, TetrominoKind.T,
            Bgra32.FromRgba(80, 80, 104));
        Assert(colourMiss.Observe(1) is null && colourMiss.Observe(2)?.Piece == CellKind.T,
            $"A colour-model miss did not fall back to HOLD geometry: colour={colourMiss.Recognizer.LastColorClassification}; " +
            $"silhouette={colourMiss.Recognizer.LastSilhouetteEvidence}.");
        Assert(colourMiss.Recognizer.LastColorClassification.SamplesConsidered > 0 &&
            !colourMiss.Recognizer.LastColorClassification.IsAccepted &&
            colourMiss.Recognizer.SilhouetteClassificationCount == 2,
            "The chromatic colour-miss fixture did not exercise the silhouette fallback path.");

        var detached = new Fixture(profile, colors);
        DrawPiece(detached.Pixels, detached.Hold, TetrominoKind.T, Bgra32.FromRgba(75, 75, 75));
        Fill(detached.Pixels, new PixelRect(detached.Hold.X + 80, detached.Hold.Y + 4, 17, 17),
            Bgra32.FromRgba(75, 75, 75));
        Assert(detached.Observe(1) is null && detached.Observe(2) is null,
            "A valid tetromino plus a detached UI component was accepted as HOLD.");
        Console.WriteLine("PASS HOLD robust grayscale: bevel/glow, weak contrast, translation/scale and detached-component rejection");
    }

    private static void SilhouettePieceSurvivesNextTransition(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors);
            DrawPiece(fixture.Pixels, fixture.Hold, kind, Bgra32.FromRgba(75, 75, 75));
            // HOLD is already a valid unique silhouette, while NEXT[0] is in the
            // transient blank/dim phase commonly produced by the HOLD animation.
            Fill(fixture.Pixels, fixture.Layout.NextSlots[0], Background);
            Assert(fixture.Observe(1) is null && fixture.Observe(2)?.Piece == ToCellKind(kind),
                $"Post-HOLD silhouette {kind} was gated by transient NEXT[0]: {fixture.Recognizer.LastSilhouetteEvidence}.");
            Assert(fixture.Recognizer.SilhouettePieceCount == 2 &&
                fixture.Recognizer.EmptyLayoutValidationCount == 0,
                $"Post-HOLD {kind} did not publish through the independent silhouette path.");
        }

        var uncertain = new Fixture(profile, colors);
        DrawPiece(uncertain.Pixels, uncertain.Hold, TetrominoKind.T, Bgra32.FromRgba(24, 24, 24));
        Fill(uncertain.Pixels, uncertain.Layout.NextSlots[0], Background);
        Assert(uncertain.Observe(1) is null && uncertain.Observe(2) is null &&
            uncertain.Recognizer.PublishedObservationCount == 0,
            "An uncertain occupied HOLD became a guessed piece or Empty while NEXT was transient.");
        Console.WriteLine("PASS HOLD silhouette remains usable during transient NEXT[0], while uncertain/empty evidence stays fail-closed");
    }

    private static void SilhouettePieceSurvivesEquivalentLayoutRefresh(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var fixture = new Fixture(profile, colors);
        DrawPiece(fixture.Pixels, fixture.Hold, TetrominoKind.T, Bgra32.FromRgba(75, 75, 75));
        Fill(fixture.Pixels, fixture.Layout.NextSlots[0], Background);
        var before = fixture.State.GetLayoutState();
        Assert(fixture.Observe(1) is null,
            "A single post-HOLD silhouette bypassed temporal stability before layout refresh.");

        // NEXT periodically refines an equivalent board by a pixel. That advances
        // sampling geometry, but keeps the same player/layout identity. HOLD uses
        // normalized ROI geometry, so this benign refresh must not erase frame 1
        // and prevent a stable silhouette from ever reaching frame 2.
        fixture.State.SetLayout(CreateLayout(boardLeft: 421));
        var after = fixture.State.GetLayoutState();
        Assert(after.Revision == before.Revision &&
            after.SamplingGeometryRevision > before.SamplingGeometryRevision,
            "Equivalent-layout fixture did not advance sampling geometry without changing identity.");
        var observation = fixture.Observe(2);
        Assert(observation?.State == HoldVisualState.Piece && observation.Piece == CellKind.T,
            $"Equivalent one-pixel layout refresh discarded post-HOLD silhouette stability: {fixture.Recognizer.LastSilhouetteEvidence}.");
        Assert(fixture.Recognizer.SilhouettePieceCount == 2,
            "Equivalent layout refresh did not keep both silhouette frames in the same HOLD evidence chain.");
        Console.WriteLine("PASS HOLD silhouette stability survives equivalent one-pixel layout refresh");
    }

    private static void ProfileIsolation(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var before = profile.Models.Select(model => model.Prototypes.ToArray()).ToArray();
        var classifier = new ColorPieceClassifier(profile);
        var original = colors.Select(pair => classifier.ClassifyPixel(pair.Value)).ToArray();
        var derived = MinoHoldProfileFactory.Create(profile);
        Assert(derived.ProfileId != profile.ProfileId && !ReferenceEquals(derived, profile),
            "HOLD reused or mutated the original profile identity.");
        for (var index = 0; index < before.Length; index++)
        {
            Assert(profile.Models[index].Prototypes.SequenceEqual(before[index]), "HOLD mutated skin prototypes.");
            Assert(derived.Models[index].Prototypes.Count == before[index].Length * 6,
                "HOLD did not derive all brightness prototypes.");
        }
        Assert(colors.Select(pair => classifier.ClassifyPixel(pair.Value)).SequenceEqual(original),
            "HOLD changed ordinary pixel classification.");
    }

    private static void BrightAndDimPieces(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        foreach (var brightness in new[] { 1f, 0.7f, 0.45f, 0.3f })
        foreach (var kind in TetrominoKindExtensions.All)
        {
            var fixture = new Fixture(profile, colors);
            fixture.SetPiece(kind, brightness);
            Assert(fixture.Observe(1) is null, $"{kind}/{brightness}: a normal single frame was accepted.");
            var observation = fixture.Observe(2);
            Assert(observation?.State == HoldVisualState.Piece && observation.Piece == ToCellKind(kind),
                $"{kind}/{brightness}: two stable HOLD frames were not recognized ({observation}); " +
                $"colour={fixture.Recognizer.LastColorClassification}; footprint={fixture.Recognizer.LastFootprintSamples}.");
            Assert(observation!.TimestampTicks == 2 && observation.CaptureCompletedAtTicks == 7 &&
                observation.ProfileId.EndsWith(":hold-dim-v1", StringComparison.Ordinal) &&
                observation.SessionId == fixture.State.GetSessionId() &&
                observation.LayoutRevision == fixture.State.GetLayoutState().Revision,
                "HOLD source timing/profile/context metadata was lost.");
        }
    }

    private static void EmptyNeedsPositiveEvidence(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var fixture = new Fixture(profile, colors);
        Assert(fixture.Observe(1) is null, "One empty-looking frame was accepted.");
        Assert(fixture.Observe(2)?.State == HoldVisualState.Empty, "Two proven empty frames were rejected.");
        Assert(fixture.Recognizer.EmptyLayoutValidationCount == 2, "Empty omitted current-frame NEXT evidence.");

        fixture.FillHold(Bgra32.FromRgba(200, 200, 200));
        Assert(fixture.Observe(20) is null && fixture.Observe(21) is null,
            "No tetromino colour alone made a bright panel Empty.");
        fixture.FillHold(Bgra32.FromRgba(0, 0, 0, 0));
        Assert(fixture.Observe(30) is null && fixture.Observe(31) is null,
            "Insufficient opaque samples made HOLD Empty.");
        fixture.FillHold(Background);
        DrawPiece(fixture.Pixels, fixture.Hold, TetrominoKind.O, Bgra32.FromRgba(45, 45, 45));
        Assert(fixture.Observe(40) is null && fixture.Observe(41)?.Piece == CellKind.O,
            "A colourless O silhouette was not distinguished from Empty.");

        fixture.FillHold(Background);
        Fill(fixture.Pixels, fixture.Layout.NextSlots[0], Background);
        Assert(fixture.Observe(50) is null && fixture.Observe(51) is null,
            "A cached layout without visible NEXT made a dark screen Empty.");
        Fill(fixture.Pixels, new PixelRect(0, 0, Width, Height), Bgra32.FromRgba(0, 0, 0));
        Assert(fixture.Observe(60) is null && fixture.Observe(61) is null,
            "A complete menu blackout made HOLD Empty.");

        fixture = new Fixture(profile, colors);
        fixture.FillHold(Bgra32.FromRgba(12, 12, 12));
        Assert(fixture.Observe(1) is null, "First fade frame was accepted.");
        fixture.FillHold(Bgra32.FromRgba(32, 32, 32));
        Assert(fixture.Observe(2) is null, "Different fade luminance counted as stable empty evidence.");
        Assert(fixture.Observe(3)?.State == HoldVisualState.Empty,
            "A subsequently stable, proven dark background did not recover.");
    }

    private static void RejectUiAndAnimation(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var fixture = new Fixture(profile, colors);
        fixture.FillHold(colors[TetrominoKind.T]);
        Assert(fixture.Observe(1) is null && fixture.Observe(2) is null,
            "A single-colour full panel was recognized as a HOLD piece.");
        var labelAt = 10;
        foreach (var labelColor in new[] { Bgra32.FromRgba(220, 220, 220), colors[TetrominoKind.T] })
        {
            fixture.FillHold(Background);
            var rect = fixture.Hold;
            // A thick H-like label spanning most of the panel, but not mino cells.
            Fill(fixture.Pixels, new PixelRect(rect.X + 18, rect.Y + 10, 4, 31), labelColor);
            Fill(fixture.Pixels, new PixelRect(rect.X + 73, rect.Y + 10, 4, 31), labelColor);
            Fill(fixture.Pixels, new PixelRect(rect.X + 18, rect.Y + 24, 59, 4), labelColor);
            Assert(fixture.Observe(labelAt++) is null && fixture.Observe(labelAt++) is null,
                "A grey/coloured thick UI label was accepted as HOLD.");
        }

        fixture = new Fixture(profile, colors);
        fixture.FillHold(Background);
        Fill(fixture.Pixels, new PixelRect(fixture.Hold.Right - 10, fixture.Hold.Y, 10, fixture.Hold.Height),
            colors[TetrominoKind.S]);
        Assert(fixture.Observe(1) is null && fixture.Observe(2) is null,
            "Colour bleeding from neighboring UI was recognized as HOLD.");
        fixture.SetPiece(TetrominoKind.T);
        Assert(fixture.Observe(3) is null && fixture.Observe(4)?.Piece == CellKind.T,
            "Stable T did not recover after an invalid panel.");
        fixture.SetPiece(TetrominoKind.S);
        Assert(fixture.Observe(5) is null, "A one-frame challenger replaced T.");
        fixture.SetPiece(TetrominoKind.Z);
        Assert(fixture.Observe(6) is null, "Different animation frames accumulated confirmation.");
        fixture.SetPiece(TetrominoKind.L);
        Assert(fixture.Observe(7) is null && fixture.Observe(8)?.Piece == CellKind.L,
            "A stable challenger was not accepted after animation.");

        fixture = new Fixture(profile, colors);
        fixture.SetPiece(TetrominoKind.O, offsetX: -10);
        Assert(fixture.Observe(1) is null, "First moving piece frame was accepted.");
        fixture.SetPiece(TetrominoKind.O, offsetX: 10);
        Assert(fixture.Observe(2) is null, "A moving same-colour animation was accepted.");
        Assert(fixture.Observe(3)?.Piece == CellKind.O, "A stopped animation did not stabilize.");
    }

    private static void GeometryAndNeighborIsolation(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var fixture = new Fixture(profile, colors);
        var full = fixture.Layout;
        Assert(full.HoldSlot is { } hold && hold.X + hold.Width / 2 ==
            2 * (full.Board.X + full.Board.Width / 2) -
            (full.NextSlots[0].X + full.NextSlots[0].Width / 2), "HOLD was not mirrored from measured NEXT.");
        Assert(TetrioHoldSlotGeometry.Derive(full with { NextSlots = [] }) is null,
            "A board-only layout derived an arbitrary left UI ROI.");
        Assert(CreateLayout(80).HoldSlot is null, "An off-frame mirror was accepted.");
        Assert(TetrioHoldSlotGeometry.Derive(full with { CellSize = 1 }) is null,
            "Implausible cell size produced a HOLD slot.");

        fixture.SetPiece(TetrominoKind.T);
        var neighbor = CreateLayout(900);
        DrawPiece(fixture.Pixels, neighbor.HoldSlot!.Value, TetrominoKind.S, colors[TetrominoKind.S]);
        Assert(fixture.Observe(1) is null && fixture.Observe(2)?.Piece == CellKind.T,
            "Another player's HOLD contaminated the selected board.");
        var originalContext = fixture.State.GetLayoutState();
        fixture.State.SetLayout(neighbor);
        Assert(fixture.Observe(3) is null && fixture.Observe(4)?.Piece == CellKind.S,
            "Changing player did not reset HOLD evidence and use that player's panel.");
        Assert(!fixture.State.IsCurrentObservationContext(originalContext.SessionId,
            originalContext.Revision, 4), "Foreign layout observation context was accepted.");

        fixture = new Fixture(profile, colors);
        fixture.State.SetManualBoardRegion(new ManualBoardRegion(Width, Height, full.Board));
        Assert(fixture.State.GetLayout()?.HoldSlot is null && fixture.Observe(1) is null &&
            fixture.Observe(2) is null, "Manual board without measured NEXT did not fail closed.");
        fixture.State.SetLayout(full with { HoldSlot = full.NextSlots[0] });
        Assert(fixture.Observe(3) is null && fixture.Observe(4) is null,
            "An explicitly supplied overlapping HOLD ROI bypassed validation.");
        fixture.State.Reset();
        var noLayout = new TetrioVisionSessionState();
        var recognizer = new TetrioHoldRecognizer(profile, noLayout);
        Assert(recognizer.RecognizeHoldAsync(fixture.Frame(5), CancellationToken.None).Result is null &&
            noLayout.GetLayout() is null, "HOLD discovered a layout independently.");
    }

    private static void TemporalContextAndRefresh(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var fixture = new Fixture(profile, colors);
        fixture.SetPiece(TetrominoKind.J);
        Assert(fixture.Observe(10) is null && fixture.Observe(10) is null && fixture.Observe(11) is null,
            "A repeated source frame counted toward stabilization.");
        Assert(fixture.Observe(12)?.Piece == CellKind.J && fixture.Observe(13) is null,
            "HOLD failed stabilization or refreshed before its interval.");
        Assert(fixture.Observe(22)?.Piece == CellKind.J, "Unchanged HOLD did not publish a refresh.");
        Assert(fixture.Observe(21) is null && fixture.Observe(23) is null,
            "An old frame published or preserved a stale challenger.");
        Assert(fixture.Observe(32)?.Piece == CellKind.J, "Fresh evidence did not recover after an old frame.");

        var old = fixture.State.GetLayoutState();
        var newSession = fixture.State.ResetForRetry(100);
        fixture.State.SetLayout(fixture.Layout);
        Assert(!fixture.State.IsCurrentObservationContext(old.SessionId, old.Revision, 110) &&
            !fixture.State.IsCurrentObservationContext(newSession, fixture.State.GetLayoutState().Revision, 99),
            "Foreign session/pre-restart source time passed observation validation.");
        Assert(fixture.Observe(99) is null && fixture.Observe(101) is null &&
            fixture.Observe(102)?.SessionId == newSession, "HOLD history crossed Retry.");

        fixture = new Fixture(profile, colors);
        fixture.SetPiece(TetrominoKind.T);
        Assert(fixture.Observe(1) is null && fixture.Observe(1002) is null &&
            fixture.Observe(1003)?.Piece == CellKind.T,
            "Widely separated frames were treated as consecutive evidence.");
    }

    private static void CancellationAndStalePublication(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        foreach (var change in new[] { "session", "layout", "cancel" })
        {
            var fixture = new Fixture(profile, colors);
            fixture.SetPiece(TetrominoKind.T);
            Assert(fixture.Observe(1) is null, "Stale-publication fixture accepted the first frame.");
            using var cancellation = new CancellationTokenSource();
            using var memory = new CallbackMemory(fixture.Pixels);
            var frame = new CapturedFrame(memory.Memory, Width, Height, Width * 4, 2, 7);
            memory.OnRead = change switch
            {
                "session" => () => fixture.State.Reset(),
                "layout" => () => fixture.State.SetLayout(CreateLayout(900)),
                _ => cancellation.Cancel,
            };
            try
            {
                var observation = fixture.Recognizer.RecognizeHoldAsync(frame, cancellation.Token).Result;
                Assert(change != "cancel" && observation is null, $"{change} allowed stale HOLD publication.");
            }
            catch (OperationCanceledException) when (change == "cancel") { }
            Assert(fixture.Recognizer.PublishedObservationCount == 0,
                "A context change/cancellation advanced the publication counter.");
            fixture.State.SetLayout(fixture.Layout);
            Assert(fixture.Observe(3) is null && fixture.Observe(4)?.Piece == CellKind.T,
                $"{change} preserved an interrupted challenger or prevented fresh recovery.");
        }
    }

    private static void SharedLayoutAndMetadata(MinoColorProfile profile,
        IReadOnlyDictionary<TetrominoKind, Bgra32> colors)
    {
        var fixture = new Fixture(profile, colors);
        fixture.SetPiece(TetrominoKind.T);
        var next = new TetrioNextQueueRecognizer(new ColorPieceClassifier(profile), fixture.State);
        var observation = next.ClassifyNextAsync(fixture.Frame(100), CancellationToken.None).Result;
        Assert(observation is not null && observation.LayoutRevision == fixture.State.GetLayoutState().Revision &&
            observation.CaptureCompletedAtTicks == 105, "NEXT did not forward same-frame timing/layout metadata.");
        var searches = next.LayoutSearchCount;
        var revision = fixture.State.GetLayoutState().Revision;
        fixture.Observe(100);
        Assert(fixture.Observe(101)?.Piece == CellKind.T, "HOLD did not consume the shared NEXT layout.");
        var timings = new List<long>();
        for (var frame = 102; frame < 132; frame++)
        {
            fixture.Observe(frame);
            timings.Add(fixture.Recognizer.LastRecognitionElapsedTicks);
        }
        Assert(next.LayoutSearchCount == searches && fixture.State.GetLayoutState().Revision == revision,
            "HOLD added layout searches or changed shared geometry.");
        Assert(fixture.Recognizer.SampledFrameCount == 32 &&
            fixture.Recognizer.TotalRecognitionElapsedTicks > 0, "HOLD diagnostics omitted bounded sampling work.");
        timings.Sort();
        Console.WriteLine($"HOLD bounded ROI: median={timings[timings.Count / 2] * 1000.0 / Stopwatch.Frequency:F3} ms, additional layout scans=0");
    }

    private static TetrioScreenLayout CreateLayout(int boardLeft = 420, int cell = 20)
    {
        var slots = Enumerable.Range(0, 5).Select(index =>
            new PixelRect(boardLeft + (int)MathF.Round(10.35f * cell), 120 + (int)MathF.Round(1.7f * cell) + index * 3 * cell,
                5 * cell, (int)MathF.Round(2.55f * cell))).ToArray();
        var layout = new TetrioScreenLayout(Width, Height, cell,
            new PixelRect(boardLeft, 120, 10 * cell, 20 * cell), slots, 0.98f);
        return layout with { HoldSlot = TetrioHoldSlotGeometry.Derive(layout) };
    }

    private sealed class Fixture
    {
        private readonly IReadOnlyDictionary<TetrominoKind, Bgra32> _colors;
        private readonly int _cell;
        internal Fixture(MinoColorProfile profile, IReadOnlyDictionary<TetrominoKind, Bgra32> colors, int cell = 20)
        {
            _colors = colors; _cell = cell;
            Pixels = new byte[Width * Height * 4];
            Fill(Pixels, new PixelRect(0, 0, Width, Height), Background);
            Layout = CreateLayout(cell: cell);
            State.SetLayout(Layout);
            Recognizer = new TetrioHoldRecognizer(profile, State,
                new TetrioHoldRecognizerOptions { RefreshIntervalTicks = 10, MaximumEvidenceGapTicks = 1000 });
            for (var index = 0; index < 5; index++)
            {
                var kind = TetrominoKindExtensions.All[index];
                DrawPiece(Pixels, Layout.NextSlots[index], kind, colors[kind], cell: cell);
            }
        }
        internal byte[] Pixels { get; }
        internal TetrioScreenLayout Layout { get; }
        internal PixelRect Hold => Layout.HoldSlot!.Value;
        internal TetrioVisionSessionState State { get; } = new();
        internal TetrioHoldRecognizer Recognizer { get; }
        internal CapturedFrame Frame(long ticks) => new(Pixels, Width, Height, Width * 4, ticks, ticks + 5);
        internal HoldObservation? Observe(long ticks) =>
            Recognizer.RecognizeHoldAsync(Frame(ticks), CancellationToken.None).Result;
        internal void FillHold(Bgra32 color) => Fill(Pixels, Hold, color);
        internal void SetPiece(TetrominoKind kind, float brightness = 1, int offsetX = 0)
        {
            FillHold(Background);
            var color = _colors[kind];
            DrawPiece(Pixels, Hold, kind, Bgra32.FromRgba((byte)MathF.Round(color.R * brightness),
                (byte)MathF.Round(color.G * brightness), (byte)MathF.Round(color.B * brightness)), offsetX, _cell);
        }
    }

    private static void DrawPiece(byte[] pixels, PixelRect slot, TetrominoKind kind, Bgra32 color,
        int offsetX = 0, int cell = 20)
    {
        var shape = Shapes[kind];
        var left = slot.X + (slot.Width - (shape.Max(point => point.X) + 1) * cell) / 2 + offsetX;
        var top = slot.Y + (slot.Height - (shape.Max(point => point.Y) + 1) * cell) / 2;
        foreach (var point in shape)
            Fill(pixels, new PixelRect(left + point.X * cell + 1, top + point.Y * cell + 1, cell - 2, cell - 2), color);
    }

    private static void DrawPieceWithGlow(byte[] pixels, PixelRect slot, TetrominoKind kind,
        Bgra32 core, Bgra32 glow, int offsetX = 0, int cell = 20)
    {
        var shape = Shapes[kind];
        var left = slot.X + (slot.Width - (shape.Max(point => point.X) + 1) * cell) / 2 + offsetX;
        var top = slot.Y + (slot.Height - (shape.Max(point => point.Y) + 1) * cell) / 2;
        foreach (var point in shape)
        {
            var x = left + point.X * cell;
            var y = top + point.Y * cell;
            Fill(pixels, new PixelRect(x, y, cell, cell), glow);
            Fill(pixels, new PixelRect(x + 2, y + 2, cell - 4, cell - 4), core);
        }
    }

    private static void DrawHoldEdgeBevel(byte[] pixels, PixelRect slot)
    {
        Fill(pixels, new PixelRect(slot.X, slot.Y, slot.Width, 2), Bgra32.FromRgba(35, 35, 35));
        Fill(pixels, new PixelRect(slot.X, slot.Bottom - 2, slot.Width, 2), Bgra32.FromRgba(12, 12, 12));
        Fill(pixels, new PixelRect(slot.X, slot.Y, 2, slot.Height), Bgra32.FromRgba(29, 29, 29));
        Fill(pixels, new PixelRect(slot.Right - 2, slot.Y, 2, slot.Height), Bgra32.FromRgba(14, 14, 14));
    }

    private static void Fill(byte[] pixels, PixelRect rect, Bgra32 color)
    {
        for (var y = rect.Y; y < rect.Bottom; y++)
        for (var x = rect.X; x < rect.Right; x++)
        {
            var offset = (y * Width + x) * 4;
            pixels[offset] = color.B;
            pixels[offset + 1] = color.G;
            pixels[offset + 2] = color.R;
            pixels[offset + 3] = color.A;
        }
    }

    private sealed class CallbackMemory(byte[] pixels) : MemoryManager<byte>
    {
        internal Action? OnRead { get; set; }
        public override Span<byte> GetSpan()
        {
            var callback = OnRead;
            OnRead = null;
            callback?.Invoke();
            return pixels;
        }
        public override MemoryHandle Pin(int elementIndex = 0) => throw new NotSupportedException();
        public override void Unpin() { }
        protected override void Dispose(bool disposing) { }
    }

    private static CellKind ToCellKind(TetrominoKind kind) => Enum.Parse<CellKind>(kind.ToString());
    private static void Assert(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
