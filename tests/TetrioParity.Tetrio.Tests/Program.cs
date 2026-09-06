using System.Diagnostics;
using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using TetrioParity.Vision.Pixels;
using TetrioParity.Vision.Profiles;
using TetrioParity.Vision.Recognition;

namespace TetrioParity.Tetrio.Tests;

internal static class Program
{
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

    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            FastBoardSamplingTests.Run();
            SceneContinuityTests.Run();
            VisionSessionResetTests.Run();
            LockGenerationContractTests.RunAll();
            BoardPlacementCandidateTransportTests.RunAll();
            TemporalBoardTrackerTests.RunAll();

            var atlas = Decode(Path.Combine(AppContext.BaseDirectory, "assets", "skins", "mino_skin.png"));
            var atlasFrame = atlas.AsFrame();
            var profile = MinoSkinProfileBuilder.Build(atlasFrame, MinoSkinLayout.StandardConnected1024);
            HoldRecognizerTests.Run(profile, atlasFrame);
            var classifier = new ColorPieceClassifier(profile);
            classifier.WarmPixelLookup();
            var locator = new TetrioLayoutLocator(classifier);

            var synthetic = BuildSynthetic(atlasFrame);
            AssertLocate(locator, synthetic.AsFrame(), 19f, 21f, "synthetic");
            AssertLeftmostLayoutSelection(locator, atlasFrame);
            AssertFloorUnaffectedByTerrain(locator, atlasFrame);
            AssertFloorRejectsOneRowAliases(locator, atlasFrame);
            AssertManualBoardRecognition(classifier, atlasFrame);
            AssertDynamicLeftmostRecognition(classifier, atlasFrame);
            AssertMissingLayoutSearchBackoff(classifier, atlasFrame);
            AssertGarbagePixelRecognition(classifier);
            BenchmarkBoardCaptureObserver(classifier, locator, synthetic);
            AssertQueue(classifier, synthetic, [CellKind.S, CellKind.O, CellKind.Z, CellKind.I, CellKind.T], "synthetic");

            if (args.Length > 0)
            {
                var actual = Decode(args[0]);
                AssertLocate(locator, actual.AsFrame(), 14f, 28f, "reference");
                var expectedActual = args.Length > 1 ? ParseQueue(args[1]) : [CellKind.S, CellKind.O, CellKind.Z, CellKind.I, CellKind.T];
                AssertQueue(classifier, actual, expectedActual, "reference");
                AssertBoard(classifier, actual, "reference");
            }

            Console.WriteLine("PASS Tetrio layout locator");
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"FAIL {exception}");
            return 1;
        }
    }

    private static void AssertLocate(
        TetrioLayoutLocator locator,
        BgraFrame frame,
        float minimumCell,
        float maximumCell,
        string name)
    {
        if (!locator.TryLocate(frame, out var layout) || layout is null)
        {
            throw new InvalidOperationException($"Could not locate {name} layout.");
        }
        Assert(layout.NextSlots.Count == 5, $"{name}: NEXT slot count is not five.");
        Assert(layout.CellSize >= minimumCell && layout.CellSize <= maximumCell,
            $"{name}: unexpected cell size {layout.CellSize:F2}.");
        Assert(Math.Abs((layout.Board.X + (layout.Board.Width / 2.0)) - (frame.Width / 2.0)) < layout.CellSize * 2,
            $"{name}: board is not centered.");
        Assert(layout.Board.Width >= layout.CellSize * 9.4f && layout.Board.Height >= layout.CellSize * 18.5f,
            $"{name}: board rectangle is too small.");
        Console.WriteLine(
            $"{name}: cell={layout.CellSize:F2} board={layout.Board.X},{layout.Board.Y},{layout.Board.Width}x{layout.Board.Height} confidence={layout.Confidence:P1}");
    }

    private static void AssertManualBoardRecognition(ColorPieceClassifier classifier, BgraFrame atlas)
    {
        const int cell = 14, left = 1030;
        var scene = BuildLayoutScene(atlas, new SyntheticLayout(80, 260),
            new SyntheticLayout(left, left + 180, DrawInternalGrid: false));
        var bottom = (int)MathF.Round(scene.Height * 0.5f + 9.45f * cell);
        var region = new ManualBoardRegion(scene.Width, scene.Height, new PixelRect(left, bottom - 20 * cell, 10 * cell, 20 * cell));
        var state = new TetrioVisionSessionState();
        var oldSession = state.GetSessionId();
        var session = state.SetManualBoardRegion(region);
        Assert(session > oldSession && state.GetLayout()?.Board == region.Board,
            "Manual ROI did not start an independent pinned geometry session.");
        var recognizer = new TetrioNextQueueRecognizer(classifier, state);
        var frame = new CapturedFrame(scene.Pixels, scene.Width, scene.Height, scene.Stride, 100);
        var next = recognizer.ClassifyNextAsync(frame, CancellationToken.None).Result;
        next ??= recognizer.ClassifyNextAsync(frame with { TimestampTicks = 101 }, CancellationToken.None).Result;
        Assert(next is not null && next.Pieces.SequenceEqual(new[] { CellKind.S, CellKind.O, CellKind.Z, CellKind.I, CellKind.T }) &&
            state.GetLayout()?.Board == region.Board, "Pinned gridless right board lost NEXT or reverted to the auto-leftmost board.");
        var pinned = state.GetLayout()!;
        var revision = state.GetLayoutState().Revision;
        for (var attempt = 0; attempt < 4; attempt++)
        {
            Assert(!state.TrySetLayout(pinned with { Board = pinned.Board with { Y = pinned.Board.Y + cell } },
                session, out _, out _, out _), "Automatic locator moved a manually pinned field.");
        }
        Assert(state.GetLayoutState().Revision == revision, "Rejected auto geometry changed the pinned epoch.");
        Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
            left + 1, bottom - cell + 1, cell - 2, cell - 2, AtlasColor(atlas, TetrominoKind.Z));
        var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
        boardRecognizer.ObserveCapturedFrame(frame);
        var evidence = state.TakeBoardFrameEvidence(100, session, revision);
        Assert(evidence.Length == 1 && evidence[0].Cells[190] == CellKind.Z,
            "Manually selected bottom row was clipped or sampled one row above.");
        // Two consecutive resized frames must not touch old NEXT rectangles even
        // during the 50 ms layout refresh backoff.
        for (var time = 200; time <= 201; time++)
            Assert(recognizer.ClassifyNextAsync(frame with { Width = 800, TimestampTicks = time }, CancellationToken.None).Result is null,
                "Resized capture was read using stale pinned rectangles.");
        _ = state.ResetForRetry(300);
        Assert(state.GetLayout()?.Board == region.Board && state.GetManualBoardRegion() == region,
            "Retry erased a user's calibrated board.");
        _ = state.SetManualBoardRegion(null);
        Assert(state.GetLayout() is null && state.GetManualBoardRegion() is null,
            "Returning to automatic mode retained a stale pin.");
        var calibratedSession = state.SetManualBoardRegion(region, 1000);
        Assert(!state.ObserveInput(new InputSignal(GameAction.HardDrop, KeyTransition.Down, 999)) &&
            state.ResetForRetry(999) == calibratedSession &&
            !state.GetBootstrapState(calibratedSession).RestartPending,
            "A pre-calibration input or Retry contaminated the new session.");
        Console.WriteLine("PASS manual board pin, independent NEXT, bottom row, Retry, resize and auto reset");
    }

    private static void AssertFloorRejectsOneRowAliases(TetrioLayoutLocator locator, BgraFrame atlas)
    {
        foreach (var cell in new[] { 12, 20, 24 })
        foreach (var offsetRows in new[] { -1, 1 })
        foreach (var garbageHole in new[] { -1, 0, 4, 9 })
        {
            const int left = 480;
            var scene = BuildLayoutScene(atlas, new SyntheticLayout(left,
                left + (int)MathF.Round(12.85f * cell), CellSize: cell, VerticalOffset: offsetRows * cell));
            var predicted = (int)MathF.Round(scene.Height * 0.5f + 9.45f * cell);
            var bottom = predicted + offsetRows * cell;
            var top = bottom - 20 * cell;
            // Hidden grid rows can make an above-floor 20-row crop look complete.
            Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride, left, top - 2 * cell,
                10 * cell, 2 * cell, new Bgra32(10, 10, 12));
            for (var column = 0; column <= 10; column++)
                Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                    left + column * cell, top - 2 * cell, 1, 2 * cell, new Bgra32(24, 24, 27));
            for (var row = 1; row <= 2; row++)
                Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                    left, top - row * cell, 10 * cell, 1, new Bgra32(24, 24, 27));
            Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                left - 2, bottom - 1, 10 * cell + 4, 2, new Bgra32(24, 24, 27));
            // A strong footer / internal terrain edge sits exactly at the guessed
            // floor; brightness and expected centre cannot identify the real one.
            Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                left - 2, predicted, 10 * cell + 4, 1, new Bgra32(150, 150, 150));
            if (garbageHole >= 0)
            {
                // Connected/flat garbage can hide every inner cell edge except
                // the hole itself; a real floor must remain usable in this skin.
                Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                    left, bottom - cell + 1, 10 * cell, cell - 2, new Bgra32(110, 110, 110));
                Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                    left + garbageHole * cell, bottom - cell + 1, cell, cell - 2, new Bgra32(10, 10, 12));
            }
            Assert(locator.TryLocate(scene.AsFrame(), out var layout) && layout is not null,
                $"Shifted field not located: cell={cell} offset={offsetRows}.");
            Assert(Math.Abs(layout!.Board.Bottom - bottom) <= 2 && Math.Abs(layout.Board.Y - top) <= 2,
                $"One-row alias accepted: cell={cell} offset={offsetRows} board={layout.Board} expected bottom={bottom}.");
        }
        Console.WriteLine("PASS shifted fields reject internal-floor and external-footer one-row aliases");
    }

    private static void AssertFloorUnaffectedByTerrain(TetrioLayoutLocator locator, BgraFrame atlas)
    {
        foreach (var cell in new[] { 12, 20, 24 })
        foreach (var filledRows in new[] { 0, 1, 2, 3, 8 })
        {
            const int left = 480;
            var scene = BuildLayoutScene(atlas,
                new SyntheticLayout(left, left + (int)MathF.Round(12.85f * cell), CellSize: cell));
            var bottom = (int)MathF.Round(scene.Height * 0.5f + 9.45f * cell);
            // Real fields have a faint floor, not the bright test-only border.
            Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                left - 2, bottom - 1, 10 * cell + 4, 2, new Bgra32(24, 24, 27));
            for (var row = 0; row < filledRows; row++)
            for (var column = 0; column < 10; column++)
            {
                if (column == 4) continue;
                Fill(scene.Pixels, scene.Width, scene.Height, scene.Stride,
                    left + column * cell + 1, bottom - (row + 1) * cell + 1,
                    cell - 2, cell - 2, AtlasColor(atlas, row % 2 == 0 ? TetrominoKind.O : TetrominoKind.I));
            }
            Assert(locator.TryLocate(scene.AsFrame(), out var layout) && layout is not null,
                $"Terrain frame not located: cell={cell}, rows={filledRows}.");
            Assert(Math.Abs(layout!.Board.Bottom - bottom) <= 2 &&
                   Math.Abs(layout.Board.Y - (bottom - 20 * cell)) <= 2 &&
                   Math.Abs(layout.Board.X - left) <= 2,
                $"Terrain moved the grid: cell={cell}, rows={filledRows}, board={layout.Board}, expected bottom={bottom}.");
        }
        Console.WriteLine("PASS faint floor remains anchored with bright stacks and garbage-like rows");
    }

    private static void AssertLeftmostLayoutSelection(
        TetrioLayoutLocator locator,
        BgraFrame atlas)
    {
        var twoBoards = BuildLayoutScene(
            atlas,
            new SyntheticLayout(130, 310, DegradedQueue: true),
            new SyntheticLayout(1030, 1210));
        AssertSelectedBoardLeft(locator, twoBoards, 130, "two boards, right higher score");

        var threeBoards = BuildLayoutScene(
            atlas,
            new SyntheticLayout(60, 240),
            new SyntheticLayout(600, 780),
            new SyntheticLayout(1120, 1300));
        AssertSelectedBoardLeft(locator, threeBoards, 60, "three boards");

        var leftBoardWithoutNext = BuildLayoutScene(
            atlas,
            new SyntheticLayout(70, 250, DrawQueue: false),
            new SyntheticLayout(1050, 1230));
        AssertSelectedBoardLeft(
            locator,
            leftBoardWithoutNext,
            70,
            "left board without NEXT",
            expectedNextSlotCount: 0);

        var edgeBoardWithoutNext = BuildLayoutScene(
            atlas,
            new SyntheticLayout(0, 180, DrawQueue: false),
            new SyntheticLayout(1050, 1230));
        AssertSelectedBoardLeft(
            locator,
            edgeBoardWithoutNext,
            0,
            "frame-edge left board without NEXT",
            expectedNextSlotCount: 0);

        var smallLeftWithoutNext = BuildLayoutScene(
            atlas,
            new SyntheticLayout(80, 209, CellSize: 10, DrawQueue: false),
            new SyntheticLayout(900, 1131, CellSize: 18));
        AssertSelectedBoardLeft(
            locator,
            smallLeftWithoutNext,
            80,
            "mixed scale, small left without NEXT",
            expectedNextSlotCount: 0);

        var borderOnlyPanel = BuildLayoutScene(
            atlas,
            new SyntheticLayout(
                70,
                250,
                DrawQueue: false,
                DrawInternalGrid: false),
            new SyntheticLayout(1050, 1230));
        AssertSelectedBoardLeft(
            locator,
            borderOnlyPanel,
            1050,
            "left border-only panel");

        var fakeLeftQueue = BuildLayoutScene(
            atlas,
            new SyntheticLayout(320, 500, DrawBoard: false),
            new SyntheticLayout(1050, 1230));
        AssertSelectedBoardLeft(locator, fakeLeftQueue, 1050, "left fake NEXT column");

        var invalidColumns = Enumerable.Range(0, 13)
            .Select(index => new SyntheticLayout(
                BoardLeft: 0,
                QueueCenterX: 70 + (index * 70),
                DegradedQueue: index % 2 == 0,
                DrawBoard: false))
            .Append(new SyntheticLayout(1100, 1280))
            .ToArray();
        var noisyInvalidColumns = BuildLayoutScene(atlas, invalidColumns);
        AssertSelectedBoardLeft(
            locator,
            noisyInvalidColumns,
            1100,
            "many invalid NEXT columns before real board");

        var smallLeftLargeRight = BuildLayoutScene(
            atlas,
            new SyntheticLayout(80, 209, DegradedQueue: true, CellSize: 10),
            new SyntheticLayout(900, 1131, CellSize: 18));
        AssertSelectedBoardLeft(locator, smallLeftLargeRight, 80, "mixed scale, small left");

        var largeLeftSmallRight = BuildLayoutScene(
            atlas,
            new SyntheticLayout(80, 311, DegradedQueue: true, CellSize: 18),
            new SyntheticLayout(900, 1029, CellSize: 10));
        AssertSelectedBoardLeft(locator, largeLeftSmallRight, 80, "mixed scale, large left");
    }

    private static void AssertDynamicLeftmostRecognition(
        ColorPieceClassifier classifier,
        BgraFrame atlas)
    {
        var rightOnly = BuildLayoutScene(atlas, new SyntheticLayout(1050, 1230));
        var leftAndRight = BuildLayoutScene(
            atlas,
            new SyntheticLayout(130, 310, DrawQueue: false),
            new SyntheticLayout(1050, 1230));
        var state = new TetrioVisionSessionState();
        var recognizer = new TetrioNextQueueRecognizer(classifier, state);
        var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
        var startedAt = Stopwatch.GetTimestamp();

        _ = recognizer.ClassifyNextAsync(
            new CapturedFrame(
                rightOnly.Pixels,
                rightOnly.Width,
                rightOnly.Height,
                rightOnly.Stride,
                startedAt),
            CancellationToken.None).Result;
        _ = boardRecognizer.RecognizeAsync(
            new CapturedFrame(
                rightOnly.Pixels,
                rightOnly.Width,
                rightOnly.Height,
                rightOnly.Stride,
                startedAt),
            CancellationToken.None).Result;
        var initial = state.GetLayoutState();
        Assert(initial.Layout is not null &&
            Math.Abs(initial.Layout.Board.X - 1050) <= initial.Layout.CellSize,
            "Dynamic scene did not initially select the only right board.");

        var switchedAt = startedAt;
        NextObservation? switchedNext = null;
        for (var confirmation = 1; confirmation <= 3; confirmation++)
        {
            switchedAt += TetrioNextQueueRecognizer.LayoutRefreshIntervalTicks;
            switchedNext = recognizer.ClassifyNextAsync(
                new CapturedFrame(
                    leftAndRight.Pixels,
                    leftAndRight.Width,
                    leftAndRight.Height,
                    leftAndRight.Stride,
                    switchedAt),
                CancellationToken.None).Result;
        }

        Assert(switchedNext is null && state.GetQueueState().Queue.Length == 0,
            "A confirmed grid-only left board fabricated or retained a NEXT queue.");
        var switched = state.GetLayoutState();
        Assert(switched.Layout is not null &&
            Math.Abs(switched.Layout.Board.X - 130) <= switched.Layout.CellSize,
            "A left board appearing at the same resolution did not replace the cached right board.");
        Assert(switched.Revision > initial.Revision,
            "Switching the selected board did not advance LayoutRevision.");
        var lineageBreak = boardRecognizer.RecognizeAsync(
            new CapturedFrame(
                leftAndRight.Pixels,
                leftAndRight.Width,
                leftAndRight.Height,
                leftAndRight.Stride,
                switchedAt),
            CancellationToken.None).Result;
        Assert(lineageBreak?.Evidence == BoardEvidenceKind.HistoryLost &&
            lineageBreak.SourceId.EndsWith("layout-changed-history-lost", StringComparison.Ordinal),
            "Changing the selected board did not explicitly break the old visual lineage.");
        var afterLineageBreak = boardRecognizer.RecognizeAsync(
            new CapturedFrame(
                leftAndRight.Pixels,
                leftAndRight.Width,
                leftAndRight.Height,
                leftAndRight.Stride,
                switchedAt + 1),
            CancellationToken.None).Result;
        Assert(afterLineageBreak?.Evidence != BoardEvidenceKind.HistoryLost,
            "A single layout replacement emitted HistoryLost more than once.");

        var searchesBeforeCadenceCheck = recognizer.LayoutSearchCount;
        var frameStep = Stopwatch.Frequency / 60;
        var cadenceStarted = Stopwatch.GetTimestamp();
        for (var index = 1; index <= 60; index++)
        {
            _ = recognizer.ClassifyNextAsync(
                new CapturedFrame(
                    leftAndRight.Pixels,
                    leftAndRight.Width,
                    leftAndRight.Height,
                    leftAndRight.Stride,
                    switchedAt + (index * frameStep)),
                CancellationToken.None).Result;
        }

        var cadenceElapsed = Stopwatch.GetElapsedTime(cadenceStarted);
        var cadenceSearches = recognizer.LayoutSearchCount - searchesBeforeCadenceCheck;
        Assert(cadenceSearches is >= 14 and <= 21,
            $"60 Hz cadence performed {cadenceSearches} heavy searches instead of a bounded ~20 Hz refresh.");
        Assert(state.GetLayoutState().Revision == switched.Revision,
            "Equivalent periodic detections churned LayoutRevision and reset recognition lineage.");
        var retryAt = switchedAt + Stopwatch.Frequency + 1;
        var retrySession = state.ResetForRetry(retryAt);
        _ = recognizer.ClassifyNextAsync(
            new CapturedFrame(
                rightOnly.Pixels,
                rightOnly.Width,
                rightOnly.Height,
                rightOnly.Stride,
                retryAt + 1),
            CancellationToken.None).Result;
        var afterRetry = state.GetLayoutState();
        Assert(afterRetry.SessionId == retrySession && afterRetry.Layout is not null &&
            Math.Abs(afterRetry.Layout.Board.X - 1050) <= afterRetry.Layout.CellSize,
            "Retry/session reset reused the previous layout instead of locating the current scene.");
        Console.WriteLine(
            $"dynamic leftmost: revision {initial.Revision}->{switched.Revision}, " +
            $"heavySearches={cadenceSearches}/60 elapsed={cadenceElapsed.TotalMilliseconds:F1} ms");
    }

    private static void AssertMissingLayoutSearchBackoff(
        ColorPieceClassifier classifier,
        BgraFrame atlas)
    {
        var blankScene = BuildLayoutScene(atlas);
        var state = new TetrioVisionSessionState();
        var recognizer = new TetrioNextQueueRecognizer(classifier, state);
        var startedAt = Stopwatch.GetTimestamp();
        var frameStep = Stopwatch.Frequency / 60;
        for (var index = 0; index < 60; index++)
        {
            _ = recognizer.ClassifyNextAsync(
                new CapturedFrame(
                    blankScene.Pixels,
                    blankScene.Width,
                    blankScene.Height,
                    blankScene.Stride,
                    startedAt + (index * frameStep)),
                CancellationToken.None).Result;
        }

        Assert(state.GetLayout() is null,
            "A blank scene unexpectedly produced a layout.");
        Assert(recognizer.LayoutSearchCount is >= 14 and <= 21,
            $"Missing-layout backoff performed {recognizer.LayoutSearchCount} searches for 60 frames.");
        Console.WriteLine(
            $"missing layout backoff: heavySearches={recognizer.LayoutSearchCount}/60");
    }

    private static void AssertSelectedBoardLeft(
        TetrioLayoutLocator locator,
        DecodedBgra image,
        int expectedLeft,
        string name,
        int? expectedNextSlotCount = null)
    {
        if (!locator.TryLocate(image.AsFrame(), out var layout) || layout is null)
        {
            throw new InvalidOperationException($"{name}: no valid layout was located.");
        }

        Assert(Math.Abs(layout.Board.X - expectedLeft) <= layout.CellSize,
            $"{name}: expected left board near x={expectedLeft}, got x={layout.Board.X}.");
        Assert(layout.Board.X >= 0 && layout.Board.Y >= 0 &&
            layout.Board.X + layout.Board.Width <= image.Width &&
            layout.Board.Y + layout.Board.Height <= image.Height,
            $"{name}: selected board is outside the frame.");
        if (expectedNextSlotCount is { } slotCount)
        {
            Assert(layout.NextSlots.Count == slotCount,
                $"{name}: expected {slotCount} NEXT slots, got {layout.NextSlots.Count}.");
        }

        Console.WriteLine(
            $"{name}: selected board x={layout.Board.X} cell={layout.CellSize:F2} confidence={layout.Confidence:P1}");
    }

    private static void BenchmarkBoardCaptureObserver(
        ColorPieceClassifier classifier,
        TetrioLayoutLocator locator,
        DecodedBgra image)
    {
        if (!locator.TryLocate(image.AsFrame(), out var layout) || layout is null)
        {
            throw new InvalidOperationException("Capture observer benchmark could not locate layout.");
        }

        const int iterations = 200;
        var state = new TetrioVisionSessionState();
        state.SetLayout(layout);
        var recognizer = new TetrioBoardRecognizer(classifier, state);
        var frame = new CapturedFrame(
            image.Pixels,
            image.Width,
            image.Height,
            image.Stride,
            TimestampTicks: 1,
            CaptureCompletedAtTicks: 2);
        recognizer.ObserveCapturedFrame(frame);
        var started = Stopwatch.GetTimestamp();
        for (var index = 0; index < iterations; index++)
        {
            recognizer.ObserveCapturedFrame(frame with
            {
                TimestampTicks = index + 10,
                CaptureCompletedAtTicks = index + 11,
            });
        }

        var elapsed = Stopwatch.GetElapsedTime(started);
        var meanMicroseconds = elapsed.TotalMicroseconds / iterations;
        Assert(meanMicroseconds < 8_000,
            $"Capture-side 10x20 sampling exceeded half the 60 Hz frame budget: {meanMicroseconds:F1} us.");
        Console.WriteLine(
            $"capture-side board sampling mean={meanMicroseconds:F1} us ({iterations} iterations)");
    }

    private static void AssertGarbagePixelRecognition(
        ColorPieceClassifier classifier)
    {
        const int cell = 20;
        const int width = 10 * cell;
        const int height = 20 * cell;
        const int stride = width * 4;
        var pixels = new byte[stride * height];
        Fill(pixels, width, height, stride, 0, 0, width, height,
            new Bgra32(10, 10, 12));

        for (var x = 0; x < 10; x++)
        {
            if (x != 4)
            {
                Fill(pixels, width, height, stride,
                    x * cell, height - cell, cell, cell,
                    new Bgra32(128, 128, 128));
            }
        }

        // A single grey UI-like cell must be rejected by the structural row
        // filter rather than entering the locked board as garbage.
        Fill(pixels, width, height, stride,
            0, height - (2 * cell), cell, cell,
            new Bgra32(128, 128, 128));

        var state = new TetrioVisionSessionState();
        state.SetLayout(new TetrioScreenLayout(
            width,
            height,
            cell,
            new PixelRect(0, 0, width, height),
            Array.Empty<PixelRect>(),
            1f));
        var recognizer = new TetrioBoardRecognizer(classifier, state);
        var frame = new CapturedFrame(pixels, width, height, stride, 1);
        Assert(recognizer.RecognizeAsync(frame, CancellationToken.None).Result is null,
            "Pixel garbage fixture committed before initial consensus.");
        var observation = recognizer.RecognizeAsync(
            frame with { TimestampTicks = 2 },
            CancellationToken.None).Result;
        Assert(observation?.Evidence == BoardEvidenceKind.InitialConsensus,
            "Grey pixel garbage row did not reach the board recognizer.");

        for (var x = 0; x < 10; x++)
        {
            var expected = x == 4 ? CellKind.Empty : CellKind.Garbage;
            Assert(observation!.Board[x, 0] == expected,
                $"Pixel garbage row produced {observation.Board[x, 0]} at column {x + 1}.");
        }

        Assert(observation!.Board[0, 1] == CellKind.Empty,
            "A sparse grey pixel was accepted as structural garbage.");
        Console.WriteLine("PASS grey pixels -> structural garbage row -> board snapshot");
    }

    private static void AssertBoard(ColorPieceClassifier classifier, DecodedBgra image, string name)
    {
        var state = new TetrioVisionSessionState();
        var nextRecognizer = new TetrioNextQueueRecognizer(classifier, state);
        var boardRecognizer = new TetrioBoardRecognizer(classifier, state);
        BoardObservation? observation = null;
        for (var index = 0; index < 4 && observation is null; index++)
        {
            var frame = new CapturedFrame(image.Pixels, image.Width, image.Height, image.Stride, index + 1);
            _ = nextRecognizer.ClassifyNextAsync(frame, CancellationToken.None).Result;
            observation = boardRecognizer.RecognizeAsync(frame, CancellationToken.None).Result;
        }

        if (observation is null)
        {
            throw new InvalidOperationException($"{name}: board was not accepted.");
        }

        var occupied = 0;
        for (var y = 0; y < 20; y++)
        {
            for (var x = 0; x < 10; x++)
            {
                occupied += observation.Board.IsOccupied(x, y) ? 1 : 0;
            }
        }

        Assert(occupied > 0, $"{name}: board contains no locked cells.");
        var evaluation = new CheckerboardParityAnalyzer().Evaluate(observation.Board);
        var heights = Enumerable.Range(0, 10).Select(observation.Board.GetSurfaceHeight);
        var paritySummary = evaluation.Parity is { } parity
            ? $"reference={evaluation.ReferenceRowNumber} left={parity.Left.Type} right={parity.Right.Type}"
            : "reference=n/a parity=n/a";
        Console.WriteLine($"{name}: boardCells={occupied} heights={string.Join(',', heights)} axis={evaluation.AxisColumnNumber} {paritySummary} confidence={observation.Confidence:P1}");
        PrintBoard(observation.Board);
    }

    private static void PrintBoard(BoardSnapshot board)
    {
        var row = new char[10];
        for (var y = 19; y >= 0; y--)
        {
            for (var x = 0; x < 10; x++)
            {
                row[x] = board[x, y] switch
                {
                    CellKind.Empty => '.',
                    CellKind.Garbage => '#',
                    var kind => kind.ToString()[0],
                };
            }

            Console.WriteLine($"{y + 1,2}|{new string(row)}|");
        }
    }
    private static CellKind[] ParseQueue(string text)
    {
        return text.Select(character => char.ToUpperInvariant(character) switch
        {
            'I' => CellKind.I,
            'J' => CellKind.J,
            'L' => CellKind.L,
            'O' => CellKind.O,
            'S' => CellKind.S,
            'T' => CellKind.T,
            'Z' => CellKind.Z,
            _ => throw new ArgumentException($"Unknown queue character {character}.", nameof(text)),
        }).ToArray();
    }

    private static void AssertQueue(
        ColorPieceClassifier classifier,
        DecodedBgra image,
        CellKind[] expected,
        string name)
    {
        var state = new TetrioVisionSessionState();
        var recognizer = new TetrioNextQueueRecognizer(classifier, state);
        var frame = new CapturedFrame(image.Pixels, image.Width, image.Height, image.Stride, 1);
        var observation = recognizer.ClassifyNextAsync(frame, CancellationToken.None).Result;
        observation ??= recognizer.ClassifyNextAsync(frame with { TimestampTicks = 2 }, CancellationToken.None).Result;
        if (observation is null)
        {
            var layout = state.GetLayout();
            if (layout is not null)
            {
                var pixels = image.AsFrame();
                foreach (var slot in layout.NextSlots)
                {
                    var raw = classifier.ClassifyRoi(pixels, slot);
                    Console.WriteLine($"{name}: raw={raw.Kind}/{raw.Candidate} confidence={raw.Confidence:P1} evidence={raw.EvidenceSamples}");
                }
            }

            throw new InvalidOperationException($"{name}: NEXT queue was not accepted.");
        }
        Assert(observation.Pieces.SequenceEqual(expected),
            $"{name}: expected {string.Join(',', expected)} but got {string.Join(',', observation.Pieces)}.");
        var heartbeatAt = observation.TimestampTicks + TetrioNextQueueRecognizer.LayoutRefreshIntervalTicks;
        Assert(recognizer.ClassifyNextAsync(frame with { TimestampTicks = heartbeatAt - 1 }, CancellationToken.None).Result is null,
            $"{name}: unchanged NEXT was republished before the bounded refresh interval.");
        var heartbeat = recognizer.ClassifyNextAsync(frame with { TimestampTicks = heartbeatAt }, CancellationToken.None).Result;
        Assert(heartbeat is not null && heartbeat.Pieces.SequenceEqual(expected) &&
            heartbeat.TimestampTicks == heartbeatAt && heartbeat.QueueEpoch == observation.QueueEpoch,
            $"{name}: unchanged NEXT did not refresh without inventing a queue shift.");
        Console.WriteLine($"{name}: next={string.Join("", observation.Pieces)} confidence={observation.Confidence:P1}");
    }

    private static DecodedBgra BuildSynthetic(BgraFrame atlas)
    {
        const int width = 1280;
        const int height = 720;
        const int stride = width * 4;
        const int cell = 20;
        var pixels = new byte[stride * height];
        Fill(pixels, width, height, stride, 0, 0, width, height, new Bgra32(29, 23, 17));
        Fill(pixels, width, height, stride, 540, 134, 200, 400, new Bgra32(10, 10, 12));
        Fill(pixels, width, height, stride, 538, 533, 204, 2, new Bgra32(220, 220, 220));

        var queue = new[]
        {
            TetrominoKind.S,
            TetrominoKind.O,
            TetrominoKind.Z,
            TetrominoKind.I,
            TetrominoKind.T,
        };

        for (var index = 0; index < queue.Length; index++)
        {
            var kind = queue[index];
            var shape = Shapes[kind];
            var columns = shape.Max(point => point.X) + 1;
            var rows = shape.Max(point => point.Y) + 1;
            var left = 800 - ((columns * cell) / 2);
            var top = 190 + (index * 59) - ((rows * cell) / 2);
            var color = AtlasColor(atlas, kind);
            foreach (var point in shape)
            {
                Fill(pixels, width, height, stride,
                    left + (point.X * cell), top + (point.Y * cell), cell, cell, color);
            }
        }

        return new DecodedBgra(pixels, width, height, stride);
    }

    private static DecodedBgra BuildLayoutScene(
        BgraFrame atlas,
        params SyntheticLayout[] layouts)
    {
        const int width = 1600;
        const int height = 720;
        const int stride = width * 4;
        var pixels = new byte[stride * height];
        Fill(pixels, width, height, stride, 0, 0, width, height, new Bgra32(29, 23, 17));

        var queue = new[]
        {
            TetrominoKind.S,
            TetrominoKind.O,
            TetrominoKind.Z,
            TetrominoKind.I,
            TetrominoKind.T,
        };
        int[] degradedX = [-4, 3, -2, 4, -3];
        int[] degradedY = [0, 3, -2, 2, -1];

        foreach (var layout in layouts)
        {
            var cell = layout.CellSize;
            var boardBottom = (int)MathF.Round((height * 0.5f) + (9.45f * cell)) + layout.VerticalOffset;
            var boardTop = boardBottom - (20 * cell);
            if (layout.DrawBoard)
            {
                DrawSyntheticBoard(
                    pixels,
                    width,
                    height,
                    stride,
                    layout.BoardLeft,
                    boardTop,
                    cell,
                    layout.DrawInternalGrid);
            }

            if (!layout.DrawQueue)
            {
                continue;
            }

            for (var index = 0; index < queue.Length; index++)
            {
                var kind = queue[index];
                var shape = Shapes[kind];
                var columns = shape.Max(point => point.X) + 1;
                var rows = shape.Max(point => point.Y) + 1;
                var centerX = layout.QueueCenterX + (layout.DegradedQueue ? degradedX[index] : 0);
                var centerY = boardTop + (3 * cell) +
                    (index * (int)MathF.Round(cell * 2.93f)) +
                    (layout.DegradedQueue ? degradedY[index] : 0);
                var left = centerX - ((columns * cell) / 2);
                var top = centerY - ((rows * cell) / 2);
                var color = AtlasColor(atlas, kind);
                foreach (var point in shape)
                {
                    Fill(
                        pixels,
                        width,
                        height,
                        stride,
                        left + (point.X * cell),
                        top + (point.Y * cell),
                        cell,
                        cell,
                        color);
                }
            }
        }

        return new DecodedBgra(pixels, width, height, stride);
    }

    private static void DrawSyntheticBoard(
        byte[] pixels,
        int frameWidth,
        int frameHeight,
        int stride,
        int left,
        int top,
        int cell,
        bool drawInternalGrid)
    {
        Fill(
            pixels,
            frameWidth,
            frameHeight,
            stride,
            left,
            top,
            10 * cell,
            20 * cell,
            new Bgra32(10, 10, 12));

        if (drawInternalGrid)
        {
            for (var column = 0; column <= 10; column++)
            {
                Fill(
                    pixels,
                    frameWidth,
                    frameHeight,
                    stride,
                    left + (column * cell),
                    top,
                    1,
                    20 * cell,
                    new Bgra32(24, 24, 27));
            }

            for (var row = 0; row <= 20; row++)
            {
                Fill(
                    pixels,
                    frameWidth,
                    frameHeight,
                    stride,
                    left,
                    top + (row * cell),
                    10 * cell,
                    1,
                    new Bgra32(24, 24, 27));
            }
        }

        Fill(
            pixels,
            frameWidth,
            frameHeight,
            stride,
            left - 2,
            top + (20 * cell) - 1,
            (10 * cell) + 4,
            2,
            new Bgra32(220, 220, 220));
    }

    private static Bgra32 AtlasColor(BgraFrame atlas, TetrominoKind kind)
    {
        var (tileX, tileY) = kind switch
        {
            TetrominoKind.Z => (1, 0),
            TetrominoKind.L => (4, 0),
            TetrominoKind.O => (7, 0),
            TetrominoKind.S => (10, 0),
            TetrominoKind.I => (1, 5),
            TetrominoKind.J => (4, 5),
            TetrominoKind.T => (7, 5),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        return atlas.GetPixel((tileX * 64) + 32, (tileY * 64) + 32);
    }

    private static void Fill(
        byte[] pixels,
        int frameWidth,
        int frameHeight,
        int stride,
        int x,
        int y,
        int width,
        int height,
        Bgra32 color)
    {
        for (var row = Math.Max(0, y); row < Math.Min(frameHeight, y + height); row++)
        {
            for (var column = Math.Max(0, x); column < Math.Min(frameWidth, x + width); column++)
            {
                var offset = (row * stride) + (column * 4);
                pixels[offset] = color.B;
                pixels[offset + 1] = color.G;
                pixels[offset + 2] = color.R;
                pixels[offset + 3] = byte.MaxValue;
            }
        }
    }

    private static DecodedBgra Decode(string path)
    {
        using var stream = File.OpenRead(path);
        var decoder = BitmapDecoder.Create(
            stream,
            BitmapCreateOptions.PreservePixelFormat,
            BitmapCacheOption.OnLoad);
        BitmapSource source = decoder.Frames[0];
        if (source.Format != PixelFormats.Bgra32)
        {
            source = new FormatConvertedBitmap(source, PixelFormats.Bgra32, null, 0);
        }

        var stride = checked(source.PixelWidth * 4);
        var pixels = new byte[checked(stride * source.PixelHeight)];
        source.CopyPixels(pixels, stride, 0);
        return new DecodedBgra(pixels, source.PixelWidth, source.PixelHeight, stride);
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private sealed record DecodedBgra(byte[] Pixels, int Width, int Height, int Stride)
    {
        internal BgraFrame AsFrame() => new(Pixels, Width, Height, Stride);
    }

    private sealed record SyntheticLayout(
        int BoardLeft,
        int QueueCenterX,
        bool DegradedQueue = false,
        bool DrawBoard = true,
        int CellSize = 14,
        bool DrawQueue = true,
        bool DrawInternalGrid = true,
        int VerticalOffset = 0);
}
