using System.Diagnostics;
using System.Security.Cryptography;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Benchmarking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision.Recognition;

/// <summary>Paired production-recognizer/host measurements; no CURRENT vision or search.</summary>
internal static class HoldVisionBenchmark
{
    private const int RoiCallsPerBatch = 128, HostFramesPerRun = 120, WarmupHostFrames = 24;

    internal static async Task RunAsync(BenchmarkOptions options)
    {
        var skin = HoldVisionSkin.Load();
        CellKind[] kinds = [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];
        var fixtures = kinds.SelectMany(kind => new[] { new HoldVisionFixture(skin, kind, 1f),
            new HoldVisionFixture(skin, kind, 0.3f), new HoldVisionFixture(skin, kind, 1f, achromatic: true) })
            .Append(new HoldVisionFixture(skin, null, 1f)).ToArray();
        var hostFixtures = fixtures.Where(fixture => fixture.Held is null or CellKind.T).ToArray();
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        {
            foreach (var fixture in fixtures) _ = MeasureRoi(fixture, -1, 32);
            foreach (var fixture in hostFixtures)
            foreach (var holdEnabled in Order(warmup))
                _ = await MeasureHostAsync(fixture, holdEnabled, paced: false, -1, WarmupHostFrames);
        }

        var roi = new List<HoldRoiMeasurement>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var fixture in fixtures) roi.Add(MeasureRoi(fixture, sample, RoiCallsPerBatch));
        var hosts = new List<HoldHostMeasurement>();
        foreach (var paced in new[] { false, true })
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var fixture in hostFixtures)
        foreach (var holdEnabled in Order(sample))
            hosts.Add(await MeasureHostAsync(fixture, holdEnabled, paced, sample, HostFramesPerRun));

        var report = new
        {
            Schema = "tetrio-parity-hold7-vision-benchmark-v1",
            Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Assemblies = new { TetrioSha256 = Hash(typeof(TetrioHoldRecognizer).Assembly.Location),
                EngineSha256 = Hash(typeof(RealtimeAnalysisHost).Assembly.Location),
                VisionSha256 = Hash(typeof(ColorPieceClassifier).Assembly.Location) },
            Skin = new { skin.Path, skin.AssetSha256, skin.DecodedBgraSha256, skin.Profile.ProfileId,
                ModelCount = skin.Profile.Models.Count, PrototypeCounts = skin.Profile.Models.Select(model => model.Prototypes.Count).ToArray() },
            Protocol = new
            {
                RoiCallsPerBatch, HostFramesPerRun, WarmupHostFrames,
                NominalArrivalHz = 60, ChannelCapacity = 1, ChannelFullMode = "DropOldest",
                PairOrder = "Adjacent off/on for even sample indices, on/off for odd indices; same immutable pixels, profile and starting layout.",
                AllocationCounter = "GC.GetTotalAllocatedBytes(precise: true) delta: PROCESS-wide, not per-thread or retained memory.",
                Percentiles = "Nearest rank; execution/source intervals use raw Stopwatch ticks, publication latency uses raw TimeSpan ticks. Each distribution converts with its own frequency.",
                StopwatchFrequency = Stopwatch.Frequency,
                PublicationTimeSpanTicksPerSecond = TimeSpan.TicksPerSecond,
                Notes = new[]
                {
                    "Synthetic 1280x720 BGRA fixtures, not live screenshots. Real checked-in PNG, MinoSkinProfileBuilder, Core geometry, recognizers and RealtimeAnalysisHost are reused.",
                    "The narrow RGBA8 PNG fixture decoder and all fixture/profile/recognizer construction are outside timed/allocation regions; no production image decoder or threshold changed.",
                    "ROI batches isolate RecognizeHoldAsync; CapturedFrame objects are preallocated, fixture source timestamps advance virtually at 60 Hz, and no waiting is performed.",
                    "Host runs use real Stopwatch source timestamps. Unpaced mode measures throughput; paced mode uses actual PeriodicTimer arrivals and a capacity-one latest-frame queue.",
                    "Only the source arrival workload is paced. No delay, sleep, debounce or timer is added to host/recognizers. OS timer jitter/coalescing can change delivered arrival rate.",
                    "Dropped counts are actual channel evictions, not a time-model estimate or unproduced timer ticks. Raw arrivals, produced/processed/dropped/released counts and arrival gaps are retained.",
                    "The real pre-queue Board ObserveCapturedFrame path is included. Source-arrival-to-frame-finished includes it; host service starts at dequeue. No GDI capture, WPF render or decision search is timed.",
                    "NEXT/HOLD/BOARD publication latency is the existing Updated.CaptureToPublishLatency: capture source to reducer completion immediately before event dispatch. Raw values are 100 ns TimeSpan ticks, not Stopwatch ticks.",
                    "Publication extraction and validation reuse the existing update references after timing. Frame and observation source timestamps remain separate Stopwatch-tick fields; a temporally confirmed BOARD observation can have an older observation timestamp.",
                    "Allocation deltas include host/source/frame leases and preallocated-array recording overhead. Cross-thread runs use a process-wide counter; no forced GC or concurrent benchmark task is launched.",
                    "The initial shared layout is identical in each pair; ordinary NEXT-owned periodic layout searches remain enabled. ROI-only additional scans and per-host NEXT scan counts are reported separately.",
                    "Current, active-mino and ghost vision are not introduced. Expected HOLD, NEXT and settled-board observations are validated after timing; no inferred piece flow is published.",
                    "The settled-board fixture has three fragments per color, preventing a grounded four-cell active==ghost ambiguity during normal initial consensus; no CURRENT hint or bootstrap bypass is supplied.",
                    "Warmups are excluded: 32 ROI calls per case and 24 unpaced host frames per paired case per warmup iteration. Paced arrival behavior is measured, not artificially warmed with delays.",
                    "All raw slow samples and actual drops remain in distributions. A fixture/counter mismatch fails the run rather than being silently removed.",
                },
            },
            Fixtures = fixtures.Select(fixture => fixture.Receipt()).ToArray(),
            Validation = new { Passed = true, RoiScenarioCount = fixtures.Length, HostScenarioCount = hostFixtures.Length,
                RoiBatches = roi.Count, HostRuns = hosts.Count, CurrentVisionCalls = 0,
                ActualProduced = hosts.Sum(run => run.Produced), ActualProcessed = hosts.Sum(run => run.Frames.Length),
                ActualDropped = hosts.Sum(run => run.Dropped), ActualReleased = hosts.Sum(run => run.Released),
                NextPublications = hosts.Sum(run => run.NextPublished), HoldPublications = hosts.Sum(run => run.HoldPublished),
                BoardPublications = hosts.Sum(run => run.BoardPublished) },
            RoiByScenario = roi.GroupBy(run => run.ScenarioId).Select(group => new
            {
                ScenarioId = group.Key, Calls = group.Sum(run => run.ElapsedTicks.Length),
                Elapsed = Distribution(group.SelectMany(run => run.ElapsedTicks)),
                RecognizerInternal = Distribution(group.SelectMany(run => run.InternalTicks)),
                AllocatedBytes = group.Sum(run => run.AllocatedBytes),
                MeanAllocatedBytesPerCall = group.Sum(run => run.AllocatedBytes) / (double)group.Sum(run => run.ElapsedTicks.Length),
                Published = group.Sum(run => run.Published), EmptyLayoutValidations = group.Sum(run => run.EmptyLayoutValidations),
                AdditionalLayoutScans = group.Sum(run => run.AdditionalLayoutScans),
            }).ToArray(),
            HostByScenarioAndMode = hosts.GroupBy(run => new { run.ScenarioId, run.Mode, run.HoldEnabled }).Select(group => new
            {
                group.Key.ScenarioId, group.Key.Mode, group.Key.HoldEnabled, Runs = group.Count(),
                Produced = group.Sum(run => run.Produced), Processed = group.Sum(run => run.Frames.Length),
                Dropped = group.Sum(run => run.Dropped),
                DropFraction = group.Sum(run => run.Dropped) / (double)group.Sum(run => run.Produced),
                HostService = Distribution(group.SelectMany(run => run.Frames.Select(frame => frame.ServiceTicks))),
                SourceToFinished = Distribution(group.SelectMany(run => run.Frames.Select(frame => frame.SourceToFinishedTicks))),
                PublicationsByKind = group.SelectMany(run => run.Publications).GroupBy(publication => publication.Kind).Select(publications => new
                {
                    Kind = publications.Key, PublishedCount = publications.Count(),
                    CaptureToPublish = PublicationDistribution(publications.Select(publication => publication.CaptureToPublishTimeSpanTicks)),
                }).ToArray(),
                HoldInternal = Distribution(group.SelectMany(run => run.Frames.Where(_ => run.HoldEnabled).Select(frame => frame.HoldTicks))),
                CaptureObserver = Distribution(group.SelectMany(run => run.CaptureObserverTicks)),
                ArrivalGaps = Distribution(group.SelectMany(run => Gaps(run.ArrivalTicks))),
                AllocatedBytes = group.Sum(run => run.AllocatedBytes),
                MeanAllocatedBytesPerProcessedFrame = group.Sum(run => run.AllocatedBytes) / (double)group.Sum(run => run.Frames.Length),
                NextLayoutSearches = group.Sum(run => run.LayoutSearches),
            }).ToArray(),
            PairedDifferences = hosts.GroupBy(run => new { run.ScenarioId, run.Mode, run.SampleIndex }).Select(group => Pair(group.ToArray())).ToArray(),
            RoiSamples = roi, HostSamples = hosts,
        };
        AnytimeBenchmarkOutput.Write(report, options);
    }

    private static IEnumerable<bool> Order(int sample) => sample % 2 == 0 ? [false, true] : [true, false];

    private static HoldRoiMeasurement MeasureRoi(HoldVisionFixture fixture, int sample, int calls)
    {
        var state = fixture.CreateState();
        var next = new TetrioNextQueueRecognizer(new ColorPieceClassifier(fixture.Profile), state);
        var hold = new TetrioHoldRecognizer(fixture.Profile, state);
        var start = Stopwatch.GetTimestamp(); var period = Math.Max(1, Stopwatch.Frequency / 60);
        for (var index = 0; index < 2; index++)
        {
            using var prime = fixture.Frame(start + index * period);
            _ = next.ClassifyNextAsync(prime, CancellationToken.None).GetAwaiter().GetResult();
            _ = hold.RecognizeHoldAsync(prime, CancellationToken.None).GetAwaiter().GetResult();
        }
        var frames = Enumerable.Range(0, calls).Select(index => fixture.Frame(start + (index + 2) * period)).ToArray();
        var ticks = new long[calls]; var internalTicks = new long[calls];
        var observations = new HoldObservation?[calls];
        var beforePublished = hold.PublishedObservationCount; var beforeEmpty = hold.EmptyLayoutValidationCount;
        var beforeSampled = hold.SampledFrameCount; var beforeScans = next.LayoutSearchCount;
        var beforeLayout = state.GetLayoutState();
        var allocatedBefore = GC.GetTotalAllocatedBytes(precise: true);
        for (var index = 0; index < calls; index++)
        {
            var started = Stopwatch.GetTimestamp();
            observations[index] = hold.RecognizeHoldAsync(frames[index], CancellationToken.None).GetAwaiter().GetResult();
            ticks[index] = Stopwatch.GetTimestamp() - started;
            internalTicks[index] = hold.LastRecognitionElapsedTicks;
        }
        var allocated = GC.GetTotalAllocatedBytes(precise: true) - allocatedBefore;
        foreach (var observation in observations)
            if (observation is not null) ValidateHold(fixture, observation);
        Require(observations.Any(observation => observation is not null), $"ROI {fixture.Id} published no stable observation.");
        Require(hold.SampledFrameCount - beforeSampled == calls, $"ROI {fixture.Id} omitted sampling work.");
        Require(next.LayoutSearchCount == beforeScans && state.GetLayoutState() == beforeLayout, "HOLD changed the shared layout or added a layout search.");
        foreach (var frame in frames) frame.Dispose();
        return new(fixture.Id, sample, ticks, internalTicks, allocated,
            hold.PublishedObservationCount - beforePublished, hold.EmptyLayoutValidationCount - beforeEmpty,
            next.LayoutSearchCount - beforeScans);
    }

    private static async Task<HoldHostMeasurement> MeasureHostAsync(HoldVisionFixture fixture,
        bool holdEnabled, bool paced, int sample, int frameCount)
    {
        var state = fixture.CreateState();
        var classifier = new ColorPieceClassifier(fixture.Profile);
        var next = new TetrioNextQueueRecognizer(classifier, state);
        var board = new TetrioBoardRecognizer(classifier, state);
        var hold = holdEnabled ? new TetrioHoldRecognizer(fixture.Profile, state) : null;
        var source = new HoldVisionFrameSource(fixture, board, frameCount, paced);
        await using var host = new RealtimeAnalysisHost(source, next, board, holdRecognizer: hold);
        using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(Math.Max(30, frameCount / 60d * 10)));
        var frames = new HoldHostFrame[frameCount]; var processed = 0;
        var updates = new RealtimeAnalysisUpdate?[frameCount * 3]; var updateCount = 0;
        host.Updated += (_, update) => updates[updateCount++] = update;
        host.FrameProcessed += (_, frame) =>
        {
            var finished = Stopwatch.GetTimestamp();
            frames[processed++] = new(frame.SourceTimestampTicks, source.LastDequeuedAtTicks, finished,
                finished - source.LastDequeuedAtTicks, finished - frame.SourceTimestampTicks, hold?.LastRecognitionElapsedTicks ?? 0);
        };
        var collections = Enumerable.Range(0, 3).Select(GC.CollectionCount).ToArray();
        using var process = Process.GetCurrentProcess();
        var cpuBefore = process.TotalProcessorTime;
        var allocatedBefore = GC.GetTotalAllocatedBytes(precise: true);
        var started = Stopwatch.GetTimestamp();
        await Task.Run(() => host.RunAsync(deadline.Token));
        var elapsed = Stopwatch.GetTimestamp() - started;
        var allocated = GC.GetTotalAllocatedBytes(precise: true) - allocatedBefore;
        var cpuMilliseconds = (process.TotalProcessorTime - cpuBefore).TotalMilliseconds;
        var gcCollections = Enumerable.Range(0, 3).Select(index => GC.CollectionCount(index) - collections[index]).ToArray();
        Require(!deadline.IsCancellationRequested, "Host benchmark exceeded its safety deadline; partial data cannot pass.");
        var diagnostics = host.Diagnostics;
        Require(source.Produced == frameCount && processed + source.Dropped == source.Produced && source.AbandonedOnStop == 0,
            "Produced/processed/actual-drop accounting disagrees.");
        Require(source.Released == source.Produced, "A produced or evicted frame lease was not released exactly once.");
        Require(diagnostics.Frames == processed && diagnostics.NextCalls == processed && diagnostics.BoardCalls == processed &&
            diagnostics.HoldCalls == (holdEnabled ? processed : 0) && diagnostics.RejectedContext == 0,
            "Host did not execute the expected same-frame NEXT/HOLD/BOARD path.");
        var actualFrames = frames.Take(processed).ToArray();
        Require(actualFrames.Select(frame => frame.SourceTicks).Distinct().Count() == processed &&
            actualFrames.All(frame => frame.ServiceTicks >= 0 && frame.SourceToFinishedTicks >= frame.ServiceTicks),
            "Frame timestamps or service boundaries are inconsistent.");
        var framesBySource = actualFrames.ToDictionary(frame => frame.SourceTicks);
        var publications = new List<HoldHostPublication>(updateCount);
        var nextPublished = 0; var holdPublished = 0; var boardPublished = 0;
        foreach (var update in updates.Take(updateCount).Select(update => update!))
        {
            Require((update.Next is null ? 0 : 1) + (update.Hold is null ? 0 : 1) + (update.Board is null ? 0 : 1) == 1,
                "A publication must represent exactly one observed kind.");
            Require(framesBySource.TryGetValue(update.SourceTimestampTicks, out var processedFrame) &&
                update.CaptureToPublishLatency >= TimeSpan.Zero && update.CaptureToPublishLatency <=
                    Stopwatch.GetElapsedTime(processedFrame.SourceTicks, processedFrame.FinishedTicks),
                "Publication latency is outside its actual source-to-frame-finished boundary.");
            if (update.Next is { } observedNext)
            {
                nextPublished++;
                Require(observedNext.Pieces.SequenceEqual(HoldVisionFixture.ExpectedNext), "NEXT fixture classification changed.");
                Require(observedNext.TimestampTicks == update.SourceTimestampTicks, "NEXT source time changed.");
                publications.Add(new("NEXT", update.SourceTimestampTicks, observedNext.TimestampTicks, update.CaptureToPublishLatency.Ticks));
            }
            if (update.Hold is { } observedHold)
            {
                holdPublished++; ValidateHold(fixture, observedHold);
                Require(observedHold.TimestampTicks == update.SourceTimestampTicks, "HOLD source time changed.");
                publications.Add(new("HOLD", update.SourceTimestampTicks, observedHold.TimestampTicks, update.CaptureToPublishLatency.Ticks));
            }
            if (update.Board is { } observedBoard)
            {
                boardPublished++;
                publications.Add(new("BOARD", update.SourceTimestampTicks, observedBoard.TimestampTicks, update.CaptureToPublishLatency.Ticks));
                for (var y = 0; y < 40; y++)
                for (var x = 0; x < 10; x++)
                    Require(observedBoard.Board[x, y] == fixture.ExpectedBoard[x, y], $"Board fixture changed at ({x},{y}).");
            }
        }
        Require(publications.Count == updateCount && nextPublished + holdPublished + boardPublished == updateCount,
            "Publication extraction lost or invented an observed event.");
        Require(nextPublished > 0 && boardPublished > 0 && (holdEnabled ? holdPublished > 0 : holdPublished == 0),
            $"Expected recognizers produced no valid observations: case={fixture.Id}, hold={holdEnabled}, paced={paced}, " +
            $"NEXT={nextPublished}, HOLD={holdPublished}, BOARD={boardPublished}, scans={next.LayoutSearchCount}, frames={processed}.");
        Require(state.GetLayout()?.Board == fixture.Layout.Board && state.GetLayout()?.HoldSlot == fixture.Layout.HoldSlot,
            "Fixture layout drifted; paired starting geometry no longer represents the measured scene.");
        return new(fixture.Id, sample, paced ? "periodic-60hz" : "unpaced", holdEnabled, source.Produced,
            source.Dropped, source.Released, elapsed, allocated, cpuMilliseconds, gcCollections, next.LayoutSearchCount,
            diagnostics, nextPublished, holdPublished, boardPublished, source.ArrivalTicks, source.CaptureObserverTicks, actualFrames,
            publications.ToArray());
    }

    private static object Pair(HoldHostMeasurement[] pair)
    {
        Require(pair.Length == 2, "A paired host run is missing.");
        var off = pair.Single(run => !run.HoldEnabled); var on = pair.Single(run => run.HoldEnabled);
        return new
        {
            off.ScenarioId, off.Mode, off.SampleIndex,
            MeanHostServiceDeltaMilliseconds = Milliseconds(on.Frames.Average(frame => frame.ServiceTicks) - off.Frames.Average(frame => frame.ServiceTicks)),
            P95HostServiceDeltaMilliseconds = Milliseconds(Percentile(on.Frames.Select(frame => frame.ServiceTicks), .95) - Percentile(off.Frames.Select(frame => frame.ServiceTicks), .95)),
            P99HostServiceDeltaMilliseconds = Milliseconds(Percentile(on.Frames.Select(frame => frame.ServiceTicks), .99) - Percentile(off.Frames.Select(frame => frame.ServiceTicks), .99)),
            MeanSourceToFinishedDeltaMilliseconds = Milliseconds(on.Frames.Average(frame => frame.SourceToFinishedTicks) - off.Frames.Average(frame => frame.SourceToFinishedTicks)),
            AllocatedBytesDelta = on.AllocatedBytes - off.AllocatedBytes,
            AllocatedBytesPerProcessedFrameDelta = on.AllocatedBytes / (double)on.Frames.Length - off.AllocatedBytes / (double)off.Frames.Length,
            LayoutSearchDelta = on.LayoutSearches - off.LayoutSearches, ActualDropDelta = on.Dropped - off.Dropped,
            OffProcessed = off.Frames.Length, OnProcessed = on.Frames.Length,
            PublicationsByKind = new[] { PublicationPair(off, on, "NEXT"), PublicationPair(off, on, "BOARD") },
        };
    }
    private static object PublicationPair(HoldHostMeasurement off, HoldHostMeasurement on, string kind)
    {
        var offTicks = off.Publications.Where(publication => publication.Kind == kind).Select(publication => publication.CaptureToPublishTimeSpanTicks).ToArray();
        var onTicks = on.Publications.Where(publication => publication.Kind == kind).Select(publication => publication.CaptureToPublishTimeSpanTicks).ToArray();
        Require(offTicks.Length > 0 && onTicks.Length > 0, $"The {kind} pair has no actual publications to compare.");
        return new
        {
            Kind = kind, OffPublishedCount = offTicks.Length, OnPublishedCount = onTicks.Length,
            PublishedCountDelta = onTicks.Length - offTicks.Length,
            MeanCaptureToPublishDeltaMilliseconds = PublicationMilliseconds(onTicks.Average() - offTicks.Average()),
            P95CaptureToPublishDeltaMilliseconds = PublicationMilliseconds(Percentile(onTicks, .95) - Percentile(offTicks, .95)),
            P99CaptureToPublishDeltaMilliseconds = PublicationMilliseconds(Percentile(onTicks, .99) - Percentile(offTicks, .99)),
        };
    }
    private static object PublicationDistribution(IEnumerable<long> timeSpanTicks)
    {
        var copy = timeSpanTicks.ToArray();
        if (copy.Length == 0) return new { SampleCount = 0 };
        return new { SampleCount = copy.Length, MeanMilliseconds = PublicationMilliseconds(copy.Average()),
            P50Milliseconds = PublicationMilliseconds(Percentile(copy, .50)), P95Milliseconds = PublicationMilliseconds(Percentile(copy, .95)),
            P99Milliseconds = PublicationMilliseconds(Percentile(copy, .99)), MaximumMilliseconds = PublicationMilliseconds(copy.Max()) };
    }
    private static object Distribution(IEnumerable<long> values)
    {
        var copy = values.ToArray();
        if (copy.Length == 0) return new { SampleCount = 0 };
        return new { SampleCount = copy.Length, MeanMilliseconds = Milliseconds(copy.Average()),
            P50Milliseconds = Milliseconds(Percentile(copy, .50)), P95Milliseconds = Milliseconds(Percentile(copy, .95)),
            P99Milliseconds = Milliseconds(Percentile(copy, .99)), MaximumMilliseconds = Milliseconds(copy.Max()) };
    }
    private static long Percentile(IEnumerable<long> values, double percentile) => SearchBenchmarkHarness.Percentile(values.ToArray(), percentile);
    private static IEnumerable<long> Gaps(IReadOnlyList<long> arrivals)
    { for (var index = 1; index < arrivals.Count; index++) yield return arrivals[index] - arrivals[index - 1]; }
    private static double Milliseconds(double ticks) => ticks * 1000d / Stopwatch.Frequency;
    private static double PublicationMilliseconds(double timeSpanTicks) => timeSpanTicks / TimeSpan.TicksPerMillisecond;
    private static string Hash(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));
    private static void ValidateHold(HoldVisionFixture fixture, HoldObservation observation) => Require(
        fixture.Held is { } piece ? observation.State == HoldVisualState.Piece && observation.Piece == piece :
            observation.State == HoldVisualState.Empty && observation.Piece is null, $"HOLD {fixture.Id} classification changed.");
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}

internal sealed record HoldRoiMeasurement(string ScenarioId, int SampleIndex, long[] ElapsedTicks, long[] InternalTicks,
    long AllocatedBytes, long Published, long EmptyLayoutValidations, int AdditionalLayoutScans);
internal readonly record struct HoldHostFrame(long SourceTicks, long DequeuedTicks, long FinishedTicks,
    long ServiceTicks, long SourceToFinishedTicks, long HoldTicks);
internal readonly record struct HoldHostPublication(string Kind, long FrameSourceTimestampTicks,
    long ObservationSourceTimestampTicks, long CaptureToPublishTimeSpanTicks);
internal sealed record HoldHostMeasurement(string ScenarioId, int SampleIndex, string Mode, bool HoldEnabled,
    int Produced, int Dropped, int Released, long ElapsedTicks, long AllocatedBytes, double CpuMilliseconds,
    int[] GcCollections, int LayoutSearches, RealtimeRecognitionDiagnostics Diagnostics,
    int NextPublished, int HoldPublished, int BoardPublished, long[] ArrivalTicks, long[] CaptureObserverTicks, HoldHostFrame[] Frames,
    HoldHostPublication[] Publications);
