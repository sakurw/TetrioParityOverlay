using System.Diagnostics;
using System.Threading.Channels;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

namespace TetrioParity.Engine.Realtime;

/// <summary>
/// Runs CPU-bound decision searches away from capture, recognition, and UI
/// threads. Only the newest queued context can publish.
/// </summary>
public sealed class LatestDecisionAnalysisCoordinator : IAsyncDisposable
{
    private readonly IGoalDirectedTSpinSearch _search;
    private readonly Func<GoalDirectedSearchRequest, PersistentSearchOptions, IPersistentTSpinSearchSession>? _sessionFactory;
    private readonly bool _usesDefaultPersistentSessions;
    private readonly ContinuationPatternCache _continuationCache;
    private readonly ITSpinContinuationRanker? _continuationRanker;
    private readonly TimeProvider _clock;
    private RetainedSession? _retainedSession; // Owned exclusively by the worker.
    private readonly Channel<WorkItem> _work;
    private readonly Channel<ContinuationWorkItem>? _continuationWork;
    private readonly CancellationTokenSource _lifetimeCancellation = new();
    private readonly object _activeGate = new();
    private readonly object _continuationGate = new();
    private readonly object _stateGate = new();
    private readonly object _submissionGate = new();
    private readonly Task _worker;
    private readonly Task _continuationWorker;
    private CancellationTokenSource? _activeSearchCancellation;
    private CancellationTokenSource? _activeContinuationCancellation;
    private ContinuationPublicationKey? _latestContinuationKey;
    private DecisionFingerprint? _latestFingerprint;
    private DecisionAnalysisTelemetry? _latestTelemetry;
    private long _latestContextId;
    private int _disposeSignaled;
    private CellKind[]? _observedNext;
    private long _lastNextObservedAtTicks = long.MinValue;
    private long _lastNextChangedAtTicks = long.MinValue;
    private long _pendingRerootSince = long.MinValue; // Protected by submissionGate.

    public LatestDecisionAnalysisCoordinator(IGoalDirectedTSpinSearch? search = null,
        Func<GoalDirectedSearchRequest, PersistentSearchOptions, IPersistentTSpinSearchSession>? sessionFactory = null,
        TimeProvider? clock = null,
        ITSpinContinuationRanker? continuationRanker = null,
        ContinuationPatternCache? continuationCache = null)
    {
        _continuationCache = continuationCache ?? new ContinuationPatternCache(capacity: 16_384);
        _continuationRanker = continuationRanker ??
            (search is null && sessionFactory is null ? new TSpinContinuationRanker() : null);
        _search = search ?? new GoalDirectedTSpinSearch();
        _usesDefaultPersistentSessions = search is null && sessionFactory is null;
        _clock = clock ?? TimeProvider.System;
        _sessionFactory = sessionFactory ?? (search is null
            ? (request, options) => new PersistentTSpinSearchSession(request, options) : null);
        _work = Channel.CreateBounded<WorkItem>(new BoundedChannelOptions(1)
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = true,
            SingleWriter = false,
            AllowSynchronousContinuations = false,
        });
        if (_continuationRanker is not null)
        {
            _continuationWork = Channel.CreateBounded<ContinuationWorkItem>(new BoundedChannelOptions(1)
            {
                FullMode = BoundedChannelFullMode.DropOldest,
                SingleReader = true,
                SingleWriter = false,
                AllowSynchronousContinuations = false,
            });
            _continuationWorker = Task.Run(ProcessContinuationsAsync);
        }
        else
        {
            _continuationWorker = Task.CompletedTask;
        }
        _worker = Task.Run(ProcessAsync);
    }

    public event EventHandler<DecisionAnalysisTelemetry>? Updated;

    public long LatestContextId => Interlocked.Read(ref _latestContextId);

    /// <summary>
    /// Recognition-thread safety barrier, independent of board recovery/UI dispatch.
    /// Only a fresh confidently recognized queue change invalidates work. Unchanged
    /// refreshes preserve the search, and old observations cannot rewind the barrier.
    /// </summary>
    public bool ObserveNext(NextObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        if (!double.IsFinite(observation.Confidence) || observation.Confidence is < 0.70 or > 1 || observation.Pieces.Count == 0 ||
            observation.Pieces.Any(piece => piece is not (CellKind.I or CellKind.J or CellKind.L or
                CellKind.O or CellKind.S or CellKind.T or CellKind.Z))) return false;
        lock (_submissionGate)
        {
            if (Volatile.Read(ref _disposeSignaled) != 0 ||
                observation.TimestampTicks <= _lastNextObservedAtTicks) return false;
            _lastNextObservedAtTicks = observation.TimestampTicks;
            if (_observedNext is not null && _observedNext.SequenceEqual(observation.Pieces)) return false;
            _observedNext = observation.Pieces.ToArray();
            _lastNextChangedAtTicks = observation.TimestampTicks;
            DecisionAnalysisTelemetry? previous;
            lock (_stateGate) previous = _latestTelemetry;
            InvalidateUnderSubmissionGate(previous?.MaxTotalPieces ?? 1,
                previous?.SourceBoardRevision ?? 0, observation.TimestampTicks,
                "NEXT変化 / 探索を止め、確定lockによる再接続を待機", preserveForReroot: true);
            return true;
        }
    }

    public DecisionAnalysisTelemetry Submit(DecisionAnalysisRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ThrowIfDisposed();

        lock (_submissionGate)
        {
            ThrowIfDisposed();
            if (_lastNextChangedAtTicks != long.MinValue &&
                (request.SourceNextTimestampTicks ?? long.MinValue) < _lastNextChangedAtTicks)
            {
                // A queued UI callback must not restart work from the queue that
                // recognition has already replaced. Do not cancel newer valid work.
                return DecisionAnalysisTelemetry.Unavailable(LatestContextId, request.MaxTotalPieces,
                    request.SourceBoardRevision, request.SourceTimestampTicks, "新しいNEXTの反映待ち");
            }
            var searchBoard = SearchBoard.FromBoardSnapshot(request.Board);
            var fingerprint = DecisionFingerprint.Create(request, searchBoard);
            long contextId;
            DecisionAnalysisTelemetry pending;
            lock (_stateGate)
            {
                if (_latestFingerprint == fingerprint &&
                    _latestTelemetry is
                    {
                        State: DecisionAnalysisState.Searching or DecisionAnalysisState.Completed,
                    } existing)
                {
                    var refreshed = RefreshObservationMetadata(existing, request);
                    _latestTelemetry = refreshed;
                    return refreshed;
                }

                contextId = Interlocked.Increment(ref _latestContextId);
                pending = DecisionAnalysisTelemetry.Searching(contextId, request);
                _latestFingerprint = fingerprint;
                _latestTelemetry = pending;
            }

            CancelActiveSearch();
            CancelActiveContinuation(resetScheduledKey: true);
            var pendingSince = _pendingRerootSince == long.MinValue ? (long?)null : _pendingRerootSince;
            _pendingRerootSince = long.MinValue;
            if (!_work.Writer.TryWrite(new WorkItem(contextId, request, searchBoard, PendingRerootSince: pendingSince)))
            {
                throw new InvalidOperationException("The decision-search queue is no longer accepting work.");
            }

            return pending;
        }
    }

    public DecisionAnalysisTelemetry Invalidate(
        int maxTotalPieces,
        long sourceBoardRevision,
        long sourceTimestampTicks,
        string reason,
        bool preserveForReroot = false)
    {
        ThrowIfDisposed();
        if (maxTotalPieces is < TSpinSearchOptions.MinimumTotalPieces or
            > TSpinSearchOptions.MaximumTotalPieces)
        {
            throw new ArgumentOutOfRangeException(nameof(maxTotalPieces));
        }

        lock (_submissionGate)
        {
            ThrowIfDisposed();
            return InvalidateUnderSubmissionGate(maxTotalPieces, sourceBoardRevision, sourceTimestampTicks, reason, preserveForReroot);
        }
    }

    private DecisionAnalysisTelemetry InvalidateUnderSubmissionGate(
        int maxTotalPieces, long sourceBoardRevision, long sourceTimestampTicks, string reason,
        bool preserveForReroot = false)
    {
        long contextId;
        DecisionAnalysisTelemetry unavailable;
        lock (_stateGate)
        {
            contextId = Interlocked.Increment(ref _latestContextId);
            unavailable = DecisionAnalysisTelemetry.Unavailable(
                contextId, maxTotalPieces, sourceBoardRevision, sourceTimestampTicks, reason) with
            { RerootStatus = preserveForReroot ? SearchRerootStatus.PendingReroot : SearchRerootStatus.None };
            _latestFingerprint = null;
            _latestTelemetry = unavailable;
        }

        CancelActiveSearch();
        CancelActiveContinuation(resetScheduledKey: true);
        if (preserveForReroot && _pendingRerootSince == long.MinValue) _pendingRerootSince = _clock.GetTimestamp();
        if (!preserveForReroot) _pendingRerootSince = long.MinValue;
        if (!_work.Writer.TryWrite(new WorkItem(contextId, null, default, preserveForReroot,
                _pendingRerootSince == long.MinValue ? null : _pendingRerootSince)))
            throw new InvalidOperationException("The decision-search queue is no longer accepting work.");
        return unavailable;
    }

    private async Task ProcessAsync()
    {
        try
        {
            await foreach (var item in _work.Reader.ReadAllAsync(
                               _lifetimeCancellation.Token).ConfigureAwait(false))
            {
                if (item.ContextId != LatestContextId)
                {
                    continue;
                }
                if (item.Request is null)
                {
                    if (item.PreserveForReroot && _retainedSession is { } retained)
                        _retainedSession = retained with { PendingSince = item.PendingRerootSince ?? retained.PendingSince ?? _clock.GetTimestamp() };
                    else DisposeRetainedSession();
                    continue;
                }

                using var searchCancellation = CancellationTokenSource.CreateLinkedTokenSource(
                    _lifetimeCancellation.Token);
                lock (_activeGate)
                {
                    _activeSearchCancellation = searchCancellation;
                }

                if (item.ContextId != LatestContextId)
                {
                    searchCancellation.Cancel();
                }

                var started = Stopwatch.GetTimestamp();
                DecisionAnalysisTelemetry? publication = null;
                try
                {
                    var request = BuildSearchRequest(item.Request, item.SearchBoard);
                    if (_sessionFactory is not null)
                    {
                        var options = item.Request.PersistentSearchOptions with
                        {
                            // ReviewUnlimited owns its deliberately short, cancellable slice.
                            // Legacy finite profiles retain the request-level realtime projection.
                            Slice = item.Request.PersistentSearchOptions.HasUnlimitedCumulativeWork
                                ? item.Request.PersistentSearchOptions.Slice
                                : new SearchSliceBudget(item.Request.TimeLimit,
                                    item.Request.StructuralBudget.MaxVisitedStates,
                                    item.Request.StructuralBudget.MaxResults,
                                    item.Request.PersistentSearchOptions.Slice.OrderedVerificationQuantum),
                        };
                        var session = CreatePersistentSession(item.Request, request, options, item.PendingRerootSince);
                        try
                        {
                            do
                            {
                                searchCancellation.Token.ThrowIfCancellationRequested();
                                var snapshot = session.Advance(options.Slice, searchCancellation.Token);
                                if (searchCancellation.IsCancellationRequested || item.ContextId != LatestContextId) break;
                                var update = new DecisionAnalysisTelemetry(item.ContextId,
                                    snapshot.CanContinue ? DecisionAnalysisState.Searching : DecisionAnalysisState.Completed,
                                    item.Request.MaxTotalPieces, item.Request.SourceBoardRevision,
                                    item.Request.SourceTimestampTicks, item.Request.ObservationInterpretationCount,
                                    snapshot.Result, snapshot.Result.Diagnostic, Stopwatch.GetElapsedTime(started),
                                    snapshot.Metrics, session.Options)
                                { RerootStatus = snapshot.Metrics.Reuse.Status };
                                StorePublication(update, snapshot.PublicationChanged || !snapshot.CanContinue, request);
                                if (!snapshot.CanContinue) break;
                                var sliceElapsed = snapshot.Metrics.RecentSlices.LastOrDefault()?.Elapsed ?? options.Slice.TimeQuantum;
                                await Task.Delay(options.YieldAfter(sliceElapsed), searchCancellation.Token).ConfigureAwait(false);
                            } while (session.CanContinue);
                        }
                        finally
                        {
                            if (_usesDefaultPersistentSessions && session is PersistentTSpinSearchSession exact &&
                                !_lifetimeCancellation.IsCancellationRequested)
                            {
                                DisposeRetainedSession();
                                _retainedSession = new RetainedSession(exact, item.Request,
                                    searchCancellation.IsCancellationRequested ? _clock.GetTimestamp() : null);
                            }
                            else session.Dispose();
                        }
                    }
                    else
                    {
                        var result = _search.Search(request, searchCancellation.Token);
                        if (!searchCancellation.IsCancellationRequested &&
                            result.Completeness != SearchCompleteness.CancelledByNewerContext)
                            publication = new DecisionAnalysisTelemetry(item.ContextId, DecisionAnalysisState.Completed,
                                item.Request.MaxTotalPieces, item.Request.SourceBoardRevision, item.Request.SourceTimestampTicks,
                                item.Request.ObservationInterpretationCount, result, result.Diagnostic, Stopwatch.GetElapsedTime(started));
                    }
                }
                catch (OperationCanceledException) when (searchCancellation.IsCancellationRequested)
                {
                }
                catch (Exception exception)
                {
                    publication = new DecisionAnalysisTelemetry(
                        item.ContextId,
                        DecisionAnalysisState.Failed,
                        item.Request.MaxTotalPieces,
                        item.Request.SourceBoardRevision,
                        item.Request.SourceTimestampTicks,
                        item.Request.ObservationInterpretationCount,
                        null,
                        exception.Message,
                        Stopwatch.GetElapsedTime(started));
                }
                finally
                {
                    lock (_activeGate)
                    {
                        if (ReferenceEquals(_activeSearchCancellation, searchCancellation))
                        {
                            _activeSearchCancellation = null;
                        }
                    }
                }

                if (publication is not null)
                {
                    var request = BuildSearchRequest(item.Request, item.SearchBoard);
                    StorePublication(publication, notify: true, request);
                }
            }
        }
        catch (OperationCanceledException) when (_lifetimeCancellation.IsCancellationRequested)
        {
        }
        finally { DisposeRetainedSession(); }
    }

    private IPersistentTSpinSearchSession CreatePersistentSession(DecisionAnalysisRequest input,
        GoalDirectedSearchRequest request, PersistentSearchOptions options, long? pendingRerootSince)
    {
        if (!_usesDefaultPersistentSessions || _retainedSession is not { } retained)
            return _sessionFactory!(request, options);
        _retainedSession = null;
        try
        {
            var boundary = input.AuthoritativeLock;
            var rejection = boundary is null ? "No authoritative lock accompanied the new context." :
                (pendingRerootSince ?? retained.PendingSince) is { } pending && _clock.GetElapsedTime(pending) > TimeSpan.FromSeconds(5)
                    ? "Pending reroot expired after five seconds." :
                boundary.ParentBoardRevision != retained.Input.SourceBoardRevision ||
                boundary.BoardRevision != boundary.ParentBoardRevision + 1 || boundary.BoardRevision != input.SourceBoardRevision
                    ? "The exact next authoritative visual revision did not match." :
                boundary.SessionId != retained.Input.SourceSessionId || boundary.SessionId != input.SourceSessionId
                    ? "The visual session lineage changed." :
                boundary.TimestampTicks <= retained.Input.SourceTimestampTicks
                    ? "The lock predates the retained search root." : null;
            return retained.Session.CreateSuccessor(request, options, boundary, rejection);
        }
        finally { retained.Session.Dispose(); }
    }

    private void DisposeRetainedSession()
    {
        _retainedSession?.Session.Dispose();
        _retainedSession = null;
    }

    private static GoalDirectedSearchRequest BuildSearchRequest(
        DecisionAnalysisRequest input,
        SearchBoard searchBoard)
    {
        var holdKnowledge = input.HoldKnowledge switch
        {
            DecisionHoldKnowledge.KnownEmpty => HoldKnowledge.KnownEmpty,
            DecisionHoldKnowledge.KnownPiece => HoldKnowledge.KnownPiece,
            DecisionHoldKnowledge.Unknown => HoldKnowledge.Unknown,
            _ => throw new ArgumentOutOfRangeException(nameof(input)),
        };
        var pieceFlow = new PieceFlowInput(
            input.CurrentPiece,
            input.NextQueue,
            holdKnowledge,
            input.HeldPiece,
            input.HoldAvailable);
        return new GoalDirectedSearchRequest(
            searchBoard,
            pieceFlow,
            input.MovementRules,
            input.SpinRules,
            new TSpinSearchOptions(MaxTotalPieces: input.MaxTotalPieces,
                MinimumLineClearCount: input.MinimumLineClearCount),
            structuralBudget: input.StructuralBudget,
            knownEventAxisColumn: input.KnownEventAxisColumn,
            timeLimit: input.TimeLimit);
    }

    private void StorePublication(
        DecisionAnalysisTelemetry publication,
        bool notify,
        GoalDirectedSearchRequest? continuationRequest = null)
    {
        lock (_stateGate)
        {
            if (publication.ContextId != LatestContextId || Volatile.Read(ref _disposeSignaled) != 0) return;
            if (_latestTelemetry is { } latest)
            {
                publication = MergeObservationMetadata(publication, latest);
                if (publication.Result is { ContinuationRanking: null } result &&
                    latest.Result is { ContinuationRanking: { } ranking } previous &&
                    ContinuationPublicationKey.Create(publication.ContextId, result) ==
                    ContinuationPublicationKey.Create(latest.ContextId, previous))
                {
                    publication = publication with { Result = result.WithContinuationRanking(ranking) };
                }
            }
            _latestTelemetry = publication;
        }
        if (notify) Publish(publication);
        if (continuationRequest is not null) ScheduleContinuation(continuationRequest, publication);
    }

    private void ScheduleContinuation(GoalDirectedSearchRequest request, DecisionAnalysisTelemetry publication)
    {
        if (_continuationRanker is null || _continuationWork is null ||
            publication.Result is not { ContinuationRanking: null } result ||
            result.VerifiedTerminalPaths.Count == 0 || publication.ContextId != LatestContextId ||
            Volatile.Read(ref _disposeSignaled) != 0)
        {
            return;
        }

        var paths = result.VerifiedTerminalPaths
            .OrderBy(static path => path.GameplayPathKey, StringComparer.Ordinal)
            .ToArray();
        var key = ContinuationPublicationKey.Create(publication.ContextId, paths);
        CancellationTokenSource? cancellation;
        lock (_continuationGate)
        {
            if (_latestContinuationKey == key) return;
            _latestContinuationKey = key;
            cancellation = _activeContinuationCancellation;
        }

        try { cancellation?.Cancel(); }
        catch (ObjectDisposedException) { }

        if (!_continuationWork.Writer.TryWrite(new ContinuationWorkItem(key, request, paths)))
        {
            lock (_continuationGate)
            {
                if (_latestContinuationKey == key) _latestContinuationKey = null;
            }
        }
    }

    private async Task ProcessContinuationsAsync()
    {
        if (_continuationWork is null || _continuationRanker is null) return;
        try
        {
            await foreach (var item in _continuationWork.Reader.ReadAllAsync(
                               _lifetimeCancellation.Token).ConfigureAwait(false))
            {
                if (item.Key.ContextId != LatestContextId) continue;
                using var continuationCancellation = CancellationTokenSource.CreateLinkedTokenSource(
                    _lifetimeCancellation.Token);
                var supersededBeforeStart = false;
                lock (_continuationGate)
                {
                    _activeContinuationCancellation = continuationCancellation;
                    supersededBeforeStart = _latestContinuationKey != item.Key;
                }

                var completed = false;
                try
                {
                    if (supersededBeforeStart)
                        continuationCancellation.Cancel();
                    continuationCancellation.Token.ThrowIfCancellationRequested();
                    var ranking = _continuationRanker.Rank(
                        item.Request,
                        item.Paths,
                        _continuationCache,
                        continuationCancellation.Token);
                    continuationCancellation.Token.ThrowIfCancellationRequested();
                    completed = PublishContinuation(item.Key, ranking);
                }
                catch (OperationCanceledException) when (continuationCancellation.IsCancellationRequested)
                {
                }
                catch
                {
                    // Continuation evidence is an independent recommendation axis;
                    // a failure must never terminate or downgrade the root worker.
                }
                finally
                {
                    lock (_continuationGate)
                    {
                        if (ReferenceEquals(_activeContinuationCancellation, continuationCancellation))
                            _activeContinuationCancellation = null;
                        if (!completed && _latestContinuationKey == item.Key)
                            _latestContinuationKey = null;
                    }
                }
            }
        }
        catch (OperationCanceledException) when (_lifetimeCancellation.IsCancellationRequested)
        {
        }
    }

    private bool PublishContinuation(
        ContinuationPublicationKey key,
        TSpinContinuationRankingResult ranking)
    {
        DecisionAnalysisTelemetry publication;
        lock (_stateGate)
        {
            if (key.ContextId != LatestContextId || Volatile.Read(ref _disposeSignaled) != 0 ||
                _latestTelemetry is not { Result: { } result } latest ||
                ContinuationPublicationKey.Create(latest.ContextId, result) != key)
            {
                return false;
            }

            publication = latest with { Result = result.WithContinuationRanking(ranking) };
            _latestTelemetry = publication;
        }

        Publish(publication);
        return true;
    }

    private static DecisionAnalysisTelemetry RefreshObservationMetadata(
        DecisionAnalysisTelemetry existing,
        DecisionAnalysisRequest request) =>
        request.SourceTimestampTicks >= existing.SourceTimestampTicks
            ? existing with
            {
                SourceTimestampTicks = request.SourceTimestampTicks,
                ObservationInterpretationCount = request.ObservationInterpretationCount,
            }
            : existing;

    private static DecisionAnalysisTelemetry MergeObservationMetadata(
        DecisionAnalysisTelemetry publication,
        DecisionAnalysisTelemetry latest) =>
        latest.ContextId == publication.ContextId &&
        latest.SourceTimestampTicks >= publication.SourceTimestampTicks
            ? publication with
            {
                SourceTimestampTicks = latest.SourceTimestampTicks,
                ObservationInterpretationCount = latest.ObservationInterpretationCount,
            }
            : publication;

    private void Publish(DecisionAnalysisTelemetry publication)
    {
        if (publication.ContextId != LatestContextId)
        {
            return;
        }

        var handlers = Updated;
        if (handlers is null)
        {
            return;
        }

        foreach (EventHandler<DecisionAnalysisTelemetry> handler in handlers.GetInvocationList())
        {
            try
            {
                handler(this, publication);
            }
            catch
            {
                // A presentation subscriber cannot terminate the latest-only worker.
            }
        }
    }

    private void CancelActiveSearch()
    {
        CancellationTokenSource? cancellation;
        lock (_activeGate)
        {
            cancellation = _activeSearchCancellation;
        }

        try
        {
            cancellation?.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private void CancelActiveContinuation(bool resetScheduledKey = false)
    {
        CancellationTokenSource? cancellation;
        lock (_continuationGate)
        {
            cancellation = _activeContinuationCancellation;
            if (resetScheduledKey) _latestContinuationKey = null;
        }

        try { cancellation?.Cancel(); }
        catch (ObjectDisposedException) { }
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposeSignaled) != 0)
        {
            throw new ObjectDisposedException(nameof(LatestDecisionAnalysisCoordinator));
        }
    }

    public async ValueTask DisposeAsync()
    {
        var first = Interlocked.Exchange(ref _disposeSignaled, 1) == 0;
        if (first)
        {
            lock (_submissionGate)
            {
                Interlocked.Increment(ref _latestContextId);
                _work.Writer.TryComplete();
                _continuationWork?.Writer.TryComplete();
                _lifetimeCancellation.Cancel();
                CancelActiveSearch();
                CancelActiveContinuation(resetScheduledKey: true);
            }
        }

        try
        {
            await Task.WhenAll(_worker, _continuationWorker).ConfigureAwait(false);
        }
        finally
        {
            if (first)
            {
                _lifetimeCancellation.Dispose();
            }
        }
    }

    private readonly record struct DecisionFingerprint(
        SearchSessionKey SearchContext,
        long SourceSessionId,
        long CommittedVisualRevision,
        TimeSpan TimeLimit,
        SearchBudget StructuralBudget,
        PersistentSearchOptions PersistentOptions)
    {
        public static DecisionFingerprint Create(
            DecisionAnalysisRequest request,
            SearchBoard board)
        {
            return new DecisionFingerprint(
                SearchSessionKey.Create(BuildSearchRequest(request, board), request.PersistentSearchOptions.ConstructionPolicy),
                request.SourceSessionId,
                request.SourceBoardRevision,
                request.TimeLimit,
                request.StructuralBudget,
                request.PersistentSearchOptions);
        }
    }

    private sealed record WorkItem(
        long ContextId,
        DecisionAnalysisRequest? Request,
        SearchBoard SearchBoard,
        bool PreserveForReroot = false,
        long? PendingRerootSince = null);

    private readonly record struct ContinuationPublicationKey(long ContextId, string PathSignature)
    {
        public static ContinuationPublicationKey Create(long contextId, GoalDirectedTSpinSearchResult result) =>
            Create(contextId, result.VerifiedTerminalPaths);

        public static ContinuationPublicationKey Create(
            long contextId,
            IEnumerable<RankedTerminalPath> paths) =>
            new(contextId, string.Concat(paths
                .Select(static path => path.GameplayPathKey)
                .OrderBy(static key => key, StringComparer.Ordinal)
                .Select(static key => $"{key.Length}:{key}")));
    }

    private sealed record ContinuationWorkItem(
        ContinuationPublicationKey Key,
        GoalDirectedSearchRequest Request,
        IReadOnlyCollection<RankedTerminalPath> Paths);

    private sealed record RetainedSession(PersistentTSpinSearchSession Session, DecisionAnalysisRequest Input,
        long? PendingSince);
}
