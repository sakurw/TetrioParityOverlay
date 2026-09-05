using System.Diagnostics;
using System.Threading.Channels;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

namespace TetrioParity.Engine.Realtime;

/// <summary>
/// Runs CPU-bound decision searches away from capture, recognition, and UI
/// threads. Only the newest queued context can publish.
/// </summary>
public sealed class LatestDecisionAnalysisCoordinator : IAsyncDisposable
{
    private readonly IGoalDirectedTSpinSearch _search;
    private readonly Channel<WorkItem> _work;
    private readonly CancellationTokenSource _lifetimeCancellation = new();
    private readonly object _activeGate = new();
    private readonly object _stateGate = new();
    private readonly object _submissionGate = new();
    private readonly Task _worker;
    private CancellationTokenSource? _activeSearchCancellation;
    private DecisionFingerprint? _latestFingerprint;
    private DecisionAnalysisTelemetry? _latestTelemetry;
    private long _latestContextId;
    private int _disposeSignaled;
    private CellKind[]? _observedNext;
    private long _lastNextObservedAtTicks = long.MinValue;
    private long _lastNextChangedAtTicks = long.MinValue;

    public LatestDecisionAnalysisCoordinator(IGoalDirectedTSpinSearch? search = null)
    {
        _search = search ?? new GoalDirectedTSpinSearch();
        _work = Channel.CreateBounded<WorkItem>(new BoundedChannelOptions(1)
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = true,
            SingleWriter = false,
            AllowSynchronousContinuations = false,
        });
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
                "NEXT変化 / 古い探索を打ち切り、新しい盤面・NEXTの反映待ち");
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
            if (!_work.Writer.TryWrite(new WorkItem(contextId, request, searchBoard)))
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
        string reason)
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
            return InvalidateUnderSubmissionGate(maxTotalPieces, sourceBoardRevision, sourceTimestampTicks, reason);
        }
    }

    private DecisionAnalysisTelemetry InvalidateUnderSubmissionGate(
        int maxTotalPieces, long sourceBoardRevision, long sourceTimestampTicks, string reason)
    {
        long contextId;
        DecisionAnalysisTelemetry unavailable;
        lock (_stateGate)
        {
            contextId = Interlocked.Increment(ref _latestContextId);
            unavailable = DecisionAnalysisTelemetry.Unavailable(
                contextId, maxTotalPieces, sourceBoardRevision, sourceTimestampTicks, reason);
            _latestFingerprint = null;
            _latestTelemetry = unavailable;
        }

        CancelActiveSearch();
        if (!_work.Writer.TryWrite(new WorkItem(contextId, null, default)))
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
                if (item.Request is null || item.ContextId != LatestContextId)
                {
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
                    var result = _search.Search(request, searchCancellation.Token);
                    if (!searchCancellation.IsCancellationRequested &&
                        result.Completeness != SearchCompleteness.CancelledByNewerContext)
                    {
                        publication = new DecisionAnalysisTelemetry(
                            item.ContextId,
                            DecisionAnalysisState.Completed,
                            item.Request.MaxTotalPieces,
                            item.Request.SourceBoardRevision,
                            item.Request.SourceTimestampTicks,
                            item.Request.ObservationInterpretationCount,
                            result,
                            result.Diagnostic,
                            Stopwatch.GetElapsedTime(started));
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

                DecisionAnalysisTelemetry? currentPublication = null;
                if (publication is not null)
                {
                    lock (_stateGate)
                    {
                        if (item.ContextId == LatestContextId &&
                            Volatile.Read(ref _disposeSignaled) == 0)
                        {
                            if (_latestTelemetry is { } latest)
                            {
                                publication = MergeObservationMetadata(publication, latest);
                            }

                            _latestTelemetry = publication;
                            currentPublication = publication;
                        }
                    }
                }

                if (currentPublication is not null)
                {
                    Publish(currentPublication);
                }
            }
        }
        catch (OperationCanceledException) when (_lifetimeCancellation.IsCancellationRequested)
        {
        }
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
            new TSpinSearchOptions(MaxTotalPieces: input.MaxTotalPieces),
            structuralBudget: input.StructuralBudget,
            knownEventAxisColumn: input.KnownEventAxisColumn,
            timeLimit: input.TimeLimit);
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
                _lifetimeCancellation.Cancel();
                CancelActiveSearch();
            }
        }

        try
        {
            await _worker.ConfigureAwait(false);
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
        SearchBoard Board,
        long CommittedVisualRevision,
        CellKind? CurrentPiece,
        string NextQueue,
        DecisionHoldKnowledge HoldKnowledge,
        CellKind? HeldPiece,
        bool HoldAvailable,
        int MaxTotalPieces,
        int? KnownEventAxisColumn,
        string MovementProfile,
        string SpinProfile,
        TimeSpan TimeLimit,
        SearchBudget StructuralBudget)
    {
        public static DecisionFingerprint Create(
            DecisionAnalysisRequest request,
            SearchBoard board)
        {
            var nextQueue = string.Join(',', request.NextQueue.Select(piece => (byte)piece));
            var movementProfile = string.Join(
                '|',
                request.MovementRules.Id,
                request.MovementRules.KickProvider.ProfileId,
                request.MovementRules.Allow180);
            var upgrades = request.SpinRules.UpgradeRules
                .OrderBy(rule => rule.MovementProfileId, StringComparer.Ordinal)
                .ThenBy(rule => rule.Transition.From)
                .ThenBy(rule => rule.Transition.To)
                .ThenBy(rule => rule.DirectExcludedKickIndex)
                .ThenBy(rule => rule.RequiredOffset.X)
                .ThenBy(rule => rule.RequiredOffset.Y)
                .Select(rule =>
                    $"{rule.MovementProfileId}:{(byte)rule.Transition.From}>{(byte)rule.Transition.To}:" +
                    $"{rule.DirectExcludedKickIndex}:{rule.RequiredOffset.X},{rule.RequiredOffset.Y}");
            var spinProfile = string.Join(
                '|',
                request.SpinRules.Id,
                request.SpinRules.RecognitionRule,
                request.SpinRules.MiniPolicy,
                string.Join(';', upgrades));
            return new DecisionFingerprint(
                board,
                request.SourceBoardRevision,
                request.CurrentPiece,
                nextQueue,
                request.HoldKnowledge,
                request.HeldPiece,
                request.HoldAvailable,
                request.MaxTotalPieces,
                request.KnownEventAxisColumn,
                movementProfile,
                spinProfile,
                request.TimeLimit,
                request.StructuralBudget);
        }
    }

    private sealed record WorkItem(
        long ContextId,
        DecisionAnalysisRequest? Request,
        SearchBoard SearchBoard);
}
