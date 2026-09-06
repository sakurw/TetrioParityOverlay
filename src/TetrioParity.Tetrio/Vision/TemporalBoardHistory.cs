using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Mutable capture-session history. HOLD fields are disposable boundary hints, never authoritative HOLD state.</summary>
internal sealed class TemporalBoardHistory
{
    internal CellKind[]? _accepted;
    internal CellKind[]? _previousRaw;
    internal TetrominoKind[] _lastQueue = [];
    internal readonly List<PendingLockBoundary> _pendingLocks = [];
    internal readonly List<InferredQueueBoundary> _inferredQueueJournal = [];
    internal readonly List<RawFrameSample> _rawHistory = [];
    internal readonly HashSet<long> _seenBoundaryIds = [];
    internal TetrominoKind _activeKind = TetrominoKind.Unknown;
    internal long _observedRevision = -1;
    internal long _boardRevision;
    internal long _nextInferenceTokenId;
    internal int _transitionFrames;
    internal int _unacknowledgedLockInputs;
    internal bool _queueInferenceArmed;
    internal TemporalHoldBoundaryHint _holdSlotState;
    internal long _pendingFirstHoldTimestampTicks = long.MinValue;
    internal bool _pendingFirstHoldWasKnownEmpty;
    internal bool _activeKindOverriddenByHold;
    internal bool _ambiguousQueueEvidence;
    internal int[] _ambiguousQueueShiftCandidates = [];
    internal TetrominoKind[] _ambiguousQueueLockedKinds = [];
    internal long[] _ambiguousQueueLockedAtTicks = [];
    internal readonly List<AmbiguousQueueHypothesis> _ambiguousQueueHypotheses = [];
    internal long _ambiguousQueueEvidenceAtTicks = long.MinValue;
    internal int _ambiguousConcretePrefixCount;
    internal bool _ambiguousQueueWasMaterialized;
    internal int[] _allowedAmbiguousPlacementCounts = [];
    internal int _ambiguousSyntheticLockCount;
    internal int _ambiguousSyntheticLockStartIndex;
    internal bool _historyRebootstrap;
    internal CellKind[]? _rebootstrapCandidate;
    internal List<BootstrapBoardHypothesis>? _rebootstrapHypotheses;
    internal int _rebootstrapCandidateFrames;
    internal TetrominoKind _rebootstrapCurrentKind = TetrominoKind.Unknown;
    internal bool _rebootstrapCurrentKindConsistent;
    // True for observed movement OR a complete empty-row support proof.
    internal bool _rebootstrapCurrentMotionObserved;
    internal bool _resetRebootstrapCandidateForCausalChange;
    internal int _unresolvedFrames;
    internal long _firstUnresolvedAtTicks = long.MinValue;
    internal CellKind[]? _persistentUnresolvedAdditions;
    internal bool _hiddenRowsUnrecoverable;
    internal long _acceptedAtTicks = long.MinValue;
    internal TetrominoKind _publishedCurrentKind = TetrominoKind.Unknown;
    internal long _publishedCurrentQueueRevision = -1;
}
