using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Planning;

/// <summary>Only a committed lock supplies this boundary. Active/ghost observations do not.</summary>
public sealed record AuthoritativeSearchLock(SearchBoard BeforeBoard, SearchBoard AfterBoard,
    CellKind Piece, SearchBitboard PlacedCells, PieceFlowHoldAction? HoldAction,
    PlacementPoseEvidence? Pose, long SessionId, long ParentBoardRevision, long BoardRevision,
    long Generation, long TimestampTicks, bool IsAuthoritative = true, bool HiddenCellsKnown = true,
    int ClearedRowCount = 0, int GarbageRowsAdded = 0, int PlacementCount = 1, double? Confidence = null);

public enum SearchRootMatchKind { ExactChild, ExactTransposition }

public sealed record SearchRootMatch(SearchRootMatchKind Kind, IReadOnlyList<VerifiedTerminalSuffix> Suffixes);

public enum SearchRerootStatus { None, PendingReroot, ExactChild, ExactTransposition, Rejected }

public sealed record SearchReuseMetrics(long ExactRerootAttempts = 0, long ExactRerootSuccesses = 0,
    long TranspositionRerootSuccesses = 0, long ReusedTerminalSuffixes = 0,
    long ReusedStructuralStates = 0, SearchRerootStatus Status = SearchRerootStatus.None,
    string? Reason = null, long SuffixOrderedVerifications = 0,
    long ReusedPositiveFrontiers = 0, long ReusedPrefixLocks = 0,
    long FrontierOrderedVerifications = 0, long FrontierVerifiedPaths = 0, long FrontierExactVerifiedCandidates = 0);
