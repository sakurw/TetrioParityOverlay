using TetrioParity.Core.Domain;

namespace TetrioParity.Engine.Models;

public enum HoldVisualState { Unknown, Empty, Piece }

/// <summary>Visual content only. Availability is never inferred from colour or brightness.</summary>
public sealed record HoldObservation
{
    public HoldObservation(HoldVisualState State, CellKind? Piece, double Confidence,
        long TimestampTicks, string ProfileId, long LayoutRevision, long SessionId,
        long CaptureCompletedAtTicks = 0)
    {
        if (!Enum.IsDefined(State)) throw new ArgumentOutOfRangeException(nameof(State));
        var isTetromino = Piece is CellKind.I or CellKind.J or CellKind.L or CellKind.O or CellKind.S or CellKind.T or CellKind.Z;
        if (State == HoldVisualState.Piece ? !isTetromino : Piece is not null)
            throw new ArgumentException("Only Piece state may carry a tetromino; Empty/Unknown require null.", nameof(Piece));
        if (!double.IsFinite(Confidence) || Confidence is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(Confidence));
        ArgumentException.ThrowIfNullOrWhiteSpace(ProfileId);
        if (LayoutRevision < 0) throw new ArgumentOutOfRangeException(nameof(LayoutRevision));
        if (SessionId < 0) throw new ArgumentOutOfRangeException(nameof(SessionId));
        if (CaptureCompletedAtTicks != 0 && CaptureCompletedAtTicks < TimestampTicks)
            throw new ArgumentException("Capture completion precedes its start.", nameof(CaptureCompletedAtTicks));
        this.State = State; this.Piece = Piece; this.Confidence = Confidence;
        this.TimestampTicks = TimestampTicks; this.ProfileId = ProfileId;
        this.LayoutRevision = LayoutRevision; this.SessionId = SessionId;
        this.CaptureCompletedAtTicks = CaptureCompletedAtTicks;
    }

    public HoldVisualState State { get; }
    public CellKind? Piece { get; }
    public double Confidence { get; }
    public long TimestampTicks { get; }
    public string ProfileId { get; }
    public long LayoutRevision { get; }
    public long SessionId { get; }
    public long CaptureCompletedAtTicks { get; }
}
