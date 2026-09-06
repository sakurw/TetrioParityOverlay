namespace TetrioParity.Engine.Models;

public enum GameAction
{
    MoveLeft,
    MoveRight,
    SoftDrop,
    HardDrop,
    RotateClockwise,
    RotateCounterClockwise,
    Rotate180,
    Hold,
    Retry,
}

public enum KeyTransition
{
    Down,
    Up,
}

public sealed record InputSignal(
    GameAction Action,
    KeyTransition Transition,
    long TimestampTicks,
    long PhysicalPressId = 0,
    bool IsRepeat = false);
