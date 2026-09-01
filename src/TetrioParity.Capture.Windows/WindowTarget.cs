namespace TetrioParity.Capture.Windows;

public sealed record WindowTarget(
    nint Handle,
    string Title,
    uint ProcessId,
    int ClientWidth,
    int ClientHeight,
    int ClientScreenX,
    int ClientScreenY);
