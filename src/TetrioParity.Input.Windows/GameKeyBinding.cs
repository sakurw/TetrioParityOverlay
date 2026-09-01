using TetrioParity.Engine.Models;

namespace TetrioParity.Input.Windows;

/// <summary>
/// Maps one configured game action to one Win32 virtual-key code.
/// The adapter never converts key presses to characters.
/// </summary>
public sealed record GameKeyBinding
{
    public GameKeyBinding(GameAction action, int virtualKeyCode)
    {
        if (virtualKeyCode is < 1 or > 0xfe)
        {
            throw new ArgumentOutOfRangeException(
                nameof(virtualKeyCode),
                "A Win32 virtual-key code between 0x01 and 0xFE is required.");
        }

        Action = action;
        VirtualKeyCode = virtualKeyCode;
    }

    public GameAction Action { get; }

    public int VirtualKeyCode { get; }
}
