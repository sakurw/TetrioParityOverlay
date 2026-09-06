using TetrioParity.Engine.Models;

namespace TetrioParity.Input.Windows;

/// <summary>
/// Pure, allocation-free filtering except for the accepted InputSignal itself.
/// No key names, characters, scan codes, or unknown keys leave this component.
/// </summary>
internal sealed class KeyboardHookEventFilter
{
    private readonly nint _targetWindow;
    private readonly IReadOnlyDictionary<int, GameAction> _actionsByVirtualKey;
    private readonly Dictionary<int, long> _pressedVirtualKeys = [];
    private static long _nextPhysicalPressId;

    internal KeyboardHookEventFilter(nint targetWindow, IEnumerable<GameKeyBinding> bindings)
    {
        if (targetWindow == 0)
        {
            throw new ArgumentException("A target window handle is required.", nameof(targetWindow));
        }

        ArgumentNullException.ThrowIfNull(bindings);

        var actionsByVirtualKey = new Dictionary<int, GameAction>();
        var configuredActions = new HashSet<GameAction>();
        foreach (var binding in bindings)
        {
            ArgumentNullException.ThrowIfNull(binding);
            if (!actionsByVirtualKey.TryAdd(binding.VirtualKeyCode, binding.Action))
            {
                throw new ArgumentException(
                    $"Virtual-key 0x{binding.VirtualKeyCode:X2} is assigned more than once.",
                    nameof(bindings));
            }

            if (!configuredActions.Add(binding.Action))
            {
                throw new ArgumentException(
                    $"Game action {binding.Action} is assigned more than once.",
                    nameof(bindings));
            }
        }

        if (actionsByVirtualKey.Count == 0)
        {
            throw new ArgumentException("At least one game-key binding is required.", nameof(bindings));
        }

        _targetWindow = targetWindow;
        _actionsByVirtualKey = actionsByVirtualKey;
    }

    internal bool TryTranslate(
        uint message,
        uint virtualKeyCode,
        uint flags,
        nint foregroundWindow,
        long timestampTicks,
        out InputSignal? signal)
    {
        signal = null;
        if (foregroundWindow != _targetWindow)
        {
            _pressedVirtualKeys.Clear();
            return false;
        }

        if ((flags & (NativeKeyboardMethods.LlkhfInjected |
                      NativeKeyboardMethods.LlkhfLowerIlInjected)) != 0 ||
            !_actionsByVirtualKey.TryGetValue((int)virtualKeyCode, out var action))
        {
            return false;
        }

        var transition = message switch
        {
            NativeKeyboardMethods.WmKeyDown or NativeKeyboardMethods.WmSysKeyDown => KeyTransition.Down,
            NativeKeyboardMethods.WmKeyUp or NativeKeyboardMethods.WmSysKeyUp => KeyTransition.Up,
            _ => (KeyTransition?)null,
        };

        if (transition is null)
        {
            return false;
        }

        var key = (int)virtualKeyCode;
        if (transition == KeyTransition.Down && _pressedVirtualKeys.ContainsKey(key))
        {
            return false;
        }

        long physicalPressId;
        if (transition == KeyTransition.Down)
        {
            // IDs remain unique when key bindings replace this filter instance.
            physicalPressId = Interlocked.Increment(ref _nextPhysicalPressId);
            _pressedVirtualKeys.Add(key, physicalPressId);
        }
        else _pressedVirtualKeys.Remove(key, out physicalPressId);

        signal = new InputSignal(action, transition.Value, timestampTicks, physicalPressId);
        return true;
    }
}
