using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Physical press lifetime is independent of HOLD transaction lifetime and epoch facts.</summary>
internal static class PieceFlowPhysicalKeys
{
    internal static (PhysicalKeyState Keys, bool CreatesIntent) Apply(PhysicalKeyState keys, InputSignal input)
    {
        var hold = input.Action == GameAction.Hold;
        var down = hold ? keys.HoldDown : keys.DropDown;
        var previousId = hold ? keys.HoldPressId : keys.DropPressId;
        var newPhysicalPress = input.PhysicalPressId > 0 && input.PhysicalPressId != previousId;
        if (input.Transition == KeyTransition.Up)
        {
            if (input.PhysicalPressId > 0 && previousId > 0 && input.PhysicalPressId != previousId)
                return (keys, false);
            return (hold ? keys with { HoldDown = false } : keys with { DropDown = false }, false);
        }

        var creates = !input.IsRepeat && (!down || newPhysicalPress) &&
            !(input.PhysicalPressId > 0 && input.PhysicalPressId == previousId && !down);
        var id = input.PhysicalPressId > 0 ? input.PhysicalPressId : previousId;
        return (hold ? keys with { HoldDown = true, HoldPressId = id }
            : keys with { DropDown = true, DropPressId = id }, creates);
    }
}
