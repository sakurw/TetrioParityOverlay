using System.Reflection;
using TetrioParity.Desktop;
using TetrioParity.Desktop.Live;

namespace TetrioParity.Desktop.Tests;

/// <summary>Shared characterization fixture adapter: old scenarios now exercise the extracted application owners.</summary>
internal static class LiveTestAccess
{
    private const BindingFlags Members = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    internal sealed record FieldAccess(object Owner, FieldInfo Member)
    {
        public object? GetValue(object? ignored = null) => Member.GetValue(Owner);
        public void SetValue(object? ignored, object? value) => Member.SetValue(Owner, value);
    }

    internal sealed record MethodAccess(object? Owner, MethodInfo Member)
    {
        public object? Invoke(object? ignored, object?[]? arguments) => Member.Invoke(Member.IsStatic ? null : Owner, arguments);
    }

    internal static FieldAccess Field(object target, string name)
    {
        if (target.GetType().GetField(name, Members) is { } member) return new(target, member);
        if (target is MainWindow)
        {
            var state = typeof(MainWindow).GetField("_liveRuntime", Members)!.GetValue(target)!;
            var fieldName = name.TrimStart('_');
            fieldName = char.ToUpperInvariant(fieldName[0]) + fieldName[1..];
            if (state.GetType().GetField(fieldName, Members) is { } stateMember) return new(state, stateMember);
        }
        throw new InvalidOperationException($"Fixture field {name} was not found on its state owner.");
    }

    internal static object? Get(object target, string name) => Field(target, name).GetValue();
    internal static void Set(object target, string name, object? value) => Field(target, name).SetValue(null, value);

    internal static MethodAccess Method(object target, string name)
    {
        if (target.GetType().GetMethod(name, Members) is { } method) return new(target, method);
        if (target is MainWindow)
        {
            var controller = (LiveAnalysisController)typeof(MainWindow).GetField("_liveController", Members)!.GetValue(target)!;
            foreach (var owner in new object[] { controller.Reducer, controller.Recovery, controller.BoardObservations, controller.Search })
                if (owner.GetType().GetMethod(name, Members) is { } ownerMethod) return new(owner, ownerMethod);
        }
        throw new InvalidOperationException($"Fixture method {name} was not found on its application owner.");
    }

    internal static MethodAccess StaticMethod(Type type, string name)
    {
        if (type.GetMethod(name, Members) is { } method) return new(null, method);
        if (type == typeof(MainWindow))
            foreach (var owner in new[] { typeof(LiveAnalysisStateReducer), typeof(LiveRecoveryCoordinator), typeof(LiveDecisionSearchBridge) })
                if (owner.GetMethod(name, Members) is { IsStatic: true } moved) return new(null, moved);
        throw new InvalidOperationException($"Fixture static method {name} was not found.");
    }
}
