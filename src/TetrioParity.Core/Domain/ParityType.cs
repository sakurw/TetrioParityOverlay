namespace TetrioParity.Core.Domain;

public enum ParityType
{
    Alpha = 0,
    Beta = 1,
    Gamma = 2,
    Delta = 3,
}

public static class ParityTypeExtensions
{
    public static string Symbol(this ParityType value) => value switch
    {
        ParityType.Alpha => "α",
        ParityType.Beta => "β",
        ParityType.Gamma => "γ",
        ParityType.Delta => "δ",
        _ => "?",
    };
}
