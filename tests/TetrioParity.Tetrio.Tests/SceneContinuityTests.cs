using TetrioParity.Tetrio.Vision;

namespace TetrioParity.Tetrio.Tests;

internal static class SceneContinuityTests
{
    internal static void Run()
    {
        var state = new TetrioVisionSessionState();
        var session = state.GetSessionId();
        for (var time = 1; time <= 24; time++) state.ReportSceneFrame(time, session, false);
        Require(state.GetSceneContinuity() is { HasGameplayLayout: false, ConsecutiveMissingFrames: 24, SourceTimestampTicks: 24 },
            "Missing frames were not accumulated in source order.");
        state.ReportSceneFrame(20, session, true);
        state.ReportSceneFrame(25, session + 1, true);
        Require(state.GetSceneContinuity().ConsecutiveMissingFrames == 24, "Stale/foreign evidence changed scene continuity.");
        // A board-only locator result is positive evidence too; NEXT is not a requirement.
        state.ReportSceneFrame(25, session, true);
        Require(state.GetSceneContinuity() is { HasGameplayLayout: true, ConsecutiveMissingFrames: 0 },
            "Visible board-only gameplay did not reset the absence count.");
        var newSession = state.ResetForRetry(100);
        Require(state.GetSceneContinuity().ConsecutiveMissingFrames == 0, "Retry inherited missing-frame counts.");
        state.ReportSceneFrame(99, newSession, true);
        Require(state.GetSceneContinuity().SourceTimestampTicks == long.MinValue, "A pre-Retry frame crossed the epoch fence.");
        state.ReportSceneFrame(101, newSession, true);
        Require(state.GetSceneContinuity().SessionId == newSession && state.GetSceneContinuity().HasGameplayLayout,
            "Fresh post-Retry presence was rejected.");
        Console.WriteLine("PASS scene continuity: existing-layout presence, source order, foreign context and Retry fence");
    }
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
}
