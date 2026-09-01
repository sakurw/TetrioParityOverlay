using TetrioParity.Engine.Models;

namespace TetrioParity.Engine.Ports;

public interface IOverlaySink
{
    void Present(AnalysisSnapshot snapshot);
}
