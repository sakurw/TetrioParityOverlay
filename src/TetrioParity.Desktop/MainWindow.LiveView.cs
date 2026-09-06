using TetrioParity.Desktop.Live;

namespace TetrioParity.Desktop;

public partial class MainWindow
{
    private void ApplyLiveView(LiveViewState state)
    {
        BoardPipelineText.Text = state.BoardPipeline;
        InputPipelineText.Text = state.InputPipeline;
        NextConfidenceText.Text = state.NextConfidence;
        ScenarioDescriptionText.Text = state.Description;
        StatusText.Text = state.Status;
        RenderAll();
        if (state.Status == "Retry待ち") StatusText.Text = state.Status;
    }
}
