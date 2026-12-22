using System.Runtime.InteropServices;
using System.Text;

namespace TetrioParity.OverlayRender;

/// <summary>Proof that nothing appears on the screen: counts the visible top-level windows of this process, all the time.</summary>
internal sealed class WindowWatch : IDisposable
{
    private delegate bool EnumProc(nint window, nint state);

    [DllImport("user32.dll")] private static extern bool EnumWindows(EnumProc callback, nint state);
    [DllImport("user32.dll")] private static extern bool IsWindowVisible(nint window);
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(nint window, out uint process);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetClassName(nint window, StringBuilder name, int length);
    [DllImport("user32.dll")] private static extern nint GetForegroundWindow();

    private readonly Thread _thread;
    private volatile bool _stop;

    public WindowWatch()
    {
        _thread = new Thread(() => { while (!_stop) { Sample(); Thread.Sleep(2); } }) { IsBackground = true };
        _thread.Start();
    }

    public int Samples { get; private set; }
    public int MostVisible { get; private set; }
    public bool HadFocus { get; private set; }

    /// <summary>Visible and hidden top-level windows of this process (WPF keeps hidden ones for messages).</summary>
    public static (int Visible, string[] Hidden) Count()
    {
        var visible = 0;
        var hidden = new List<string>();
        EnumWindows((window, _) =>
        {
            GetWindowThreadProcessId(window, out var process);
            if (process != Environment.ProcessId) return true;
            if (IsWindowVisible(window)) { visible++; return true; }
            var name = new StringBuilder(256);
            GetClassName(window, name, name.Capacity);
            hidden.Add(name.ToString());
            return true;
        }, 0);
        return (visible, [.. hidden]);
    }

    private void Sample()
    {
        MostVisible = Math.Max(MostVisible, Count().Visible);
        GetWindowThreadProcessId(GetForegroundWindow(), out var process);
        HadFocus |= process == Environment.ProcessId;
        Samples++;
    }

    public void Dispose()
    {
        _stop = true;
        _thread.Join();
    }
}
