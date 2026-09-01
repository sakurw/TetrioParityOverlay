using System.ComponentModel;
using System.Text;

namespace TetrioParity.Capture.Windows;

public static class WindowCatalog
{
    public static IReadOnlyList<WindowTarget> FindVisible(string? titleFragment = null)
    {
        var matches = new List<WindowTarget>();
        var comparison = StringComparison.OrdinalIgnoreCase;

        if (!NativeMethods.EnumWindows(Visit, 0))
        {
            throw new Win32Exception();
        }

        return matches
            .OrderByDescending(target => target.ClientWidth * target.ClientHeight)
            .ThenBy(target => target.Title, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        bool Visit(nint window, nint ignoredParameter)
        {
            if (!NativeMethods.IsWindowVisible(window) || NativeMethods.IsIconic(window))
            {
                return true;
            }

            var titleLength = NativeMethods.GetWindowTextLength(window);
            if (titleLength == 0)
            {
                return true;
            }

            var titleBuilder = new StringBuilder(titleLength + 1);
            _ = NativeMethods.GetWindowText(window, titleBuilder, titleBuilder.Capacity);
            var title = titleBuilder.ToString();
            if (!string.IsNullOrWhiteSpace(titleFragment) &&
                !title.Contains(titleFragment, comparison))
            {
                return true;
            }

            if (!NativeMethods.GetClientRect(window, out var client) ||
                client.Width < 320 || client.Height < 240)
            {
                return true;
            }

            var clientOrigin = new NativeMethods.NativePoint();
            if (!NativeMethods.ClientToScreen(window, ref clientOrigin))
            {
                return true;
            }

            _ = NativeMethods.GetWindowThreadProcessId(window, out var processId);
            matches.Add(new WindowTarget(
                window,
                title,
                processId,
                client.Width,
                client.Height,
                clientOrigin.X,
                clientOrigin.Y));
            return true;
        }
    }

    public static WindowTarget? FindLargestTitleMatch(string titleFragment) =>
        FindVisible(titleFragment).FirstOrDefault();
}
