using System.Runtime.InteropServices;

namespace TetrioParity.Capture.Windows;

/// <summary>
/// Reads and updates the capture affinity of a top-level window owned by this
/// process. WDA_NONE keeps the window available to screen and window capture.
/// </summary>
public static class WindowCaptureAffinity
{
    public const uint CaptureAllowed = 0x00000000;

    private const int ErrorInvalidData = 13;
    private const int ErrorInvalidWindowHandle = 1400;
    private const int ErrorNotSupported = 50;

    public static bool TryAllow(nint window, out int errorCode)
    {
        if (!TrySet(window, CaptureAllowed, out errorCode) ||
            !TryGet(window, out var affinity, out errorCode))
        {
            return false;
        }

        if (affinity == CaptureAllowed)
        {
            return true;
        }

        errorCode = ErrorInvalidData;
        return false;
    }

    public static bool TryGet(nint window, out uint affinity, out int errorCode)
    {
        affinity = CaptureAllowed;
        errorCode = 0;
        if (window == 0)
        {
            errorCode = ErrorInvalidWindowHandle;
            return false;
        }

        if (!OperatingSystem.IsWindowsVersionAtLeast(6, 1))
        {
            errorCode = ErrorNotSupported;
            return false;
        }

        try
        {
            if (GetWindowDisplayAffinity(window, out affinity))
            {
                return true;
            }

            errorCode = Marshal.GetLastWin32Error();
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            errorCode = ErrorNotSupported;
            return false;
        }
        catch (DllNotFoundException)
        {
            errorCode = ErrorNotSupported;
            return false;
        }
    }

    private static bool TrySet(nint window, uint affinity, out int errorCode)
    {
        errorCode = 0;
        if (window == 0)
        {
            errorCode = ErrorInvalidWindowHandle;
            return false;
        }

        if (!OperatingSystem.IsWindowsVersionAtLeast(6, 1))
        {
            errorCode = ErrorNotSupported;
            return false;
        }

        try
        {
            if (SetWindowDisplayAffinity(window, affinity))
            {
                return true;
            }

            errorCode = Marshal.GetLastWin32Error();
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            errorCode = ErrorNotSupported;
            return false;
        }
        catch (DllNotFoundException)
        {
            errorCode = ErrorNotSupported;
            return false;
        }
    }

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetWindowDisplayAffinity(nint window, uint affinity);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowDisplayAffinity(nint window, out uint affinity);
}