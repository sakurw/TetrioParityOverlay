using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;

namespace TetrioParity.OverlayRender;

/// <summary>Finds texts that are cut, leave their parent, cover each other or have too little contrast.</summary>
internal static class Checks
{
    /// <summary>WCAG AA for normal text.</summary>
    private const double LeastContrast = 4.5;

    public static IEnumerable<string> Run(FrameworkElement root, Color background, double scale)
    {
        var texts = Texts(root).Where(t => t.ActualWidth > 0 && t.Text.Trim().Length + t.Inlines.Count > 0 && t.IsVisibleIn(root)).ToArray();
        foreach (var text in texts)
        {
            var name = NameOf(text);
            var natural = Natural(text, scale);
            if (natural > text.ActualWidth + 0.6) yield return $"CUT {name}: needs {natural:F0}, has {text.ActualWidth:F0} \"{Plain(text)}\"";
            var place = Bounds(text, root);
            for (var parent = VisualTreeHelper.GetParent(text) as FrameworkElement; parent is not null; parent = parent == root ? null : VisualTreeHelper.GetParent(parent) as FrameworkElement)
            {
                var outer = Bounds(parent, root);
                if (place.Left >= outer.Left - 0.6 && place.Right <= outer.Right + 0.6 && place.Top >= outer.Top - 0.6 && place.Bottom <= outer.Bottom + 0.6) continue;
                yield return $"OUTSIDE {name}: {Show(place)} leaves {parent.GetType().Name} {parent.Name} {Show(outer)}";
                break;
            }
            var contrast = Contrast(text, root, background);
            if (contrast < LeastContrast) yield return $"CONTRAST {name}: {contrast:F1} \"{Plain(text)}\"";
        }
        for (var i = 0; i < texts.Length; i++)
            for (var j = i + 1; j < texts.Length; j++)
            {
                var both = Rect.Intersect(Bounds(texts[i], root), Bounds(texts[j], root));
                if (!both.IsEmpty && both.Width > 0.6 && both.Height > 0.6) yield return $"OVERLAP {NameOf(texts[i])} / {NameOf(texts[j])}: {both.Width:F0}x{both.Height:F0}";
            }
    }

    public static IEnumerable<TextBlock> Texts(DependencyObject root)
    {
        if (root is TextBlock text) yield return text;
        for (var i = 0; i < VisualTreeHelper.GetChildrenCount(root); i++)
            foreach (var child in Texts(VisualTreeHelper.GetChild(root, i))) yield return child;
    }

    /// <summary>Left edges of the named elements: equal in every state when the columns do not jump.</summary>
    public static double Left(FrameworkElement element, FrameworkElement root) => Bounds(element, root).Left;

    public static Rect Bounds(FrameworkElement element, FrameworkElement root) =>
        element == root ? new Rect(root.RenderSize) : element.TransformToAncestor(root).TransformBounds(new Rect(element.RenderSize));

    public static double Contrast(TextBlock text, FrameworkElement root, Color background)
    {
        var opacity = 1.0;
        for (DependencyObject? at = text; at is UIElement element; at = at == root ? null : VisualTreeHelper.GetParent(at)) opacity *= element.Opacity;
        for (DependencyObject? at = text; at is not null; at = at == root ? null : VisualTreeHelper.GetParent(at))
        {
            var fill = at switch { Border b => b.Background, Panel p => p.Background, _ => null };
            if (fill is SolidColorBrush { Color.A: > 0 } solid && solid.Color.A == 255) { background = solid.Color; break; }
        }
        return text.Foreground is SolidColorBrush { Color: var c } ? Ratio(Mix(c, background, opacity * c.A / 255.0), background) : double.PositiveInfinity;
    }

    private static Color Mix(Color top, Color bottom, double part)
    {
        byte One(byte a, byte b) => (byte)Math.Round(a * part + b * (1 - part));
        return Color.FromRgb(One(top.R, bottom.R), One(top.G, bottom.G), One(top.B, bottom.B));
    }

    private static double Ratio(Color a, Color b)
    {
        static double Light(Color c)
        {
            static double One(byte v) => v / 255.0 is var x && x <= 0.03928 ? x / 12.92 : Math.Pow((x + 0.055) / 1.055, 2.4);
            return 0.2126 * One(c.R) + 0.7152 * One(c.G) + 0.0722 * One(c.B);
        }
        var (x, y) = (Light(a), Light(b));
        return (Math.Max(x, y) + 0.05) / (Math.Min(x, y) + 0.05);
    }

    /// <summary>Width of the longest line of a copy that has all the room it wants. A text that may wrap is never cut sideways.</summary>
    private static double Natural(TextBlock text, double scale)
    {
        if (text.TextWrapping != TextWrapping.NoWrap) return 0;
        var copy = new TextBlock { FontFamily = text.FontFamily, FontSize = text.FontSize, FontWeight = text.FontWeight, FontStyle = text.FontStyle, FontStretch = text.FontStretch, Padding = text.Padding };
        VisualTreeHelper.SetRootDpi(copy, new DpiScale(scale, scale));
        foreach (var inline in text.Inlines)
            copy.Inlines.Add(inline is Run run ? new Run(run.Text) { FontSize = run.FontSize, FontWeight = run.FontWeight, FontFamily = run.FontFamily } : new LineBreak());
        copy.Measure(new Size(double.PositiveInfinity, double.PositiveInfinity));
        return copy.DesiredSize.Width;
    }

    private static bool IsVisibleIn(this FrameworkElement element, FrameworkElement root)
    {
        // IsVisible is false for everything here: there is no window
        for (DependencyObject? at = element; at is UIElement e; at = at == root ? null : VisualTreeHelper.GetParent(at))
            if (e.Visibility != Visibility.Visible) return false;
        return true;
    }

    private static string Plain(TextBlock text) => new TextRange(text.ContentStart, text.ContentEnd).Text.ReplaceLineEndings(" | ") is var s && s.Length > 70 ? s[..70] + "…" : s;
    private static string NameOf(TextBlock text) => text.Name.Length > 0 ? text.Name : $"\"{Plain(text)}\"";
    private static string Show(Rect r) => $"[{r.Left:F0},{r.Top:F0} {r.Width:F0}x{r.Height:F0}]";
}
