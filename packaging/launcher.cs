// Starts the bundled Python service, shows the page in its own Edge window and stops the service
// when that window is closed. Compiled by packaging/build_app.py with the C# 5 compiler of Windows.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("沪衡 · 养护窗口协同智能体")]
[assembly: AssemblyProduct("沪衡 · 养护窗口协同智能体")]
[assembly: AssemblyVersion("1.1.0.0")]

static class Program
{
    const string Title = "沪衡 · 养护窗口协同智能体";
    const int StartSeconds = 120, WindowSeconds = 30;

    [DllImport("user32.dll")] static extern bool SetProcessDPIAware();

    [STAThread]
    static void Main()
    {
        SetProcessDPIAware();
        Application.EnableVisualStyles();
        string root = AppDomain.CurrentDomain.BaseDirectory;
        bool first;
        using (new Mutex(true, "Local\\TJagent-maintenance-window", out first))
        {
            if (!first) { MessageBox.Show("软件已经在运行，请切换到已打开的窗口。", Title); return; }
            try { Run(root); }
            catch (Exception e) { MessageBox.Show(e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error); }
        }
    }

    static void Run(string root)
    {
        string app = Path.Combine(root, "app"), python = Path.Combine(root, "python", "python.exe"), runtime = Path.Combine(app, "runtime");
        if (!File.Exists(python) || !Directory.Exists(app))
            throw new Exception("缺少程序文件。请先把压缩包完整解压，再运行解压后的软件。");
        try { Directory.CreateDirectory(runtime); File.WriteAllText(Path.Combine(runtime, "service.log"), ""); }
        catch (Exception) { throw new Exception("当前文件夹不能写入。请把软件移到桌面或其他可写的位置。"); }

        int port = FreePort();
        string url = "http://127.0.0.1:" + port;
        using (StreamWriter log = new StreamWriter(Path.Combine(runtime, "service.log"), false, new UTF8Encoding(true)))
        using (Job job = new Job())
        using (Process service = new Process())
        {
            log.AutoFlush = true;
            service.StartInfo = new ProcessStartInfo(python, "-m perception.serve --no-browser --port " + port)
            {
                WorkingDirectory = app, UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
            };
            service.StartInfo.EnvironmentVariables["PYTHONUTF8"] = "1";
            service.StartInfo.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            service.StartInfo.EnvironmentVariables["MPLCONFIGDIR"] = Path.Combine(runtime, "matplotlib");
            DataReceivedEventHandler write = delegate(object s, DataReceivedEventArgs e) { if (e.Data != null) lock (log) { try { log.WriteLine(e.Data); } catch (ObjectDisposedException) { } } };
            service.OutputDataReceived += write;
            service.ErrorDataReceived += write;
            service.Start();
            job.Add(service);                                  // the service ends with this program, even after a crash
            service.BeginOutputReadLine();
            service.BeginErrorReadLine();
            try
            {
                using (Splash splash = new Splash())
                {
                    Stopwatch time = Stopwatch.StartNew();
                    while (!Answers(url))                      // the page is ready before the models, it shows how far they are
                    {
                        if (splash.Cancelled) return;
                        if (service.HasExited || time.Elapsed.TotalSeconds > StartSeconds) { splash.Dispose(); throw new Exception("服务没有启动成功，原因见 app\\runtime\\service.log 。"); }
                        Thread.Sleep(100);
                    }
                    Show(url, Path.Combine(runtime, "window"), splash);
                }
            }
            finally
            {
                if (!service.HasExited) { service.Kill(); service.WaitForExit(5000); }
            }
        }
    }

    // The page runs in Edge without tabs and address bar and with an own profile. The software ends when its window is closed.
    // The life of the started process says nothing: Edge hands the page over when a process of this profile is already running.
    static void Show(string url, string profile, Splash splash)
    {
        string edge = null;
        foreach (string folder in new[] { Environment.GetEnvironmentVariable("ProgramFiles(x86)"), Environment.GetEnvironmentVariable("ProgramFiles"),
                                          Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData) })
        {
            string file = folder == null ? null : Path.Combine(folder, "Microsoft\\Edge\\Application\\msedge.exe");
            if (edge == null && file != null && File.Exists(file)) edge = file;
        }
        if (edge != null)
        {
            EdgeWindows.CloseAll(profile, 5);                  // left over from an earlier run, their service has ended
            HashSet<IntPtr> old = EdgeWindows.Find(profile, 0);
            using (Process window = Process.Start(new ProcessStartInfo(edge, "--app=" + url + " --user-data-dir=\"" + profile +
                "\" --no-first-run --no-default-browser-check --disable-background-mode --disable-sync --start-maximized") { UseShellExecute = false }))
            {
                bool shown = false;
                Stopwatch time = Stopwatch.StartNew();
                for (int missing = 0; missing < 3 && (shown || time.Elapsed.TotalSeconds < WindowSeconds); Thread.Sleep(300))
                {
                    HashSet<IntPtr> open = EdgeWindows.Find(profile, window.Id);
                    open.ExceptWith(old);
                    if (open.Count > 0) { if (!shown) { Thread.Sleep(400); splash.Dispose(); } shown = true; missing = 0; }
                    else if (shown) missing++;
                }
                if (shown) return;
            }
        }
        splash.Dispose();
        Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
        MessageBox.Show("页面已在浏览器中打开：" + url + "\n\n演示结束后点“确定”退出软件。", Title);
    }

    static bool Answers(string url)
    {
        try
        {
            HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url + "/api/health");
            request.Proxy = null;
            request.Timeout = 2000;
            using (request.GetResponse()) return true;
        }
        catch (WebException) { return false; }
    }

    static int FreePort()
    {
        TcpListener listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }
}

// Visible windows of the Edge process that uses a profile folder.
static class EdgeWindows
{
    delegate bool Visit(IntPtr window, IntPtr data);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindowEx(IntPtr parent, IntPtr after, string type, string title);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr window, StringBuilder name, int size);
    [DllImport("user32.dll")] static extern bool EnumWindows(Visit visit, IntPtr data);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr window, out uint process);
    [DllImport("user32.dll")] static extern bool PostMessage(IntPtr window, uint message, IntPtr w, IntPtr l);

    // Chromium names a message-only window after the profile folder; it belongs to the process that shows all pages of the profile
    static uint Owner(string profile)
    {
        uint process = 0;
        IntPtr window = FindWindowEx(new IntPtr(-3), IntPtr.Zero, "Chrome_MessageWindow", profile);
        if (window != IntPtr.Zero) GetWindowThreadProcessId(window, out process);
        return process;
    }

    public static HashSet<IntPtr> Find(string profile, int started)
    {
        uint owner = Owner(profile);
        HashSet<IntPtr> found = new HashSet<IntPtr>();
        EnumWindows(delegate(IntPtr window, IntPtr data)
        {
            uint process;
            GetWindowThreadProcessId(window, out process);
            if (process != 0 && (process == owner || process == (uint)started) && IsWindowVisible(window))
            {
                StringBuilder type = new StringBuilder(64);
                GetClassName(window, type, type.Capacity);
                if (type.ToString().StartsWith("Chrome_WidgetWin")) found.Add(window);
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    public static void CloseAll(string profile, int seconds)
    {
        foreach (IntPtr window in Find(profile, 0)) PostMessage(window, 0x10, IntPtr.Zero, IntPtr.Zero);   // WM_CLOSE
        for (Stopwatch time = Stopwatch.StartNew(); Owner(profile) != 0 && time.Elapsed.TotalSeconds < seconds; ) Thread.Sleep(100);
    }
}

// Shown until the window of the page is open: the logo is drawn in the same way as on the home page.
class Splash : IDisposable
{
    Picture form;
    readonly ManualResetEvent open = new ManualResetEvent(false);
    volatile bool closed, disposed;
    public bool Cancelled { get { return closed && !disposed; } }

    public Splash()
    {
        Thread thread = new Thread(delegate()                  // the form belongs to the thread that creates it
        {
            form = new Picture();
            form.Shown += delegate { open.Set(); };
            form.FormClosed += delegate { closed = true; };
            Application.Run(form);
        }) { IsBackground = true };
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        open.WaitOne(5000);
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        try { if (!closed && form != null) form.Invoke(new MethodInvoker(form.Close)); }
        catch (InvalidOperationException) { }                  // closed by the user at the same moment
    }

    class Picture : Form
    {
        readonly Stopwatch time = Stopwatch.StartNew();
        readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 25 };

        public Picture()
        {
            Text = "沪衡 · 养护窗口协同智能体";
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            FormBorderStyle = FormBorderStyle.None;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(8, 36, 64);
            DoubleBuffered = KeyPreview = true;
            using (Graphics g = CreateGraphics()) { float scale = g.DpiX / 96; ClientSize = new Size((int)(440 * scale), (int)(280 * scale)); }
            KeyDown += delegate(object s, KeyEventArgs e) { if (e.KeyCode == Keys.Escape) Close(); };
            timer.Tick += delegate { Invalidate(); };
            Shown += delegate { timer.Start(); };
            FormClosed += delegate { timer.Dispose(); };
        }

        static float Part(double seconds, double from, double length)
        {
            double x = Math.Max(0, Math.Min(1, (seconds - from) / length));
            return (float)(1 - Math.Pow(1 - x, 3));
        }

        static void Line(Graphics g, Pen pen, float x1, float y1, float x2, float y2, float part)
        {
            if (part > 0) g.DrawLine(pen, x1, y1, x1 + (x2 - x1) * part, y1 + (y2 - y1) * part);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            double t = time.Elapsed.TotalSeconds;
            float scale = ClientSize.Width / 440f, ring = Part(t, 0, 1.2), bridge = Part(t, .4, .9);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (Pen blue = Round(Color.FromArgb(92, 148, 196), 13), orange = Round(Color.FromArgb(255, 179, 71), 13), thick = Round(Color.White, 11), thin = Round(Color.White, 5))
            {
                GraphicsState state = g.Save();                // drawn in the coordinates of packaging/logo/logo.svg
                g.TranslateTransform(ClientSize.Width / 2f, 104 * scale);
                g.ScaleTransform(.5f * scale, .5f * scale);
                g.TranslateTransform(-128, -128);
                RectangleF circle = new RectangleF(30, 30, 196, 196);
                if (ring > 0) { g.DrawArc(blue, circle, 78.6f, 172.8f * ring); g.DrawArc(orange, circle, -90, 150 * ring); }
                Line(g, thick, 58, 158, 198, 158, bridge);
                Line(g, thick, 128, 190, 128, 68, bridge);
                foreach (float[] p in new[] { new[] { 64f, 74f }, new[] { 88f, 98f }, new[] { 108f, 124f } })
                {
                    Line(g, thin, 128, p[1], p[0], 158, bridge);
                    Line(g, thin, 128, p[1], 256 - p[0], 158, bridge);
                }
                g.Restore(state);
            }
            using (StringFormat center = new StringFormat { Alignment = StringAlignment.Center })
            using (Font large = new Font("Microsoft YaHei Light", 30 * scale, GraphicsUnit.Pixel), small = new Font("Microsoft YaHei", 14 * scale, GraphicsUnit.Pixel))
            using (Brush pale = new SolidBrush(Color.FromArgb(181, 211, 234)))
            {
                g.DrawString("沪衡", large, Brushes.White, ClientSize.Width / 2f, 172 * scale, center);
                g.DrawString("正在启动" + new string('·', 1 + (int)(t * 2) % 3), small, pale, ClientSize.Width / 2f, 226 * scale, center);
            }
        }

        static Pen Round(Color color, float width) { return new Pen(color, width) { StartCap = LineCap.Round, EndCap = LineCap.Round }; }
    }
}

// Windows ends every process of the job when the last handle is closed.
class Job : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    struct Limits
    {
        public long ProcessTime, JobTime; public uint Flags; public UIntPtr MinSet, MaxSet; public uint Processes; public UIntPtr Affinity; public uint Priority, Scheduling;
        public ulong ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes; public UIntPtr ProcessMemory, JobMemory, PeakProcess, PeakJob;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr security, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int kind, ref Limits info, int size);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    readonly IntPtr handle = CreateJobObject(IntPtr.Zero, null);

    public Job()
    {
        Limits info = new Limits { Flags = 0x2000 };           // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        SetInformationJobObject(handle, 9, ref info, Marshal.SizeOf(typeof(Limits)));
    }
    public void Add(Process p) { AssignProcessToJobObject(handle, p.Handle); }
    public void Dispose() { CloseHandle(handle); }
}
