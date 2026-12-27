// Starts the bundled Python service, shows the page in its own Edge window and stops the service
// when that window is closed. Compiled by packaging/build_app.py with the C# 5 compiler of Windows.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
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
[assembly: AssemblyVersion("1.0.0.0")]

static class Program
{
    const string Title = "沪衡 · 养护窗口协同智能体";
    const int StartSeconds = 120, WindowSeconds = 30;

    [STAThread]
    static void Main()
    {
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
                using (Waiting form = new Waiting(service, url, StartSeconds))
                {
                    DialogResult result = form.ShowDialog();
                    if (result == DialogResult.Cancel) return;
                    if (result != DialogResult.OK) throw new Exception("服务没有启动成功，原因见 app\\runtime\\service.log 。");
                }
                Show(url, Path.Combine(runtime, "window"));
            }
            finally
            {
                if (!service.HasExited) { service.Kill(); service.WaitForExit(5000); }
            }
        }
    }

    // The page runs in Edge without tabs and address bar and with an own profile. The software ends when its window is closed.
    // The life of the started process says nothing: Edge hands the page over when a process of this profile is already running.
    static void Show(string url, string profile)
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
                    if (open.Count > 0) { shown = true; missing = 0; }
                    else if (shown) missing++;
                }
                if (shown) return;
            }
        }
        Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
        MessageBox.Show("页面已在浏览器中打开：" + url + "\n\n演示结束后点“确定”退出软件。", Title);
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

class Waiting : Form
{
    readonly Process service;
    readonly string url;
    readonly DateTime end;
    volatile bool ready, stop;
    readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer { Interval = 200 };

    public Waiting(Process service, string url, int seconds)
    {
        this.service = service;
        this.url = url;
        end = DateTime.UtcNow.AddSeconds(seconds);
        Text = "沪衡 · 养护窗口协同智能体";
        Font = new Font("Microsoft YaHei", 11);
        ClientSize = new Size(420, 110);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = MinimizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Controls.Add(new Label { Text = "正在载入识别模型，第一次启动需要稍等…", AutoSize = false, Bounds = new Rectangle(20, 20, 380, 28) });
        Controls.Add(new ProgressBar { Style = ProgressBarStyle.Marquee, Bounds = new Rectangle(20, 60, 380, 18) });
        timer.Tick += delegate
        {
            if (ready) Finish(DialogResult.OK);
            else if (service.HasExited || DateTime.UtcNow > end) Finish(DialogResult.Abort);
        };
        Shown += delegate { timer.Start(); new Thread(Ask) { IsBackground = true }.Start(); };
        FormClosed += delegate { stop = true; timer.Stop(); };
    }

    void Finish(DialogResult result) { timer.Stop(); DialogResult = result; }

    void Ask()
    {
        while (!stop && !ready)
        {
            try
            {
                HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url + "/api/health");
                request.Proxy = null;
                request.Timeout = 2000;
                using (request.GetResponse()) ready = true;
            }
            catch (WebException) { Thread.Sleep(300); }
        }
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
