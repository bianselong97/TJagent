// Installer and uninstaller of the Windows software, compiled twice by packaging/build_installer.py with
// the C# 5 compiler of Windows: with the software as an embedded archive it installs, without it it removes.
// Everything belongs to the current user, so no administrator rights are needed.
//
//     Huheng_Setup.exe [/quiet] [/dir=FOLDER] [/noshortcuts]
//     app\uninstall.exe [/quiet] [/keep]          /keep leaves the settings and the saved session
//
// An older version is updated. A complete installation of the same or a newer version is left as it is.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("沪衡 安装程序")]
[assembly: AssemblyProduct("沪衡 · 养护窗口协同智能体")]
[assembly: AssemblyVersion("1.1.0.0")]

static class Program
{
    public const string Name = "沪衡", Title = "沪衡 · 养护窗口协同智能体", Launcher = "养护窗口协同智能体.exe";
    const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Huheng";
    const string List = @"app\installed.txt", Remover = @"app\uninstall.exe", Runtime = @"app\runtime";   // List: the files of the software, one per line

    public static string Version { get { return Assembly.GetExecutingAssembly().GetName().Version.ToString(3); } }
    public static string DefaultFolder { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Huheng"); } }
    public static Stream Resource(string name) { return Assembly.GetExecutingAssembly().GetManifestResourceStream(name); }

    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        bool quiet = args.Contains("/quiet"), installs = Assembly.GetExecutingAssembly().GetManifestResourceNames().Contains("payload.zip");
        try
        {
            string folder = args.Where(a => a.StartsWith("/dir=")).Select(a => a.Substring(5)).FirstOrDefault();
            if (installs)
            {
                if (quiet) Install(folder ?? InstalledFolder() ?? DefaultFolder, !args.Contains("/noshortcuts"), delegate { });
                else Application.Run(new SetupForm());
                return 0;
            }
            if (folder == null) return StartCopy(args);
            if (!quiet) Application.Run(new RemoveForm(folder));
            else if (Remove(folder, args.Contains("/keep")).Count > 0) return 1;
            return 0;
        }
        catch (Exception e)
        {
            if (!quiet) MessageBox.Show(e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    // ---------- install ----------
    public static string InstalledFolder()
    {
        using (RegistryKey key = Registry.CurrentUser.OpenSubKey(Key))
        {
            string folder = key == null ? null : key.GetValue("InstallLocation") as string;
            return folder != null && File.Exists(Path.Combine(folder, List)) ? folder : null;
        }
    }

    // The version in a folder, or null when there is none or files are missing. The uninstaller carries the
    // version and is written last, so an interrupted update still counts as the old version.
    public static System.Version Installed(string folder)
    {
        string list = Path.Combine(folder, List), remover = Path.Combine(folder, Remover);
        if (!File.Exists(list) || !File.Exists(remover) || !File.ReadAllLines(list).All(n => n == "" || File.Exists(Path.Combine(folder, n)))) return null;
        FileVersionInfo info = FileVersionInfo.GetVersionInfo(remover);
        return new System.Version(info.FileMajorPart, info.FileMinorPart, info.FileBuildPart);
    }

    public static bool UpToDate(string folder)
    {
        System.Version there = Installed(folder);
        return there != null && there >= new System.Version(Version);
    }

    // Returns false when nothing had to be done
    public static bool Install(string folder, bool shortcuts, Action<int> progress)
    {
        if (!Path.IsPathRooted(folder)) throw new Exception("请选择完整的安装位置，例如 " + DefaultFolder + " 。");
        folder = Path.GetFullPath(folder).TrimEnd('\\');
        if (folder.Length > 120) throw new Exception("安装位置的路径太长，请换一个较短的文件夹。");
        string list = Path.Combine(folder, List);
        bool update = File.Exists(list);
        if (update && UpToDate(folder)) return false;
        if (!update && Directory.Exists(folder) && !OnlySettings(folder))
            throw new Exception("这个文件夹里已有其他文件，请选择空文件夹或新文件夹：\n" + folder);
        CheckNotRunning(folder);

        using (ZipArchive archive = new ZipArchive(Resource("payload.zip"), ZipArchiveMode.Read))
        {
            // Every path in the archive starts with the name of its top folder
            Dictionary<string, ZipArchiveEntry> files = archive.Entries.Where(e => e.Name != "")
                .ToDictionary(e => e.FullName.Substring(e.FullName.IndexOf('/') + 1).Replace('/', '\\'), StringComparer.OrdinalIgnoreCase);
            long total = files.Values.Sum(e => e.Length), written = 0;
            if (!folder.StartsWith(@"\\"))
            {
                long free = new DriveInfo(Path.GetPathRoot(folder)).AvailableFreeSpace;
                if (!update && free < total + 100L * 1024 * 1024) throw new Exception("磁盘空间不足，安装需要约 " + (total / 1000000 + 100) + " MB。");
            }
            string[] old = update ? File.ReadAllLines(list) : new string[0], names = files.Keys.Concat(new[] { List, Remover }).ToArray();
            try { Directory.CreateDirectory(Path.GetDirectoryName(list)); File.WriteAllLines(list, old.Union(names)); }   // complete even if the installation is interrupted
            catch (UnauthorizedAccessException) { throw new Exception("不能写入这个位置，请选择其他文件夹：\n" + folder); }

            foreach (KeyValuePair<string, ZipArchiveEntry> file in files)
            {
                string target = Inside(folder, file.Key);
                Directory.CreateDirectory(Path.GetDirectoryName(target));
                using (Stream from = file.Value.Open()) using (FileStream to = File.Create(target)) from.CopyTo(to);
                written += file.Value.Length;
                progress((int)(100 * written / total));
            }
            using (Stream from = Resource("uninstall.exe")) using (FileStream to = File.Create(Path.Combine(folder, Remover))) from.CopyTo(to);
            foreach (string name in old.Except(names, StringComparer.OrdinalIgnoreCase)) File.Delete(Inside(folder, name));
            File.WriteAllLines(list, names);

            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(Key))
            {
                string remover = "\"" + Path.Combine(folder, Remover) + "\"";
                key.SetValue("DisplayName", Title);
                key.SetValue("DisplayVersion", Version);
                key.SetValue("Publisher", Name);
                key.SetValue("DisplayIcon", Path.Combine(folder, Launcher));
                key.SetValue("InstallLocation", folder);
                key.SetValue("UninstallString", remover);
                key.SetValue("QuietUninstallString", remover + " /quiet");
                key.SetValue("EstimatedSize", (int)(total / 1024), RegistryValueKind.DWord);
                key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
            }
        }
        if (shortcuts) foreach (string file in Shortcuts()) Shortcut.Create(file, Path.Combine(folder, Launcher), folder);
        return true;
    }

    // An empty folder, or one with nothing but the settings kept by an earlier removal
    static bool OnlySettings(string folder)
    {
        string app = Path.Combine(folder, "app");
        return Directory.EnumerateFileSystemEntries(folder).All(e => e.Equals(app, StringComparison.OrdinalIgnoreCase))
            && (!Directory.Exists(app) || Directory.EnumerateFileSystemEntries(app).All(e => e.Equals(Path.Combine(folder, Runtime), StringComparison.OrdinalIgnoreCase)));
    }

    // ---------- remove ----------
    // A running program cannot delete itself, so a copy in the temporary folder does the work.
    static int StartCopy(string[] args)
    {
        string own = Assembly.GetExecutingAssembly().Location, folder = Path.GetDirectoryName(Path.GetDirectoryName(own));
        if (!File.Exists(Path.Combine(folder, List))) throw new Exception("没有找到安装记录，请从安装文件夹中运行卸载程序。");
        foreach (string file in Directory.GetFiles(Path.GetTempPath(), "huheng_uninstall_*.exe")) try { File.Delete(file); } catch (Exception) { }
        string copy = Path.Combine(Path.GetTempPath(), "huheng_uninstall_" + Guid.NewGuid().ToString("N") + ".exe");
        File.Copy(own, copy);
        using (Process p = Process.Start(new ProcessStartInfo(copy, string.Join(" ", args.Concat(new[] { "\"/dir=" + folder + "\"" })))
            { UseShellExecute = false, WorkingDirectory = Path.GetTempPath() })) { }
        return 0;
    }

    // Deletes the files of the software and leaves everything else. Returns what could not be deleted.
    public static List<string> Remove(string folder, bool keep)
    {
        folder = Path.GetFullPath(folder).TrimEnd('\\');
        string list = Path.Combine(folder, List);
        if (!File.Exists(list)) throw new Exception("没有找到安装记录：\n" + folder);
        CheckNotRunning(folder);
        List<string> left = new List<string>();
        foreach (string name in File.ReadAllLines(list).Where(n => n != "" && !n.Equals(List, StringComparison.OrdinalIgnoreCase)))
            try { File.Delete(Inside(folder, name)); }
            catch (DirectoryNotFoundException) { }
            catch (Exception) { left.Add(name); }
        string runtime = Path.Combine(folder, Runtime);
        if (!keep && Directory.Exists(runtime)) try { Directory.Delete(runtime, true); } catch (Exception) { left.Add(Runtime); }
        if (left.Count > 0) return left;                                    // the list stays, so the removal can be repeated

        File.Delete(list);
        Prune(folder);
        foreach (string file in Shortcuts()) if (Shortcut.PointsTo(file, Path.Combine(folder, Launcher))) File.Delete(file);
        using (RegistryKey key = Registry.CurrentUser.OpenSubKey(Key))
            if (key == null || !folder.Equals(key.GetValue("InstallLocation") as string, StringComparison.OrdinalIgnoreCase)) return left;
        Registry.CurrentUser.DeleteSubKeyTree(Key, false);
        return left;
    }

    static void Prune(string folder)
    {
        if (!Directory.Exists(folder) || (File.GetAttributes(folder) & FileAttributes.ReparsePoint) != 0) return;
        foreach (string sub in Directory.GetDirectories(folder)) Prune(sub);
        if (!Directory.EnumerateFileSystemEntries(folder).Any()) try { Directory.Delete(folder); } catch (IOException) { }
    }

    // ---------- both ----------
    static string Inside(string folder, string name)
    {
        string path = Path.GetFullPath(Path.Combine(folder, name));
        if (!path.StartsWith(folder + "\\", StringComparison.OrdinalIgnoreCase)) throw new Exception("文件路径不正确：" + name);
        return path;
    }

    static void CheckNotRunning(string folder)
    {
        foreach (string name in new[] { Path.GetFileNameWithoutExtension(Launcher), "python" })
            foreach (Process p in Process.GetProcessesByName(name))
                using (p)
                {
                    string file = null;
                    try { file = p.MainModule.FileName; } catch (Exception) { }      // a process of another user, or one that has just ended
                    if (file != null && file.StartsWith(folder + "\\", StringComparison.OrdinalIgnoreCase)) throw new Exception("沪衡正在运行，请先关闭它的窗口，再重试。");
                }
    }

    static IEnumerable<string> Shortcuts()
    {
        yield return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Name + ".lnk");
        yield return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Name + ".lnk");
    }
}

// Shortcuts through the Unicode interface of the shell, which also works on Windows in other languages.
static class Shortcut
{
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")] class ShellLink { }
    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    interface IShellLink
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder file, int size, IntPtr data, uint flags);
        void GetIDList(out IntPtr list);
        void SetIDList(IntPtr list);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder folder, int size);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string folder);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetHotkey(out short key);
        void SetHotkey(short key);
        void GetShowCmd(out int show);
        void SetShowCmd(int show);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder file, int size, out int index);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string file, int index);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string file, uint reserved);
        void Resolve(IntPtr window, uint flags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string file);
    }

    public static void Create(string file, string target, string folder)
    {
        IShellLink link = (IShellLink)new ShellLink();
        link.SetPath(target);
        link.SetWorkingDirectory(folder);
        link.SetIconLocation(target, 0);
        link.SetDescription(Program.Title);
        ((System.Runtime.InteropServices.ComTypes.IPersistFile)link).Save(file, true);
    }

    public static bool PointsTo(string file, string target)
    {
        if (!File.Exists(file)) return false;
        IShellLink link = (IShellLink)new ShellLink();
        ((System.Runtime.InteropServices.ComTypes.IPersistFile)link).Load(file, 0);
        StringBuilder path = new StringBuilder(1024);
        link.GetPath(path, path.Capacity, IntPtr.Zero, 4);                  // SLGP_RAWPATH
        return path.ToString().Equals(target, StringComparison.OrdinalIgnoreCase);
    }
}

// ---------- windows ----------
class Dialog : Form
{
    protected readonly Button ok = new Button { Bounds = new Rectangle(278, 218, 96, 32) }, cancel = new Button { Text = "取消", Bounds = new Rectangle(384, 218, 96, 32) };
    protected readonly Label text = new Label { Bounds = new Rectangle(20, 74, 460, 48), AutoEllipsis = true };
    protected readonly ProgressBar bar = new ProgressBar { Bounds = new Rectangle(20, 180, 460, 16), Visible = false };
    protected bool busy;

    protected Dialog(string caption, string heading)
    {
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        Text = caption;
        Font = new Font("Microsoft YaHei", 9);
        BackColor = Color.White;
        ClientSize = new Size(500, 266);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = MinimizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Controls.Add(new PictureBox { Image = Icon.ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom, Bounds = new Rectangle(20, 18, 40, 40) });
        Controls.Add(new Label { Text = heading, Font = new Font("Microsoft YaHei", 14, FontStyle.Bold), ForeColor = Color.FromArgb(8, 71, 126), Bounds = new Rectangle(70, 22, 410, 34) });
        Controls.AddRange(new Control[] { text, bar, ok, cancel });
        AcceptButton = ok;
        CancelButton = cancel;
        cancel.Click += delegate { Close(); };
        FormClosing += delegate(object s, FormClosingEventArgs e) { if (busy) e.Cancel = true; };
    }

    // Runs work outside the window thread, then done with the error or null
    protected void Start(Action work, Action<Exception> done)
    {
        busy = true;
        ok.Enabled = cancel.Enabled = false;
        bar.Visible = true;
        Thread thread = new Thread(delegate()
        {
            Exception error = null;
            try { work(); } catch (Exception e) { error = e; }
            BeginInvoke((Action)delegate { busy = false; bar.Visible = false; ok.Enabled = cancel.Enabled = true; done(error); });
        });
        thread.SetApartmentState(ApartmentState.STA);                       // shortcuts need it
        thread.IsBackground = true;
        thread.Start();
    }

    protected void Finish(string message)
    {
        text.Text = message;
        cancel.Visible = false;
        ok.Text = "完成";
        ok.Left = cancel.Left;
        ActiveControl = ok;
    }
}

class SetupForm : Dialog
{
    readonly TextBox folder = new TextBox { Bounds = new Rectangle(20, 126, 370, 26) };
    readonly Button browse = new Button { Text = "浏览…", Bounds = new Rectangle(400, 124, 80, 28) };
    readonly CheckBox option = new CheckBox { Text = "创建桌面和开始菜单快捷方式", Checked = true, Bounds = new Rectangle(20, 180, 400, 26) };
    bool installed;
    string target;

    public SetupForm() : base("安装沪衡", "沪衡 " + Program.Version)
    {
        string before = Program.InstalledFolder();
        folder.Text = before ?? Program.DefaultFolder;
        folder.ReadOnly = before != null;
        browse.Enabled = before == null;
        Version there = before == null ? null : Program.Installed(before);
        ok.Text = before == null ? "安装" : there == null ? "修复" : "更新";
        text.Text = (before == null ? "安装不需要管理员权限，约占用 350 MB。" : there == null ? "已安装的沪衡缺少文件，将修复，原有设置会保留。" :
            "将从旧版本 " + there + " 更新到 " + Program.Version + "，保留原有设置。") + "\n安装位置：";
        Controls.AddRange(new Control[] { folder, browse, option });
        if (before != null && Program.UpToDate(before)) Unchanged(before);
        ActiveControl = ok;
        ok.Click += delegate { if (installed) Open(); else Go(); };
        browse.Click += delegate
        {
            using (FolderBrowserDialog dialog = new FolderBrowserDialog { Description = "选择安装位置，程序会放在其中的 Huheng 文件夹。" })
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    folder.Text = Path.GetFileName(dialog.SelectedPath).Equals("Huheng", StringComparison.OrdinalIgnoreCase) ? dialog.SelectedPath : Path.Combine(dialog.SelectedPath, "Huheng");
        };
    }

    void Go()
    {
        target = folder.Text.Trim();
        bool shortcuts = option.Checked, wasReadOnly = folder.ReadOnly, couldBrowse = browse.Enabled;
        option.Visible = false;
        folder.ReadOnly = true;
        browse.Enabled = false;
        int shown = -1;
        bool changed = false, update = ok.Text == "更新";
        Start(delegate { changed = Program.Install(target, shortcuts, delegate(int p) { if (p != shown) { shown = p; BeginInvoke((Action)delegate { bar.Value = p; }); } }); }, delegate(Exception error)
        {
            option.Visible = true;
            if (error != null)
            {
                folder.ReadOnly = wasReadOnly;
                browse.Enabled = couldBrowse;
                bar.Value = 0;
                MessageBox.Show(this, "安装没有完成。\n\n" + error.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            if (!changed) { Unchanged(target); return; }
            installed = true;
            option.Text = "立即打开沪衡";
            option.Checked = true;
            Finish((update ? "已更新到 " + Program.Version + "。" : "安装完成。") + "第一次启动较慢，请稍等。\n安装位置：");
        });
    }

    void Unchanged(string place)
    {
        target = place;
        installed = true;
        option.Text = "打开沪衡";
        option.Checked = false;
        Version there = Program.Installed(place);
        Finish((there > new Version(Program.Version) ? "已经安装了更新的版本 " + there : "已经安装了相同版本 " + there) + "，没有做任何改动。\n安装位置：");
    }

    void Open()
    {
        if (option.Checked) Process.Start(new ProcessStartInfo(Path.Combine(target, Program.Launcher)) { WorkingDirectory = target });
        Close();
    }
}

class RemoveForm : Dialog
{
    readonly CheckBox option = new CheckBox { Text = "同时删除对话记录和大模型设置（包括密钥）", Checked = true, Bounds = new Rectangle(20, 130, 440, 26) };
    bool removed;

    public RemoveForm(string folder) : base("卸载沪衡", "卸载沪衡")
    {
        ok.Text = "卸载";
        text.Text = "将从这台电脑删除沪衡：\n" + folder;
        bar.Style = ProgressBarStyle.Marquee;
        Controls.Add(option);
        ok.Click += delegate
        {
            if (removed) { Close(); return; }
            bool keep = !option.Checked;
            List<string> left = null;
            option.Enabled = false;
            Start(delegate { left = Program.Remove(folder, keep); }, delegate(Exception error)
            {
                option.Enabled = true;
                string problem = error != null ? error.Message : left.Count > 0 ? "这些内容正在使用，请关闭沪衡的窗口后重试：\n" + string.Join("\n", left.Take(5)) : null;
                if (problem != null) { MessageBox.Show(this, problem, Text, MessageBoxButtons.OK, MessageBoxIcon.Error); return; }
                removed = true;
                option.Visible = false;
                Finish(keep ? "已卸载。对话记录和大模型设置保留在：\n" + folder : "已卸载。" + (Directory.Exists(folder) ? "文件夹中还有不属于沪衡的文件，已保留：\n" + folder : ""));
            });
        };
    }
}
