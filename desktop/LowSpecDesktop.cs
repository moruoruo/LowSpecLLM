using System;
using Json = System.Collections.Generic.Dictionary<string, object>;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;
using Microsoft.Win32;

namespace LowSpecLLMDesktop
{
    public class ModelItem
    {
        public string DisplayText { get; set; }
        public string FullPath { get; set; }
        public override string ToString() { return DisplayText; }
    }

    public class ScenarioItem
    {
        public string Id { get; set; }
        public string Title { get; set; }
        public override string ToString() { return Title; }
    }

    public class AppWindow : Window
    {
        private readonly string _projectRoot;
        private int _port = 8090;
        private string _baseUrl { get { return "http://127.0.0.1:" + _port; } }
        private readonly string _instance;
        private Process _gatewayProc;
        private bool _ownsGateway = false;
        private readonly DispatcherTimer _pollTimer;
        private bool _polling, _scanning, _starting, _paused, _managed;
        private bool _gatewayReady;

        private List<string> _detectedThiefPaths = new List<string>();
        private string _selectedEngineExe = "";

        private Border _topBanner;
        private Ellipse _statusDot;
        private TextBlock _topMainStatus;
        private TextBlock _topHwSummary;

        private TextBlock _step1Desc;
        private Button _btnStep1Opt;
        private Button _btnStep1Restore;

        private ComboBox _modelCombo;
        private ComboBox _scenarioCombo;
        private TextBlock _engineHintTxt;
        private Button _btnStartModel;
        private Button _btnStopModel;

        private Button _btnOpenChat;
        private TextBlock _copyFeedbackTxt;

        private Expander _advExpander;
        private TextBox _logBox;

        public AppWindow()
        {
            _projectRoot = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
            using (var sha = SHA256.Create())
                _instance = BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(_projectRoot.ToLowerInvariant()))).Replace("-", "").ToLowerInvariant().Substring(0, 16);
            Title = "LowSpecLLM 0.6 · 本地大模型";
            Width = Math.Min(910, SystemParameters.WorkArea.Width);
            Height = Math.Min(735, SystemParameters.WorkArea.Height);
            MinWidth = Math.Min(610, SystemParameters.WorkArea.Width);
            MinHeight = Math.Min(450, SystemParameters.WorkArea.Height);
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            Background = BrushFromHex("#0B101B");
            Foreground = BrushFromHex("#F1F5F9");
            FontFamily = new FontFamily("Microsoft YaHei UI, Segoe UI");

            BuildCleanWizardLayout();

            Loaded += OnWindowLoaded;
            Closing += CheckClosing;
            Closed += OnWindowClosed;

            _pollTimer = new DispatcherTimer();
            _pollTimer.Interval = TimeSpan.FromSeconds(2.5);
            _pollTimer.Tick += delegate { PollStatus(); };
        }

        private static SolidColorBrush BrushFromHex(string hex)
        {
            return (SolidColorBrush)new BrushConverter().ConvertFromString(hex);
        }

        private readonly List<Button> _nav = new List<Button>();
        private StackPanel _home, _catalog, _options;
        private Border _actionPanel;
        private Expander _manualPanel;
        private ScrollViewer _scroll;
        private TextBlock _libraryInfo, _saved, _libraryTitle, _launchHint;
        private ComboBox _library, _enginePref, _context;
        private Button _save, _onlyDownload;
        private TextBox _portInput, _idle, _directory;
        private int _page=1;
        private bool _initialized, _saving, _rebinding, _settingsDirty, _downloadOnly, _settingsRead;
        private string _archivePath="", _modelPath="", _lastId="", _selectedId="";
        private readonly int[] _limits = {0,2048,4096,8192};
        private readonly List<Json> _installed = new List<Json>();

        private Button SmallButton(string text, RoutedEventHandler click)
        {
            return MakeBtn(text, "#20344B", "#D6E8F8", 12.5, new Thickness(13,8,13,8),click);
        }

        private void BuildNav(DockPanel root)
        {
            var strip = new DockPanel { Margin = new Thickness(20,12,20,11) };
            var tools = new StackPanel { Orientation = Orientation.Horizontal };
            string[] titles = {"启动", "下载", "设置"};
            for(int i=0;i<titles.Length;i++)
            {
                int page=i;
                var btn = MakeBtn(titles[i],"#152338","#C3D7E9",14,new Thickness(22,8,22,8),delegate {
                    SwitchPage(page);
                });
                tools.Children.Add(btn);
                _nav.Add(btn);
            }
            DockPanel.SetDock(tools, Dock.Right);
            strip.Children.Add(tools);
            var logo = LabelText("LowSpecLLM   /   0.6", 17, "#EDF5FF", true);
            logo.VerticalAlignment=VerticalAlignment.Center;
            logo.Margin=new Thickness(0);
            strip.Children.Add(logo);
            var bar=new Border { Child=strip,Background=BrushFromHex("#101C2D"),BorderBrush=BrushFromHex("#263950"),BorderThickness=new Thickness(0,0,0,1) };
            DockPanel.SetDock(bar,Dock.Top);
            root.Children.Add(bar);
        }

        private void SwitchPage(int page)
        {
            _page=page;
            for(int i=0;i<_nav.Count;i++)
            {
                _nav[i].Background=BrushFromHex(page==i ? "#164641" : "#152338");
                _nav[i].Foreground=BrushFromHex(page==i ? "#76EACF" : "#C3D7E9");
                _nav[i].BorderBrush=BrushFromHex(page==i ? "#2C7C70" : "#263951");
            }
            _home.Visibility = _manualPanel.Visibility = page==0 ? Visibility.Visible : Visibility.Collapsed;
            _catalog.Visibility = page==1 ? Visibility.Visible : Visibility.Collapsed;
            _options.Visibility = page==2 ? Visibility.Visible : Visibility.Collapsed;
            _actionPanel.Visibility = page==2 ? Visibility.Collapsed : Visibility.Visible;
            if (!Busy(_phase) && !_posting)
            {
                if (page==0) SelectInstalled();
                if (page==1)
                {
                    if (_choice==null) _choice = _plans.Find(p=>Flag(p,"recommended") && Flag(p,"available"));
                    DrawPlans();
                }
            }
            _scroll.ScrollToTop();
            UpdateControls();
        }

        private ComboBox Picker(params string[] choices)
        {
            var box = new ComboBox { Height=34, FontSize=13, VerticalContentAlignment=VerticalAlignment.Center,
                Foreground=BrushFromHex("#13263B"), Padding=new Thickness(8,4,5,4) };
            foreach (var name in choices) box.Items.Add(name);
            if (choices.Length>0) box.SelectedIndex=0;
            return box;
        }

        private void BuildLibrary(StackPanel main)
        {
            _home=new StackPanel();
            main.Children.Add(_home);
            var line=new DockPanel();
            var getMore=SmallButton("下载其他模型",delegate { SwitchPage(1); });
            getMore.Margin=new Thickness(0);
            DockPanel.SetDock(getMore,Dock.Right);
            line.Children.Add(getMore);
            _libraryTitle=LabelText("我的模型",21,"#F1F5F9",true);
            line.Children.Add(_libraryTitle);
            _home.Children.Add(line);
            _launchHint=LabelText("",13,"#ACC0D7");
            _launchHint.Margin=new Thickness(0,5,0,12);
            _home.Children.Add(_launchHint);
            _library=Picker();
            _library.SelectionChanged+=delegate { if(!_rebinding && _page==0) SelectInstalled(); };
            _home.Children.Add(_library);
            _libraryInfo=LabelText("",14,"#DEEBF9");
            _libraryInfo.Margin=new Thickness(0,12,0,12);
            _home.Children.Add(_libraryInfo);
        }

        private void SelectInstalled()
        {
            if (_rebinding || _posting || Busy(_phase)) return;
            int index=_library.SelectedIndex;
            _choice = index>=0 && index<_installed.Count ? _installed[index] : null;
            _selectedId=Str(_choice,"id");
            _libraryInfo.Text = _choice==null ? "" : Str(_choice,"benefit") + "  " + Str(_choice,"tradeoff");
            if (_phase!="installed") _copyFeedbackTxt.Text="";
            UpdateControls();
        }

        private void FillLibrary()
        {
            _rebinding=true;
            _library.Items.Clear();
            _installed.Clear();
            int target=-1;
            string wanted=_selectedId!="" ? _selectedId : _lastId;
            foreach (var p in _plans)
            {
                if (!Flag(p,"model_present") && !Flag(p,"installed")) continue;
                _installed.Add(p);
                bool last=Str(p,"id")==_lastId;
                if(Str(p,"id")==wanted) target=_installed.Count-1;
                _library.Items.Add(Str(p,"title")+"    /    "+Str(p,"name")+
                    (last?"    ·    上次使用":"")+(Flag(p,"installed")?"    ·    已安装":"    ·    需补充引擎"));
            }
            _library.SelectedIndex=target>=0 ? target : _installed.Count==0 ? -1 : 0;
            _library.Visibility = _installed.Count>0 ? Visibility.Visible : Visibility.Collapsed;
            _launchHint.Text=_installed.Count==0 ? "没有已下载的方案。可前往下载页，或在下方选择已有的 GGUF 文件。" :
                "本机已下载 " + _installed.Count + " 个模型。启动时会核对文件，自动应用运行设置。";
            _rebinding=false;
            if (_page==0) SelectInstalled();
        }

        private TextBox InputBox(string value)
        {
            return new TextBox { Text=value,Height=34, FontSize=13, VerticalContentAlignment=VerticalAlignment.Center,
                Padding=new Thickness(9,0,9,0), Foreground=BrushFromHex("#E3EFFA"), Background=BrushFromHex("#0D1B2D"),
                BorderBrush=BrushFromHex("#36506B"), CaretBrush=BrushFromHex("#E3EFFA") };
        }

        private static StackPanel Field(string title, Control control)
        {
            var column=new StackPanel { Margin = new Thickness(0,0,12,12) };
            column.Children.Add(LabelText(title,12.5,"#B4CBE2"));
            column.Children.Add(control);
            return column;
        }

        private void BuildSettings(StackPanel main)
        {
            _options=new StackPanel();
            main.Children.Add(_options);
            _options.Children.Add(LabelText("运行设置",21,"#F1F5F9",true));
            _options.Children.Add(LabelText("默认自动匹配硬件。更改在下一次启动生效，较短的上下文可以节省内存。",13,"#ACC0D7"));
            _enginePref=Picker("自动匹配本机硬件","仅使用 CPU");
            _context=Picker("自动选择","2,048","4,096","8,192");
            _idle=InputBox("600");
            _portInput=InputBox("8180");
            var fields=new System.Windows.Controls.Primitives.UniformGrid { Columns=2, Margin=new Thickness(0,10,0,0) };
            fields.Children.Add(Field("推理设备",_enginePref));
            fields.Children.Add(Field("上下文长度上限（词元）",_context));
            fields.Children.Add(Field("空闲休眠（秒，填 0 关闭）",_idle));
            fields.Children.Add(Field("推理服务端口",_portInput));
            _options.Children.Add(fields);
            _options.Children.Add(LabelText("模型保存目录",14,"#DAEBFA",true));
            _options.Children.Add(LabelText("更改后不会移动已有模型。留空使用默认位置，打开目录按钮指向当前已保存的位置。",12.5,"#ACC0D7"));
            var line=new DockPanel { Margin=new Thickness(0,4,0,10) };
            var browse=SmallButton("选择目录",delegate { PickDirectory(); });
            var reset=SmallButton("恢复默认",delegate { _directory.Text=""; });
            DockPanel.SetDock(reset,Dock.Right);
            DockPanel.SetDock(browse,Dock.Right);
            line.Children.Add(reset);
            line.Children.Add(browse);
            _directory=InputBox("");
            _directory.Margin=new Thickness(0,0,10,0);
            line.Children.Add(_directory);
            _options.Children.Add(line);
            var actions=new WrapPanel();
            _save=MakeBtn("保存设置","#67E8CB","#042D2B",13,new Thickness(14,8,14,8),delegate { SaveSettings(); });
            actions.Children.Add(_save);
            actions.Children.Add(SmallButton("打开模型目录",delegate { OpenFolder(_modelPath); }));
            actions.Children.Add(SmallButton("打开下载缓存",delegate { OpenFolder(_archivePath); }));
            actions.Children.Add(SmallButton("连接本机服务",delegate { OpenPage("#local"); }));
            _options.Children.Add(actions);
            _saved=LabelText("",12.5,"#75E4D1");
            _saved.Margin=new Thickness(0,8,0,10);
            _options.Children.Add(_saved);
            _enginePref.SelectionChanged+=delegate { SettingsChanged(); };
            _context.SelectionChanged+=delegate { SettingsChanged(); };
            _idle.TextChanged+=delegate { SettingsChanged(); };
            _portInput.TextChanged+=delegate { SettingsChanged(); };
            _directory.TextChanged+=delegate { SettingsChanged(); };
        }

        private void PickDirectory()
        {
            using (var dlg=new System.Windows.Forms.FolderBrowserDialog())
            {
                dlg.Description="选择存放模型的本机文件夹";
                dlg.SelectedPath=Directory.Exists(_directory.Text) ? _directory.Text : _modelPath;
                if (dlg.ShowDialog()==System.Windows.Forms.DialogResult.OK) _directory.Text=dlg.SelectedPath;
            }
        }

        private void OpenFolder(string folder)
        {
            try
            {
                if (string.IsNullOrWhiteSpace(folder)) { MessageBox.Show("还在读取目录，请稍后再试。"); return; }
                Directory.CreateDirectory(folder);
                Process.Start(new ProcessStartInfo("explorer.exe","\""+folder+"\"") { UseShellExecute=true });
            }
            catch (Exception ex) { MessageBox.Show("无法打开目录。"+ex.Message); }
        }

        private void SettingsChanged()
        {
            if (_rebinding) return;
            _settingsDirty=true;
            _saved.Text="更改尚未保存。";
        }

        private void ReadSettings(Json data)
        {
            var storage=(Json)data["storage"];
            _archivePath=Str(storage,"downloads");
            _modelPath=Str(storage,"models");
            var settings=(Json)data["settings"];
            _lastId=Str(settings,"last_model_id");
            _runningId = Str(data,"running_id");
            _settingsRead=true;
            if (_settingsDirty) return;
            _rebinding=true;
            _enginePref.SelectedIndex=Str(settings,"engine_preference")=="cpu" ? 1 : 0;
            _context.SelectedIndex=Math.Max(0,Array.IndexOf(_limits,ToInt(settings,"context_limit")));
            _idle.Text=Str(settings,"idle_seconds");
            _portInput.Text=Str(settings,"backend_port");
            _directory.Text=Str(settings,"model_dir");
            _directory.ToolTip="当前目录  "+_modelPath;
            _rebinding=false;
        }

        private async void SaveSettings()
        {
            if (_saving || _context.SelectedIndex<0) return;
            int idle,port;
            if (!int.TryParse(_idle.Text,out idle) || idle<0 || idle>65535)
            { _saved.Text="空闲休眠请输入 0 到 65535 之间的整数。"; return; }
            if (!int.TryParse(_portInput.Text,out port) || port<1 || port>65535 || port==_port)
            { _saved.Text="请输入 1 到 65535 之间的端口，避开本机助手正在使用的端口。"; return; }
            var payload = new Json {
                {"engine_preference",_enginePref.SelectedIndex==1 ? "cpu" : "auto"},
                {"context_limit",_limits[_context.SelectedIndex]}, {"idle_seconds",idle},
                {"backend_port",port}, {"model_dir",_directory.Text.Trim()} };
            _saving=true;
            _options.IsEnabled=false;
            _saved.Text="正在保存…";
            try
            {
                await Task.Run(()=>ApiRequest("POST","/api/settings",payload));
                _settingsDirty=false;
                LoadPlans();
                _saved.Text="设置已保存，将在下次启动时应用。";
                BootstrapFromServer(true);
            }
            catch (Exception ex) { _saved.Text="保存失败。"+ex.Message; }
            finally { _saving=false; _options.IsEnabled=true; UpdateControls(); }
        }


        private Grid _planGrid;
        private TextBlock _hardware, _details, _progressLabel, _source;
        private Button _deployButton, _cancelButton, _moreButton, _refreshButton;
        private ProgressBar _progress;
        private readonly List<Json> _plans = new List<Json>();
        private Json _choice;
        private string _phase = "idle", _jobId = "";
        private bool _more, _posting, _loadingPlans, _openAfterInstall, _healthy, _closing;
        private int _revision;
        private string _runningId="";

        private static string Str(Json row, string key)
        {
            object value;
            return row != null && row.TryGetValue(key, out value) && value != null ? value.ToString() : "";
        }

        private static bool Flag(Json row, string key)
        {
            return string.Equals(Str(row, key), "true", StringComparison.OrdinalIgnoreCase);
        }

        private static double Num(Json row, string key)
        {
            double value;
            return double.TryParse(Str(row, key), out value) ? value : 0;
        }

        private static string Size(double bytes)
        {
            if (bytes >= 1e9) return (bytes / 1e9).ToString("0.##") + " GB";
            if (bytes >= 1e6) return (bytes / 1e6).ToString("0.#") + " MB";
            return (bytes / 1000).ToString("0") + " KB";
        }

        private static string Engine(Json row)
        {
            return Str(row, "engine") == "vulkan" ? "显卡加速 · Vulkan" : "处理器 · CPU";
        }

        private static TextBlock LabelText(string text, double size, string color, bool bold = false)
        {
            return new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, FontSize = size,
                Foreground = BrushFromHex(color), FontWeight = bold ? FontWeights.Bold : FontWeights.Normal,
                Margin = new Thickness(0, 0, 0, 5) };
        }

        private static bool Busy(string phase)
        {
            return phase == "preparing" || phase == "downloading" || phase == "starting";
        }

        private void BuildPlans(StackPanel main)
        {
            _catalog = new StackPanel();
            main.Children.Add(_catalog);
            var header = new DockPanel();
            _refreshButton = MakeBtn("重新检测", "#192B40", "#B9D1E6", 12, new Thickness(10,5,10,5), delegate { LoadPlans(); });
            _refreshButton.Margin = new Thickness(0);
            _refreshButton.IsEnabled = false;
            DockPanel.SetDock(_refreshButton, Dock.Right);
            header.Children.Add(_refreshButton);
            header.Children.Add(LabelText("选择适合这台电脑的方案", 21, "#F1F5F9", true));
            _catalog.Children.Add(header);
            _hardware = LabelText("正在识别处理器、显卡、内存和可用磁盘空间…", 12.5, "#ACC0D7");
            _hardware.Margin = new Thickness(0,5,0,12);
            _catalog.Children.Add(_hardware);
            _planGrid = new Grid { Margin = new Thickness(-4,0,-4,0) };
            _catalog.Children.Add(_planGrid);
            _moreButton = MakeBtn("全部方案", "#152334", "#BAE6FD", 12, new Thickness(12,5,12,5),
                delegate { _more = !_more; DrawPlans(); });
            _moreButton.Visibility = Visibility.Collapsed;
            _moreButton.HorizontalAlignment = HorizontalAlignment.Center;
            _moreButton.Margin = new Thickness(0,2,0,8);
            _catalog.Children.Add(_moreButton);

            var panel = new StackPanel();
            _details = LabelText("", 13, "#E2E8F0", true);
            _source = LabelText("", 12, "#ABC1DA");
            _progressLabel = LabelText("", 12.5, "#BAE6FD");
            _progress = new ProgressBar { Minimum = 0, Maximum = 100, Height = 6, Margin = new Thickness(0,3,0,10),
                Foreground=BrushFromHex("#44D9BA"), Background=BrushFromHex("#283B52"), BorderThickness=new Thickness(0) };
            _progress.Visibility = _progressLabel.Visibility = Visibility.Collapsed;
            panel.Children.Add(_details);
            panel.Children.Add(_source);
            panel.Children.Add(_progressLabel);
            panel.Children.Add(_progress);
            var actions = new WrapPanel { Margin = new Thickness(0,6,0,0) };
            var pad = new Thickness(16,9,16,9);
            _deployButton = MakeBtn("正在匹配方案…", "#67E8CB", "#042D2B", 14, pad, delegate { Deploy(false); });
            _deployButton.IsEnabled = false;
            _cancelButton = MakeBtn("取消下载", "#3F1D24", "#FCA5A5", 13, pad, delegate { Deploy(true); });
            _btnOpenChat = MakeBtn("打开对话", "#67E8CB", "#042D2B", 14, pad, delegate { OpenBrowserChat(); });
            _btnStopModel = MakeBtn("停止模型", "#3F1D24", "#FCA5A5", 13, pad, delegate { StopModel(); });
            _cancelButton.Visibility = _btnOpenChat.Visibility = _btnStopModel.Visibility = Visibility.Collapsed;
            actions.Children.Add(_deployButton);
            _onlyDownload=MakeBtn("仅下载","#20344B","#D4E7FA",13,pad,delegate { Deploy(false,true); });
            actions.Children.Add(_onlyDownload);
            actions.Children.Add(_cancelButton);
            actions.Children.Add(_btnOpenChat);
            actions.Children.Add(_btnStopModel);
            actions.Children.Add(MakeBtn("网页向导", "#21354A", "#D4E7FA", 13, pad, delegate { OpenPage("#install"); }));
            actions.Children.Add(MakeBtn("复制 API 地址", "#21354A", "#D4E7FA", 13, pad, delegate { CopyApiAddress(); }));
            panel.Children.Add(actions);
            _copyFeedbackTxt = LabelText("", 12, "#5EEAD4");
            panel.Children.Add(_copyFeedbackTxt);
            main.Children.Add(_actionPanel = new Border { Child=panel, Background=BrushFromHex("#12233A"), BorderBrush=BrushFromHex("#30465D"),
                BorderThickness=new Thickness(1), CornerRadius=new CornerRadius(10), Padding=new Thickness(16,12,16,6), Margin=new Thickness(0,4,0,12) });
        }

        private void DrawPlans()
        {
            _planGrid.Children.Clear();
            _planGrid.ColumnDefinitions.Clear();
            _planGrid.RowDefinitions.Clear();
            int columns = Math.Min(_plans.Count, 3);
            for (int i=0; i<columns; i++) _planGrid.ColumnDefinitions.Add(new ColumnDefinition());
            int count = _more ? _plans.Count : columns;
            _moreButton.Visibility = _plans.Count > columns ? Visibility.Visible : Visibility.Collapsed;
            var visible = new List<Json>(_plans);
            if (!_more && _choice!=null && visible.IndexOf(_choice)>=columns && columns>0) visible[columns-1]=_choice;
            _moreButton.Content = _more ? "收起其他方案" : "查看全部 " + _plans.Count + " 个方案";
            for (int i=0; i<count; i++)
            {
                if (i % columns == 0) _planGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
                Json plan = visible[i];
                bool available = Flag(plan,"available");
                bool active = plan == _choice;
                var body = new StackPanel();
                var heading = new DockPanel();
                var badge = LabelText(!available ? "暂不可用" : active ? (Flag(plan,"recommended") ? "✓ 本机推荐" : "✓ 已选") : Flag(plan,"recommended") ? "推荐" : "", 12,
                    available ? "#5EEAD4" : "#FBBF24", true);
                badge.Margin = new Thickness(4,2,0,0);
                DockPanel.SetDock(badge, Dock.Right);
                heading.Children.Add(badge);
                heading.Children.Add(LabelText(Str(plan,"title"), 16, "#F8FAFC", true));
                body.Children.Add(heading);
                body.Children.Add(LabelText(Str(plan,"name"), 12, "#9DD6F9"));
                body.Children.Add(LabelText(Str(plan,"benefit"), 13, "#F1F5F9"));
                body.Children.Add(LabelText(Str(plan,"tradeoff"), 12, "#ABC1DA"));
                body.Children.Add(LabelText(available ? (Flag(plan,"installed") ? "已安装" : Num(plan,"download_bytes")==0 ? "已缓存" : "下载 " + Size(Num(plan,"download_bytes"))) +
                    "   ·   " + (Str(plan,"engine")=="vulkan"?"Vulkan":"CPU") : Str(plan,"reason"), 12, available ? "#6EE7C5" : "#FCD992", true));
                var card = MakeBtn("", active ? "#103739" : "#152338", "#F1F5F9", 13, new Thickness(13,12,13,8), delegate {
                    if (!available || _posting || Busy(_phase)) return;
                    _choice = plan;
                    DrawPlans();
                    foreach (Button entry in _planGrid.Children)
                        if (entry.Tag==plan) entry.Focus();
                    _progressLabel.Visibility = Visibility.Collapsed;
                    UpdateControls();
                });
                card.Tag = plan;
                card.Content = body;
                card.ToolTip = Str(plan,"reason");
                card.IsEnabled = available;
                card.Margin = new Thickness(4,0,4,8);
                card.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                card.VerticalContentAlignment = VerticalAlignment.Top;
                card.BorderBrush = BrushFromHex(active ? "#5EEAD4" : "#31465C");
                Grid.SetColumn(card, i % columns);
                Grid.SetRow(card, i / columns);
                _planGrid.Children.Add(card);
            }
            UpdateControls();
        }

        private async void LoadPlans()
        {
            if (!_gatewayReady || _loadingPlans) return;
            _loadingPlans = true;
            UpdateControls();
            _refreshButton.IsEnabled = false;
            int rev = _revision;
            try
            {
                var data = await Task.Run(() => ApiRequest("GET","/api/plans",null));
                var hw = (Json)data["hardware"];
                _hardware.Text = string.Format("{0}   ·   {1}   ·   内存 {2:0.#} GiB   ·   可用磁盘 {3:0.#} GiB",
                    Str(hw,"cpu") + " · " + Str(hw,"architecture"),Str(hw,"gpu"),Num(hw,"ram_gib"),Num(hw,"free_disk_gib"));
                var job = (Json)data["deployment"];
                ReadSettings(data);
                string wanted = Busy(Str(job,"phase")) ? Str(job,"id") : Str(_choice,"id");
                _plans.Clear();
                _choice = null;
                foreach (Json plan in (IList)data["plans"])
                {
                    _plans.Add(plan);
                    if (Str(plan,"id")==wanted && Flag(plan,"available")) _choice=plan;
                }
                if (_choice==null) _choice=_plans.Find(p => Flag(p,"recommended") && Flag(p,"available")) ?? _plans.Find(p => Flag(p,"available"));
                FillLibrary();
                if (!_initialized)
                {
                    _initialized=true;
                    if (_installed.Count>0 && !Busy(Str(job,"phase")) && _page!=2) SwitchPage(0);
                }
                DrawPlans();
                if (rev==_revision && !_posting) ShowJob(job);
            }
            catch (Exception ex)
            {
                _hardware.Text = "未能读取部署方案，请重新检测或使用下方的本机模型。";
                AppendLog(ex.Message);
            }
            finally { _loadingPlans=false; UpdateControls(); }
        }

        private void UpdateControls()
        {
            bool busy = Busy(_phase);
            bool locked = _posting || busy || _saving;
            _library.IsEnabled = !locked;
            _save.IsEnabled = _settingsRead && !locked && !_loadingPlans;
            _onlyDownload.Visibility = !busy && _page==1 && _choice!=null && !Flag(_choice,"installed") ? Visibility.Visible : Visibility.Collapsed;
            _onlyDownload.IsEnabled = !locked && !_loadingPlans && Flag(_choice,"available");
            _onlyDownload.Content = _phase=="cancelled" && _jobId==Str(_choice,"id") ? "继续下载" : "仅下载";
            _cancelButton.Content = _phase=="starting" ? "取消启动" : "取消下载";
            bool retry = _choice!=null && _jobId==Str(_choice,"id") && (_phase=="failed" || _phase=="cancelled");
            _refreshButton.IsEnabled = _gatewayReady && !_loadingPlans && !locked;
            _planGrid.IsHitTestVisible = !locked;
            _btnOpenChat.Visibility = _healthy && (!busy || _downloadOnly) ? Visibility.Visible : Visibility.Collapsed;
            _btnStopModel.Visibility = _managed && !busy ? Visibility.Visible : Visibility.Collapsed;
            _btnStopModel.IsEnabled = !_posting;
            _btnStartModel.IsEnabled = !_managed && !_paused && !_starting && !locked && _gatewayReady;
            _deployButton.Visibility = (_managed || (_choice==null && _page==0)) && !busy ? Visibility.Collapsed : Visibility.Visible;
            _deployButton.IsEnabled = Flag(_choice,"available") && !locked && !_managed && !_starting && !_loadingPlans;
            _cancelButton.Visibility = busy ? Visibility.Visible : Visibility.Collapsed;
            _cancelButton.IsEnabled = !_posting;
            _deployButton.Content = busy ? "正在部署…" : retry ? (_phase=="cancelled" ? "继续下载并启动" : "重试并启动") : _choice==null ? (_loadingPlans?"匹配方案中…":"暂无适用方案") :
                !Flag(_choice,"available") ? "当前资源不足" : Flag(_choice,"installed") ? "启动并对话" : Num(_choice,"download_bytes")==0 ? "从缓存安装并启动" : "下载并启动  ·  " + Size(Num(_choice,"download_bytes"));
            if (_choice==null)
            {
                _details.Text = _loadingPlans ? "正在匹配方案…" : _page==0 ? (_healthy ? "当前模型已就绪。" : "下载后，可在这里一键启动模型。") : "可尝试释放内存和磁盘空间，再重新检测。";
                _source.Text = "";
            }
            else
            {
                _details.Text = Str(_choice,"title") + "   ·   " + Str(_choice,"name") + "   ·   " + Engine(_choice) +
                    "   ·   " + (Num(_choice,"context_tokens")/1024).ToString("0.#") + "K 上下文";
                Uri source;
                string host = Uri.TryCreate(Str(_choice,"source"), UriKind.Absolute, out source) ? source.Host : "模型仓库";
                _source.Text = (_managed && !busy ? "切换前请停止当前模型。  " : "") + Str(_choice,"reason") + "  " +
                    (Flag(_choice,"installed") ? "本地文件将先校验。" : host + " / ModelScope / GitHub · " + Str(_choice,"license"));
                _source.ToolTip = Str(_choice,"source");
            }
        }

        private void ShowJob(Json job)
        {
            string old = _phase;
            _phase = Str(job,"phase");
            _jobId = Str(job,"id");
            _downloadOnly=Flag(job,"download_only");
            bool busy=Busy(_phase);
            _pollTimer.Interval = TimeSpan.FromSeconds(busy ? 1 : 2.5);
            if (busy && Str(_choice,"id")!=_jobId)
            {
                var plan = _plans.Find(p => Str(p,"id")==_jobId);
                if (plan!=null) { _choice=plan; if (_plans.IndexOf(plan)>=3) _more=true; DrawPlans(); }
            }
            _progress.Visibility = busy ? Visibility.Visible : Visibility.Collapsed;
            _progress.IsIndeterminate = busy && (_phase!="downloading" || Num(job,"total")<=0);
            _progress.Value = Math.Min(100,Math.Max(0,Num(job,"percent")));
            string note = Str(job,"message");
            if (_phase=="downloading")
            {
                note += "   " + _progress.Value.ToString("0.#") + "%   " + Size(Num(job,"downloaded")) + " / " + Size(Num(job,"total"));
                if (Num(job,"speed_bps")>0) note += "   " + Size(Num(job,"speed_bps")) + "/s";
            }
            if (_phase=="failed") note = (Str(job,"error")!="" ? Str(job,"error") : note) + "  可重试或改选其他方案。";
            if (_phase=="cancelled") note = "已取消。重新开始可复用下载进度。";
            if (_phase=="downloading" && Str(job,"file")!="") note+="\n"+Str(job,"file");
            _progressLabel.ToolTip = Str(job,"file");
            _progressLabel.Text = note;
            _progressLabel.Foreground = BrushFromHex(_phase=="failed" ? "#FFD296" : "#7DE5D3");
            _progressLabel.Visibility = busy || ((_phase=="failed" || _phase=="cancelled") && Str(_choice,"id")==_jobId)
                ? Visibility.Visible : Visibility.Collapsed;
            if (_phase=="installed" && (Busy(old) || _posting))
            {
                _selectedId=_jobId;
                _copyFeedbackTxt.Text="下载完成，文件已通过校验。现在可在启动页使用。";
                _openAfterInstall=false;
                if (_page!=2) SwitchPage(0);
                LoadPlans();
            }
            if (_phase=="ready" && (Busy(old) || _openAfterInstall))
            {
                _managed = _healthy = true;
                _selectedId=_jobId;
                if (_page!=2) SwitchPage(0);
                if (_openAfterInstall && !_closing) OpenBrowserChat();
                _openAfterInstall = false;
                LoadPlans();
                BootstrapFromServer(false);
            }
            if (_phase=="failed" || _phase=="cancelled") _openAfterInstall=false;
            UpdateControls();
        }

        private async void Deploy(bool cancel, bool downloadOnly=false)
        {
            if (_posting || (!cancel && _choice==null)) return;
            _copyFeedbackTxt.Text="";
            _posting=true;
            _revision++;
            UpdateControls();
            try
            {
                Json body = new Json();
                if (!cancel)
                {
                    body["id"] = Str(_choice,"id");
                    body["download_only"] = downloadOnly;
                }
                var data = await Task.Run(() => ApiRequest("POST", cancel?"/api/deploy/cancel":"/api/deploy",body));
                _openAfterInstall = !cancel && !downloadOnly;
                ShowJob(data);
            }
            catch (Exception ex)
            {
                _progressLabel.Visibility=Visibility.Visible;
                _progressLabel.Text="操作未完成，请重试。 " + ex.Message;
                MessageBox.Show(_progressLabel.Text,"LowSpecLLM");
                AppendLog(ex.Message);
            }
            finally { _posting=false; _revision++; UpdateControls(); }
        }


        private Button MakeBtn(string text, string bgHex, string fgHex, double fontSize, Thickness pad, RoutedEventHandler onClick)
        {
            Button btn = new Button();
            btn.Content = text;
            btn.Background = BrushFromHex(bgHex);
            btn.Foreground = BrushFromHex(fgHex);
            btn.BorderBrush = BrushFromHex("#2F4166");
            btn.BorderThickness = new Thickness(1);
            btn.FontSize = fontSize;
            btn.Padding = pad;
            btn.Margin = new Thickness(0, 0, 10, 0);
            btn.FontWeight = FontWeights.Bold;
            btn.Cursor = System.Windows.Input.Cursors.Hand;
            var border = new FrameworkElementFactory(typeof(Border));
            border.SetValue(Border.CornerRadiusProperty, new CornerRadius(7));
            foreach (var pair in new[] { Border.BackgroundProperty, Border.BorderBrushProperty, Border.BorderThicknessProperty })
                border.SetValue(pair, new TemplateBindingExtension(pair));
            border.SetValue(Border.PaddingProperty, new TemplateBindingExtension(Control.PaddingProperty));
            var content = new FrameworkElementFactory(typeof(ContentPresenter));
            content.SetValue(FrameworkElement.HorizontalAlignmentProperty, new TemplateBindingExtension(Control.HorizontalContentAlignmentProperty));
            content.SetValue(FrameworkElement.VerticalAlignmentProperty, new TemplateBindingExtension(Control.VerticalContentAlignmentProperty));
            border.AppendChild(content);
            btn.Template = new ControlTemplate(typeof(Button)) { VisualTree = border };
            var style = new Style(typeof(Button));
            var hover = new Trigger { Property = UIElement.IsMouseOverProperty, Value = true };
            hover.Setters.Add(new Setter(UIElement.OpacityProperty, 0.84));
            style.Triggers.Add(hover);
            var off = new Trigger { Property = UIElement.IsEnabledProperty, Value = false };
            off.Setters.Add(new Setter(UIElement.OpacityProperty, 0.63));
            style.Triggers.Add(off);
            btn.Style = style;
            btn.Click += onClick;
            return btn;
        }

        private void BuildCleanWizardLayout()
        {
            var root = new DockPanel();
            BuildNav(root);
            ScrollViewer scroll = _scroll = new ScrollViewer();
            scroll.VerticalScrollBarVisibility = ScrollBarVisibility.Auto;

            StackPanel main = new StackPanel();
            main.Margin = new Thickness(20, 16, 20, 16);

            // Top Friendly Status Banner
            _topBanner = new Border
            {
                Background = BrushFromHex("#16233A"),
                BorderBrush = BrushFromHex("#2B4268"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(12),
                Padding = new Thickness(16, 12, 16, 12),
                Margin = new Thickness(0, 0, 0, 14)
            };
            StackPanel bannerStack = new StackPanel();
            StackPanel statusLine = new StackPanel { Orientation = Orientation.Horizontal };
            _statusDot = new Ellipse { Width = 11, Height = 11, Fill = BrushFromHex("#F59E0B"), Margin = new Thickness(0, 0, 9, 0), VerticalAlignment = VerticalAlignment.Center };
            _topMainStatus = new TextBlock { Text = "正在自动检测本机显卡、内存与已下载的模型...", FontSize = 14.5, FontWeight = FontWeights.Bold };
            statusLine.Children.Add(_statusDot);
            statusLine.Children.Add(_topMainStatus);

            _topHwSummary = new TextBlock
            {
                Text = "硬件状态读取中...",
                FontSize = 12,
                Foreground = BrushFromHex("#94A3B8"),
                TextWrapping = TextWrapping.Wrap, Margin = new Thickness(20, 3, 0, 0)
            };
            bannerStack.Children.Add(statusLine);
            bannerStack.Children.Add(_topHwSummary);
            _topBanner.Child = bannerStack;
            main.Children.Add(_topBanner);

            BuildLibrary(main);
            BuildPlans(main);
            var manual = new StackPanel();
            var manualSection = _manualPanel = new Expander { Header = "使用已有模型、选择推理引擎或连接本机服务", Foreground = BrushFromHex("#C6D9EA"), FontSize = 13,
                Margin = new Thickness(2,4,0,12), Content = manual };
            main.Children.Add(manualSection);
            manual.Margin = new Thickness(4,12,0,8);
            StackPanel s1Body = new StackPanel();
            _step1Desc = new TextBlock
            {
                Text = "正在检查是否有浏览器或办公软件偷偷占用独立显卡...",
                FontSize = 13,
                Foreground = BrushFromHex("#CBD5E1"),
                TextWrapping = TextWrapping.Wrap,
                Margin = new Thickness(0, 0, 0, 10)
            };
            WrapPanel s1Btns = new WrapPanel();
            _btnStep1Opt = MakeBtn("⚡ 一键把日常软件挪到核显（腾出更多显存）", "#059669", "#FFFFFF", 13, new Thickness(14, 8, 14, 8), delegate { OptimizeIgpu(); });
            _btnStep1Restore = MakeBtn("恢复默认显卡设置", "#1E293B", "#CBD5E1", 12, new Thickness(11, 8, 11, 8), delegate { RestoreIgpu(); });
            _btnStep1Restore.Visibility = Visibility.Collapsed;
            s1Btns.Children.Add(_btnStep1Opt);
            s1Btns.Children.Add(_btnStep1Restore);
            s1Body.Children.Add(_step1Desc);
            s1Body.Children.Add(s1Btns);



            StackPanel s2Body = new StackPanel();

            TextBlock lblModel = new TextBlock { Text = "① 选择要运行的大模型（已自动扫描你的电脑）：", FontSize = 12.5, Foreground = BrushFromHex("#94A3B8"), Margin = new Thickness(0, 0, 0, 4) };
            Grid modelRow = new Grid { Margin = new Thickness(0, 0, 0, 10) };
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            modelRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _modelCombo = new ComboBox { Height = 34, FontSize = 13, Margin = new Thickness(0, 0, 8, 0), VerticalContentAlignment = VerticalAlignment.Center };
            Button browseModelBtn = MakeBtn("📁 手动找模型", "#1E293B", "#E2E8F0", 12, new Thickness(11, 6, 11, 6), delegate { PickGgufManual(); });
            Button rescanBtn = MakeBtn("🔄 重新扫描", "#1E293B", "#E2E8F0", 12, new Thickness(11, 6, 11, 6), delegate { BootstrapFromServer(true); });
            rescanBtn.Margin = new Thickness(0);
            Grid.SetColumn(_modelCombo, 0);
            Grid.SetColumn(browseModelBtn, 1);
            Grid.SetColumn(rescanBtn, 2);
            modelRow.Children.Add(_modelCombo);
            modelRow.Children.Add(browseModelBtn);
            modelRow.Children.Add(rescanBtn);

            TextBlock lblMode = new TextBlock { Text = "② 选择使用方式（系统自动帮你调好底层参数）：", FontSize = 12.5, Foreground = BrushFromHex("#94A3B8"), Margin = new Thickness(0, 0, 0, 4) };
            _scenarioCombo = new ComboBox { Height = 34, FontSize = 13, Margin = new Thickness(0, 0, 0, 10), VerticalContentAlignment = VerticalAlignment.Center };
            _scenarioCombo.Items.Add(new ScenarioItem { Id = "productivity", Title = "📚 超长文档生产力模式（按实时余量选择上下文）" });
            _scenarioCombo.Items.Add(new ScenarioItem { Id = "fast", Title = "🚀 日常极速问答模式（反应最快、显存最宽松）" });
            _scenarioCombo.Items.Add(new ScenarioItem { Id = "eco", Title = "🛡 省内存后台共生模式（减少资源竞争）" });
            _scenarioCombo.SelectedIndex = 0;

            _engineHintTxt = new TextBlock { Text = "正在自动匹配运行引擎...", TextWrapping = TextWrapping.Wrap, FontSize = 12, Foreground = BrushFromHex("#94A3B8"), Margin = new Thickness(0, 0, 0, 10) };

            WrapPanel s2Btns = new WrapPanel();
            _btnStartModel = MakeBtn("▶ 一键启动本地大模型", "#059669", "#FFFFFF", 14.5, new Thickness(20, 10, 20, 10), delegate { QuickStartModel(); });
            s2Btns.Children.Add(_btnStartModel);
            s2Btns.Children.Add(MakeBtn("指定引擎", "#1E293B", "#CBD5E1", 12, new Thickness(11,8,11,8), delegate { PickEngineManual(); }));
            s2Btns.Children.Add(MakeBtn("连接本机服务", "#1E293B", "#CBD5E1", 12, new Thickness(11,8,11,8), delegate { OpenPage("#local"); }));

            s2Body.Children.Add(lblModel);
            s2Body.Children.Add(modelRow);
            s2Body.Children.Add(lblMode);
            s2Body.Children.Add(_scenarioCombo);
            s2Body.Children.Add(_engineHintTxt);
            s2Body.Children.Add(s2Btns);
            manual.Children.Add(s2Body);

            BuildSettings(main);
            _advExpander = new Expander
            {
                Header = "高级选项、核显分流和运行日志",
                Foreground = BrushFromHex("#94A3B8"),
                FontSize = 12,
                IsExpanded = false,
                Margin = new Thickness(2, 2, 2, 0)
            };
            StackPanel advBody = new StackPanel { Margin = new Thickness(0, 8, 0, 0) };
            WrapPanel advBtns = new WrapPanel { Margin = new Thickness(0, 0, 0, 8) };
            advBtns.Children.Add(MakeBtn("打开高级面板", "#1E293B", "#E2E8F0", 12, new Thickness(10,6,10,6), delegate { OpenPage("#expert"); }));
            advBody.Children.Add(s1Body);
            advBtns.Children.Add(MakeBtn("📂 打开配置文件目录", "#1E293B", "#E2E8F0", 12, new Thickness(10, 6, 10, 6), delegate { OpenWorkspaceFolder(); }));

            _logBox = new TextBox
            {
                Height = 120,
                Background = BrushFromHex("#060A11"),
                Foreground = BrushFromHex("#A7F3D0"),
                BorderBrush = BrushFromHex("#1E293B"),
                FontFamily = new FontFamily("Cascadia Code, Consolas"),
                FontSize = 11.5,
                IsReadOnly = true,
                TextWrapping = TextWrapping.Wrap,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                Padding = new Thickness(8)
            };
            advBody.Children.Add(advBtns);
            advBody.Children.Add(_logBox);
            _advExpander.Content = advBody;
            _options.Children.Add(_advExpander);

            scroll.Content = main;
            root.Children.Add(scroll);
            Content = root;
            SwitchPage(1);
        }

        private void AppendLog(string line)
        {
            Dispatcher.BeginInvoke(new Action(delegate
            {
                string stamp = DateTime.Now.ToString("HH:mm:ss");
                if (_logBox.Text.Length > 32000) _logBox.Clear();
                _logBox.AppendText(string.Format("[{0}] {1}\r\n", stamp, line));
                _logBox.ScrollToEnd();
            }));
        }

        private void OnWindowLoaded(object sender, RoutedEventArgs e)
        {
            EnsureGatewayRunning();
            _pollTimer.Start();
        }

        private bool IsGatewayAlive()
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(_baseUrl + "/health");
                req.Timeout = 1200;
                req.Proxy = null;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                {
                    using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    {
                        var obj = new JavaScriptSerializer().Deserialize<Dictionary<string,object>>(sr.ReadToEnd());
                        return obj != null && obj.ContainsKey("service") && (string)obj["service"] == "LowSpecLLM"
                            && obj.ContainsKey("instance") && (string)obj["instance"] == _instance
                            && obj.ContainsKey("version") && (string)obj["version"] == "0.6.0";
                    }
                }
            }
            catch
            {
                return false;
            }
        }

        private void EnsureGatewayRunning()
        {
            for (_port = 8090; _port <= 8099; _port++)
            {
                Title = "LowSpecLLM 0.6 · " + _baseUrl;
                var socket = new TcpListener(IPAddress.Loopback, _port);
                try
                {
                    socket.ExclusiveAddressUse = true;
                    socket.Start();
                    break;
                }
                catch (SocketException)
                {
                    if (IsGatewayAlive())
                    {
                        _gatewayReady = true;
                        AppendLog("已连接本地后台服务 (" + _baseUrl + ")。");
                        BootstrapFromServer(false);
                        return;
                    }
                }
                finally { socket.Stop(); }
            }
            if (_port > 8099) { _topMainStatus.Text = "8090 至 8099 端口均被占用"; return; }
            AppendLog("启动本地网关 " + _baseUrl);
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                string python = System.IO.Path.Combine(_projectRoot, "python", "python.exe");
                psi.FileName = File.Exists(python) ? python : "python";
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";
                psi.Arguments = "-m lowspecllm serve --port " + _port + " --no-browser";
                psi.WorkingDirectory = _projectRoot;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;

                _gatewayProc = new Process { StartInfo = psi };
                _gatewayProc.OutputDataReceived += delegate(object s, DataReceivedEventArgs ev)
                {
                    if (!string.IsNullOrEmpty(ev.Data)) AppendLog(ev.Data);
                };
                _gatewayProc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs ev)
                {
                    if (!string.IsNullOrEmpty(ev.Data)) AppendLog(ev.Data);
                };
                _gatewayProc.Start();
                _gatewayProc.BeginOutputReadLine();
                _gatewayProc.BeginErrorReadLine();
                _ownsGateway = true;

                int tries = 0;
                DispatcherTimer initTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(450) };
                initTimer.Tick += delegate
                {
                    if (_gatewayProc.HasExited || ++tries > 15)
                    {
                        initTimer.Stop();
                        _topMainStatus.Text = "后台启动失败，请检查端口及 Python 环境。";
                        return;
                    }
                    if (!IsGatewayAlive()) return;
                    initTimer.Stop();
                    _gatewayReady = true;
                    BootstrapFromServer(false);
                };
                initTimer.Start();
            }
            catch (Exception ex)
            {
                _topMainStatus.Text = "启动失败，请完整解压便携包或安装 Python 3.10+";
                AppendLog("启动失败: " + ex.Message);
            }
        }

        private Dictionary<string, object> ApiRequest(string method, string path, object payload)
        {
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(_baseUrl + path);
            var _json = new JavaScriptSerializer();
            req.Method = method;
            req.Proxy = null;
            req.Timeout = _closing ? 2000 : 45000;
            if (payload != null)
            {
                byte[] bytes = Encoding.UTF8.GetBytes(_json.Serialize(payload));
                req.ContentType = "application/json; charset=utf-8";
                req.ContentLength = bytes.Length;
                using (Stream st = req.GetRequestStream())
                {
                    st.Write(bytes, 0, bytes.Length);
                }
            }
            try
            {
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    return _json.Deserialize<Json>(sr.ReadToEnd());
            }
            catch (WebException ex)
            {
                if (ex.Response == null) throw;
                using (var sr = new StreamReader(ex.Response.GetResponseStream(), Encoding.UTF8))
                {
                    var error = _json.Deserialize<Json>(sr.ReadToEnd());
                    throw new InvalidOperationException(Str(error,"error"), ex);
                }
            }

        }

        private static int ToInt(Dictionary<string, object> d, string k)
        {
            if (d == null || !d.ContainsKey(k) || d[k] == null) return 0;
            int v;
            if (int.TryParse(d[k].ToString(), out v)) return v;
            double dv;
            if (double.TryParse(d[k].ToString(), out dv)) return (int)dv;
            return 0;
        }

        private async void BootstrapFromServer(bool manualRefresh)
        {
            if (_scanning || !_gatewayReady) return;
            _scanning = true;
            LoadPlans();
            try
            {
                Dictionary<string, object> d = await Task.Run(() => ApiRequest("GET", "/api/wizard/bootstrap", null));
                if (d == null) return;

                // 1. Render Step 1 advice
                Dictionary<string, object> audit = d.ContainsKey("audit") ? d["audit"] as Dictionary<string, object> : null;
                if (audit != null)
                {
                    _detectedThiefPaths.Clear();
                    IList thieves = audit.ContainsKey("vram_thieves") ? audit["vram_thieves"] as IList : null;
                    int unpinnedCount = 0;
                    if (thieves != null)
                    {
                        foreach (object item in thieves)
                        {
                            Dictionary<string, object> t = item as Dictionary<string, object>;
                            if (t != null && t.ContainsKey("path") && t["path"] != null)
                            {
                                _detectedThiefPaths.Add(t["path"].ToString());
                                bool pinned = t.ContainsKey("pinned_to_igpu") && Convert.ToBoolean(t["pinned_to_igpu"]);
                                if (!pinned) unpinnedCount++;
                            }
                        }
                    }

                    bool hasBackup = audit.ContainsKey("has_igpu_backup") && Convert.ToBoolean(audit["has_igpu_backup"]);
                    _btnStep1Restore.Visibility = hasBackup ? Visibility.Visible : Visibility.Collapsed;

                    var gpu = audit["gpu"] as Dictionary<string,object>;
                    if (unpinnedCount > 0 && gpu != null && Convert.ToBoolean(gpu["is_hybrid_dgpu_igpu"]))
                    {
                        _step1Desc.Text = string.Format("💡 发现 {0} 款常驻桌面软件（如浏览器/编辑器）尚未绑定到核显。点击下方按钮一键挪去核显，重启这些软件后请核对显存变化。", unpinnedCount);
                        _btnStep1Opt.Visibility = Visibility.Visible;
                    }
                    else
                    {
                        _step1Desc.Text = "✅ 无需调整核显分流。";
                        _btnStep1Opt.Visibility = Visibility.Collapsed;
                    }
                }

                // 2. Populate discovered models & engines in Step 2
                Dictionary<string, object> settings = d.ContainsKey("settings") ? d["settings"] as Dictionary<string, object> : null;
                string savedGguf = (settings != null && settings.ContainsKey("gguf_path") && settings["gguf_path"] != null)
                    ? settings["gguf_path"].ToString() : "";
                _selectedEngineExe = (settings != null && settings.ContainsKey("engine_binary_path") && settings["engine_binary_path"] != null)
                    ? settings["engine_binary_path"].ToString() : "";

                Dictionary<string, object> disc = d.ContainsKey("discovered") ? d["discovered"] as Dictionary<string, object> : null;
                _modelCombo.Items.Clear();
                int selIndex = 0;

                if (disc != null && disc.ContainsKey("models"))
                {
                    IList models = disc["models"] as IList;
                    if (models != null && models.Count > 0)
                    {
                        int idx = 0;
                        foreach (object mo in models)
                        {
                            Dictionary<string, object> m = mo as Dictionary<string, object>;
                            if (m == null) continue;
                            string mname = m.ContainsKey("name") ? m["name"].ToString() : "Model";
                            string mpath = m.ContainsKey("path") ? m["path"].ToString() : "";
                            double gib = ToInt(m, "total_weight_mib") / 1024.0;
                            Dictionary<string, object> fit = m.ContainsKey("fit") ? m["fit"] as Dictionary<string, object> : null;
                            string badge = (fit != null && fit.ContainsKey("badge_zh")) ? fit["badge_zh"].ToString() : "🟢 可运行";

                            _modelCombo.Items.Add(new ModelItem
                            {
                                DisplayText = string.Format("{0}  ({1:F1} GB · {2})", mname, gib, badge),
                                FullPath = mpath
                            });
                            if (!string.IsNullOrEmpty(savedGguf) && string.Equals(mpath, savedGguf, StringComparison.OrdinalIgnoreCase))
                            {
                                selIndex = idx;
                            }
                            idx++;
                        }
                        _modelCombo.SelectedIndex = selIndex;
                    }
                }

                if (_modelCombo.Items.Count == 0 && !string.IsNullOrEmpty(savedGguf) && File.Exists(savedGguf))
                {
                    _modelCombo.Items.Add(new ModelItem { DisplayText = System.IO.Path.GetFileName(savedGguf), FullPath = savedGguf });
                    _modelCombo.SelectedIndex = 0;
                }
                else if (_modelCombo.Items.Count == 0)
                {
                    _modelCombo.Items.Add(new ModelItem { DisplayText = "暂未扫到 .gguf 模型（请点右侧「手动找模型」）", FullPath = "" });
                    _modelCombo.SelectedIndex = 0;
                }

                if (!string.IsNullOrEmpty(_selectedEngineExe))
                {
                    _engineHintTxt.Text = "✅ 已自动匹配运行引擎: " + _selectedEngineExe;
                    _engineHintTxt.Foreground = BrushFromHex("#10B981");
                }
                else
                {
                    _engineHintTxt.Text = "⚠️ 暂未自动扫到推理引擎 (strata.exe / llama-server.exe)，如未在外部启动模型，请点击「指定引擎」。";
                    _engineHintTxt.Foreground = BrushFromHex("#F59E0B");
                }

                PollStatus();
                if (manualRefresh) AppendLog("已完成电脑全盘常见目录重新扫描。");
            }
            catch (Exception ex)
            {
                AppendLog("初始化引导信息异常: " + ex.Message);
            }
            finally { _scanning = false; }
        }

        private async void PollStatus()
        {
            if (_polling || !_gatewayReady) return;
            _polling = true;
            try
            {
                int rev = _revision;
                var job = await Task.Run(() => ApiRequest("GET","/api/deploy",null));
                if (!_posting && rev==_revision) ShowJob(job);
                Dictionary<string, object> res = await Task.Run(() => ApiRequest("GET", "/api/telemetry", null));
                if (rev != _revision) return;
                if (res == null) return;

                Dictionary<string, object> t = res.ContainsKey("telemetry") ? res["telemetry"] as Dictionary<string, object> : null;
                if (t != null)
                {
                    double vFree = ToInt(t, "vram_free_mib") / 1024.0;
                    double vTotal = ToInt(t, "vram_total_mib") / 1024.0;
                    double rFree = ToInt(t, "ram_avail_mib") / 1024.0;
                    double rTotal = ToInt(t, "ram_total_mib") / 1024.0;
                    double commitFree = ToInt(t, "commit_avail_mib") / 1024.0;
                    _topHwSummary.Text = string.Format("可用内存 {0:F1} / {1:F1} GiB    ·    系统提交余量 {2:F1} GiB",rFree,rTotal,commitFree);
                    if (vTotal>0) _topHwSummary.Text += string.Format("    ·    独显可用 {0:F1} / {1:F1} GiB",vFree,vTotal);
                }

                Dictionary<string, object> b = res.ContainsKey("backend") ? res["backend"] as Dictionary<string, object> : null;
                if (b != null)
                {
                    bool healthy = b.ContainsKey("upstream_healthy") && Convert.ToBoolean(b["upstream_healthy"]);
                    bool managed = b.ContainsKey("managed_process_running") && Convert.ToBoolean(b["managed_process_running"]);

                    _healthy = healthy;
                    _statusDot.Fill = BrushFromHex(healthy ? "#5EEAD4" : managed || Busy(_phase) ? "#FBBF24" : "#8BABD2");
                    _topMainStatus.Text = Busy(_phase) ? "正在部署方案，请保留此窗口，可最小化" :
                        healthy ? "模型服务已就绪" : managed ? "正在加载本地模型…" : "本机部署   /   选择方案后自动配置，完成即可对话";
                    _topBanner.BorderBrush = BrushFromHex(healthy ? "#308A7E" : "#2B4268");
                    if (healthy && managed)
                    {
                        var running=_plans.Find(p=>Str(p,"id")==_runningId);
                        if (running!=null) _topMainStatus.Text="模型已就绪   ·   "+Str(running,"name");
                    }
                    _btnStartModel.Content = managed ? "切换前请停止模型" : "启动本机模型";
                    if (!Busy(_phase) && !healthy && !managed && b.ContainsKey("exit_code") && b["exit_code"] != null)
                        _topMainStatus.Text = "引擎已退出（代码 " + b["exit_code"] + "），请在网页高级面板查看日志。";
                    _managed = managed;
                    var guard = res.ContainsKey("guard") ? res["guard"] as Dictionary<string,object> : null;
                    _paused = guard != null && (string)guard["level"] == "paused";
                    UpdateControls();
                    if (_paused)
                    {
                        _statusDot.Fill = BrushFromHex("#F59E0B");
                        _topMainStatus.Text = "资源余量过低，已暂停接收新请求。余量恢复后自动继续。";
                    }
                }
            }
            catch (Exception ex) { _topMainStatus.Text = "后台连接中断 " + ex.Message; }
            finally { _polling = false; }
        }

        private void OptimizeIgpu()
        {
            if (_detectedThiefPaths.Count == 0)
            {
                MessageBox.Show("没有需要调整的日常软件。", "LowSpecLLM", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
            try
            {
                Dictionary<string, object> payload = new Dictionary<string, object>();
                payload["paths"] = _detectedThiefPaths;
                ApiRequest("POST", "/api/igpu/apply", payload);
                BootstrapFromServer(false);
                MessageBox.Show("已完成一键核显分流设置（并已自动备份原始注册表）！\n重启浏览器等日常软件后即可释放独显空间。", "优化成功", MessageBoxButton.OK, MessageBoxImage.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show("优化失败: " + ex.Message, "提示", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
        }

        private void RestoreIgpu()
        {
            try
            {
                ApiRequest("POST", "/api/igpu/restore", new Dictionary<string, object>());
                BootstrapFromServer(false);
                MessageBox.Show("已恢复默认显卡分配设置！", "恢复成功", MessageBoxButton.OK, MessageBoxImage.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show("恢复失败: " + ex.Message, "提示", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
        }

        private void PickGgufManual()
        {
            OpenFileDialog dlg = new OpenFileDialog();
            dlg.Title = "选择你的本地 .gguf 模型文件";
            dlg.Filter = "GGUF 模型文件 (*.gguf)|*.gguf|所有文件 (*.*)|*.*";
            if (dlg.ShowDialog() == true)
            {
                Dictionary<string, object> p = new Dictionary<string, object>();
                p["gguf_path"] = dlg.FileName;
                try { ApiRequest("POST", "/api/inspect-gguf", p); }
                catch (Exception ex) { MessageBox.Show("无法读取所选模型 " + ex.Message); return; }

                ModelItem item = new ModelItem { DisplayText = System.IO.Path.GetFileName(dlg.FileName) + " (手动选择)", FullPath = dlg.FileName };
                _modelCombo.Items.Insert(0, item);
                _modelCombo.SelectedIndex = 0;
            }
        }

        private void PickEngineManual()
        {
            OpenFileDialog dlg = new OpenFileDialog();
            dlg.Title = "选择推理引擎程序 (strata.exe 或 llama-server.exe)";
            dlg.Filter = "推理引擎 (*.exe)|*.exe|所有文件 (*.*)|*.*";
            if (dlg.ShowDialog() == true)
            {
                _selectedEngineExe = dlg.FileName;
                Dictionary<string, object> p = new Dictionary<string, object>();
                p["engine_binary_path"] = _selectedEngineExe;
                try { ApiRequest("POST", "/api/settings", p); } catch { }
                _engineHintTxt.Text = "✅ 已指定运行引擎: " + _selectedEngineExe;
                _engineHintTxt.Foreground = BrushFromHex("#10B981");
            }
        }

        private async void QuickStartModel()
        {
            ModelItem mi = _modelCombo.SelectedItem as ModelItem;
            ScenarioItem si = _scenarioCombo.SelectedItem as ScenarioItem;
            string gguf = (mi != null) ? mi.FullPath : "";
            string sc = (si != null) ? si.Id : "productivity";

            if (string.IsNullOrEmpty(gguf))
            {
                MessageBox.Show("请先点击「📁 手动找模型」选择你要运行的 .gguf 模型文件！", "提示", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }

            try
            {
                Dictionary<string, object> payload = new Dictionary<string, object>();
                payload["scenario_id"] = sc;
                payload["gguf_path"] = gguf;
                payload["engine_binary_path"] = _selectedEngineExe;
                _starting = true;
                _btnStartModel.IsEnabled = false;
                await Task.Run(() => ApiRequest("POST", "/api/wizard/quick-start", payload));
                _runningId="";
                AppendLog("已发送一键启动指令，正在装入模型权重...");
                PollStatus();
            }
            catch (Exception ex) { MessageBox.Show("启动提示：\n" + ex.Message, "LowSpecLLM", MessageBoxButton.OK, MessageBoxImage.Warning); }
            finally { _starting = false; UpdateControls(); }
        }

        private async void StopModel()
        {
            try
            {
                await Task.Run(() => ApiRequest("POST","/api/backend/stop",new Json()));
                PollStatus();
                LoadPlans();
            }
            catch (Exception ex) { MessageBox.Show("暂时无法停止。 " + ex.Message); }
        }

        private void OpenBrowserChat() { OpenPage("#chat"); }

        private void OpenPage(string hash)
        {
            try
            {
                Process.Start(new ProcessStartInfo(_baseUrl + "/" + hash) { UseShellExecute = true });
            }
            catch (Exception ex)
            {
                MessageBox.Show("打开浏览器失败: " + ex.Message);
            }
        }

        private void CopyApiAddress()
        {
            Clipboard.SetText(_baseUrl + "/v1");
            _copyFeedbackTxt.Text = "已复制 " + _baseUrl + "/v1 ！粘贴到 Cherry Studio 或 Cursor 的 OpenAI 接口地址栏即可。";
        }

        private void OpenWorkspaceFolder()
        {
            OpenFolder(System.IO.Path.Combine(_projectRoot, "workspace"));
        }

        private void CheckClosing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            _closing=true;
            bool active = _posting || Busy(_phase);
            if (!active && _gatewayReady)
            {
                try { active = Busy(Str(ApiRequest("GET","/api/deploy",null),"phase")); }
                catch { _ownsGateway=false; }
            }
            if (active)
            {
                _closing=false;
                e.Cancel=true;
                MessageBox.Show("正在下载或启动模型。请最小化窗口等待完成，或取消下载后再退出。","LowSpecLLM");
            }
        }

        private void OnWindowClosed(object sender, EventArgs e)
        {
            _pollTimer.Stop();
            if (_ownsGateway && _gatewayProc != null && !_gatewayProc.HasExited)
            {
                if (_gatewayReady)
                {
                    try { ApiRequest("POST", "/api/backend/stop", new Dictionary<string, object>()); }
                    catch { return; } // A busy session must be allowed to finish.
                }
                try
                {
                    if (_gatewayProc != null && !_gatewayProc.HasExited) _gatewayProc.Kill();
                }
                catch { }
            }
        }

        [STAThread]
        public static void Main()
        {
            Application app = new Application();
            app.Run(new AppWindow());
        }
    }
}
