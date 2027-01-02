import AppKit
import Metal

final class Launcher: NSObject, NSApplicationDelegate {
    let process = Process()
    let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 420, height: 195),
                          styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
    let status = NSTextField(labelWithString: "正在启动本机服务…")
    lazy var openButton = NSButton(title: "打开启动器", target: self, action: #selector(openPage))
    var address: URL?
    var quitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        window.title = "LowSpecLLM"
        window.isReleasedWhenClosed = false
        let title = NSTextField(labelWithString: "本地模型启动器")
        title.font = .boldSystemFont(ofSize: 22)
        let tip = NSTextField(labelWithString: "关闭浏览器后服务仍会运行。退出应用会停止模型。")
        tip.textColor = .secondaryLabelColor
        openButton.isEnabled = false
        openButton.keyEquivalent = "\r"
        let quit = NSButton(title: "退出应用", target: NSApp, action: #selector(NSApplication.terminate(_:)))
        let buttons = NSStackView(views: [openButton, quit])
        let stack = NSStackView(views: [title, status, tip, buttons])
        stack.orientation = .vertical
        stack.spacing = 13
        stack.frame = window.contentView!.bounds.insetBy(dx: 16, dy: 16)
        window.contentView!.addSubview(stack)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        let files = Bundle.main.resourceURL!
        let ready = temp.appendingPathComponent("address")
        process.executableURL = files.appendingPathComponent("python/bin/python3.13")
        process.arguments = ["-I", "-B", files.appendingPathComponent("mac_entry.py").path, ready.path]
        if MTLCreateSystemDefaultDevice() == nil {
            var env = ProcessInfo.processInfo.environment
            env["LOWSPECLLM_NO_METAL"] = "1"
            process.environment = env
        }
        process.terminationHandler = { _ in
            DispatchQueue.main.async {
                if !self.quitting {
                    self.status.stringValue = "本机服务已停止，请重新打开应用。"
                    self.openButton.isEnabled = false
                }
            }
        }
        do {
            try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: false,
                                                    attributes: [.posixPermissions: 0o700])
            try process.run()
            Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { timer in
                if !self.process.isRunning { timer.invalidate(); return }
                guard let text = try? String(contentsOf: ready, encoding: .ascii),
                      let url = URL(string: text), url.scheme == "http",
                      url.host == "127.0.0.1", url.port != nil else { return }
                timer.invalidate()
                self.address = url
                self.status.stringValue = "本机服务运行中"
                self.openButton.isEnabled = true
                self.openPage()
            }
        } catch { status.stringValue = "启动失败，请检查安装包和系统版本。" }
    }

    @objc func openPage() {
        if let url = address { NSWorkspace.shared.open(url) }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) {
        quitting = true
        if process.isRunning { process.terminate() }
        try? FileManager.default.removeItem(at: temp)
    }
}
if CommandLine.arguments.contains("--self-test") {
    let files = Bundle.main.resourceURL!
    let probe = Process()
    probe.executableURL = files.appendingPathComponent("python/bin/python3.13")
    probe.arguments = ["-I", "-B", files.appendingPathComponent("mac_entry.py").path, "--self-test"]
    try probe.run()
    probe.waitUntilExit()
    exit(probe.terminationStatus)
}
let app = NSApplication.shared
let launcher = Launcher()
app.delegate = launcher
app.setActivationPolicy(.regular)
app.run()
