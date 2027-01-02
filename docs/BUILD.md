# 构建 Windows 和 macOS 版本

[自动测试、版本号与正式发布](RELEASE.md)

Windows ARM64 使用相同的 WPF 启动器，配套独立的 ARM64 Python。运行完桌面编译命令后执行 `python desktop/package.py --dest build/arm64 --arm64 --zip build/LowSpecLLM-win-arm64.zip`。

在有 Xcode 命令行工具和 Python 3 的 Mac 上运行 `python3 desktop/package_macos.py --dest dist`。脚本按本机架构下载并校验 [Python 独立发行包](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215)，编译 Swift 入口，临时签名并运行程序包自检。可选参数 `--arch arm64` 用于 Intel Mac 交叉编译，生成的程序仍需要在目标平台测试。

## Windows x64

Python 3.10+，仅用标准库。桌面端用 Windows 自带 .NET Framework 4.x WPF 编译器。源码模式需自行提供引擎和模型，或运行下载向导。

```powershell
.\desktop\build_desktop.ps1
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m lowspecllm serve --port 8090
```

## 打包

在项目根目录运行。每次指定新的目标目录。构建会从固定 URL 获取缺少的依赖，按长度和 SHA-256 验证。也可传入 `--cache` 指定已下载原始归档与模型所在目录。发布前请在空目录验证安装、端口占用、下载恢复、启动、首答与退出。

```powershell
python desktop/package.py --dest build/lite --zip build/LowSpecLLM-Lite-x64.zip
python desktop/package.py --dest build/offline --offline --zip build/LowSpecLLM-Offline-x64.zip
python desktop/package.py --dest build/setup --setup build/LowSpecLLM-Setup-x64.exe --makensis "C:\Tools\NSIS\makensis.exe"
```

只有生成安装程序时需要 [NSIS](https://nsis.sourceforge.io/Download)，本版使用 3.13。安装程序接受 `/S /PORTABLE /D=完整目录` 进行静默解包验证，目录参数必须放最后。此模式不写快捷方式和卸载项。普通安装使用当前用户配置，默认安装到本地应用数据目录下的 Programs 文件夹。

## 添加模型

1. 在 `lowspecllm/catalog.py` 登记模型 ID、上游仓库、固定 revision、文件名、许可、长度与 SHA-256。双源必须提供完全一致的单文件权重。
2. 在 `lowspecllm/profiles.py` 对照模型结构填写层数、KV 头数、头尺寸、上下文与适用条件。测试低内存、未知显存、核显、独显和空间不足场景。
3. 验证下载中断、校验失败与不联网复用。用真实模型检查启动日志、首答和停止后资源回收，分别记录实际测试与模拟结果。

桌面与网页共用本地 API。读取 `GET /api/plans` 获取推荐和配置。向 `POST /api/deploy` 提交 `{"id":"qwen05","download_only":true}` 仅下载，省略 download_only 则自动启动。查看 `GET /api/deploy`，用 `POST /api/deploy/cancel` 取消。安装入口不接受自定义命令或下载 URL。
