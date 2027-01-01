# LowSpecLLM

**在 Windows 或 macOS 上选个适合自己电脑的模型，下载后直接对话。** 启动器会检查处理器、显卡、可用内存和磁盘空间，说明每个方案适合做什么、要下载多少、有什么局限。无需单独安装 Python、pip 包或 CUDA 工具链。

**[下载 Windows x64 安装程序](https://github.com/moruoruo/LowSpecLLM/releases/latest/download/LowSpecLLM-Setup-x64.exe)**　·　[轻量便携版](https://github.com/moruoruo/LowSpecLLM/releases/latest/download/LowSpecLLM-Lite-x64.zip)　·　[完整发布与校验值](https://github.com/moruoruo/LowSpecLLM/releases/latest)

[Windows ARM64](https://github.com/moruoruo/LowSpecLLM/releases/latest/download/LowSpecLLM-win-arm64.zip) · [Mac 苹果芯片](https://github.com/moruoruo/LowSpecLLM/releases/latest/download/LowSpecLLM-macos-arm64.zip) · [Mac Intel](https://github.com/moruoruo/LowSpecLLM/releases/latest/download/LowSpecLLM-macos-x64.zip) · [硬件兼容性与验证说明](docs/COMPATIBILITY.md)

打开 Mac 的「关于本机」，显示 Apple M 系列芯片就选苹果芯片包，显示 Intel 处理器就选 Intel 包。Mac 版需要 macOS 13.3 或更新版本，使用临时签名，未经 Apple 公证，系统可能拦截。Windows 可在「设置 → 系统 → 系统信息」中查看系统类型。ARM64 电脑请选 ARM64 便携包。

A lightweight Windows and macOS launcher for local GGUF models. It checks available memory, compares five model sizes, resumes interrupted downloads, verifies files, and starts a local chat server. The interface is in Simplified Chinese.

![LowSpecLLM 网页启动器中的硬件检测和方案选择](docs/launcher.png)

## 第一次使用

1. Mac 解压后打开 LowSpecLLM.app，保留状态窗口。Windows 安装到可写的本地目录。安装版内置 Python 和 CPU 引擎，默认不需要管理员权限。便携版解压后双击 `LowSpecLLM-Desktop.exe`。
2. 打开 **下载**。先看推荐理由和下载量，或点「查看全部 5 个方案」。只想快速试用，可以选「即刻体验」。
3. 点 **下载并启动**，等到就绪后在浏览器里对话。也可以点 **仅下载**，准备好多个模型后从 **启动** 页切换。切换前先停止正在运行的模型。
4. 想把模型放在其他盘，先到 **设置** 选择一个本地文件夹。切换目录不会移动或删除旧模型。这里还能设置仅 CPU、上下文上限、空闲休眠和端口。

安装版默认创建当前用户的桌面和开始菜单快捷方式。轻量版首次使用需要联网获取引擎和模型。离线包内置两种引擎和 0.5B 入门模型，其他模型按需联网下载。安装程序未做代码签名，建议从本仓库 Releases 下载并核对 SHA-256。若缺少 Microsoft Visual C++ 运行库，请按安装程序提示安装[微软官方 x64 版本](https://learn.microsoft.com/zh-cn/cpp/windows/latest-supported-vc-redist)。

## 选哪个模型

| 方案 | 权重下载量 | 适合的任务 | 需要权衡 |
|---|---:|---|---|
| [即刻体验 · Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | 491 MB | 验证安装、改写短句 | 复杂问题容易答错 |
| [轻量日常 · Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | 1.12 GB | 翻译、润色、短文摘要 | 多步推理需要复核 |
| [均衡助手 · Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | 2.50 GB | 整理资料、起草邮件、短代码 | 老处理器长回复较慢 |
| [进阶创作 · Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | 5.03 GB | 文档分析、多轮问答、编程辅助 | 需要更多内存或独显 |
| [深度任务 · Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B-GGUF) | 9.00 GB | 复杂指令、长文改写、代码审阅 | 内存与磁盘需求最高 |

表中为 Q4_K_M 权重的十进制大小。界面还会计算缺少的引擎、断点进度和解压空间。推荐随当前可用内存、系统提交余量、显存和已安装文件变化。下载前会再次检查，启动前会读取实际 GGUF 结构。无法确认独显能力时优先 CPU。Vulkan 初始化失败时会尝试 CPU，内存不足仍会停止并说明原因。

## 本地运行与数据

- 支持 Windows x64、Windows ARM64、Apple Silicon 和符合要求的 Intel Mac，建议从 8 GB 内存起步。4 GB 电脑可在有足够空闲资源时尝试入门模型。CPU、核显和独显的兼容范围见[实测记录](docs/TESTING.md)。macOS 需要 13.3 或更高版本，Intel Mac 需要 AVX2 和 FMA。Linux 暂无自动安装包。
- 模型从 Qwen 在 Hugging Face 和 ModelScope 的固定版本下载，Intel Mac 使用 [llama.cpp b13074](https://github.com/ggml-org/llama.cpp/releases/tag/b13074)，其余平台使用 [llama.cpp b13689](https://github.com/ggml-org/llama.cpp/releases/tag/b13689)。下载支持取消、续传、自动重试及 SHA-256 校验。请勿修改引擎文件夹。已有 GGUF 或其他本地服务可从「本机模型」接入。
- Mac 数据保存在 `~/Library/Application Support/LowSpecLLM`，Windows 便携版数据保存在解压目录。默认模型目录为 `models/starter`，下载中的权重保留为 `.part`。引擎在 `runtime`，配置和引擎缓存分别在 `workspace/settings.json`、`workspace/downloads`。卸载安装版会保留使用中创建的文件，包括下载的模型、引擎缓存与设置。不要公开分享整个安装目录。
- 对话和文件问答使用本机服务。支持 UTF-8 文本和代码、图片与 PDF。图片和 PDF 需要 Windows OCR 及对应识别语言，限制 10 MiB、120 页。识别可能有误，可展开来源核对。工具返回的大段内容可能暂存到 `workspace/tool_spills`。
- 网关默认使用 `http://127.0.0.1:8090/v1`，桌面端会自动避开已占用端口。点「复制 API 地址」获取实际值。支持 Chat Completions，以及 Messages、Responses 的非流式子集。仅适合可信本机单用户，不要暴露到公网。程序不会自动修改显卡偏好、系统分页文件或驱动。

## 开发与反馈

[构建与测试](docs/BUILD.md) · [各档验证范围](docs/TESTING.md) · [提交问题](https://github.com/moruoruo/LowSpecLLM/issues)

反馈时请附应用版本、操作系统版本、CPU、显卡、内存、选择的方案及错误提示。请先删去个人路径、密钥、聊天内容和文档原文。

项目代码使用 [MIT](LICENSE)。模型、引擎、嵌入式 Python 与安装组件保留各自许可，见 [docs/licenses](docs/licenses)、运行时目录及上游仓库。
