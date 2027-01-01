# 0.6 系列硬件兼容性

[下载与版本说明](https://github.com/moruoruo/LowSpecLLM/releases) · [原生测试记录](https://github.com/moruoruo/LowSpecLLM/actions/workflows/compatibility.yml)

| 电脑 | 选择的便携包 | 推理方式与限制 |
|---|---|---|
| Windows 10 / 11，Intel 或 AMD x64 | win-x64 | 独显使用 Vulkan，需能读取显存余量并匹配实际设备。仅有核显、缺少驱动读数或显卡启动失败时使用 CPU。 |
| Windows 11 ARM64 | win-arm64 | 原生 CPU。上游构建面向 ARMv8.7-A，早期芯片可能缺少指令。未启用 NPU 或 Adreno 加速。 |
| Apple Silicon，macOS 13.3+ | macos-arm64 | 统一内存只计一次。入门模型用 CPU，其他方案可尝试 Metal。找不到可用设备或启动失败会尝试 CPU。 |
| Intel Mac，macOS 13.3+ | macos-x64 | 需 AVX2 和 FMA，使用 CPU。保留最后可用的固定 Intel 引擎，不将独显容量加入内存。 |

Windows 解压后打开 LowSpecLLM-Desktop.exe。Mac 解压后打开 LowSpecLLM.app，点「打开启动器」可重新打开本机页面。退出应用会停止托管模型。Mac 应用使用本机临时签名，未经 Apple 公证，系统可能阻止打开。不要关闭系统安全功能。只从本仓库发布页下载并核对校验值。

启动器会先检查配置和空间，再按用户选择下载文件。Mac 和 Windows ARM64 在首次下载权重前会校验引擎并试运行帮助命令。这能发现部分缺少运行库和指令集不匹配的问题，无法保证所有运算指令都受支持。建议先用「即刻体验」验证本机。内存不足时先关闭占用大的程序或选小模型。

## 验证方式

- 本机双显卡 Windows 测试使用 Ryzen 9 7945HX、Radeon 610M、RTX 4060 Laptop 和 32 GiB 内存。核对了物理显卡标识、Vulkan 推理、设置、仅下载、启动和停止。
- [第一轮包内测试](https://github.com/moruoruo/LowSpecLLM/actions/runs/53158522508) 已在 Windows Server 2025 x64、Windows 11 ARM64 和 macOS 15 / 26 Intel 宿主通过。测试用临时目录下载 0.5B 模型、验证完整性、启动本地服务、检查首答、停止进程，再检查离线复用。每个系统只执行适用的测试。Apple Silicon 的结果以发布说明和对应任务为准。
- 在仓库运行 `python tools/compat_matrix.py --csv hardware-matrix.csv` 生成 54 组硬件样本 × 8 种资源条件 × 2 组设置，共 864 个模拟场景。每个场景核对全部 5 个方案。GPU 名称用于说明样本，模拟只验证选择和容量逻辑，不代表在 864 台实体电脑上测过。驱动、发热、推理速度和长时间稳定性需要实体设备验证。
- `python -X utf8 -B -m unittest discover -s tests` 运行离线回归。运行 `python -X utf8 -B tools/native_smoke.py` 会临时联网下载官方引擎和约 491 MB 入门模型，结束时清理独立测试目录。

未覆盖的情况包括所有 Apple GPU 的真实性能、早期 Windows ARM 处理器、每款 AMD / Intel 独显驱动、32 位系统和受限的企业设备。CPU 回退仍需检查内存余量。暂不支持 Linux 自动部署和 Mac 图片 / PDF OCR。
