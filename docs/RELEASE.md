# 自动测试与正式发布

每次向本仓库推送分支时，两套云端服务会并行测试。普通分支和 GitHub 手动运行只验收。只有 main 的 push 可以发布。无需保持本机开机。

| 服务 | 环境 | 原生检查 |
| --- | --- | --- |
| [CircleCI](https://app.circleci.com/pipelines/github/moruoruo/LowSpecLLM) | macOS 15、26，Apple Silicon | ARM64、签名和入口自检、首次 CPU、离线 Metal 或经验证的 CPU 回退、离线 CPU |
| [GitHub Actions](https://github.com/moruoruo/LowSpecLLM/actions/workflows/compatibility.yml) | macOS 15、26，Intel | x64、签名和入口自检、首次与离线 CPU |
| GitHub Actions | Windows x64、Windows 11 ARM64 | 原生 Python、实际解压运行、首次与离线 CPU。x64 另验收安装程序和离线包 |

各任务执行适用的回归测试与模拟硬件矩阵。两套 Mac 均取 macOS 15 的构建作为发布包。测试使用临时目录和公开的固定模型，下载需要外网。虚拟机性能不能外推为实体机速度。

## 如何更新

1. 合入 main 即可。推荐一个功能使用一次 squash 合并。运行结果以 GitHub 工作流为准，其中 apple 任务核对同一仓库、分支和完整提交号的两份 CircleCI 结果及压缩包。若机器繁忙，最多轮询 40 分钟。服务故障、额度耗尽、缺少任一结果或包校验失败都不会发布。
2. 当前版本系列为 0.6。从 v0.6.0 发布后 main 的合并提交 435e01e 起，沿第一父链统计触及应用、打包脚本、工具、配方、许可证的提交数作为修订号。一次推送含多次改动可能跳号。仅改 CI、测试用例或说明不会增加版本号。若上次有尚未发布的产品更新，后续合入修复后也会重新尝试发布。
3. CI 在构建的工作区内同步 Python、pyproject.toml 和 Windows 启动器握手版本。源码中的 0.6.0 是构建模板。需要本地复现时，在干净的完整克隆中运行 `python -B .github/version.py <完整提交号>`，随后按 [构建说明](BUILD.md) 重新编译启动器和打包。切换新版本系列时一起更新版本模板、界面系列号及 .github/version.py 的基线和测试。
4. 校验任务生成七个分发文件与 SHA256SUMS.txt。发布任务串行执行，在公开前重新检查 main、版本、草稿归属及全部文件摘要。不会改写既有标签或覆盖其他草稿。成功时标记为 Latest。签名及公证限制见 [下载页](https://github.com/moruoruo/LowSpecLLM/releases/latest)。

## 故障恢复

- CircleCI 当前使用公开项目的只读 API，不向 CircleCI 提供 GitHub 发布令牌。仓库改为私有或迁移时需重新配置。确认两个 Apple 任务属于同一提交，若环境故障可在 CircleCI 重跑整个工作流，然后在 GitHub 重跑原 push 失败的任务。手动新建 workflow_dispatch 只验证。
- 同一提交、相同校验值的中断草稿可由原任务继续上传。若重新编译后摘要不同，先检查旧草稿和新构建，再处理冲突。请勿手动把失败草稿标为正式版。
- .circleci/config.yml 指定 Xcode 镜像，.circleci/native.sh 的 Python 下载版本与校验值应和 desktop/package_macos.py 同步更新。镜像换代时须保留操作系统与架构检查。
