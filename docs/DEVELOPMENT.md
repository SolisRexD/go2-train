# 多设备开发

每台机器克隆一份代码并单独创建虚拟环境。Git 同步源码、配置和锁文件；虚拟环境、CUDA 编译缓存、安装包、录像和训练输出留在本机。机器人网格、论文和三套社区基线权重已经在仓库中，无需在新设备重新下载上游资源。

需要另外安装的工具、依赖下载地址、可选外部策略和训练产物迁移说明集中在 [下载与资源清单](DOWNLOADS.md)。当前没有本项目训练检查点的公共下载地址。

## 日常同步

开始工作前，先在没有未提交修改的分支上更新：

```bash
git switch main
git pull --ff-only
git switch -c work/terrain-task
```

保存并推送当前设备上的工作：

```bash
git status
git add <本次修改的文件>
git commit -m "Describe the change"
git push -u origin HEAD
```

另一台机器继续同一分支：

```bash
git fetch origin
git switch --track origin/work/terrain-task
```

如果本地已经有该分支，执行 `git switch work/terrain-task` 后 `git pull --ff-only`。同时开发不同改动时使用不同分支，再通过 Pull Request 合并；未提交的文件不会自动出现在另一台机器上。

## 环境与配置

Windows：

```powershell
uv sync --project runtime/windows --frozen --python 3.12.14
.\run-go2.ps1 -Mode doctor
```

Linux：

```bash
uv sync --project runtime --frozen --python 3.12.14
runtime/.venv/bin/python scripts/run_go2.py doctor
```

拉取依赖文件变化后重新执行对应的 `uv sync --frozen`。需要升级依赖时同时更新相应 `pyproject.toml` 与 `uv.lock`，并分别核对 Windows 和 Linux；不要只修改已安装的虚拟环境。平台适配集中在带 `OS-PORTABILITY` 注释的位置。

`configs/train-local.json`、`train-smoke.json`、`train-server.json` 管理训练规模。改变机器人、任务或观测时，两端应使用同一版本代码和已经确认的配置，不能只同步权重。

## 检查改动

使用训练环境的 Python 运行上游测试：

```powershell
.\runtime\windows\.venv\Scripts\python.exe -m pytest go2-lab/tests -q
```

Linux 把解释器换为 `runtime/.venv/bin/python`。修改观测或动作适配时执行 `scripts/check_preview.py` 对照 CPU 查看器和实际 mjlab 管理器，该检查需要 CUDA。修改训练链路时执行 smoke，再考虑扩大训练。文档改动不需要重跑训练。

## 训练产物如何跨设备使用

完整检查点保存在 `outputs/training/<运行目录>/model_*.pt`。它们不进入 Git；需要迁移训练时，单独传输所选检查点及同目录的 `launch.json`，记录对应的 Git 提交号，再按 [PORTABILITY.md](../PORTABILITY.md) 恢复。

仓库自带的 `go2-lab/weights/*.pt` 是固定来源的社区 actor，仅用于基线或初始化策略。不要用大规模训练检查点覆盖这些文件。

`references/code/go2-supermimic-source/` 是原始快照，业务改动放在 `go2-lab/` 和 `scripts/`。`scripts/prepare_go2_runtime.py` 是最初恢复上游文件的工具，会拒绝覆盖已经修改的源码；正常克隆无需执行它。

## 提交范围

当前源码和基础资源均小于 GitHub 单文件大小限制，普通 Git 即可同步。未来的大型数据集和训练权重使用单独的私有制品存储，不持续累积到 Git 历史中。

不要提交 `.env`、访问令牌、SSH 私钥、机器人登录密码或设备专属配置。`.gitignore` 已排除常见环境、缓存、输出及凭据文件；提交前仍用 `git diff --cached` 查看本次内容。
