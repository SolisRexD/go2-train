# Windows 与服务器之间迁移

Windows 用于小规模训练、调试和交互观察；确认任务与配置后，将同一套 Python 代码放到 Linux 服务器扩大训练。操作系统不是算法分支。

新设备所需工具、依赖下载来源和未纳入 Git 的资源说明见 [下载与资源清单](docs/DOWNLOADS.md)。

统一搜索标记为 `OS-PORTABILITY`：

```powershell
rg -n OS-PORTABILITY scripts run-go2.ps1 runtime go2-lab/go2_supermimic -g '*.py' -g '*.ps1' -g '*.toml' -g '!**/.venv/**' -g '!**/wheelhouse/**'
```

| 修改位置 | 作用 |
| --- | --- |
| `run-go2.ps1` | Windows 原生 Python 路径及 PowerShell 参数；服务器直接用 Python 入口 |
| `runtime/windows/pyproject.toml`、`uv.lock` | Windows wheel 与依赖锁定 |
| `runtime/pyproject.toml`、`uv.lock` | Linux/服务器依赖锁定 |
| `scripts/go2_platform.py` | OpenGL 后端、线程数、项目相对路径、依赖版本兼容 |
| `scripts/train_go2.py` | 配置加载、输出路径、设备选择、编译选项 |
| `configs/train-local.json` | 本地环境数、batch、缓冲区、迭代数；默认关闭 `torch.compile` |
| `configs/train-server.json` | 服务器规模预设；默认开启 `torch.compile` |
| `go2-lab/go2_supermimic/supermimic/train.py` | 新增 `TrainCfg.device`，替换唯一固定的训练设备选择 |
| `scripts/play_go2.py` | Windows/Linux 共用的实时策略查看入口 |
| `scripts/native_preview.py` | 默认单机器人 CPU MuJoCo 预览；GPU 批量训练代码仍复用上游 Trainer |

CUDA 设备和 batch 大小属于硬件配置，不代表 Windows 与 Linux 必须使用不同算法。两端复用同一个 Trainer、世界模型、actor、critic 和任务实现。Windows 训练使用 PyTorch eager 模式，避免默认依赖服务器上的 Triton 编译环境；Warp 的 CUDA 内核编译仍会正常进行。单机器人 CPU 预览也是跨平台代码，并非 Windows 专属算法；它使用标称参数，不含训练随机化，最终效果应回到完整训练环境评测。

原有根目录 `.venv` 保留 Python 3.12.14 / MuJoCo 3.17.0。训练框架 mjlab 1.6.0 固定 MuJoCo / MuJoCo Warp 3.11.0，因此在 `runtime/windows/.venv` 中单独安装训练依赖。两套环境均是原生 Windows。

Linux 服务器从项目根目录安装并运行：

```bash
uv sync --project runtime --frozen --python 3.12.14
runtime/.venv/bin/python scripts/train_go2.py --profile server --device cuda:0
```

服务器配置是扩容起点；应按服务器显存调整 `--num-envs`、`--set wm_batch=...`、`--set imag_batch=...`。目前没有远程连接服务器或启动大规模训练。

搬迁时复制代码、两个依赖锁文件、配置、模型资源及需要继续训练的完整 `model_*.pt`，重新创建环境。不要复制 Windows `.venv`、Warp 编译缓存或 Windows 路径。

```bash
runtime/.venv/bin/python scripts/train_go2.py --profile server \
  --resume outputs/training/你的运行目录/model_100.pt \
  --set continue_run=true
```

`--resume` 恢复完整模型和优化器。加 `continue_run=true` 才继续原迭代计数与课程进度；否则从当前权重重新计数。它不会恢复回放缓冲区、仿真状态或随机数状态，因此不是逐步完全相同的断点续跑。保持任务、观测、网络形状和控制参数一致，并将确认后的本地配置一起带到服务器；更换规模不会自动等同于已验证的训练配方。

上游 `weights/*.pt` 只有 actor，不能当作完整 `--resume`。可用 `--actor-checkpoint` 初始化策略，世界模型与 critic 会重新训练。刚完成几次迭代的 smoke 检查点只用于验证运行链路。

桌面查看用 `MUJOCO_GL=glfw`。无显示器的 Linux 服务器若需要渲染可设置 `MUJOCO_GL=egl`；纯训练没有打开查看器的要求。不要把 Windows 的 GLFW 设置强行替换为 EGL。

历史 `scripts/download_wheels.py` 是为之前 WSL 离线安装准备 Linux wheel 的工具，不参与正常的 Windows 启动。原始文本快照位于 `references/code/go2-supermimic-source/`；运行副本 `go2-lab/` 的本地改动列在 `runtime/local-changes.md`。
