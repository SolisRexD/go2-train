# 新设备下载与资源清单

从本项目 GitHub 仓库克隆后，运行仿真所需的代码、Go2 模型、三套社区 actor 和论文已经齐全。需要联网安装的是 Git、uv、Python、Python 依赖，以及 GPU 训练所需的 NVIDIA 驱动。[当前楼梯与延迟补偿推理权重](../go2-lab/weights/stair-delay-wide.contract.json)已随 Git 提交，离线仿真见[现场电脑接手](DEPLOYMENT.md)。用于恢复训练的本机完整检查点未提交。

以下版本按当前仓库锁文件整理。安装依赖以对应平台的 `uv.lock` 为准；不需要手工逐个安装 wheel，也不要复制另一台机器的 `.venv`。

## 需要另外安装的工具

| 内容 | 官方地址 | 获取方式与用途 |
| --- | --- | --- |
| Git | [下载页](https://git-scm.com/downloads) | Windows 可用 `winget install --id Git.Git -e`；Linux 使用发行版包管理器。私有仓库还需要 GitHub 账号的访问权限 |
| uv | [安装说明](https://docs.astral.sh/uv/getting-started/installation/)、[发布下载](https://github.com/astral-sh/uv/releases) | Windows 可用 `winget install --id astral-sh.uv -e`；Linux 安装命令见下方 |
| Python 3.12.14 | [uv Python 安装说明](https://docs.astral.sh/uv/guides/install-python/)、[uv 使用的 Python 构建来源](https://github.com/astral-sh/python-build-standalone/releases) | `uv python install 3.12.14`，或由下面的 `uv sync --python 3.12.14` 自动下载；无需更换系统 Python |
| NVIDIA 驱动 | [官方下载页](https://www.nvidia.com/Download/index.aspx)、[CUDA 驱动兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/) | 按显卡与操作系统安装支持当前 CUDA 13.0 wheel 的驱动；服务器通常由管理员或云镜像提供 |

当前训练安装使用 CUDA wheel 自带的运行库，不要求单独安装 CUDA Toolkit。Windows 小规模训练不依赖 WSL、Gazebo 或 ROS；原生 CPU 查看器不要求 CUDA 执行仿真，但当前训练和 `doctor` 检查需要 NVIDIA GPU。

## Python 依赖的下载地址和版本

| 主要依赖 | 当前训练版本 | 下载来源 |
| --- | --- | --- |
| PyTorch | `2.14.1+cu130` | [官方 CUDA 13.0 索引](https://download.pytorch.org/whl/cu130)、[torch wheel 索引](https://download.pytorch.org/whl/cu130/torch/) |
| mjlab | `1.6.0` | [PyPI 文件页](https://pypi.org/project/mjlab/1.6.0/#files) |
| MuJoCo | `3.11.0` | [PyPI 文件页](https://pypi.org/project/mujoco/3.11.0/#files) |
| MuJoCo Warp | `3.11.0` | [PyPI 文件页](https://pypi.org/project/mujoco-warp/3.11.0/#files) |
| Warp | `1.19.0` | [PyPI 文件页](https://pypi.org/project/warp-lang/1.19.0/#files) |

**全部依赖的具体文件 URL、版本与 SHA-256 已保存在 Git 中：**

- Windows：[runtime/windows/uv.lock](../runtime/windows/uv.lock)。
- Linux：[runtime/uv.lock](../runtime/uv.lock)。
- 最初的轻量 MuJoCo 环境：[根目录 uv.lock](../uv.lock)，其中 MuJoCo 为 `3.17.0`。这是独立环境；Go2 训练使用上表的 `3.11.0`，不要混装。

锁文件的每个包条目中，`wheels` / `sdist` 记录文件 URL 和校验值；`uv sync --frozen` 按当前平台选择相应文件。PyPI 文件域名为 `files.pythonhosted.org`，PyTorch 锁定的 wheel 文件域名为 `download-r2.pytorch.org`。这些是依赖下载源，不需要另行购买模型或数据集。

历史 Linux 离线清单 [runtime/wheels-linux.json](../runtime/wheels-linux.json) 还列出了 Python 3.12 / Linux x86_64 的 146 个 wheel 直链与校验值，配套工具为 [scripts/download_wheels.py](../scripts/download_wheels.py)。这是之前 WSL 离线安装的辅助流程，不适用于 Windows wheel；将来更新依赖锁后应重新核对清单，正常联网安装直接使用 `uv sync`。

## 新设备安装命令

以下命令在项目根目录运行。Windows 安装 Git、uv 后重新打开终端，再克隆本仓库或进入已有目录。

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e

# 新终端中，完成 GitHub 身份验证后执行。
git clone https://github.com/SolisRexD/supermimic-go2.git
cd supermimic-go2
uv sync --project runtime/windows --frozen --python 3.12.14
.\run-go2.ps1 -Mode doctor
.\run-go2.ps1
```

Linux 安装 uv，随后在克隆的项目根目录创建训练环境：

```bash
# Git 和 NVIDIA 驱动由发行版包管理器或服务器镜像提供。
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

git clone https://github.com/SolisRexD/supermimic-go2.git
cd supermimic-go2
uv sync --project runtime --frozen --python 3.12.14
runtime/.venv/bin/python scripts/run_go2.py doctor
```

首次安装与 Warp 内核编译需要等待。Linux 如果需要查看窗口或渲染，还需要显示服务及发行版提供的 OpenGL/EGL 系统库；无显示器训练与渲染设置见 [PORTABILITY.md](../PORTABILITY.md)。安装命令不会下载本机训练产物；新设备预览使用仓库已有的社区基线。训练与查看命令见 [RUNNING.md](../RUNNING.md) 和 [SANDBOX.md](SANDBOX.md)。

## 已经随 Git 保存的资源

| 资源 | 仓库位置 | 原始来源，供核对或恢复 |
| --- | --- | --- |
| Go2 XML 和模型网格 | `go2-lab/go2_supermimic/robot/` | [固定提交中的 robot 目录](https://github.com/Zhengtianjin/go2-supermimic/tree/d9eee9b3f248e5300e636c433255db2c1c3e086a/go2_supermimic/robot) |
| 社区 actor：平地、障碍、地形 | `go2-lab/weights/flat.pt`、`obstacles.pt`、`terrain.pt` | [固定提交中的 weights 目录](https://github.com/Zhengtianjin/go2-supermimic/tree/d9eee9b3f248e5300e636c433255db2c1c3e086a/weights) |
| SuperMimic 原论文 PDF | `references/papers/SuperMimic_2610.28480v1.pdf` | [arXiv v1 PDF](https://arxiv.org/pdf/2610.28480v1)，[下载来源和 SHA-256](../references/papers/SuperMimic_2610.28480v1.source.json) |
| 原始社区文本源码快照 | `references/code/go2-supermimic-source/` | [固定提交](https://github.com/Zhengtianjin/go2-supermimic/tree/d9eee9b3f248e5300e636c433255db2c1c3e086a) |

正常克隆后不需要再从上游下载这些文件，也不需要 Git LFS。`scripts/prepare_go2_runtime.py` 是最初还原上游资源的工具，会检测并拒绝覆盖本项目已修改的源码，不属于新设备安装步骤。

沙盒地形由代码和种子生成，建筑由代码中的预设生成，没有需要另行下载的地图包。当前 Go2 沙盒训练也不依赖人体动作数据集。

## 未随 Git 保存的可选外部策略

上游地形训练配方引用了一个额外的 MoE-CTS 行走策略，用于采集世界模型训练数据。它与仓库已有的 `terrain.pt` 不同，**当前沙盒默认配置没有启用它**：

- [上游说明](../go2-lab/README.md)：搜索 `driver-policy`。
- [Hugging Face 文件目录](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929)。
- [exported/policy.pt 下载入口](https://huggingface.co/wty-yy/go2_rl_gym_data/resolve/main/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929/exported/policy.pt)。
- 对应源码：[wty-yy/go2_rl_gym](https://github.com/wty-yy/go2_rl_gym)。

这是上游 README 提供的地址；本项目尚未下载或验证该外部策略，未固定其 Hugging Face revision 或 SHA-256。若后续采用，放到例如 `outputs/external-policies/moe-cts/policy.pt`，记录实际 revision 与校验值，并按上游 driver 接口验证。不要直接当作本项目的 `--actor-checkpoint` 或完整 `--resume` 文件。

## 本地生成的文件：没有公共下载地址

| 未进 Git 的内容 | 如何在另一台设备恢复 |
| --- | --- |
| `outputs/training/<运行目录>/model_*.pt` | 从训练设备单独传输所选检查点及同目录 `launch.json`，记录源码提交号、地图版本与种子；按 [迁移说明](../PORTABILITY.md) 恢复 |
| 导出的 `.onnx` / actor 文件 | 从产生它的训练设备传输，连同观测布局、归一化参数与控制配置；本项目尚未完成真机部署导出流程 |
| `.venv/`、`runtime/windows/.venv/`、`runtime/.venv/` | 在目标设备重新执行对应的 `uv sync` |
| `runtime/wheelhouse/`、uv/Warp/CUDA 缓存 | 按锁文件重新下载或在目标机器重新编译；不需要复制旧缓存 |
| 日志、录像、评测报告 | 从原设备传输，或重新运行生成；不影响克隆后的基础安装 |
| `.env`、凭据、机器人连接配置 | 在目标设备自行配置，不写入 Git |

目前没有为本项目训练检查点创建 GitHub Release、云盘或其他下载入口。因此“代码已同步”不代表另一台机器已经获得本机训练进度。社区 actor 只包含策略，不能替代完整训练检查点。

## 后续真机开发的官方来源

[Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python)、[Unitree SDK2 C++](https://github.com/unitreerobotics/unitree_sdk2)、[Unitree ROS2](https://github.com/unitreerobotics/unitree_ros2) 是后续接口适配的来源，当前 Windows 仿真安装不依赖它们。真机适配尚未完成，版本与安装方式需要按实际 Go2 EDU 的系统和固件确认，见 [DEPLOYMENT.md](DEPLOYMENT.md)。
