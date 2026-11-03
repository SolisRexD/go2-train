# 在 Windows 训练和观察 Go2

在克隆后的项目根目录执行以下命令；原开发机目录为 `E:\supermimic`，其他设备可使用任意目录。Windows 用于小规模训练、调试和实时观察，配置确认后再到服务器扩大训练。下面的默认命令全部使用原生 Windows Python，不启动 WSL。平台相关改动见 [PORTABILITY.md](PORTABILITY.md)，统一搜索标记为 `OS-PORTABILITY`。新设备先按 [README.md](README.md) 安装依赖。

当前已使用社区 Go2 版 SuperMimic：训练中由 MuJoCo 采集状态转移，拟合可微世界模型，通过模型内推演与 BPTT 更新 actor，并训练 critic。Windows 已完成原始基线检查、单门槛试跑以及二维沙盒的 48 迭代短训练；尚未完成论文全量复现或完整通行训练。默认窗口优先加载最新沙盒检查点。执行策略时只需要 actor，世界模型用于训练阶段的优化。

## 当前主任务：二维沙盒

同一个策略在开放场景内联合学习。当前地图为 `noise-prefabs-v2`：连续噪声地形先生成，再按规则选址和放置院落、楼梯平台、门廊。建筑间距缩短到 7.2 m，增加练习点密度；单机器人附近最多加载 16 栋建筑。CPU 查看和 GPU 批训练均使用固定容量地形/建筑池，随着机器人移动补充区域，详见 [SANDBOX.md](docs/SANDBOX.md)。旧版 48 迭代拼块地图检查点仅作 actor 预览，不能说明新地图通行能力；更换世界版本后应使用 `-ActorCheckpoint`，重新训练世界模型与 critic。

```powershell
.\run-go2.ps1 -Mode train -Config configs/train-sandbox-local.json -ActorCheckpoint go2-lab/weights/terrain.pt
.\run-go2.ps1 -Checkpoint outputs/training/<本次目录>/model_128.pt
```

沙盒中 `F` 切换全景/跟随镜头，`WASD` 改变行走目标；`N` 为人工跳到相邻地块，仅用于检查地图。

## 早先的单门槛回归检查

本次 4 cm 门槛任务使用 16 环境，世界模型更新 128 次、actor 更新 64 次、critic 更新 256 次。检查点和日志保存在本机 `outputs/`，不随 Git 同步。任务范围及重跑命令见 [THRESHOLD_PILOT.md](docs/THRESHOLD_PILOT.md)。

```powershell
.\run-go2.ps1 -Checkpoint outputs/training/2026-11-03_19-41-13_threshold-pilot/model_128.pt
```

## 直接打开交互窗口

```powershell
.\run-go2.ps1
.\run-go2.ps1 -Seed 43              # 用不同种子观察噪声地形和建筑布局
```

默认显示二维沙盒并加载本机最新的沙盒检查点；没有检查点时会提示使用社区 actor 预览地图。显式加 `-Terrain stairs` 可查看原台阶追逐基线。可直接操作：

- 空格：暂停/继续。
- Enter：重置机器人和目标。
- 右方向键：暂停时前进一步。
- `-` / `=`：放慢/加快仿真。
- 鼠标左键拖动：转动视角；滚轮：缩放。

```powershell
.\run-go2.ps1 -Terrain flat
.\run-go2.ps1 -Terrain stairs_inv
```

窗口使用原生 CPU MuJoCo 步进和 CPU 策略推理，避免单机器人频繁同步 CUDA 的开销。模型、地形、执行器参数、力矩限幅、动作延迟及 actor 都来自同一社区实现，观测按上游顺序和 5 帧历史组成。预览使用标称参数，不做训练时的域随机化与观测加噪；CPU MuJoCo 与 Warp 的轨迹不能视为逐步完全一致。

若需要直接观察完整 GPU 批量环境，可显式选择：

```powershell
.\run-go2.ps1 -Physics warp
```

该模式额外支持 `P` 显示奖励曲线、`R` 显示/隐藏调试几何体。单环境 GPU 接口有额外开销，速度以窗口实际显示为准。默认 CPU 查看入口的交互速度更适合本地观察。

## Windows 小规模训练

先运行完整链路检查，确认采样、世界模型拟合、BPTT 策略更新、critic 更新和保存都能执行：

```powershell
.\run-go2.ps1 -Mode smoke-train
```

正常本地训练默认使用 `configs/train-sandbox-local.json`：12 个环境、128 次迭代，复用 SuperMimic Trainer，关闭可选的 `torch.compile`。旧 `configs/train-local.json` 保留为追逐基线配置，需显式选择。

```powershell
.\run-go2.ps1 -Mode train
.\run-go2.ps1 -Mode train -NumEnvs 16 -Iterations 1000
```

默认沙盒配置前 64 次迭代用于世界模型预热，之后才开始策略更新。短运行不能当作可用的行走策略。规模小也需要足够训练时间，现成策略效果不代表从零训练已复现。

初始化已有 actor，让世界模型与 critic 从头训练：

```powershell
.\run-go2.ps1 -Mode train -ActorCheckpoint .\go2-lab\weights\flat.pt
```

训练记录位于 `outputs/training/<时间>_<运行名>/`，包括 TensorBoard 事件、`launch.json` 和 `model_*.pt`。修改上游任意训练字段可用 `-Set`，例如：

```powershell
.\run-go2.ps1 -Mode train -Set 'wm_batch=64','imag_batch=64','horizon=16'
```

查看训练结果时传入实际检查点；平地训练必须选择平地场景：

```powershell
$checkpoint = Get-ChildItem .\outputs\training\*\model_*.pt | Sort-Object LastWriteTime -Descending | Select-Object -First 1
.\run-go2.ps1 -Terrain flat -Checkpoint $checkpoint.FullName
```

这个命令选择最近保存的模型，可能是 smoke 检查点；也可以把 `-Checkpoint` 换成指定训练轮次的路径。训练与查看是两个独立入口，可在第二个终端打开已保存的模型。

完整检查点恢复训练：

```powershell
.\run-go2.ps1 -Mode train -Resume $checkpoint.FullName -Set 'continue_run=true'
```

上游 `weights/*.pt` 只包含 actor，用 `-ActorCheckpoint` 初始化；恢复完整训练用本项目训练得到的 `model_*.pt`。迁移到服务器的安装、配置与恢复命令见 [PORTABILITY.md](PORTABILITY.md)。

## 实际验证记录

2026-11-02 在原生 Windows 上完成。可随仓库查看的摘要见 [验证记录](docs/VALIDATION.md)；下面列出的 `outputs/` 原始记录仅保留在开发机，不随 Git 同步：

- PyTorch CUDA 矩阵运算、Warp CUDA 识别、MuJoCo 物理步进通过；127 个安装包依赖一致，上游 25 个测试通过。
- 16 个环境、4 次训练迭代：世界模型更新 4 次，actor 与 critic 各更新 3 次，保存检查点，权重全部有限。原始记录：`outputs/training-check-win32.json`。
- 默认 CPU 查看器完成 500 个控制步、10 秒台阶仿真，两次检查计算耗时分别约 2.18 秒与 1.64 秒；打开交互窗口后观测到约 0.97–0.98 倍实时运行速度。原始记录：`outputs/native-cpu-stairs-check.json` 和 `outputs/native-viewer-status.json`。平地 actor 与反向台阶另通过各 2 秒步进检查。
- 完整 Warp 台阶环境也完成 250 步、5 秒仿真，计算耗时约 33.3 秒。它用于核对完整训练环境，不作为默认单机器人查看入口。
- 用 10 组相同状态对照实际 mjlab 观测管理器：关节顺序、动作缩放、各项观测、5 帧历史和 actor 输出通过检查，最大绝对误差约 `2.9e-6`。原始记录：`outputs/preview-parity.json`，可用 `scripts/check_preview.py` 重跑。

这些记录验证软件链路与性能，不是楼梯通行验收。现有策略仍是社区追逐基线，会跌倒，也未验证足端零磕碰。上游台阶最高 10 cm、踏面 40 cm；本项目所需普通建筑楼梯、低速控制、足端绊碰评测及原装传感器适配见 [GO2_TASK.md](GO2_TASK.md)，尚需单独实现与训练。

## 环境与安装

```powershell
.\run-go2.ps1 -Mode doctor
```

| 环境 | 用途 | 版本 |
| --- | --- | --- |
| 根目录 `.venv` | 最初安装的 Windows MuJoCo | Python 3.12.14 / MuJoCo 3.17.0 |
| `runtime/windows/.venv` | 原生 Windows 训练与策略查看 | Python 3.12.14 / PyTorch 2.14.1+cu130 / mjlab 1.6.0 / MuJoCo 与 MuJoCo Warp 3.11.0 / Warp 1.19.0 |
| `runtime/pyproject.toml` 与 `uv.lock` | Linux 服务器依赖 | 同一套固定训练框架版本 |

mjlab 的版本约束要求独立的 MuJoCo 3.11.0 环境，因此保留原来的 MuJoCo 3.17.0，并单独安装训练依赖。无需另外安装 CUDA Toolkit；Windows CUDA 检查已通过。首次运行某类场景时 Warp 会编译并缓存内核，后续启动复用缓存。

恢复 Windows 环境：

```powershell
uv sync --project runtime/windows --frozen --python 3.12.14
```

无显示器的服务器使用 Python 训练入口，不打开桌面窗口。服务器和本地使用相同训练代码，但应分别创建虚拟环境，不复制 `.venv`。

## 可选录像与历史 WSL 结果

```powershell
.\run-go2.ps1 -Mode record -Terrain stairs -Seconds 10
```

录像是显式选择的离线功能，不参与默认查看流程。此前 WSL 中的台阶视频、训练检查点与环境仍保留；当前没有用 WSL 承担 Windows 的正常运行。旧的 `scripts/run_go2.py demo` 表示离线录像，PowerShell 的 `-Mode demo` 则作为 `play` 的兼容别名。

`references/` 保存论文与原始资料；`go2-lab/` 是可修改的运行副本，本地改动见 [runtime/local-changes.md](runtime/local-changes.md)。项目没有连接或控制真实 Go2。
