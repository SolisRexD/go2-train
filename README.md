# SuperMimic for Go2 EDU

将 SuperMimic 方法用于 Unitree Go2 EDU 的研究工程。目标是在不加装组件、允许使用原装雷达/相机的条件下，低速稳定通过门槛、上下台阶与楼梯，并减少足端、腿部和机身磕碰。

**Windows 做小规模训练和实时观察，Linux 服务器做大规模训练；两端复用同一训练代码。** 本仓库包含运行所需的 Go2 网格和三套社区基线 actor 权重，克隆后按对应平台安装依赖即可，不需要复制虚拟环境。

新设备先看 [下载与资源清单](docs/DOWNLOADS.md)：工具下载地址、各平台依赖锁、已包含的模型和论文，以及本地训练检查点的单独迁移方式。

当前主任务是 [二维程序化沙盒](docs/SANDBOX.md)：先用多尺度噪声生成连续起伏地形，再按坡度、高差和间距规则生成院落、楼梯平台和门廊，同一策略学习自然地面及建筑中的门槛、台阶和楼梯。随着机器人移动生成并回收附近地形与建筑。已接入社区 Go2 版 SuperMimic 的真实采样、世界模型拟合、BPTT 策略更新和 critic 训练。原来的 [4 cm 门槛试跑](docs/THRESHOLD_PILOT.md) 保留作回归检查。短训练不代表稳定通行能力；原装传感器和真机部署尚未接入。

## 获取代码

私有仓库需要使用获授权的 GitHub 账号登录 Git：

```bash
git clone https://github.com/SolisRexD/supermimic-go2.git
cd supermimic-go2
```

## Windows

需要 Git、uv；GPU 训练需要兼容当前 CUDA wheel 的 NVIDIA 驱动。训练环境已在 RTX 5070 上验证，无需另装 CUDA Toolkit。

```powershell
uv sync --project runtime/windows --frozen --python 3.12.14
.\run-go2.ps1                         # 实时查看沙盒，优先加载本机最新沙盒检查点
.\run-go2.ps1 -Mode doctor            # 检查 CUDA 与依赖
.\run-go2.ps1 -Mode smoke-train       # 最小完整训练循环
.\run-go2.ps1 -Mode train            # 本地沙盒训练，默认 12 环境
```

窗口中空格暂停/继续、Enter 重置、右方向键单步、鼠标控制视角。默认查看器使用 CPU MuJoCo 实时步进，训练使用 GPU 批量环境；需要观察完整批量环境时使用 `-Physics warp`。

默认本地沙盒预设为 128 次迭代，前 64 次拟合世界模型；短训练不能据此得到可用行走策略。未训练的新设备会明确提示使用社区基线预览沙盒地图。原 `smoke` 仍为 4 次迭代的旧基线检查。详细命令见 [RUNNING.md](RUNNING.md)。

当前沙盒任务使用专用配置：

```powershell
.\run-go2.ps1 -Mode train -Config configs/train-sandbox-local.json -ActorCheckpoint go2-lab/weights/terrain.pt
```

## Linux 服务器

```bash
uv sync --project runtime --frozen --python 3.12.14
runtime/.venv/bin/python scripts/train_go2.py --profile smoke
runtime/.venv/bin/python scripts/train_go2.py --profile server --device cuda:0
```

服务器预设为 4096 个环境，应根据实际显存修改 `--num-envs` 和 batch。独立服务器尚未实测；此前 Linux/WSL 与原生 Windows 均已验证最小训练循环。配置和检查点迁移见 [PORTABILITY.md](PORTABILITY.md)。

## 目录与资料

| 路径 | 内容 |
| --- | --- |
| `go2-lab/` | 社区实现的可修改运行副本、机器人网格、基线权重和测试 |
| `scripts/`、`run-go2.ps1` | 本项目跨平台训练、查看与验证入口 |
| `configs/` | 本地、smoke、服务器训练预设 |
| `runtime/windows/` | Windows 依赖定义与 `uv.lock` |
| `runtime/` | Linux 依赖定义、锁文件、上游来源和本地改动说明 |
| `references/` | 原论文、来源记录、未修改的上游文本快照 |
| `docs/` | 多设备开发、部署路线和已有验证记录 |
| 根目录 `pyproject.toml`、`uv.lock` | 最初的轻量 MuJoCo 3.17 环境，独立于训练框架环境 |
| `outputs/` | 本地日志、录像、导出模型和训练检查点，不提交到 Git |

- [多设备开发](docs/DEVELOPMENT.md)：分支、同步、安装与检查点管理。
- [下载与资源清单](docs/DOWNLOADS.md)：未进 Git 的文件如何获取、下载来源和新设备安装命令。
- [任务目标](GO2_TASK.md)：场景范围、观测和验收指标。
- [当前策略与通行设计](docs/TERRAIN_DESIGN.md)：社区策略来源、控制与训练、现有奖励和新任务方案。
- [地图与奖励 v1](docs/MAPS_AND_REWARDS.md)：地形尺寸、训练课程、绊碰判定、奖励系数与验收设计。
- [复现计划](REPRODUCTION_PLAN.md)：方法范围、完成情况和后续工作。
- [真机部署路线](docs/DEPLOYMENT.md)：原装感知、机上推理和 SDK 适配。
- [验证记录](docs/VALIDATION.md)：已完成的检查及其范围。
- [资料与源码来源](references/README.md)、[第三方说明](THIRD_PARTY.md)。

操作系统相关位置统一标记 `OS-PORTABILITY`，便于定位修改：

```bash
git grep -n OS-PORTABILITY
```

## 当前方法与源码来源

训练中用 MuJoCo 采样，拟合可微世界模型，再通过模型内推演和 BPTT 优化 actor，同时训练 critic。部署时主要运行 actor；世界模型用于训练阶段优化。

基础实现来自 [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic)，固定提交为 `d9eee9b3f248e5300e636c433255db2c1c3e086a`，不是原论文官方发布代码。本地适配记录见 [runtime/local-changes.md](runtime/local-changes.md)。基线权重包含 actor，不包含恢复完整训练所需的世界模型和 critic。
