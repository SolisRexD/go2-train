# SuperMimic for Go2 EDU

**在放 Go2 EDU 的另一台电脑上接手：** [现场电脑接手步骤](docs/DEPLOYMENT.md) · [项目上下文与下一步](HANDOFF.md)。当前 `learned` 是离线仿真版，权重已入库；现场先核实只读数据条件。

**2026-12-13：学习延迟补偿。** [看 17 cm 上楼的延迟切换视频](docs/experiments/adaptive-20261213/go2-learned.mp4) · [数据与复现](docs/experiments/adaptive-20261213/README.md) · [权重](go2-lab/weights/stair-delay-wide.contract.json)。独立 CPU 四级楼梯测试（含扰动），未补偿 300/768、原规则 689/768、学习版 720/768。学习版仍有 26 次跌倒，限仿真。用下面的命令生成对照视频：

```powershell
.\runtime\windows\.venv\Scripts\python.exe scripts\stair_delay_demo.py --out outputs\stairs\delay.mp4
```

**2026-12-13：Go2 在仿真里会提前抬脚上楼了。** [看纯本体与预瞄同步慢放](docs/experiments/preview-20261213/go2-preview.mp4) · [训练、消融与局限](docs/experiments/preview-20261213/README.md) · [交接](HANDOFF.md)。四级楼梯测试，Warp 1,536/1,536，CPU 192/192，均零跌倒。CPU 上楼足端碰立面的时间占比由 4.18% 降到 0.85%。使用理想局部地形；高阶速度误差仍超标，限仿真。

已安装 Windows 环境后，在仓库根目录运行。默认每级高 17 cm、踏面 32 cm。第一条回放上、下楼，第二条输出同步比较视频。去掉 `--preview` 可单独看[上一版纯本体策略](docs/experiments/stairs-20261213/README.md)。

```powershell
.\runtime\windows\.venv\Scripts\python.exe scripts\stair_demo.py --preview --view
.\runtime\windows\.venv\Scripts\python.exe scripts\stair_demo.py --compare --out outputs\stairs\compare.mp4
```

工程同时保留 [SuperMimic 速度策略](docs/BLIND_RESIDUAL_STUDY.md)、[二维程序化沙盒](docs/SANDBOX.md) 和 [4 cm 门槛试跑](docs/THRESHOLD_PILOT.md)。下方 `run-go2.ps1` 默认打开旧沙盒，楼梯演示用上面的独立命令。Windows 用于观察与短跑，Linux 服务器用于训练。[下载与资源清单](docs/DOWNLOADS.md)。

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

服务器预设为 4096 个环境，应根据实际显存修改 `--num-envs` 和 batch。此前 Linux/WSL 与原生 Windows 均已验证最小训练循环。配置和检查点迁移见 [PORTABILITY.md](PORTABILITY.md)。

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
