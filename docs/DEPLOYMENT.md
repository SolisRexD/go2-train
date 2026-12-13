# Go2 EDU：现场电脑接手与部署路线

**截至 2026-12-13，GitHub `main` 已包含仿真主版 `learned` 的代码、模型、网格、测试、视频与交接记录。** 现场电脑可以独立运行仿真，无需本机目录、训练服务器或原聊天。还没有可直接接管 Go2 EDU 的部署程序。`hardware_ready=false`、`deployment_allowed=false`。

[交接与给新会话的提示词](../HANDOFF.md) · [主版实验与限制](experiments/adaptive-20261213/README.md) · [现成 MP4](experiments/adaptive-20261213/go2-learned.mp4) · [部署验收门槛](SIM2REAL_GATES.md)

## 1. 到现场前，在另一台电脑上准备

这是私有仓库。用有权限的 GitHub 账号，在**现场电脑**安装 [Git 和 uv](DOWNLOADS.md)，首次同步依赖请联网。若现场网络不便，提前在这台电脑上完成下面的自检。不要复制另一台电脑的 `.venv`、SSH 私钥或登录令牌。仅看结果可直接打开上方 MP4。

```bash
git clone --branch main https://github.com/SolisRexD/supermimic-go2.git
cd supermimic-go2
```

已有仓库时，在仓库根目录先检查 `git status -sb`，确认在干净的 `main` 后用 `git pull --ff-only origin main`。以下任选一套命令，均在仓库根目录运行。使用平台锁文件，不要用根目录的轻量环境。仿真推理走 CPU；完整环境仍会下载较大的 PyTorch CUDA 包。以下命令给现场 PC，不是给狗上的嵌入式计算单元。

**Windows PowerShell**

```powershell
uv sync --project runtime/windows --frozen --python 3.12.14
$go2Py = '.\runtime\windows\.venv\Scripts\python.exe'
& $go2Py scripts/stair_delay_bench.py --repeats 1 --domains clean switch --seed 946801 --modes -2 --out outputs/stairs/field.json
& $go2Py scripts/stair_delay_demo.py --out outputs/stairs/delay.mp4
```

**Linux x86-64**

```bash
uv sync --project runtime --frozen --python 3.12.14
runtime/.venv/bin/python scripts/stair_delay_bench.py --repeats 1 --domains clean switch --seed 946801 --modes -2 --out outputs/stairs/field.json
# 可选：有图形环境时生成视频；无显示服务时可只做上面的自检。
runtime/.venv/bin/python scripts/stair_delay_demo.py --out outputs/stairs/delay.mp4
```

自检的 `-2` 是学习版，`clean` 和 `switch` 各跑 8 趟，报告在 `outputs/stairs/field.json`。本次 Windows 从 Git 归档提取模型和代码，用已有依赖跑出理想组 8/8、切换压力组 7/8。演示仅切换延迟，生成 `outputs/stairs/delay.mp4`，左侧无补偿、右侧学习补偿。小样本用于确认链路，数值可有波动，不能代替整套验收。`run-go2.ps1` 默认进入旧沙盒。

## 2. 接手时认准这一套模型

推理基线提交 `fd7c38b`。路径均相对于 `go2-lab/weights/`，见[权重清单与 SHA-256](../go2-lab/weights/stair-delay-wide.contract.json)。

| 文件 | 用途 |
|---|---|
| `stairs.ts` | 冻结步态，外部输入输出是 SDK 关节顺序，输出绝对目标角（rad） |
| `stair-preview.json` | 局部棱边预瞄抬脚和直行航向修正 |
| `stair-timing.pt` | 根据最近 12 拍执行回执估计提前量 |
| `stair-delay-wide.pt` | 预测关节动作变化，主版增益为 1 |

`stair-strength.json` 是可选实验，`stair-delay.pt` 是旧版对照。`stairs.ts` 单独加载不含预瞄和延迟补偿。主版的组装与关节换序见 [stair_delay_bench.py](../scripts/stair_delay_bench.py)，模型和队列见 [stair_delay.py](../scripts/stair_delay.py)。旧 `go2_shadow_replay.py` 只支持单个 actor 和对应格式的日志，不能验证整套 `learned`。训练用外部先验、优化器状态、虚拟环境与本机 `outputs/` 均不是上述自检的依赖。

## 3. 拿到这台 Go2 EDU 后先确认什么

保留原厂运动服务。先确认设备型号、机载计算单元、固件、可用接口和已有日志。**本仓库没有当前策略的实机只读采集器、完整实机回放适配器或电机发布入口。** 下一步按以下项目核实现场能提供的数据，再做只读适配和离线对齐：

- **本体和指令**：原始时间戳及电脑接收时刻、姿态四元数约定、机身角速度、12 关节名称与位置/速度、遥控速度 `(vx, vy, ωz)` 的单位与坐标系。保存原始频率，另做 50 Hz 同步副本。
- **执行反馈**：确认能否知道上一拍真正生效的目标、包序号和执行时刻。状态包序号、发送时刻和测得的关节角都不等于执行回执。不可得时标记缺失，不能直接套用仿真的时序网络。
- **地形**：确认原装传感器数据、时间戳、外参和脚边盲区；当前仿真直接给足端位置和附近棱边几何，尚无实测等价输入。仅有 LowState 无法复现完整策略。

现场记录先放本地 `outputs/field/`（Git 忽略），后续在交接文件里写清设备、可用字段、采样率和缺口。不要把凭证或原始私有记录写进仓库。当前仍有高延迟下楼与门槛失败，未通过部署门槛。

## 后续设计参考（未实现的真机链路）

下图和接口笔记是路线规划，不代表已在这台 EDU 上验证。早期速度地形实验的 `actor.ts`、`actor-contract.json` 及 [v1 设计](VELOCITY_TERRAIN_V1.md) 属于另一条实验线。

```mermaid
flowchart LR
    A[原装雷达] --> B[局部地形估计]
    B --> D[观测与历史帧]
    C[IMU和关节状态] --> D
    R[遥控器] --> V[死区、缩放与指令变化率处理]
    V --> U[前进、侧移、转向速度指令]
    U --> E
    D --> E[Actor策略]
    E --> F[控制适配器]
    F --> G[SDK2与12个关节]
    G --> C
```

### 原始路线

1. 将社区追逐任务改为遥控速度指令、行走/跑步稳定性及门槛、楼梯、缝隙和凹陷通行，同时修改仿真与世界模型内推演的奖励和评测。训练不要求一个可移动的追逐目标。
2. 用原装雷达点云生成局部地形估计，处理近距离盲区、遮挡、坐标变换、同步、噪声和延迟。策略训练时加入对应误差模型。
3. 导出 actor 与归一化参数，并保存关节名称、默认姿势、动作缩放、控制增益、观测布局和历史帧定义。
4. 实现 SDK2 状态接收、策略推理、关节映射、命令发送、控制权切换、限幅与超时处理。
5. 从只读数据和不发送动作的推理检查开始，逐步验证受保护条件下的站立、平地低速、低门槛，再扩大台阶范围；保留遥控器急停和运行记录。

### 历史接口笔记（按现场固件复核）

- 主版策略周期为 20 ms，即 50 Hz。步态接口返回 12 个关节的绝对目标角（rad）；预测器只计算叠加的修正量。
- 官方 Go2 SDK2 低层示例以 2 ms 周期发布 `rt/lowcmd`，订阅 `rt/lowstate`，并处理运动服务控制权及 CRC。命令发布周期不等于策略推理周期；最终参数要与实机固件和训练设置核对。
- 预测器内部关节组顺序为 **FL、FR、RL、RR**；`stairs.ts` 外部接口与 SDK 关节组顺序为 **FR、FL、RR、RL**。必须按名称建立双向映射。
- 官方 ROS2 文档提供原装雷达 `utlidar/cloud` 点云接口。现有仿真高度扫描是地形真值，部署前必须替换为真实可获得的感知结果。
- 官方 `SportClient.Move(vx, vy, vyaw)` 是速度指令接口；它驱动官方运动服务，不是用来发送本项目 Actor 的 12 个关节动作。遥控器输入可以映射成相同含义的速度指令，再由本项目策略生成低层动作。
- 官方低层示例通过 `MotionSwitcherClient` 释放已有运动模式。接管关节控制后，需要单独验证遥控输入、停止机制和原厂避障能否接入新控制链；不能假定这些能力自动保留。

## 原机资源待确认

用户要求不加装组件，因此策略、地形估计与控制闭环应由原机已有且开放的计算资源承担。需要确认这台 EDU 的原装计算单元型号、可用算力、SSH/部署权限、固件与 SDK 版本，以及传感器频率和标定。EDU 型号本身不能确定具体计算配置。

机上必须实际测量推理、地形处理、通信的延迟和抖动。本机 CPU 能实时推理不等于机上部署已经验证。

## 官方资料

2026-11-02 核对：

- [SDK2 Go2 低层控制示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/low_level/go2_stand_example.py)
- [SDK2 Go2 电机索引](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/low_level/unitree_legged_const.py)
- [Unitree ROS2](https://github.com/unitreerobotics/unitree_ros2)

项目目标、场景范围与验收指标见 [GO2_TASK.md](../GO2_TASK.md)。
