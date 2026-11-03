# T01 本地训练试跑

任务名：`Go2-Traverse-Threshold-Pilot`。这是地图/奖励设计的最小接入测试，尚未实现完整 traverse-v1。

地图长 4.5 m、宽 1.5 m。出生点 x=0.5 m；门槛从 x=1.8 m 开始，高 4 cm、厚 8 cm；固定目标 x=3.9 m。指令沿地图 +x 方向以 0.2 m/s 前进。每回合最长 20 s，倾斜超过 70° 时重置。

仍使用社区 terrain actor 的 735 维输入，原目标槽位放固定目标，无逃跑目标或投掷物。高度扫描和目标坐标来自仿真真值。短训练从 `terrain.pt` 初始化 actor，世界模型和 critic 从头拟合，不等于恢复原训练。

## 本轮奖励范围

`go2_supermimic/env/traverse_pilot.py::reward_density` 由真实环境和模型想象共同调用。所有项都是每秒奖励密度，统一乘控制周期 dt：

| 项 | 加权定义 |
|---|---|
| 速度 | 2 × [exp(−((vx−0.2)²+vy²)/0.2²) − exp(−1)] |
| 朝向 | −0.4 × (1−cos(yaw)) |
| 足端侧面风险 | −3 × 四足平均的立面邻近、低净空、通道内软核乘积 |
| 偏离通道中心 | −2 × 横向偏移² |
| 倾斜 | −0.3 × 水平重力分量平方和 |
| 横滚/俯仰角速度 | −0.1 × 平方和 |
| 动作变化 | −0.05 × 动作差均方 |
| 机身过低 | −10 × max(0,0.18−局部机身高度) |

跌倒沿用基线 −600 × dt 的终止惩罚；想象中用倾角的软终止概率。没有追球/碰球奖励。静止时速度项为零。足端风险是可微几何代理，不能解释为真实接触次数。

尚未接入完整设计中的成功事件、终点停车、逐段进度、腿身碰撞、冲量、滑移、摆腿相位和困难度课程。暂不训练楼梯。模型热身很短，策略可能抖动、跌倒或变差；本轮只检查闭环可运行。

## 重跑与查看

Windows PowerShell：

```powershell
.\run-go2.ps1 -Mode train -Config configs/train-threshold-pilot.json -ActorCheckpoint go2-lab/weights/terrain.pt
.\run-go2.ps1 -Checkpoint outputs/training/<本次目录>/model_128.pt
```

检查点记录任务名，查看器会自动选择门槛地图。空格暂停，Enter 重置，右箭头单步，减号/加号调整速度，鼠标调整镜头。

跨平台入口：

```text
python scripts/train_go2.py --profile smoke --config configs/train-threshold-pilot.json --actor-checkpoint go2-lab/weights/terrain.pt
python scripts/play_go2.py --checkpoint <checkpoint> --headless --seconds 20
python scripts/play_go2.py --checkpoint <checkpoint>
```

`smoke` 会额外验证三个优化器确实更新且模型参数有限。配置使用 16 环境、128 迭代，前 64 迭代仅拟合世界模型。Windows 使用 eager PyTorch；平台边界可搜索 `OS-PORTABILITY`。

## 观察指标的含义

CPU 查看器状态在 `outputs/native-viewer-status.json`，离线检查在 `outputs/native-cpu-threshold-check.json`，记录任务与检查点。CPU 预览使用标称动力学，没有训练时的域随机化。

- `geometric_crossings`：四只足端越过门槛后缘且位于通道内的次数，仅几何越过，不能当作无碰撞成功率。
- `foot_side_contact_onsets`：足部与门槛接触力超过 1 N、法向接近水平的接触起始数；每个机器人几何体按物理步去重，正常顶面支撑不计入。
- `other_threshold_contact_onsets`：非足部与门槛接触超过 1 N 的起始数。
- `falls`：倾斜超过 70° 的次数。

这些计数不是完整接触冲量或经过间隔合并的碰撞事件统计。短时、单种子结果不能证明泛化能力或真机可用。

## 2026-11-03 本次结果

- 运行目录：`outputs/training/2026-11-03_19-41-13_threshold-pilot/`，最终检查点 `model_128.pt`。
- 训练主循环约 1.1 分钟；优化器更新：世界模型 128、actor 64、critic 256。全部模型参数有限。
- 排除观测归一化器后，actor 的 8 个参数张量均有变化，相对初始权重的 L2 差为 0.31067。
- 28 项测试通过，包括新奖励梯度、侧面风险和固定目标检查。
- 固定种子 0、标称 CPU 动力学、20 秒检查：1000 控制步，几何越过 1 次，跌倒 0 次，足端侧面接触起始 0 次，其他门槛接触起始 0 次（计数阈值 1 N）。最大前进距离 3.232 m；20 秒末自动重置，`episodes_started=2` 包含刚开始且尚未执行的新回合。
- 实时窗口已加载最终检查点，运行约 0.98 倍实时速度，首次通行观察同样没有计数到磕碰或跌倒。

这不证明短训练提升了原策略：本次没有做同条件训练前后能力对照，actor 初始化已带有社区地形运动能力。世界模型损失也并非单调下降，首个记录 7.541、最终 3.577；尚未收敛。
