# 跨设备交接 / 项目记忆

**新电脑从这里开始。** [安装、离线自检与现场记录](docs/DEPLOYMENT.md) · [当前实验](docs/experiments/adaptive-20261213/README.md) · [工程状态](.agent-workbench/STATE.md) · [设计决策](.agent-workbench/DECISIONS.md) · [代码索引](.agent-workbench/PROJECT_MAP.md)。以下第一节是当前状态，其余按时间回溯；历史停止指令、服务器绝对路径和旧检查点不是新电脑的前置条件。

可直接发给另一台电脑上的 Codex：

> 先读 HANDOFF.md 顶部、docs/DEPLOYMENT.md 和 docs/experiments/adaptive-20261213/README.md。我们在做 Go2 EDU 遥控速度下的主动抬脚和学习延迟补偿，当前主版 learned，仿真基线提交 fd7c38b。先检查本机环境并跑离线自检，再确认现场已有的只读日志、真实地形和延迟反馈是否能对应策略输入，列出缺口。没有确认的数据不能用模拟器真值代替。保留原厂运动服务，不接管机器狗，不发布电机指令。

## 2026-12-13：学习选时与关节补偿（当前仿真版）

[完整结果与复现](docs/experiments/adaptive-20261213/README.md) · [切换演示](docs/experiments/adaptive-20261213/go2-learned.mp4) · [上一轮手写选时](docs/experiments/delay-20261213/README.md)。运行 `.\runtime\windows\.venv\Scripts\python.exe scripts\stair_delay_demo.py`。主版 `learned` = `stairs.ts` + `stair-preview.json` + `stair-timing.pt` + `stair-delay-wide.pt`。学习幅度 `strength` 仅作对照。服务器 `/root/supermimic/delay-20261213/` 单卡 4 作业已结束。

独立 CPU 楼梯 720/768、26 跌倒，混合地形 586/630、25 跌倒。继续处理高延迟下楼、门槛和速度跟踪。真实地形与实际执行序号反馈都尚未确认；保持 `deployment_allowed=false`。下一步先采集只读状态与时间戳，离线比较动作、输入坐标系、执行时序和地形估计。

## 2026-12-13：上一版，主动抬腿

[验收报告](docs/experiments/preview-20261213/README.md) · [同步慢放](docs/experiments/preview-20261213/go2-preview.mp4)。Windows 执行 `.\runtime\windows\.venv\Scripts\python.exe scripts\stair_demo.py --preview --view`。仓库内 `stairs.ts` 和 `stair-preview.json` 配合使用。`--compare` 输出纯本体和预瞄同步慢放。

- 独立训练目录 `/root/supermimic/preview-20261213/`，单卡 4 串行，两阶段 4,288 万控制步。训练与测试已结束。冻结上一版，新增 32 个地形系数和直行相对航向反馈，使用模拟器局部几何。原始操作员指令不变，未接入实机。
- 最终留出四级楼梯，Warp 1,536/1,536，CPU 192/192，零跌倒；CPU 首级两前脚均有净空从 3/96 提高至 76/96。普通域 CPU 56/56。15、17 cm 楼梯与缝隙速度误差仍高，缝隙侧接触增加。下一步优先降低高阶速度误差和横滚俯仰，验证不规则楼梯、窄缝、真实可见地形估计及后腿地图记忆。保持 `deployment_allowed=false`。

## 2026-12-13：上一版纯本体策略

[训练与复现报告](docs/experiments/stairs-20261213/README.md) · [仿真视频](docs/experiments/stairs-20261213/go2-stairs.mp4)。Windows 执行 `.\runtime\windows\.venv\Scripts\python.exe scripts\stair_demo.py --view`，已包含推理模型。旧的停止指令与待做列表属于历史记录。

- 本次只在服务器单张空闲卡串行训练，两阶段 4,096 万个控制步，全部已结束。服务器工作目录 `/root/supermimic/stairs-20261213/`。原 SuperMimic H6 对照保留，当前默认楼梯策略是冻结社区 MoE-CTS + 物理闭环搜索的 24 系数修正，选第一阶段参数和第二阶段的调节规则。
- 纯本体感知，Warp 757/768（17 cm 上楼 91/96），CPU 192/192；均为四级。原图 Warp 165/168、普通 CPU 53/56，未通过完整门槛。后续优先解决上楼偏航出界、碰脚与窄缝卡脚，避免混合续训损害平地和高阶表现。未连接实机，不进入迁移阶段。

## 以下为历史实验

## 2026-12-11 训练结果

这轮没有连接机器狗。服务器训练队列严格串行，选中的 H6 阶段 2 模型相对冻结社区 MoE-CTS 底座，在 192 个独立试验中从 44 次跌倒降到 43 次，障碍完整通过从 63/112 增到 65/112；这属于小幅改善，尚未达到实机部署标准。观测/动作延迟因素明显更关键，去掉两种延迟的压力组 48 例为 0 次跌倒、25 次通过，而原始压力组为 25 次跌倒、0 次通过。

导出的 actor 仅用于离线回放，`hardware_ready=false`。原生回放 300 帧目标一致性误差为 0，CPU p95 推理 0.467 ms；没有 DDS 发布程序、实机控制权接管或安全验证。完整结果见 [训练结果](docs/experiments/terrain-study-20261211.md)。

## 用户目标与约束

- 用户拥有 Unitree Go2 EDU，最终要把社区 Go2 SuperMimic 补完整并部署到自己的机器狗。
- 保留 SuperMimic：仿真采样 → 学习可微世界模型 → imagined rollout/BPTT 优化 actor → TD(lambda) critic。不能悄悄换成 PPO。
- 不加装传感器或计算模块；允许原装雷达、相机。原机具体算力、固件和低层控制接口仍待实机核实。
- 实机体验问题：跑步颤抖不稳，门槛/台阶绊脚、依赖刮擦顶推，连续上下楼梯表现差。目标是遥控运动稳定性和多尺寸地形通行，不是自主寻路。
- 指令应直接为机器人水平朝向坐标系 `(vx, vy, ωz)`，不再追逐会穿墙的目标球。随机指令保持数秒并限制变化率。
- 允许独立并行训练场，不必先构造合理街区。地形应覆盖坡面、门槛、单级台阶、连续楼梯、缝隙和凹陷。尺寸扩大到旧区间之外，但不能把候选上限说成已验证的 Go2 理论能力。
- Windows 笔记本只做短跑和验证；有价值的长训练去服务器。不要求迁移训练检查点。
- 用户已授权自主设计、研究和本地短跑；最新指示是先停止并同步，不应继续训练或扩大开发。

## 连续动作能力：GRU actor 已实现（2026-12-09）

用户原话：

> 我们的网络要有能处理连续动作的能力，因为上下台阶等复杂地形，要求能做到一定的连续性，因为必然要经历一个先抬起腿和失衡的经历

已完成第一步：`VelocityActorGRU`（`supermimic/velocity.py`）——每帧编码（本体 45→64，地形 630→128→64 共享）→ 帧嵌入 → GRU(128) → head → 12 维 tanh，actor 455,884 参数（比 v1 MLP 更小，记忆交给 GRU）。`TrainCfg.actor_gru_hidden` / `actor_history` 控制；`build_velocity_actor` 工厂按 `gru_hidden` 分派；检查点记录架构串 `velocity-terrain-gru-v2`。本地配置 `configs/train-velocity-gru-local.json`（history 50 帧 = 1 秒，horizon 16）。

本地短跑（100 迭代，`outputs/training/2026-12-09_00-34-22_velocity-gru-local/`）：管路全部跑通，wm_loss 13.99→8.77，0/16 跌倒，速度跟踪 RMSE 0.40416→0.40415 无改善（与 v1 相同，机器狗仍保持站姿；100 迭代是管路诊断不是能力证明）。新增 `wm_multistep` 诊断显示世界模型多步误差近线性增长（1 步 1.99 → 16 步 16.38 归一化单位），100 迭代时 horizon 16 已超出世界模型可信范围——长训练中应盯这条曲线决定 horizon。测试 49 项全通过（含 GRU 记忆梯度/导出/重载）。详见 `docs/VELOCITY_GRU_RESULT.md`。

仍缺（下一端工作）：

1. 奖励余量：给合理倾斜、垂向抬升留空间，继续约束碰撞、过度晃动、跌倒和关节限制。
2. 服务器长训练验证 GRU 是否改善速度跟踪与地形通行；本地短跑不能下结论。
3. 完整验证抬腿→越过立面→落脚→恢复，及上楼/下楼、停止和转向。零跌倒或身体不动都不能代替通行能力。
4. 世界模型多步可靠性：horizon 课程应从 8 起步，随 `wm_multistep` 误差下降再延长。

## 当前已实现

新增任务 `Go2-Velocity-Terrain-v1`，保持旧 chase/sandbox 任务作为对照。

- 网络：共享地形编码器 + MLP。每帧 45 维本体/动作/速度指令、630 维地形，共 5 帧，输入 3375 维；actor **534,348 参数**。仍无循环状态或时间卷积。
- 对照旧 terrain actor：735→512→256→128→12，**542,604 参数**，5 帧/80 ms。网络大小本身尚未被证明是性能瓶颈。
- 世界模型 **2,920,521 参数**，critic **526,849 参数**，只用于训练。
- 8 类固定种子地形、3 个难度行；几何与观测共用剖面。凹槽是真实低处支撑面，不被无限地面填平。仍是横贯地块的剖面训练场，不是自然开放世界。
- 地形扫描每 6 cm 一格，格内 2 cm 子采样，保留最低/最高表面。当前仍是理想仿真感知，没有真实点云适配/置信度/遮挡处理。
- 地形身份写入检查点，训练中不重生成，避免回放样本对应错误地图。
- 指令与奖励在仿真/推演中共享实现；指令状态可重放。新任务使用固定 z 基准，避免跨凹槽时状态高度跳变。
- 修复新任务中 mjlab 1.6 奖励运动学滞后一个物理子步的问题：跌倒检查前 forward，使奖励与模型目标同步。
- 可选 MoE-CTS 只驱动部分环境采集世界模型数据；新 actor 从头训练，没有行为克隆或 PPO 替代。
- 检查点和独立 `actor.ts` 导出已验证，但权重仍是训练初期，不能真机部署。

## 本地结果与证据

见 [训练设计](docs/VELOCITY_TERRAIN_V1.md)、[验证结果](docs/VELOCITY_LOCAL_RESULT.md)、[简化机器可读结果](docs/experiments/velocity-local-20261104.json)。

- 最终短跑：16 环境、100 迭代，13,056 次转换，训练循环约 100.52 秒。
- actor/WM/critic 更新分别 70/200/280 次；无非有限梯度跳过。
- 固定指令 16 环境各最多 6 秒，水平速度 RMSE **0.404179→0.404336 m/s**，没有有效改善；主要保持站姿。
- 前后均 0/16 跌倒不代表学会跨障碍。没有获得楼梯/门槛/缝隙通过率或未知地形泛化成绩。
- 既有 41 项测试和新增 7 项测试通过；奖励/指令一致性误差为 0；观测重建约 5.59e-8；模型重载约 4.07e-7；导出误差 0。
- 最终产物原本地路径：`outputs/training/2026-11-04_02-21-28_velocity-v1-local/`。outputs、模型、venv 不上传；结果摘要已进入版本管理。

## 代码入口与已知缺口

| 文件 | 用途 |
| --- | --- |
| `go2-lab/go2_supermimic/env/velocity.py` | 速度调度、共享奖励、环境配置 |
| `go2-lab/go2_supermimic/env/velocity_terrain.py` | 固定剖面地形、碰撞和扫描 |
| `go2-lab/go2_supermimic/supermimic/velocity.py` | actor 与速度任务 imagination |
| `go2-lab/go2_supermimic/supermimic/train.py` | 三阶段训练、回放、加载与导出元信息 |
| `go2-lab/go2_supermimic/supermimic/state.py` | 状态/观测/历史重建；目前统一历史长度 |
| `scripts/velocity_trial.py` | 短跑、固定指令前后对照、独立 actor 导出 |
| `scripts/evaluate_baselines.py` | 旧策略固定案例诊断 |
| `configs/train-velocity-local.json` | 当前本地 8 步推演配置 |
| `configs/train-velocity-server.json` | 服务器起始草案，未做服务器资源或性能认证 |
| `go2-lab/tests/test_velocity.py` | 速度/地形/梯度/历史等契约测试 |

主要缺口：世界模型直接预测肢体位置，尚未约束关节 FK 一致性；没有充分运动/接触数据和按地形类别的多步误差验证；采样驱动器当前只分配给最后若干环境，短跑下地形类别覆盖不均；没有完整实机感知或低层执行器适配。扩大训练前先解决数据与模型可靠性，不要仅加网络宽度。

## 在另一端继续

仓库：`git@github.com:SolisRexD/supermimic-go2.git`，分支 `main`。当前 Windows 路径 `E:\Study\supermimic`；Python 使用 `runtime/windows/.venv/Scripts/python.exe`，不要误用根目录轻量 `.venv`。Linux 用项目迁移/安装文档恢复依赖。

```powershell
runtime/windows/.venv/Scripts/python.exe -m pytest go2-lab/tests -q
runtime/windows/.venv/Scripts/python.exe scripts/velocity_trial.py --iterations 100 --seconds 6
```

可选驱动器已在本机下载到 `outputs/external-policies/moe-cts/policy.pt`，另一端需按下载记录恢复；没有这个文件时先运行无 driver 的本地配置。

参考依据：原论文 `references/papers/SuperMimic_2610.28480v1.txt`；社区 `Zhengtianjin/go2-supermimic` 的 `d9eee9b3f248e5300e636c433255db2c1c3e086a`；官方公开 RL Lab Go2 actor 配置不是原厂控制器权重。详细来源在设计文档中。不能假设低层策略接管后原厂避障继续工作。

下一端应从“连续动作能力”要求继续，并保留本次已验证基线。当前所有修改均是同一项任务的进展，不要把旧地图/追球任务当成最新用户目标。
