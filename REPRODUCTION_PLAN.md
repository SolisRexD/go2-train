# SuperMimic 复现计划

更新日期：2026-11-02。

## 已确认目标

运行分工：Windows 本机做小规模训练、调试和实时交互观察；配置确认后在服务器进行大规模训练。录像为可选功能，不是查看策略的必经步骤。平台适配位置统一标记 `OS-PORTABILITY`，详见 [迁移说明](PORTABILITY.md)。

用户已明确：将 SuperMimic 的方法用于 Unitree Go2 EDU 四足机器人，使用原装雷达/相机与本体传感器，不加装组件，实现稳定通过门槛、上下台阶与连续楼梯，并减少绊脚和磕碰。具体任务、初始地形范围和验收指标见 [Go2 任务定义](GO2_TASK.md)。

原论文：[SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480)。

原论文已保存为 [本地 PDF](references/papers/SuperMimic_2610.28480v1.pdf)。代码来源、归档版本和检查结论见 [资料索引](references/README.md)。

[官方项目页](https://supermimic.github.io/)描述的任务是 Unitree G1 人形机器人全身动作跟踪，核心流程为：

1. 在物理仿真中采集状态转移，存入回放缓冲区。
2. 用采集的数据训练可微世界模型。
3. 在世界模型中进行短时推演，通过时间反向传播（BPTT）更新策略，并训练 critic。
4. 继续在物理仿真中采样，交替更新世界模型和策略。
5. 在物理仿真中按固定协议评测策略。

梯度经过学习得到的世界模型。世界模型每轮更新，只在单次策略更新期间固定权重。

## 当前环境与完成情况

- 项目目录：`E:\supermimic`。
- Windows 11，NVIDIA GeForce RTX 5070，驱动 591.86，显存 12227 MiB（约 12 GB）。
- uv 已从 0.11.2 更新到 0.13.6。
- 通过 `uv sync --frozen --python 3.12.14` 恢复现有锁文件依赖。
- 本地虚拟环境：`.venv`，Python 3.12.14，MuJoCo 3.17.0。
- 新增 `runtime/windows/.venv`：原生 Windows CUDA 训练环境。127 个依赖一致，上游 25 个测试通过；16 环境/4 次迭代完成世界模型、actor 和 critic 更新，见 `outputs/training-check-win32.json`。
- 默认入口改为原生 Windows 交互窗口，单机器人使用 CPU MuJoCo 步进；小规模训练使用同一上游 GPU Trainer，服务器规模由单独配置控制。
- 已通过依赖一致性、1000 步落体接触仿真及 OpenGL 渲染检查；查看器窗口已成功打开。
- 已归档原论文及 Go2 社区实现的文本源码参考快照，并在 `go2-lab/` 恢复包含模型网格和三套 actor 权重的工作副本；初次恢复时 52 个文件均与固定提交的 Git blob 一致，后续本地改动见 `runtime/local-changes.md`。
- Go2 XML 和 16 个网格已通过 Windows MuJoCo 加载检查。上游 XML 的执行器由 mjlab 配置添加。
- 已验证 WSL Ubuntu-24.04 能启动并通过 nvidia-smi 识别 RTX 5070，驱动为 591.86。
- 独立训练运行环境位于 WSL `/home/solisrex/.venvs/supermimic-go2`，依赖定义在 `runtime/pyproject.toml`；GPU 运算、依赖检查和上游 25 个单元测试通过。
- 已完成上游策略的 10 秒单块台阶仿真并保存视频；平均速度 1.19 m/s，本次未触发跌倒，尚未测量绊碰。
- 已完成 16 个环境的 4 次训练迭代和检查点保存；世界模型更新 4 次，actor/critic 各更新 3 次，权重均有限。见 `outputs/training-check.json`。

Windows 与 Linux 训练环境均采用 mjlab 1.6.0 所需的 MuJoCo/MuJoCo Warp 3.11.0，以及 PyTorch 2.14.1+cu130；独立于最初的 Windows MuJoCo 3.17.0 环境。启动方法和兼容处理见 [运行说明](RUNNING.md)。

## 已确定的复现范围

2026-11-02，用户确认选择 **Go2 方法迁移**。原论文 G1 的任务和结果用于理解与核对算法；本项目以 Go2 的任务和指标验收。

- 保留核心方法：仿真采样、可微世界模型、多步预测训练、模型内推演、BPTT 策略优化、critic 与交替更新。
- 为 Go2 核对或重新定义机器人状态、观测、动作、控制器、奖励、终止条件和任务目标。
- 具体任务已确定为低速、稳定、低绊碰的门槛与楼梯通行；社区追逐、躲避仅用于验证运行链路和作为参考。
- 原论文 G1 动作数据集不自动成为 Go2 的数据要求；是否需要参考动作取决于选定任务。

2026-11-02 检查论文、官方项目页和 GitHub，未找到作者公开发布的训练源码。以下为社区参考实现：

- [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)：G1、mjlab / MuJoCo Warp；README 记录了论文对应实现、偏差与评测结果。其依赖固定在 MuJoCo 3.16 等版本，不能直接假定与当前环境一致。
- [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic)：Go2 追逐与躲避，提供策略权重；已按提交 `d9eee9b3f248e5300e636c433255db2c1c3e086a` 归档文本源码。作者说明训练配方尚未全部从头到尾复现，需计入验收范围。

## 分阶段推进与验收

1. **确定基线**：目标机器人、原装传感器限制和门槛/楼梯任务已确定；已固定参考提交，记录与论文不同的设置。
2. **验证 GPU 训练环境**：按代码要求配置独立环境，验证 PyTorch CUDA、MuJoCo Warp 和框架的最小运行。Windows 或 Linux 路线依据实际支持选择。
3. **验证模型和数据**：加载机器人，核对关节、控制周期、动作缩放、坐标系、参考数据与奖励定义；若使用已有策略，先验证推理与评测流程。
4. **跑通最小训练闭环**：从少量并行环境和小数据集开始，完成采样、世界模型训练、策略与 critic 更新、保存与恢复；检查有限数值、梯度和显存占用。
5. **完成小规模方法复现**：从简单 Go2 任务扩展到较复杂任务；记录世界模型多步误差、任务回报、成功率或跌倒率、耗时和峰值显存。
6. **扩展与方法验证**：固定评测口径、随机种子和运行配置后再扩大训练规模；评估未见初始状态、目标和地形等泛化表现，区分任务效果与算法改动的贡献。

RTX 5070 的约 12 GB 显存用于本地小规模验证，具体容量和吞吐需实测；大规模训练按用户要求迁到服务器，不以本机容量作为项目规模上限。

## 下一步

上游策略仿真与最小 GPU 训练闭环已验证。下一步实现 `GO2_TASK.md` 中的低速通行任务、足端绊碰评测和原装传感器观测适配；真机部署尚未开始。
