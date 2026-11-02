# SuperMimic 论文与代码资料

检查日期：2026-11-02。项目目标：将 SuperMimic 方法用于 Unitree Go2。

## 原论文

**SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model**

Qiayuan Liao、Yiyang Shao、Junfeng Long、Kevin Zakka、Roberto Horowitz、Pieter Abbeel、Koushil Sreenath，UC Berkeley，CoRL 2026。

- [本地 PDF，arXiv v1，19 页](papers/SuperMimic_2610.28480v1.pdf)
- [本地提取文本](papers/SuperMimic_2610.28480v1.txt)，用于检索；公式和表格以 PDF 为准。
- [来源、下载时间与 SHA-256](papers/SuperMimic_2610.28480v1.source.json)
- [arXiv 论文页面](https://arxiv.org/abs/2610.28480)
- [官方项目页](https://supermimic.github.io/)

PDF 已校验下载长度、文件头尾，并用 PDF 解析器成功读取全部 19 页与首页标题。

## 官方训练源码检查

**截至本次检查，未找到论文作者公开发布的 SuperMimic 训练源码。** 这是公开渠道的检查结果，不能证明不存在未索引或尚未公开的仓库。

检查依据：

1. [官方项目页](https://supermimic.github.io/)提供论文、视频与浏览器演示，没有发现训练代码仓库链接。
2. [arXiv 页面](https://arxiv.org/abs/2610.28480)和下载论文的项目超链接均指向上述官方项目页，没有发现训练代码入口。
3. [GitHub 的 supermimic 账号公开仓库列表](https://api.github.com/users/supermimic/repos?per_page=100)返回空列表。
4. [GitHub 仓库检索](https://github.com/search?q=SuperMimic&type=repositories)发现多个社区实现；额外检索 `qiayuanl` 和 `kevinzakka` 账号下名称或描述匹配 SuperMimic 的公开仓库，也未发现结果。

官方浏览器演示可访问；演示页面的存在不等同于训练代码已经发布。

## Go2 社区参考代码

仓库：[Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic)。作者：Ziyue Zheng，Johns Hopkins University。

归档提交：[`d9eee9b3f248e5300e636c433255db2c1c3e086a`](https://github.com/Zhengtianjin/go2-supermimic/commit/d9eee9b3f248e5300e636c433255db2c1c3e086a)，提交日期 2026-10-26。

- [本地源码说明](code/go2-supermimic-source/README.md)
- [逐文件校验与排除清单](code/go2-supermimic-source.manifest.json)
- [上游 Git 树记录](code/go2-supermimic.tree.json)

此资料目录保存的是固定提交的文本源码参考快照：包含训练代码、配置、测试、Go2 XML、README 和许可证。下载内容逐一核对 Git blob SHA，并记录 SHA-256。快照不含模型网格、预训练权重和演示媒体，没有 `.git` 历史。之后已在项目根目录的 `go2-lab/` 补齐运行所需的模型网格和权重，启动方法见 [运行说明](../RUNNING.md)。

上游仓库提供：

- 基于 mjlab / MuJoCo Warp 的 Go2 平地、障碍物和地形追逐/躲避任务。
- 世界模型、回放缓冲区、模型内推演、策略与 critic 训练代码。
- `scripts/train.py` 和 `scripts/eval.py` 入口。
- `weights/flat.pt`、`weights/obstacles.pt`、`weights/terrain.pt` 三套 actor 权重；这些权重不包含恢复完整训练所需的世界模型和 critic。
- MIT 代码许可证；MuJoCo Menagerie 的 Go2 资源另附原始许可证，均保留在快照中。

已阅读源码确认的关键入口：

- `go2_supermimic/supermimic/world_model.py`：状态转移预测及多步自回归损失。
- `go2_supermimic/supermimic/buffer.py`：采样数据的回放缓冲区。
- `go2_supermimic/supermimic/imagine.py`：模型内推演，默认 horizon 为 32。
- `go2_supermimic/supermimic/train.py`：世界模型、actor 和 critic 的优化；策略更新时固定世界模型参数，但保留经模型传播的策略梯度。

上游默认配置为 4096 个环境、1000 步缓冲区和 8192 的推演 batch，本机首次验证应从较小配置开始，实际容量需测量。

需要纳入后续验证的限制：

- 这是社区独立实现，训练方法参考 SuperMimic；不属于原论文作者发布的代码。
- 上游只报告仿真，尚未在真实 Go2 上运行；目标感知来自仿真真值。
- 作者明确说明，发布策略经过分阶段训练及多次调整，部分配方尚未从头到尾复现；不能把现成权重效果当作从零训练已验证的结果。
- 地形训练还引用一个未随仓库提供的外部行走策略来采集世界模型数据。
- 此处的源码归档本身不代表策略性能验证；后续环境检查和实际运行结果以 [运行说明](../RUNNING.md) 及 `outputs/` 中的日志为准。

## 本项目如何使用

项目目标已确定为 Go2 EDU 使用原装传感器稳定通过门槛、上下台阶与楼梯，并减少绊脚和磕碰，见 [任务定义](../GO2_TASK.md)。Go2 社区仓库用于验证仿真和训练链路；追逐、躲避策略作为参考，最终任务需按本项目目标另行适配与训练。

当前工作流为 Windows 原生小规模训练与交互观察，确认后迁移服务器。`references/code/` 的原始快照不变；`go2-lab/` 的运行副本已加入可配置训练设备，外围启动适配见 [本地改动记录](../runtime/local-changes.md)。
