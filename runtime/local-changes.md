# 相对归档源码的本地改动

基于提交 `d9eee9b3f248e5300e636c433255db2c1c3e086a`。`upstream-source.json` 记录的是最初恢复时的 52 个文件校验结果，不是此后工作副本永远未修改的保证。

- `go2-lab/go2_supermimic/supermimic/train.py`：在 `TrainCfg` 中加入 `device`，环境从 `cfg.device` 读取设备；增加 `OS-PORTABILITY` 注释。
- 根目录 `scripts/`：新增跨平台训练/交互查看入口和版本兼容层；Windows PowerShell 启动器默认走本机 Python。
- `scripts/native_preview.py`：用 mjlab 场景构造、原始 Actor/目标生成/地形函数/电机限幅实现单机器人 CPU MuJoCo 预览；`scripts/check_preview.py` 对照实际 mjlab 观测与动作映射。预览不做训练随机化，不代替批量环境效果评测。
- 原有三个 Chase 任务仍使用社区奖励。新增 `env/traverse_pilot.py` 注册独立 T01 门槛任务，真实采样与 `supermimic/imagine.py` 共用速度/侧面风险等奖励；`target/generator.py` 增加默认关闭的固定目标分支。原训练算法与735维输入布局保留，任务输入仍为仿真真值。
- 查看入口按检查点记录的任务选择地图；CPU 预览增加门槛接触起始计数、几何越过计数及20秒重置。试跑配置和范围见 `docs/THRESHOLD_PILOT.md`，新增测试覆盖梯度、平移不变性与固定目标。

对照原始训练文件：

```powershell
git diff --no-index references/code/go2-supermimic-source/go2_supermimic/supermimic/train.py go2-lab/go2_supermimic/supermimic/train.py
```

`git diff --no-index` 有差异时返回 1，这是正常的比较结果。

新增主任务 `env/sandbox.py`：坐标确定的二维地形函数、固定容量的碰撞地块池、CPU/GPU 原地更新，以及共享的导航和奖励。`supermimic/train.py` 在采样前同步所有机器人的活动地块；经验回放通过同一个全局地形函数访问已回收地块。沙盒的机身和大腿碰撞盒分成相邻小盒，保持原外表面、质量和惯量，以降低单个高度场碰撞对的接触数量；接触点的分布会变化。测试检查外边界和惯量，训练检测到高度场接触溢出时直接报错。没有保留对虚拟环境第三方库的诊断修改。

沙盒生成更新为 `noise-prefabs-v1`：`env/sandbox_world.py` 定义连续多尺度值噪声、独立建筑地块、选址规则、地基过渡和三种敞顶建筑预设。物理建筑用真实碰撞盒，观测/可微代理用全局高度采样；高度场支持负海拔。`TileCache` 同步建筑位置与朝向、恢复 GPU 局部重置后的 mocap 状态。检查点记录世界版本；旧 actor 可以迁移，新地图不能直接恢复旧世界模型/critic。Windows 启动器支持 `-Seed` 查看其他世界种子。

当前 `noise-prefabs-v2` 增加建筑密度：建筑地块间距为 7.2 m、位置偏移 ±0.35 m，候选密度为 95%（岩地 85%），选址高差上限 0.75 m。保持至少约 3 m 的墙体间距与互不重叠的地基；地形和建筑缓存容量独立，按几何边界推导每机器人 16 个建筑槽位。密度回归检查覆盖三个种子的 243 个活动窗口。
