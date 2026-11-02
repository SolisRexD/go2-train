# 相对归档源码的本地改动

基于提交 `d9eee9b3f248e5300e636c433255db2c1c3e086a`。`upstream-source.json` 记录的是最初恢复时的 52 个文件校验结果，不是此后工作副本永远未修改的保证。

- `go2-lab/go2_supermimic/supermimic/train.py`：在 `TrainCfg` 中加入 `device`，环境从 `cfg.device` 读取设备；增加 `OS-PORTABILITY` 注释。
- 根目录 `scripts/`：新增跨平台训练/交互查看入口和版本兼容层；Windows PowerShell 启动器默认走本机 Python。
- `scripts/native_preview.py`：用 mjlab 场景构造、原始 Actor/目标生成/地形函数/电机限幅实现单机器人 CPU MuJoCo 预览；`scripts/check_preview.py` 对照实际 mjlab 观测与动作映射。预览不做训练随机化，不代替批量环境效果评测。
- 训练算法、奖励、机器人控制和策略观测仍复用社区实现。台阶查看只选择一块上游地形，不把它当作本项目专用通行任务。

对照原始训练文件：

```powershell
git diff --no-index references/code/go2-supermimic-source/go2_supermimic/supermimic/train.py go2-lab/go2_supermimic/supermimic/train.py
```

`git diff --no-index` 有差异时返回 1，这是正常的比较结果。
