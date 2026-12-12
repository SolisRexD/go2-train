# Go2 EDU 纯本体感知上下楼梯 · 2026-12-13

[16 秒实跑视频](go2-stairs.mp4) · [策略](../../../go2-lab/weights/stairs.ts) · [输入输出与指纹](../../../go2-lab/weights/stairs.contract.json) · [统计](results.json) · [逐回合数据与训练地图分项](trials.json.gz)

**仿真中能连续上下四级，尚不满足整套迁移门槛。** 默认演示每级高 17 cm、深 32 cm，总高差 68 cm，前进指令 0.62 m/s。上下楼为独立启动的两趟。视频由真实闭环轨迹渲染，显示镜头不参与控制。没有连接实机或跑新一轮延迟压力测试。

## 本地运行

在仓库根目录，使用已安装的 Windows 环境。首次安装见[根目录说明](../../../README.md)。仓库内含 CPU 推理策略，不需要训练检查点、外部底座下载或 CUDA 计算。

```powershell
.\runtime\windows\.venv\Scripts\python.exe scripts\stair_demo.py --view
.\runtime\windows\.venv\Scripts\python.exe scripts\stair_demo.py --height 15 --tread 28 --speed 0.55 --direction up --out outputs\stairs\up.mp4
.\runtime\windows\.venv\Scripts\python.exe scripts\stair_bench.py go2-lab\weights\stairs.ts --seed 92001 --repeats 24 --out outputs\stairs\local.json
```

`--view` 在 MuJoCo 窗口回放本次仿真的关节姿态。去掉它输出 MP4，默认路径 `outputs/stairs/demo.mp4`。高度和踏面单位为 cm，速度为 m/s。视频和窗口都用同一份物理仿真；回放时拖动不会改变已算出的动作。

## 成绩与失败

MuJoCo Warp 专项测试用训练相同的 Go2 电机和接触模型，固定物理参数、零人为延迟和观测噪声。种子 390771，踏面 28/32/36 cm，各 32 趟；起步距离 0.83–1.37 m，接近速度从 0.53–0.75 m/s 均匀抽取，随机起步条件在底座与候选之间配对。8 秒内四足超过第四级完整踏面末端 5 cm、机身超过 25 cm，保持 0.4 秒，并且整趟不倾倒（倾角 >55°）、不出界。通过只代表完成，不意味着全程无碰撞。

| 每级高 | 底座上楼 | 选中版上楼 | 底座下楼 | 选中版下楼 |
|---|---:|---:|---:|---:|
| 8 cm | 96/96 | 96/96 | 96/96 | 96/96 |
| 12 cm | 92/96 | 96/96 | 96/96 | 96/96 |
| 15 cm | 79/96 | 90/96 | 96/96 | 96/96 |
| 17 cm | 60/96 | 91/96 | 96/96 | 96/96 |
| 合计 | 327/384 | 373/384 | 384/384 | 384/384 |

- 两者都是零跌倒。选中版 757/768（98.57%），11 次失败都是越出测试走廊。17 cm 上楼中，指令 >0.45 而实际前进 <0.15 m/s 的帧占比从 13.95% 降至 1.80%；非足部触地从 8.69% 降至 2.03%。该高度上楼平均速度 RMSE 仍为 0.218 m/s，超过 0.15 的目标。17 cm 下楼平均峰值倾角从 17.6° 增至 19.2°，下楼也还可改进。
- CPU 原生 MuJoCo 另用有限力矩 PD、固定摩擦、起步偏航 ±0.12 rad 和 0.55/0.70 m/s 两种速度。测试集 seed 92001，底座 185/192，选中版 192/192。上楼非足部触地帧从 3.09% 降至 1.58%，足端碰立面帧从 4.13% 到 4.26%，**没有消除碰脚**。这是 50 Hz 采样的接触比例，不是冲量。两套仿真共享 MuJoCo 和机器人几何，不能合并作独立实机证据。
- 原 v2 训练地图（seed 211，难度 .55）三排楼梯实际只有 1.12、3.62、6.33 cm。修正后的严格评测用真实出口，剔除重置帧，关闭默认电机延迟和编码器偏差，加入停走、转向、侧移、后退和跑步。选中版 165/168 个障碍回合通过，192 回合零跌倒；1 个门槛和 2 个混合地形失败。整体平移 RMSE 0.071 m/s，停稳平均 0.041 m/s，重新起步最低 1 秒均速 0.615 m/s。
- 普通域 CPU 另取 seed 84971，沿用上轮 96 个试验，选中版 53/56 个障碍通过，0 次跌倒。三次失败均在深 20 cm 的窄缝，只有 5/8，底座为 6/8。普通域与专项结果分开，`deployment_allowed=false`。

## 训练与消融

上轮 SuperMimic H6 的 20,044 参数残差头在初筛（seed 61300）中 17 cm 上楼只有 8/12，零残差底座为 11/12；原训练图也只有 154/168，底座 164/168。本轮保留该管线作对照，**新增完整物理轨迹上的无梯度策略搜索**。这两轮没有更新世界模型，没有用 PPO、动作标注或宇树出厂权重。

底座为冻结的社区 [wty-yy/go2_rl_gym_data MoE-CTS](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/d1f19f0a486e171c327d8c3da2d31dba294e6586)，由[下载脚本](../../../scripts/download_velocity_driver.py)固定版本和 SHA-256。策略每 20 ms 使用 11 帧输入构建最近 10 帧的有效历史：角速度、重力方向、关节角、关节速度、上次发出的关节目标及 `(vx,vy,ωz)`。不使用相机、雷达、基座平移速度、地图、足力或障碍距离。新修正层左右共享，前后腿分开，根据摆动、屈曲、俯仰和跟踪滞后调整大小腿，合计 24 个系数。其余控制仍由约 159 万参数的底座完成。真实位置、接触力、偏航等仅用于仿真评分。

每代 24 对镜像扰动，另加底座与中心策略，每条地形两个起步条件，取前 8 个候选的平均值向前更新 75%，共 32 代。第一轮 12 条地形、1,200 个并行环境，1,536 万步；第二轮加入 8 条缝隙和门槛、2,000 个环境，2,560 万步。计数含对照和出界后未计分的仿真步。单张原空闲 RTX 5090 串行。搜索奖励包括通过、进度、卡住、非足触地、速度误差、机身角速度和倾角，第二轮再加偏航、偏线、足端水平力惩罚。训练记录：[第一轮](fit.json)、[第二轮](mixed.json)。

| 策略 | CPU 楼梯 | 其中 17 cm 上楼 | CPU 普通障碍 | 1.2 m/s 跑步角加速度均值 rad/s² | 原图 Warp 障碍 | 原图跌倒 |
|---|---:|---:|---:|---:|---:|---:|
| 社区底座 | 185/192 | 18/24 | 54/56 | 12.24 | 164/168 | 0 |
| 第一轮楼梯专训 | 192/192 | 24/24 | 53/56 | 25.78 | 165/168 | 1 |
| 第二轮混合续训 | 185/192 | 17/24 | 55/56 | 13.04 | 161/168 | 1 |
| **组合版** | **192/192** | **24/24** | 53/56 | **12.08** | **165/168** | **0** |

选中 [组合版](combo.json)：第一轮最后一次更新的系数，加上第二轮的速度与下坡衰减，前进速度从 0.76 增至 1 m/s 时逐渐退回底座。没有场景标签或外部模式开关。跑步角加速度是横滚/俯仰角速度的差分范数，仅为抖动代理。以上表格用于选型。三版专项 Warp 分别使用不同种子和样本量，不能对 382/384、567/576、757/768 直接排优劣。每版都与同条件底座配对，最终表格使用组合版和其对照。固定阶梯、短直线和固定物理参数的结果不外推到长楼梯、不规则转角或真实电机。

## 复现

在已准备好的 Linux 训练环境从仓库根目录运行。GPU 6 只是本次使用的编号。`study_gpu.py` 会检查目标卡的计算进程、显存和利用率，再串行执行。训练和第一次导出才需要下载固定底座。`--evaluate` 直接用仓库里的组合参数做专项测试，不需要先重训。

```bash
PY=runtime/.venv/bin/python
$PY scripts/download_velocity_driver.py
$PY scripts/study_gpu.py --gpu 6 --log outputs/stairs/fit.log $PY scripts/stair_fit.py --out outputs/stairs/fit.json
$PY scripts/study_gpu.py --gpu 6 --log outputs/stairs/mixed.log $PY scripts/stair_fit.py --transfer outputs/stairs/fit.json --seed 8236 --out outputs/stairs/mixed.json
$PY scripts/study_gpu.py --gpu 6 --log outputs/stairs/combo.log $PY scripts/stair_fit.py --evaluate docs/experiments/stairs-20261213/combo.json --repeats 32 --seed 390771 --out outputs/stairs/combo-test.json
$PY scripts/terrain_study_export.py docs/experiments/stairs-20261213/combo.json --prior outputs/external-policies/moe-cts/policy.pt --out outputs/stairs/rebuilt.ts
```

要从新实验生成同构的组合版，使用第一轮 `fit.json` 中的 `weights`，将 `mixed` 设为 `true` 后另存再导出。可微训练的原图评测用 `scripts/terrain_study_trainenv_gate.py` 载入上轮 stage 2 检查点恢复地形，附加 `--base` 测底座或 `--stairs docs/experiments/stairs-20261213/combo.json` 测组合版。GPU 接触顺序和浮点差异可能改变个别轨迹。`trials.json.gz` 是压缩 JSON，专项 Warp `raw` 的维度按 `[底座/候选, 重复编号, 车道编号]` 排列，`lanes` 为带符号级高、踏面深度（cm）。
