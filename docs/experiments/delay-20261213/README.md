# 第一轮：手写选时 + 学习关节预测

[最终学习版与扩大训练](../adaptive-20261213/README.md) · [第一轮视频](go2-delay.mp4) · [结果](results.json) · [逐趟数据](trials.json.gz) · [初训](fit.json) · [困难样本续训](adv.json)

在 [主动抬脚策略](../preview-20261213/README.md) 后加一层动作预测器，模拟采样到执行间的等待。控制 50 Hz，物理 200 Hz。每包保留序号，最新到达者优先，等待期间保持上一个目标。延迟只影响物理投递；预测时看不到本包或其他在途包的到达时间。回执理想化为下一拍就知道上一拍实际执行的序号，没有模拟回执返回链路。这些延迟是注入值，不是真机或神经网络的实测耗时。

**原版提前量由规则选择。** 新执行包的年龄用 α=0.28 的指数滑动平均四舍五入到 0–3 帧；首个回执前和零延迟旁路。提前时，145,804 参数的 MLP 根据当前本体、命令、局部棱边、即时步态目标、状态差分和在途动作估计，预测未来 12 个关节目标相对当前的偏移。限幅 ±1.25 rad，再限制在软关节范围。60 ms 档乘 1.10，来自单独校准，不是网络参数。第一轮训练把实际后续执行动作当作在途队列的代理，遇到变延迟或假设时域不符，可能引入训练与推理不一致；扩大训练已改用当时确实发出过的包。所有验收闭环都只读历史。

![17 cm 上楼，左无补偿，右规则选时](comparison.png)

## 四级楼梯，数值为完成数 / 跌倒数

Warp 每格 240 趟，seed 590251；CPU 每格 48 趟，seed 948025。级高 8/12/15/17 cm，踏面 28/32/36 cm，升降各半。每趟 8 秒，四脚过完整末级 5 cm、躯干过 25 cm 并保持 0.4 秒，且全程不跌倒、不出界。失败还包括出界和超时。CPU 和 Warp 的扰动分布不同，不能合并为真实成功率。

| 条件 | Warp 不补偿 | Warp 固定提前 40 ms | Warp 规则选时 | CPU 不补偿 | CPU 规则选时 |
|---|---:|---:|---:|---:|---:|
| 理想 | 240/0 | 0/0 | 240/0 | 48/0 | 48/0 |
| 20 ms | 156/10 | 222/7 | 240/0 | 39/0 | 47/0 |
| 40 ms | 70/41 | 235/2 | 237/0 | 15/13 | 47/1 |
| 60 ms | 31/85 | 211/9 | 213/12 | 5/27 | 38/8 |
| 仅扰动 | 240/0 | 1/0 | 240/0 | — | — |
| 扰动 + 20 ms | 141/19 | 220/5 | 240/0 | 31/2 | 47/0 |
| 扰动 + 40 ms | 63/41 | 226/5 | 235/2 | 4/20 | 43/3 |
| 扰动 + 60 ms | 17/102 | 198/19 | 203/15 | 1/28 | 39/5 |
| 抖动 | 114/24 | 222/4 | 240/0 | 23/5 | 45/0 |
| 切换 | 22/113 | 207/12 | 211/15 | 5/26 | 38/7 |

Warp 扰动：角速度、重力方向、关节位置和速度高斯噪声标准差分别为 0.035、0.010、0.003、0.15；关节偏置 ±0.012 rad，棱边位置和高度误差 ±18/12 mm，80 ms 机身水平推力分量 ±18/38 N。切换为第 100、245 拍从 20→60→40 ms。CPU 还改变摩擦、躯干质量和质心、电机增益、扭矩上限及起始偏航；第 112、256 拍切换。视频仅注入切换延迟，无附加动力学扰动。旧原始数据的 `estimate_ticks`、`estimate_mae_ms` 是 EWMA 的输出，即使在对照组也不是该组实际选用的提前量；新实验已逐拍记录实际选择。

## 训练与复现

两轮共 11,366,400 个控制步。额外的八种扰动固定在 60 ms：第 92、122、152、182 拍之一施加 80 ms 的 −20 N 纵向、±45 N 横向力。下一轮增采最差两种。对抗来自有限集合，不是独立的对手网络。seed 635071 的 960 趟上，初训 701 完成、111 跌倒；续训 763 完成、125 跌倒；校准后 817 完成、70 跌倒。续训本身没有减少跌倒。校准集 seed 830511，扫描结果见 `results.json` 的 `sweep`。

按[上轮环境说明](../preview-20261213/README.md)准备 `runtime/.venv` 和外部步态，Linux 仓库根目录执行。GPU 编号替换为可用的单卡。训练保留每轮预测器；仓库内含两阶段结束权重 `stair-delay-initial.pt`、`stair-delay.pt`，CPU 使用已有 `stairs.ts`。

```bash
PY=runtime/.venv/bin/python
run() {
  name=$1
  shift
  $PY scripts/study_gpu.py --gpu 4 --log outputs/$name.log $PY scripts/stair_delay_fit.py "$@"
}
run fit --rounds 10 --out outputs/fit/train.json
run adv --adversarial --weights outputs/fit/round-09.pt --seed 75203 --worlds 1344 --rounds 14 --initial 1100 --updates 1100 --out outputs/adv/train.json
run sweep --evaluate --weights go2-lab/weights/stair-delay.pt --seed 830511 --repeats 8 --domains 60ms mixed60 switch --sweep 0.68 0.80 0.9 0.95 1 1.05 1.10 1.2 --out outputs/sweep.json
run final --evaluate --weights go2-lab/weights/stair-delay.pt --seed 590251 --repeats 10 --modes 0 2 -1 --out outputs/final.json
$PY scripts/stair_delay_bench.py --domains clean 20ms 40ms 60ms stress20 stress40 stress60 jitter switch --repeats 6 --seed 948025 --out outputs/validation.json
$PY scripts/stair_delay_demo.py --variant ewma
```
