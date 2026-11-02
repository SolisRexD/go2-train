# Go2 EDU 真机部署路线

当前状态：已经验证 Windows 原生训练与仿真查看，尚未连接或控制真机；本项目的低速门槛/楼梯策略和部署程序尚未完成。

训练在电脑或服务器上完成；机上程序读取真实传感器，构造与训练一致的观测，用 actor 推理，然后通过 SDK2 控制关节。世界模型和 critic 用于训练，不要求在机上运行。

```mermaid
flowchart LR
    A[原装雷达] --> B[局部地形估计]
    B --> D[观测与历史帧]
    C[IMU和关节状态] --> D
    D --> E[Actor策略]
    E --> F[控制适配器]
    F --> G[SDK2与12个关节]
    G --> C
```

## 实现顺序

1. 将社区追逐任务改为低速运动指令、门槛和楼梯通行，同时修改仿真与世界模型内推演的奖励和评测。
2. 用原装雷达点云生成局部地形估计，处理近距离盲区、遮挡、坐标变换、同步、噪声和延迟。策略训练时加入对应误差模型。
3. 导出 actor 与归一化参数，并保存关节名称、默认姿势、动作缩放、控制增益、观测布局和历史帧定义。
4. 实现 SDK2 状态接收、策略推理、关节映射、命令发送、控制权切换、限幅与超时处理。
5. 从只读数据和不发送动作的推理检查开始，逐步验证受保护条件下的站立、平地低速、低门槛，再扩大台阶范围；保留遥控器急停和运行记录。

## 已核对的接口细节

- 当前训练策略周期为 20 ms，即 50 Hz；动作是 12 个关节的目标位置偏移。
- 官方 Go2 SDK2 低层示例以 2 ms 周期发布 `rt/lowcmd`，订阅 `rt/lowstate`，并处理运动服务控制权及 CRC。命令发布周期不等于策略推理周期；最终参数要与实机固件和训练设置核对。
- 当前 XML/策略关节组顺序为 **FL、FR、RL、RR**；官方 SDK 的电机索引顺序为 **FR、FL、RR、RL**。必须按名称建立双向映射。
- 官方 ROS2 文档提供原装雷达 `utlidar/cloud` 点云接口。现有仿真高度扫描是地形真值，部署前必须替换为真实可获得的感知结果。

## 原机资源待确认

用户要求不加装组件，因此策略、地形估计与控制闭环应由原机已有且开放的计算资源承担。需要确认这台 EDU 的原装计算单元型号、可用算力、SSH/部署权限、固件与 SDK 版本，以及传感器频率和标定。EDU 型号本身不能确定具体计算配置。

机上必须实际测量推理、地形处理、通信的延迟和抖动。本机 CPU 能实时推理不等于机上部署已经验证。

## 官方资料

2026-11-02 核对：

- [SDK2 Go2 低层控制示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/low_level/go2_stand_example.py)
- [SDK2 Go2 电机索引](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/low_level/unitree_legged_const.py)
- [Unitree ROS2](https://github.com/unitreerobotics/unitree_ros2)

项目目标、场景范围与验收指标见 [GO2_TASK.md](../GO2_TASK.md)。
