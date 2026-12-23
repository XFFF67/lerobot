# VR 直控底盘与升降（CH343 / RoboMaster C板）

状态：C板下位机已烧录，底盘/升降独立VR控制和底盘模式切换已经实车验证；当前又完成了与
双臂真机控制的同进程融合。联合整机仍需按本文命令进行首次低速现场验证。

## 设计范围

- 不需要遥控器，不读取 `ch4/ch5`，C板上电后直接等待VR串口命令。
- 底盘继续使用原 `classic.c` 中经过遥控器实车验证的 `MANUAL_MODE`（平移）和 `TURN_MODE`（自转）；串口 `turn_flag` 只负责在两者之间切换，原7字节 `0x55` 字段保持不变。
- 升降继续使用原RobStride PP位置控制，最高点仍为 `0 rad`，范围 `[-1.7, 0] rad`。
- 协议没有会话号、递增序号或启停 ACK。收到串口状态字节不代表 C 板确认已使能或失能。
- 沿用原NUC离线计数；串口断流后底盘进入原 `SAFE_MODE`，升降保持最后位置目标。

## VR键位

| 控制对象 | 操作 | 功能 |
|---|---|---|
| 左臂／右臂 | 按住对应Grip，移动或旋转手柄 | 原有双臂末端控制，不受移动桥接修改 |
| 夹爪 | 左 X/Y 张开/闭合，右 A/B 张开/闭合 | 按住渐进运动，松开保持开度 |
| 升降 | 左 Trigger + 左摇杆上／下 | 上升／下降；松开左 Trigger 保持高度 |
| 底盘行驶 | 右 Trigger + 右摇杆上／下 | 沿当前轮向前进／后退 |
| 轮组转向 | 右 Trigger 按住、左 Trigger 松开 + 左摇杆左右 | 在 -90°～90° 内调整轮组转角 |
| 平移／自转模式切换 | 右 Trigger + 按下右摇杆 | 每按一次只切换一次构型，切换指令速度为零 |
| 自转 | 自转模式下右 Trigger + 右摇杆左／右 | 摇杆控制旋转速度；回中停止并保持自转构型 |
| 底盘停止 | 松开右 Trigger | 速度归零，保持当前轮向和平移／自转构型 |
| 双臂复位 | 松开 Grip、Trigger 和面键，同时按下两个摇杆 | 双臂缓慢回准备姿态 |

平移模式下右摇杆上下行驶，自转模式下右摇杆左右旋转。返回平移时恢复进入自转前的轮向。Grip 和 Trigger 可以同时按住。

## 串口协议

USART1：115200、8N1、无流控，C板 `PB7=RX`、`PA9=TX`。原来的前7字节完全保留，只在末尾追加2个升降字节：

```text
55 | 原字段1 | 原字段2 | 原方向字段 | 原字段4 | 原字段5 | 原turn_flag | lift_enable | lift_speed
```

固定9字节：

- Byte 0~6：保持原 `0x55` NUC底盘协议不变，包括原角度、方向、速度和 `turn_flag`。
- Byte 7：`0`表示不下发新的升降运动、`1`表示升降速度控制、`2`表示退出；退出命令由C板
  锁存，轮组和升降开始回零，到位或各自超过 5 秒即发送失能指令。
- Byte 8：`lift_speed`，有符号8位数，单位mrad/s，范围-100~100。

## 安装与编译

```bash
python3 examples/mobile_openarm/stm32_serial/install_firmware.py
python3 examples/mobile_openarm/stm32_serial/install_firmware.py --apply
```

安装器检查原文件哈希并备份，但不会编译或烧录。随后用Keil打开：

```text
~/000-11.4_Nav_follow/MDK-ARM/can.uvprojx
```

## 运行

### 整机联合控制（正常使用）

双臂、夹爪、底盘和升降现在由同一个真机进程控制：

```bash
bash examples/mobile_openarm/run_vr_real.sh --execute --viewer \
  --mobile-port /dev/ttyACM0
```

该进程独占双臂 CAN 和 C 板串口。底盘/升降使用进程内独立 VR 输入；不要同时运行下面的独立移动桥接。

### 仅底盘/升降诊断

只预览VR转换结果，不打开串口：

```bash
bash examples/mobile_openarm/run_vr_mobile.sh
```

烧录并完成架空方向检查后才执行：

```bash
bash examples/mobile_openarm/run_vr_mobile.sh \
  --port /dev/serial/by-id/实际CH343设备 --execute
```

默认平移上限 `0.1 m/s`、自转标量 `0.01`、升降 `0.1 rad/s`。方向不一致时分别使用
`--drive-sign -1`、`--steer-sign -1`、`--spin-sign -1`、`--lift-sign -1`。

整机进程收到 `Ctrl+C` 后，双臂归零与 C 板退出流程同时开始。C 板先将行驶速度归零。
底盘和升降分别尝试回到 `0°` 和最高 `0 rad`，到位或各自满 5 秒即发送失能指令。
底盘退出完成后保持 `SAFE_MODE`，直到收到下一次启动的普通指令。升降同样保持退出完成状态。
退出帧会在双臂归零期间重复发送，串口关闭后 C 板继续执行已经锁存的退出流程。

### 验证 C 板能否脱离 RST 启停

退出整机控制程序，清空轮组和升降行程，保持急停可用。抬升退出时会向最高零位移动。
在已激活 `openarm-runtime` 的终端里，用专用 FIFO 隔离头显输入：

```bash
check_dir=$(mktemp -d)
python examples/mobile_openarm/vr_mobile_bridge.py \
  --execute --port /dev/ttyACM0 --vr-fifo "$check_dir/vr.fifo"
```

1. 启动时观察底盘回正、升降保持，然后按 `Ctrl+C`。终端打印
   `Mobile shutdown frame sent: 55 00 00 00 00 00 00 02 00`，继续观察实际回正、回零和失能。
2. 全程不按 RST，再执行同一条 Python 命令，观察是否能重新使能。
3. 如失败，在 Keil 对照实车烧录工程检查 `bsp_usart.c` 是否将第 8 字节 `02` 解析成
   `nuc.shutdown_request=1`。如果可调试实车，在程序退出前后用 Watch 看该变量是否置位，
   下一次启动时应清零，`nuc.lift_enable` 应变成 `1`。如果收到退出指令却未失能，
   再看 `shutdown_chassis_done`、`lift_shutdown_complete` 和实际位置反馈。这两个变量表示固件流程完成，
   电机是否执行失能还要看实际状态。日志仅确认上位机写出了帧。

## 无硬件测试

```bash
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest --noconftest \
  tests/robots/test_mobile_serial.py -q
```
