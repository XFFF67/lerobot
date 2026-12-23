# OpenArm 单环境部署（验证阶段）

该方案把双臂 CAN、C 板串口、VR Server、MuJoCo、Pinocchio 和 CasADi 放在同一个
`openarm-runtime` Conda 环境中。现有 `lerobot312`、`hei-rebot-vr` 和原启动脚本保持不变，
在单环境完成实车验证前可随时回退。

Pinocchio 3.9.0 与 CasADi 3.7.0 由 conda-forge 安装。不要将 Pinocchio 改为 PyPI 的
`pin==4.1.0`，该 wheel 不包含本项目 IK 使用的 `pinocchio.casadi` 绑定。

## 迁移到车载 NUC

拉取 `mobile_openarm` 分支后，从已经验证过的控制电脑复制以下目录或文件：

- `examples/mobile_openarm/model/` 整个目录。部分 XML、URDF 和 STL 模型资产由 Git 忽略，
  仅克隆仓库不足以加载完整 IK 模型。
- 默认标定目录 `~/.cache/huggingface/lerobot/calibration/robots/openarm_follower/` 中的
  `my_bimanual_follower_left.json` 和 `my_bimanual_follower_right.json`。
  若使用了自定义 `HF_LEROBOT_CALIBRATION` 或机器人 ID，请复制对应文件。

例如，NUC 已开启 SSH 且已检出代码时，在原控制电脑执行（将用户名和 IP 替换为实际值）：

```bash
rsync -av ~/lerobot/examples/mobile_openarm/model/ nuc_user@NUC_IP:~/lerobot/examples/mobile_openarm/model/
ssh nuc_user@NUC_IP 'mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/openarm_follower'
scp ~/.cache/huggingface/lerobot/calibration/robots/openarm_follower/my_bimanual_follower_{left,right}.json \
  nuc_user@NUC_IP:~/.cache/huggingface/lerobot/calibration/robots/openarm_follower/
```

使用同一台实车的现有标定，迁移电脑时不需要重写电机零点。
NUC 的 CAN FD 接口按实际左右臂接线配置，标称速率 1 Mbps、数据速率 5 Mbps。
CH343 用户需要 `dialout` 权限，修改用户组后须重新登录。

## 创建环境

在仓库根目录执行：

```bash
bash examples/mobile_openarm/setup_openarm_runtime.sh
```

脚本发现同名环境时会拒绝修改，避免覆盖已有环境。也可以指定测试名称：

```bash
bash examples/mobile_openarm/setup_openarm_runtime.sh --name openarm-runtime-test
```

## 无硬件检查

```bash
conda activate openarm-runtime
LD_LIBRARY_PATH="$CONDA_PREFIX/lib" python examples/mobile_openarm/check_openarm_runtime.py --full
```

## 启动 VR Server

```bash
conda activate openarm-runtime
bash examples/mobile_openarm/run_vr_server_single_env.sh --hostname <NUC局域网IP>
```

## 启动实车

另开终端：

```bash
conda activate openarm-runtime
bash examples/mobile_openarm/run_vr_real_single_env.sh \
  --execute \
  --left-port can0 \
  --right-port can1 \
  --mobile-port /dev/serial/by-id/<C板设备>
```

两个启动脚本只使用当前 `conda activate` 后的 `python`；不会调用固定的 Conda 环境路径。
它们会将动态库路径限定为当前 Conda 环境，避免 ROS 环境中的旧 `libstdc++` 干扰。
默认不加 `--viewer`，因此不打开 MuJoCo 窗口。

完成软件检查后仍需依次进行 CAN 只读、双臂准备、底盘/升降和全身 VR 实车验证。全部通过前，
不要删除原来的两个环境，也不要替换原启动脚本。
