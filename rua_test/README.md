# G1 EDU U8 — RUA（Robot Use Agent）闭环感知与全身控制套件

本目录（`rua_test/`）在不修改 SONIC C++ 源码的前提下，基于 `g1_deploy_onnx_ref --input-type zmq_manager` 构建了 **Sim / Real 同构的大模型视觉-深度-触觉闭环控机接口**，同时 **100% 保留你在原 SONIC 终端按字母 `o` 秒进阻尼急停的最高硬件安全权限**。

### 头部 RGB-D 与像素坐标

仿真和实机均使用 35° 俯角支架上的 **Orbbec Gemini 335**，头部默认 848×480，双腕各 640×480。请按 `observe` 左上角头图的原始像素刻度调用 `pixel_to_3d`。右上角深度图与头图对齐，单位为毫米，0 表示无效深度。

- 仿真根据 MuJoCo 的 `head_camera` 位姿、垂直视场角与深度图尺寸反投影。
- 实机通过 `GET /cameras/snapshot` 获取去畸变彩色图和 D2C 深度图。客户端把同帧 `head_K` 转成 `head_intrinsics`，保留序号和设备时间戳。缺少实时内参时，按分辨率读取 [config.yaml](config.yaml) 中的彩色内参。固定外参 `T_torso_color` 将光学坐标转换到 `torso_link`。

以下本机命令从仓库根目录执行，先激活 `sonic` 环境。

---

## 一、安全机制（实机必读）

1. **最高优先级硬件/C++ 急停（不受 Python 影响）**：
   - 你在自己的独立终端运行 `g1_deploy_onnx_ref ... --input-type zmq_manager`，**全程手放在键盘字母 `o` 键上**（切勿按 `Ctrl+C`）。
   - 任何时刻按下 **`o` / `O`**，C++ `ZMQManager` 立即在顶层拦截并下发 `kp=0, kd=8` 阻尼帧安全退出；同时手边备好宇树物理遥控器（`L2 + B` 物理进阻尼）与吊架安全绳。
2. **C++ 1.0 秒心跳看门狗**：若 `rua_daemon.py` 退出或断连，C++ 自动切回 `IDLE` 原地平衡站立。
3. **动作安全围栏**（见 `config.yaml`）：单次行走速度 `<= 0.35 m/s`、单步时长 `<= 3.0 s` 自动刹停归 `IDLE`、双臂笛卡尔工作空间包围盒防自撞、余弦平滑轨迹限速、强脑手触觉力阈值自适应闭合。

---

## 二、模式 1：本地 MuJoCo 桌面操作仿真联调（`--mode sim`）

### 1. 终端 1 — 启动带桌面纸箱 + 三路 RGB + 头部 Z16 深度的 MuJoCo 仿真
```bash
MUJOCO_GL=egl python gear_sonic/scripts/run_sim_loop.py \
  --wbc-version edu_u8_rua_sim --enable-offscreen --enable-image-publish
```
*(提示：若仿真初始挂在虚拟吊带上，可在 MuJoCo 窗口按 `9` 放下吊带落地。)*

### 2. 终端 2 — 启动 SONIC C++ 运控基座（按 `o` 随时急停）
```bash
cd gear_sonic_deploy
./target/release/g1_deploy_onnx_ref lo \
  policy/release/model_decoder.onnx \
  reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --planner-precision 16 \
  --input-type zmq_manager \
  --disable-crc-check
```

### 3. 终端 3 — 启动 RUA 50 Hz 守护进程（自动弹出 OpenCV 四宫格+触觉实时窗口）
```bash
python rua_test/rua_daemon.py --mode sim
```
*(若关闭了弹窗，随时可单独运行 `python rua_test/live_hud.py` 重新打开实时画面。)*

---

## 三、模式 2：G1 EDU U8 真机联调（`--mode real`）

1. **G1 机载端（SSH `unitree@192.168.123.164`）**：机载服务只使用 [G1_deploy/g1_onboard_server.py](../G1_deploy/g1_onboard_server.py)。将它部署至 `/home/unitree/g1-bringup/g1_onboard_server.py`，在安装了 `pyorbbecsdk2==2.1.3` 的 `g1-sdk311` 环境中启动。默认启用 Orbbec Gemini 335 双流及双腕相机。需要 640×480 时加 `--head-width 640`。
   ```bash
   /home/unitree/miniconda3/envs/g1-sdk311/bin/python /home/unitree/g1-bringup/g1_onboard_server.py --port 8765 --iface eth0
   ```
2. **本机 PC 终端 1（你掌控的安全终端，手放 `o` 键）**：
   ```bash
   cd gear_sonic_deploy
   ./target/release/g1_deploy_onnx_ref enp109s0 \
     policy/release/model_decoder.onnx \
     reference/example/ \
     --obs-config policy/release/observation_config.yaml \
     --encoder-file policy/release/model_encoder.onnx \
     --planner-file planner/target_vel/V2/planner_sonic.onnx \
     --planner-precision 16 \
     --input-type zmq_manager
   ```
   *(按实机 SOP：先悬空等 `Init Done` → 缓慢下放触地并保留微松安全绳 → 再启动守护并 `engage`。)*
3. **本机 PC 终端 2**：
   ```bash
   python rua_test/rua_daemon.py --mode real
   ```

---

## 四、RUA 原子控制命令速查（`rua_cli.py`）

```bash
# 1. 激活 SONIC 50Hz 闭环站立 (Planner IDLE)
python rua_test/rua_cli.py engage

# 2. 抓取四宫格带刻度观测图 + 3D 候选目标 + 29 关节 FK + 10 指触觉
python rua_test/rua_cli.py observe

# 3. 头部像素 (u, v) + 深度 -> 水平骨盆系 3D 米制坐标 (X前, Y左, Z竖直向上)
python rua_test/rua_cli.py pixel_to_3d --u 380 --v 290

# 4. 小步前进 / 横移 / 转向 / 屈膝微蹲 / 俯身看桌面
python rua_test/rua_cli.py walk --vx 0.22 --vy 0.0 --duration 1.5
python rua_test/rua_cli.py turn --deg -10
python rua_test/rua_cli.py squat --height 0.65
python rua_test/rua_cli.py look --waist-pitch 0.20

# 5. 双臂同步抱箱（先张开绕至箱体两侧中部 -> 内扣夹紧 -> 向上平稳抱起）
python rua_test/rua_cli.py hand --side both --preset open
python rua_test/rua_cli.py move_bimanual --left-xyz 0.37 0.265 0.04 --right-xyz 0.37 -0.275 0.04
python rua_test/rua_cli.py move_bimanual --left-xyz 0.38 0.105 0.04 --right-xyz 0.38 -0.085 0.04 --left-rpy 0 0.10 -0.20 --right-rpy 0 0.10 0.20
python rua_test/rua_cli.py move_bimanual --left-xyz 0.39 0.095 0.17 --right-xyz 0.39 -0.075 0.17 --left-rpy 0 0.0 -0.22 --right-rpy 0 0.0 0.22

# 6. 单手触觉闭环抓取与提起
python rua_test/rua_cli.py hand --side right --preset pre_grasp
python rua_test/rua_cli.py move_arm --side right --xyz 0.36 -0.17 0.04 --style side
python rua_test/rua_cli.py grasp_tactile --side right --style power
python rua_test/rua_cli.py move_arm --side right --delta-xyz 0.0 0.0 0.14
```

### P0–P6 分阶段触觉抓取

```bash
# 列出原语和别名，右手预成形、包络抓取、逆序松手
python rua_test/rua_cli.py primitives
python rua_test/rua_cli.py primitive --side right --name p1 --progress 0.05 --wait-s 0.6
python rua_test/rua_cli.py primitive --side right --name p1 --progress 1.0 --wait-s 1.5
python rua_test/rua_cli.py primitive --side right --name p0 --wait-s 0.6
```

启动时双手均为 `DISARMED`。预成形需要单独发送 `0.02 < progress <= 0.25`，直接发送 `1.0` 会进入包络阶段。
`--wait-s` 最多等待 5 秒后刷新触觉和阶段，返回时控制仍在继续。用 `status` 查看 `hands.primitive_status`。
`hand` 和 `grasp_tactile` 接管指定手时会退出原语控制。

HTTP 接口为 `GET /hand/primitives` 和 `POST /hand/primitive`。双手可在同一请求中分别指定原语，
例如 `{"left":{"primitive":"p5","progress":1},"right":{"primitive":"p0","progress":0}}`。
CLI 默认进度为 1，HTTP 请求省略进度时沿用 Orin 默认值 0。

仿真中 `left_touch` / `right_touch` 为原始牛顿值，`*_touch_net` 为过滤自身接触后换算的法向力，
`*_currents` 为虚拟电流指令。修改 `sim_tactile_primitives` 后重启 RUA，更新触觉过滤代码后也需重启仿真器。
离线验证可在仓库根目录运行 `python -m unittest discover -s rua_test/tests -v`。
