# G1 EDU U8 — RUA（Robot Use Agent）闭环感知与全身控制套件

本目录（`rua_test/`）在不修改 SONIC C++ 源码的前提下，基于 `g1_deploy_onnx_ref --input-type zmq_manager` 构建了 **Sim / Real 同构的大模型视觉-深度-触觉闭环控机接口**，同时 **100% 保留你在原 SONIC 终端按字母 `o` 秒进阻尼急停的最高硬件安全权限**。

## 快速开始 · Phase 1–6

| 阶段 | 能力 |
| --- | --- |
| 1 | Orbbec Gemini 335 35° 支架、848×480 对齐 RGB-D、双腕 640×480、FK 标定 |
| 2 | 仿真与真机共用 Revo2 P0–P6 触觉原语和力控保持 |
| 3 | SAM 2.1 Tiny、CPU RANSAC 桌面拟合与深度分割回退 |
| 4 | 多物体桌面场景、6D 掌心 IK、走近、抓放与推拉 |
| 5 | Wrist Servo 腕部对准、FK 补偿、触觉验抓、显式恢复与异步中断 |
| 6 | G1RuaRobot、OpenAI / MCP JSON Schema、离线 Skydive 三视图控制台 |

### 仿真与真机启动

在仓库根目录激活 `sonic` 环境。仿真终端 1 运行以下命令。

```bash
rua_test/scripts/start_sim_rua_stack.sh --with-web-console
```

默认启动 `edu_u8_rua_bench`、无 OpenCV 弹窗的仿真守护进程和 Web 控制台。可选 `--wbc-version edu_u8_rua_sim` 进入纸箱场景，或 `--no-web-console` 关闭网页服务。脚本默认使用 `/home/xuk/miniconda3/envs/sonic/bin/python`，可通过环境变量 `PYTHON` 覆盖。Ctrl+C 会清理脚本启动的进程组。

**另开独立前台终端**，按下文第二节终端 2 的完整命令启动 `g1_deploy_onnx_ref --input-type zmq_manager`。确保操作员能在该终端按 `o` 进入阻尼，浏览器获得键盘焦点时按键不会传给 SONIC。等待仿真出图、SONIC 就绪后再 Engage。停止仿真前先在 SONIC 终端按 `o`。

真机请先阅读第一、三节。机载端运行 `G1_deploy/g1_onboard_server.py`，核对 `config.yaml` 中的机载地址，PC 按第三节使用真机网卡独立启动 SONIC。确认吊架和现场条件后运行 `python rua_test/rua_daemon.py --mode real --no-hud`，再单独启动下方 Web 服务。真机与仿真共用 SDK 接口，请先核对模式。

### Python SDK 和工具定义

```python
from rua_test.agent_api import G1RuaRobot, dispatch_tool_call, get_openai_tools, get_mcp_tools

robot = G1RuaRobot(daemon_url="http://127.0.0.1:18765", timeout_s=60.0)
print(robot.get_robot_state()["state_summary"])
openai_tools = get_openai_tools()  # Chat Completions function tools
mcp_tools = get_mcp_tools()        # MCP tools/list 中的 tools
obs = dispatch_tool_call(robot, "observe", {})
if obs["ok"]:
    reply = robot.locate_3d(point_uv=[424, 185], observe_id=obs["result"]["observe_id"])
    print(reply["ok"], reply["error_code"], reply["recovery_hint"])
    if reply["ok"]:
        print(reply["result"]["object_3d"])
```

示例像素取自纸箱场景。传入 `observe_id` 自动复用该次观测。工具参数以 `TOOL_SCHEMAS[名称]["parameters"]` 为准，`dispatch_tool_call` 接受字典或 JSON 字符串。每次调用返回 `ok / tool / error_code / error / recovery_hint / result / state_summary`。成功时提示为 `NONE`。失败时保留原始阶段记录，状态未知字段为 null。先检查状态和周围净空再恢复，通信超时后不要盲目重发动作。

`walk_to(dx_m, dy_m, speed_mps=.2)` 是一次相对位移，时长上限 3 秒。走近后须重新定位。SDK 的 `verify_grasp` 默认原地检查，显式指定 `test_lift_m` 才会试提。运行下列脚本会在新启动的多物体仿真中自动 Engage、定位蓝瓶、走近、重新定位蓝瓶和紫盘、抓取、验抓并放到托盘。脚本拒绝真机模式。

```bash
python -m rua_test.agent_api.demo_rua_episode
```

### Skydive 离线 Web 控制台

启动脚本默认已开启 [本地控制台](http://127.0.0.1:18800)。已有守护进程时可单独运行以下命令，无需前端构建、CDN 或额外 Python 包。服务没有身份验证，请保持本机回环绑定。

```bash
python -m rua_test.web_console.server --host 127.0.0.1 --port 18800 --daemon-url http://127.0.0.1:18765
```

- 点击头部图像通过 `POST /api/click_3d` 发送原生像素 `{"u":424,"v":185}`。守护进程用最新 RGB-D 定位，保存分割预览并返回 `result.jpeg_b64`、`bbox_xyxy` 与 `object_3d`。保持机器人和目标静止。预览 3 秒后恢复直播，可随时回看。可达标签只表示工作空间范围。
- 选择手臂和原语后，按需 Walk to Target，站稳后重新点选再 Pick Target。网页抓取启用腕部对准。验抓后点选放置位置再 Place at Target。Auto 优先沿用抓取手。同一页面成功抓取且检测到桌面时，放置会补偿掌心相对物体和桌面的偏移，并多留 15 mm。否则直接使用所选中心作为松手掌心位置。P0、Safe Recover 会松手，请先确保可以安全释放。
- W/S/A/D 每次前后左右移动 10 cm，Q/E 左右转 15°。Esc 或红色 ABORT E-STOP 直接请求 `POST /api/abort`，保持姿态，手指力控可能继续。**硬件阻尼仍需在独立 SONIC 终端按 o**。
- `GET /api/status` 返回实时状态及 `base_tilt_deg`。`POST /api/action` 接收如 `{"tool":"verify_grasp","arguments":{"side":"left"}}` 的 JSON。四个视图 `head`、`left_wrist`、`right_wrist`、`depth` 对应守护进程 `/cam/<view>.jpg` 与控制台 `/stream/<view>.mjpg`。深度 JPEG 为伪彩色预览。推流上限 24 fps，独立画面更新率取决于上游相机。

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

### 桌面分割与三维定位

在仓库根目录、已激活的 `sonic` 环境中运行。默认 `auto` 首次调用时在独立进程加载 SAM 2.1 Hiera Tiny。没有权重或 CUDA 时自动使用 CPU 深度连通域，响应中的 `backend_used` 和 `status` 说明实际路径。显式选择 `fallback` 无需安装 TorchVision 或 SAM。要在 CPU 上运行 SAM，可在启动守护进程前将 `perception.sam2_device` 改为 `cpu`。

```bash
python rua_test/rua_cli.py locate_3d --u 424 --v 185 --save-preview
python rua_test/rua_cli.py segment_preview --bbox 342 98 505 277 --negative-point 290 180 --return-jpeg
python rua_test/rua_cli.py locate_3d --text "cardboard box" --backend fallback
python rua_test/rua_cli.py unload_perception
```

`POST /locate_3d` 接收 `point_uv`、`negative_points`（坐标对列表）、`bbox_xyxy`（含端点）或 `text_prompt`，另可指定 `backend`、`save_preview` 和 `return_jpeg`。内置颜色提示包括 `red`、`brown`、`cardboard box`。其他物体可由上游检测器提供框。`POST /segment_preview` 强制保存 PNG 到 `rua_test/runtime/`，可通过 `jpeg_b64` 获取 JPEG。`POST /perception/unload` 关闭工作进程并释放 CUDA 上下文。切换到深度分割后如需释放已加载的模型，调用此接口。

`/observe` 返回递增的 `observe_id`。将检测到的像素传给 `/locate_3d` 时，请同时传入 `"use_last_observe": true` 和对应的 `observe_id`，以复用同一帧 RGB-D、相机内参和机器人姿态。守护进程只缓存最近一次观测。指定的 ID 已过期或尚无缓存时，请重新调用 `/observe` 并更新像素和 ID。省略 ID 时使用最近一次缓存，省略 `use_last_observe` 时默认读取实时数据。

- `latency_ms` 是分割耗时，首次包含加载。`score` 是 SAM 预测质量，深度路径固定为 0。
- `object_3d` 使用水平骨盆坐标系和米。可见点均值为 `visible_centroid_xyz_m`。前表面点 `front_surface_xyz_m` 取自靠近最小 X 的实测点，优先靠近物体的 YZ 中心。以 0.5% 和 99.5% 分位数估计轴对齐边界，边界中点为 `center_xyz_m`。小型近圆物体可用宽度补偿遮挡厚度，底部距支撑面小于 28 mm 时可延伸至支撑面。所用假设见 `center_assumptions`。单视角可能低估尺寸，特别是背面不可见的大箱子。PCA 基于可见点，近球形物体的主轴方向不稳定。
- `table_z_m` 为拟合平面在骨盆 XY 原点的高度，`height_above_table_m` 为物体顶部相对物体下方平面的高度。无可靠平面时两者均为 null。`reachability` 仅检查配置中的手掌工作空间。`suggested_walk` 是相对位移建议，双手抱箱以身体中线为目标。高度超界时平移无法解决。接口不会执行移动或抓取。

#### 可选 SAM 依赖及验证

以下命令适用于已有 Torch 2.8.0+cu128 的环境，依赖和权重仅保存在 Git 忽略的运行目录。已有安装可直接运行基准测试。

```bash
mkdir -p rua_test/runtime/models
python -m pip install --no-deps --target rua_test/runtime/sam2_deps \
  --index-url https://download.pytorch.org/whl/cu128 torchvision==0.23.0+cu128
SAM2_BUILD_CUDA=0 python -m pip install --no-deps --no-build-isolation \
  --target rua_test/runtime/sam2_deps sam2==1.1.0 hydra-core==1.3.2 iopath==0.1.10 \
  omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 portalocker==4.5.0
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
  -o rua_test/runtime/models/sam2.1_hiera_tiny.pt
echo "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69  rua_test/runtime/models/sam2.1_hiera_tiny.pt" | sha256sum -c -
MUJOCO_GL=egl python -m rua_test.tests.benchmark_perception
MUJOCO_GL=egl python -m rua_test.tests.benchmark_perception --device cpu
```

基准测试使用 848×480 原图，编码器内部缩放到 512×512。CUDA 路径使用 FP16 自动混合精度。独立进程将 Torch 分配器限制在 480 MiB，CUDA 上下文和第三方库还有额外开销。基准测试分别报告 Torch 分配和保留峰值、`nvidia-smi` 进程显存采样峰值及预热后耗时。CPU 路径用于检查精度，无法验证 CUDA 预算。

## 五、多物体桌面基准与操作技能

在仓库根目录启动新场景。原来的 `edu_u8_rua_sim` 纸箱场景保持独立。第二、第三终端沿用第二节的 SONIC `--input-type zmq_manager` 和 `rua_daemon.py --mode sim`。

```bash
MUJOCO_GL=egl python gear_sonic/scripts/run_sim_loop.py \
  --wbc-version edu_u8_rua_bench --enable-offscreen --enable-image-publish
```

### 场景坐标

下表使用 MuJoCo **世界系**，单位为米。初始骨盆位于 `(0, 0, 0.793)`，朝向 +X。桌面范围为 X ∈ [0.51, 0.99]，Y ∈ [−0.45, 0.45]，Z = 0.72。近边位于 X = 0.51。头部 Gemini 335 输出 848×480 RGB-D，双腕各输出 640×480 RGB。

| 物体 | 世界系中心 (X, Y, Z) | 用途 |
| --- | --- | --- |
| 蓝瓶 `target_bottle` | (0.575, 0.105, 0.815) | P1 侧向包络，160 g |
| 红苹果 `target_apple` | (0.738, −0.185, 0.754) | P2 斜上方抓取，150 g |
| 黄块 `target_block` | (0.760, −0.062, 0.738) | P3 三指捏取，60 g |
| 绿杯 `target_cup` | (0.755, 0.310, 0.770) | P6 轻质圆柱，45 g |
| 紫盘 `target_tray` | (0.615, −0.060, 0.724) | 固定底板上表面 Z = 0.728，边缘高出底板 12 mm |
| 抽屉 `table_drawer` | (0.835, −0.335, 0.795) | P5 把手中心 (0.678, −0.335, 0.795)，沿 −X 拉出，行程 0–0.145 m |

### 调用约定

先执行 `engage`。所有命令使用重力对齐的 **pelvis_level** 坐标，X 向前，Y 向左，Z 向上。机器人站稳后请用 `observe` 和 `locate_3d` 刷新目标及桌面高度。下列示例假设站稳后骨盆仅沿 +X 前移 0.12 m，实际操作请使用重新定位的结果。抽屉动作需要先对准把手，拉动前需用 P5 勾住把手。

```bash
python rua_test/rua_cli.py walk_to_reach --xyz .455 .105 .022 --preferred-arm left --max-steps 3
python rua_test/rua_cli.py pick_object --side left --xyz .455 .105 .022 --table-z -.073 --primitive p1 --lift-m .14
python rua_test/rua_cli.py place_on --side left --xyz .487 -.042 .045 --table-z -.065 --hover-m .10
python rua_test/rua_cli.py nudge_hand --side left --dx -.02 --dz .01 --duration .8
python rua_test/rua_cli.py pull_along --side right --axis -1 0 0 --distance .08 --duration 1.5
python rua_test/rua_cli.py push_along --side right --axis 1 0 0 --distance .08 --duration 1.5
```

每个命令对应同名 HTTP POST 路径，默认地址为 `http://127.0.0.1:18765`。动作串行执行，忙时返回 409。`/stop` 可打断后续轨迹与阶段。操作中可并发读取 `GET /status`。

| 路径 | JSON 参数和返回值 |
| --- | --- |
| `/walk_to_reach` | `target_xyz_pelvis`、`preferred_arm`、`max_steps`。返回 `already_reachable`、`steps_taken` 和 `final_reachability`。每段 ≤ 0.35 m/s、≤ 3 s。转角使用 IMU 反馈，位移按指令估算。步行后必须重新定位，保持行走路径畅通。 |
| `/nudge_hand` | `side`、`dx`、`dy`、`dz`、`duration_s`。基于实测 FK，单轴最多 8 cm。 |
| `/pick_object` | `side`、`target_xyz_or_obj3d`、`primitive`、`lift_m`、`force_scale`、`table_z`。可传三维中心或定位结果中的 `object_3d`（CLI 用 `--object-3d` 传 JSON）。auto 使用推荐原语，缺省为 P6。P4 采用侧向捏取。抓取前后检查触觉和 FORCE_HOLD，失败时查看 `failed_stage` 和 `stages`。 |
| `/place_on` | `side`、`target_xyz`、`table_z`、`hover_m`、`release_clearance_m`。目标为松手时的掌心抓取点，按物体高度和握持偏移换算。指定表面高度时松手点至少高于表面 5 cm（默认）。 |
| `/pull_along`、`/push_along` | `side`、`axis_xyz`、`distance_m`、`duration_s`。方向由向量符号决定，自动归一化。沿直线分段求解，限幅至工作空间和 0.30 m，两者均保留当前握姿。 |

`/move_arm` 与 `/move_bimanual` 支持 `min_z_pelvis` 和 `palm_mode`，可选 `side_envelope`、`top_angled`、`front_hook`、`custom_rot`。自定义旋转使用腕部坐标系到 pelvis_level 的 3×3 旋转矩阵（+X 指向指尖，+Z 指向拇指），单臂用 `target_rot`，双臂用 `left_rot` 和 `right_rot`。CLI 对应选项为 `--palm-mode` 与 `--min-z-pelvis`，自定义方向可用 `--rpy` 或双臂各自的 RPY 参数。IK 对目标限幅，要求位置残差小于 1 cm、方向误差小于 0.15 rad。腰部辅助时，另一侧肩肘可小幅补偿以保持掌心在工作空间内。下发前采样检查掌心高度、工作空间与双掌间距（至少 12 cm）。余弦轨迹按峰值速度自动延长，每关节指令不超过 1.2 rad/s。掌心检查无法覆盖所有手指、障碍物或实测跟踪误差。

### 腕部对准、验抓与中断

`pick_object` 默认启用 FK 补偿。实测抓取点偏差超过 12 mm 时，`approach.fk_trim` 记录一次补偿，每轴最多 35 mm。补偿叠加到原指令上，后续抬升保留调整后的抓取偏移。腕部对准默认关闭。单独调用 `wrist_align` 严格要求残差不超过 `tol_px`。开启抓取内对准时，若仅因耗尽步数未收敛且最终残差 ≤ 60 px，记录 `aligned=false, best_effort=true`，继续闭手并以触觉保持和提起后验抓为准。缺帧、工作空间限制等错误仍会阻止闭手。以下命令为独立示例，已抓取时不要重复对准。

```bash
python rua_test/rua_cli.py pick_object --side left --xyz .455 .105 .022 --primitive p1 --table-z -.073 --enable-fk-trim --enable-wrist-align --target-color blue
python rua_test/rua_cli.py wrist_align --side left --color blue --xyz .455 .105 .022 --table-z -.073
python rua_test/rua_cli.py verify_grasp --side left --primitive p1 --test-lift-m 0 --hold-check-s .35
python rua_test/rua_cli.py abort
python rua_test/rua_cli.py safe_recover --side left --retract-z-m .10 --retract-x-m -.06
```

| POST 路径 | 参数与行为 |
| --- | --- |
| `/wrist_align` | `side`、`target_color`、`target_prompt`（含颜色的短语或 HTTP 像素点数组）、`target_xyz_pelvis`、`table_z`、`backend`。默认 `auto` 在指定颜色时使用轮廓，否则尝试 SAM 2.1 Tiny，失败回退到颜色分割。可指定 `sam2_tiny` 或 `fallback`。 |
| `/verify_grasp` | `side`、可选 `primitive`、`test_lift_m`（默认 0.05，0 表示原地）、`hold_check_s`（默认 0.35）。只有初始握持成立才试提。抓取流程在 `verify_hold` 原地复核，保留提起前的接触基线。 |
| `/safe_recover` | 确认松手安全后显式调用。所选手执行 P0，先上抬 `retract_z_m` 再后退 `retract_x_m`，受工作空间约束。`go_home=true` 最后让双臂回位。 |
| `/abort` | 在另一终端发送空 JSON 对象即可绕过动作锁。清空轨迹，按实测关节值冻结上身，切到 IDLE，保持 50 Hz 发布。返回 `aborted`、`abort_latency_ms` 和精简的 `state`。被打断的请求返回 `ok=false`、`aborted=true`、`error_code=ABORTED`。请求退出后下一条动作自动恢复。不会自动松手，已发送的手指指令和力控保持可能继续执行。 |

腕部图像为 640×480。用实时 `cam_xmat` 将 MuJoCo 的右、上、后转换为光学坐标的右、下、前。按相机视场角投影 Revo2 抓取中心，默认参考点左手约 (340.31, 122.85)，右手约 (298.69, 122.85)。可在 `config.yaml` 的 `wrist_servo.anchor_px` 按侧覆盖。物体横跨两侧边界时，该轴优先使用三维投影，无三维先验时跳过该轴。深度限于 6–25 cm。必须按当前骨盆坐标更新桌面高度，配置默认值仅适用于基准台面。每次最多 3 步，每轴最多 3 cm，默认容差 28 px。检查 `aligned`、`steps_taken`、`initial_err_px`、`final_err_px`、`observations`、`applied_nudges_m` 和 `used_fallback`。

验抓使用原语接触阈值和持续 FORCE_HOLD。通常要求拇指与对指持续接触，P4 要求拇指和食指，P5 要求至少两根非拇指手指。空合阈值和采样周期见 `grasp_verify`。返回 `GRASPED`、`EMPTY_GRASP`、`PARTIAL_CONTACT` 或 `SLIPPED`，附带接触、关节、滑移与刚度信息。`recovery_hint` 和 `suggested_nudge_m` 仅供决策，失败后请检查 `failed_stage` 和 `stages`，确认周围净空再恢复。

### 主机 GPU 冒烟测试

在全新场景、相机出图、SONIC 等待控制、守护进程已启动后，运行以下脚本。脚本自行调用 `engage`，只接受仿真模式。

```bash
/home/xuk/miniconda3/envs/sonic/bin/python rua_test/tests/run_sim_e2e_smoke.py
```

脚本在 `engage` 后等待 1.5 秒，再从 RGB-D 定位蓝瓶和紫盘，按需步行并重新定位，启用 FK 补偿和腕部对准，执行抓取、提起、原地验抓和放置。它持续监测 IMU 倾角、关节值和数据时效，并检查触觉保持、FK 抬升量、松手状态及蓝瓶与托盘的相对位置。失败时请求 `/abort`并以非零状态退出。可加 `--backend fallback` 单独检查 CPU 深度分割路径。

---

## 六、当前验证状态与已知问题

### 验证基线（`feat/g1-edu-u8-gemini335-rua-sim`）

- **Gate 1（离线单测 + 前端语法 + `5 ms / 1g` 物理微扰矩阵）**：`node --check`（[index.html](web_console/static/index.html)）与 `python -m unittest discover -s rua_test/tests -v` 共 **224/224** 全部通过（含 30/30 物理微扰矩阵与 S1–S3 回归单测）。
- **Gate 2（默认 `[0, 0]` 起点、无 `RUA_INIT_XY` 瞬移的 C++ TRT SONIC + MuJoCo 7 组端到端实测）**：在 S1–S3 收口补丁之前的一轮独立实跑中，已稳定跑通 `run_sim_e2e_smoke.py`、`target_bottle (left, p1 -> target_tray)`、`target_cup (left, auto->p1)`、`target_apple (right, p2)`（4/7 完全通过，且前一轮已跑通 `target_cup p6` 与 `target_block p3` 完整抓放闭环）。最新 S1–S3 补丁已合入代码并通过 Gate 1 全部单测，但按当前节点冻结要求停止继续迭代，**尚未执行合入 S1–S3 后的最终一轮 7 组 SONIC 实跑复验**。

### 已知问题与待办事项

1. **`soft_adaptive`（P6）抬升转腕后 `verify_hold` 瞬态误报 `SLIPPED`（S1，已打补丁待实跑复验）**：`target_cup (p6)` 实测物理已稳定抓起悬空 `187.5 -> 188.4 mm` 满 1 s，但 `lift_hand(final=True)` 含 `15° -> 0°` 回正转腕，末段减速期触发 1 次机载防滑增流导致误判 `SLIPPED`。当前已在 `rua_test/skills/manipulation.py` 的 `verify_hold` 采样前增加 `0.6 s` best-effort `_wait_settled` 等待（单测已覆盖），待 SONIC 实跑复验。
2. **近场低矮小目标头部相机底边盲区与 `fov_recovery` 步幅波动（S2，已打补丁待实跑复验）**：头部 Gemini 335（35° 俯角）在 `target_x < 0.335 m` 时，`3.6 cm` 高的 `target_block` 会贴近画面底边（row 479）掉出视场；SONIC 步态单步脉冲存在 `15–22 cm` 步幅方差与纯横移（`vx ≈ 0`）死区，此前二级 `fov_recovery` 大退步后再次前进易重入盲区并挤占 `max_steps` 预算。当前已在 `_walk_visual` 将低矮非下蹲目标引导点抬高至 `aim_x = 0.405 m`、对 `fov_recovery` 后所有正向步采用保守步幅、并将恢复步数与主步数预算解耦（单测已覆盖），待 SONIC 实跑复验。
3. **中远距站姿放置高水瓶（`demo_rua_episode.py`）退手刮倒风险（S3，已打补丁待实跑复验）**：当底盘停在偏后位置（如 `x ≈ 0.17 m`）未触发 `place_squat` 时，站姿腕部微垂叠加原 `0.045 m` 短后撤 + `0.015 m` 同步上挑容易刮倒 `19 cm` 高水瓶（`tilt ≈ 85.8°`）；触发 `place_squat` 时可保持 `0.0°` 倾角平稳入盘。当前已将 `_select_place_squat` 的 `max_squat_x` 放宽至 `0.518 m`，并在真实运动学下对高圆柱（`extent_z >= 0.14 m`）改为 `0.065 m` 纯水平（`dz = 0`）退手脱出瓶身包络（单测已覆盖），待 SONIC 实跑复验。
4. **视觉提示与分割后端限制**：默认无外部 VLM / 开放词检测器（`text_detector`）时，仅支持 7 类预置 HSV 颜色（`yellow`、`orange`、`cardboard`、`red`、`blue`、`purple`、`green`）；光照剧烈变化、反光或相近色干扰场景需通过外部 VLM/Skydive 传入 `point_uv` / `bbox_xyxy` 或注入 `text_detector`。
5. **腕部视觉伺服（`enable_wrist_align`）默认关闭**：当前自主抓放链路默认依赖头部 RGB-D 预抓取重定位 + FK 柔顺补偿（`config.yaml` 中 `enable_wrist_align: false`）；如需启用腕部伺服，需确保目标完整落在腕部 640×480 视野与 6–25 cm 有效景深内。
6. **真机 Sim-to-Real 台架标定待办**：当前下蹲骨盆后移拟合曲线（`_sonic_squat_shift`）、仿真力映射（`sim_force_to_norm`）、手指追随超程上限（`tracking_caps_1000`）及 Revo2 持续/峰值电流与近节指骨安全载荷均基于 MuJoCo 仿真标定，真机部署前必须在吊架保护下完成低速台架标定与安全验证。
