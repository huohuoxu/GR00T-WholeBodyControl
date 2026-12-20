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

### 桌面分割与三维定位

在仓库根目录、已激活的 `sonic` 环境中运行。默认 `auto` 首次调用时在独立进程加载 SAM 2.1 Hiera Tiny。没有权重或 CUDA 时自动使用 CPU 深度连通域，响应中的 `backend_used` 和 `status` 说明实际路径。显式选择 `fallback` 无需安装 TorchVision 或 SAM。要在 CPU 上运行 SAM，可在启动守护进程前将 `perception.sam2_device` 改为 `cpu`。

```bash
python rua_test/rua_cli.py locate_3d --u 424 --v 185 --save-preview
python rua_test/rua_cli.py segment_preview --bbox 342 98 505 277 --negative-point 290 180 --return-jpeg
python rua_test/rua_cli.py locate_3d --text "cardboard box" --backend fallback
python rua_test/rua_cli.py unload_perception
```

`POST /locate_3d` 接收 `point_uv`、`negative_points`（坐标对列表）、`bbox_xyxy`（含端点）或 `text_prompt`，另可指定 `backend`、`save_preview` 和 `return_jpeg`。内置颜色提示包括 `red`、`brown`、`cardboard box`。其他物体可由上游检测器提供框。`POST /segment_preview` 强制保存 PNG 到 `rua_test/runtime/`，可通过 `jpeg_b64` 获取 JPEG。`POST /perception/unload` 关闭工作进程并释放 CUDA 上下文。切换到深度分割后如需释放已加载的模型，调用此接口。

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
