<div align="center">

  <img src="media/groot_wbc.png" width="800" alt="GEAR SONIC Header">

  <!-- --- -->
  
  
</div>

<div align="center">

[![License](https://img.shields.io/badge/License-Apache%202.0-76B900.svg)](LICENSE)
[![Robot](https://img.shields.io/badge/Robot-Unitree%20G1%20EDU%20U8%20(29--DOF)-1f6feb.svg)](G1_deploy/README.md)
[![VR](https://img.shields.io/badge/VR-PICO%204%20Ultra%20%2B%20XRoboToolkit-00b894.svg)](#pico-4-ultra-手柄按键与热切换速查)
[![Hand](https://img.shields.io/badge/Dexterous%20Hand-BrainCo%20Revo2%20Touch%20(50Hz)-e17055.svg)](#p1p6-分阶段触觉原子抓取原语)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-76B900.svg)](https://nvlabs.github.io/GR00T-WholeBodyControl/)

</div>

---

# Unitree G1 EDU U8 + PICO 4 Ultra + 强脑 Revo2 Touch 全身遥操与触觉抓取

> 当前分支：**`feat/g1-edu-u8-pico4-ultra-revo2-touch`**（基于协作仓 `main` 分支独立构建，保持上游 NVIDIA GEAR-SONIC 主线完整兼容）。

本分支面向 **宇树 G1 EDU U8（29 自由度银灰机身 `rev_1_0`）+ PICO 4 Ultra（头显 + 2 脚踝 + 1 腰部动捕）+ 强脑 BrainCo Revo2 Touch（触觉五指灵巧手）**，提供从 **MuJoCo 仿真** 到 **真机网线直连全身遥操 + 三摄低延迟 VR 第一视角 + Orin 机载 50 Hz 触觉闭环抓取** 的开箱即用工程方案。

## 硬件与软件版本矩阵

| 子系统 | 型号 / 版本 | 通信链路与关键参数 |
| :--- | :--- | :--- |
| **人形机器人本体** | Unitree **G1 EDU U8**（29-DOF `rev_1_0`） | PC 有线直连 `enp46s0` (`192.168.123.222`) ↔ PC1 `192.168.123.161`（CycloneDDS 50 Hz） |
| **机载计算平台** | Jetson **Orin NX** (`192.168.123.164`) | 独立服务 [`G1_deploy/g1_onboard_server.py`](G1_deploy/g1_onboard_server.py) (`:8765`)，`systemd` 开机自启 |
| **头显与动捕** | **PICO 4 Ultra**（头显 + 2 脚踝 + 1 腰部追踪器） | XRoboToolkit PICO `1.1.1` + PC Service `:60061`；Wi-Fi 推流 `:13579`（`PICO4U 2160×810`） |
| **灵巧手** | **BrainCo Revo2 Touch**（FW `1.0.22.U`, `bc_stark_sdk 2.0.9`） | Orin 双 RS-485 `1a86:55ec`（左 `0x7E` / 右 `0x7F`，`460800` baud），50 Hz 位置→电流保压与切向防滑 |
| **头部 + 双腕三摄** | 奥比中光 **Gemini 335** + 双 **Abham UVC**（左 `HHW001` / 右 `HHW002`） | 头部同步 RGB-D `848×480@30fps`（深度对齐到校正后的彩色图，单位 mm）；双腕采集 `640×480` |

## 分支目录结构（PC 端与真机端解耦）

```text
GR00T-WholeBodyControl/
├── G1_deploy/                              # ★ 真机端（G1 Orin NX 独立部署包，详见 G1_deploy/README.md）
│   ├── g1_onboard_server.py                # Orin :8765 服务（Revo2 50Hz P1-P6 触觉闭环 + 硬件校准 + 三摄采集）
│   ├── check_camera_streams.py             # PC 只读验收三路 MJPEG 与头部 RGB-D 快照
│   ├── deploy_and_start_orin.sh            # PC -> Orin 一键同步、写 udev、装 systemd 自启或重启
│   ├── install_orin_autostart.sh           # Orin 永久开机自启动安装/卸载脚本
│   ├── setup_orin_camera_udev.sh           # Gemini 335 访问权限、双腕固定软链与 USB 电源规则
│   ├── start_orin_teleop.sh                # Orin 前台调试启动脚本
│   └── config/                             # udev 与 systemd 参考配置模板
├── g1_edu_u8/                              # PC 端 G1 EDU U8 仿真、PICO 4 Ultra 遥操、VR 图传与强脑手桥接
│   ├── revo2_hand/                         # Sim(ZMQ :5560) & Real(Orin HTTP :8765) 统一手控 SDK (UnifiedHandClient)
│   ├── scripts/
│   │   ├── start_pc_teleop_stack.sh        # 本机一键启动 1（非运控）：RoboticsService + 三摄 FPV + PICO 动捕 + Revo2 手桥
│   │   ├── start_pc_sonic_control.sh       # 本机一键启动 2（独立运控前台 TTY）：SONIC C++ 29-DOF + 'o' 软阻尼急停
│   │   ├── pico_g1_fpv_streamer.py         # 三摄 VR 融合推流（上 74% 头部 + 下 26% 双腕，12px 防重影，NVENC ~10ms）
│   │   ├── pico_revo2_hand_bridge.py       # PICO -> Revo2 桥接（默认 Grip=P1 / Trigger=P2 + HTTP :5562 热切换 + 纯位置兜底）
│   │   ├── demo_revo2_primitives.py        # P1-P6 六大触觉抓取原语 3D MuJoCo / 真机双手交互演示
│   │   └── control_hands.py                # 命令行/交互式单手测试工具
│   └── docs/                               # G1 29-DOF 与 Revo2 实机分阶段联调指南
└── gear_sonic/
    ├── scripts/pico_manager_thread_server.py   # 增量：非阻塞 UDP :5561 手柄中继（零 XRT 冲突）+ Pelvis 校准诊断
    ├── data/robot_model/model_data/g1/         # G1 EDU U8 银灰机身 + Revo2 触觉手 + 三摄 MuJoCo 模型
    └── utils/mujoco_sim/                       # Revo2 ZMQ 仿真桥与 edu_u8_revo2 配置
```

---

## 快速开始

### 1. 克隆分支与准备基础环境

```bash
git clone --recurse-submodules -b feat/g1-edu-u8-pico4-ultra-revo2-touch \
  https://github.com/huohuoxu/GR00T-WholeBodyControl.git
cd GR00T-WholeBodyControl
git lfs pull

# 同步强脑手子模块并校验 48 个 Revo2 网格软链接
bash g1_edu_u8/setup_revo2.sh

# 下载官方 SONIC 部署 ONNX 权重（不含训练 .pt）并编译 C++ 推理程序
python download_from_hf.py
cd gear_sonic_deploy && just build && cd ..
```

> 详细仿真安装、TensorRT FP16 防爆内存编译说明见 [`g1_edu_u8/README.md`](g1_edu_u8/README.md)。

### 2. 本地 MuJoCo 仿真测试（验证 29-DOF 全身 + Revo2 五指手 + P1–P6 原语）

```bash
# 方式 A：独立预览 P1-P6 六大触觉原语（支持按键 1..6 切换与真机双手演示）
python g1_edu_u8/scripts/demo_revo2_primitives.py

# 方式 B：完整 MuJoCo + SONIC + PICO 仿真三终端联调
# 终端 1：启动仿真器并发布三路仿真图像（不读取真机 Gemini 335）
python gear_sonic/scripts/run_sim_loop.py --wbc-version edu_u8_revo2 --enable-offscreen --enable-image-publish
# 终端 2：启动 PC 外设全家桶（仿真模式）
./g1_edu_u8/scripts/start_pc_teleop_stack.sh --mode sim
# 终端 3：启动 SONIC C++ 全身运控（仿真模式）
./g1_edu_u8/scripts/start_pc_sonic_control.sh --mode sim
```

### 3. 真机部署与一键遥操（G1 EDU U8 + PICO 4 Ultra + Revo2 Touch）

#### 步骤 A：部署 Orin 并在 PC 验收 Gemini 335 与双腕图传

先按[机载部署说明](G1_deploy/README.md)确认 Orin 的 `g1-sdk311` 环境能导入 `pyorbbecsdk`。部署会重启机载服务并重新初始化双手通信，请在机器人固定、双手空载、无人遥操作时进行。

```bash
# PC：首次安装自启；已有自启、只需迁移相机规则时改用 --setup-udev
./G1_deploy/deploy_and_start_orin.sh --install-autostart

# 待三摄就绪后，在启用手桥之前只读验收（PC 需要 OpenCV 和 NumPy）
python G1_deploy/check_camera_streams.py --seconds 30
```

确认输出 `"ok":true`。PICO 显示三路彩色图；需要深度时，从 `GET /cameras/snapshot` 取同一对头部图像及其 `head_K`。

#### 步骤 B：本机两终端分离启动（外设与运控隔离）
```bash
# 终端 1：固定从 Orin 获取三摄，启动 PICO 动捕和 Revo2 手桥（可驱动双手）
./g1_edu_u8/scripts/start_pc_teleop_stack.sh --fpv-source orin
# 如需启动时自动校准触觉，确认双手空载张开后在上条命令末尾追加 --auto-calibrate-touch

# 终端 2（独立运控前台 TTY）：确认头显画面清晰、双手响应正常后再启动！
./g1_edu_u8/scripts/start_pc_sonic_control.sh
```

> **环境变量适配**：协作开发无需改脚本，可通过 `SONIC_CONDA_ENV=sonic G1_NET_IFACE=enp46s0 ORIN_HOST=192.168.123.164` 覆盖本机环境与网卡名。

---

## PICO 4 Ultra 手柄按键与热切换速查

### VR 图传与全身运控操作
- **头显拉流**：在 PICO XRoboToolkit 下拉分辨率选择 **`PICO4U`** → 点击 **Listen** → 输入本机 Wi-Fi IP（显示上 74% 头部主视角 + 下 26% 左/右双腕指尖朝上，零中心重影）。
  - *注意*：请勿误按右手 **`B`** 键（XRoboToolkit 内部快捷键会切换 `stereo-3D / side-by-side` 导致画面变多格；若误触再按一次 `B` 即可恢复）。
- **运控切态**：`A + B + X + Y` 启动站稳（同时自动校准）→ **`A + X`** 切入 **POSE 全身追踪** → 左手 **Menu** 随时暂停/恢复 → 停机务必在终端 2 按字母 **`o`** 软阻尼退出（**严禁直接 `Ctrl+C`**）。
- **手部默认映射**：左手柄控左手、右手柄控右手，松手自动逆序张开（先退拇指 `0.12s` 再展四指）：
  - **侧握把 Grip** → **`P1` `cylinder_power`**（圆柱防推飞包络抓：先四指卷入 `0.25s`，再拇指对掌扣紧 + 电流保压）
  - **食指扳机 Trigger** → **`P2` `spherical_apple`**（球形抓苹果：轻扣开大 C 虎口，深扣四指包络 + 接近减速 + 高敏切向防滑）

### P1–P6 分阶段触觉原子抓取原语

| 编号 | 原语名 / 常用别名 | 核心机理与适用场景 |
| :---: | :--- | :--- |
| **`P1`** | `cylinder_power` (`p1`, `bottle`) | **圆柱防推飞包络抓**：平掌出发先四指卷入 `0.25s` 后拇指对掌并扣紧，`ThumbAux` 锁位 + 五指 `340 mA` 保压 + 切向防滑 |
| **`P2`** | `spherical_apple` (`p2`, `apple`) | **球形三点对掌抓苹果**：轻扣张大 C 虎口(`880`)，深扣四指接近减速包络 + 拇指滞后 `0.16s` 锁球 + 高敏防滑(`+75 mA`) |
| **`P3`** | `precision_tripod` (`p3`, `pinch`) | **精密三指指尖捏取**：无名/小指锁位避让，仅拇/食/中三指慢速对称捏合，轻触即锁 + 柔和 `170–180 mA` 保压 |
| **`P4`** | `lateral_key` (`p4`, `card`, `key`) | **侧捏薄片/卡片/钥匙**：先四指弯成支撑平台 `0.24s` 刚性锁位，再仅大拇指压向食指侧面单通道 `300 mA` 保压 |
| **`P5`** | `hook_carry` (`p5`, `bag`, `hook`) | **四指钩提重物/袋子**：大拇指全让开锁死 `[0,0]`，仅四指钩状高电流 `420 mA` 承重保压（上限 `620 mA`） |
| **`P6`** | `soft_adaptive` (`p6`, `cup`, `egg`) | **易碎/纸杯自适应轻柔抓**：超低速包络 + 触碰后 10 帧 `Δforce/Δpos` 在线分类 `soft(95 mA)` / `medium(270 mA)` / `hard(420 mA)` |

### 遥操中免重启实时热切换（本地 HTTP `http://127.0.0.1:5562`）

```bash
# 查看实时原语映射、Orin 状态机阶段、触觉净力、电流、刚度分类与滑移次数
curl --noproxy '*' -s http://127.0.0.1:5562/status | python3 -m json.tool

# 实时把 Trigger 热切换为 P6（抓纸杯/易碎物）或 P3（捏小件）/ P4（捏卡片）
curl --noproxy '*' -X POST http://127.0.0.1:5562/config \
  -H 'Content-Type: application/json' -d '{"trigger":"p6"}'

# 实时把 Grip 热切换为 P5（钩提袋子）或 P1（抓水瓶）
curl --noproxy '*' -X POST http://127.0.0.1:5562/config \
  -H 'Content-Type: application/json' -d '{"grip":"p5"}'

# 运行中一键触发硬件触觉零漂校准（先松手保证空载）
curl --noproxy '*' -X POST http://127.0.0.1:5562/calibrate_touch \
  -H 'Content-Type: application/json' -d '{"side":"both","open_first":true}'

# 兜底开关：随时热切回纯位置模式（不走电流保压）或切回原语模式
curl --noproxy '*' -X POST http://127.0.0.1:5562/config \
  -H 'Content-Type: application/json' -d '{"control_mode":"position"}'
```

---

## 真机安全规范（必读）

1. **吊绳与急停**：真机上电遥操必须挂好吊绳兜底、周围清空 `>= 2 m`，宇树物理遥控器放在手边（异常随时按 **`L2 + B`** 硬件强切阻尼）。
2. **严禁对运控按 `Ctrl+C`**：停止 `g1_deploy_onnx_ref` 务必在运控终端按字母 **`o`** 软阻尼退出；外设全家桶（终端 1）可按 `Ctrl+C` 安全归位双手并退出。
3. **力控安全联锁**：Orin 50 Hz 引擎内置空抓联锁（无触觉接触或中段堵转绝不进电流环）、掉物触底限流回退、`thumb_flex <= 500` 及单指电流硬上限 `<= 620 mA`；任何异常均可一键切至 `--hand-mode position` 纯位置兜底。

---

> 以下保留上游 **NVIDIA GR00T-WholeBodyControl / GEAR-SONIC** 原版文档，方便查阅官方模型卡、训练与 VLA 流程。

---

# GR00T-WholeBodyControl

This is the codebase for the **GR00T Whole-Body Control (WBC)** projects. It hosts model checkpoints and scripts for training, evaluating, and deploying advanced whole-body controllers for humanoid robots. We currently support:

- **Decoupled WBC**: the decoupled controller (RL for lower body, and IK for upper body) used in NVIDIA GR00T [N1.5](https://research.nvidia.com/labs/gear/gr00t-n1_5/) and [N1.6](https://research.nvidia.com/labs/gear/gr00t-n1_6/) models;
- **GEAR-SONIC Series**: our latest iteration of generalist humanoid whole-body controllers (see our [whitepaper](https://nvlabs.github.io/GEAR-SONIC/));
- **MotionBricks**: a real-time latent generative model for interactive motion control in animation and robotics (see the [project page](https://nvlabs.github.io/motionbricks/)).

## News

- **[2026-09-14]** **IsaacTeleop 1.4 and AGX Orin support**: Added IsaacTeleop 1.4 and Jetson AGX Orin support for PICO teleoperation.
- **[2026-08-31]** **SONIC deployment update** — added per-motor Kp/Kd scaling to reduce stumbling.
- **[2026-07-23]** **SONIC v1.1 checkpoint** — released a robot-heading-normalized SONIC controller trained with wrist-pose augmentation for whole-body teleoperation and SONIC-backed VLA execution. See the [Model Card](#model-card) and [Download Models](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/download_models.html#sonic-v11-checkpoint).
- **[2026-06-16]** **Isaac Teleop Setup (CloudXR / DeviceIO, in-process)** — added bring-up docs for the in-process CloudXR path via `isaacteleop[cloudxr]`, with no separate publisher container. See [Isaac Teleop Setup](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/isaac_teleop_publisher_setup.html).
- **[2026-06-16]** **Low-latency teleoperation checkpoint** — released a SONIC checkpoint with 4-frame SMPL reference lookahead for more responsive whole-body teleoperation. See the [Model Card](#model-card), [Download Models](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/download_models.html#low-latency-teleoperation-checkpoint), and [VLA Inference](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_inference.html#low-latency-teleoperation-checkpoint).
- **[2026-05-07]** 🤖 **End-to-end VLA workflow on G1** — collect teleop data, fine-tune Isaac-GR00T N1.7, and deploy with SONIC whole-body control. See [Data Collection](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/data_collection.html), [VLA Workflow](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_workflow.html), and [VLA Inference](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_inference.html).
- **[2026-04-27]** 🧩 **MotionBricks preview** — interactive G1 demo, pretrained checkpoints (VQVAE · pose · root), synthetic training code, and motion-representation docs. See [`motionbricks/`](motionbricks/) and the [project page](https://nvlabs.github.io/motionbricks/).
- **[2026-04-14]** 🌐 **[Live web demo](https://nvlabs.github.io/GEAR-SONIC/demo.html)** — try SONIC interactively in your browser. Features [Kimodo](https://github.com/nv-tlabs/kimodo) text-to-motion generation.
- **[2026-04-10]** 🚀 Released **SONIC training code and checkpoint** on [HuggingFace](https://huggingface.co/nvidia/GEAR-SONIC). Train from scratch or finetune. **Additional embodiment support** and **VLA data collection pipeline**. See [Training Guide](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training.html).
- **[2026-03-24]** 🔧 C++ inference stack update: motor error monitoring, TTS alerts, ZMQ protocol v4, idle-mode readaptation. **ZMQ header size changed to 1280 bytes.**
- **[2026-03-16]** 📦 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) open-sourced — 142K+ human motions (~288 hours) with G1 MuJoCo trajectories.
- **[2026-02-19]** 🎉 Released GEAR-SONIC: pretrained checkpoints, C++ inference, VR teleoperation, and documentation.
- **[2025-11-12]** 🏁 Initial release with Decoupled WBC for GR00T N1.5 and N1.6.

## Table of Contents

- [News](#news)
- [GEAR-SONIC](#gear-sonic)
- [Model Card](#model-card)
- [VR Whole-Body Teleoperation](#vr-whole-body-teleoperation)
- [Kinematic Planner](#kinematic-planner)
- [SONIC Training](#sonic-training)
- [TODOs](#todos)
- [What's Included](#whats-included)
  - [Setup](#setup)
- [Documentation](#documentation)
- [Citation](#citation)
- [License](#license)
- [Support](#support)
- [MotionBricks](#motionbricks)
- [Decoupled WBC](#decoupled-wbc)


## GEAR-SONIC 

<p style="font-size: 1.2em;">
    <a href="https://nvlabs.github.io/GEAR-SONIC/"><strong>Website</strong></a> | 
    <a href="https://huggingface.co/nvidia/GEAR-SONIC"><strong>Model</strong></a> | 
    <a href="https://arxiv.org/abs/2511.07820"><strong>Paper</strong></a> | 
    <a href="https://nvlabs.github.io/GR00T-WholeBodyControl/"><strong>Docs</strong></a>
  </p>

<div align="center">
  <img src="docs/source/_static/sonic-preview-gif-480P.gif" width="800" >
  
</div>

SONIC is a humanoid behavior foundation model that gives robots a core set of motor skills learned from large-scale human motion data. Rather than building separate controllers for predefined motions, SONIC uses motion tracking as a scalable training task, enabling a single unified policy to produce natural, whole-body movement and support a wide range of behaviors — from walking and crawling to teleoperation and multi-modal control. It is designed to generalize beyond the motions it has seen during training and to serve as a foundation for higher-level planning and interaction.

In this repo, we release SONIC's training code, deployment framework, model checkpoints, and teleoperation stack for data collection.

## Model Card

SONIC provides three released Unitree G1 checkpoints. Choose the model based on its reference representation and intended deployment.

### Available Models

| Model | Hugging Face location | SMPL reference input | Intended use and comments |
|---|---|---|---|
| **Default SONIC (original release)** | Top-level `model_encoder.onnx`, `model_decoder.onnx`, and `observation_config.yaml`; training checkpoint at `sonic_release/last.pt` | 10 future frames at 20 ms spacing, approximately 200 ms of reference lookahead | Default general-purpose SONIC controller for motion tracking, planning, teleoperation, and compatibility with existing deployments. G1 and teleoperation future-reference observations use `step5`. |
| **Low-latency teleoperation** | [`low_latency/`](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/low_latency) | 4 future frames at 20 ms spacing, approximately 80 ms of reference lookahead | Intended for more responsive whole-body teleoperation and VLA execution. G1 and teleoperation future-reference observations use `step1`. Use its encoder, decoder, and observation config together. |
| **SONIC v1.1** | [`sonic_v1_1/`](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/sonic_v1_1) | 10 future frames at 20 ms spacing, approximately 200 ms of reference lookahead | Uses robot-heading-normalized target orientation and was trained with wrist-pose augmentation. Intended for heading-stable whole-body teleoperation and SONIC-backed VLA policies that use this controller. G1 and teleoperation future-reference observations use `step5`; this is not the low-latency model. |

All three models use the SONIC universal-token controller, produce 64-dimensional latent motion tokens, run the controller at 50 Hz, and support SMPL pose, G1 motion reference, and teleoperation inputs. Deployment uses C++ and TensorRT; the PyTorch checkpoints support Isaac Lab evaluation and continued training.

The lookahead values describe the reference horizon presented to the controller. They are **not** measurements of total end-to-end teleoperation latency, which also includes sensing, networking, preprocessing, and inference. Model weights are covered by the [NVIDIA Open Model License](LICENSE).

### Released Files

| Model | Deployment files | PyTorch and configuration files |
|---|---|---|
| Default SONIC | `model_encoder.onnx`, `model_decoder.onnx`, `observation_config.yaml` | `sonic_release/last.pt`, `sonic_release/config.yaml` |
| Low-latency teleoperation | `low_latency/model_encoder.onnx`, `low_latency/model_decoder.onnx`, `low_latency/observation_config.yaml` | `low_latency/last.pt`, `low_latency/config.yaml`, `low_latency/model_config.yaml` |
| SONIC v1.1 | `sonic_v1_1/model_encoder.onnx`, `sonic_v1_1/model_decoder.onnx`, `sonic_v1_1/observation_config.yaml` | `sonic_v1_1/last.pt`, `sonic_v1_1/config.yaml`, `sonic_v1_1/model_config.yaml` |

The root [`config.json`](https://huggingface.co/nvidia/GEAR-SONIC/blob/main/config.json)
is the canonical release manifest for these variants and shared artifacts. The
official downloader fetches and validates it before downloading model files.

### Usage

Download the default model and planner:

```bash
python download_from_hf.py
```

Download the low-latency teleoperation model and planner:

```bash
python download_from_hf.py --low-latency
```

Download SONIC v1.1 and the planner:

```bash
python download_from_hf.py --sonic-v1-1
```

Run the default C++ deployment stack:

```bash
cd gear_sonic_deploy
./deploy.sh --input-type zmq_manager real
```

Run the low-latency C++ deployment stack:

```bash
cd gear_sonic_deploy
./deploy.sh \
    --cp policy/low_latency/model \
    --obs-config policy/low_latency/observation_config.yaml \
    --input-type zmq_manager \
    real
```

Run the SONIC v1.1 C++ deployment stack:

```bash
cd gear_sonic_deploy
./deploy.sh \
    --cp policy/sonic_v1_1/model \
    --obs-config policy/sonic_v1_1/observation_config.yaml \
    --input-type zmq_manager \
    --motor-kp-scale 4,10=1.5 \
    --motor-kd-scale 4,10=1.5 \
    real
```

This is the tested SONIC v1.1 deployment tuning. Hardware indices `4` and
`10` are the left and right ankle-pitch motors; increasing their control gains
improves whole-body stability and, in practice, wrist tracking. The flags are
opt-in and do not alter other checkpoints.

Run the default Python VLA launcher, which orchestrates the C++ controller and Python inference client:

```bash
python gear_sonic/scripts/launch_inference.py \
    --camera-host 192.168.123.164 \
    --prompt "pick up the cup"
```

For the low-latency model, add the matching deployment files:

```bash
python gear_sonic/scripts/launch_inference.py \
    --deploy-checkpoint policy/low_latency/model \
    --deploy-obs-config policy/low_latency/observation_config.yaml \
    --camera-host 192.168.123.164 \
    --prompt "pick up the cup"
```

For SONIC v1.1, use the matching model/config and gain tuning:

```bash
python gear_sonic/scripts/launch_inference.py \
    --deploy-checkpoint policy/sonic_v1_1/model \
    --deploy-obs-config policy/sonic_v1_1/observation_config.yaml \
    --deploy-motor-kp-scale 4,10=1.5 \
    --deploy-motor-kd-scale 4,10=1.5 \
    --camera-host 192.168.123.164 \
    --prompt "pick up the cup"
```

See [Downloading Model Checkpoints](docs/source/getting_started/download_models.md#sonic-v11-checkpoint) for Python checkpoint evaluation and additional deployment options. Test in simulation before using the checkpoint on a physical robot.


## VR Whole-Body Teleoperation

SONIC supports real-time whole-body teleoperation via PICO VR headset, enabling natural human-to-robot motion transfer for data collection and interactive control.

<div align="center">
  <img src="docs/source/_static/sonic_v1_1_demo.gif" width="800" alt="SONIC v1.1 whole-body teleoperation demo">
</div>

<p align="center"><em><strong>SONIC v1.1:</strong> Whole-body teleoperation mode with expressive wrist motion and dynamic movement.</em></p>

<div align="center">
  <img src="docs/source/_static/sonic_low_latency_demo.gif" width="640" alt="SONIC Low Latency whole-body teleoperation and ground pickup">
</div>

<p align="center"><em><strong>SONIC Low Latency:</strong> Whole-body teleoperation mode with a successful ground pickup.</em></p>

For PICO teleoperation, follow the [`VR Teleop Setup`](docs/source/getting_started/vr_teleop_setup.md). To use IsaacCapture 1.5, follow the [`Isaac Capture Setup`](docs/source/tutorials/isaac_teleop_publisher_setup.md) and launch the streamer with `--input-source isaac-teleop`.

<div align="center">
<table>
<tr>
<td align="center"><b>Walking</b></td>
<td align="center"><b>Running</b></td>
</tr>
<tr>
<td align="center"><img src="media/teleop_walking.gif" width="400"></td>
<td align="center"><img src="media/teleop_running.gif" width="400"></td>
</tr>
<tr>
<td align="center"><b>Sideways Movement</b></td>
<td align="center"><b>Kneeling</b></td>
</tr>
<tr>
<td align="center"><img src="media/teleop_sideways.gif" width="400"></td>
<td align="center"><img src="media/teleop_kneeling.gif" width="400"></td>
</tr>
<tr>
<td align="center"><b>Getting Up</b></td>
<td align="center"><b>Jumping</b></td>
</tr>
<tr>
<td align="center"><img src="media/teleop_getup.gif" width="400"></td>
<td align="center"><img src="media/teleop_jumping.gif" width="400"></td>
</tr>
<tr>
<td align="center"><b>Bimanual Manipulation</b></td>
<td align="center"><b>Object Hand-off</b></td>
</tr>
<tr>
<td align="center"><img src="media/teleop_bimanual.gif" width="400"></td>
<td align="center"><img src="media/teleop_switch_hands.gif" width="400"></td>
</tr>
</table>
</div>

## Kinematic Planner

SONIC includes a kinematic planner for real-time locomotion generation — choose a movement style, steer with keyboard/gamepad, and adjust speed and height on the fly.

<div align="center">
<table>
<tr>
<td align="center" colspan="2"><b>In-the-Wild Navigation</b></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="media/planner/planner_in_the_wild_navigation.gif" width="800"></td>
</tr>
<tr>
<td align="center"><b>Run</b></td>
<td align="center"><b>Happy</b></td>
</tr>
<tr>
<td align="center"><img src="media/planner/planner_run.gif" width="400"></td>
<td align="center"><img src="media/planner/planner_happy.gif" width="400"></td>
</tr>
<tr>
<td align="center"><b>Stealth</b></td>
<td align="center"><b>Injured</b></td>
</tr>
<tr>
<td align="center"><img src="media/planner/planner_stealth.gif" width="400"></td>
<td align="center"><img src="media/planner/planner_injured.gif" width="400"></td>
</tr>
<tr>
<td align="center"><b>Kneeling</b></td>
<td align="center"><b>Hand Crawling</b></td>
</tr>
<tr>
<td align="center"><img src="media/planner/planner_kneeling.gif" width="400"></td>
<td align="center"><img src="media/planner/planner_hand_crawling.gif" width="400"></td>
</tr>
<tr>
<td align="center"><b>Elbow Crawling</b></td>
<td align="center"><b>Boxing</b></td>
</tr>
<tr>
<td align="center"><img src="media/planner/planner_elbow_crawling.gif" width="400"></td>
<td align="center"><img src="media/planner/planner_boxing.gif" width="400"></td>
</tr>
</table>
</div>

## SONIC Training

SONIC can be trained from scratch on the [Bones-SEED](https://huggingface.co/datasets/bones-studio/seed)
motion capture dataset (142K+ motions, ~288 hours, Unitree G1 retargeted), or finetuned
from the released checkpoint on [Hugging Face](https://huggingface.co/nvidia/GEAR-SONIC).

### Quick start

```bash
# Install training dependencies (Isaac Lab must be installed separately — see docs)
pip install -e "gear_sonic/[training]"

# Download checkpoint + SMPL data from Hugging Face
pip install huggingface_hub
python download_from_hf.py --training

# Download Bones-SEED G1 CSVs from huggingface.co/datasets/bones-studio/seed, then convert and filter
python gear_sonic/data_process/convert_soma_csv_to_motion_lib.py \
    --input /path/to/bones_seed/g1/csv/ \
    --output data/motion_lib_bones_seed/robot --fps 30 --fps_source 120 --individual --num_workers 16
python gear_sonic/data_process/filter_and_copy_bones_data.py \
    --source data/motion_lib_bones_seed/robot --dest data/motion_lib_bones_seed/robot_filtered

# Finetune from released checkpoint (64+ GPUs recommended)
accelerate launch --num_processes=8 gear_sonic/train_agent_trl.py \
    +exp=manager/universal_token/all_modes/sonic_release \
    +checkpoint=sonic_release/last.pt \
    num_envs=4096 headless=True \
    ++manager_env.commands.motion.motion_lib_cfg.motion_file=data/motion_lib_bones_seed/robot_filtered \
    ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=data/smpl_filtered
```

Adaptive sampling is enabled by default and attributes failures to the motion
cursor tracked before environment reset.

For the full guide including multi-node training, evaluation, ONNX export, and SOMA encoder setup:
📖 [Installation (Training)](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/installation_training.html) |
[Training Guide](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training.html)


## TODOs

- [x] Release pretrained SONIC policy checkpoints
- [x] Open source C++ inference stack
- [x] Setup documentation
- [x] Open source teleoperation stack and demonstration scripts
- [x] Release training scripts and recipes for motion imitation and fine-tuning
- [x] Open source large-scale data collection workflows and fine-tuning VLA scripts. 
- [x] Publish additional preprocessed large-scale human motion datasets



## What's Included

This release includes:

- **`gear_sonic_deploy`**: C++ inference stack for deploying SONIC policies on real hardware
- **`gear_sonic`**: Full SONIC training stack — PPO training, data processing pipeline, and configuration system for training on Bones-SEED and custom motion datasets
- **`motionbricks`**: Preview release of the MotionBricks real-time latent generative stack — interactive G1 demo, pretrained checkpoints, synthetic training code, and motion-representation docs

### Setup

> **Git LFS required.** This repo contains large binary assets (meshes, ONNX
> models). Without Git LFS, you will get small pointer files instead of actual
> data, causing silent failures. Install Git LFS first if you don't have it:
> `sudo apt install git-lfs && git lfs install`
>
> MotionBricks pretrained checkpoints are skipped by default to avoid an extra
> ~2.2 GiB download during normal monorepo setup. MotionBricks GIFs and meshes
> still download normally. Fetch the checkpoints explicitly if you plan to run
> the MotionBricks demo.

```bash
git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git
cd GR00T-WholeBodyControl
git lfs pull

# Optional: fetch MotionBricks pretrained checkpoints.
git lfs pull --include="motionbricks/out/**" --exclude=""

# Verify your environment
python check_environment.py
```

### Which environment do I need?

| I want to... | Environment | How to install |
|---|---|---|
| **Train / finetune SONIC** | Isaac Lab's Python env | [Install Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html), then `pip install -e "gear_sonic/[training]"` |
| **Run MuJoCo simulation** | `.venv_sim` (auto-created) | `bash install_scripts/install_mujoco_sim.sh` |
| **VR teleoperation** | `.venv_teleop` (auto-created) | `bash install_scripts/install_pico.sh` |
| **Collect data** | `.venv_data_collection` (auto-created) | `bash install_scripts/install_data_collection.sh` |
| **Deploy on real robot** | C++ build | See [deployment docs](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/installation_deploy.html) |

Each use case has its own lightweight environment. The install scripts use `uv`
and create isolated venvs automatically — you don't need to manage them manually.
Training is the only one that requires Isaac Lab (installed separately).

## Documentation

📚 **[Full Documentation](https://nvlabs.github.io/GR00T-WholeBodyControl/)**

### Getting Started
- [Installation Guide](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/installation_deploy.html)
- [Quick Start](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/quickstart.html)
- [VR Teleoperation Setup](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/vr_teleop_setup.html)

### Tutorials
- [Keyboard Control](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/keyboard.html)
- [Gamepad Control](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/gamepad.html)
- [ZMQ Communication](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/zmq.html)
- [ZMQ Manager / PICO VR](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html)

### Training
- [Installation (Training)](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/installation_training.html)
- [Training Guide](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training.html)
- [Training Data](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training_data.html)

### Best Practices
- [Teleoperation](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/teleoperation.html)






---

## Citation

If you use GEAR-SONIC in your research, please cite:

```bibtex
@article{luo2025sonic,
    title={SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control},
    author={Luo, Zhengyi and Yuan, Ye and Wang, Tingwu and Li, Chenran and Chen, Sirui and Casta\~neda, Fernando and Cao, Zi-Ang and Li, Jiefeng and Minor, David and Ben, Qingwei and Da, Xingye and Ding, Runyu and Hogg, Cyrus and Song, Lina and Lim, Edy and Jeong, Eugene and He, Tairan and Xue, Haoru and Xiao, Wenli and Wang, Zi and Yuen, Simon and Kautz, Jan and Chang, Yan and Iqbal, Umar and Fan, Linxi and Zhu, Yuke},
    journal={arXiv preprint arXiv:2511.07820},
    year={2025}
}
```

---

## License

This project uses dual licensing:

- **Source Code**: Licensed under Apache License 2.0 - applies to all code, scripts, and software components in this repository
- **Model Weights**: Licensed under NVIDIA Open Model License - applies to all trained model checkpoints and weights

See [LICENSE](LICENSE) for the complete dual-license text.

Please review both licenses before using this project. The NVIDIA Open Model License permits commercial use with attribution and requires compliance with NVIDIA's Trustworthy AI terms.

All required legal documents, including the Apache 2.0 license, 3rd-party attributions, and DCO language, are consolidated in the /legal folder of this repository.

---

## Support

For questions and issues, please contact the GEAR WBC team at [gear-wbc@nvidia.com](mailto:gear-wbc@nvidia.com) to provide feedback! 

## MotionBricks

<p style="font-size: 1.2em;">
  <a href="https://nvlabs.github.io/motionbricks/"><strong>Project page</strong></a> |
  <a href="motionbricks/README.md"><strong>Subproject README</strong></a>
</p>

<div align="center">
  <img src="motionbricks/assets/gifs/teaser_animation.gif" width="400">
  <img src="motionbricks/assets/gifs/teaser_robotics.gif" width="400">
</div>

MotionBricks is a real-time generative framework that transforms interactive motion control for animation and robotics. It combines a large-scale latent backbone with intuitive "smart primitives" to deliver high-quality, zero-shot motion synthesis at 15,000 FPS — complementing the tracking-based GEAR-SONIC controllers in this repo.

This preview release ships an interactive G1 demo (keyboard-driven, MuJoCo viewer), pretrained checkpoints (VQVAE · pose · root), a synthetic training pipeline, and motion-representation docs. Its pretrained checkpoints are opt-in for monorepo clones; run `git lfs pull --include="motionbricks/out/**" --exclude=""` from the repo root before using the demo. A full release — fully embedded in the GEAR-SONIC pipeline — is targeted for approximately one month out. See [`motionbricks/README.md`](motionbricks/README.md) for setup, demo, and training instructions.

## Decoupled WBC

For the Decoupled WBC used in GR00T N1.5 and N1.6 models, please refer to the [Decoupled WBC documentation](docs/source/references/decoupled_wbc.md).


## Acknowledgments
We would like to acknowledge the following projects from which parts of the code in this repo are derived from:
- [Beyond Mimic](https://github.com/HybridRobotics/whole_body_tracking)
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
