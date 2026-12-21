# Unitree G1 EDU U8 + 强脑 BrainCo Revo2（触觉版）仿真与实机联调指南

本目录（`g1_edu_u8/`）是团队在官方 **NVIDIA GEAR-SONIC (`GR00T-WholeBodyControl`)** 基座之上，针对 **宇树 G1 EDU U8（29 自由度 `rev_1_0` 机身 + 强脑 Revo2 触觉版五指灵巧手）** 构建的增量扩展包，统一管理 **本地 MuJoCo 仿真** 与 **后续实机联调**。

### 相对原版 SONIC 仓库的新增内容
在保持原版 SONIC 核心代码兼容的基础上，本仓库主要新增了两部分：
- **强脑官方子模块（`external_dependencies/`）**：通过 Git Submodule 引入强脑官方灵巧手模型包 `revo2_description` 与强脑适配宇树 G1 的实机控制仓库 `unitree-g1-brainco-hand`；
- **G1 EDU U8 适配与联调扩展（`g1_edu_u8/` 及对应仿真模型配置）**：补充银灰机身与强脑五指手 MuJoCo 仿真模型、灵巧手独立调试代码以及仿真/实机联调文档。

---

## 一、整体架构与控制权边界

| 控制自由度 / 模块 | 本地 MuJoCo 仿真 (`sim`) | G1 EDU U8 实机联调 (`real`) | 说明 |
| :--- | :--- | :--- | :--- |
| **全身 29 关节**<br>（双腿 12 + 腰 3 + 双臂 14） | `gear_sonic_deploy` C++<br>（CycloneDDS `lo`） | `gear_sonic_deploy` C++<br>（CycloneDDS `<实机网卡>`） | **100% 原生 SONIC 控制**，`rt/lowcmd` & `rt/lowstate` |
| **灵巧手 12 主动关节 + 10 指尖触觉**<br>（单手 6 主动驱 11 关节 + 5 触觉垫） | MuJoCo 内置 `Revo2HandZmqBridge`<br>（ZMQ `tcp://127.0.0.1:5560`） | Orin NX `:8765` HTTP 服务或子模块 `ros2_stark_ws` 节点<br>（腕部双 RS-485 `/dev/ttyUSB0,1`） | 上层统一调用 `g1_edu_u8.revo2_hand.Revo2HandController(backend="sim"\|"orin"\|"real")` 或 `UnifiedHandClient` |

### 灵巧手 6 通道标准顺序（仿真与实机 Stark SDK 100% 对齐）
| 通道索引 | 名称 | 对应 URDF 关节 | 弧度范围 (`rad`) | 实机 Stark 千分比 (`uint16`) | 欠驱动联动远端指节 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| `0` | `thumb_flex` | `*_thumb_proximal_joint`（拇指屈伸） | `0 ~ 1.04720` | `0 ~ 1000` | `*_thumb_distal_joint` (`×1.0945`) |
| `1` | `thumb_aux` | `*_thumb_metacarpal_joint`（拇指外展） | `0 ~ 1.55334` | `0 ~ 1000` | — |
| `2` | `index` | `*_index_proximal_joint`（食指屈伸） | `0 ~ 1.41000` | `0 ~ 1000` | `*_index_distal_joint` (`×1.1310`) |
| `3` | `middle` | `*_middle_proximal_joint`（中指屈伸） | `0 ~ 1.41000` | `0 ~ 1000` | `*_middle_distal_joint` (`×1.2670`) |
| `4` | `ring` | `*_ring_proximal_joint`（无名指屈伸） | `0 ~ 1.41000` | `0 ~ 1000` | `*_ring_distal_joint` (`×1.2520`) |
| `5` | `pinky` | `*_pinky_proximal_joint`（小指屈伸） | `0 ~ 1.41000` | `0 ~ 1000` | `*_pinky_distal_joint` (`×1.2710`) |

---

## 二、先按官方 SONIC 流程配好基座环境（新电脑首次执行）

拉取仓库后，**先按官方主仓库 [README.md](../README.md) 配好原版 SONIC 的仿真环境、权重与 C++ 编译**：

```bash
# 1. 克隆仓库并拉取主库 Git LFS 机身网格
git clone --recurse-submodules https://github.com/huohuoxu/GR00T-WholeBodyControl.git
cd GR00T-WholeBodyControl
git lfs pull

# 2. 运行官方脚本创建 MuJoCo 仿真虚拟环境 (.venv_sim)
bash install_scripts/install_mujoco_sim.sh

# 3. 下载官方 SONIC 部署 ONNX 策略与 Planner 权重 (被 .gitignore 忽略，不随 Git 分发)
source .venv_sim/bin/activate
pip install huggingface_hub
python download_from_hf.py                             # 默认必选: Default SONIC (policy/release/) + Planner (planner_sonic.onnx)
# 可选/推荐（每套约 88MB，加 --no-planner 跳过规划器重复下载，方便后续遥操或 VLA 切换策略）:
python download_from_hf.py --low-latency --no-planner  # Low-latency 策略 (policy/low_latency/)
python download_from_hf.py --sonic-v1-1  --no-planner  # SONIC v1.1 策略  (policy/sonic_v1_1/)

# 4. 编译官方 C++ 部署推理程序 (需本机已装好 CUDA / TensorRT / ONNXRuntime，可参考 gear_sonic_deploy/scripts/install_deps.sh)
cd gear_sonic_deploy
just build   # 或: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
cd ..
```

> **⚠️ 权重下载与 TensorRT 编译避坑提醒**：
> 1. **仿真与实机部署完全不需要 `.pt` 权重**：`.pt`（单个约 2 GB+）仅用于 **Isaac Lab 继续训练 / 微调**，本地 MuJoCo 仿真与实机 C++ 部署只用 `.onnx`（及本机编译出的 `.trt`）。后续若在训练服务器上确需下载 `.pt`，需显式传 `--training` 并**切记同时加上 `--no-smpl`**（例如 `python download_from_hf.py --training --no-smpl --output-dir models`），否则默认会连带拉取约 **30 GB** 的 SMPL 动作训练数据集。
> 2. **`*.trt` 引擎严禁跨显卡拷贝**：`.trt` 与本机显卡架构强绑定，必须在各自电脑首次运行时自动生成。
> 3. **首次编译 `.trt` 防爆内存（重要）**：上面 `just build` 只编译 C++ 可执行程序，不会生成 `.trt`；`.trt` 引擎是在**首次运行 `g1_deploy_onnx_ref` 时**自动由 `.onnx` 编译生成的。由于官方源码 `g1_deploy_onnx_ref.cpp` 实际默认 `plannerFp16 = false`（按 FP32 编译 739 MB 的 `planner_sonic.onnx`，且官方 `deploy.sh` 未传 `--planner-precision 16`），在 16 GB 内存 / 8 GB 显存笔记本上直接跑 `bash deploy.sh` 极易爆内存卡死。**正确操作**：首次编译前**先不要打开 MuJoCo 窗口**，直接单独执行一遍**下文“三、本地设备仿真测试 → 测试 1 → 终端 2”中已带上 `--planner-precision 16` 的 `g1_deploy_onnx_ref` 命令**，等终端编译完 3 个 `.trt` 缓存后退出，之后再开多终端联调即可秒级加载。

---

## 三、本地设备仿真测试

基座环境配好后，建议按顺序在本机完成以下两项 MuJoCo 仿真测试：先验证 **纯 SONIC 官方默认仿真（G1 29 关节控制）** 跑通，再验证 **G1（ 29 关节 ） + 强脑 Revo2 触觉灵巧手（ 左右各 6 关节，共 12 关节 ）** 联调。

---

### 测试 1：纯 SONIC 官方仿真测试（验证 基座环境与 G1 29关节全身运控 ）

此测试使用  SONIC 官方默认三指手机器人模型（`scene_43dof.xml`），只开 **两个终端**，用于确认 `.venv_sim`、ONNX 权重、C++ 推理程序及本机 FP16 `.trt` 缓存均已正常工作。

#### 终端 1：启动官方默认 MuJoCo 仿真器
```bash
source .venv_sim/bin/activate
python gear_sonic/scripts/run_sim_loop.py
```

#### 终端 2：启动 SONIC C++ 29 关节全身运控（键盘 WASD 行走）
```bash
cd gear_sonic_deploy
./target/release/g1_deploy_onnx_ref \
  lo \
  policy/release/model_decoder.onnx \
  reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --planner-precision 16 \
  --input-type keyboard \
  --disable-crc-check
```
*(如需切换 `low_latency` 或 `sonic_v1_1` 策略，直接将上面三个 `policy/release/...` 路径替换为对应策略目录即可。)*

#### 启动后的按键操作顺序
1. 在 **终端 2** 按 **`]`**（右方括号）：启动 SONIC 闭环控制进入站立姿态；
2. 点击 **MuJoCo 仿真窗口** 按 **`9`**：松开虚拟吊带，让机器人双脚落地站稳；
3. 切回 **终端 2** 按 **`Enter`（回车键）**：激活 Planner 实时运动规划模式；
4. 按 **`W` / `A` / `S` / `D`** 控制前后左右行走，**`Q` / `E`** 控制转向（按 **字母 `O`** 键退出控制）。

---

### 测试 2：G1（银灰机身）+ 强脑 Revo2 仿真调试

确认测试 1 跑通后，**无需往 `.venv_sim` 安装任何额外 Python 包**，先运行一行增量配置脚本同步两个强脑子模块并校验 48 个 Revo2 网格软链接：

```bash
bash g1_edu_u8/setup_revo2.sh
```

随后开启 **三终端联调**（验证 29 自由度全身行走与 12 主动自由度五指手 + 10 指尖触觉传感器并行可用）：

#### 终端 1：启动 G1 EDU U8（银灰机身 + Revo2 触觉五指手）MuJoCo 仿真器
```bash
source .venv_sim/bin/activate
python gear_sonic/scripts/run_sim_loop.py --wbc-version edu_u8_revo2
```

#### 终端 2：启动 SONIC C++ 29 关节全身运控（与测试 1 完全相同的原生指令）
```bash
cd gear_sonic_deploy
./target/release/g1_deploy_onnx_ref \
  lo \
  policy/release/model_decoder.onnx \
  reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --planner-precision 16 \
  --input-type keyboard \
  --disable-crc-check
```
*(按键操作与测试 1 一致：`]` 进入站立 → MuJoCo 窗口 `9` 松吊带落地 → 终端 2 `Enter` 激活规划器 → `WASD / QE` 行走转向，字母 `O` 退出。)*

#### 终端 3：独立调试强脑 Revo2 五指手与 10 指尖触觉传感器
```bash
# 模式 A：自动演示（张开 -> 单指依次波浪 -> 拇指食指对捏触发触觉力 -> 握拳 -> 张开）
.venv_sim/bin/python g1_edu_u8/scripts/control_hands.py --backend sim --mode demo

# 模式 B：实时交互终端（支持边走路边发 pinch / fist / ok / point / left fist / 1000 both ... / status）
.venv_sim/bin/python g1_edu_u8/scripts/control_hands.py --backend sim --mode interactive
```

---

## 四、后续实机部署文档导航

完成上述本地仿真测试后，即已验证 **G1 EDU U8（29 自由度机身 + 强脑 Revo2 触觉五指手）** 在当前框架下仿真闭环可用。实机部署按“**先纯 29 自由度身体上机、再叠加灵巧手联调**”拆分为两份独立文档：

| 阶段 | 文档 | 适用范围 |
| :---: | :--- | :--- |
| **机载端独立部署** | [G1_deploy/README.md](../G1_deploy/README.md) | **G1 Orin NX (`192.168.123.164`) 独立机载服务**：50 Hz P1–P6 触觉闭环、硬件校准、Gemini 335 RGB-D 与双腕图传验收、udev 和 `systemd` 开机自启 |
| **PC 遥操与图传** | [项目主 README](../README.md) | **PICO 4 Ultra + 三摄 VR 图传 + Revo2 热切换**：`start_pc_teleop_stack.sh` 与 `start_pc_sonic_control.sh` 一键联调 |
| **实机阶段 A** | [01_实机_PC本机推理网线直连_G1_29自由度_无灵巧手.md](./docs/01_G1_29自由度_无灵巧手_实机.md) | **PC 本机推理 + 网线直连 G1**：仅验证 29 关节全身控制（无灵巧手，风险最小） |
| **实机阶段 B** | [02_实机_PC本机推理网线直连_G1_29自由度_带强脑Revo2灵巧手.md](./docs/02_G1_29自由度_带强脑Revo2灵巧手_实机.md) | **PC 本机推理 + 网线直连 G1**：在 29 关节跑稳基础上，叠加腕部双 485 强脑 Revo2 触觉灵巧手联调 |
