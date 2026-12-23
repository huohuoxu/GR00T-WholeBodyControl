# G1 EDU U8 + Revo2 真机遥操 VLA 数据采集控制台 (`vla_data_collector`)

本目录提供面向 **Unitree G1 EDU U8（29-DoF 全身）+ BrainCo Revo2 Touch（12-DoF 五指触觉手）+ 三摄（头部 Gemini 335 + 左右腕掌内相机）** 的**纯旁路、零运控侵入**真机遥操数据采集与在线入库系统。

采集完成后无需离线二次转换，本地即刻产出与 **`OpenHLM` 双 Action Expert（34D 全身 + 12D 灵巧手 = 46D）** 训练管线 100% 对齐的 **LeRobot `v2.1`** 数据集，并支持经跳板机限速或批间全速同步到远端训练服务器（`.150`）。

---

## 1. 模块功能与目录结构

| 文件 | 作用说明 |
| :--- | :--- |
| `web_console.py` + `static/index.html` | 本地浏览器控制台（默认 `http://127.0.0.1:8088`，零外部 CDN），提供三摄实时画面、开始/停止/丢弃/入库状态机、目标路径配置及同步队列监控 |
| `streams.py` | 纯只读多源采集线程：`OrinCameraHub`（单连接拉取 Orin `:8765/cameras/*.mjpg` 并本地转发预览）、`SonicDebugSubscriber`（只读订阅 `ZMQ :5557 g1_debug`）、`Revo2TelemetryPoller`（40 Hz 读取 Orin `:8765/hand/state` 与 `:5562/status`）、`EpisodeRecorder30Hz`（30 Hz 同步录制与质量体检） |
| `layout_46d.py` | 与 `OpenHLM` `brainco_layout.py` 逐位对齐的 46D 状态/动作打包、四元数 `wxyz → [roll, pitch, yaw_vel]`、抓握开合度代理（剔除 `thumb_aux`）、`lookahead=1` 全身目标构建及 `224×224` PIL Bilinear 补边（**双腕严格保持 `0°` 原始朝向**） |
| `lerobot_v21_writer.py` | $O(1)$ 增量 **LeRobot `v2.1`** 写入器（默认内嵌高质量 JPEG `q=92`，单条 30 s 分集约 `20~25 MB`，兼容与既有 PNG 分集混读），同时将原始全量传感器侧车（含 `last_action`、`body_q_target`、10 通道触觉与电流）分离保存至 `raw/<name>/npz/` |
| `remote_uploader.py` | 支持单跳或双跳（`.172 → .150`）的异步 SFTP/SSH 同步器，内置**软件带宽限速**（默认 `1.5 MB/s` 防挤占 PICO Wi-Fi）、**原子替换**（`.tmp → rename`）及**防覆盖保护**（阻止空本地新设备误覆盖远端已有分集） |
| `tests/test_collector_pipeline.py` | 46D 映射、LeRobot `v2.1` 混合写入与防覆盖保护单元测试 |

---

## 2. 运行环境与依赖安装

### 2.1 Python 环境要求
- **Python 3.10 ~ 3.11**（推荐直接复用仓库的 `.venv_sim`、`.venv_teleop` 或 `conda` 的 `sonic` 环境，无需单独新建环境）。
- 完整依赖包清单：
  - **基础遥操与视觉包**（若本机已跑通本仓库仿真/遥操则通常已具备）：`numpy==1.26.4`、`scipy`、`opencv-python`、`pyzmq`、`msgpack`、`msgpack-numpy`
  - **采集控制台新增轻量包（3 个）**：
    - `pyarrow<20`（**重要**：必须限定 `<20`，例如 `19.0.1`，因 `pyarrow>=20` 要求 NumPy 2.0+，会与 `numpy 1.26.4` 冲突）
    - `pillow`（PIL Bilinear `resize_with_pad` 与 JPEG/PNG 编码）
    - `paramiko`（双跳 SFTP/SSH 上传 `.150`）

### 2.2 一键安装依赖命令

在仓库根目录 `/path/to/GR00T-WholeBodyControl` 下按你本机使用的环境任选其一执行：

```bash
# 方式 A：使用仓库自带 uv 虚拟环境 .venv_sim（推荐）
uv pip install --python .venv_sim/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "pyarrow<20" pillow paramiko "numpy==1.26.4"

# 方式 B：使用已有 conda 环境（如 conda activate sonic）
conda activate sonic
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "pyarrow<20" pillow paramiko opencv-python pyzmq msgpack msgpack-numpy scipy
```

> **如果本机还需要直连 PICO 4 Ultra 头显做完整 VR 遥操**，除上述 3 个采集包外，还需确保本机已具备：
> 1. **XRoboToolkit PC Service**（系统 `.deb` 安装包，装完存在 `/opt/apps/roboticsservice/runService.sh`，详见 [docs/source/getting_started/vr_teleop_setup.md](../../docs/source/getting_started/vr_teleop_setup.md)）；
> 2. **`xrobotoolkit_sdk`**（从 `external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64` 编译装入同一 Python 环境）；
> 3. **`av`（PyAV）**：`uv pip install --python .venv_sim/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple av "numpy==1.26.4"`（供 `pico_g1_fpv_streamer.py` 三摄推流使用）。

### 2.3 安装验证

```bash
# 1. 验证全部依赖可正常导入
.venv_sim/bin/python -c "import cv2, zmq, msgpack, msgpack_numpy, scipy, PIL, pyarrow, paramiko; print('ALL DEPS OK, pyarrow=', pyarrow.__version__)"

# 2. 运行采集管线单元测试（预期全部 OK）
.venv_sim/bin/python -m unittest -v g1_edu_u8/vla_data_collector/tests/test_collector_pipeline.py
```

---

## 3. 硬件与网络前置条件

1. **有线直连 G1**：本机有线网卡配置静态 IP `192.168.123.222/24`（与 G1 本体 `192.168.123.161` 及 Orin NX `192.168.123.164` 互通）；
2. **Orin 机载服务在线**：`http://192.168.123.164:8765/health` 返回 `"ok": true` 且三摄与双 Revo2 手就绪；
3. **SONIC 运控在线（真实采数时）**：运行 `./g1_edu_u8/scripts/start_pc_sonic_control.sh` 后，C++ `g1_deploy_onnx_ref` 会自动在本地 `tcp://127.0.0.1:5557` 广播 50 Hz `g1_debug`；
4. **远端训练服连通（同步 `.150` 时）**：Wi-Fi/办公网可达跳板机 `172.17.27.172` 与训练服 `172.17.27.150`（若直连可将网页中的跳板机栏留空）。会话密码仅驻留进程内存，绝不写盘或提交至 Git。

---

## 4. 完整运行流程（三终端启动 → 遥操采数 → 安全停机）

完整真机遥操采数需在仓库根目录依次打开 **3 个独立终端**（先起旁路控制台与外设栈，确认头显画面与双手正常后再起 SONIC 运控）：

### 4.1 三终端启动命令（按顺序执行）

```bash
# ------------------------------------------------------------------
# 终端 1：启动 VLA 数据采集控制台（纯旁路只读，不动机器人任何电机）
# ------------------------------------------------------------------
cd /path/to/GR00T-WholeBodyControl
./g1_edu_u8/scripts/start_vla_data_console.sh
```
- **作用**：以低 CPU/IO 优先级（`ionice -c 2 -n 7 nice -n 12`）启动本地 Web 控制台并打开 `http://127.0.0.1:8088`。
- **操作**：在网页确认三摄画面正常、核对 `.150` 入库路径与任务 Prompt、输入本次会话密码并点击 **「🔌 测试 .150 连接」** 确认绿灯（若为新机器往 `.150` 旧数据集续采，此时先点 **「⬇ 拉取 .150 元数据续采」**）。

```bash
# ------------------------------------------------------------------
# 终端 2：启动 PICO 遥操外设全家桶（非运控：RoboticsService + 三摄 FPV + 动捕 + Revo2 手桥）
# ------------------------------------------------------------------
cd /path/to/GR00T-WholeBodyControl
./g1_edu_u8/scripts/start_pc_teleop_stack.sh --auto-calibrate-touch
```
- **作用**：拉起 `RoboticsServiceProcess (:60061)`、`pico_g1_fpv_streamer (:13579)`、`pico_manager_thread_server (:5556)` 及 `pico_revo2_hand_bridge (:5562)`（`--auto-calibrate-touch` 会在双手空载时自动完成指尖触觉零漂校准；如不需要可省略该参数）。
- **操作**：戴上 PICO 4 Ultra + 2 脚踝 + 1 腰部追踪器，打开头显内 **XRoboToolkit** 连入本机 Wi-Fi IP（Status 显示 `WORKING`，勾选 `Head` / `Controller` / `Send` / `Full body`；视频流选 `PICO4U → Listen`），并试捏左右手柄 Grip/Trigger 确认双强脑手同步张合正常。

```bash
# ------------------------------------------------------------------
# 终端 3（独立前台窗口）：启动 SONIC 29-DOF 真机全身运控
# ------------------------------------------------------------------
cd /path/to/GR00T-WholeBodyControl
./g1_edu_u8/scripts/start_pc_sonic_control.sh
```
- **作用**：启动 C++ `g1_deploy_onnx_ref` 接管 29 自由度全身控制，同时以 50 Hz 在 `ZMQ :5557 (g1_debug)` 向采集控制台广播全身关节与姿态。
- **操作**：
  1. 确认龙门吊绳、周围清空 ≥ 2 m、宇树物理遥控器（`L2 + B` 强切阻尼兜底）均就位后按 **`Enter`** 启动，网页顶部 `SONIC :5557` 变为绿色 `50Hz`；
  2. 遥操员摆校准姿（直立、上臂贴身、前臂 90° 前平举、掌心相对），按 **`A + B + X + Y`** 起机站稳进入 `PLANNER`；
  3. 双臂对齐机器人当前姿态后按 **`A + X`** 切入 **`POSE`** 全身跟随（随时按 `A + X` 可切回 `PLANNER` 站立/摇杆行走，按左手 `Menu` 可暂停/恢复）。

> **安全铁律**：运行期间保持**终端 3**位于前台，**严禁对终端 3 按 `Ctrl+C`**；任何异常立刻在终端 3 按字母 **`o`** 软阻尼退出，或按物理遥控器 **`L2 + B`**。

### 4.2 逐轮采数与 `.150` 批量上传
1. **遥操采数（避免 Wi-Fi 争抢）**：保持网页默认的**「不勾选边采边自动上传」**，每轮按快捷键操作：
   - **`Space`**：开始 30 Hz 同步采集（画面框变红并计时计帧）；
   - **`S`**：停止采集并查看自动体检报告与首/中/末三摄缩略图；
   - **`Enter`**：`💾 本地极速入库`（`< 1 s` 写完本机 `vla_datasets/`，零 Wi-Fi 占用）；失败轮次按 **`Backspace`** 丢弃。
2. **批间上传 `.150`**：每采完 10~20 条遥操员休息或停机时，点击网页右侧 **「⚡ 全速批量上传（休息时用）」**（或边采边用 **「🔄 限速同步待传」** 按 `1.5 MB/s` 慢速上传）。

### 4.3 安全停机顺序（严格逆序）
1. 安全员拉紧龙门吊绳托稳 G1 → 在**终端 3** 按字母 **`o`** 软阻尼退出 SONIC（或手柄按 `A + B + X + Y`）；
2. 在网页确认所有分集已同步到 `.150`（或点一次 **「⚡ 全速批量上传」** 传完） → 在**终端 1** 按 `Ctrl+C` 关闭采集控制台；
3. 在**终端 2** 按一次 `Ctrl+C`，脚本自动将双强脑手归位自然全张开后退出，最后摘下头显。

---

## 5. 多设备协作续采须知（防覆盖机制）

当**另一台新电脑**拉取仓库后，本地 `vla_datasets/` 为空（从 0 开始计数）：
- 若要向 `.150` 上**已存在的同名数据集**继续追加分集：开采前**务必先点击网页的「⬇ 拉取 .150 元数据续采」**，同步 `meta/{info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl}` 后再采集，新分集会自动接着远端最新编号往后顺延；
- 或者直接把 `repo_id` 改成新名字（如 `g1_brainco_data/g1_brainco_real_task2_46`）写入独立目录；
- **内置防覆盖保护**：若忘记拉取元数据或换名就尝试上传，`remote_uploader.py` 会在上传前检查远端 `meta/info.json` 与目标 `.parquet` 文件，一旦发现**远端分集数多于本地**或**目标分集文件在远端已存在**，将直接拦截本次上传并在界面报错提示，防止覆盖远端历史数据。
