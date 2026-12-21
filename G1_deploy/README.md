# G1_deploy — Unitree G1 EDU U8 Orin NX 机载端独立部署套件

Orin NX（默认 `192.168.123.164:8765`）同时提供 **Gemini 335 头部 RGB-D、左右腕彩色图和强脑 Revo2 Touch 双手接口**。PICO 看三路彩色图；需要深度的程序从同一服务取 RGB-D 快照，不再单独打开头摄。

> **只验证图像**：服务已运行时，直接到下方「PC 只读验收」，不用启动 PICO 手桥或 SONIC。部署会重启服务、重新初始化双手通信；请先固定机器人，确认双手空载、无人遥操作。服务不控制本体 29 关节，双手原语默认处于 `DISARMED`。

## 目录结构

| 文件 | 运行位置 | 作用 |
| :--- | :---: | :--- |
| [`g1_onboard_server.py`](./g1_onboard_server.py) | G1 Orin | HTTP `:8765` 机载服务：Revo2 50 Hz P1–P6 触觉保压/防滑闭环 + 硬件触觉零漂校准 + 三摄稳定采集 |
| [`check_camera_streams.py`](./check_camera_streams.py) | PC | 并发读取三路 MJPEG 和 RGB-D 快照，输出 JSON 验收报告，只发 GET |
| [`deploy_and_start_orin.sh`](./deploy_and_start_orin.sh) | PC | 一键从本目录 `scp` 同步至 Orin `/home/unitree/g1-bringup/`、安装 udev/自启或重启服务 |
| [`install_orin_autostart.sh`](./install_orin_autostart.sh) | G1 Orin | 一次性安装/卸载 `g1-onboard-teleop.service` 永久开机自启动（自动联动 udev 固化） |
| [`setup_orin_camera_udev.sh`](./setup_orin_camera_udev.sh) | G1 Orin | 设置 Gemini 335 权限、双腕固定软链，禁用这两类设备的 USB 自动休眠 |
| [`start_orin_teleop.sh`](./start_orin_teleop.sh) | G1 Orin | 前台手动启动与串口/相机节点自检脚本（用于排障） |
| [`config/99-g1-cameras.rules.example`](./config/99-g1-cameras.rules.example) | 参考模板 | Jetson Orin (Ubuntu 20.04 / systemd 245) 三摄 udev 持久化规则模板 |
| [`config/g1-onboard-teleop.service.example`](./config/g1-onboard-teleop.service.example) | 参考模板 | `systemd` 后台常驻服务单元模板 |

---

## Orin 环境与相机接线

- **头部**：接一台 Gemini 335（USB 3，`2bc5:0800`）。SDK 通过 V4L2 获取 YUYV 和 Y16，默认均为 `848×480@30fps`。按 VID/PID 精确选机，不依赖头部软链或固定的 `/dev/videoN`，不切换宇树视频服务。找不到或有多台匹配时会重试，不会改用其他头摄。
- **双腕**：Abham UVC（`1c45:6200`），左 `HHW001` → `/dev/g1_cam_left_wrist`，右 `HHW002` → `/dev/g1_cam_right_wrist`。优先使用软链，备用路径为对应的 `/dev/v4l/by-id/`。硬件规格为 MJPG `640×480@30fps`；默认锁定恒定 30 fps（关闭 `V4L2_CID_EXPOSURE_AUTO_PRIORITY` 动态降帧并启用双缓冲采集与室内增益补偿；如需极暗环境允许降帧可传 `--wrist-dynamic-fps`）。
- **双手**：沿用 `/home/unitree/g1-bringup/brainco-hand-sdk/python`（`bc_stark_sdk 2.0.9`，Revo2Touch 固件 `1.0.22.U`）。CH343 双串口 `1a86:55ec`，左 `0x7E`、右 `0x7F`，`460800` baud。6-DOF 位置范围 `[0..1000]`，`thumb_flex <= 500`。

在 **Orin** 上检查现有 `g1-sdk311`，无需再建相机环境。实测组合为 aarch64、Python 3.11、NumPy 1.26.4、OpenCV 4.11.0.86、`pyorbbecsdk2==2.1.3`。安装包名带 `2`，导入名不带。

```bash
lsusb -d 2bc5:0800
PY=/home/unitree/miniconda3/envs/g1-sdk311/bin/python
"$PY" -c 'import cv2, numpy, pyorbbecsdk; from importlib.metadata import version; print(cv2.__version__, numpy.__version__, version("pyorbbecsdk2"))'
```

仅当 NumPy、OpenCV 和原有手部环境已就绪而缺少相机 SDK 时，在同一终端补装，再复查导入：

```bash
"$PY" -m pip install --only-binary=:all: --no-deps 'pyorbbecsdk2==2.1.3'
```

离线安装可将包名替换为本地 `cp311`、`aarch64` 对应的 wheel 路径。`--no-deps` 用于保留机载环境现有版本；SDK 声明的 `av`、`open3d`、`pygame`、`pynput` 在此精简环境下可能被 `pip check` 报缺，当前机载采集路径未用到它们。PC 端 PICO 编码仍需 PyAV。

## PC 部署

从仓库根目录执行。默认目标为 `unitree@192.168.123.164`（可设 `ORIN_USER`、`ORIN_HOST`），要求已有 `/home/unitree/g1-bringup/` 和上面的环境。**按情况选一条**：

```bash
# 首次安装，或需要切回默认三摄模式：同步代码、写 udev 和 systemd、启用并重启
./G1_deploy/deploy_and_start_orin.sh --install-autostart

# 现有自启已是 --hands-only --tri-cameras：迁移相机规则，保留现有 unit 并重启
./G1_deploy/deploy_and_start_orin.sh --setup-udev

# 已迁移后的日常更新：同步并重启已启用的服务，无自启则前台启动；不重写 udev
./G1_deploy/deploy_and_start_orin.sh
```

- `--setup-udev` 和 `--install-autostart` 都会覆盖 `/etc/udev/rules.d/99-g1-cameras.rules`。新规则为 Gemini 335 的 USB 和视频节点授予 `video` 组读写权限（`0660`），只给双腕创建软链。前台用户需有 `video` 和 `dialout` 组权限。
- `--foreground` 临时停止后台服务，前台运行至 Ctrl+C；结束后需手动恢复后台服务。`--uninstall-autostart` 停用并移除服务。
- 使用 `--install-autostart` 或 `--foreground` 时可选模式：`--tri-cameras`（默认，双手 + 头部 RGB-D + 双腕）、`--head-only`（双手 + 头部彩色，无深度与双腕）、`--no-camera`（仅双手，不需要相机 SDK）。普通重启沿用已安装的模式。

## PC 只读验收

在有 NumPy 和 OpenCV 的 PC 环境中运行。保持三路镜头无遮挡，双手原语处于 `DISARMED`，关闭其他直接占用相机设备的采集程序。**HTTP 服务启动不代表相机就绪**。

```bash
curl --noproxy '*' -fsS http://192.168.123.164:8765/health | python3 -m json.tool
python G1_deploy/check_camera_streams.py --base http://192.168.123.164:8765 --seconds 30
```

1. 默认三摄模式下，检查 `cameras.head_source` 为 `gemini335`，`head_rgb_ready`、`head_depth_ready`、`left_wrist_ready`、`right_wrist_ready` 均为 `true`，且 `ages_sec` 中的帧龄较小。
2. 验收脚本针对默认分辨率，前后检查双手状态，同时解码三路 MJPEG，约每 0.5 秒取一份快照。成功返回 `"ok":true`、退出码 0；失败查看 `errors`。关注各路 `fps`、`max_gap_ms`、快照 `max_skew_us` 和深度无效像素比例 `zero_frac_min_med_max`。
3. 本分支一次 30 秒有线实测：头部 29.99 fps，左/右腕 13.06/13.45 fps，60 份深度快照均可解码，最大头部时间差 158 µs。这是 Orin 到 PC 的采集结果，不是头显帧率或测距精度。

若 `head_stream_tag` 长时间为 `reconnecting:gemini335`，在 Orin 上检查 SDK 导入、设备数量、USB 连接、权限和设备占用。头部帧超过 1 秒不再提供旧图；连续 3 秒没有新帧会尝试重连。

## RGB-D 快照

`GET /cameras/snapshot` 返回 JSON。取同一响应中的 `ego_view_jpg_b64`（校正后彩色 JPEG）与 `ego_depth_png_b64`（单通道 16 位 PNG）。深度已对齐到彩色图，单位 **毫米**，0 无效；用 `cv2.IMREAD_UNCHANGED` 解码，不要再次做 D2C。无新鲜头部图像时相应图像字段为空字符串。

- `head_K` 是当前彩色流的 3×3 内参矩阵，由 SDK 提供。不要套用其他分辨率的内参；它也不包含相机到躯干的安装外参。
- `head_seq` 标识头部帧对，`head_rgb_timestamp_us` 与 `head_depth_timestamp_us` 为设备时间（µs），差值超过 20 ms 的帧对被丢弃。`timestamp` 是服务端组装快照的时间（秒）。
- `left_wrist_jpg_b64` 与 `right_wrist_jpg_b64` 为最新双腕图（640×480），不与头部硬同步。为降低图传带宽，双腕 `.jpg` 和 `.mjpg` 接口输出 320×240。
- PICO 的 `auto` 模式识别到 Gemini 335 后，在预热或重连时仍使用 Orin。真机可指定 `--fpv-source orin` 避免启动时误选 DDS。仅做相机验收时不要启动手桥。

## 机载 HTTP 接口（`http://192.168.123.164:8765`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /health` | 检查双手串口、触觉掩码 `0b11111` 与三摄实时状态及帧龄 |
| `GET /hand/state` | 读取 12 电机位置/电流/状态、10 指尖原始与去零漂法向力/切向力/接近值、循环频率与原语状态 |
| `GET /hand/primitives` | 列出全部 6 个分阶段原子抓取原语（`P1`–`P6`）及别名 |
| `POST /hand/primitive` | 下发单手或双手原语目标，由 Orin 50 Hz 闭环执行 `PRE_SHAPE → ENCLOSE → [PROBE] → FORCE_HOLD + SLIP_REFLEX → RELEASE` |
| `POST /hand/calibrate_touch` | 触发官方硬件触觉复位与零漂校准（`touch_sensor_reset` + `touch_sensor_calibrate`，`0x1F`），要求手指空载 |
| `POST /hand/command` | 纯位置兜底直控（6-DOF `[0..1000]` + 速度；调用时自动解除该侧原语闭环防冲突） |
| `GET /cameras/{head,left_wrist,right_wrist}.{jpg,mjpg}` | 彩色 JPEG 单帧或 MJPEG 流 |
| `GET /cameras/snapshot` | 头部 RGB-D 帧对、内参与两路腕部彩色图 |

### 其他维护命令（PC 端，按需单独执行）

```bash
# 只读：查看双手状态和后台服务日志
curl --noproxy '*' -fsS http://192.168.123.164:8765/hand/state | python3 -m json.tool
ssh unitree@192.168.123.164 "journalctl -u g1-onboard-teleop.service -n 40 --no-pager"
```

**手部校准会发出张手指令，图传验收无需执行。** 仅在确认双手空载、可以安全张开时使用：

```bash
curl --noproxy '*' -X POST http://192.168.123.164:8765/hand/calibrate_touch \
  -H 'Content-Type: application/json' -d '{"side":"both","open_first":true}'
```
