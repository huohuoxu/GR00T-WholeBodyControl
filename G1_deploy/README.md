# G1_deploy — Unitree G1 EDU U8 Orin NX 机载端独立部署套件

本目录集中存放运行在 **宇树 G1 EDU U8 机载计算机（Jetson Orin NX, 默认 `192.168.123.164`）** 上的全部服务端代码、硬件固化脚本与 `systemd` 自启动配置，与 PC 端遥操/仿真代码完全解耦。

> **安全边界声明**：`g1_onboard_server.py` 仅负责 **强脑 Revo2 Touch 双手 RS-485 闭环** 与 **头部/双腕三摄采集**，绝不向 G1 本体 29 关节下发任何运控指令；开机/重启初始化全程 **只读、零电机运动（`DISARMED`）**。

---

## 目录结构

| 文件 | 运行位置 | 作用 |
| :--- | :---: | :--- |
| [`g1_onboard_server.py`](./g1_onboard_server.py) | G1 Orin | HTTP `:8765` 机载服务：Revo2 50 Hz P1–P6 触觉保压/防滑闭环 + 硬件触觉零漂校准 + 三摄稳定采集 |
| [`deploy_and_start_orin.sh`](./deploy_and_start_orin.sh) | PC | 一键从本目录 `scp` 同步至 Orin `/home/unitree/g1-bringup/`、安装 udev/自启或重启服务 |
| [`install_orin_autostart.sh`](./install_orin_autostart.sh) | G1 Orin | 一次性安装/卸载 `g1-onboard-teleop.service` 永久开机自启动（自动联动 udev 固化） |
| [`setup_orin_camera_udev.sh`](./setup_orin_camera_udev.sh) | G1 Orin | 按厂商 VID/PID + 序列号 + USB 接口号生成 `/etc/udev/rules.d/99-g1-cameras.rules` 并禁用 USB 休眠 |
| [`start_orin_teleop.sh`](./start_orin_teleop.sh) | G1 Orin | 前台手动启动与串口/相机节点自检脚本（用于排障） |
| [`config/99-g1-cameras.rules.example`](./config/99-g1-cameras.rules.example) | 参考模板 | Jetson Orin (Ubuntu 20.04 / systemd 245) 三摄 udev 持久化规则模板 |
| [`config/g1-onboard-teleop.service.example`](./config/g1-onboard-teleop.service.example) | 参考模板 | `systemd` 后台常驻服务单元模板 |

---

## 机载硬件清单与依赖环境

- **机载 Python 环境**：G1 Orin 预装 `/home/unitree/miniconda3/envs/g1-sdk311/bin/python`
  - 强脑 SDK：`/home/unitree/g1-bringup/brainco-hand-sdk/python`（`bc_stark_sdk 2.0.9`，`Revo2Touch` 固件 `1.0.22.U`）
  - 宇树 SDK2：`unitree_sdk2py`（启动时通过官方 `RobotStateClient.ServiceSwitch("video_hub_pc4", False)` 优雅释放 `/dev/video4`，**不修改任何 `/unitree/etc/` 系统文件**）
- **双强脑 Revo2 Touch 灵巧手**：
  - 按 sysfs 精确过滤 CH343 双串口 `1a86:55ec`（自动跳过机载无关 `1a86:55e7`）
  - 左手 `0x7E`、右手 `0x7F`，`460800` baud，6-DOF 归一化 `[0..1000]`（固件硬保护 `thumb_flex <= 500`）+ 5 指电容式三维触觉（法向力、切向力、自电容接近感知）
- **头部 + 双腕三摄固化映射（防重启漂移）**：
  - `/dev/g1_cam_head_rgb` → Intel RealSense D435i (`8086:0b3a`, YUYV, `848×480@30fps`, ~195 Mbps 抗 USB 断流 + 1.5s 帧停滞看门狗)
  - `/dev/g1_cam_left_wrist` → Abham `HHW001` (`1c45:6200`, MJPG `640×480@30fps`, 自动执行 `USBDEVFS_RESET` + V4L2 `EXPOSURE_AUTO=0` 修复冷启黑屏)
  - `/dev/g1_cam_right_wrist` → Abham `HHW002` (`1c45:6200`, MJPG `640×480@30fps`)

---

## 快速部署（在 PC 端执行）

确保 PC 有线网口直连 G1（PC `192.168.123.222` ↔ Orin `192.168.123.164`）：

```bash
# 首次部署：一键同步 + 固化三摄 udev + 安装 systemd 永久开机自启动
./G1_deploy/deploy_and_start_orin.sh --install-autostart

# 日常更新代码后：一键同步并重启后台服务（自动返回 /health JSON）
./G1_deploy/deploy_and_start_orin.sh

# 如需临时前台查看实时日志调试：
./G1_deploy/deploy_and_start_orin.sh --foreground

# 如需移除开机自启动：
./G1_deploy/deploy_and_start_orin.sh --uninstall-autostart
```

> 可通过环境变量覆盖目标主机：`ORIN_USER=unitree ORIN_HOST=192.168.123.164 ./G1_deploy/deploy_and_start_orin.sh`

---

## 机载 HTTP 接口（`http://192.168.123.164:8765`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /health` | 检查双手串口、触觉掩码 `0b11111` 与三摄实时状态及帧龄 |
| `GET /hand/state` | 读取 12 电机位置/电流/状态、10 指尖原始与去零漂法向力/切向力/接近值、循环频率与原语状态 |
| `GET /hand/primitives` | 列出全部 6 个分阶段原子抓取原语（`P1`–`P6`）及别名 |
| `POST /hand/primitive` | 下发单手或双手原语目标，由 Orin 50 Hz 闭环执行 `PRE_SHAPE → ENCLOSE → [PROBE] → FORCE_HOLD + SLIP_REFLEX → RELEASE` |
| `POST /hand/calibrate_touch` | 触发官方硬件触觉复位与零漂校准（`touch_sensor_reset` + `touch_sensor_calibrate`，`0x1F`），要求手指空载 |
| `POST /hand/command` | 纯位置兜底直控（6-DOF `[0..1000]` + 速度；调用时自动解除该侧原语闭环防冲突） |
| `GET /cameras/{head,left_wrist,right_wrist}.{jpg,mjpg}` | 单帧抓拍或零拷贝低延迟 MJPEG 流 |

### 常用维护与校验命令（PC 端直连测试，注意绕过本地代理）

```bash
# 1. 健康检查
curl --noproxy '*' -s http://192.168.123.164:8765/health | python3 -m json.tool

# 2. 读取双手位置与触觉（纯只读）
curl --noproxy '*' -s http://192.168.123.164:8765/hand/state | python3 -m json.tool

# 3. 硬件触觉零漂校准（请先确保双手空载张开）
curl --noproxy '*' -X POST http://192.168.123.164:8765/hand/calibrate_touch \
  -H 'Content-Type: application/json' -d '{"side":"both","open_first":true}'

# 4. 在 Orin 上查看后台服务日志
ssh unitree@192.168.123.164 "journalctl -u g1-onboard-teleop.service -n 40 --no-pager"
```
