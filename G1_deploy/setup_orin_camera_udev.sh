#!/usr/bin/env bash
# ==============================================================================
# G1 Orin 摄像头厂商+序列号强制持久化映射安装脚本 (udev 规则)
# 在 G1 Orin (192.168.123.164) 上运行一次即可永久生效（重启、热插拔都不乱！）:
#   bash /home/unitree/g1-bringup/setup_orin_camera_udev.sh
#
# 自动探测实际接入设备的 USB 厂商(idVendor)、产品(idProduct)、序列号(serial/product)
# 及接口号(bInterfaceNumber)，写入 /etc/udev/rules.d/99-g1-cameras.rules，生成固定软链：
#   - /dev/g1_cam_head_rgb     -> 头部 Intel RealSense D435i (8086:0b3a) RGB YUYV 节点
#   - /dev/g1_cam_left_wrist   -> 左腕 Abham HHW001 主捕获节点
#   - /dev/g1_cam_right_wrist  -> 右腕 Abham HHW002 主捕获节点
# ==============================================================================
set -euo pipefail

RULE_FILE="/etc/udev/rules.d/99-g1-cameras.rules"
TMP_RULES="/tmp/99-g1-cameras.rules.generated"

echo "=================================================================="
echo "  G1 Orin 三摄 udev 厂商+序列号强制映射安装程序"
echo "=================================================================="

python3 - "$TMP_RULES" <<'PY'
import fcntl
import glob
import os
import struct
import subprocess
import sys

out_path = sys.argv[1]

def read_sys(path: str) -> str:
    try:
        return open(path, "r", encoding="utf-8", errors="ignore").read().rstrip("\r\n")
    except OSError:
        return ""

def read_udev_props(dev: str) -> dict:
    props = {}
    try:
        out = subprocess.check_output(
            ["udevadm", "info", "--query=property", f"--name={dev}"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()
    except Exception:
        pass
    return props

def inspect_video_node(sys_v: str) -> dict:
    dev = "/dev/" + os.path.basename(sys_v)
    real = os.path.realpath(sys_v)
    idx = read_sys(os.path.join(sys_v, "index")).strip()
    props = read_udev_props(dev)

    parts = real.split("/")
    usb_dev_dir = ""
    usb_if_dir = ""
    for i in range(len(parts), 1, -1):
        cand = "/".join(parts[:i])
        if not usb_if_dir and os.path.isfile(os.path.join(cand, "bInterfaceNumber")):
            usb_if_dir = cand
        if not usb_dev_dir and os.path.isfile(os.path.join(cand, "idVendor")) and os.path.isfile(os.path.join(cand, "idProduct")):
            usb_dev_dir = cand
            break
    vid = (props.get("ID_USB_VENDOR_ID") or (read_sys(os.path.join(usb_dev_dir, "idVendor")) if usb_dev_dir else "")).strip().lower()
    pid = (props.get("ID_USB_MODEL_ID") or (read_sys(os.path.join(usb_dev_dir, "idProduct")) if usb_dev_dir else "")).strip().lower()
    serial = read_sys(os.path.join(usb_dev_dir, "serial")) if usb_dev_dir else ""
    product = read_sys(os.path.join(usb_dev_dir, "product")) if usb_dev_dir else ""
    manuf = read_sys(os.path.join(usb_dev_dir, "manufacturer")) if usb_dev_dir else ""
    ifnum = (props.get("ID_USB_INTERFACE_NUM") or (read_sys(os.path.join(usb_if_dir, "bInterfaceNumber")) if usb_if_dir else "")).strip()
    id_serial = props.get("ID_SERIAL", "")
    v4l_caps = props.get("ID_V4L_CAPABILITIES", "")

    # Check if this node supports YUYV (distinguishes RealSense D435i RGB from Depth/IR)
    has_yuyv = False
    vidioc_enum_fmt = 0xC0405602
    try:
        fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
        try:
            for fmt_idx in range(8):
                buf = bytearray(struct.pack("=II32sI20s", fmt_idx, 1, b"", 0, b""))
                try:
                    fcntl.ioctl(fd, vidioc_enum_fmt, buf)
                except OSError:
                    break
                _, _, _, _, pixfmt, _ = struct.unpack("=III32sI16s", buf)
                if struct.pack("<I", pixfmt).decode("latin1", "replace") == "YUYV":
                    has_yuyv = True
                    break
        finally:
            os.close(fd)
    except OSError:
        pass

    return {
        "dev": dev,
        "index": idx,
        "vid": vid,
        "pid": pid,
        "serial": serial,
        "product": product,
        "manuf": manuf,
        "ifnum": ifnum,
        "id_serial": id_serial,
        "v4l_caps": v4l_caps,
        "props": props,
        "has_yuyv": has_yuyv,
    }

nodes = [inspect_video_node(p) for p in sorted(glob.glob("/sys/class/video4linux/video*"))]

# Map by-id symlinks for HHW001 / HHW002 exact lookup
by_id_map = {}
for link in glob.glob("/dev/v4l/by-id/*"):
    by_id_map[os.path.basename(link)] = os.path.realpath(link)

head_node = None
left_node = None
right_node = None

for n in nodes:
    if n["vid"] == "8086" and n["pid"] == "0b3a" and n["has_yuyv"]:
        head_node = n
        break

for name, target in sorted(by_id_map.items()):
    if "HHW001" in name and name.endswith("video-index0"):
        left_node = next((n for n in nodes if n["dev"] == target), None)
    if "HHW002" in name and name.endswith("video-index0"):
        right_node = next((n for n in nodes if n["dev"] == target), None)

# Fallback match by ID_SERIAL / serial / product if by-id wasn't populated
if left_node is None:
    left_node = next(
        (n for n in nodes if ("HHW001" in n["id_serial"] or "HHW001" in n["serial"] or "HHW001" in n["product"]) and n["index"] == "0"),
        None,
    )
if right_node is None:
    right_node = next(
        (n for n in nodes if ("HHW002" in n["id_serial"] or "HHW002" in n["serial"] or "HHW002" in n["product"]) and n["index"] == "0"),
        None,
    )

def build_rule(n: dict, symlink: str, comment: str) -> str:
    props = n["props"]
    parts = [
        'SUBSYSTEM=="video4linux"',
        'KERNEL=="video*"',
        # ATTRS{idVendor}/ATTRS{idProduct} work across ALL Ubuntu/systemd versions (20.04/22.04/24.04)
        # unlike ENV{ID_USB_VENDOR_ID} which does not exist on Ubuntu 20.04 (systemd 245 on Jetson Orin)!
        f'ATTRS{{idVendor}}=="{n["vid"]}"',
        f'ATTRS{{idProduct}}=="{n["pid"]}"',
    ]
    if props.get("ID_SERIAL"):
        parts.append(f'ENV{{ID_SERIAL}}=="{props["ID_SERIAL"]}"')
    else:
        if n["serial"]:
            parts.append(f'ATTRS{{serial}}=="{n["serial"]}"')
        if n["product"]:
            parts.append(f'ATTRS{{product}}=="{n["product"]}"')

    # Only emit ENV{...} keys that are actually populated by udev on this OS!
    if props.get("ID_USB_INTERFACE_NUM"):
        parts.append(f'ENV{{ID_USB_INTERFACE_NUM}}=="{props["ID_USB_INTERFACE_NUM"]}"')
    elif props.get("ID_PATH") and ":1." in props["ID_PATH"]:
        if_suffix = props["ID_PATH"].rsplit(":1.", 1)[1]
        parts.append(f'ENV{{ID_PATH}}=="*:1.{if_suffix}"')

    if n["index"] != "":
        parts.append(f'ATTR{{index}}=="{n["index"]}"')
    if ":capture:" in props.get("ID_V4L_CAPABILITIES", ""):
        parts.append('ENV{ID_V4L_CAPABILITIES}=="*:capture:*"')
    parts.append('MODE="0666"')
    parts.append(f'SYMLINK+="{symlink}"')
    return (
        f"# {comment} (当前探测节点: {n['dev']}, vid:pid={n['vid']}:{n['pid']}, "
        f"ifnum={n['ifnum']}, idx={n['index']}, ID_SERIAL={props.get('ID_SERIAL') or n['serial'] or n['product']})\n"
        + ", ".join(parts)
        + "\n"
    )

lines = [
    "# Auto-generated by setup_orin_camera_udev.sh — Unitree G1 EDU U8 3-Camera Vendor/Serial Pinning\n",
    "# Compatible with Ubuntu 20.04 (Jetson Orin systemd 245) and 22.04/24.04.\n",
    "# Ensures Head D435i RGB (ifnum+index), Left Wrist (HHW001), and Right Wrist (HHW002) never swap across reboots/hotplugs.\n\n",
]

found_any = False
for label, node, sym in [
    ("头部 RealSense D435i RGB (YUYV)", head_node, "g1_cam_head_rgb"),
    ("左手腕相机 Abham HHW001", left_node, "g1_cam_left_wrist"),
    ("右手腕相机 Abham HHW002", right_node, "g1_cam_right_wrist"),
]:
    if node is not None:
        found_any = True
        print(
            f"  [FOUND] {label}: {node['dev']} | vid={node['vid']} pid={node['pid']} "
            f"ifnum={node['ifnum']} idx={node['index']} ID_SERIAL='{node['id_serial']}'"
        )
        lines.append(build_rule(node, sym, label))
        lines.append("\n")
    elif sym == "g1_cam_head_rgb":
        # Even if D435i is momentarily offline on USB during setup, install the universal Intel D435i
        # RGB interface-3 rule so /dev/g1_cam_head_rgb binds automatically as soon as D435i reconnects/reboots!
        print(f"  [WARN ] 当前未在 V4L2 探测到 {label}（将写入通用 Intel 8086:0b3a 接口3 预置规则，D435i 上线即自动生效）")
        lines.append(
            "# 头部 RealSense D435i RGB (通用预置规则: Intel 8086:0b3a USB Interface 3, index=0 = RGB YUYV)\n"
            'SUBSYSTEM=="video4linux", KERNEL=="video*", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0b3a", '
            'ENV{ID_PATH}=="*:1.3", ATTR{index}=="0", MODE="0666", SYMLINK+="g1_cam_head_rgb"\n\n'
        )
        found_any = True
    else:
        print(f"  [MISS ] 未检测到 {label}（请确认 USB 已插好）")

if not found_any:
    print("[ERROR] 未探测到任何 G1 摄像头，中止写入规则！", file=sys.stderr)
    sys.exit(1)

# Permanently disable Linux USB autosuspend for Head D435i (8086:0b3a) and Abham Wrist Cameras (1c45:6200)
# to prevent spurious USB resets / re-enumerations during walking or teleoperation!
lines.append(
    "# Disable USB autosuspend for G1 cameras (prevents USB resets on Jetson Orin)\n"
    'ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="8086", ATTR{idProduct}=="0b3a", '
    'TEST=="power/control", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"\n'
    'ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="1c45", ATTR{idProduct}=="6200", '
    'TEST=="power/control", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"\n'
)

with open(out_path, "w", encoding="utf-8") as f:
    f.writelines(lines)
print(f"\n已生成规则预览 ({out_path}):")
print("-" * 66)
print("".join(lines).strip())
print("-" * 66)
PY

echo "[udev] 正在安装规则到 $RULE_FILE 并触发立即生效（需要 sudo 密码）..."
sudo cp "$TMP_RULES" "$RULE_FILE"
sudo chmod 644 "$RULE_FILE"
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=8086 --attr-match=idProduct=0b3a 2>/dev/null || true
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=1c45 --attr-match=idProduct=6200 2>/dev/null || true
sudo udevadm settle --timeout=5 2>/dev/null || sleep 1

echo ""
echo "[udev] ✅ 映射结果验证 (ls -la /dev/g1_cam_*):"
if ! ls -la /dev/g1_cam_* 2>/dev/null; then
    echo "[WARN] 未生成 /dev/g1_cam_*，以下为 /dev/video0 的 udev 属性供排查："
    udevadm info --query=property --name=/dev/video0 2>/dev/null | grep -E '^(ID_|SUBSYSTEM|DEVNAME)' || true
fi

echo ""
echo "[USB ] 当前挂载的相机 USB 设备 (lsusb):"
lsusb 2>/dev/null | grep -iE '8086|1c45|realsense|abham|intel|video|camera' || true
echo ""
echo "[USB ] 近期 USB/UVC 内核日志 (dmesg 末 12 行，便于确认有无供电/线束复位):"
dmesg 2>/dev/null | grep -iE '8086|0b3a|realsense|uvcvideo|xhci.*reset|over-current|disconnect' | tail -n 12 || true

# 顺便检查是否撞上了被 videohub_pc4 占用的 /dev/video4
echo ""
for sym in /dev/g1_cam_head_rgb /dev/g1_cam_left_wrist /dev/g1_cam_right_wrist; do
    if [ -e "$sym" ]; then
        target="$(readlink -f "$sym")"
        if [ "$target" = "/dev/video4" ] && ps -eo args | grep -q '[v]ideohub_pc4.*/dev/video4'; then
            echo "[NOTE] $sym 当前物理节点为 /dev/video4（正被宇树 videohub_pc4 占用）。"
            echo "       udev 已锁定它的身份不会与其他相机混串；如需同时读它，热插拔该 USB 或重启一次即可避开 video4。"
        fi
    fi
done
