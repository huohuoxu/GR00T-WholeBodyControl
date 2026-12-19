#!/usr/bin/env bash
# 在 Orin 上运行：bash /home/unitree/g1-bringup/setup_orin_camera_udev.sh
# 不打开摄像头；未接入的设备也会在下次插入时应用规则。
set -euo pipefail

RULE_FILE="/etc/udev/rules.d/99-g1-cameras.rules"
TMP_RULES="$(mktemp)"
trap 'rm -f -- "$TMP_RULES"' EXIT

# 部署时只需同步脚本。此处与 config/99-g1-cameras.rules.example 保持一致。
cat > "$TMP_RULES" <<'RULES'
# Unitree G1 Orin NX — installed by setup_orin_camera_udev.sh.
# Gemini 335: pyorbbecsdk selects the USB device, then opens color/depth via V4L2.
ACTION=="add|change", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{idVendor}=="2bc5", ATTR{idProduct}=="0800", GROUP="video", MODE="0660"
SUBSYSTEM=="video4linux", KERNEL=="video*", ATTRS{idVendor}=="2bc5", ATTRS{idProduct}=="0800", GROUP="video", MODE="0660"

# Abham wrists: bind only the known capture nodes, regardless of enumeration order.
SUBSYSTEM=="video4linux", KERNEL=="video*", ATTRS{idVendor}=="1c45", ATTRS{idProduct}=="6200", ENV{ID_SERIAL}=="Abham_Abham_Image_HHW001", ENV{ID_USB_INTERFACE_NUM}=="00", ATTR{index}=="0", ENV{ID_V4L_CAPABILITIES}=="*:capture:*", MODE="0666", SYMLINK+="g1_cam_left_wrist"
SUBSYSTEM=="video4linux", KERNEL=="video*", ATTRS{idVendor}=="1c45", ATTRS{idProduct}=="6200", ENV{ID_SERIAL}=="Abham_Abham_Image_HHW002", ENV{ID_USB_INTERFACE_NUM}=="00", ATTR{index}=="0", ENV{ID_V4L_CAPABILITIES}=="*:capture:*", MODE="0666", SYMLINK+="g1_cam_right_wrist"

# Disable USB autosuspend for Gemini 335 and Abham wrists.
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="2bc5", ATTR{idProduct}=="0800", TEST=="power/control", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="1c45", ATTR{idProduct}=="6200", TEST=="power/control", ATTR{power/control}="on", ATTR{power/autosuspend}="-1"
RULES

echo "[udev] 安装 Gemini 335 访问权限、双腕软链和 USB 电源规则：$RULE_FILE"
sudo install -o root -g root -m 0644 "$TMP_RULES" "$RULE_FILE"
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=2bc5 --attr-match=idProduct=0800
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=1c45 --attr-match=idProduct=6200
sudo udevadm trigger --subsystem-match=video4linux
sudo udevadm settle --timeout=5

echo "[udev] 头部由 SDK 按 USB 2bc5:0800 选择，运行用户需在 video 组中。"
for wrist in /dev/g1_cam_left_wrist /dev/g1_cam_right_wrist; do
    if [[ -e "$wrist" ]]; then
        echo "[udev] $wrist -> $(readlink -f "$wrist")"
    else
        echo "[WARN] 未发现 $wrist，请检查腕部相机连接或序列号。"
    fi
done
