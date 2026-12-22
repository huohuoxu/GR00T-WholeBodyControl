#!/usr/bin/env bash
# ==============================================================================
# 一键永久关闭本机 Wi-Fi 省电休眠（解决 PICO 4 Ultra 无线 RTT 120~315ms 剧烈抖动）
# 用法:
#   sudo ./g1_edu_u8/scripts/disable_wifi_powersave.sh
#   sudo ./g1_edu_u8/scripts/disable_wifi_powersave.sh --pico-ip 192.168.50.105
# ==============================================================================
set -euo pipefail

PICO_IP="192.168.50.105"
RELOAD_DRIVER=1

while [ $# -gt 0 ]; do
    case "$1" in
        --pico-ip) PICO_IP="$2"; shift 2 ;;
        --no-reload) RELOAD_DRIVER=0; shift ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            exit 1
            ;;
    esac
done

if [ "$(id -u)" -ne 0 ]; then
    echo "[ERROR] 请使用 sudo 运行此脚本：" >&2
    echo "        sudo $0 $*" >&2
    exit 1
fi

echo "=== 1. 关闭 NetworkManager 全局 Wi-Fi 省电 (wifi.powersave = 2) ==="
cat >/etc/NetworkManager/conf.d/default-wifi-powersave-on.conf <<'EOF'
[connection]
wifi.powersave = 2
EOF
echo "[OK] 已更新 /etc/NetworkManager/conf.d/default-wifi-powersave-on.conf"

# 同步关闭当前活跃无线连接的省电属性
ACTIVE_WIFI_CONN=$(nmcli -t -f NAME,TYPE connection show --active 2>/dev/null | awk -F: '$2=="802-11-wireless"{print $1; exit}' || true)
if [ -n "$ACTIVE_WIFI_CONN" ]; then
    nmcli connection modify "$ACTIVE_WIFI_CONN" 802-11-wireless.powersave 2
    echo "[OK] 已关闭当前 Wi-Fi 连接 [$ACTIVE_WIFI_CONN] 的 powersave"
fi

echo "=== 2. 禁用 Realtek rtw89 无线网卡驱动省电与 PCIe ASPM 休眠 ==="
if [ -d /sys/module/rtw89_core ]; then
    cat >/etc/modprobe.d/rtw89-low-latency.conf <<'EOF'
# Disable Wi-Fi power-save & PCIe ASPM L1 sleep for low-latency VR teleoperation
options rtw89_core disable_ps_mode=Y
options rtw89_pci disable_aspm_l1=Y disable_aspm_l1ss=Y disable_clkreq=Y
EOF
    echo "[OK] 已写入 /etc/modprobe.d/rtw89-low-latency.conf"
    if [ "$RELOAD_DRIVER" -eq 1 ]; then
        echo "[Info] 正在热重载 rtw89_pci 驱动并重启 NetworkManager（Wi-Fi 将短暂重连 ~3 秒）..."
        modprobe -r rtw89_pci rtw89_core 2>/dev/null || true
        sleep 0.5
        modprobe rtw89_pci
    fi
else
    echo "[Info] 未检测到 rtw89_core 模块，跳过 Realtek 驱动参数。"
fi

echo "=== 3. 重载 NetworkManager 使配置立即生效 ==="
systemctl restart NetworkManager
sleep 3.0

echo "=== 4. 生效验收 ==="
if [ -f /sys/module/rtw89_core/parameters/disable_ps_mode ]; then
    echo "  rtw89_core disable_ps_mode = $(cat /sys/module/rtw89_core/parameters/disable_ps_mode)"
    echo "  rtw89_pci  disable_aspm_l1 = $(cat /sys/module/rtw89_pci/parameters/disable_aspm_l1 2>/dev/null || echo n/a)"
fi
if [ -n "$ACTIVE_WIFI_CONN" ]; then
    echo "  NM [$ACTIVE_WIFI_CONN] powersave = $(nmcli -g 802-11-wireless.powersave connection show "$ACTIVE_WIFI_CONN" 2>/dev/null || echo n/a)"
fi

if [ -n "$PICO_IP" ]; then
    echo "=== 5. 实测当前到 PICO ($PICO_IP) 的无线延迟 ==="
    ping -c 10 -i 0.2 -W 1 "$PICO_IP" | tail -n 3 || echo "[WARN] 暂未 ping 通 $PICO_IP（请确认头显未休眠）"
fi
