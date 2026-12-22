"""Real-robot G1 EDU U8 + BrainCo Revo2 teleoperation data collection console for OpenHLM 46-D VLA fine-tuning."""

from __future__ import annotations

DEFAULT_ORIN_HOST = "192.168.123.164"
DEFAULT_ORIN_PORT = 8765
DEFAULT_SONIC_ZMQ_HOST = "127.0.0.1"
DEFAULT_SONIC_ZMQ_PORT = 5557
DEFAULT_HAND_BRIDGE_HOST = "127.0.0.1"
DEFAULT_HAND_BRIDGE_PORT = 5562

DEFAULT_CONSOLE_HOST = "127.0.0.1"
DEFAULT_CONSOLE_PORT = 8088

DEFAULT_REMOTE_HOST = "172.17.27.150"
DEFAULT_REMOTE_PORT = 22
DEFAULT_REMOTE_USER = "LLM1"
DEFAULT_JUMP_HOST = "172.17.27.172"
DEFAULT_JUMP_PORT = 22
DEFAULT_JUMP_USER = "daji"

# Aligned with /home/LLM1/xuyan/my_project/G1/OpenHLM/.env.local on .150
DEFAULT_REMOTE_PROJECT_DATA_ROOT = "/data/nvme/LLM1/xuyan/G1_OpenHLM"
DEFAULT_REMOTE_LEROBOT_HOME = "/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/lerobot"
DEFAULT_REMOTE_RAW_ROOT = "/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/raw"
DEFAULT_REPO_ID = "g1_brainco_data/g1_brainco_real_teleop46"
DEFAULT_TASK_PROMPT = "Pick up the bottle on the table and place it on the plate."
DEFAULT_FPS = 30


def derive_raw_dataset_name(repo_id: str) -> str:
    """Derive a clean short directory name under `datasets/raw/` from a LeRobot `repo_id`.

    Examples:
        "g1_brainco_data/g1_brainco_real_teleop46" -> "real_teleop46"
        "g1_brainco_data/real_shelf_pick46"        -> "real_shelf_pick46"
    """
    leaf = str(repo_id or "").strip().strip("/").split("/")[-1]
    if leaf.startswith("g1_brainco_") and len(leaf) > len("g1_brainco_"):
        leaf = leaf[len("g1_brainco_") :]
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in leaf)
    return safe or "real_teleop46"
