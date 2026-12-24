"""Real-robot G1 EDU U8 + BrainCo Revo2 closed-loop VLA inference bridge and 3-camera Web Console."""

from __future__ import annotations

DEFAULT_INFER_CONSOLE_HOST = "127.0.0.1"
DEFAULT_INFER_CONSOLE_PORT = 8090

DEFAULT_VLA_HOST = "172.17.27.150"
DEFAULT_VLA_PORT = 8012
DEFAULT_LOCAL_TUNNEL_PORT = 18012

DEFAULT_JUMP_HOST = "172.17.27.172"
DEFAULT_JUMP_PORT = 22
DEFAULT_JUMP_USER = "daji"
DEFAULT_REMOTE_USER = "LLM1"
DEFAULT_REMOTE_PORT = 22

DEFAULT_SONIC_CMD_PORT = 5556
DEFAULT_SONIC_DEBUG_HOST = "127.0.0.1"
DEFAULT_SONIC_DEBUG_PORT = 5557

DEFAULT_ORIN_HOST = "192.168.123.164"
DEFAULT_ORIN_PORT = 8765

DEFAULT_TASK_PROMPT = "Pick up the bottle on the table and place it on the plate."

# Timing & Safety Defaults
VLA_CHUNK_FPS = 30.0
VLA_ACTION_HORIZON = 50
SONIC_CONTROL_HZ = 50.0
HAND_CONTROL_HZ = 30.0

DEFAULT_REPLAN_INTERVAL_S = 0.50     # Query fresh 50-step chunk every 0.50s (15 steps @ 30Hz)
DEFAULT_ENTRY_RAMP_S = 1.50          # Smooth 1.5s cosine blend from measured standing pose into VLA
DEFAULT_CHUNK_BLEND_S = 0.16         # Smooth 0.16s (8 ticks @ 50Hz) cross-fade when RTC is OFF
DEFAULT_RTC_POST_BLEND_S = 0.04      # Tiny 0.04s (2 ticks @ 50Hz) anti-jitter fade when RTC is ON
DEFAULT_MAX_JOINT_VEL_RAD_S = 2.20   # Per-joint velocity hard safety clamp (rad/s)
DEFAULT_MAX_YAW_VEL_RAD_S = 0.80     # Root yaw velocity clamp (rad/s)
DEFAULT_HAND_SPEED_1000 = 420        # Revo2 motor speed [50..1000]

# Inference & Real-Time Chunking (RTC) Defaults
DEFAULT_DENOISE_STEPS = 10           # Flow-matching Euler steps (hot-adjustable 1..20 in Web UI)
DEFAULT_IMAGE_TRANSPORT = "jpeg"     # "jpeg" (Q95 ~42KB, fast) | "raw" (uncompressed ~441KB)
DEFAULT_JPEG_QUALITY = 95
DEFAULT_RTC_ENABLED = True
DEFAULT_RTC_INFERENCE_DELAY = 0      # 0 = auto from live EMA latency (+1 safety frame)
DEFAULT_RTC_EXECUTION_HORIZON = 0    # 0 = auto from replan_interval_s * 30Hz
DEFAULT_RTC_MAX_GUIDANCE_WEIGHT = 5.0
