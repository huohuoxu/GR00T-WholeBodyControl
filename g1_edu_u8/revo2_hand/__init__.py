"""Unified Sim-to-Real SDK for BrainCo Revo2 Tactile 5-Finger Hands on Unitree G1 EDU U8."""

from g1_edu_u8.revo2_hand.constants import (
    FINGER_NAMES,
    JOINT_LABELS,
    LEFT_SLAVE_ID,
    PRESET_POSES_RAD,
    RIGHT_SLAVE_ID,
    UPPER_LIMITS_RAD,
    rad_to_stark1000,
    stark1000_to_rad,
)
from g1_edu_u8.revo2_hand.primitives import (
    PRIMITIVE_SPECS,
    PRIMITIVE_ALIASES,
    resolve_primitive_name,
    list_primitives_payload,
    HandPrimitiveStateMachine,
    SimHandPrimitiveController,
)
from g1_edu_u8.revo2_hand.controller import Revo2HandController
from g1_edu_u8.revo2_hand.unified_client import UnifiedHandClient

__all__ = [
    "PRIMITIVE_SPECS",
    "PRIMITIVE_ALIASES",
    "resolve_primitive_name",
    "list_primitives_payload",
    "HandPrimitiveStateMachine",
    "SimHandPrimitiveController",
    "FINGER_NAMES",
    "JOINT_LABELS",
    "LEFT_SLAVE_ID",
    "RIGHT_SLAVE_ID",
    "UPPER_LIMITS_RAD",
    "PRESET_POSES_RAD",
    "rad_to_stark1000",
    "stark1000_to_rad",
    "Revo2HandController",
    "UnifiedHandClient",
]
