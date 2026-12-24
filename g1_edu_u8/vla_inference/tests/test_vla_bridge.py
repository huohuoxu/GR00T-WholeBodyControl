"""Unit tests for 46D -> SONIC Protocol v1 IsaacLab permutation, 30Hz->50Hz resampling,
Revo2 safety clamping, and OpenPI msgpack_numpy serialization.
"""

from __future__ import annotations

import json
import unittest

import numpy as np

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE, pack_pose_message
from g1_edu_u8.vla_data_collector.layout_46d import assemble_frame_46_from_mujoco29, quat_wxyz_to_euler_xyz
from g1_edu_u8.vla_inference.openpi_client import packb_numpy, unpackb_numpy
from g1_edu_u8.vla_inference.sonic_revo2_bridge import (
    ISAACLAB_TO_MUJOCO_IDX,
    MUJOCO_TO_ISAACLAB_IDX,
    encode_rgb224_jpeg,
    euler_xyz_to_quat_wxyz,
    extract_rtc_prefix_30hz,
    interpolate_chunk_30hz,
    sanitize_revo2_6dof_1000,
    unpack_action46_to_mujoco,
)


class TestVLABridgeContracts(unittest.TestCase):
    def test_mujoco_isaaclab_permutations_are_exact_inverses(self) -> None:
        ident = np.arange(29, dtype=np.int64)
        np.testing.assert_array_equal(MUJOCO_TO_ISAACLAB_IDX[ISAACLAB_TO_MUJOCO_IDX], ident)
        np.testing.assert_array_equal(ISAACLAB_TO_MUJOCO_IDX[MUJOCO_TO_ISAACLAB_IDX], ident)

        # Simulate: MuJoCo 29D -> 46D VLA -> unpack -> permute to IsaacLab -> C++ reads via isaaclab_to_mujoco
        q_mujoco = (np.arange(29, dtype=np.float32) - 14.0) * 0.07
        root_3 = np.array([0.04, -0.06, 0.35], dtype=np.float32)
        hand_12 = np.linspace(0.0, 0.9, 12, dtype=np.float32)

        vec_46 = assemble_frame_46_from_mujoco29(q_mujoco, root_3, hand_12)
        q_unpacked, r_unpacked, h_unpacked = unpack_action46_to_mujoco(vec_46)
        np.testing.assert_allclose(q_unpacked, q_mujoco, atol=1e-6)
        np.testing.assert_allclose(r_unpacked, root_3, atol=1e-6)
        np.testing.assert_allclose(h_unpacked, hand_12, atol=1e-6)

        q_sent_isaac = q_unpacked[MUJOCO_TO_ISAACLAB_IDX]
        q_cpp_mujoco = q_sent_isaac[ISAACLAB_TO_MUJOCO_IDX]
        np.testing.assert_allclose(q_cpp_mujoco, q_mujoco, atol=1e-6)

    def test_chunk_interpolation_30hz_to_50hz(self) -> None:
        # Linear ramp chunk: frame k has value k across all 46 dims
        chunk = np.arange(50, dtype=np.float32)[:, None] * np.ones((1, 46), dtype=np.float32)
        np.testing.assert_allclose(interpolate_chunk_30hz(chunk, 0.0), np.zeros(46))
        np.testing.assert_allclose(interpolate_chunk_30hz(chunk, 0.50), np.full(46, 15.0), atol=1e-5)
        np.testing.assert_allclose(interpolate_chunk_30hz(chunk, 1.0 / 60.0), np.full(46, 0.5), atol=1e-5)
        np.testing.assert_allclose(interpolate_chunk_30hz(chunk, 5.0), np.full(46, 49.0), atol=1e-5)

    def test_revo2_safety_clamp_thumb_flex_500(self) -> None:
        cmd = sanitize_revo2_6dof_1000(np.array([0.92, 0.86, 0.012, 0.88, 1.2, -0.1], dtype=np.float32))
        self.assertEqual(cmd, [500, 860, 0, 880, 1000, 0])

    def test_euler_quat_wxyz_roundtrip_and_zmq_v1_packet(self) -> None:
        q_wxyz = euler_xyz_to_quat_wxyz(0.11, -0.14, 0.72)
        self.assertEqual(q_wxyz.shape, (4,))
        eul = quat_wxyz_to_euler_xyz(q_wxyz)
        np.testing.assert_allclose(eul, [0.11, -0.14, 0.72], atol=1e-5)

        pkt = pack_pose_message(
            {
                "joint_pos": np.zeros((5, 29), dtype=np.float32),
                "joint_vel": np.zeros((5, 29), dtype=np.float32),
                "body_quat_w": np.tile(q_wxyz[None, :], (5, 1)),
                "frame_index": np.arange(10, 15, dtype=np.int64),
            },
            topic="pose",
            version=1,
        )
        self.assertTrue(pkt.startswith(b"pose"))
        hdr_raw = pkt[4 : 4 + HEADER_SIZE].rstrip(b"\x00").decode("utf-8")
        hdr = json.loads(hdr_raw)
        self.assertEqual(hdr["v"], 1)
        self.assertEqual([f["name"] for f in hdr["fields"]], ["joint_pos", "joint_vel", "body_quat_w", "frame_index"])
        expected_payload_bytes = (5 * 29 * 4) + (5 * 29 * 4) + (5 * 4 * 4) + (5 * 8)
        self.assertEqual(len(pkt), 4 + HEADER_SIZE + expected_payload_bytes)

    def test_msgpack_numpy_roundtrip(self) -> None:
        import msgpack_numpy as mnp
        mnp.patch()  # Ensure global msgpack_numpy monkey-patch cannot break OpenPI wire format!
        req = {
            "observation/head_image_left": np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3),
            "observation/state": np.linspace(-1.0, 1.0, 46, dtype=np.float32),
            "prompt": "Pick up the bottle on the table and place it on the plate.",
        }
        packed = packb_numpy(req)
        self.assertIn(b"__ndarray__", packed)
        self.assertNotIn(b"\xa2nd", packed)
        unpacked = unpackb_numpy(packed)
        np.testing.assert_array_equal(unpacked["observation/head_image_left"], req["observation/head_image_left"])
        np.testing.assert_allclose(unpacked["observation/state"], req["observation/state"])
        self.assertEqual(unpacked["prompt"], req["prompt"])

    def test_extract_rtc_prefix_30hz_and_jpeg_encode(self) -> None:
        chunk = np.arange(50, dtype=np.float32)[:, None] * np.ones((1, 46), dtype=np.float32)
        # Elapsed 0.50s -> u0 = 15.0 -> 35 remaining frames [15..49]
        pref = extract_rtc_prefix_30hz(chunk, 0.50)
        self.assertIsNotNone(pref)
        self.assertEqual(pref.shape, (35, 46))
        np.testing.assert_allclose(pref[0], np.full(46, 15.0), atol=1e-5)
        np.testing.assert_allclose(pref[-1], np.full(46, 49.0), atol=1e-5)

        # Fractional elapsed: 15.5 frames -> [15.5, 16.5, ..., 48.5] (34 frames)
        pref_frac = extract_rtc_prefix_30hz(chunk, 15.5 / 30.0)
        self.assertIsNotNone(pref_frac)
        self.assertEqual(pref_frac.shape, (34, 46))
        np.testing.assert_allclose(pref_frac[0], np.full(46, 15.5), atol=1e-5)

        # Stale chunk (>= 48 frames elapsed) -> None
        self.assertIsNone(extract_rtc_prefix_30hz(chunk, 1.65))

        # High-quality JPEG roundtrip on 224x224 RGB frame
        import cv2
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        rgb[:, :, 0] = 200  # R
        rgb[:, :, 1] = 80   # G
        rgb[:, :, 2] = 30   # B
        jpg = encode_rgb224_jpeg(rgb, quality=95)
        self.assertTrue(jpg.startswith(b"\xff\xd8"))
        self.assertLess(len(jpg), 10000)
        dec_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        self.assertEqual(dec_rgb.shape, (224, 224, 3))
        self.assertLess(float(np.mean(np.abs(dec_rgb.astype(np.float32) - rgb.astype(np.float32)))), 2.0)

    def test_sonic_drop_auto_disarms_and_wake_window_expires(self) -> None:
        import time
        from g1_edu_u8.vla_inference.sonic_revo2_bridge import RealRobotVLAClosedLoopBridge

        bridge = RealRobotVLAClosedLoopBridge(bind_sonic_zmq=False)
        sent_packets: list[bytes] = []

        class _FakePub:
            def send(self, pkt: bytes) -> None:
                sent_packets.append(pkt)

        bridge._zmq_pub = _FakePub()  # type: ignore[assignment]
        bridge._is_sonic_port_listening = lambda: True  # type: ignore[method-assign]

        # 1. Start while SONIC is online -> enters PLANNER_STAND with wake_deadline == 0
        bridge.sonic_sub.status_dict = lambda: {"online": True, "hz": 50.0}  # type: ignore[method-assign]
        bridge.enter_planner_stand(open_hands=False)
        self.assertEqual(bridge._mode, "PLANNER_STAND")
        self.assertTrue(bridge._sonic_ever_online_in_active_mode)
        self.assertEqual(bridge._stand_wake_deadline_mono, 0.0)

        # Simulate SONIC exiting (e.g. user pressed 'o'): _sonic_50hz_loop must IMMEDIATELY auto-disarm
        sent_packets.clear()
        bridge.sonic_sub.status_dict = lambda: {"online": False, "hz": 0.0}  # type: ignore[method-assign]
        bridge._running = True
        import threading
        th = threading.Thread(target=bridge._sonic_50hz_loop, daemon=True)
        th.start()
        time.sleep(0.12)
        self.assertEqual(bridge._mode, "DISARMED")
        self.assertEqual(len(sent_packets), 0)  # Zero commands sent to any newly started SONIC!

        # 2. Explicit click while SONIC is standby: wake window expires cleanly back to DISARMED
        bridge.enter_planner_stand(open_hands=False)
        self.assertEqual(bridge._mode, "PLANNER_STAND")
        with bridge._lock:
            bridge._stand_wake_deadline_mono = time.monotonic() + 0.08
        time.sleep(0.20)
        self.assertEqual(bridge._mode, "DISARMED")
        count_after_expire = len(sent_packets)
        time.sleep(0.12)
        self.assertEqual(len(sent_packets), count_after_expire)  # Zero further commands after expiry!

        bridge._running = False
        th.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
