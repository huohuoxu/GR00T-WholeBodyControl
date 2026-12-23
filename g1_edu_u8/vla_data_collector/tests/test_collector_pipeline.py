"""Unit tests for 46-D OpenHLM VLA packing, LeRobot v2.1 incremental writing, and remote target routing."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R

from g1_edu_u8.vla_data_collector import (
    DEFAULT_REMOTE_LEROBOT_HOME,
    DEFAULT_REMOTE_RAW_ROOT,
    DEFAULT_REPO_ID,
    derive_raw_dataset_name,
)
from g1_edu_u8.vla_data_collector.layout_46d import (
    GRIP_L_IDX,
    GRIP_R_IDX,
    LEFT_ARM_SLICE,
    LEFT_HAND_SLICE,
    LEFT_LEG_SLICE,
    LOWER_WAIST_ROOT_SLICE,
    MASK_TABLETOP_46,
    MASK_WBT_46,
    RIGHT_ARM_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_LEG_SLICE,
    ROOT_SLICE,
    TOTAL_DIM,
    WAIST_SLICE,
    build_episode_state_action_46d,
    compute_root_rpy_yawvel_from_wxyz,
    grasp_open_ratio,
    resize_with_pad_rgb224,
)
from g1_edu_u8.vla_data_collector.lerobot_v21_writer import IncrementalLeRobotV21Writer
from g1_edu_u8.vla_data_collector.remote_uploader import (
    RemoteDatasetUploader,
    RemoteTargetConfig,
    _check_remote_overwrite_guard,
    _safe_unlink_verified_file,
)


class TestLayout46D(unittest.TestCase):
    def test_grasp_open_ratio_excludes_thumb_aux_and_matches_weights(self) -> None:
        # Changing channel [1] thumb_aux from 0.0 -> 1.0 must NOT affect grasp openness proxy
        h_open_a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        h_open_b = np.array([0.0, 0.86, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(float(grasp_open_ratio(h_open_a)), 1.0, places=6)
        self.assertAlmostEqual(float(grasp_open_ratio(h_open_b)), 1.0, places=6)

        # Full closure at >=0.8 on flexion channels -> 0.0
        h_closed = np.array([0.8, 0.86, 0.88, 0.88, 0.88, 0.88], dtype=np.float32)
        self.assertAlmostEqual(float(grasp_open_ratio(h_closed)), 0.0, places=6)

        # Partial check matching [0.25, 0.25, 0.20, 0.15, 0.15] on (0, 2, 3, 4, 5) with high=0.8
        h_mid = np.array([0.4, 0.9, 0.8, 0.0, 0.4, 0.0], dtype=np.float32)
        expected_closure = 0.25 * (0.4 / 0.8) + 0.25 * (0.8 / 0.8) + 0.20 * 0.0 + 0.15 * (0.4 / 0.8) + 0.15 * 0.0
        self.assertAlmostEqual(float(grasp_open_ratio(h_mid)), 1.0 - expected_closure, places=6)

    def test_root_rpy_and_yaw_wraparound(self) -> None:
        # Cross +pi -> -pi boundary cleanly at 30 Hz
        yaws = [3.10, -3.10]  # delta = +0.0831853 rad -> yaw_vel = +2.49556 rad/s
        quats_wxyz = []
        for y in yaws:
            q_xyzw = R.from_euler("xyz", [0.05, -0.08, y]).as_quat()
            quats_wxyz.append([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        root = compute_root_rpy_yawvel_from_wxyz(np.asarray(quats_wxyz), fps=30.0)
        self.assertEqual(root.shape, (2, 3))
        self.assertAlmostEqual(float(root[0, 0]), 0.05, places=5)
        self.assertAlmostEqual(float(root[0, 1]), -0.08, places=5)
        self.assertAlmostEqual(float(root[0, 2]), 0.0, places=5)
        expected_dyaw = ((-3.10 - 3.10 + np.pi) % (2 * np.pi) - np.pi) * 30.0
        self.assertAlmostEqual(float(root[1, 2]), expected_dyaw, places=4)

    def test_build_episode_state_action_46d_mapping_and_lookahead(self) -> None:
        n_t = 5
        bq = np.arange(n_t * 29, dtype=np.float32).reshape(n_t, 29) * 0.01
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (n_t, 1))
        hs = np.full((n_t, 12), 0.2, dtype=np.float32)
        hc = np.full((n_t, 12), 0.8, dtype=np.float32)

        st, act, mask = build_episode_state_action_46d(
            bq, quats, hs, hc, fps=30.0, lookahead=1, mask_mode="wbt"
        )
        self.assertEqual(st.shape, (n_t, TOTAL_DIM))
        self.assertEqual(act.shape, (n_t, TOTAL_DIM))
        np.testing.assert_allclose(mask, MASK_WBT_46)

        # Verify MuJoCo -> OpenHLM joint slicing on frame 0
        np.testing.assert_allclose(st[0, LEFT_ARM_SLICE], bq[0, 15:22])
        np.testing.assert_allclose(st[0, RIGHT_ARM_SLICE], bq[0, 22:29])
        np.testing.assert_allclose(st[0, LEFT_LEG_SLICE], bq[0, 0:6])
        np.testing.assert_allclose(st[0, RIGHT_LEG_SLICE], bq[0, 6:12])
        np.testing.assert_allclose(st[0, WAIST_SLICE], bq[0, 12:15])
        np.testing.assert_allclose(st[0, LEFT_HAND_SLICE], hs[0, 0:6])
        np.testing.assert_allclose(st[0, RIGHT_HAND_SLICE], hs[0, 6:12])

        # Verify lookahead=1 body actions & commanded hand actions
        np.testing.assert_allclose(act[0, LEFT_ARM_SLICE], bq[1, 15:22])
        np.testing.assert_allclose(act[-1, LEFT_ARM_SLICE], bq[-1, 15:22])  # clamped at T-1
        np.testing.assert_allclose(act[0, LEFT_HAND_SLICE], hc[0, 0:6])
        self.assertAlmostEqual(float(st[0, GRIP_L_IDX]), 0.75, places=5)
        self.assertAlmostEqual(float(act[0, GRIP_L_IDX]), 0.0, places=5)
        self.assertAlmostEqual(float(act[0, GRIP_R_IDX]), 0.0, places=5)

        _, _, mask_tt = build_episode_state_action_46d(
            bq, quats, hs, hc, fps=30.0, lookahead=1, mask_mode="tabletop"
        )
        np.testing.assert_allclose(mask_tt, MASK_TABLETOP_46)
        self.assertTrue(np.all(mask_tt[LOWER_WAIST_ROOT_SLICE] == 0.0))

    def test_resize_with_pad_preserves_0deg_orientation_and_bgr_to_rgb(self) -> None:
        # 640x480 BGR image: top half pure red in BGR = (0,0,255), bottom half pure blue = (255,0,0)
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[:240, :, :] = (0, 0, 255)   # BGR red -> RGB (255, 0, 0)
        bgr[240:, :, :] = (255, 0, 0)   # BGR blue -> RGB (0, 0, 255)
        rgb224 = resize_with_pad_rgb224(bgr, is_bgr=True, target_size=224)
        self.assertEqual(rgb224.shape, (224, 224, 3))
        self.assertEqual(rgb224.dtype, np.uint8)
        # 640x480 -> 224x168 pasted at y=28..196 -> top pad (0..27) must be black
        self.assertEqual(int(rgb224[0, 112].sum()), 0)
        # Top active band (y=60) must be RED in RGB (no 180° flip!)
        self.assertGreater(int(rgb224[60, 112, 0]), 240)
        self.assertLess(int(rgb224[60, 112, 2]), 10)
        # Bottom active band (y=160) must be BLUE in RGB
        self.assertGreater(int(rgb224[160, 112, 2]), 240)
        self.assertLess(int(rgb224[160, 112, 0]), 10)


class TestLeRobotV21WriterAndRemoteConfig(unittest.TestCase):
    def test_incremental_write_resume_and_schema_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lerobot_home = root / "lerobot"
            raw_root = root / "raw"
            repo_id = DEFAULT_REPO_ID

            writer = IncrementalLeRobotV21Writer(
                local_lerobot_home=lerobot_home,
                repo_id=repo_id,
                local_raw_root=raw_root,
                fps=30,
                image_format="png",
            )

            def _make_ep(n_t: int, seed: int):
                rng = np.random.default_rng(seed)
                img_h = rng.integers(0, 256, size=(n_t, 224, 224, 3), dtype=np.uint8)
                img_l = rng.integers(0, 256, size=(n_t, 224, 224, 3), dtype=np.uint8)
                img_r = rng.integers(0, 256, size=(n_t, 224, 224, 3), dtype=np.uint8)
                st = rng.standard_normal((n_t, TOTAL_DIM)).astype(np.float32)
                act = rng.standard_normal((n_t, TOTAL_DIM)).astype(np.float32)
                return img_h, img_l, img_r, st, act

            h0, l0, r0, st0, act0 = _make_ep(12, 1)
            info0 = writer.append_episode(
                head_images_rgb=h0,
                left_wrist_rgb=l0,
                right_wrist_rgb=r0,
                state_46=st0,
                actions_46=act0,
                action_loss_mask_46=MASK_WBT_46,
                prompt="Pick up the bottle on the table and place it on the plate.",
                raw_sidecar={"tactile_net_10": np.zeros((12, 10), dtype=np.float32)},
            )
            self.assertEqual(info0.episode_index, 0)
            self.assertEqual(info0.raw_dataset_name, "real_teleop46")
            self.assertTrue(Path(info0.parquet_abs_path).exists())
            self.assertTrue(Path(info0.raw_npz_abs_path or "").exists())
            # Ensure raw `.npz` lives OUTSIDE lerobot dir
            self.assertNotIn(str(lerobot_home), str(info0.raw_npz_abs_path))

            # Re-instantiate writer with default JPEG q=92 to test clean resume + mixed PNG/JPEG episodes
            writer2 = IncrementalLeRobotV21Writer(
                local_lerobot_home=lerobot_home,
                repo_id=repo_id,
                local_raw_root=raw_root,
                fps=30,
            )
            h1, l1, r1, st1, act1 = _make_ep(8, 2)
            info1 = writer2.append_episode(
                head_images_rgb=h1,
                left_wrist_rgb=l1,
                right_wrist_rgb=r1,
                state_46=st1,
                actions_46=act1,
                action_loss_mask_46=MASK_TABLETOP_46,
                prompt="Place the apple on the shelf.",
                mask_mode="tabletop",
                raw_sidecar={"tactile_net_10": np.ones((8, 10), dtype=np.float32)},
            )
            self.assertEqual(info1.episode_index, 1)

            ds_dir = lerobot_home / repo_id
            meta_info = json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_info["codebase_version"], "v2.1")
            self.assertEqual(meta_info["total_episodes"], 2)
            self.assertEqual(meta_info["total_frames"], 20)
            self.assertEqual(meta_info["total_tasks"], 2)
            self.assertEqual(meta_info["splits"]["train"], "0:2")

            # Verify Parquet Arrow schema + HF metadata + lossless PNG decode
            pf = pq.ParquetFile(info0.parquet_abs_path)
            hf_meta = json.loads(pf.schema_arrow.metadata[b"huggingface"].decode("utf-8"))
            self.assertEqual(hf_meta["info"]["features"]["head_image_left"]["_type"], "Image")
            self.assertEqual(hf_meta["info"]["features"]["state"]["length"], 46)
            tbl = pq.read_table(info0.parquet_abs_path)
            self.assertEqual(tbl.num_rows, 12)
            img0_bytes = tbl["head_image_left"][0].as_py()["bytes"]
            decoded = np.asarray(Image.open(io.BytesIO(img0_bytes)))
            np.testing.assert_array_equal(decoded, h0[0])

            # Verify ep1 JPEG bytes decode cleanly to (224, 224, 3) RGB uint8
            tbl1 = pq.read_table(info1.parquet_abs_path)
            img1_entry = tbl1["head_image_left"][0].as_py()
            self.assertTrue(img1_entry["path"].endswith(".jpg"))
            self.assertTrue(img1_entry["bytes"].startswith(b"\xff\xd8"))
            dec1 = np.asarray(Image.open(io.BytesIO(img1_entry["bytes"])))
            self.assertEqual(dec1.shape, (224, 224, 3))
            self.assertEqual(dec1.dtype, np.uint8)

            # Verify episodes_stats.jsonl image stat nesting (3, 1, 1)
            stats_lines = (ds_dir / "meta" / "episodes_stats.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(stats_lines), 2)
            s0 = json.loads(stats_lines[0])["stats"]
            self.assertEqual(np.asarray(s0["head_image_left"]["mean"]).shape, (3, 1, 1))
            self.assertEqual(len(s0["state"]["mean"]), 46)
            self.assertEqual(len(s0["timestamp"]["mean"]), 1)

    def test_remote_target_defaults_and_dynamic_path_updates(self) -> None:
        cfg = RemoteTargetConfig()
        self.assertFalse(cfg.auto_upload)
        self.assertFalse(cfg.cleanup_local_after_sync)
        self.assertAlmostEqual(cfg.max_upload_mbs, 1.5, places=3)
        self.assertEqual(
            cfg.full_remote_lerobot_dir(),
            f"{DEFAULT_REMOTE_LEROBOT_HOME}/{DEFAULT_REPO_ID}",
        )
        self.assertEqual(
            cfg.full_remote_raw_npz_dir(),
            f"{DEFAULT_REMOTE_RAW_ROOT}/real_teleop46/npz",
        )
        self.assertEqual(derive_raw_dataset_name("g1_brainco_data/g1_brainco_real_shelf46"), "real_shelf46")

        with tempfile.TemporaryDirectory() as tmpdir:
            up = RemoteDatasetUploader(local_state_dir=tmpdir)
            pub = up.update_config(
                {
                    "full_remote_lerobot_dir": "/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/lerobot/g1_brainco_data/g1_brainco_real_shelf46",
                    "remote_password": "secret_in_ram_only",
                    "cleanup_local_after_sync": True,
                }
            )
            self.assertEqual(pub["repo_id"], "g1_brainco_data/g1_brainco_real_shelf46")
            self.assertEqual(pub["raw_dataset_name"], "real_shelf46")
            self.assertTrue(pub["cleanup_local_after_sync"])
            self.assertTrue(pub["has_remote_password"])
            self.assertNotIn("secret_in_ram_only", json.dumps(pub))

            # Verify safe verified unlink: refuses size mismatch and meta/ files, deletes exact-size parquet/npz
            p_root = Path(tmpdir)
            meta_file = p_root / "meta" / "info.json"
            meta_file.parent.mkdir(parents=True, exist_ok=True)
            meta_file.write_text("{}", encoding="utf-8")
            pq_file = p_root / "data" / "chunk-000" / "episode_000000.parquet"
            pq_file.parent.mkdir(parents=True, exist_ok=True)
            pq_file.write_bytes(b"0123456789")
            npz_file = p_root / "raw" / "npz" / "episode_000000.npz"
            npz_file.parent.mkdir(parents=True, exist_ok=True)
            npz_file.write_bytes(b"abcdef")

            # Must refuse meta/ file even if size matches
            ok_m, _ = _safe_unlink_verified_file(meta_file, 2)
            self.assertFalse(ok_m)
            self.assertTrue(meta_file.exists())

            # Must refuse size mismatch
            ok_bad, _ = _safe_unlink_verified_file(pq_file, 999)
            self.assertFalse(ok_bad)
            self.assertTrue(pq_file.exists())

            # Must delete exact-size .parquet and .npz
            ok_pq, fb_pq = _safe_unlink_verified_file(pq_file, 10)
            ok_npz, fb_npz = _safe_unlink_verified_file(npz_file, 6)
            self.assertTrue(ok_pq and ok_npz)
            self.assertEqual(fb_pq, 10)
            self.assertEqual(fb_npz, 6)
            self.assertFalse(pq_file.exists())
            self.assertFalse(npz_file.exists())
            self.assertTrue(meta_file.exists())

    def test_remote_overwrite_guard_blocks_clobber_and_allows_batch_resume(self) -> None:
        class _FakeSFTPFile:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return self._data

        class _FakeSFTP:
            def __init__(self, files: dict[str, bytes]) -> None:
                self._files = files

            def open(self, path: str, mode: str = "r"):
                if path not in self._files:
                    raise OSError(f"No such file: {path}")
                return _FakeSFTPFile(self._files[path])

            def stat(self, path: str):
                if path not in self._files:
                    raise OSError(f"No such file: {path}")
                return {"size": len(self._files[path])}

        with tempfile.TemporaryDirectory() as tmpdir:
            local_ds = Path(tmpdir) / "ds"
            (local_ds / "meta").mkdir(parents=True)
            remote_dir = "/remote/lerobot/g1_brainco_data/real46"

            # Case 1: Fresh machine (local=1) trying to upload ep_0 while remote has 69 episodes -> BLOCK!
            (local_ds / "meta" / "info.json").write_text(json.dumps({"total_episodes": 1}), encoding="utf-8")
            sftp_69 = _FakeSFTP(
                {
                    f"{remote_dir}/meta/info.json": json.dumps({"total_episodes": 69}).encode("utf-8"),
                    f"{remote_dir}/data/chunk-000/episode_000000.parquet": b"old_ep0",
                }
            )
            with self.assertRaises(RuntimeError) as ctx1:
                _check_remote_overwrite_guard(sftp_69, local_ds, remote_dir, "data/chunk-000/episode_000000.parquet", 0)
            self.assertIn("防覆盖拦截", str(ctx1.exception))
            self.assertIn("69", str(ctx1.exception))

            # Case 2: Fresh machine with 80 offline episodes trying to upload ep_0 (already on remote) -> BLOCK!
            (local_ds / "meta" / "info.json").write_text(json.dumps({"total_episodes": 80}), encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx2:
                _check_remote_overwrite_guard(sftp_69, local_ds, remote_dir, "data/chunk-000/episode_000000.parquet", 0)
            self.assertIn("防覆盖拦截", str(ctx2.exception))
            self.assertIn("episode_000000.parquet", str(ctx2.exception))

            # Case 3: Normal same-machine batch upload (local=71, ep_69 already uploaded so remote info=71,
            # now uploading ep_70 which does not exist on remote yet) -> ALLOW!
            (local_ds / "meta" / "info.json").write_text(json.dumps({"total_episodes": 71}), encoding="utf-8")
            sftp_batch = _FakeSFTP(
                {
                    f"{remote_dir}/meta/info.json": json.dumps({"total_episodes": 71}).encode("utf-8"),
                    f"{remote_dir}/data/chunk-000/episode_000069.parquet": b"ep69",
                }
            )
            _check_remote_overwrite_guard(sftp_batch, local_ds, remote_dir, "data/chunk-000/episode_000070.parquet", 70)

            # Case 4: Brand-new remote directory (empty) -> ALLOW!
            self.assertFalse(
                _check_remote_overwrite_guard(_FakeSFTP({}), local_ds, remote_dir, "data/chunk-000/episode_000000.parquet", 0)
            )

            # Case 5: Interrupted retry where exact same-size parquet already exists on remote -> idempotent True!
            self.assertTrue(
                _check_remote_overwrite_guard(
                    sftp_batch,
                    local_ds,
                    remote_dir,
                    "data/chunk-000/episode_000069.parquet",
                    69,
                    local_parquet_bytes=len(b"ep69"),
                    allow_verified_same_size=True,
                )
            )
            # Different byte size still blocked even with allow_verified_same_size=True!
            with self.assertRaises(RuntimeError):
                _check_remote_overwrite_guard(
                    sftp_batch,
                    local_ds,
                    remote_dir,
                    "data/chunk-000/episode_000069.parquet",
                    69,
                    local_parquet_bytes=999999,
                    allow_verified_same_size=True,
                )

    def test_sync_all_pending_deduplicates_queued_jobs(self) -> None:
        from g1_edu_u8.vla_data_collector.lerobot_v21_writer import IngestedEpisodeInfo

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ds_dir = root / "ds"
            ds_dir.mkdir()
            up = RemoteDatasetUploader(local_state_dir=root / "state")
            ep = IngestedEpisodeInfo(
                episode_index=118,
                chunk_index=0,
                num_frames=683,
                duration_s=22.77,
                prompt="test",
                mask_mode="wbt",
                repo_id="g1_brainco_data/real46",
                parquet_rel_path="data/chunk-000/episode_000118.parquet",
                parquet_abs_path=str(ds_dir / "data/chunk-000/episode_000118.parquet"),
                raw_npz_abs_path=None,
                raw_dataset_name="real46",
                parquet_bytes=12345,
                raw_npz_bytes=0,
            )
            up.enqueue_episode(ep, ds_dir)
            # First sync_all_pending queues 1 job
            self.assertEqual(up.sync_all_pending("g1_brainco_data/real46", ds_dir, unlimited_speed=False), 1)
            # Repeated clicks while still queued MUST NOT duplicate the queue entry!
            self.assertEqual(up.sync_all_pending("g1_brainco_data/real46", ds_dir, unlimited_speed=False), 0)
            # Clicking full-speed while queued upgrades speed override without duplicating the job!
            self.assertEqual(up.sync_all_pending("g1_brainco_data/real46", ds_dir, unlimited_speed=True), 0)
            self.assertEqual(up._queue.qsize(), 1)
            self.assertIn(("g1_brainco_data/real46", "000118"), up._unlimited_overrides)


if __name__ == "__main__":
    unittest.main()
