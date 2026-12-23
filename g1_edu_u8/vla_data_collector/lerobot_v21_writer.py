"""Incremental LeRobot v2.1 dataset writer (PyArrow + PIL) + raw `.npz` sidecar archiver.

Produces datasets byte-compatible with OpenHLM (`openpi4OpenHLM`, `lerobot` v2.1) such as
`/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/lerobot/g1_brainco_data/g1_brainco_sim_home46`,
avoiding LeRobot v3.0 incompatibilities and achieving O(1) sub-second episode ingestion.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from . import DEFAULT_FPS, derive_raw_dataset_name
from .layout_46d import TOTAL_DIM

CHUNKS_SIZE = 1000
ROBOT_TYPE = "unitree_g1_brainco"
IMAGE_KEYS = ("head_image_left", "left_wrist_image", "right_wrist_image")

HF_ARROW_FEATURES: Dict[str, Any] = {
    "info": {
        "features": {
            "head_image_left": {"_type": "Image"},
            "left_wrist_image": {"_type": "Image"},
            "right_wrist_image": {"_type": "Image"},
            "state": {"feature": {"dtype": "float32", "_type": "Value"}, "length": TOTAL_DIM, "_type": "Sequence"},
            "actions": {"feature": {"dtype": "float32", "_type": "Value"}, "length": TOTAL_DIM, "_type": "Sequence"},
            "action_loss_mask": {
                "feature": {"dtype": "float32", "_type": "Value"},
                "length": TOTAL_DIM,
                "_type": "Sequence",
            },
            "timestamp": {"dtype": "float32", "_type": "Value"},
            "frame_index": {"dtype": "int64", "_type": "Value"},
            "episode_index": {"dtype": "int64", "_type": "Value"},
            "index": {"dtype": "int64", "_type": "Value"},
            "task_index": {"dtype": "int64", "_type": "Value"},
        }
    }
}

IMAGE_STRUCT_TYPE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
VEC46_TYPE = pa.list_(pa.float32(), TOTAL_DIM)

LEROBOT_V21_ARROW_SCHEMA = pa.schema(
    [
        pa.field("head_image_left", IMAGE_STRUCT_TYPE),
        pa.field("left_wrist_image", IMAGE_STRUCT_TYPE),
        pa.field("right_wrist_image", IMAGE_STRUCT_TYPE),
        pa.field("state", VEC46_TYPE),
        pa.field("actions", VEC46_TYPE),
        pa.field("action_loss_mask", VEC46_TYPE),
        pa.field("timestamp", pa.float32()),
        pa.field("frame_index", pa.int64()),
        pa.field("episode_index", pa.int64()),
        pa.field("index", pa.int64()),
        pa.field("task_index", pa.int64()),
    ],
    metadata={b"huggingface": json.dumps(HF_ARROW_FEATURES).encode("utf-8")},
)


def _lerobot_v21_info_template(fps: int = DEFAULT_FPS) -> Dict[str, Any]:
    return {
        "codebase_version": "v2.1",
        "robot_type": ROBOT_TYPE,
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 0,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": CHUNKS_SIZE,
        "fps": int(fps),
        "splits": {"train": "0:0"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "head_image_left": {"dtype": "image", "shape": [224, 224, 3], "names": ["height", "width", "channel"]},
            "left_wrist_image": {"dtype": "image", "shape": [224, 224, 3], "names": ["height", "width", "channel"]},
            "right_wrist_image": {"dtype": "image", "shape": [224, 224, 3], "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": [TOTAL_DIM], "names": ["state"]},
            "actions": {"dtype": "float32", "shape": [TOTAL_DIM], "names": ["actions"]},
            "action_loss_mask": {"dtype": "float32", "shape": [TOTAL_DIM], "names": ["action_loss_mask"]},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _encode_rgb_image_bytes(img_rgb: np.ndarray, *, image_format: str = "jpeg", jpeg_quality: int = 92) -> Tuple[bytes, str]:
    buf = io.BytesIO()
    fmt = str(image_format or "jpeg").strip().lower()
    pil_img = Image.fromarray(img_rgb, mode="RGB")
    if fmt == "png":
        pil_img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), "png"
    pil_img.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=False)
    return buf.getvalue(), "jpg"


def _compute_image_stats(images_rgb: np.ndarray, max_samples: int = 100) -> Dict[str, Any]:
    """Compute LeRobot v2.1 per-channel image stats shaped `(3, 1, 1)` normalized in `[0, 1]`."""
    n_t = images_rgb.shape[0]
    if n_t > max_samples:
        sample_idx = np.linspace(0, n_t - 1, num=max_samples, dtype=np.int64)
        sub = images_rgb[sample_idx]
    else:
        sub = images_rgb
    arr = sub.astype(np.float64) / 255.0  # [N, H, W, 3]
    # Reduce over (N, H, W) -> [3], then reshape to [3, 1, 1]
    axes = (0, 1, 2)
    return {
        "min": np.min(arr, axis=axes).reshape(3, 1, 1).tolist(),
        "max": np.max(arr, axis=axes).reshape(3, 1, 1).tolist(),
        "mean": np.mean(arr, axis=axes).reshape(3, 1, 1).tolist(),
        "std": np.std(arr, axis=axes).reshape(3, 1, 1).tolist(),
        "count": [int(sub.shape[0])],
    }


def _compute_vector_stats(vec: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(vec, dtype=np.float64)
    return {
        "min": np.min(arr, axis=0).tolist(),
        "max": np.max(arr, axis=0).tolist(),
        "mean": np.mean(arr, axis=0).tolist(),
        "std": np.std(arr, axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }


def _compute_scalar_stats(vals: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    return {
        "min": [float(np.min(arr))],
        "max": [float(np.max(arr))],
        "mean": [float(np.mean(arr))],
        "std": [float(np.std(arr))],
        "count": [int(arr.shape[0])],
    }


@dataclass
class IngestedEpisodeInfo:
    episode_index: int
    chunk_index: int
    num_frames: int
    duration_s: float
    prompt: str
    mask_mode: str
    repo_id: str
    parquet_rel_path: str
    parquet_abs_path: str
    raw_npz_abs_path: Optional[str]
    raw_dataset_name: str
    parquet_bytes: int
    raw_npz_bytes: int


class IncrementalLeRobotV21Writer:
    """Thread-safe incremental LeRobot v2.1 writer with resume support and separated raw `.npz` archive."""

    def __init__(
        self,
        local_lerobot_home: Path | str,
        repo_id: str,
        *,
        local_raw_root: Optional[Path | str] = None,
        raw_dataset_name: Optional[str] = None,
        fps: int = DEFAULT_FPS,
        image_format: str = "jpeg",
        jpeg_quality: int = 92,
    ) -> None:
        self._lock = threading.Lock()
        self.local_lerobot_home = Path(local_lerobot_home).expanduser().resolve()
        self.repo_id = str(repo_id).strip().strip("/")
        if not self.repo_id:
            raise ValueError("repo_id must be non-empty")
        self.dataset_dir = self.local_lerobot_home / self.repo_id
        self.meta_dir = self.dataset_dir / "meta"
        self.fps = int(fps)
        self.image_format = "png" if str(image_format).strip().lower() == "png" else "jpeg"
        self.jpeg_quality = int(max(60, min(98, jpeg_quality)))

        self.raw_dataset_name = (
            str(raw_dataset_name).strip() if raw_dataset_name else derive_raw_dataset_name(self.repo_id)
        )
        if local_raw_root is not None:
            self.local_raw_root = Path(local_raw_root).expanduser().resolve()
            self.raw_npz_dir = self.local_raw_root / self.raw_dataset_name / "npz"
        else:
            self.local_raw_root = None
            self.raw_npz_dir = None

        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        info_path = self.meta_dir / "info.json"
        if not info_path.exists():
            _atomic_write_text(info_path, json.dumps(_lerobot_v21_info_template(self.fps), indent=4))
        for fname in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
            p = self.meta_dir / fname
            if not p.exists():
                p.write_text("", encoding="utf-8")

    def _load_info(self) -> Dict[str, Any]:
        info_path = self.meta_dir / "info.json"
        if not info_path.exists():
            return _lerobot_v21_info_template(self.fps)
        return json.loads(info_path.read_text(encoding="utf-8"))

    def _load_tasks(self) -> List[Dict[str, Any]]:
        p = self.meta_dir / "tasks.jsonl"
        if not p.exists():
            return []
        tasks = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
        return tasks

    def _load_episodes(self) -> List[Dict[str, Any]]:
        p = self.meta_dir / "episodes.jsonl"
        if not p.exists():
            return []
        eps = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                eps.append(json.loads(line))
        return eps

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            info = self._load_info()
            episodes = self._load_episodes()
            return {
                "repo_id": self.repo_id,
                "dataset_dir": str(self.dataset_dir),
                "raw_npz_dir": str(self.raw_npz_dir) if self.raw_npz_dir is not None else None,
                "raw_dataset_name": self.raw_dataset_name,
                "total_episodes": int(info.get("total_episodes", 0)),
                "total_frames": int(info.get("total_frames", 0)),
                "total_tasks": int(info.get("total_tasks", 0)),
                "fps": int(info.get("fps", self.fps)),
                "episodes": episodes,
            }

    def append_episode(
        self,
        *,
        head_images_rgb: np.ndarray,
        left_wrist_rgb: np.ndarray,
        right_wrist_rgb: np.ndarray,
        state_46: np.ndarray,
        actions_46: np.ndarray,
        action_loss_mask_46: np.ndarray,
        prompt: str,
        mask_mode: str = "wbt",
        raw_sidecar: Optional[Dict[str, Any]] = None,
    ) -> IngestedEpisodeInfo:
        """Append one complete episode atomically to LeRobot v2.1 + optional raw `.npz` archive."""
        head = np.asarray(head_images_rgb, dtype=np.uint8)
        lw = np.asarray(left_wrist_rgb, dtype=np.uint8)
        rw = np.asarray(right_wrist_rgb, dtype=np.uint8)
        state = np.asarray(state_46, dtype=np.float32)
        actions = np.asarray(actions_46, dtype=np.float32)
        mask = np.asarray(action_loss_mask_46, dtype=np.float32).reshape(TOTAL_DIM)

        n_t = int(state.shape[0])
        if n_t < 1:
            raise ValueError("Cannot ingest an empty episode")
        for name, arr in (("head_image_left", head), ("left_wrist_image", lw), ("right_wrist_image", rw)):
            if arr.shape != (n_t, 224, 224, 3):
                raise ValueError(f"{name} shape mismatch: expected {(n_t, 224, 224, 3)}, got {arr.shape}")
        if state.shape != (n_t, TOTAL_DIM) or actions.shape != (n_t, TOTAL_DIM):
            raise ValueError(f"state/actions shape mismatch: {state.shape}, {actions.shape}")
        if not (np.isfinite(state).all() and np.isfinite(actions).all() and np.isfinite(mask).all()):
            raise ValueError("Episode contains NaN or Inf values in state/actions/mask")

        prompt_clean = str(prompt or "").strip() or "Perform the manipulation task."

        def _encode_seq(imgs: np.ndarray) -> List[Dict[str, Any]]:
            out = []
            for i in range(n_t):
                raw_b, ext = _encode_rgb_image_bytes(
                    imgs[i], image_format=self.image_format, jpeg_quality=self.jpeg_quality
                )
                out.append({"bytes": raw_b, "path": f"frame_{i:06d}.{ext}"})
            return out

        head_structs = _encode_seq(head)
        lw_structs = _encode_seq(lw)
        rw_structs = _encode_seq(rw)

        img_stats_head = _compute_image_stats(head)
        img_stats_lw = _compute_image_stats(lw)
        img_stats_rw = _compute_image_stats(rw)
        vec_stats_state = _compute_vector_stats(state)
        vec_stats_actions = _compute_vector_stats(actions)
        mask_seq = np.broadcast_to(mask[None, :], (n_t, TOTAL_DIM)).copy()
        vec_stats_mask = _compute_vector_stats(mask_seq)

        with self._lock:
            self._ensure_initialized()
            info = self._load_info()
            tasks = self._load_tasks()
            episodes = self._load_episodes()

            ep_idx = int(info.get("total_episodes", len(episodes)))
            global_index_start = int(info.get("total_frames", 0))
            chunk_idx = ep_idx // CHUNKS_SIZE

            # Resolve or add task_index
            task_to_idx = {str(t["task"]): int(t["task_index"]) for t in tasks}
            if prompt_clean in task_to_idx:
                task_idx = task_to_idx[prompt_clean]
                tasks_changed = False
            else:
                task_idx = len(tasks)
                tasks.append({"task_index": task_idx, "task": prompt_clean})
                tasks_changed = True

            frame_index_arr = np.arange(n_t, dtype=np.int64)
            timestamp_arr = (frame_index_arr.astype(np.float64) / float(self.fps)).astype(np.float32)
            episode_index_arr = np.full(n_t, ep_idx, dtype=np.int64)
            global_index_arr = frame_index_arr + global_index_start
            task_index_arr = np.full(n_t, task_idx, dtype=np.int64)

            # Build fixed_size_list<float>[46] arrays cleanly from contiguous float32 buffers
            state_pa = pa.FixedSizeListArray.from_arrays(
                pa.array(np.ascontiguousarray(state, dtype=np.float32).reshape(-1), type=pa.float32()), TOTAL_DIM
            )
            actions_pa = pa.FixedSizeListArray.from_arrays(
                pa.array(np.ascontiguousarray(actions, dtype=np.float32).reshape(-1), type=pa.float32()), TOTAL_DIM
            )
            mask_pa = pa.FixedSizeListArray.from_arrays(
                pa.array(np.ascontiguousarray(mask_seq, dtype=np.float32).reshape(-1), type=pa.float32()), TOTAL_DIM
            )

            table = pa.table(
                {
                    "head_image_left": pa.array(head_structs, type=IMAGE_STRUCT_TYPE),
                    "left_wrist_image": pa.array(lw_structs, type=IMAGE_STRUCT_TYPE),
                    "right_wrist_image": pa.array(rw_structs, type=IMAGE_STRUCT_TYPE),
                    "state": state_pa,
                    "actions": actions_pa,
                    "action_loss_mask": mask_pa,
                    "timestamp": pa.array(timestamp_arr, type=pa.float32()),
                    "frame_index": pa.array(frame_index_arr, type=pa.int64()),
                    "episode_index": pa.array(episode_index_arr, type=pa.int64()),
                    "index": pa.array(global_index_arr, type=pa.int64()),
                    "task_index": pa.array(task_index_arr, type=pa.int64()),
                },
                schema=LEROBOT_V21_ARROW_SCHEMA,
            )

            parquet_rel = f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
            parquet_abs = self.dataset_dir / parquet_rel
            parquet_abs.parent.mkdir(parents=True, exist_ok=True)
            parquet_tmp = parquet_abs.with_suffix(".parquet.tmp")
            pq.write_table(table, parquet_tmp)
            os.replace(parquet_tmp, parquet_abs)
            parquet_bytes = parquet_abs.stat().st_size

            # Write optional raw sidecar `.npz` outside LeRobot dir (under raw/<name>/npz/)
            raw_npz_abs_str: Optional[str] = None
            raw_npz_bytes = 0
            if self.raw_npz_dir is not None and raw_sidecar is not None:
                self.raw_npz_dir.mkdir(parents=True, exist_ok=True)
                npz_abs = self.raw_npz_dir / f"episode_{ep_idx:06d}.npz"
                npz_tmp = self.raw_npz_dir / f"episode_{ep_idx:06d}.tmp.npz"
                payload = dict(raw_sidecar)
                payload.update(
                    {
                        "state": state,
                        "actions": actions,
                        "action_loss_mask": mask,
                        "prompt": np.asarray(prompt_clean),
                        "mask_mode": np.asarray(mask_mode),
                        "episode_index": np.asarray(ep_idx, dtype=np.int64),
                        "fps": np.asarray(self.fps, dtype=np.int64),
                    }
                )
                np.savez_compressed(npz_tmp, **payload)
                os.replace(npz_tmp, npz_abs)
                raw_npz_abs_str = str(npz_abs)
                raw_npz_bytes = npz_abs.stat().st_size

            # Update meta/tasks.jsonl
            if tasks_changed:
                tasks_text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
                _atomic_write_text(self.meta_dir / "tasks.jsonl", tasks_text)

            # Append meta/episodes.jsonl
            ep_record = {"episode_index": ep_idx, "tasks": [prompt_clean], "length": n_t}
            episodes.append(ep_record)
            episodes_text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes)
            _atomic_write_text(self.meta_dir / "episodes.jsonl", episodes_text)

            # Append meta/episodes_stats.jsonl
            ep_stats_entry = {
                "episode_index": ep_idx,
                "stats": {
                    "head_image_left": img_stats_head,
                    "left_wrist_image": img_stats_lw,
                    "right_wrist_image": img_stats_rw,
                    "state": vec_stats_state,
                    "actions": vec_stats_actions,
                    "action_loss_mask": vec_stats_mask,
                    "timestamp": _compute_scalar_stats(timestamp_arr),
                    "frame_index": _compute_scalar_stats(frame_index_arr),
                    "episode_index": _compute_scalar_stats(episode_index_arr),
                    "index": _compute_scalar_stats(global_index_arr),
                    "task_index": _compute_scalar_stats(task_index_arr),
                },
            }
            stats_path = self.meta_dir / "episodes_stats.jsonl"
            existing_stats = stats_path.read_text(encoding="utf-8") if stats_path.exists() else ""
            if existing_stats and not existing_stats.endswith("\n"):
                existing_stats += "\n"
            _atomic_write_text(
                stats_path, existing_stats + json.dumps(ep_stats_entry, ensure_ascii=False) + "\n"
            )

            # Update meta/info.json atomically last (acts as commit point)
            new_total_episodes = ep_idx + 1
            new_total_frames = global_index_start + n_t
            info["total_episodes"] = new_total_episodes
            info["total_frames"] = new_total_frames
            info["total_tasks"] = len(tasks)
            info["total_chunks"] = (new_total_episodes - 1) // CHUNKS_SIZE + 1
            info["splits"] = {"train": f"0:{new_total_episodes}"}
            info["fps"] = self.fps
            _atomic_write_text(self.meta_dir / "info.json", json.dumps(info, indent=4, ensure_ascii=False))

            return IngestedEpisodeInfo(
                episode_index=ep_idx,
                chunk_index=chunk_idx,
                num_frames=n_t,
                duration_s=round(n_t / float(self.fps), 2),
                prompt=prompt_clean,
                mask_mode=mask_mode,
                repo_id=self.repo_id,
                parquet_rel_path=parquet_rel,
                parquet_abs_path=str(parquet_abs),
                raw_npz_abs_path=raw_npz_abs_str,
                raw_dataset_name=self.raw_dataset_name,
                parquet_bytes=parquet_bytes,
                raw_npz_bytes=raw_npz_bytes,
            )
