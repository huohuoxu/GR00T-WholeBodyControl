"""Dual-hop Paramiko SFTP/SSH asynchronous uploader targeting `.150` (`/data/nvme/LLM1/xuyan/G1_OpenHLM`).

Features:
  - Supports direct SSH OR ProxyJump (`local -> 172.17.27.172 -> 172.17.27.150`).
  - Session credentials live strictly in process RAM (never persisted to disk or git).
  - Atomic remote upload (`*.tmp` -> `posix_rename`) for every Parquet episode and `meta/*.json(l)`.
  - Clean separation between LeRobot training dir (`datasets/lerobot/<repo_id>`) and optional
    raw `.npz` archive (`datasets/raw/<short_name>/npz`).
  - Local sync journal stored OUTSIDE `datasets/lerobot/` so `$HF_LEROBOT_HOME/<repo_id>` stays pure.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import queue
import shlex
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import paramiko

from . import (
    DEFAULT_JUMP_HOST,
    DEFAULT_JUMP_PORT,
    DEFAULT_JUMP_USER,
    DEFAULT_REMOTE_HOST,
    DEFAULT_REMOTE_LEROBOT_HOME,
    DEFAULT_REMOTE_PORT,
    DEFAULT_REMOTE_RAW_ROOT,
    DEFAULT_REMOTE_USER,
    DEFAULT_REPO_ID,
    derive_raw_dataset_name,
)
from .lerobot_v21_writer import IngestedEpisodeInfo


@dataclass
class RemoteTargetConfig:
    remote_host: str = DEFAULT_REMOTE_HOST
    remote_port: int = DEFAULT_REMOTE_PORT
    remote_user: str = DEFAULT_REMOTE_USER
    jump_host: str = DEFAULT_JUMP_HOST
    jump_port: int = DEFAULT_JUMP_PORT
    jump_user: str = DEFAULT_JUMP_USER
    remote_lerobot_home: str = DEFAULT_REMOTE_LEROBOT_HOME
    remote_raw_root: str = DEFAULT_REMOTE_RAW_ROOT
    repo_id: str = DEFAULT_REPO_ID
    raw_dataset_name: str = ""
    sync_raw_npz: bool = True
    # Default False so live PICO 90 Hz tracking & 3.5 Mbps FPV on shared Wi-Fi NEVER suffer SFTP bufferbloat.
    # Operator syncs accumulated episodes to .150 between batches (or enables throttled auto_upload).
    auto_upload: bool = False
    # Software bandwidth cap in MB/s for background SFTP uploads (0 = unlimited; 1.5 MB/s protects PICO Wi-Fi).
    max_upload_mbs: float = 1.5
    # If True, after uploading to .150 and verifying remote file byte sizes match, delete local .parquet/.npz
    # while keeping local `meta/` untouched so incremental episode numbering continues seamlessly.
    cleanup_local_after_sync: bool = False
    # Kept strictly in RAM; never written to disk!
    remote_password: str = ""
    jump_password: str = ""

    def resolved_raw_name(self) -> str:
        name = str(self.raw_dataset_name or "").strip()
        return name if name else derive_raw_dataset_name(self.repo_id)

    def full_remote_lerobot_dir(self) -> str:
        base = self.remote_lerobot_home.rstrip("/")
        rid = self.repo_id.strip("/")
        return f"{base}/{rid}"

    def full_remote_raw_npz_dir(self) -> str:
        base = self.remote_raw_root.rstrip("/")
        return f"{base}/{self.resolved_raw_name()}/npz"

    def public_dict(self) -> Dict[str, Any]:
        return {
            "remote_host": self.remote_host,
            "remote_port": self.remote_port,
            "remote_user": self.remote_user,
            "jump_host": self.jump_host,
            "jump_port": self.jump_port,
            "jump_user": self.jump_user,
            "remote_lerobot_home": self.remote_lerobot_home,
            "remote_raw_root": self.remote_raw_root,
            "repo_id": self.repo_id,
            "raw_dataset_name": self.resolved_raw_name(),
            "full_remote_lerobot_dir": self.full_remote_lerobot_dir(),
            "full_remote_raw_npz_dir": self.full_remote_raw_npz_dir(),
            "sync_raw_npz": self.sync_raw_npz,
            "auto_upload": self.auto_upload,
            "max_upload_mbs": self.max_upload_mbs,
            "cleanup_local_after_sync": self.cleanup_local_after_sync,
            "has_remote_password": bool(self.remote_password),
            "has_jump_password": bool(self.jump_password),
        }


def _connect_paramiko_dual_hop(
    cfg: RemoteTargetConfig, timeout: float = 8.0
) -> Tuple[Optional[paramiko.SSHClient], paramiko.SSHClient]:
    """Open SSH connection to target host (optionally via jump host)."""
    jump_client: Optional[paramiko.SSHClient] = None
    sock = None

    if cfg.jump_host.strip():
        jump_client = paramiko.SSHClient()
        jump_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        jump_kwargs: Dict[str, Any] = {
            "hostname": cfg.jump_host.strip(),
            "port": int(cfg.jump_port),
            "username": cfg.jump_user.strip(),
            "timeout": timeout,
            "allow_agent": True,
            "look_for_keys": True,
        }
        if cfg.jump_password:
            jump_kwargs["password"] = cfg.jump_password
        try:
            jump_client.connect(**jump_kwargs)
            transport = jump_client.get_transport()
            if transport is None:
                raise RuntimeError("Jump host transport unavailable")
            sock = transport.open_channel(
                "direct-tcpip",
                (cfg.remote_host.strip(), int(cfg.remote_port)),
                ("127.0.0.1", 0),
                timeout=timeout,
            )
        except Exception:
            jump_client.close()
            raise

    target_client = paramiko.SSHClient()
    target_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    target_kwargs: Dict[str, Any] = {
        "hostname": cfg.remote_host.strip(),
        "port": int(cfg.remote_port),
        "username": cfg.remote_user.strip(),
        "timeout": timeout,
        "allow_agent": True,
        "look_for_keys": True,
    }
    if sock is not None:
        target_kwargs["sock"] = sock
    if cfg.remote_password:
        target_kwargs["password"] = cfg.remote_password

    try:
        target_client.connect(**target_kwargs)
    except Exception:
        target_client.close()
        if jump_client is not None:
            jump_client.close()
        raise

    return jump_client, target_client


def _sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = PurePosixPath(remote_dir).parts
    cur = ""
    for part in parts:
        if part == "/":
            cur = "/"
            continue
        cur = f"{cur}/{part}" if cur not in ("", "/") else f"{cur}{part}"
        try:
            sftp.stat(cur)
        except OSError:
            try:
                sftp.mkdir(cur)
            except OSError:
                pass


def _sftp_put_atomic(
    sftp: paramiko.SFTPClient,
    local_path: Path,
    remote_path: str,
    *,
    max_upload_mbs: float = 0.0,
) -> None:
    parent = str(PurePosixPath(remote_path).parent)
    _sftp_mkdir_p(sftp, parent)
    tmp_remote = remote_path + ".tmp"
    rate_bps = max(0.0, float(max_upload_mbs)) * 1024.0 * 1024.0
    if rate_bps <= 0.0:
        sftp.put(str(local_path), tmp_remote)
    else:
        chunk_bytes = 65536
        sent_total = 0
        t_start = time.monotonic()
        with open(local_path, "rb") as src_f, sftp.open(tmp_remote, "wb") as dst_f:
            try:
                dst_f.set_pipelined(True)
            except Exception:
                pass
            while True:
                buf = src_f.read(chunk_bytes)
                if not buf:
                    break
                dst_f.write(buf)
                sent_total += len(buf)
                expected_t = sent_total / rate_bps
                actual_t = time.monotonic() - t_start
                if expected_t > actual_t:
                    time.sleep(min(0.25, expected_t - actual_t))
    try:
        sftp.posix_rename(tmp_remote, remote_path)
    except Exception:
        try:
            sftp.remove(remote_path)
        except OSError:
            pass
        sftp.rename(tmp_remote, remote_path)


def _safe_unlink_verified_file(local_path: Optional[Path], remote_size: Optional[int]) -> Tuple[bool, int]:
    """Delete a local episode `.parquet`/`.npz` file ONLY if remote byte size matches exactly.

    Never touches anything inside `meta/`. Returns `(deleted, freed_bytes)`.
    """
    if local_path is None or remote_size is None:
        return False, 0
    p = Path(local_path)
    if p.suffix.lower() not in (".parquet", ".npz"):
        return False, 0
    if "meta" in p.parts:
        return False, 0
    if not p.exists() or not p.is_file():
        return False, 0
    local_size = p.stat().st_size
    if local_size <= 0 or int(remote_size) != int(local_size):
        return False, 0
    p.unlink()
    return True, int(local_size)


def _check_remote_overwrite_guard(
    sftp: paramiko.SFTPClient,
    local_dataset_dir: Path,
    remote_lerobot_dir: str,
    parquet_rel: str,
    episode_index: int,
    *,
    local_parquet_bytes: Optional[int] = None,
    allow_verified_same_size: bool = False,
) -> bool:
    """Prevent an uninitialized/stale local workspace from overwriting existing `.150` episodes.

    Returns:
      True  -> exact same-size remote parquet already exists and caller permitted idempotent reconciliation
               (e.g., resuming after a mid-upload network drop before meta/info.json committed).
      False -> remote parquet does not exist yet; safe to upload normally.

    Raises RuntimeError if:
      1. Remote `meta/info.json` has strictly MORE episodes than local `meta/info.json`
         (uploading local `meta/info.json` would truncate remote history); OR
      2. Remote target `data/chunk-XXX/episode_XXXXXX.parquet` already exists on `.150`
         with a different size (or caller disallowed idempotent same-size reconciliation).
    """
    local_info_path = Path(local_dataset_dir) / "meta" / "info.json"
    local_total = 0
    if local_info_path.exists():
        try:
            local_total = int(json.loads(local_info_path.read_text(encoding="utf-8")).get("total_episodes", 0))
        except Exception:
            local_total = 0

    remote_total = 0
    remote_info_path = f"{remote_lerobot_dir.rstrip('/')}/meta/info.json"
    try:
        with sftp.open(remote_info_path, "r") as rf:
            remote_info = json.loads(rf.read().decode("utf-8"))
        remote_total = int(remote_info.get("total_episodes", 0))
    except OSError:
        remote_total = 0
    except Exception:
        remote_total = 0

    if remote_total > local_total:
        raise RuntimeError(
            f"防覆盖拦截：远端 .150 已有 {remote_total} 条分集，多于本地当前 {local_total} 条！"
            f"请先点击「⬇ 拉取 .150 元数据续采」接续编号，或更换新的 repo_id，禁止直接覆盖远端历史数据。"
        )

    remote_parquet = f"{remote_lerobot_dir.rstrip('/')}/{parquet_rel.lstrip('/')}"
    remote_parquet_exists = False
    remote_parquet_size: Optional[int] = None
    try:
        st = sftp.stat(remote_parquet)
        remote_parquet_exists = True
        remote_parquet_size = int(getattr(st, "st_size", st["size"] if isinstance(st, dict) else -1))
    except OSError:
        remote_parquet_exists = False

    if remote_parquet_exists:
        if (
            allow_verified_same_size
            and local_parquet_bytes is not None
            and local_parquet_bytes > 0
            and remote_parquet_size == int(local_parquet_bytes)
        ):
            return True
        raise RuntimeError(
            f"防覆盖拦截：远端已存在 {parquet_rel}（.150 当前共 {remote_total} 条，尝试上传 ep_{episode_index:06d}）。"
            f"若为新设备续采，请先点击「⬇ 拉取 .150 元数据续采」或更换新的 repo_id！"
        )

    return False


def _exec_remote_text(client: paramiko.SSHClient, command: str, timeout: float = 10.0) -> Tuple[int, str, str]:
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", errors="replace").strip()
    err = stderr.read().decode("utf-8", errors="replace").strip()
    return exit_code, out, err


class RemoteDatasetUploader:
    """Thread-safe background uploader with local sync state persistence and `.150` connection probing."""

    def __init__(self, local_state_dir: Path | str, initial_cfg: Optional[RemoteTargetConfig] = None) -> None:
        self.local_state_dir = Path(local_state_dir).expanduser().resolve()
        self.local_state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cfg = initial_cfg if initial_cfg is not None else RemoteTargetConfig()

        # Pre-populate from optional transient env vars (never written to disk)
        if not self._cfg.jump_password and os.environ.get("VLA_JUMP_PASSWORD"):
            self._cfg.jump_password = os.environ["VLA_JUMP_PASSWORD"]
        if not self._cfg.remote_password and os.environ.get("VLA_REMOTE_PASSWORD"):
            self._cfg.remote_password = os.environ["VLA_REMOTE_PASSWORD"]

        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._inflight: set[Tuple[str, str]] = set()
        self._unlimited_overrides: set[Tuple[str, str]] = set()
        self._running = False
        self._worker: Optional[threading.Thread] = None

        self._last_probe: Dict[str, Any] = {
            "connected": False,
            "message": "尚未测试连接（请点击「测试 .150 连接」或填入会话密码）",
            "checked_at": None,
        }
        self._journal_cache: Dict[str, Dict[str, Any]] = {}

    def _journal_path(self, repo_id: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "__" for ch in repo_id.strip("/"))
        return self.local_state_dir / f"{safe or 'default'}.json"

    def _load_journal(self, repo_id: str) -> Dict[str, Any]:
        if repo_id in self._journal_cache:
            return self._journal_cache[repo_id]
        p = self._journal_path(repo_id)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                self._journal_cache[repo_id] = data
                return data
            except Exception:
                pass
        data = {"repo_id": repo_id, "episodes": {}}
        self._journal_cache[repo_id] = data
        return data

    def _save_journal(self, repo_id: str, data: Dict[str, Any]) -> None:
        self._journal_cache[repo_id] = data
        p = self._journal_path(repo_id)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._upload_loop, name="remote-uploader-150", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait({"_stop": True})
        except Exception:
            pass

    def get_config(self) -> RemoteTargetConfig:
        with self._lock:
            return RemoteTargetConfig(**self._cfg.__dict__)

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for key in (
                "remote_host",
                "remote_user",
                "jump_host",
                "jump_user",
                "remote_lerobot_home",
                "remote_raw_root",
                "repo_id",
                "raw_dataset_name",
            ):
                if key in patch and patch[key] is not None:
                    setattr(self._cfg, key, str(patch[key]).strip())
            for int_key in ("remote_port", "jump_port"):
                if int_key in patch and patch[int_key] is not None:
                    setattr(self._cfg, int_key, int(patch[int_key]))
            for bool_key in ("sync_raw_npz", "auto_upload", "cleanup_local_after_sync"):
                if bool_key in patch and patch[bool_key] is not None:
                    setattr(self._cfg, bool_key, bool(patch[bool_key]))
            if "max_upload_mbs" in patch and patch["max_upload_mbs"] is not None:
                self._cfg.max_upload_mbs = max(0.0, float(patch["max_upload_mbs"]))
            # Passwords updated only when non-empty string explicitly provided (allow clearing with empty if flag set)
            if "remote_password" in patch and patch["remote_password"] is not None:
                pw = str(patch["remote_password"])
                if pw or patch.get("allow_empty_password"):
                    self._cfg.remote_password = pw
            if "jump_password" in patch and patch["jump_password"] is not None:
                jpw = str(patch["jump_password"])
                if jpw or patch.get("allow_empty_password"):
                    self._cfg.jump_password = jpw

            # Optional convenience: parse full pasted target path like
            # "/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/lerobot/g1_brainco_data/my_task46"
            full_path = patch.get("full_remote_lerobot_dir")
            if full_path and str(full_path).strip():
                fp = str(full_path).strip().rstrip("/")
                if "/lerobot/" in fp:
                    head, tail = fp.split("/lerobot/", 1)
                    self._cfg.remote_lerobot_home = head + "/lerobot"
                    self._cfg.repo_id = tail.strip("/")
                else:
                    p = PurePosixPath(fp)
                    if len(p.parts) >= 3:
                        self._cfg.remote_lerobot_home = str(p.parent.parent)
                        self._cfg.repo_id = f"{p.parent.name}/{p.name}"
            return self._cfg.public_dict()

    def test_connection(self) -> Dict[str, Any]:
        cfg = self.get_config()
        remote_dir = cfg.full_remote_lerobot_dir()
        raw_dir = cfg.full_remote_raw_npz_dir()
        jump_c = None
        target_c = None
        try:
            jump_c, target_c = _connect_paramiko_dual_hop(cfg, timeout=8.0)
            base_check = cfg.remote_lerobot_home.rstrip("/") or "/"
            cmd = (
                f"df -BG {shlex.quote(base_check)} 2>/dev/null | tail -n 1; "
                f"echo '---INFO---'; "
                f"cat {shlex.quote(remote_dir + '/meta/info.json')} 2>/dev/null || echo '{{}}'; "
                f"echo '---RAW_COUNT---'; "
                f"ls -1 {shlex.quote(raw_dir)}/*.npz 2>/dev/null | wc -l"
            )
            rc, out, err = _exec_remote_text(target_c, cmd, timeout=10.0)
            parts = out.split("---INFO---")
            df_line = parts[0].strip()
            free_gb = None
            df_toks = df_line.split()
            if len(df_toks) >= 4 and df_toks[3].endswith("G"):
                try:
                    free_gb = int(df_toks[3][:-1])
                except ValueError:
                    free_gb = None
            rem_info = {}
            raw_cnt = 0
            if len(parts) > 1:
                sub = parts[1].split("---RAW_COUNT---")
                try:
                    rem_info = json.loads(sub[0].strip() or "{}")
                except Exception:
                    rem_info = {}
                if len(sub) > 1:
                    try:
                        raw_cnt = int(sub[1].strip())
                    except ValueError:
                        raw_cnt = 0
            result = {
                "connected": True,
                "message": f"已连上 {cfg.remote_user}@{cfg.remote_host}",
                "checked_at": time.strftime("%H:%M:%S"),
                "remote_lerobot_dir": remote_dir,
                "remote_raw_npz_dir": raw_dir,
                "remote_total_episodes": int(rem_info.get("total_episodes", 0)),
                "remote_total_frames": int(rem_info.get("total_frames", 0)),
                "remote_raw_npz_count": raw_cnt,
                "remote_free_gb": free_gb,
                "rc": rc,
                "stderr": err,
            }
        except Exception as exc:
            result = {
                "connected": False,
                "message": f"连接失败: {exc}",
                "checked_at": time.strftime("%H:%M:%S"),
                "remote_lerobot_dir": remote_dir,
                "remote_raw_npz_dir": raw_dir,
            }
        finally:
            if target_c is not None:
                target_c.close()
            if jump_c is not None:
                jump_c.close()
        with self._lock:
            self._last_probe = result
        return result

    def pull_remote_meta_to_local(self, local_dataset_dir: Path) -> Dict[str, Any]:
        """Pull `meta/{info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl}` from `.150`
        so a fresh local directory can seamlessly resume numbering after existing remote episodes.
        Refuses to clobber local `meta/` when local already has strictly MORE episodes than remote.
        """
        cfg = self.get_config()
        remote_meta = cfg.full_remote_lerobot_dir().rstrip("/") + "/meta"
        local_meta = Path(local_dataset_dir) / "meta"
        local_meta.mkdir(parents=True, exist_ok=True)
        local_total = 0
        local_info_p = local_meta / "info.json"
        if local_info_p.exists():
            try:
                local_total = int(json.loads(local_info_p.read_text(encoding="utf-8")).get("total_episodes", 0))
            except Exception:
                local_total = 0
        jump_c = None
        target_c = None
        pulled: List[str] = []
        try:
            jump_c, target_c = _connect_paramiko_dual_hop(cfg, timeout=8.0)
            sftp = target_c.open_sftp()
            try:
                remote_total = 0
                try:
                    with sftp.open(f"{remote_meta}/info.json", "r") as rf:
                        remote_total = int(json.loads(rf.read().decode("utf-8")).get("total_episodes", 0))
                except OSError:
                    remote_total = 0
                if local_total > remote_total:
                    raise RuntimeError(
                        f"拉取拦截：本地已有 {local_total} 条分集，多于远端 .150 的 {remote_total} 条！"
                        f"直接拉取会覆盖丢失本地未同步分集的元数据，请先同步待传分集。"
                    )
                for fname in ("info.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
                    rpath = f"{remote_meta}/{fname}"
                    lpath = local_meta / fname
                    tmp_l = local_meta / (fname + ".tmp")
                    try:
                        sftp.get(rpath, str(tmp_l))
                        os.replace(tmp_l, lpath)
                        pulled.append(fname)
                    except OSError:
                        if tmp_l.exists():
                            tmp_l.unlink(missing_ok=True)
            finally:
                sftp.close()
        finally:
            if target_c is not None:
                target_c.close()
            if jump_c is not None:
                jump_c.close()
        return {"ok": len(pulled) > 0, "pulled_files": pulled, "remote_meta_dir": remote_meta}

    def enqueue_episode(self, ep_info: IngestedEpisodeInfo, local_dataset_dir: Path) -> None:
        cfg = self.get_config()
        ep_key = f"{ep_info.episode_index:06d}"
        with self._lock:
            journal = self._load_journal(ep_info.repo_id)
            journal["episodes"][ep_key] = {
                "episode_index": ep_info.episode_index,
                "num_frames": ep_info.num_frames,
                "duration_s": ep_info.duration_s,
                "prompt": ep_info.prompt,
                "mask_mode": ep_info.mask_mode,
                "parquet_rel_path": ep_info.parquet_rel_path,
                "parquet_abs_path": ep_info.parquet_abs_path,
                "raw_npz_abs_path": ep_info.raw_npz_abs_path,
                "raw_dataset_name": ep_info.raw_dataset_name,
                "parquet_kb": round(ep_info.parquet_bytes / 1024.0, 1),
                "raw_npz_kb": round(ep_info.raw_npz_bytes / 1024.0, 1),
                "local_dataset_dir": str(local_dataset_dir),
                "status": "queued" if cfg.auto_upload else "local_only",
                "remote_target": cfg.full_remote_lerobot_dir(),
                "error": "",
                "updated_at": time.strftime("%H:%M:%S"),
            }
            self._save_journal(ep_info.repo_id, journal)
            should_enqueue = False
            if cfg.auto_upload:
                job_id = (ep_info.repo_id, ep_key)
                if job_id not in self._inflight:
                    self._inflight.add(job_id)
                    should_enqueue = True

        if should_enqueue:
            self._queue.put(
                {
                    "repo_id": ep_info.repo_id,
                    "ep_key": ep_key,
                    "local_dataset_dir": str(local_dataset_dir),
                }
            )

    def sync_all_pending(
        self,
        repo_id: str,
        local_dataset_dir: Path,
        *,
        unlimited_speed: bool = False,
    ) -> int:
        queued_keys: List[str] = []
        with self._lock:
            journal = self._load_journal(repo_id)
            for ep_key, rec in sorted(journal["episodes"].items()):
                job_id = (repo_id, ep_key)
                st = rec.get("status")
                if st == "synced":
                    continue
                if st in ("uploading", "queued") or job_id in self._inflight:
                    # Already queued or uploading: never enqueue a duplicate job; optionally upgrade to full speed.
                    if unlimited_speed:
                        self._unlimited_overrides.add(job_id)
                    continue
                rec["status"] = "queued"
                rec["error"] = ""
                rec["local_dataset_dir"] = str(local_dataset_dir)
                self._inflight.add(job_id)
                if unlimited_speed:
                    self._unlimited_overrides.add(job_id)
                queued_keys.append(ep_key)
            self._save_journal(repo_id, journal)
        for ep_key in queued_keys:
            self._queue.put(
                {
                    "repo_id": repo_id,
                    "ep_key": ep_key,
                    "local_dataset_dir": str(local_dataset_dir),
                    "unlimited_speed": bool(unlimited_speed),
                }
            )
        return len(queued_keys)

    def upload_episode_blocking(
        self,
        repo_id: str,
        ep_key: str,
        local_dataset_dir: Path,
        *,
        unlimited_speed: bool = False,
    ) -> Dict[str, Any]:
        """Synchronously upload one episode's Parquet + current `meta/*` (+ optional raw `.npz`) to `.150`."""
        cfg = self.get_config()
        job_id = (repo_id, ep_key)
        # Use job's repo_id so switching repo_id mid-queue still uploads to the right folder
        remote_lerobot_dir = f"{cfg.remote_lerobot_home.rstrip('/')}/{repo_id.strip('/')}"

        with self._lock:
            if job_id in self._unlimited_overrides:
                unlimited_speed = True
                self._unlimited_overrides.discard(job_id)
            rate_cap = 0.0 if unlimited_speed else float(cfg.max_upload_mbs)
            journal = self._load_journal(repo_id)
            rec = journal["episodes"].get(ep_key)
            if rec is None:
                raise KeyError(f"Episode {ep_key} not found in sync journal for {repo_id}")
            if rec.get("status") == "synced":
                # Idempotent guard: already synced cleanly; never re-upload or overwrite status with error.
                return dict(rec)
            rec["status"] = "uploading"
            rec["error"] = ""
            rec["updated_at"] = time.strftime("%H:%M:%S")
            self._save_journal(repo_id, journal)
            parquet_rel = rec["parquet_rel_path"]
            parquet_abs = Path(rec["parquet_abs_path"])
            raw_npz_abs = Path(rec["raw_npz_abs_path"]) if rec.get("raw_npz_abs_path") else None
            raw_name = rec.get("raw_dataset_name") or derive_raw_dataset_name(repo_id)
            expected_pq_kb = float(rec.get("parquet_kb") or 0.0)
            already_cleaned_locally = bool(rec.get("local_cleaned"))
            ep_idx = int(rec.get("episode_index", int(ep_key)))

        remote_raw_npz_dir = f"{cfg.remote_raw_root.rstrip('/')}/{raw_name}/npz"
        local_pq_bytes = parquet_abs.stat().st_size if parquet_abs.exists() else None
        t0 = time.monotonic()
        jump_c = None
        target_c = None
        try:
            jump_c, target_c = _connect_paramiko_dual_hop(cfg, timeout=10.0)
            sftp = target_c.open_sftp()
            try:
                remote_parquet = f"{remote_lerobot_dir}/{parquet_rel}"
                # If a previously synced & locally cleaned episode was somehow re-queued, reconcile directly
                # by verifying the exact remote file still exists with matching size.
                if local_pq_bytes is None and already_cleaned_locally:
                    st_rem = sftp.stat(remote_parquet)
                    rem_sz = int(getattr(st_rem, "st_size", st_rem["size"] if isinstance(st_rem, dict) else 0))
                    if expected_pq_kb > 0.0 and abs(rem_sz / 1024.0 - expected_pq_kb) <= 0.25:
                        already_on_remote = True
                    else:
                        raise RuntimeError(f"本地已清理 {parquet_rel} 且远端文件大小不匹配 ({rem_sz} B)")
                else:
                    # 0. Overwrite protection before touching any remote data or metadata.
                    #    Allows idempotent reconciliation ONLY when exact local byte size matches remote.
                    already_on_remote = _check_remote_overwrite_guard(
                        sftp=sftp,
                        local_dataset_dir=Path(local_dataset_dir),
                        remote_lerobot_dir=remote_lerobot_dir,
                        parquet_rel=parquet_rel,
                        episode_index=ep_idx,
                        local_parquet_bytes=local_pq_bytes,
                        allow_verified_same_size=True,
                    )

                # 1. Upload Parquet episode atomically (skip if exact byte-identical copy already on .150)
                if not already_on_remote:
                    _sftp_put_atomic(sftp, parquet_abs, remote_parquet, max_upload_mbs=rate_cap)

                # 2. Upload meta/* atomically (info.json last as commit point)
                local_meta = Path(local_dataset_dir) / "meta"
                for fname in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl", "info.json"):
                    lp = local_meta / fname
                    if lp.exists():
                        _sftp_put_atomic(sftp, lp, f"{remote_lerobot_dir}/meta/{fname}", max_upload_mbs=0.0)

                # 3. Optionally upload separated raw `.npz` sidecar (skip if exact byte-identical copy exists)
                remote_npz: Optional[str] = None
                if cfg.sync_raw_npz and raw_npz_abs is not None and raw_npz_abs.exists():
                    remote_npz = f"{remote_raw_npz_dir}/{raw_npz_abs.name}"
                    need_put_npz = True
                    try:
                        st_n = sftp.stat(remote_npz)
                        rem_n_sz = int(getattr(st_n, "st_size", st_n["size"] if isinstance(st_n, dict) else -1))
                        if rem_n_sz == raw_npz_abs.stat().st_size:
                            need_put_npz = False
                    except OSError:
                        need_put_npz = True
                    if need_put_npz:
                        _sftp_put_atomic(sftp, raw_npz_abs, remote_npz, max_upload_mbs=rate_cap)

                # 4. Optional verified local cleanup (only after remote byte size matches; NEVER touches meta/)
                cleaned_parquet = False
                cleaned_npz = False
                freed_bytes = 0
                if cfg.cleanup_local_after_sync:
                    try:
                        rem_pq_size = sftp.stat(remote_parquet).st_size
                    except OSError:
                        rem_pq_size = None
                    ok_pq, fb_pq = _safe_unlink_verified_file(parquet_abs, rem_pq_size)
                    cleaned_parquet = ok_pq
                    freed_bytes += fb_pq

                    if remote_npz is not None and raw_npz_abs is not None:
                        try:
                            rem_npz_size = sftp.stat(remote_npz).st_size
                        except OSError:
                            rem_npz_size = None
                        ok_npz, fb_npz = _safe_unlink_verified_file(raw_npz_abs, rem_npz_size)
                        cleaned_npz = ok_npz
                        freed_bytes += fb_npz
            finally:
                sftp.close()

            elapsed_s = round(time.monotonic() - t0, 2)
            with self._lock:
                journal = self._load_journal(repo_id)
                rec = journal["episodes"][ep_key]
                rec["status"] = "synced"
                rec["remote_target"] = remote_lerobot_dir
                rec["remote_raw_dir"] = remote_raw_npz_dir if cfg.sync_raw_npz else None
                rec["upload_s"] = elapsed_s
                if cleaned_parquet:
                    rec["local_cleaned"] = True
                if cleaned_npz:
                    rec["local_raw_cleaned"] = True
                rec["error"] = ""
                rec["updated_at"] = time.strftime("%H:%M:%S")
                self._save_journal(repo_id, journal)
                clean_note = f", 已清本地 {freed_bytes / 1048576.0:.1f}MB" if freed_bytes > 0 else ""
                self._last_probe = {
                    **self._last_probe,
                    "connected": True,
                    "message": f"最近同步成功 (ep_{ep_key}, {elapsed_s}s{clean_note})",
                    "checked_at": time.strftime("%H:%M:%S"),
                    "remote_lerobot_dir": remote_lerobot_dir,
                    "remote_raw_npz_dir": remote_raw_npz_dir,
                }
                return dict(rec)
        except Exception as exc:
            err_msg = str(exc)
            with self._lock:
                journal = self._load_journal(repo_id)
                rec = journal["episodes"][ep_key]
                rec["status"] = "failed"
                rec["error"] = err_msg
                rec["updated_at"] = time.strftime("%H:%M:%S")
                self._save_journal(repo_id, journal)
                self._last_probe = {
                    **self._last_probe,
                    "connected": False,
                    "message": f"上传失败 (ep_{ep_key}): {err_msg}",
                    "checked_at": time.strftime("%H:%M:%S"),
                }
                return dict(rec)
        finally:
            if target_c is not None:
                target_c.close()
            if jump_c is not None:
                jump_c.close()

    def cleanup_synced_local_files(self, repo_id: str) -> Dict[str, Any]:
        """Verify already-synced episodes exist with matching byte size on `.150`, then delete local
        `.parquet`/`.npz` copies while keeping local `meta/` untouched for seamless resume.
        """
        cfg = self.get_config()
        remote_lerobot_dir = f"{cfg.remote_lerobot_home.rstrip('/')}/{repo_id.strip('/')}"
        with self._lock:
            journal = self._load_journal(repo_id)
            candidates = [
                (ep_key, dict(rec))
                for ep_key, rec in sorted(journal["episodes"].items())
                if rec.get("status") == "synced"
            ]

        deleted_pq = 0
        deleted_npz = 0
        freed_bytes = 0
        skipped = 0
        cleaned_pq_keys: List[str] = []
        cleaned_npz_keys: List[str] = []

        if not candidates:
            return {
                "ok": True,
                "deleted_parquet": 0,
                "deleted_npz": 0,
                "freed_mb": 0.0,
                "skipped": 0,
                "message": "没有可清理的已同步本地文件",
            }

        jump_c = None
        target_c = None
        try:
            jump_c, target_c = _connect_paramiko_dual_hop(cfg, timeout=10.0)
            sftp = target_c.open_sftp()
            try:
                for ep_key, rec in candidates:
                    pq_abs = Path(rec["parquet_abs_path"]) if rec.get("parquet_abs_path") else None
                    pq_rel = rec.get("parquet_rel_path", "")
                    if pq_abs is not None and pq_abs.exists() and pq_rel:
                        rem_base = str(rec.get("remote_target") or remote_lerobot_dir).rstrip("/")
                        try:
                            rem_size = sftp.stat(f"{rem_base}/{pq_rel}").st_size
                        except OSError:
                            rem_size = None
                        ok, fb = _safe_unlink_verified_file(pq_abs, rem_size)
                        if ok:
                            deleted_pq += 1
                            freed_bytes += fb
                            cleaned_pq_keys.append(ep_key)
                        else:
                            skipped += 1

                    npz_abs = Path(rec["raw_npz_abs_path"]) if rec.get("raw_npz_abs_path") else None
                    rem_raw_dir = rec.get("remote_raw_dir")
                    if npz_abs is not None and npz_abs.exists() and rem_raw_dir:
                        try:
                            rem_npz_size = sftp.stat(f"{str(rem_raw_dir).rstrip('/')}/{npz_abs.name}").st_size
                        except OSError:
                            rem_npz_size = None
                        ok_n, fb_n = _safe_unlink_verified_file(npz_abs, rem_npz_size)
                        if ok_n:
                            deleted_npz += 1
                            freed_bytes += fb_n
                            cleaned_npz_keys.append(ep_key)
            finally:
                sftp.close()
        finally:
            if target_c is not None:
                target_c.close()
            if jump_c is not None:
                jump_c.close()

        with self._lock:
            journal = self._load_journal(repo_id)
            for ep_key in cleaned_pq_keys:
                if ep_key in journal["episodes"]:
                    journal["episodes"][ep_key]["local_cleaned"] = True
            for ep_key in cleaned_npz_keys:
                if ep_key in journal["episodes"]:
                    journal["episodes"][ep_key]["local_raw_cleaned"] = True
            self._save_journal(repo_id, journal)

        freed_mb = round(freed_bytes / 1048576.0, 1)
        return {
            "ok": True,
            "deleted_parquet": deleted_pq,
            "deleted_npz": deleted_npz,
            "freed_mb": freed_mb,
            "skipped": skipped,
            "message": f"已核验 .150 并清理本地 {deleted_pq} 个 Parquet + {deleted_npz} 个 NPZ，释放 {freed_mb} MB（meta/ 已保留）",
        }

    def _upload_loop(self) -> None:
        while self._running:
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job.get("_stop"):
                break
            job_id = (str(job["repo_id"]), str(job["ep_key"]))
            try:
                self.upload_episode_blocking(
                    repo_id=job_id[0],
                    ep_key=job_id[1],
                    local_dataset_dir=Path(job["local_dataset_dir"]),
                    unlimited_speed=bool(job.get("unlimited_speed", False)),
                )
            except Exception:
                pass
            finally:
                with self._lock:
                    self._inflight.discard(job_id)
                    self._unlimited_overrides.discard(job_id)
                self._queue.task_done()

    def status_dict(self, repo_id: str) -> Dict[str, Any]:
        with self._lock:
            journal = self._load_journal(repo_id)
            eps = list(journal["episodes"].values())
            eps.sort(key=lambda x: int(x.get("episode_index", 0)), reverse=True)
            synced_n = sum(1 for e in eps if e.get("status") == "synced")
            pending_n = sum(1 for e in eps if e.get("status") in ("queued", "uploading", "failed", "local_only"))
            return {
                "config": self._cfg.public_dict(),
                "probe": dict(self._last_probe),
                "queue_size": self._queue.qsize(),
                "synced_episodes": synced_n,
                "pending_episodes": pending_n,
                "episodes": eps[:50],
            }
