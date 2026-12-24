"""OpenPI WebSocket client (`serve_policy.py` RFC6455 + `msgpack_numpy` protocol) with
automatic dual-hop SSH local port-forwarding (`127.0.0.1:<tunnel_port> -> .172 -> .150:<vla_port>`)
and remote checkpoint switching on `.150`.

Session passwords live strictly in process RAM and are never written to disk or git.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
import select
import shlex
import socket
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import msgpack
try:
    from msgpack import _cmsgpack as _raw_msgpack
except ImportError:  # pragma: no cover
    from msgpack import fallback as _raw_msgpack  # type: ignore
import numpy as np
import paramiko

from . import (
    DEFAULT_JUMP_HOST,
    DEFAULT_JUMP_PORT,
    DEFAULT_JUMP_USER,
    DEFAULT_LOCAL_TUNNEL_PORT,
    DEFAULT_REMOTE_PORT,
    DEFAULT_REMOTE_USER,
    DEFAULT_VLA_HOST,
    DEFAULT_VLA_PORT,
)


# ---------------------------------------------------------------------------
# Bit-compatible port of `openpi_client.msgpack_numpy`
# (Immune to global `msgpack_numpy.patch()` monkey-patching!)
# ---------------------------------------------------------------------------
def _encode_tree_for_openpi(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported ndarray dtype: {obj.dtype}")
        return {
            b"__ndarray__": True,
            b"data": np.ascontiguousarray(obj).tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": list(obj.shape),
        }
    if isinstance(obj, np.generic):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported np.generic dtype: {obj.dtype}")
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    if isinstance(obj, dict):
        return {k: _encode_tree_for_openpi(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_tree_for_openpi(v) for v in obj]
    return obj


def _decode_tree_from_openpi(obj: Any) -> Any:
    if isinstance(obj, dict):
        if b"__ndarray__" in obj or "__ndarray__" in obj:
            data = obj.get(b"data", obj.get("data"))
            dtype = obj.get(b"dtype", obj.get("dtype"))
            shape = obj.get(b"shape", obj.get("shape"))
            return np.ndarray(buffer=data, dtype=np.dtype(dtype), shape=tuple(shape)).copy()
        if b"__npgeneric__" in obj or "__npgeneric__" in obj:
            data = obj.get(b"data", obj.get("data"))
            dtype = obj.get(b"dtype", obj.get("dtype"))
            return np.dtype(dtype).type(data)
        return {
            (k.decode("utf-8") if isinstance(k, bytes) else k): _decode_tree_from_openpi(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_decode_tree_from_openpi(v) for v in obj]
    return obj


def packb_numpy(obj: Any) -> bytes:
    # Call unpatched C/fallback msgpack directly so global `msgpack_numpy.patch()` cannot hijack wire format
    return _raw_msgpack.Packer(use_bin_type=True).pack(_encode_tree_for_openpi(obj))


def unpackb_numpy(raw: bytes) -> Any:
    # With raw=False, msgpack `bin` keys (`b"__ndarray__"`, `b"data"`) stay bytes while msgpack `str` decodes to str
    raw_tree = _raw_msgpack.unpackb(raw, raw=False)
    return _decode_tree_from_openpi(raw_tree)


# ---------------------------------------------------------------------------
# Zero-dependency RFC6455 Binary WebSocket Client
# ---------------------------------------------------------------------------
class MinimalRFC6455Client:
    """Fast synchronous binary WebSocket client tailored for OpenPI `WebsocketPolicyServer`."""

    def __init__(self, host: str, port: int, timeout_s: float = 30.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self._sock = socket.create_connection((self.host, self.port), timeout=min(timeout_s, 10.0))
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(timeout_s)
        self._handshake()

    def _handshake(self) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET / HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)

        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("EOF during WebSocket HTTP Upgrade handshake")
            buf.extend(chunk)
            if len(buf) > 32768:
                raise ConnectionError("Oversized WebSocket HTTP Upgrade response")

        hdr_end = buf.index(b"\r\n\r\n") + 4
        hdr_text = bytes(buf[:hdr_end]).decode("latin1")
        self._rx_leftover = bytearray(buf[hdr_end:])
        status_line = hdr_text.splitlines()[0] if hdr_text else ""
        if "101" not in status_line:
            raise ConnectionError(f"WebSocket Upgrade rejected: {status_line}")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept.lower() not in hdr_text.lower():
            raise ConnectionError("WebSocket Sec-WebSocket-Accept mismatch")

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._rx_leftover:
            take = min(n, len(self._rx_leftover))
            out.extend(self._rx_leftover[:take])
            del self._rx_leftover[:take]
        while len(out) < n:
            chunk = self._sock.recv(max(4096, n - len(out)))
            if not chunk:
                raise ConnectionError("WebSocket closed unexpectedly (EOF)")
            need = n - len(out)
            if len(chunk) <= need:
                out.extend(chunk)
            else:
                out.extend(chunk[:need])
                self._rx_leftover.extend(chunk[need:])
        return bytes(out)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        length = len(payload)
        mask_key = os.urandom(4)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)

        if length > 0:
            arr = np.frombuffer(payload, dtype=np.uint8)
            mask = np.frombuffer(mask_key, dtype=np.uint8)
            masked = np.bitwise_xor(arr, mask[np.arange(length) & 3]).tobytes()
        else:
            masked = b""
        self._sock.sendall(bytes(header) + masked)

    def send_binary(self, payload: bytes) -> None:
        self._send_frame(0x2, payload)

    def recv_message(self) -> bytes | str:
        msg_opcode: Optional[int] = None
        fragments: List[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            plen = b2 & 0x7F
            if plen == 126:
                (plen,) = struct.unpack("!H", self._recv_exact(2))
            elif plen == 127:
                (plen,) = struct.unpack("!Q", self._recv_exact(8))
            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(plen)
            if mask_key is not None and plen > 0:
                arr = np.frombuffer(payload, dtype=np.uint8)
                mask = np.frombuffer(mask_key, dtype=np.uint8)
                payload = np.bitwise_xor(arr, mask[np.arange(plen) & 3]).tobytes()

            if opcode == 0x9:  # Ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                try:
                    self._send_frame(0x8, b"")
                except Exception:
                    pass
                raise ConnectionError("WebSocket closed by server")

            if opcode != 0x0:
                msg_opcode = opcode
            fragments.append(payload)
            if fin:
                full = b"".join(fragments)
                if msg_opcode == 0x1:
                    return full.decode("utf-8", errors="replace")
                return full

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


DEFAULT_MODELS_ROOT = "/data/nvme/LLM1/xuyan/G1_OpenHLM/models"
DEFAULT_CKPT_BASE_DIR = (
    "/data/nvme/LLM1/xuyan/G1_OpenHLM/models/runs/brainco_dual_s3_real_teleop/s3_real_teleop200_bs64_20k"
)


# ---------------------------------------------------------------------------
# In-Process Dual-Hop SSH Tunnel + Remote `.150` VLA Server Manager
# ---------------------------------------------------------------------------
@dataclass
class VLAServerEndpointConfig:
    vla_host: str = DEFAULT_VLA_HOST
    vla_port: int = DEFAULT_VLA_PORT
    use_ssh_tunnel: str = "auto"  # "auto" | "direct" | "tunnel"
    local_tunnel_port: int = DEFAULT_LOCAL_TUNNEL_PORT
    remote_user: str = DEFAULT_REMOTE_USER
    remote_ssh_port: int = DEFAULT_REMOTE_PORT
    jump_host: str = DEFAULT_JUMP_HOST
    jump_port: int = DEFAULT_JUMP_PORT
    jump_user: str = DEFAULT_JUMP_USER
    active_checkpoint: str = "5000"
    # Session-only in RAM
    remote_password: str = ""
    jump_password: str = ""

    def public_dict(self) -> Dict[str, Any]:
        return {
            "vla_host": self.vla_host,
            "vla_port": self.vla_port,
            "use_ssh_tunnel": self.use_ssh_tunnel,
            "local_tunnel_port": self.local_tunnel_port,
            "remote_user": self.remote_user,
            "jump_host": self.jump_host,
            "jump_user": self.jump_user,
            "active_checkpoint": self.active_checkpoint,
            "has_remote_password": bool(self.remote_password),
            "has_jump_password": bool(self.jump_password),
        }


def _open_paramiko_ssh(cfg: VLAServerEndpointConfig, timeout: float = 8.0) -> Tuple[Optional[paramiko.SSHClient], paramiko.SSHClient]:
    jump_c: Optional[paramiko.SSHClient] = None
    sock = None
    if cfg.jump_host.strip():
        jump_c = paramiko.SSHClient()
        jump_c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        jkw: Dict[str, Any] = {
            "hostname": cfg.jump_host.strip(),
            "port": int(cfg.jump_port),
            "username": cfg.jump_user.strip(),
            "timeout": timeout,
            "allow_agent": True,
            "look_for_keys": True,
        }
        if cfg.jump_password:
            jkw["password"] = cfg.jump_password
        try:
            jump_c.connect(**jkw)
            tr = jump_c.get_transport()
            if tr is None:
                raise RuntimeError("Jump host SSH transport unavailable")
            sock = tr.open_channel(
                "direct-tcpip",
                (cfg.vla_host.strip(), int(cfg.remote_ssh_port)),
                ("127.0.0.1", 0),
                timeout=timeout,
            )
        except Exception:
            jump_c.close()
            raise

    target_c = paramiko.SSHClient()
    target_c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    tkw: Dict[str, Any] = {
        "hostname": cfg.vla_host.strip(),
        "port": int(cfg.remote_ssh_port),
        "username": cfg.remote_user.strip(),
        "timeout": timeout,
        "allow_agent": True,
        "look_for_keys": True,
    }
    if sock is not None:
        tkw["sock"] = sock
    if cfg.remote_password:
        tkw["password"] = cfg.remote_password
    try:
        target_c.connect(**tkw)
    except Exception:
        target_c.close()
        if jump_c is not None:
            jump_c.close()
        raise
    return jump_c, target_c


class DualHopPortForwarder:
    """Lightweight in-process local TCP forwarder (`127.0.0.1:local_port -> target_ssh -> 127.0.0.1:vla_port`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._srv_sock: Optional[socket.socket] = None
        self._jump_c: Optional[paramiko.SSHClient] = None
        self._target_c: Optional[paramiko.SSHClient] = None
        self._thread: Optional[threading.Thread] = None
        self.bound_port: int = 0

    def is_alive(self) -> bool:
        with self._lock:
            if not self._running or self._target_c is None:
                return False
            tr = self._target_c.get_transport()
            return bool(tr is not None and tr.is_active())

    def start(self, cfg: VLAServerEndpointConfig) -> int:
        self.stop()
        jump_c, target_c = _open_paramiko_ssh(cfg, timeout=8.0)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind(("127.0.0.1", int(cfg.local_tunnel_port)))
        except OSError:
            srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        srv.settimeout(0.5)
        bound_port = int(srv.getsockname()[1])

        with self._lock:
            self._jump_c = jump_c
            self._target_c = target_c
            self._srv_sock = srv
            self.bound_port = bound_port
            self._running = True
            self._thread = threading.Thread(
                target=self._accept_loop,
                args=(int(cfg.vla_port),),
                name="vla-ssh-tunnel",
                daemon=True,
            )
            self._thread.start()
        return bound_port

    def stop(self) -> None:
        with self._lock:
            self._running = False
            srv = self._srv_sock
            tc = self._target_c
            jc = self._jump_c
            self._srv_sock = None
            self._target_c = None
            self._jump_c = None
        if srv is not None:
            try:
                srv.close()
            except Exception:
                pass
        if tc is not None:
            try:
                tc.close()
            except Exception:
                pass
        if jc is not None:
            try:
                jc.close()
            except Exception:
                pass

    def _accept_loop(self, remote_vla_port: int) -> None:
        while True:
            with self._lock:
                if not self._running or self._srv_sock is None or self._target_c is None:
                    break
                srv = self._srv_sock
                tc = self._target_c
            try:
                client_sock, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                tr = tc.get_transport()
                if tr is None or not tr.is_active():
                    client_sock.close()
                    break
                chan = tr.open_channel(
                    "direct-tcpip",
                    ("127.0.0.1", remote_vla_port),
                    client_sock.getsockname(),
                    timeout=5.0,
                )
            except Exception:
                client_sock.close()
                continue
            threading.Thread(target=self._pump_pair, args=(client_sock, chan), daemon=True).start()

    @staticmethod
    def _pump_pair(sock: socket.socket, chan: paramiko.Channel) -> None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                r, _, _ = select.select([sock, chan], [], [], 1.0)
                if sock in r:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chan.sendall(data)
                if chan in r:
                    data = chan.recv(65536)
                    if not data:
                        break
                    sock.sendall(data)
        except Exception:
            pass
        finally:
            try:
                chan.close()
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass


class OpenPIPolicyConnectionManager:
    """Thread-safe OpenPI WebSocket client manager with direct/SSH-tunnel auto-routing & remote checkpoint switcher."""

    def __init__(self, initial_cfg: Optional[VLAServerEndpointConfig] = None) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._cfg = initial_cfg if initial_cfg is not None else VLAServerEndpointConfig()
        if not self._cfg.jump_password and os.environ.get("VLA_JUMP_PASSWORD"):
            self._cfg.jump_password = os.environ["VLA_JUMP_PASSWORD"]
        if not self._cfg.remote_password and os.environ.get("VLA_REMOTE_PASSWORD"):
            self._cfg.remote_password = os.environ["VLA_REMOTE_PASSWORD"]

        self._tunnel = DualHopPortForwarder()
        self._ws: Optional[MinimalRFC6455Client] = None
        self._route_mode: str = "disconnected"  # "direct" | "ssh_tunnel" | "disconnected"
        self.server_metadata: Dict[str, Any] = {}
        self.last_error: str = ""
        self.last_infer_ms: float = 0.0
        self.infer_ms_ema: float = 0.0
        self.last_gpu_ms: float = 0.0
        self.gpu_ms_ema: float = 0.0
        self.last_net_ms: float = 0.0
        self.net_ms_ema: float = 0.0
        self.last_decode_ms: float = 0.0
        self.last_payload_kb: float = 0.0
        self.last_rtc_active: bool = False
        self.last_num_steps: int = 10
        self.total_inferences: int = 0
        self._switching: bool = False
        self._switch_status_msg: str = ""
        self._switch_gen: int = 0

    def get_config(self) -> VLAServerEndpointConfig:
        with self._lock:
            return VLAServerEndpointConfig(**self._cfg.__dict__)

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        reconnect_needed = False
        with self._lock:
            for k in ("vla_host", "use_ssh_tunnel", "remote_user", "jump_host", "jump_user", "active_checkpoint"):
                if k in patch and patch[k] is not None and str(patch[k]).strip():
                    new_v = str(patch[k]).strip()
                    if getattr(self._cfg, k) != new_v:
                        setattr(self._cfg, k, new_v)
                        if k != "active_checkpoint":
                            reconnect_needed = True
            for ik in ("vla_port", "local_tunnel_port", "remote_ssh_port", "jump_port"):
                if ik in patch and patch[ik] is not None:
                    new_i = int(patch[ik])
                    if getattr(self._cfg, ik) != new_i:
                        setattr(self._cfg, ik, new_i)
                        reconnect_needed = True
            if "remote_password" in patch and patch["remote_password"]:
                self._cfg.remote_password = str(patch["remote_password"])
            if "jump_password" in patch and patch["jump_password"]:
                self._cfg.jump_password = str(patch["jump_password"])
        if reconnect_needed:
            self.disconnect()
        return self.status_dict()

    def disconnect(self, cancel_switch: bool = True) -> None:
        if cancel_switch:
            with self._lock:
                self._switch_gen += 1
                self._switching = False
                self._switch_status_msg = ""
        with self._infer_lock:
            if self._ws is not None:
                self._ws.close()
                self._ws = None
            self._route_mode = "disconnected"
        self._tunnel.stop()

    def _connect_ws_locked(self, timeout_s: float = 12.0) -> MinimalRFC6455Client:
        if self._ws is not None:
            return self._ws

        cfg = self.get_config()
        if isinstance(cfg.use_ssh_tunnel, bool):
            mode_pref = "tunnel" if cfg.use_ssh_tunnel else "direct"
        else:
            mode_pref = str(cfg.use_ssh_tunnel).strip().lower()
            if mode_pref == "true":
                mode_pref = "tunnel"
            elif mode_pref == "false":
                mode_pref = "direct"
        errors: List[str] = []

        # 1. Try direct LAN WebSocket first unless user forced "tunnel"
        if mode_pref in ("auto", "direct"):
            try:
                ws = MinimalRFC6455Client(cfg.vla_host, cfg.vla_port, timeout_s=min(3.5, timeout_s))
                ws._sock.settimeout(timeout_s)
                first = ws.recv_message()
                if isinstance(first, str):
                    ws.close()
                    raise RuntimeError(f"Unexpected text handshake: {first}")
                self.server_metadata = unpackb_numpy(first)
                self._ws = ws
                self._route_mode = "direct"
                self.last_error = ""
                return ws
            except Exception as exc:
                errors.append(f"direct({cfg.vla_host}:{cfg.vla_port}): {exc}")

        # 2. Fall back to in-process Dual-Hop SSH tunnel
        if mode_pref in ("auto", "tunnel"):
            try:
                if not self._tunnel.is_alive():
                    self._tunnel.start(cfg)
                ws = MinimalRFC6455Client("127.0.0.1", self._tunnel.bound_port, timeout_s=timeout_s)
                first = ws.recv_message()
                if isinstance(first, str):
                    ws.close()
                    raise RuntimeError(f"Unexpected text handshake: {first}")
                self.server_metadata = unpackb_numpy(first)
                self._ws = ws
                self._route_mode = "ssh_tunnel"
                self.last_error = ""
                return ws
            except Exception as exc:
                errors.append(f"ssh_tunnel(via {cfg.jump_host or 'direct-ssh'}): {exc}")

        err_str = " | ".join(errors) or "Unable to connect to VLA server"
        self.last_error = err_str
        self._route_mode = "disconnected"
        raise ConnectionError(err_str)

    def test_connect(self) -> Dict[str, Any]:
        with self._infer_lock:
            if self._ws is not None:
                self._ws.close()
                self._ws = None
            self._connect_ws_locked(timeout_s=10.0)
        with self._lock:
            self._switch_gen += 1
            self._switching = False
            self._switch_status_msg = ""
        return self.status_dict()

    def infer(self, obs_request: Dict[str, Any]) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """Execute one synchronous VLA inference call (thread-safe); auto-reconnects once on drop."""
        payload = packb_numpy(obs_request)
        payload_kb = round(len(payload) / 1024.0, 1)
        with self._infer_lock:
            t0 = time.perf_counter()
            for attempt in range(2):
                try:
                    ws = self._connect_ws_locked(timeout_s=45.0)
                    ws.send_binary(payload)
                    raw_resp = ws.recv_message()
                    if isinstance(raw_resp, str):
                        raise RuntimeError(f"VLA server error: {raw_resp}")
                    resp = unpackb_numpy(raw_resp)
                    actions = np.asarray(resp["actions"], dtype=np.float32)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    srv_t = resp.get("server_timing", {}) if isinstance(resp, dict) else {}
                    pol_t = resp.get("policy_timing", {}) if isinstance(resp, dict) else {}
                    srv_infer_ms = float(srv_t.get("infer_ms", 0.0) or 0.0)
                    gpu_ms = float(srv_t.get("gpu_ms", pol_t.get("infer_ms", 0.0)) or 0.0)
                    dec_ms = float(srv_t.get("decode_ms", 0.0) or 0.0)
                    net_ms = max(0.0, dt_ms - srv_infer_ms) if srv_infer_ms > 0.0 else 0.0

                    self.last_infer_ms = round(dt_ms, 1)
                    self.infer_ms_ema = round(
                        dt_ms if self.infer_ms_ema <= 0.0 else (0.8 * self.infer_ms_ema + 0.2 * dt_ms), 1
                    )
                    self.last_gpu_ms = round(gpu_ms, 1)
                    self.gpu_ms_ema = round(
                        gpu_ms if self.gpu_ms_ema <= 0.0 else (0.8 * self.gpu_ms_ema + 0.2 * gpu_ms), 1
                    )
                    self.last_net_ms = round(net_ms, 1)
                    self.net_ms_ema = round(
                        net_ms if self.net_ms_ema <= 0.0 else (0.8 * self.net_ms_ema + 0.2 * net_ms), 1
                    )
                    self.last_decode_ms = round(dec_ms, 1)
                    self.last_payload_kb = payload_kb
                    self.last_rtc_active = bool(srv_t.get("rtc_active", False))
                    if "num_steps" in srv_t:
                        self.last_num_steps = int(srv_t["num_steps"])
                    self.total_inferences += 1
                    self.last_error = ""
                    return actions, dt_ms, resp
                except Exception as exc:
                    self.last_error = str(exc)
                    if self._ws is not None:
                        self._ws.close()
                        self._ws = None
                    self._route_mode = "disconnected"
                    if attempt == 1:
                        raise
        raise RuntimeError("Unreachable")

    def _wait_and_reconnect_after_switch(self, gen: int, step_clean: str, timeout_s: float = 180.0) -> None:
        """Background poller that automatically reconnects after `.150` finishes loading the new checkpoint."""
        deadline = time.monotonic() + float(timeout_s)
        # Wait briefly so the old serve_policy.py process has fully exited before probing port 8012
        for _ in range(12):
            time.sleep(0.5)
            with self._lock:
                if self._switch_gen != gen:
                    return

        attempt = 0
        while time.monotonic() < deadline:
            with self._lock:
                if self._switch_gen != gen:
                    return
                attempt += 1
                elapsed = int(timeout_s - max(0.0, deadline - time.monotonic()))
                self._switch_status_msg = f"正在等待 .150 加载权重 {step_clean} 并自动重连 ({elapsed}s)..."
            try:
                with self._infer_lock:
                    if self._ws is not None:
                        self._ws.close()
                        self._ws = None
                    self._connect_ws_locked(timeout_s=6.0)
                with self._lock:
                    if self._switch_gen == gen:
                        self._switching = False
                        self._switch_status_msg = f"已切换至权重 {step_clean} 并自动重连成功"
                        self.last_error = ""
                return
            except Exception:
                # Expected while H200 is still loading checkpoint weights (~20-35s)
                with self._lock:
                    if self._switch_gen == gen:
                        self.last_error = ""
                time.sleep(2.0)

        with self._lock:
            if self._switch_gen == gen:
                self._switching = False
                self._switch_status_msg = ""
                self.last_error = f"权重 {step_clean} 加载超时（>{int(timeout_s)}s），请检查 .150 tmux 111:vla_server 后重试"

    def switch_remote_checkpoint(self, step_or_path: str, policy_config: str = "brainco_dual_s3_real_teleop") -> Dict[str, Any]:
        """Remotely restart `.150`'s `tmux 111:vla_server` on a chosen checkpoint (`4000`, `5000`, `7000`, etc.)
        and automatically reconnect in the background once H200 finishes loading.
        """
        self.disconnect(cancel_switch=True)
        cfg = self.get_config()
        step_clean = str(step_or_path).strip()
        if not step_clean:
            raise ValueError("权重步数或绝对路径不能为空")
        jump_c, target_c = _open_paramiko_ssh(cfg, timeout=10.0)
        try:
            cmd = (
                "bash -lc "
                + shlex.quote(
                    f"pkill -INT -f '[s]erve_policy.py --port {int(cfg.vla_port)}' 2>/dev/null || true; "
                    f"sleep 1; "
                    f"tmux has-session -t 111 2>/dev/null || tmux new-session -d -s 111; "
                    f"tmux kill-window -t 111:vla_server 2>/dev/null || true; "
                    f"tmux new-window -t 111: -n vla_server "
                    f"\"bash /data/nvme/LLM1/xuyan/G1_OpenHLM/logs/scripts/run_vla_server_real.sh "
                    f"{shlex.quote(step_clean)} {int(cfg.vla_port)} 10 {shlex.quote(policy_config)}; exec bash\""
                )
            )
            _, stdout, stderr = target_c.exec_command(cmd, timeout=15.0)
            rc = stdout.channel.recv_exit_status()
            err = stderr.read().decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise RuntimeError(f"切换远端权重失败 (rc={rc}): {err}")
        finally:
            target_c.close()
            if jump_c is not None:
                jump_c.close()
        with self._lock:
            self._cfg.active_checkpoint = step_clean
            self._switch_gen += 1
            gen = self._switch_gen
            self._switching = True
            self._switch_status_msg = f"正在等待 .150 加载权重 {step_clean} 并自动重连..."
            self.last_error = ""
        threading.Thread(
            target=self._wait_and_reconnect_after_switch,
            args=(gen, step_clean),
            name=f"vla-switch-reconnect-{gen}",
            daemon=True,
        ).start()
        return {
            "ok": True,
            "message": f"已通知 .150 切换权重至 {step_clean}，后台正自动等待 H200 加载（约 20~35 秒）并自动重连...",
            "status": self.status_dict(),
        }

    def list_remote_checkpoints(self, base_dir: Optional[str] = None) -> Dict[str, Any]:
        """Scan a remote run directory (or single checkpoint leaf directory) on `.150` via SSH."""
        cfg = self.get_config()
        d_clean = (str(base_dir).strip() if base_dir else DEFAULT_CKPT_BASE_DIR).rstrip("/")
        if not d_clean or not d_clean.startswith("/"):
            raise ValueError("请输入远端 .150 上的绝对路径（以 / 开头）")
        jump_c, target_c = _open_paramiko_ssh(cfg, timeout=10.0)
        try:
            script = (
                f"D={shlex.quote(d_clean)}\n"
                "if [ ! -d \"$D\" ]; then echo '__NOT_FOUND__'; exit 0; fi\n"
                "if [ -f \"$D/model.safetensors\" ] || [ -f \"$D/metadata.pt\" ] || [ -d \"$D/params\" ]; then\n"
                "  echo '__DIRECT_CKPT__'\n"
                "  exit 0\n"
                "fi\n"
                "for sub in \"$D\"/*; do\n"
                "  [ -d \"$sub\" ] || continue\n"
                "  name=$(basename \"$sub\")\n"
                "  if [ -f \"$sub/model.safetensors\" ] || [ -f \"$sub/metadata.pt\" ] || [ -d \"$sub/params\" ] || [[ \"$name\" =~ ^[0-9]+$ ]]; then\n"
                "    echo \"$name\"\n"
                "  fi\n"
                "done\n"
            )
            _, stdout, stderr = target_c.exec_command("bash -lc " + shlex.quote(script), timeout=10.0)
            rc = stdout.channel.recv_exit_status()
            out = stdout.read().decode("utf-8", errors="replace").strip()
            err = stderr.read().decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise RuntimeError(f"扫描远端目录失败 (rc={rc}): {err}")
        finally:
            target_c.close()
            if jump_c is not None:
                jump_c.close()

        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if "__NOT_FOUND__" in lines:
            raise FileNotFoundError(f".150 上不存在目录: {d_clean}")
        if "__DIRECT_CKPT__" in lines:
            leaf_name = os.path.basename(d_clean)
            return {
                "ok": True,
                "base_dir": d_clean,
                "is_direct_ckpt": True,
                "checkpoints": [{"step": leaf_name, "path": d_clean}],
            }

        def _sort_key(name: str) -> Tuple[int, int, str]:
            return (1, int(name), name) if name.isdigit() else (0, 0, name)

        steps_sorted = sorted(lines, key=_sort_key, reverse=True)
        return {
            "ok": True,
            "base_dir": d_clean,
            "is_direct_ckpt": False,
            "checkpoints": [{"step": s, "path": f"{d_clean}/{s}"} for s in steps_sorted],
        }

    def browse_remote_models(self, root_dir: Optional[str] = None) -> Dict[str, Any]:
        """Scan the full model directory hierarchy under `/data/nvme/LLM1/xuyan/G1_OpenHLM/models` on `.150`,
        returning cascading folders, per-run checkpoints, policy configs, and real computed epochs.
        """
        cfg = self.get_config()
        root_clean = (str(root_dir).strip() if root_dir else DEFAULT_MODELS_ROOT).rstrip("/")
        if not root_clean or not root_clean.startswith("/"):
            raise ValueError("模型根目录必须是远端绝对路径（以 / 开头）")

        remote_py = r"""
import glob, json, os, sys
import torch

ROOT = sys.argv[1].rstrip("/")
DATASETS_ROOT = "/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/lerobot"
KNOWN_RUN_FRAMES = {
    # 62-episode snapshot before g1_brainco_real_teleop46 expanded to 200 episodes
    "s3_real_teleop_bs64_7k": (54831, 62),
}

if not os.path.isdir(ROOT):
    print(json.dumps({"ok": False, "error": f".150 上不存在模型根目录: {ROOT}"}))
    sys.exit(0)

repo_stats = {}
for info_path in glob.glob(os.path.join(DATASETS_ROOT, "**", "meta", "info.json"), recursive=True):
    try:
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        repo_name = os.path.basename(os.path.dirname(os.path.dirname(info_path)))
        repo_stats[repo_name] = (int(info.get("total_frames") or 0), int(info.get("total_episodes") or 0))
    except Exception:
        pass

def is_ckpt_leaf(p):
    return (
        os.path.isfile(os.path.join(p, "model.safetensors"))
        or os.path.isfile(os.path.join(p, "metadata.pt"))
        or os.path.isdir(os.path.join(p, "params"))
    )

def read_run_meta(run_path, step_dirs):
    run_name = os.path.basename(run_path)
    policy_config = ""
    batch_size = None
    total_frames = None
    total_episodes = None
    for s in step_dirs:
        mp = os.path.join(run_path, s, "metadata.pt")
        if os.path.isfile(mp):
            try:
                d = torch.load(mp, map_location="cpu", weights_only=False)
                c = d.get("config", {}) if isinstance(d, dict) else {}
                policy_config = str(c.get("name") or "")
                bs = c.get("batch_size")
                batch_size = int(bs) if bs else None
                data = c.get("data", {}) if isinstance(c, dict) else {}
                if run_name in KNOWN_RUN_FRAMES:
                    total_frames, total_episodes = KNOWN_RUN_FRAMES[run_name]
                else:
                    rw = data.get("repo_weights")
                    if isinstance(rw, dict) and rw:
                        tf, te = 0, 0
                        for k in rw.keys():
                            rn = str(k).rstrip("/").split("/")[-1]
                            if rn in repo_stats:
                                tf += repo_stats[rn][0]
                                te += repo_stats[rn][1]
                        if tf > 0:
                            total_frames, total_episodes = tf, te
                    elif data.get("repo_id"):
                        rn = str(data.get("repo_id")).rstrip("/").split("/")[-1]
                        if rn in repo_stats and repo_stats[rn][0] > 0:
                            total_frames, total_episodes = repo_stats[rn]
            except Exception:
                pass
            break
    return policy_config, batch_size, total_frames, total_episodes

def sort_step_key(name):
    return (1, int(name), name) if name.isdigit() else (0, 0, name)

def scan_dir(d):
    name = os.path.basename(d) or d
    if d != ROOT and is_ckpt_leaf(d):
        return {
            "name": name,
            "path": d,
            "type": "run",
            "policy_config": "brainco_dual_s3_real_teleop",
            "batch_size": None,
            "total_frames": None,
            "total_episodes": None,
            "checkpoints": [{"step": name, "path": d, "epoch": None, "label": name}],
        }
    try:
        entries = sorted(os.listdir(d))
    except OSError:
        return None
    sub_dirs = [e for e in entries if not e.startswith(".") and os.path.isdir(os.path.join(d, e))]
    ckpt_subs = [e for e in sub_dirs if is_ckpt_leaf(os.path.join(d, e))]
    numeric_ckpts = [e for e in ckpt_subs if e.isdigit()]
    if numeric_ckpts:
        steps_sorted = sorted(ckpt_subs, key=sort_step_key, reverse=True)
        pcfg, bs, tf, te = read_run_meta(d, steps_sorted)
        ckpts = []
        for s in steps_sorted:
            ep = None
            if s.isdigit() and bs and tf and tf > 0:
                ep = round(int(s) * int(bs) / float(tf), 1)
            lbl = f"step {s} (~{ep:.1f} epoch)" if ep is not None else f"step {s}"
            ckpts.append({"step": s, "path": os.path.join(d, s), "epoch": ep, "label": lbl})
        return {
            "name": name,
            "path": d,
            "type": "run",
            "policy_config": pcfg or "brainco_dual_s3_real_teleop",
            "batch_size": bs,
            "total_frames": tf,
            "total_episodes": te,
            "checkpoints": ckpts,
        }

    children = []
    for e in sub_dirs:
        if e in ("norm_stats", "assets"):
            continue
        child = scan_dir(os.path.join(d, e))
        if child is not None:
            children.append(child)
    if not children:
        return None
    # Put `runs` first at root, and newer/higher-stage names first inside folders
    def _child_order(item):
        n = item["name"]
        if d == ROOT:
            return (0 if n == "runs" else 1, n)
        return (0 if item["type"] == "dir" else 1, n)
    children.sort(key=_child_order)
    if d != ROOT:
        # Sort run directories by latest modification time descending so newest trainings always appear first
        if all(c["type"] == "run" for c in children):
            children.sort(key=lambda x: os.path.getmtime(x["path"]), reverse=True)
        elif os.path.basename(d) == "runs":
            children.sort(key=lambda x: max((os.path.getmtime(c["path"]) for c in x.get("children", [])), default=os.path.getmtime(x["path"])), reverse=True)
    return {"name": name, "path": d, "type": "dir", "children": children}

tree = scan_dir(ROOT) or {"name": os.path.basename(ROOT), "path": ROOT, "type": "dir", "children": []}
print(json.dumps({"ok": True, "root": ROOT, "tree": tree}, ensure_ascii=False))
"""
        jump_c, target_c = _open_paramiko_ssh(cfg, timeout=10.0)
        try:
            cmd = (
                "CUDA_VISIBLE_DEVICES='' "
                "/home/LLM1/xuyan/my_project/G1/OpenHLM/src/openpi4OpenHLM/.venv/bin/python - "
                + shlex.quote(root_clean)
            )
            stdin, stdout, stderr = target_c.exec_command(cmd, timeout=20.0)
            stdin.write(remote_py)
            stdin.channel.shutdown_write()
            rc = stdout.channel.recv_exit_status()
            out = stdout.read().decode("utf-8", errors="replace").strip()
            err = stderr.read().decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise RuntimeError(f"扫描模型目录树失败 (rc={rc}): {err}")
        finally:
            target_c.close()
            if jump_c is not None:
                jump_c.close()

        last_line = [ln.strip() for ln in out.splitlines() if ln.strip()][-1] if out else ""
        res = json.loads(last_line)
        if not res.get("ok"):
            raise FileNotFoundError(res.get("error") or f"无法扫描模型目录: {root_clean}")
        return res

    def stop_remote_server(self) -> Dict[str, Any]:
        """Stop `.150`'s `serve_policy.py` process & `tmux 111:vla_server` window to release GPU VRAM."""
        self.disconnect(cancel_switch=True)
        cfg = self.get_config()
        port_i = int(cfg.vla_port)
        jump_c, target_c = _open_paramiko_ssh(cfg, timeout=10.0)
        try:
            script = (
                f"pkill -INT -f '[s]erve_policy.py --port {port_i}' 2>/dev/null || true\n"
                "sleep 1.2\n"
                f"if pgrep -f '[s]erve_policy.py --port {port_i}' >/dev/null 2>&1; then\n"
                f"  pkill -9 -f '[s]erve_policy.py --port {port_i}' 2>/dev/null || true\n"
                "  sleep 0.5\n"
                "fi\n"
                "tmux kill-window -t 111:vla_server 2>/dev/null || true\n"
                f"if pgrep -f '[s]erve_policy.py --port {port_i}' >/dev/null 2>&1; then\n"
                "  echo '__STILL_RUNNING__'\n"
                "else\n"
                "  echo '__STOPPED__'\n"
                "fi\n"
                "nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true\n"
            )
            _, stdout, stderr = target_c.exec_command("bash -lc " + shlex.quote(script), timeout=15.0)
            rc = stdout.channel.recv_exit_status()
            out = stdout.read().decode("utf-8", errors="replace").strip()
            err = stderr.read().decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise RuntimeError(f"停止远端推理服失败 (rc={rc}): {err}")
        finally:
            target_c.close()
            if jump_c is not None:
                jump_c.close()

        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if "__STILL_RUNNING__" in lines:
            raise RuntimeError(f".150 上端口 {port_i} 的 serve_policy.py 仍在运行，请手动检查")

        gpu_info = ""
        for ln in lines:
            if ln not in ("__STOPPED__", "__STILL_RUNNING__"):
                gpu_info = ln
                break

        msg = "已停止 .150 推理服并释放显存"
        if gpu_info:
            msg += f"（当前 GPU 已用/空闲/总计：{gpu_info}）"
        msg += "，现在可放心关闭本机终端。"

        with self._lock:
            self._switching = False
            self._switch_status_msg = msg
            self.server_metadata = {}
            self.last_error = ""

        return {
            "ok": True,
            "stopped": True,
            "gpu_memory": gpu_info,
            "message": msg,
            "status": self.status_dict(),
        }

    def status_dict(self) -> Dict[str, Any]:
        cfg = self.get_config()
        with self._lock:
            switching = self._switching
            switch_msg = self._switch_status_msg
        return {
            "connected": self._ws is not None and self._route_mode != "disconnected",
            "switching": switching,
            "switch_message": switch_msg,
            "route_mode": self._route_mode,
            "tunnel_port": self._tunnel.bound_port if self._tunnel.is_alive() else None,
            "last_infer_ms": self.last_infer_ms,
            "infer_ms_ema": self.infer_ms_ema,
            "last_gpu_ms": self.last_gpu_ms,
            "gpu_ms_ema": self.gpu_ms_ema,
            "last_net_ms": self.last_net_ms,
            "net_ms_ema": self.net_ms_ema,
            "last_decode_ms": self.last_decode_ms,
            "last_payload_kb": self.last_payload_kb,
            "last_rtc_active": self.last_rtc_active,
            "last_num_steps": self.last_num_steps,
            "total_inferences": self.total_inferences,
            "server_metadata": self.server_metadata,
            "last_error": self.last_error,
            "config": cfg.public_dict(),
        }
