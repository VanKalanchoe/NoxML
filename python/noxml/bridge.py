"""Wire-compatible Python IPC client matching NoxML src/Bridge/Protocol.h."""

from __future__ import annotations

import ctypes
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROTOCOL_MAGIC = 0x504D584E  # "NXMP"
PROTOCOL_VERSION = 1

MSG_HANDSHAKE_REQ = 1
MSG_HANDSHAKE_ACK = 2
MSG_STEP_DATA = 3
MSG_STEP_ACTIONS = 4
MSG_SHUTDOWN = 5


@dataclass
class BehaviorInfo:
    name: str
    schema_hash: int
    obs_dim: int
    continuous_dim: int
    discrete_branch_sizes: List[int]
    memory_type: int
    memory_layers: int
    memory_hidden_size: int


@dataclass
class StepPacket:
    global_step: int
    agent_ids: np.ndarray        # [N] uint32
    behavior_ids: np.ndarray     # [N] uint32
    group_ids: np.ndarray        # [N] uint32
    rewards: np.ndarray          # [N] float32
    group_rewards: np.ndarray    # [N] float32
    end_reasons: np.ndarray      # [N] uint8 (0=None, 1=Terminated, 2=Truncated)
    observations: List[np.ndarray]
    action_masks: List[np.ndarray]
    metrics: Dict[str, float] = field(default_factory=dict)


class _Reader:
    def __init__(self, buf: bytes):
        self.buf = memoryview(buf)
        self.pos = 0

    def unpack(self, fmt: str):
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += sz
        return vals[0] if len(vals) == 1 else vals

    def read_bytes(self, n: int) -> bytes:
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def read_str(self) -> str:
        n = self.unpack("<I")
        return self.read_bytes(n).decode("utf-8")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


class TcpClientTransport:
    def __init__(self, host: str = "127.0.0.1", port: int = 5005, timeout: float = 30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(self, payload: bytes) -> None:
        self.sock.sendall(struct.pack("<I", len(payload)) + payload)

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        got = 0
        while got < n:
            chunk = self.sock.recv(n - got)
            if not chunk:
                raise ConnectionError("NoxML TCP connection closed by peer")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def receive(self) -> bytes:
        (length,) = struct.unpack("<I", self._recv_exact(4))
        return self._recv_exact(length) if length > 0 else b""

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class SharedMemClientTransport:
    """Win32 Shared Memory client matching NoxML SharedMemTransport.cpp byte-for-byte."""

    _HEADER_BYTES = 8
    _FILE_MAP_ALL_ACCESS = 0xF001F
    _EVENT_ALL_ACCESS = 0x1F0003
    _WAIT_OBJECT_0 = 0x0

    def __init__(self, name: str, buffer_bytes: int = 4 * 1024 * 1024, timeout_ms: int = 30_000):
        if sys.platform != "win32":
            raise NotImplementedError("SharedMemClientTransport currently supports Windows; use TcpClientTransport on Linux/macOS")
        self._k32 = ctypes.windll.kernel32
        self._buffer_bytes = buffer_bytes
        self._timeout_ms = timeout_ms
        self._slot_cap = (buffer_bytes - self._HEADER_BYTES) // 2

        shm_name = f"Local\\NoxML_SHM_{name}".encode("ascii")
        evt_h2c = f"Local\\NoxML_H2C_{name}".encode("ascii")
        evt_c2h = f"Local\\NoxML_C2H_{name}".encode("ascii")

        self._k32.OpenFileMappingA.restype = ctypes.c_void_p
        self._k32.MapViewOfFile.restype = ctypes.c_void_p
        self._k32.OpenEventA.restype = ctypes.c_void_p

        self._mapping = self._k32.OpenFileMappingA(self._FILE_MAP_ALL_ACCESS, False, shm_name)
        if not self._mapping:
            raise ConnectionError(f"OpenFileMappingA failed for '{name}'")
        self._view = self._k32.MapViewOfFile(self._mapping, self._FILE_MAP_ALL_ACCESS, 0, 0, buffer_bytes)
        if not self._view:
            self.close()
            raise ConnectionError(f"MapViewOfFile failed for '{name}'")
        self._evt_h2c = self._k32.OpenEventA(self._EVENT_ALL_ACCESS, False, evt_h2c)
        self._evt_c2h = self._k32.OpenEventA(self._EVENT_ALL_ACCESS, False, evt_c2h)
        if not self._evt_h2c or not self._evt_c2h:
            self.close()
            raise ConnectionError(f"OpenEventA failed for '{name}'")

    def send(self, payload: bytes) -> None:
        n = len(payload)
        if n > self._slot_cap:
            raise ValueError(f"SharedMem payload ({n}) exceeds slot capacity ({self._slot_cap})")
        ctypes.memmove(self._view + 4, struct.pack("<I", n), 4)
        if n > 0:
            ctypes.memmove(self._view + self._HEADER_BYTES + self._slot_cap, payload, n)
        self._k32.SetEvent(self._evt_c2h)

    def receive(self) -> bytes:
        res = self._k32.WaitForSingleObject(self._evt_h2c, self._timeout_ms)
        if res != self._WAIT_OBJECT_0:
            raise TimeoutError("SharedMemClientTransport timed out waiting for host")
        length = struct.unpack("<I", ctypes.string_at(self._view, 4))[0]
        if length > self._slot_cap:
            raise ValueError("SharedMemClientTransport corrupted length")
        return ctypes.string_at(self._view + self._HEADER_BYTES, length) if length > 0 else b""

    def close(self) -> None:
        if getattr(self, "_view", None):
            self._k32.UnmapViewOfFile(self._view)
            self._view = None
        for attr in ("_mapping", "_evt_h2c", "_evt_c2h"):
            h = getattr(self, attr, None)
            if h:
                self._k32.CloseHandle(h)
                setattr(self, attr, None)


def launch_env_processes(
    exe_path: str,
    n_parallel: int = 1,
    base_port: int = 5005,
    extra_args: Optional[Sequence[str]] = None,
    port_flag: str = "--port",
) -> Tuple[List[subprocess.Popen], List[int]]:
    """Spawns n_parallel headless NoxRuntime / CartPole worker processes on consecutive ports."""
    procs: List[subprocess.Popen] = []
    ports: List[int] = []
    for i in range(n_parallel):
        port = base_port + i
        cmd = [exe_path, *(extra_args or ()), port_flag, str(port)]
        procs.append(subprocess.Popen(cmd))
        ports.append(port)
    time.sleep(0.4)
    return procs, ports


class NoxMLClient:
    """High-level client speaking the NoxML binary protocol."""

    def __init__(self, transport: TcpClientTransport):
        self.transport = transport
        self.behaviors: List[BehaviorInfo] = []
        self.active_agent_count: int = 0

    def handshake(self, seed: int = 42, initial_params: Optional[Dict[str, float]] = None) -> List[BehaviorInfo]:
        raw = self.transport.receive()
        r = _Reader(raw)
        magic, version, msg_type = r.unpack("<IIB")
        if magic != PROTOCOL_MAGIC or msg_type != MSG_HANDSHAKE_REQ:
            raise ValueError(f"Unexpected handshake header: magic=0x{magic:08X} type={msg_type}")

        beh_count = r.unpack("<I")
        self.behaviors = []
        for _ in range(beh_count):
            name = r.read_str()
            schema_hash, obs_dim, cont_dim, disc_count = r.unpack("<QIII")
            disc_sizes = [r.unpack("<I") for _ in range(disc_count)]
            mem_type, mem_layers, mem_hidden = r.unpack("<BII")
            self.behaviors.append(
                BehaviorInfo(name, schema_hash, obs_dim, cont_dim, disc_sizes, mem_type, mem_layers, mem_hidden)
            )
        self.active_agent_count = r.unpack("<I")

        params = initial_params or {}
        ack = bytearray()
        ack += struct.pack("<IIBQ", PROTOCOL_MAGIC, PROTOCOL_VERSION, MSG_HANDSHAKE_ACK, seed)
        ack += struct.pack("<I", len(params))
        for k, v in params.items():
            ack += _pack_str(k) + struct.pack("<f", float(v))
        self.transport.send(bytes(ack))
        return self.behaviors

    def receive_step(self) -> StepPacket:
        raw = self.transport.receive()
        r = _Reader(raw)
        magic, _version, msg_type = r.unpack("<IIB")
        if magic != PROTOCOL_MAGIC or msg_type != MSG_STEP_DATA:
            raise ValueError(f"Unexpected step header: magic=0x{magic:08X} type={msg_type}")

        global_step, count = r.unpack("<QI")
        agent_ids = np.empty(count, dtype=np.uint32)
        behavior_ids = np.empty(count, dtype=np.uint32)
        group_ids = np.empty(count, dtype=np.uint32)
        rewards = np.empty(count, dtype=np.float32)
        group_rewards = np.empty(count, dtype=np.float32)
        end_reasons = np.empty(count, dtype=np.uint8)
        observations: List[np.ndarray] = []
        action_masks: List[np.ndarray] = []

        for i in range(count):
            aid, bid, gid, rew, grew, end_r = r.unpack("<IIIffB")
            agent_ids[i] = aid
            behavior_ids[i] = bid
            group_ids[i] = gid
            rewards[i] = rew
            group_rewards[i] = grew
            end_reasons[i] = end_r

            obs_n = r.unpack("<I")
            obs_bytes = r.read_bytes(obs_n * 4)
            observations.append(np.frombuffer(obs_bytes, dtype=np.float32).copy())

            mask_n = r.unpack("<I")
            mask_bytes = r.read_bytes(mask_n)
            action_masks.append(np.frombuffer(mask_bytes, dtype=np.uint8).copy())

        metric_count = r.unpack("<I")
        metrics: Dict[str, float] = {}
        for _ in range(metric_count):
            k = r.read_str()
            v = r.unpack("<f")
            metrics[k] = v

        return StepPacket(
            global_step=global_step,
            agent_ids=agent_ids,
            behavior_ids=behavior_ids,
            group_ids=group_ids,
            rewards=rewards,
            group_rewards=group_rewards,
            end_reasons=end_reasons,
            observations=observations,
            action_masks=action_masks,
            metrics=metrics,
        )

    def send_actions(
        self,
        agent_ids: np.ndarray,
        continuous_actions: List[np.ndarray],
        discrete_actions: List[np.ndarray],
        resets: Optional[np.ndarray] = None,
        seeds: Optional[np.ndarray] = None,
        params: Optional[Dict[str, float]] = None,
    ) -> None:
        n = len(agent_ids)
        buf = bytearray()
        buf += struct.pack("<IIBI", PROTOCOL_MAGIC, PROTOCOL_VERSION, MSG_STEP_ACTIONS, n)
        for i in range(n):
            do_reset = int(resets[i]) if resets is not None else 0
            seed = int(seeds[i]) if seeds is not None else 0
            cont = np.asarray(continuous_actions[i], dtype=np.float32).ravel()
            disc = np.asarray(discrete_actions[i], dtype=np.int32).ravel()
            buf += struct.pack("<IBQI", int(agent_ids[i]), do_reset, seed, cont.size)
            if cont.size > 0:
                buf += cont.tobytes()
            buf += struct.pack("<I", disc.size)
            if disc.size > 0:
                buf += disc.tobytes()

        p = params or {}
        buf += struct.pack("<I", len(p))
        for k, v in p.items():
            buf += _pack_str(k) + struct.pack("<f", float(v))
        self.transport.send(bytes(buf))

    def shutdown(self) -> None:
        try:
            self.transport.send(struct.pack("<IIB", PROTOCOL_MAGIC, PROTOCOL_VERSION, MSG_SHUTDOWN))
        except OSError:
            pass
        self.transport.close()
