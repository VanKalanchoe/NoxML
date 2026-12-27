"""Reader for NoxML binary demonstration recordings (.nrec) used by Behavioral Cloning and GAIL."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

NREC_MAGIC = 0x4345524E  # "NREC"
NREC_VERSION = 1


@dataclass
class DemoHeader:
    behavior_name: str
    schema_hash: int
    obs_dim: int
    continuous_dim: int
    discrete_branch_sizes: List[int]
    total_mask_size: int


@dataclass
class DemoDataset:
    header: DemoHeader
    observations: np.ndarray        # [N, obs_dim] float32
    continuous_actions: np.ndarray  # [N, cont_dim] float32
    discrete_actions: np.ndarray    # [N, disc_branches] int32
    rewards: np.ndarray             # [N] float32
    end_reasons: np.ndarray         # [N] uint8


def load_nrec(path: str | Path) -> DemoDataset:
    raw = Path(path).read_bytes()
    mv = memoryview(raw)
    pos = 0

    def unpack(fmt: str):
        nonlocal pos
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, mv, pos)
        pos += sz
        return vals[0] if len(vals) == 1 else vals

    def read_bytes(n: int) -> bytes:
        nonlocal pos
        out = bytes(mv[pos : pos + n])
        pos += n
        return out

    magic, version = unpack("<II")
    if magic != NREC_MAGIC or version != NREC_VERSION:
        raise ValueError(f"Invalid .nrec file: magic=0x{magic:08X} version={version}")

    name_len = unpack("<I")
    beh_name = read_bytes(name_len).decode("utf-8")
    schema_hash, obs_dim, cont_dim, disc_count = unpack("<QIII")
    disc_sizes = [unpack("<I") for _ in range(disc_count)]
    mask_size, ep_count = unpack("<II")

    obs_list, cont_list, disc_list, rew_list, end_list = [], [], [], [], []
    for _ in range(ep_count):
        _total_rew, step_count = unpack("<fI")
        for _ in range(step_count):
            obs_n = unpack("<I")
            obs_list.append(np.frombuffer(read_bytes(obs_n * 4), dtype=np.float32).copy())
            cont_n = unpack("<I")
            cont_list.append(np.frombuffer(read_bytes(cont_n * 4), dtype=np.float32).copy())
            disc_n = unpack("<I")
            disc_list.append(np.frombuffer(read_bytes(disc_n * 4), dtype=np.int32).copy())
            mask_n = unpack("<I")
            _ = read_bytes(mask_n)
            rew, end_r = unpack("<fB")
            rew_list.append(rew)
            end_list.append(end_r)

    header = DemoHeader(beh_name, schema_hash, obs_dim, cont_dim, disc_sizes, mask_size)
    return DemoDataset(
        header=header,
        observations=np.stack(obs_list, axis=0) if obs_list else np.zeros((0, obs_dim), dtype=np.float32),
        continuous_actions=np.stack(cont_list, axis=0) if cont_list and cont_dim > 0 else np.zeros((len(obs_list), cont_dim), dtype=np.float32),
        discrete_actions=np.stack(disc_list, axis=0) if disc_list and disc_count > 0 else np.zeros((len(obs_list), disc_count), dtype=np.int32),
        rewards=np.asarray(rew_list, dtype=np.float32),
        end_reasons=np.asarray(end_list, dtype=np.uint8),
    )
