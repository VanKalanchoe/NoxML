"""Export PyTorch policies to NoxML native zero-dependency .nml binary format AND standard .onnx."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

NML_MAGIC = 0x4C4D584E  # "NXML"
NML_VERSION = 1

ACT_NONE = 0
ACT_RELU = 1
ACT_TANH = 2
ACT_SILU = 3
ACT_GELU = 4
ACT_SIGMOID = 5

LAYER_LINEAR = 0
LAYER_LAYERNORM = 1
LAYER_ACTIVATION = 2
LAYER_GRU = 3
LAYER_LSTM = 4
LAYER_MHA = 5
LAYER_CONV2D = 6

MEM_NONE = 0
MEM_GRU = 1
MEM_LSTM = 2


@dataclass
class NmlLayer:
    kind: int
    activation: int = ACT_NONE
    in_dim: int = 0
    out_dim: int = 0
    num_heads: int = 1
    max_seq_len: int = 0
    in_height: int = 0
    in_width: int = 0
    epsilon: float = 1e-5
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    bias: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))


def _pack_floats(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    return struct.pack("<I", f32.size) + f32.tobytes()


def export_nml_model(
    path: str | Path,
    schema_hash: int,
    input_dim: int,
    continuous_dim: int,
    discrete_branch_sizes: Sequence[int],
    layers: Sequence[NmlLayer],
    memory_type: int = MEM_NONE,
    memory_layers: int = 0,
    memory_hidden_size: int = 0,
    obs_mean: Optional[np.ndarray] = None,
    obs_inv_std: Optional[np.ndarray] = None,
    obs_clip: float = 5.0,
) -> None:
    """Write any NoxML network (Linear, LayerNorm, GRU, LSTM, MultiHeadAttention, Conv2D + ObsNorm) to .nml."""
    buf = bytearray()
    buf += struct.pack("<IIQII", NML_MAGIC, NML_VERSION, int(schema_hash), int(input_dim), int(continuous_dim))
    buf += struct.pack("<I", len(discrete_branch_sizes))
    for sz in discrete_branch_sizes:
        buf += struct.pack("<I", int(sz))

    buf += struct.pack("<BII", int(memory_type), int(memory_layers), int(memory_hidden_size))

    if obs_mean is not None and obs_inv_std is not None:
        buf += struct.pack("<Bf", 1, float(obs_clip))
        buf += _pack_floats(obs_mean)
        buf += _pack_floats(obs_inv_std)
    else:
        buf += struct.pack("<Bf", 0, float(obs_clip))
        buf += struct.pack("<II", 0, 0)

    buf += struct.pack("<I", len(layers))
    for l in layers:
        buf += struct.pack(
            "<BBIIIIIIf",
            int(l.kind),
            int(l.activation),
            int(l.in_dim),
            int(l.out_dim),
            int(l.num_heads),
            int(l.max_seq_len),
            int(l.in_height),
            int(l.in_width),
            float(l.epsilon),
        )
        buf += _pack_floats(l.weights)
        buf += _pack_floats(l.bias)

    Path(path).write_bytes(bytes(buf))


def export_nml_mlp(
    path: str | Path,
    schema_hash: int,
    input_dim: int,
    continuous_dim: int,
    discrete_branch_sizes: Sequence[int],
    linear_layers: Sequence[Tuple[np.ndarray, Optional[np.ndarray], int]],
    obs_mean: Optional[np.ndarray] = None,
    obs_inv_std: Optional[np.ndarray] = None,
    obs_clip: float = 5.0,
) -> None:
    """Convenience wrapper for exporting sequential Linear+Activation MLPs."""
    nml_layers: List[NmlLayer] = []
    for weight, bias, act in linear_layers:
        w = np.ascontiguousarray(weight, dtype=np.float32)
        out_dim, in_dim = w.shape
        nml_layers.append(
            NmlLayer(
                kind=LAYER_LINEAR,
                activation=act,
                in_dim=in_dim,
                out_dim=out_dim,
                weights=w,
                bias=bias if bias is not None else np.zeros(0, dtype=np.float32),
            )
        )
    export_nml_model(
        path=path,
        schema_hash=schema_hash,
        input_dim=input_dim,
        continuous_dim=continuous_dim,
        discrete_branch_sizes=discrete_branch_sizes,
        layers=nml_layers,
        obs_mean=obs_mean,
        obs_inv_std=obs_inv_std,
        obs_clip=obs_clip,
    )


def export_onnx(model, input_dim: int, path: str | Path, opset: int = 17) -> None:
    """Exports a PyTorch policy module to standard .onnx for OnnxRuntimeBackend / Unity Sentis / UE5 NNE."""
    import torch

    model.eval()
    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=opset,
    )
