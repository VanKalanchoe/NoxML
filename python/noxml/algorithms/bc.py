"""Behavioral Cloning (BC) trainer: learns directly from .nrec human/heuristic demonstrations."""

from __future__ import annotations

import argparse
import numpy as np

from ..exporter import ACT_NONE, ACT_TANH, export_nml_mlp
from ..recorder import load_nrec


def train_bc(
    demo_path: str,
    export_path: str = "bc_policy.nml",
    hidden_dim: int = 128,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ds = load_nrec(demo_path)
    hdr = ds.header
    obs_dim = hdr.obs_dim
    cont_dim = hdr.continuous_dim
    disc_sizes = hdr.discrete_branch_sizes
    out_dim = cont_dim + sum(disc_sizes)

    # Compute RunningObsNorm mean & inv_std from demonstration dataset
    obs_mean = ds.observations.mean(axis=0).astype(np.float32)
    obs_std = ds.observations.std(axis=0).astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_std * obs_std + 1e-5)).astype(np.float32)
    norm_obs = np.clip((ds.observations - obs_mean) * obs_inv_std, -5.0, 5.0)

    net = nn.Sequential(
        nn.Linear(obs_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, out_dim),
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    x_all = torch.from_numpy(norm_obs)
    y_cont = torch.from_numpy(ds.continuous_actions) if cont_dim > 0 else None
    y_disc = torch.from_numpy(ds.discrete_actions.astype(np.int64)) if disc_sizes else None

    n = x_all.shape[0]
    inds = np.arange(n)
    for ep in range(1, epochs + 1):
        np.random.shuffle(inds)
        ep_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            mb = inds[start : start + batch_size]
            out = net(x_all[mb])
            loss = torch.tensor(0.0)
            if cont_dim > 0 and y_cont is not None:
                loss = loss + F.mse_loss(out[:, :cont_dim], y_cont[mb])
            offset = cont_dim
            for br, sz in enumerate(disc_sizes):
                if y_disc is not None:
                    loss = loss + F.cross_entropy(out[:, offset : offset + sz], y_disc[mb, br])
                offset += sz
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            batches += 1
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"[noxml-bc] epoch={ep:3d}/{epochs}  loss={ep_loss / max(1, batches):.5f}")

    layers = [
        (net[0].weight.detach().numpy(), net[0].bias.detach().numpy(), ACT_TANH),
        (net[2].weight.detach().numpy(), net[2].bias.detach().numpy(), ACT_TANH),
        (net[4].weight.detach().numpy(), net[4].bias.detach().numpy(), ACT_NONE),
    ]
    export_nml_mlp(
        path=export_path,
        schema_hash=hdr.schema_hash,
        input_dim=obs_dim,
        continuous_dim=cont_dim,
        discrete_branch_sizes=disc_sizes,
        linear_layers=layers,
        obs_mean=obs_mean,
        obs_inv_std=obs_inv_std,
    )
    print(f"[noxml-bc] exported BC policy -> {export_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train a NoxML policy via Behavioral Cloning from a .nrec file")
    p.add_argument("demo", help="Path to .nrec recording")
    p.add_argument("--export", default="bc_policy.nml")
    p.add_argument("--epochs", type=int, default=50)
    args = p.parse_args()
    train_bc(args.demo, export_path=args.export, epochs=args.epochs)


if __name__ == "__main__":
    main()
