"""Full Soft Actor-Critic (SAC) continuous-control trainer for NoxML environments."""

from __future__ import annotations

import argparse
import copy
import time
from typing import List

import numpy as np

from ..exporter import ACT_NONE, ACT_RELU, ACT_TANH, export_nml_mlp
from ..gym_env import NoxMLVecEnv


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, act, rew, next_obs, terminated) -> None:
        for i in range(obs.shape[0]):
            self.obs[self.ptr] = obs[i]
            self.act[self.ptr] = act[i]
            self.rew[self.ptr] = rew[i]
            self.next_obs[self.ptr] = next_obs[i]
            self.done[self.ptr] = float(terminated[i])
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx]


def train_sac(
    host: str = "127.0.0.1",
    port: int = 5005,
    total_steps: int = 100_000,
    hidden_dim: int = 128,
    batch_size: int = 256,
    warmup_steps: int = 2000,
    gamma: float = 0.99,
    tau: float = 0.005,
    lr: float = 3e-4,
    export_path: str = "sac_policy.nml",
) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Normal

    env = NoxMLVecEnv(host=host, port=port)
    beh = env.behavior
    obs_dim = beh.obs_dim
    act_dim = beh.continuous_dim
    assert act_dim > 0, "SAC requires continuous actions"

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.mean = nn.Linear(hidden_dim, act_dim)
            self.log_std = nn.Linear(hidden_dim, act_dim)

        def sample(self, x: torch.Tensor):
            h = F.relu(self.fc2(F.relu(self.fc1(x))))
            mu = self.mean(h)
            log_std = torch.clamp(self.log_std(h), -20.0, 2.0)
            std = log_std.exp()
            dist = Normal(mu, std)
            z = dist.rsample()
            a = torch.tanh(z)
            logp = (dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
            return a, logp

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.q1 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
            self.q2 = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

        def forward(self, x, a):
            xa = torch.cat([x, a], dim=-1)
            return self.q1(xa), self.q2(xa)

    actor = Actor()
    critic = Critic()
    target_critic = copy.deepcopy(critic)
    log_alpha = torch.zeros(1, requires_grad=True)
    target_entropy = -float(act_dim)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    alpha_opt = torch.optim.Adam([log_alpha], lr=lr)

    buf = ReplayBuffer(200_000, obs_dim, act_dim)
    obs, _ = env.reset()
    n_envs = obs.shape[0]
    ep_ret = np.zeros(n_envs, dtype=np.float32)
    recent: List[float] = []
    steps_done = 0
    t0 = time.perf_counter()

    try:
        while steps_done < total_steps:
            if steps_done < warmup_steps:
                act = np.random.uniform(-1.0, 1.0, size=(n_envs, act_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    a_t, _ = actor.sample(torch.from_numpy(obs))
                    act = a_t.numpy().astype(np.float32)

            next_obs, rew, term, trunc, _ = env.step(continuous_actions=act)
            buf.add_batch(obs, act, rew, next_obs, term)
            obs = next_obs
            ep_ret += rew
            for i in np.where(term | trunc)[0]:
                recent.append(float(ep_ret[i]))
                ep_ret[i] = 0.0
            steps_done += n_envs

            if buf.size >= batch_size and steps_done >= warmup_steps:
                bo, ba, br, bno, bd = buf.sample(batch_size)
                bo_t = torch.from_numpy(bo)
                ba_t = torch.from_numpy(ba)
                br_t = torch.from_numpy(br).unsqueeze(-1)
                bno_t = torch.from_numpy(bno)
                bd_t = torch.from_numpy(bd).unsqueeze(-1)
                alpha = log_alpha.exp().detach()

                with torch.no_grad():
                    na, nlogp = actor.sample(bno_t)
                    tq1, tq2 = target_critic(bno_t, na)
                    target_q = br_t + gamma * (1.0 - bd_t) * (torch.min(tq1, tq2) - alpha * nlogp)

                q1, q2 = critic(bo_t, ba_t)
                c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                c_loss.backward()
                critic_opt.step()

                a_new, logp_new = actor.sample(bo_t)
                q1_new, q2_new = critic(bo_t, a_new)
                a_loss = (alpha * logp_new - torch.min(q1_new, q2_new)).mean()
                actor_opt.zero_grad()
                a_loss.backward()
                actor_opt.step()

                alpha_loss = -(log_alpha * (logp_new.detach() + target_entropy)).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - tau).add_(tau * p.data)

            if recent and steps_done % 5000 < n_envs:
                sps = steps_done / max(1e-3, time.perf_counter() - t0)
                print(f"[noxml-sac] steps={steps_done:7d}  mean_return(50)={np.mean(recent[-50:]):6.1f}  sps={sps:7.0f}")

        layers = [
            (actor.fc1.weight.detach().numpy(), actor.fc1.bias.detach().numpy(), ACT_RELU),
            (actor.fc2.weight.detach().numpy(), actor.fc2.bias.detach().numpy(), ACT_RELU),
            (actor.mean.weight.detach().numpy(), actor.mean.bias.detach().numpy(), ACT_TANH),
        ]
        export_nml_mlp(export_path, beh.schema_hash, obs_dim, act_dim, [], layers)
        print(f"[noxml-sac] exported SAC policy -> {export_path}")
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Train a continuous NoxML policy with Soft Actor-Critic (SAC)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--export", default="sac_policy.nml")
    args = p.parse_args()
    train_sac(host=args.host, port=args.port, total_steps=args.steps, export_path=args.export)


if __name__ == "__main__":
    main()
