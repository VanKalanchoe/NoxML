"""Full PyTorch PPO trainer for NoxML: Continuous, Discrete, Multi-Discrete, Mixed, Action Masking, ObsNorm, GRU/LSTM, .nml/.onnx export."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import List, Optional, Tuple

import numpy as np

from ..bridge import launch_env_processes
from ..exporter import (
    ACT_NONE,
    ACT_TANH,
    LAYER_GRU,
    LAYER_LINEAR,
    LAYER_LSTM,
    MEM_GRU,
    MEM_LSTM,
    MEM_NONE,
    NmlLayer,
    export_nml_model,
    export_onnx,
)
from ..gym_env import NoxMLVecEnv


class RunningMeanStd:
    def __init__(self, shape: int, eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        inv_std = 1.0 / np.sqrt(self.var + 1e-5)
        return np.clip((x - self.mean) * inv_std, -clip, clip).astype(np.float32)

    def inv_std_f32(self) -> np.ndarray:
        return (1.0 / np.sqrt(self.var + 1e-5)).astype(np.float32)


def train_ppo(
    host: str = "127.0.0.1",
    port: int = 5005,
    env_exe: Optional[str] = None,
    env_args: Optional[List[str]] = None,
    total_steps: int = 60_000,
    rollout_steps: int = 128,
    hidden_dim: int = 64,
    use_gru: bool = False,
    recurrent: str = "none",
    normalize_obs: bool = True,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.003,
    epochs: int = 4,
    minibatch_size: int = 256,
    export_path: str = "policy.nml",
    export_onnx_path: Optional[str] = None,
    resume_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    tb_logdir: Optional[str] = None,
) -> None:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical, Normal

    writer = None
    if tb_logdir:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=tb_logdir)
        except ImportError:
            pass

    procs = []
    if env_exe:
        procs, ports = launch_env_processes(env_exe, n_parallel=1, base_port=port, extra_args=env_args)
        port = ports[0]

    env = NoxMLVecEnv(host=host, port=port)
    beh = env.behavior
    obs_dim = beh.obs_dim
    cont_dim = beh.continuous_dim
    disc_sizes = list(beh.discrete_branch_sizes)
    disc_total = sum(disc_sizes)
    out_dim = cont_dim + disc_total

    recurrent = recurrent.lower().strip()
    if use_gru and recurrent == "none":
        recurrent = "gru"
    if recurrent not in ("none", "gru", "lstm"):
        raise ValueError(f"Unsupported recurrent mode '{recurrent}' (expected none, gru, or lstm)")

    class PolicyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.gru = nn.GRUCell(hidden_dim, hidden_dim) if recurrent == "gru" else None
            self.lstm = nn.LSTMCell(hidden_dim, hidden_dim) if recurrent == "lstm" else None
            self.head = nn.Linear(hidden_dim, out_dim)
            self.log_std = nn.Parameter(torch.zeros(cont_dim)) if cont_dim > 0 else None
            self.critic = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(
            self,
            x: torch.Tensor,
            h: Optional[torch.Tensor] = None,
            c: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            z = torch.tanh(self.fc1(x))
            z = torch.tanh(self.fc2(z))
            if self.gru is not None:
                if h is None:
                    h = torch.zeros(x.shape[0], hidden_dim, dtype=x.dtype, device=x.device)
                h_next = self.gru(z, h)
                return self.head(h_next), h_next, None
            if self.lstm is not None:
                if h is None:
                    h = torch.zeros(x.shape[0], hidden_dim, dtype=x.dtype, device=x.device)
                if c is None:
                    c = torch.zeros(x.shape[0], hidden_dim, dtype=x.dtype, device=x.device)
                h_next, c_next = self.lstm(z, (h, c))
                return self.head(h_next), h_next, c_next
            return self.head(z), None, None

        def act(
            self,
            x: torch.Tensor,
            h: Optional[torch.Tensor],
            c: Optional[torch.Tensor],
            mask: Optional[torch.Tensor],
        ):
            raw, h_next, c_next = self.forward(x, h, c)
            logp = torch.zeros(x.shape[0], dtype=torch.float32)
            cont_a = None
            disc_a = []
            if cont_dim > 0:
                mean = raw[:, :cont_dim]
                std = self.log_std.exp().expand_as(mean)
                dist = Normal(mean, std)
                cont_a = dist.sample()
                logp = logp + dist.log_prob(cont_a).sum(dim=-1)
            off = cont_dim
            m_off = 0
            for sz in disc_sizes:
                logits = raw[:, off : off + sz]
                if mask is not None:
                    m = mask[:, m_off : m_off + sz]
                    logits = logits.masked_fill(m == 0, -1e9)
                dist = Categorical(logits=logits)
                a = dist.sample()
                disc_a.append(a)
                logp = logp + dist.log_prob(a)
                off += sz
                m_off += sz
            val = self.critic(x).squeeze(-1)
            disc_t = torch.stack(disc_a, dim=-1) if disc_a else None
            return cont_a, disc_t, logp, val, h_next, c_next

        def evaluate(
            self,
            x: torch.Tensor,
            cont_a,
            disc_a,
            mask: Optional[torch.Tensor],
            h: Optional[torch.Tensor] = None,
            c: Optional[torch.Tensor] = None,
        ):
            raw, _, _ = self.forward(x, h, c)
            logp = torch.zeros(x.shape[0], dtype=torch.float32)
            ent = torch.zeros(x.shape[0], dtype=torch.float32)
            if cont_dim > 0 and cont_a is not None:
                mean = raw[:, :cont_dim]
                std = self.log_std.exp().expand_as(mean)
                dist = Normal(mean, std)
                logp = logp + dist.log_prob(cont_a).sum(dim=-1)
                ent = ent + dist.entropy().sum(dim=-1)
            off = cont_dim
            m_off = 0
            for br, sz in enumerate(disc_sizes):
                logits = raw[:, off : off + sz]
                if mask is not None:
                    m = mask[:, m_off : m_off + sz]
                    logits = logits.masked_fill(m == 0, -1e9)
                dist = Categorical(logits=logits)
                logp = logp + dist.log_prob(disc_a[:, br])
                ent = ent + dist.entropy()
                off += sz
                m_off += sz
            val = self.critic(x).squeeze(-1)
            return logp, ent, val

    model = PolicyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    rms = RunningMeanStd(obs_dim) if normalize_obs else None

    if resume_path:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if rms is not None and ckpt.get("rms_mean") is not None:
            rms.mean = np.asarray(ckpt["rms_mean"], dtype=np.float64)
            rms.var = np.asarray(ckpt["rms_var"], dtype=np.float64)
            rms.count = float(ckpt.get("rms_count", 1.0))
        print(f"[noxml-ppo] resumed checkpoint <- {resume_path}")

    obs, info = env.reset()
    mask_np = info.get("action_masks")
    n_envs = obs.shape[0]
    h_state = torch.zeros(n_envs, hidden_dim) if recurrent in ("gru", "lstm") else None
    c_state = torch.zeros(n_envs, hidden_dim) if recurrent == "lstm" else None
    ep_returns = np.zeros(n_envs, dtype=np.float32)
    recent_returns: List[float] = []
    steps_done = 0
    t0 = time.perf_counter()

    try:
        while steps_done < total_steps:
            buf_obs = np.zeros((rollout_steps, n_envs, obs_dim), dtype=np.float32)
            buf_cont = np.zeros((rollout_steps, n_envs, max(1, cont_dim)), dtype=np.float32)
            buf_disc = np.zeros((rollout_steps, n_envs, max(1, len(disc_sizes))), dtype=np.int64)
            buf_mask = np.ones((rollout_steps, n_envs, max(1, disc_total)), dtype=np.uint8)
            buf_logp = np.zeros((rollout_steps, n_envs), dtype=np.float32)
            buf_rew = np.zeros((rollout_steps, n_envs), dtype=np.float32)
            buf_term = np.zeros((rollout_steps, n_envs), dtype=np.float32)
            buf_val = np.zeros((rollout_steps, n_envs), dtype=np.float32)
            buf_h = np.zeros((rollout_steps, n_envs, hidden_dim), dtype=np.float32) if h_state is not None else None
            buf_c = np.zeros((rollout_steps, n_envs, hidden_dim), dtype=np.float32) if c_state is not None else None

            for t in range(rollout_steps):
                if rms is not None:
                    rms.update(obs)
                    obs_n = rms.normalize(obs)
                else:
                    obs_n = obs
                buf_obs[t] = obs_n
                if buf_h is not None and h_state is not None:
                    buf_h[t] = h_state.numpy()
                if buf_c is not None and c_state is not None:
                    buf_c[t] = c_state.numpy()
                m_t = None
                if mask_np is not None and disc_total > 0:
                    buf_mask[t] = mask_np
                    m_t = torch.from_numpy(mask_np)

                with torch.no_grad():
                    ca, da, logp, val, h_state, c_state = model.act(torch.from_numpy(obs_n), h_state, c_state, m_t)

                cont_send = ca.numpy().astype(np.float32) if ca is not None else None
                disc_send = da.numpy().astype(np.int32) if da is not None else None
                if cont_send is not None:
                    buf_cont[t] = cont_send
                if disc_send is not None:
                    buf_disc[t] = disc_send
                buf_logp[t] = logp.numpy()
                buf_val[t] = val.numpy()

                obs, rew, terminated, truncated, info = env.step(continuous_actions=cont_send, discrete_actions=disc_send)
                mask_np = info.get("action_masks")
                buf_rew[t] = rew
                buf_term[t] = terminated.astype(np.float32)

                ep_returns += rew
                done = terminated | truncated
                for i in np.where(done)[0]:
                    recent_returns.append(float(ep_returns[i]))
                    ep_returns[i] = 0.0
                    if h_state is not None:
                        h_state[i].zero_()
                    if c_state is not None:
                        c_state[i].zero_()
                steps_done += n_envs

            obs_last = rms.normalize(obs) if rms is not None else obs
            with torch.no_grad():
                last_val = model.critic(torch.from_numpy(obs_last)).squeeze(-1).numpy()

            adv = np.zeros_like(buf_rew)
            gae = np.zeros(n_envs, dtype=np.float32)
            for t in reversed(range(rollout_steps)):
                next_val = last_val if t == rollout_steps - 1 else buf_val[t + 1]
                non_term = 1.0 - buf_term[t]
                delta = buf_rew[t] + gamma * next_val * non_term - buf_val[t]
                gae = delta + gamma * gae_lambda * non_term * gae
                adv[t] = gae
            returns = adv + buf_val

            b_obs = torch.from_numpy(buf_obs.reshape(-1, obs_dim))
            b_cont = torch.from_numpy(buf_cont.reshape(-1, cont_dim)) if cont_dim > 0 else None
            b_disc = torch.from_numpy(buf_disc.reshape(-1, len(disc_sizes))) if disc_sizes else None
            b_mask = torch.from_numpy(buf_mask.reshape(-1, disc_total)) if disc_total > 0 else None
            b_h = torch.from_numpy(buf_h.reshape(-1, hidden_dim)) if buf_h is not None else None
            b_c = torch.from_numpy(buf_c.reshape(-1, hidden_dim)) if buf_c is not None else None
            b_logp = torch.from_numpy(buf_logp.reshape(-1))
            b_adv = torch.from_numpy(adv.reshape(-1))
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            b_ret = torch.from_numpy(returns.reshape(-1))

            batch_n = b_obs.shape[0]
            # Linear learning-rate annealing (prevents late-training PPO oscillation)
            frac = max(0.05, 1.0 - steps_done / max(1.0, float(total_steps)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * frac

            inds = np.arange(batch_n)
            for _ in range(epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_n, minibatch_size):
                    mb = inds[start : start + minibatch_size]
                    new_logp, ent, new_val = model.evaluate(
                        b_obs[mb],
                        b_cont[mb] if b_cont is not None else None,
                        b_disc[mb] if b_disc is not None else None,
                        b_mask[mb] if b_mask is not None else None,
                        b_h[mb] if b_h is not None else None,
                        b_c[mb] if b_c is not None else None,
                    )
                    ratio = (new_logp - b_logp[mb]).exp()
                    pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    loss = pg_loss + 0.5 * v_loss - ent_coef * ent.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

            if recent_returns:
                mean_r = float(np.mean(recent_returns[-50:]))
                sps = steps_done / max(1e-3, time.perf_counter() - t0)
                print(f"[noxml-ppo] steps={steps_done:7d}  mean_return(50)={mean_r:6.1f}  sps={sps:7.0f}")
                if writer:
                    writer.add_scalar("rollout/mean_return", mean_r, steps_done)

        # Export .nml (including optional GRU/LSTM and baked RunningObsNorm!)
        nml_layers = [
            NmlLayer(LAYER_LINEAR, ACT_TANH, obs_dim, hidden_dim, weights=model.fc1.weight.detach().numpy(), bias=model.fc1.bias.detach().numpy()),
            NmlLayer(LAYER_LINEAR, ACT_TANH, hidden_dim, hidden_dim, weights=model.fc2.weight.detach().numpy(), bias=model.fc2.bias.detach().numpy()),
        ]
        mem_type = MEM_NONE
        if model.gru is not None:
            w_cat = np.concatenate([model.gru.weight_ih.detach().numpy().ravel(), model.gru.weight_hh.detach().numpy().ravel()])
            b_cat = np.concatenate([model.gru.bias_ih.detach().numpy().ravel(), model.gru.bias_hh.detach().numpy().ravel()])
            nml_layers.append(NmlLayer(LAYER_GRU, ACT_NONE, hidden_dim, hidden_dim, weights=w_cat, bias=b_cat))
            mem_type = MEM_GRU
        elif model.lstm is not None:
            w_cat = np.concatenate([model.lstm.weight_ih.detach().numpy().ravel(), model.lstm.weight_hh.detach().numpy().ravel()])
            b_cat = np.concatenate([model.lstm.bias_ih.detach().numpy().ravel(), model.lstm.bias_hh.detach().numpy().ravel()])
            nml_layers.append(NmlLayer(LAYER_LSTM, ACT_NONE, hidden_dim, hidden_dim, weights=w_cat, bias=b_cat))
            mem_type = MEM_LSTM
        nml_layers.append(
            NmlLayer(LAYER_LINEAR, ACT_NONE, hidden_dim, out_dim, weights=model.head.weight.detach().numpy(), bias=model.head.bias.detach().numpy())
        )
        export_nml_model(
            path=export_path,
            schema_hash=beh.schema_hash,
            input_dim=obs_dim,
            continuous_dim=cont_dim,
            discrete_branch_sizes=disc_sizes,
            layers=nml_layers,
            memory_type=mem_type,
            memory_layers=1 if mem_type != MEM_NONE else 0,
            memory_hidden_size=hidden_dim if mem_type != MEM_NONE else 0,
            obs_mean=rms.mean.astype(np.float32) if rms is not None else None,
            obs_inv_std=rms.inv_std_f32() if rms is not None else None,
        )
        print(f"[noxml-ppo] exported .nml ({recurrent}) -> {export_path}")
        ckpt_out = checkpoint_path or str(Path(export_path).with_suffix(".pt"))
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rms_mean": rms.mean if rms is not None else None,
                "rms_var": rms.var if rms is not None else None,
                "rms_count": rms.count if rms is not None else None,
                "hidden_dim": hidden_dim,
                "recurrent": recurrent,
                "schema_hash": beh.schema_hash,
            },
            ckpt_out,
        )
        print(f"[noxml-ppo] saved resumable checkpoint -> {ckpt_out}")
        if export_onnx_path and mem_type == MEM_NONE:
            class ExportActor(nn.Module):
                def forward(self, x):
                    return model.head(torch.tanh(model.fc2(torch.tanh(model.fc1(x)))))
            export_onnx(ExportActor(), obs_dim, export_onnx_path)
            print(f"[noxml-ppo] exported .onnx -> {export_onnx_path}")
    finally:
        env.close()
        if writer:
            writer.close()
        for p in procs:
            try:
                p.terminate()
            except OSError:
                pass


def main() -> None:
    p = argparse.ArgumentParser(description="Train a NoxML policy with PPO (continuous/discrete/mixed/masked/GRU/LSTM)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5005)
    p.add_argument("--env-exe", default=None, help="Optional path to CartPole.exe or NoxRuntime.exe to auto-launch")
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--gru", action="store_true", help="Alias for --recurrent gru")
    p.add_argument("--recurrent", choices=["none", "gru", "lstm"], default="none", help="Recurrent memory layer")
    p.add_argument("--no-obs-norm", action="store_true")
    p.add_argument("--export", default="policy.nml")
    p.add_argument("--export-onnx", default=None)
    p.add_argument("--resume", default=None, help="Path to a .pt checkpoint to resume/continue training from")
    p.add_argument("--checkpoint", default=None, help="Output path for resumable .pt checkpoint (defaults to <export>.pt)")
    p.add_argument("--tb", default=None, help="Optional TensorBoard log directory")
    args = p.parse_args()
    extra = ["--train"] if args.env_exe else None
    train_ppo(
        host=args.host,
        port=args.port,
        env_exe=args.env_exe,
        env_args=extra,
        total_steps=args.steps,
        hidden_dim=args.hidden,
        lr=args.lr,
        ent_coef=args.ent_coef,
        use_gru=args.gru,
        recurrent=args.recurrent,
        normalize_obs=not args.no_obs_norm,
        export_path=args.export,
        export_onnx_path=args.export_onnx,
        resume_path=args.resume,
        checkpoint_path=args.checkpoint,
        tb_logdir=args.tb,
    )


if __name__ == "__main__":
    main()
