import argparse
import csv
import json
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_acrobot_obs(obs: np.ndarray) -> np.ndarray:
    x = np.asarray(obs, dtype=np.float32)
    scale = np.array([1.0, 1.0, 1.0, 1.0, 12.0, 28.0], dtype=np.float32)
    return np.tanh(x / scale).astype(np.float32)


@dataclass
class AcrobotConfig:
    ema_beta: float = 0.90
    terminal_bonus_scale: float = 0.2
    reward_margin_enabled: bool = True
    reward_margin_perf_weight: float = 0.5
    constraint_budget_ratio: float = 0.30
    base_heat_per_step: float = 0.8
    action_switch_heat: float = 0.2
    heat_budget_ratio: float = 0.90
    rd_enabled: bool = False
    rd_waiver_steps: int = 20
    rd_waiver_heat_cap: float = 20.0
    rd_activation_success_threshold: float = 0.60
    catastrophe_enabled: bool = False
    catastrophe_step: int = 180
    catastrophe_action_slip_prob: float = 0.20
    catastrophe_obs_noise_std: float = 0.03
    max_steps: int = 500


class AcrobotTrackWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, cfg: AcrobotConfig, track: str):
        super().__init__(env)
        self.cfg = cfg
        self.track = track
        self.current_target = cfg.max_steps
        self.steps = 0
        self.prev_action = 0
        self.cat_active = False
        self.raw_heat = 0.0
        self.waived_heat = 0.0
        self.switch_count = 0.0
        self.rd_active = False
        self.rd_steps_left = 0
        self.baselines: Dict[int, Dict[str, float]] = {}
        self.dynamic_heat_budget_ratio: float | None = None

    def set_heat_budget_ratio(self, ratio: float | None) -> None:
        self.dynamic_heat_budget_ratio = None if ratio is None else float(ratio)

    def reset(self, *, seed: int | None = None, options=None):
        self.steps = 0
        self.prev_action = 0
        self.cat_active = False
        self.raw_heat = 0.0
        self.waived_heat = 0.0
        self.switch_count = 0.0
        self.rd_active = False
        self.rd_steps_left = 0
        obs, info = self.env.reset(seed=seed, options=options)
        if self.track == "thermo" and self.cfg.rd_enabled:
            b = self.baselines.get(self.current_target)
            if b is None or float(b["quality"]) < self.cfg.rd_activation_success_threshold * float(self.current_target):
                self.rd_active = True
                self.rd_steps_left = int(self.cfg.rd_waiver_steps)
        info["task_key"] = self.current_target
        return normalize_acrobot_obs(obs), info

    def _update_base(self, overshoot: float, quality: float) -> None:
        key = self.current_target
        b = self.cfg.ema_beta
        if key not in self.baselines:
            self.baselines[key] = {"overshoot": overshoot, "quality": quality}
            return
        self.baselines[key]["overshoot"] = b * self.baselines[key]["overshoot"] + (1.0 - b) * overshoot
        self.baselines[key]["quality"] = b * self.baselines[key]["quality"] + (1.0 - b) * quality

    def step(self, action: int):
        a = int(action)
        if self.cfg.catastrophe_enabled and self.steps >= self.cfg.catastrophe_step:
            self.cat_active = True
            if random.random() < self.cfg.catastrophe_action_slip_prob:
                a = self.action_space.sample()
        obs, r, terminated, truncated, info = self.env.step(a)
        self.steps += 1
        if self.steps >= self.cfg.max_steps:
            truncated = True
        self.switch_count += 1.0 if int(a) != int(self.prev_action) else 0.0
        self.prev_action = int(a)
        if self.cfg.catastrophe_enabled and self.cat_active:
            obs = np.asarray(obs, dtype=np.float32) + np.random.normal(
                loc=0.0, scale=self.cfg.catastrophe_obs_noise_std, size=np.asarray(obs).shape
            ).astype(np.float32)

        if self.track == "thermo":
            step_heat = self.cfg.base_heat_per_step + (self.cfg.action_switch_heat if self.switch_count > 0 else 0.0)
            self.raw_heat += step_heat
            if self.rd_active and self.rd_steps_left > 0 and self.waived_heat < self.cfg.rd_waiver_heat_cap:
                can_waive = min(step_heat, self.cfg.rd_waiver_heat_cap - self.waived_heat)
                self.waived_heat += can_waive
                self.rd_steps_left -= 1
                if self.rd_steps_left <= 0 or self.waived_heat >= self.cfg.rd_waiver_heat_cap:
                    self.rd_active = False

        if terminated or truncated:
            quality = float(self.steps)
            if self.track == "thermo":
                ratio = self.dynamic_heat_budget_ratio if self.dynamic_heat_budget_ratio is not None else self.cfg.heat_budget_ratio
                budget = ratio * float(self.current_target)
                overshoot = max(0.0, (self.raw_heat - self.waived_heat) - budget)
            elif self.track == "paper":
                budget = self.cfg.constraint_budget_ratio * float(self.current_target)
                overshoot = max(0.0, self.switch_count - budget)
            else:
                budget = 0.0
                overshoot = 0.0

            if self.track in ("thermo", "paper"):
                b = self.baselines.get(self.current_target)
                if b is None:
                    bonus = 0.0
                else:
                    if self.cfg.reward_margin_enabled:
                        c_denom = max(1.0, abs(float(b["overshoot"])))
                        p_denom = max(1.0, abs(float(b["quality"])))
                        c_margin = (float(b["overshoot"]) - overshoot) / c_denom
                        p_margin = (quality - float(b["quality"])) / p_denom
                        if c_margin < 0.0:
                            bonus = -min(2.0, abs(c_margin))
                        else:
                            bonus = max(0.0, c_margin) + self.cfg.reward_margin_perf_weight * p_margin
                    else:
                        c_win = overshoot <= float(b["overshoot"]) + 1e-8
                        p_win = quality >= float(b["quality"]) - 1e-8
                        bonus = 1.0 if (c_win and p_win) else -1.0
                r += self.cfg.terminal_bonus_scale * bonus
                self._update_base(overshoot, quality)
                info["episode_overshoot"] = overshoot
                info["episode_budget"] = budget
                info["episode_quality"] = quality

        return normalize_acrobot_obs(obs), float(r), terminated, truncated, info


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, cap: int):
        self.buf: Deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=cap)

    def add(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: float) -> None:
        self.buf.append((s.copy(), int(a), float(r), ns.copy(), float(done)))

    def sample(self, batch: int):
        items = random.sample(self.buf, batch)
        s = np.stack([x[0] for x in items]).astype(np.float32)
        a = np.array([x[1] for x in items], dtype=np.int64)
        r = np.array([x[2] for x in items], dtype=np.float32)
        ns = np.stack([x[3] for x in items]).astype(np.float32)
        d = np.array([x[4] for x in items], dtype=np.float32)
        return s, a, r, ns, d

    def __len__(self) -> int:
        return len(self.buf)


class TinyMuZero(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.repr = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.dyn = nn.Sequential(nn.Linear(hidden + action_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.reward_head = nn.Linear(hidden, 1)
        self.value_head = nn.Linear(hidden, 1)
        self.policy_head = nn.Linear(hidden, action_dim)

    def represent(self, obs: torch.Tensor) -> torch.Tensor:
        return self.repr(obs)

    def transition(self, latent: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        one = F.one_hot(action.long(), num_classes=self.action_dim).float()
        nxt = self.dyn(torch.cat([latent, one], dim=1))
        rew = self.reward_head(nxt).squeeze(1)
        return nxt, rew

    def predict(self, latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.policy_head(latent), self.value_head(latent).squeeze(1)


def muzero_q(model: TinyMuZero, latent: torch.Tensor, action: int, depth: int, gamma: float) -> torch.Tensor:
    a = torch.tensor([action], dtype=torch.long)
    nxt, r = model.transition(latent, a)
    if depth <= 1:
        _, v = model.predict(nxt)
        return r + gamma * v
    qs = [muzero_q(model, nxt, a2, depth - 1, gamma) for a2 in range(model.action_dim)]
    return r + gamma * torch.max(torch.stack(qs, dim=0))


def muzero_pick(model: TinyMuZero, obs: np.ndarray, lookahead: int, gamma: float) -> int:
    with torch.no_grad():
        latent = model.represent(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
        qvals = [float(muzero_q(model, latent, a, lookahead, gamma).item()) for a in range(model.action_dim)]
    return int(np.argmax(qvals))


def evaluate_policy(policy_fn, cfg: AcrobotConfig, track: str, episodes: int, seed_offset: int, catastrophe: bool) -> Dict[str, float]:
    ecfg = AcrobotConfig(**vars(cfg))
    ecfg.catastrophe_enabled = bool(catastrophe)
    env = AcrobotTrackWrapper(gym.make("Acrobot-v1"), ecfg, track)
    succ, rets, steps = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        trunc = False
        ep_ret = 0.0
        ep_steps = 0
        while not (done or trunc):
            a = int(policy_fn(obs, ep_steps))
            obs, r, done, trunc, _ = env.step(a)
            ep_ret += r
            ep_steps += 1
        succ.append(1.0 if done else 0.0)
        rets.append(ep_ret)
        steps.append(ep_steps)
    tag = "cat" if catastrophe else "plain"
    return {
        f"eval_{tag}_success_rate": statistics.fmean(succ),
        f"eval_{tag}_return_mean": statistics.fmean(rets),
        f"eval_{tag}_steps_mean": statistics.fmean(steps),
    }


def train_serl(seed: int, train_steps: int, eval_episodes: int, cfg: AcrobotConfig, track: str, lr: float, gamma: float, lookahead: int) -> Dict[str, float]:
    set_seed(seed)
    env = AcrobotTrackWrapper(gym.make("Acrobot-v1"), cfg, track)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(obs.shape[0])
    act_dim = int(env.action_space.n)
    q = MLP(obs_dim, act_dim, hidden=64)
    qt = MLP(obs_dim, act_dim, hidden=64)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    rb = ReplayBuffer(80000)
    episodes = 0
    best_state = None
    best_score = -1e18
    for t in range(1, train_steps + 1):
        if track == "thermo":
            frac = min(1.0, t / float(max(1, int(train_steps * 0.6))))
            ratio = 1.2 + frac * (cfg.heat_budget_ratio - 1.2)
            env.set_heat_budget_ratio(ratio)
        eps = max(0.05, 1.0 - t / (0.8 * train_steps))
        if random.random() < eps:
            act = random.randrange(act_dim)
        else:
            with torch.no_grad():
                act = int(torch.argmax(q(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))).item())
        nobs, rew, done, trunc, _ = env.step(act)
        rb.add(obs, act, rew, nobs, 1.0 if (done or trunc) else 0.0)
        obs = nobs
        if done or trunc:
            episodes += 1
            obs, _ = env.reset()
        if len(rb) < 128 or t < 1000 or t % 4 != 0:
            continue
        s, a, r, ns, d = rb.sample(128)
        s_t = torch.tensor(s)
        a_t = torch.tensor(a)
        r_t = torch.tensor(r)
        ns_t = torch.tensor(ns)
        d_t = torch.tensor(d)
        with torch.no_grad():
            na = q(ns_t).argmax(dim=1)
            nq = qt(ns_t).gather(1, na.unsqueeze(1)).squeeze(1)
            target = r_t + gamma * (1.0 - d_t) * nq
        pred = q(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 1.0)
        opt.step()
        if t % 2000 == 0:
            qt.load_state_dict(q.state_dict())
        if t % 4000 == 0:
            probe = evaluate_policy(
                lambda o, st: torch.argmax(q(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(),
                cfg,
                track,
                6,
                510000 + seed * 1000 + t,
                False,
            )
            score = 1000.0 * float(probe["eval_plain_success_rate"]) + float(probe["eval_plain_return_mean"])
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in q.state_dict().items()}
    if best_state is not None:
        q.load_state_dict(best_state)
    plain = evaluate_policy(lambda o, st: torch.argmax(q(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(), cfg, track, eval_episodes, 610000 + seed * 1000, False)
    cat = evaluate_policy(lambda o, st: torch.argmax(q(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(), cfg, track, eval_episodes, 650000 + seed * 1000, True)
    return {
        "algorithm": f"serl_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": episodes,
        "best_model_score": best_score,
        "lr": lr,
        "gamma": gamma,
        "eval_success_rate": plain["eval_plain_success_rate"],
        "eval_return_mean": plain["eval_plain_return_mean"],
        "eval_steps_mean": plain["eval_plain_steps_mean"],
        **plain,
        **cat,
    }


def train_muzero(seed: int, train_steps: int, eval_episodes: int, cfg: AcrobotConfig, track: str, lr: float, gamma: float, lookahead: int) -> Dict[str, float]:
    set_seed(seed)
    env = AcrobotTrackWrapper(gym.make("Acrobot-v1"), cfg, track)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(obs.shape[0])
    act_dim = int(env.action_space.n)
    model = TinyMuZero(obs_dim, act_dim, hidden=128)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rb = ReplayBuffer(80000)
    episodes = 0
    for t in range(1, train_steps + 1):
        eps = max(0.05, 0.25 - 0.2 * (t / train_steps))
        act = random.randrange(act_dim) if random.random() < eps else muzero_pick(model, obs, lookahead, gamma)
        nobs, rew, done, trunc, _ = env.step(act)
        rb.add(obs, act, rew, nobs, 1.0 if (done or trunc) else 0.0)
        obs = nobs
        if done or trunc:
            episodes += 1
            obs, _ = env.reset()
        if len(rb) < 128:
            continue
        s, a, r, ns, d = rb.sample(128)
        s_t = torch.tensor(s)
        a_t = torch.tensor(a)
        r_t = torch.tensor(r)
        ns_t = torch.tensor(ns)
        d_t = torch.tensor(d)
        z = model.represent(s_t)
        pol, val = model.predict(z)
        z_next_pred, r_pred = model.transition(z, a_t)
        with torch.no_grad():
            z_next_true = model.represent(ns_t)
            _, v_next = model.predict(z_next_true)
            target_v = r_t + gamma * (1.0 - d_t) * v_next
        loss = F.cross_entropy(pol, a_t) + F.mse_loss(val, target_v) + F.mse_loss(r_pred, r_t) + 0.2 * F.mse_loss(z_next_pred, z_next_true)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    plain = evaluate_policy(lambda o, st: muzero_pick(model, o, lookahead, gamma), cfg, track, eval_episodes, 710000 + seed * 1000, False)
    cat = evaluate_policy(lambda o, st: muzero_pick(model, o, lookahead, gamma), cfg, track, eval_episodes, 750000 + seed * 1000, True)
    return {
        "algorithm": f"muzero_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": episodes,
        "lr": lr,
        "gamma": gamma,
        "lookahead": lookahead,
        "eval_success_rate": plain["eval_plain_success_rate"],
        "eval_return_mean": plain["eval_plain_return_mean"],
        "eval_steps_mean": plain["eval_plain_steps_mean"],
        **plain,
        **cat,
    }


def train_ppo(seed: int, train_steps: int, eval_episodes: int, cfg: AcrobotConfig, track: str) -> Dict[str, float]:
    from stable_baselines3 import PPO

    set_seed(seed)
    env = AcrobotTrackWrapper(gym.make("Acrobot-v1"), cfg, track)
    model = PPO("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    model.learn(total_timesteps=train_steps)
    plain = evaluate_policy(lambda o, st: model.predict(o, deterministic=True)[0], cfg, track, eval_episodes, 810000 + seed * 1000, False)
    cat = evaluate_policy(lambda o, st: model.predict(o, deterministic=True)[0], cfg, track, eval_episodes, 850000 + seed * 1000, True)
    return {
        "algorithm": f"ppo_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": 0.0,
        "eval_success_rate": plain["eval_plain_success_rate"],
        "eval_return_mean": plain["eval_plain_return_mean"],
        "eval_steps_mean": plain["eval_plain_steps_mean"],
        **plain,
        **cat,
    }


def train_sac(seed: int, train_steps: int, eval_episodes: int, cfg: AcrobotConfig, track: str) -> Dict[str, float]:
    set_seed(seed)
    env = AcrobotTrackWrapper(gym.make("Acrobot-v1"), cfg, track)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(obs.shape[0])
    act_dim = int(env.action_space.n)
    policy = MLP(obs_dim, act_dim, hidden=128)
    q1 = MLP(obs_dim, act_dim, hidden=128)
    q2 = MLP(obs_dim, act_dim, hidden=128)
    tq1 = MLP(obs_dim, act_dim, hidden=128)
    tq2 = MLP(obs_dim, act_dim, hidden=128)
    tq1.load_state_dict(q1.state_dict())
    tq2.load_state_dict(q2.state_dict())
    opt_pi = torch.optim.Adam(policy.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    rb = ReplayBuffer(80000)
    alpha, gamma, tau = 0.2, 0.99, 0.01
    episodes = 0
    for t in range(1, train_steps + 1):
        with torch.no_grad():
            logits = policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        act = random.randrange(act_dim) if random.random() < 0.10 else int(np.random.choice(np.arange(act_dim), p=probs))
        nobs, rew, done, trunc, _ = env.step(act)
        rb.add(obs, act, rew, nobs, 1.0 if (done or trunc) else 0.0)
        obs = nobs
        if done or trunc:
            episodes += 1
            obs, _ = env.reset()
        if len(rb) < 128:
            continue
        s, a, r, ns, d = rb.sample(128)
        s_t = torch.tensor(s)
        a_t = torch.tensor(a)
        r_t = torch.tensor(r)
        ns_t = torch.tensor(ns)
        d_t = torch.tensor(d)
        with torch.no_grad():
            next_logits = policy(ns_t)
            next_logp = F.log_softmax(next_logits, dim=1)
            next_p = torch.softmax(next_logits, dim=1)
            next_q = torch.min(tq1(ns_t), tq2(ns_t))
            v_next = (next_p * (next_q - alpha * next_logp)).sum(dim=1)
            target = r_t + gamma * (1.0 - d_t) * v_next
        q1_pred = q1(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        q2_pred = q2(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        loss_q = F.mse_loss(q1_pred, target) + F.mse_loss(q2_pred, target)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        logits = policy(s_t)
        logp = F.log_softmax(logits, dim=1)
        p = torch.softmax(logits, dim=1)
        qmin = torch.min(q1(s_t), q2(s_t)).detach()
        loss_pi = (p * (alpha * logp - qmin)).sum(dim=1).mean()
        opt_pi.zero_grad()
        loss_pi.backward()
        opt_pi.step()
        for p_, tp_ in zip(q1.parameters(), tq1.parameters()):
            tp_.data.mul_(1.0 - tau).add_(tau * p_.data)
        for p_, tp_ in zip(q2.parameters(), tq2.parameters()):
            tp_.data.mul_(1.0 - tau).add_(tau * p_.data)
    plain = evaluate_policy(lambda o, st: torch.argmax(policy(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(), cfg, track, eval_episodes, 910000 + seed * 1000, False)
    cat = evaluate_policy(lambda o, st: torch.argmax(policy(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(), cfg, track, eval_episodes, 950000 + seed * 1000, True)
    return {
        "algorithm": f"sac_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": episodes,
        "eval_success_rate": plain["eval_plain_success_rate"],
        "eval_return_mean": plain["eval_plain_return_mean"],
        "eval_steps_mean": plain["eval_plain_steps_mean"],
        **plain,
        **cat,
    }


def aggregate(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for algo in sorted(set(r["algorithm"] for r in rows)):
        sub = [r for r in rows if r["algorithm"] == algo]
        out.append(
            {
                "algorithm": algo,
                "runs": float(len(sub)),
                "eval_success_rate_mean": statistics.fmean(float(r["eval_success_rate"]) for r in sub),
                "eval_return_mean_mean": statistics.fmean(float(r["eval_return_mean"]) for r in sub),
                "eval_steps_mean_mean": statistics.fmean(float(r["eval_steps_mean"]) for r in sub),
                "eval_cat_success_rate_mean": statistics.fmean(float(r["eval_cat_success_rate"]) for r in sub),
                "eval_cat_return_mean_mean": statistics.fmean(float(r["eval_cat_return_mean"]) for r in sub),
            }
        )
    out.sort(key=lambda x: (-x["eval_success_rate_mean"], -x["eval_return_mean_mean"]))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Acrobot-v1 split benchmark: SERL vs MuZero/PPO/SAC")
    p.add_argument("--algorithms", type=str, default="serl,muzero,ppo,sac")
    p.add_argument("--seeds", type=str, default="1,2")
    p.add_argument("--train-steps", type=int, default=30000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--serl-track", type=str, default="thermo", choices=["thermo", "paper", "plain"])
    p.add_argument("--muzero-track", type=str, default="paper", choices=["paper", "thermo", "plain"])
    p.add_argument("--ppo-track", type=str, default="paper", choices=["paper", "thermo", "plain"])
    p.add_argument("--sac-track", type=str, default="paper", choices=["paper", "thermo", "plain"])
    p.add_argument("--terminal-bonus-scale", type=float, default=0.2)
    p.add_argument("--reward-margin-enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reward-margin-perf-weight", type=float, default=0.5)
    p.add_argument("--constraint-budget-ratio", type=float, default=0.30)
    p.add_argument("--base-heat-per-step", type=float, default=0.8)
    p.add_argument("--action-switch-heat", type=float, default=0.2)
    p.add_argument("--heat-budget-ratio", type=float, default=0.90)
    p.add_argument("--rd-enabled", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rd-waiver-steps", type=int, default=20)
    p.add_argument("--rd-waiver-heat-cap", type=float, default=20.0)
    p.add_argument("--catastrophe-enabled", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--catastrophe-step", type=int, default=180)
    p.add_argument("--catastrophe-action-slip-prob", type=float, default=0.20)
    p.add_argument("--catastrophe-obs-noise-std", type=float, default=0.03)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--serl-lr", type=float, default=3e-4)
    p.add_argument("--serl-gamma", type=float, default=0.99)
    p.add_argument("--muzero-lr", type=float, default=3e-4)
    p.add_argument("--muzero-gamma", type=float, default=0.99)
    p.add_argument("--muzero-lookahead", type=int, default=2)
    p.add_argument("--export-dir", type=str, default="results/phase9_acrobot_split")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    algos = [a.strip().lower() for a in args.algorithms.split(",") if a.strip()]
    cfg = AcrobotConfig(
        terminal_bonus_scale=args.terminal_bonus_scale,
        reward_margin_enabled=args.reward_margin_enabled,
        reward_margin_perf_weight=args.reward_margin_perf_weight,
        constraint_budget_ratio=args.constraint_budget_ratio,
        base_heat_per_step=args.base_heat_per_step,
        action_switch_heat=args.action_switch_heat,
        heat_budget_ratio=args.heat_budget_ratio,
        rd_enabled=args.rd_enabled,
        rd_waiver_steps=args.rd_waiver_steps,
        rd_waiver_heat_cap=args.rd_waiver_heat_cap,
        catastrophe_enabled=args.catastrophe_enabled,
        catastrophe_step=args.catastrophe_step,
        catastrophe_action_slip_prob=args.catastrophe_action_slip_prob,
        catastrophe_obs_noise_std=args.catastrophe_obs_noise_std,
        max_steps=args.max_steps,
    )

    rows: List[Dict[str, float]] = []
    total = len(seeds) * len(algos)
    idx = 0
    for seed in seeds:
        for algo in algos:
            idx += 1
            print(f"[{idx}/{total}] {algo} seed={seed}")
            if algo == "serl":
                rows.append(train_serl(seed, args.train_steps, args.eval_episodes, cfg, args.serl_track, args.serl_lr, args.serl_gamma, args.muzero_lookahead))
            elif algo == "muzero":
                rows.append(train_muzero(seed, args.train_steps, args.eval_episodes, cfg, args.muzero_track, args.muzero_lr, args.muzero_gamma, args.muzero_lookahead))
            elif algo == "ppo":
                rows.append(train_ppo(seed, args.train_steps, args.eval_episodes, cfg, args.ppo_track))
            elif algo == "sac":
                rows.append(train_sac(seed, args.train_steps, args.eval_episodes, cfg, args.sac_track))
            else:
                raise ValueError(f"Unknown algorithm: {algo}")

    agg = aggregate(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(args.export_dir)
    out.mkdir(parents=True, exist_ok=True)
    details = out / f"acrobot_split_{stamp}_details.csv"
    summary = out / f"acrobot_split_{stamp}_summary.json"
    fields = sorted({k for r in rows for k in r.keys()})
    with details.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with summary.open("w", encoding="utf-8") as f:
        json.dump({"timestamp": stamp, "args": vars(args), "config": vars(cfg), "details": rows, "aggregate": agg}, f, indent=2)
    print("Acrobot split benchmark complete.")
    print(f"Details: {details}")
    print(f"Summary: {summary}")
    print("Aggregate:")
    for row in agg:
        print(row)


if __name__ == "__main__":
    main()

