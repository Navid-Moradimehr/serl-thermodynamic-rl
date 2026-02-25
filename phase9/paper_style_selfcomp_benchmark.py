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


@dataclass
class PaperStyleConfig:
    ema_beta: float = 0.90
    terminal_bonus_scale: float = 1.0
    targets: Tuple[int, ...] = (100, 200, 300, 400, 500)
    target_mode: str = "mixed"  # mixed | goal_only
    reward_margin_enabled: bool = False
    reward_margin_perf_weight: float = 0.5
    # Paper-style constraint (MuZero/PPO/SAC track): action-switch budget.
    constraint_budget_ratio: float = 0.35
    # Heat/constraint mapping (bitrate-equivalent analog).
    base_heat_per_step: float = 1.0
    action_switch_heat: float = 0.25
    heat_budget_ratio: float = 0.70
    postshock_heat_budget_ratio: float = 0.55
    # R&D contracts (heat waiver).
    rd_enabled: bool = False
    rd_waiver_steps: int = 30
    rd_waiver_heat_cap: float = 40.0
    rd_activation_success_threshold: float = 0.60
    # Catastrophe scenario (within-episode regime shift).
    catastrophe_enabled: bool = False
    catastrophe_step: int = 140
    catastrophe_action_slip_prob: float = 0.20
    catastrophe_obs_noise_std: float = 0.04


class _BaseTargetCartPoleWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, cfg: PaperStyleConfig):
        super().__init__(env)
        self.cfg = cfg
        self.current_target = 500
        self.steps = 0
        self.prev_action = 0
        self.catastrophe_active = False
        low = np.concatenate([self.env.observation_space.low, np.array([0.0, 0.0], dtype=np.float32)])
        high = np.concatenate([self.env.observation_space.high, np.array([1.0, 1.0], dtype=np.float32)])
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        target_norm = float(self.current_target) / 500.0
        remain_norm = max(0.0, float(self.current_target - self.steps) / 500.0)
        return np.concatenate([np.asarray(obs, dtype=np.float32), np.array([target_norm, remain_norm], dtype=np.float32)])

    def _pick_target(self) -> None:
        if self.cfg.target_mode == "goal_only":
            self.current_target = max(self.cfg.targets)
        else:
            self.current_target = random.choice(self.cfg.targets)

    def _reset_common(self, *, seed: int | None = None, options=None):
        self._pick_target()
        self.steps = 0
        self.prev_action = 0
        self.catastrophe_active = False
        obs, info = self.env.reset(seed=seed, options=options)
        info["task_key"] = self.current_target
        return obs, info

    def _step_env_with_catastrophe(self, action: int):
        applied_action = int(action)
        if self.cfg.catastrophe_enabled and self.steps >= self.cfg.catastrophe_step:
            self.catastrophe_active = True
            if random.random() < self.cfg.catastrophe_action_slip_prob:
                applied_action = self.action_space.sample()
        obs, reward, terminated, truncated, info = self.env.step(applied_action)
        self.steps += 1
        if self.cfg.catastrophe_enabled and self.catastrophe_active:
            obs = np.asarray(obs, dtype=np.float32) + np.random.normal(
                loc=0.0,
                scale=self.cfg.catastrophe_obs_noise_std,
                size=np.asarray(obs).shape,
            ).astype(np.float32)
        return applied_action, obs, reward, terminated, truncated, info

class PlainTargetCartPole(_BaseTargetCartPoleWrapper):
    def reset(self, *, seed: int | None = None, options=None):
        obs, info = self._reset_common(seed=seed, options=options)
        return self._augment_obs(obs), info

    def step(self, action: int):
        applied_action, obs, reward, terminated, truncated, info = self._step_env_with_catastrophe(action)
        self.prev_action = int(applied_action)
        return self._augment_obs(obs), reward, terminated, truncated, info


class PaperConstraintSelfCompetitionCartPole(_BaseTargetCartPoleWrapper):
    """
    Paper-style track for MuZero/PPO/SAC:
    lexicographic terminal objective on a non-thermodynamic constraint.
    Constraint analog here is action-switch budget overshoot.
    """

    def __init__(self, env: gym.Env, cfg: PaperStyleConfig):
        super().__init__(env, cfg)
        self.switch_count = 0.0
        self.baselines: Dict[int, Dict[str, float]] = {}

    def reset(self, *, seed: int | None = None, options=None):
        obs, info = self._reset_common(seed=seed, options=options)
        self.switch_count = 0.0
        return self._augment_obs(obs), info

    def _update_baseline(self, key: int, overshoot: float, quality: float) -> None:
        b = self.cfg.ema_beta
        if key not in self.baselines:
            self.baselines[key] = {"overshoot": overshoot, "quality": quality}
            return
        self.baselines[key]["overshoot"] = b * self.baselines[key]["overshoot"] + (1.0 - b) * overshoot
        self.baselines[key]["quality"] = b * self.baselines[key]["quality"] + (1.0 - b) * quality

    def step(self, action: int):
        applied_action, obs, reward, terminated, truncated, info = self._step_env_with_catastrophe(action)
        if int(applied_action) != int(self.prev_action):
            self.switch_count += 1.0
        self.prev_action = int(applied_action)

        if terminated or truncated:
            quality = float(self.steps)
            budget = self.cfg.constraint_budget_ratio * float(self.current_target)
            overshoot = max(0.0, self.switch_count - budget)
            key = self.current_target
            if key not in self.baselines:
                bonus_sign = 0.0
                bonus_value = 0.0
            else:
                b = self.baselines[key]
                constraint_win = overshoot <= b["overshoot"] + 1e-8
                if constraint_win:
                    perf_win = quality >= b["quality"] - 1e-8
                    bonus_sign = 1.0 if perf_win else -1.0
                else:
                    bonus_sign = -1.0
                if self.cfg.reward_margin_enabled:
                    c_denom = max(1.0, abs(float(b["overshoot"])))
                    p_denom = max(1.0, abs(float(b["quality"])))
                    c_margin = (float(b["overshoot"]) - overshoot) / c_denom
                    p_margin = (quality - float(b["quality"])) / p_denom
                    if c_margin < 0.0:
                        bonus_value = -min(2.0, abs(c_margin))
                    else:
                        bonus_value = max(0.0, c_margin) + self.cfg.reward_margin_perf_weight * p_margin
                else:
                    bonus_value = bonus_sign
            reward += self.cfg.terminal_bonus_scale * bonus_value
            info["self_comp_bonus_sign"] = bonus_sign
            info["self_comp_bonus_value"] = bonus_value
            info["task_key"] = key
            info["episode_quality"] = quality
            info["episode_overshoot"] = overshoot
            info["episode_constraint_budget"] = budget
            info["episode_constraint_used"] = self.switch_count
            info["catastrophe_active"] = 1 if self.catastrophe_active else 0
            self._update_baseline(key, overshoot, quality)
        return self._augment_obs(obs), reward, terminated, truncated, info


class ThermoSelfCompetitionCartPole(_BaseTargetCartPoleWrapper):
    """
    SERL thermodynamic track:
    lexicographic terminal objective with heat overshoot as primary constraint.
    """
    def __init__(self, env: gym.Env, cfg: PaperStyleConfig):
        super().__init__(env, cfg)
        self.raw_heat = 0.0
        self.waived_heat = 0.0
        self.rd_active = False
        self.rd_steps_left = 0
        self.baselines: Dict[int, Dict[str, float]] = {}
        self.dynamic_heat_budget_ratio: float | None = None

    def set_heat_budget_ratio(self, ratio: float | None) -> None:
        self.dynamic_heat_budget_ratio = None if ratio is None else float(ratio)

    def reset(self, *, seed: int | None = None, options=None):
        obs, info = self._reset_common(seed=seed, options=options)
        self.raw_heat = 0.0
        self.waived_heat = 0.0
        self.rd_active = False
        self.rd_steps_left = 0
        if self.cfg.rd_enabled:
            base = self.baselines.get(self.current_target)
            if base is None or float(base["quality"]) < self.cfg.rd_activation_success_threshold * float(self.current_target):
                self.rd_active = True
                self.rd_steps_left = int(self.cfg.rd_waiver_steps)
        return self._augment_obs(obs), info

    def _update_baseline(self, key: int, overshoot: float, quality: float) -> None:
        b = self.cfg.ema_beta
        if key not in self.baselines:
            self.baselines[key] = {"overshoot": overshoot, "quality": quality}
            return
        self.baselines[key]["overshoot"] = b * self.baselines[key]["overshoot"] + (1.0 - b) * overshoot
        self.baselines[key]["quality"] = b * self.baselines[key]["quality"] + (1.0 - b) * quality

    def step(self, action: int):
        applied_action, obs, reward, terminated, truncated, info = self._step_env_with_catastrophe(action)
        step_heat = self.cfg.base_heat_per_step + (
            self.cfg.action_switch_heat if int(applied_action) != int(self.prev_action) else 0.0
        )
        self.prev_action = int(applied_action)
        self.raw_heat += step_heat
        if self.rd_active and self.rd_steps_left > 0 and self.waived_heat < self.cfg.rd_waiver_heat_cap:
            can_waive = min(step_heat, self.cfg.rd_waiver_heat_cap - self.waived_heat)
            self.waived_heat += can_waive
            self.rd_steps_left -= 1
            if self.rd_steps_left <= 0 or self.waived_heat >= self.cfg.rd_waiver_heat_cap:
                self.rd_active = False
        if terminated or truncated:
            quality = float(self.steps)  # task quality proxy
            ratio = self.cfg.postshock_heat_budget_ratio if self.catastrophe_active else (
                self.dynamic_heat_budget_ratio
                if self.dynamic_heat_budget_ratio is not None
                else self.cfg.heat_budget_ratio
            )
            heat_budget = ratio * float(self.current_target)
            effective_heat = max(0.0, self.raw_heat - self.waived_heat)
            overshoot = max(0.0, float(effective_heat - heat_budget))  # lower is better (constraint violation)
            key = self.current_target
            if key not in self.baselines:
                bonus_sign = 0.0
                bonus_value = 0.0
            else:
                b = self.baselines[key]
                constraint_win = overshoot <= b["overshoot"] + 1e-8
                if constraint_win:
                    perf_win = quality >= b["quality"] - 1e-8
                    bonus_sign = 1.0 if perf_win else -1.0
                else:
                    bonus_sign = -1.0
                if self.cfg.reward_margin_enabled:
                    c_denom = max(1.0, abs(float(b["overshoot"])))
                    p_denom = max(1.0, abs(float(b["quality"])))
                    c_margin = (float(b["overshoot"]) - overshoot) / c_denom
                    p_margin = (quality - float(b["quality"])) / p_denom
                    if c_margin < 0.0:
                        bonus_value = -min(2.0, abs(c_margin))
                    else:
                        bonus_value = max(0.0, c_margin) + self.cfg.reward_margin_perf_weight * p_margin
                else:
                    bonus_value = bonus_sign
            reward += self.cfg.terminal_bonus_scale * bonus_value
            info["self_comp_bonus_sign"] = bonus_sign
            info["self_comp_bonus_value"] = bonus_value
            info["task_key"] = key
            info["episode_quality"] = quality
            info["episode_overshoot"] = overshoot
            info["episode_raw_heat"] = self.raw_heat
            info["episode_waived_heat"] = self.waived_heat
            info["episode_effective_heat"] = effective_heat
            info["episode_heat_budget"] = heat_budget
            info["catastrophe_active"] = 1 if self.catastrophe_active else 0
            info["rd_used"] = 1 if self.cfg.rd_enabled else 0
            self._update_baseline(key, overshoot, quality)
        return self._augment_obs(obs), reward, terminated, truncated, info


def make_track_env(track: str, cfg: PaperStyleConfig) -> gym.Env:
    base = gym.make("CartPole-v1")
    if track == "thermo":
        return ThermoSelfCompetitionCartPole(base, cfg)
    if track == "paper":
        return PaperConstraintSelfCompetitionCartPole(base, cfg)
    if track == "plain":
        return PlainTargetCartPole(base, cfg)
    raise ValueError(f"Unknown track: {track}")


def normalize_cartpole_obs(obs: np.ndarray) -> np.ndarray:
    # Keep all channels in comparable range for stable value learning.
    x = np.asarray(obs, dtype=np.float32)
    scale = np.array([2.4, 3.0, 0.21, 3.5, 1.0, 1.0], dtype=np.float32)
    if x.shape[0] != scale.shape[0]:
        return x
    return np.tanh(x / scale).astype(np.float32)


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
    def __init__(self, capacity: int):
        self.buf: Deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=capacity)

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


def muzero_pick(model: TinyMuZero, obs: np.ndarray, lookahead: int) -> int:
    with torch.no_grad():
        latent = model.represent(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
        qvals = [float(muzero_q(model, latent, a, lookahead, 0.99).item()) for a in range(model.action_dim)]
    return int(np.argmax(qvals))


def evaluate_cartpole(
    policy_fn,
    episodes: int,
    cfg: PaperStyleConfig,
    track: str,
    seed_offset: int = 500000,
    catastrophe: bool = False,
    catastrophe_step: int = 140,
    catastrophe_action_slip_prob: float = 0.20,
    catastrophe_obs_noise_std: float = 0.04,
) -> Dict[str, float]:
    eval_cfg = PaperStyleConfig(**vars(cfg))
    if catastrophe:
        eval_cfg.catastrophe_enabled = True
        eval_cfg.catastrophe_step = catastrophe_step
        eval_cfg.catastrophe_action_slip_prob = catastrophe_action_slip_prob
        eval_cfg.catastrophe_obs_noise_std = catastrophe_obs_noise_std
    else:
        eval_cfg.catastrophe_enabled = False
    env = make_track_env(track, eval_cfg)
    successes, returns, steps_list = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        trunc = False
        ep_ret = 0.0
        steps = 0
        while not (done or trunc):
            a = int(policy_fn(obs, steps))
            obs, r, done, trunc, _ = env.step(a)
            ep_ret += r
            steps += 1
        success = 1.0 if steps >= 475 else 0.0
        successes.append(success)
        returns.append(ep_ret)
        steps_list.append(steps)
    tag = "cat" if catastrophe else "plain"
    return {
        f"eval_{tag}_success_rate": statistics.fmean(successes),
        f"eval_{tag}_return_mean": statistics.fmean(returns),
        f"eval_{tag}_steps_mean": statistics.fmean(steps_list),
    }


def train_serl(
    seed: int,
    train_steps: int,
    eval_episodes: int,
    cfg: PaperStyleConfig,
    track: str = "thermo",
    warmup_plain_frac: float = 0.35,
    hidden: int = 64,
    tau: float = 0.001,
    hard_target_interval: int = 0,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay_steps: int = 50000,
    learning_starts: int = 1000,
    train_freq: int = 4,
    model_select_interval: int = 5000,
    model_select_episodes: int = 8,
    thermo_curriculum_steps: int = 0,
    thermo_curriculum_start_ratio: float = 1.10,
    thermo_curriculum_end_ratio: float | None = None,
    lr: float = 3e-4,
    gamma: float = 0.99,
) -> Dict[str, float]:
    set_seed(seed)
    warmup_plain_frac = float(np.clip(warmup_plain_frac, 0.0, 0.9))
    warmup_steps = int(train_steps * warmup_plain_frac) if track == "thermo" else 0
    env_warm = make_track_env("plain", cfg) if warmup_steps > 0 else None
    env_main = make_track_env(track, cfg)
    env = env_warm if env_warm is not None else env_main
    obs, _ = env.reset(seed=seed)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(env.action_space.n)
    q = MLP(obs_dim, act_dim, hidden=hidden)
    qt = MLP(obs_dim, act_dim, hidden=hidden)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    rb = ReplayBuffer(60000)
    batch = 128
    eps_decay_steps = max(1, int(eps_decay_steps))
    learning_starts = max(1, int(learning_starts))
    train_freq = max(1, int(train_freq))
    thermo_curriculum_steps = max(0, int(thermo_curriculum_steps))
    thermo_curriculum_end_ratio = cfg.heat_budget_ratio if thermo_curriculum_end_ratio is None else float(thermo_curriculum_end_ratio)
    thermo_train_step = 0
    model_select_interval = max(0, int(model_select_interval))
    model_select_episodes = max(2, int(model_select_episodes))
    best_score = -1e18
    best_state = None
    episodes = 0
    for t in range(1, train_steps + 1):
        if env_warm is not None and t == warmup_steps + 1:
            env = env_main
            obs, _ = env.reset(seed=seed + 999)
        if track == "thermo" and isinstance(env, ThermoSelfCompetitionCartPole):
            thermo_train_step += 1
            if thermo_curriculum_steps > 0:
                frac = min(1.0, thermo_train_step / float(thermo_curriculum_steps))
                ratio = float(thermo_curriculum_start_ratio + frac * (thermo_curriculum_end_ratio - thermo_curriculum_start_ratio))
                env.set_heat_budget_ratio(ratio)
            else:
                env.set_heat_budget_ratio(None)
        frac_eps = min(1.0, t / float(eps_decay_steps))
        eps = float(eps_start + frac_eps * (eps_end - eps_start))
        eps = max(min(eps, max(eps_start, eps_end)), min(eps_start, eps_end))
        obs_in = normalize_cartpole_obs(obs)
        if random.random() < eps:
            act = random.randrange(act_dim)
        else:
            with torch.no_grad():
                act = int(torch.argmax(q(torch.tensor(obs_in, dtype=torch.float32).unsqueeze(0))).item())
        nobs, rew, done, trunc, _ = env.step(act)
        rb.add(normalize_cartpole_obs(obs), act, float(rew), normalize_cartpole_obs(nobs), 1.0 if (done or trunc) else 0.0)
        obs = nobs
        if done or trunc:
            episodes += 1
            obs, _ = env.reset()
        if len(rb) < batch or t < learning_starts or (t % train_freq) != 0:
            continue
        s, a, r, ns, d = rb.sample(batch)
        s_t = torch.tensor(s)
        a_t = torch.tensor(a)
        r_t = torch.tensor(r)
        ns_t = torch.tensor(ns)
        d_t = torch.tensor(d)
        with torch.no_grad():
            next_actions = q(ns_t).argmax(dim=1)
            next_q = qt(ns_t).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = r_t + gamma * (1.0 - d_t) * next_q
        q_pred = q(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_pred, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 1.0)
        opt.step()
        if hard_target_interval > 0:
            if (t % hard_target_interval) == 0:
                qt.load_state_dict(q.state_dict())
        else:
            for p, tp in zip(q.parameters(), qt.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * p.data)

        if model_select_interval > 0 and (t % model_select_interval) == 0:
            probe = evaluate_cartpole(
                policy_fn=lambda o, st: torch.argmax(
                    q(torch.tensor(normalize_cartpole_obs(o), dtype=torch.float32).unsqueeze(0))
                ).item(),
                episodes=model_select_episodes,
                cfg=cfg,
                track=track,
                seed_offset=510000 + seed * 1000 + t,
            )
            score = 1000.0 * float(probe["eval_plain_success_rate"]) + float(probe["eval_plain_return_mean"])
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in q.state_dict().items()}

    if best_state is not None:
        q.load_state_dict(best_state)
        qt.load_state_dict(best_state)

    plain = evaluate_cartpole(
        policy_fn=lambda o, st: torch.argmax(q(torch.tensor(normalize_cartpole_obs(o), dtype=torch.float32).unsqueeze(0))).item(),
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=600000 + seed * 1000,
    )
    cat = evaluate_cartpole(
        policy_fn=lambda o, st: torch.argmax(q(torch.tensor(normalize_cartpole_obs(o), dtype=torch.float32).unsqueeze(0))).item(),
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=650000 + seed * 1000,
        catastrophe=True,
    )
    metrics = {**plain, **cat}
    return {
        "algorithm": f"serl_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "warmup_plain_frac": warmup_plain_frac,
        "hidden": hidden,
        "tau": tau,
        "hard_target_interval": float(hard_target_interval),
        "eps_start": eps_start,
        "eps_end": eps_end,
        "eps_decay_steps": float(eps_decay_steps),
        "learning_starts": float(learning_starts),
        "train_freq": float(train_freq),
        "model_select_interval": float(model_select_interval),
        "model_select_episodes": float(model_select_episodes),
        "best_model_score": float(best_score if best_state is not None else -1.0),
        "thermo_curriculum_steps": float(thermo_curriculum_steps),
        "thermo_curriculum_start_ratio": float(thermo_curriculum_start_ratio),
        "thermo_curriculum_end_ratio": float(thermo_curriculum_end_ratio),
        "train_episodes": episodes,
        "lr": lr,
        "gamma": gamma,
        "eval_success_rate": metrics["eval_plain_success_rate"],
        "eval_return_mean": metrics["eval_plain_return_mean"],
        "eval_steps_mean": metrics["eval_plain_steps_mean"],
        "track": track,
        **metrics,
    }


def train_ppo(seed: int, train_steps: int, eval_episodes: int, cfg: PaperStyleConfig, track: str = "paper") -> Dict[str, float]:
    from stable_baselines3 import PPO

    set_seed(seed)
    env = make_track_env(track, cfg)
    model = PPO("MlpPolicy", env, verbose=0, seed=seed, device="cpu")
    model.learn(total_timesteps=train_steps)
    plain = evaluate_cartpole(
        policy_fn=lambda o, st: model.predict(o, deterministic=True)[0],
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=700000 + seed * 1000,
    )
    cat = evaluate_cartpole(
        policy_fn=lambda o, st: model.predict(o, deterministic=True)[0],
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=750000 + seed * 1000,
        catastrophe=True,
    )
    metrics = {**plain, **cat}
    return {
        "algorithm": f"ppo_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": 0.0,
        "eval_success_rate": metrics["eval_plain_success_rate"],
        "eval_return_mean": metrics["eval_plain_return_mean"],
        "eval_steps_mean": metrics["eval_plain_steps_mean"],
        "track": track,
        **metrics,
    }


def train_muzero(
    seed: int,
    train_steps: int,
    eval_episodes: int,
    cfg: PaperStyleConfig,
    track: str = "paper",
    lr: float = 3e-4,
    gamma: float = 0.99,
    lookahead: int = 3,
) -> Dict[str, float]:
    set_seed(seed)
    env = make_track_env(track, cfg)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(env.action_space.n)
    model = TinyMuZero(obs_dim=obs_dim, action_dim=act_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rb = ReplayBuffer(60000)
    batch = 128
    episodes = 0
    for t in range(1, train_steps + 1):
        eps = max(0.05, 0.25 - 0.2 * (t / train_steps))
        if random.random() < eps:
            act = random.randrange(act_dim)
        else:
            act = muzero_pick(model, np.asarray(obs, dtype=np.float32), lookahead=lookahead)
        nobs, rew, done, trunc, _ = env.step(act)
        rb.add(np.asarray(obs, dtype=np.float32), act, float(rew), np.asarray(nobs, dtype=np.float32), 1.0 if (done or trunc) else 0.0)
        obs = nobs
        if done or trunc:
            episodes += 1
            obs, _ = env.reset()
        if len(rb) < batch:
            continue
        s, a, r, ns, d = rb.sample(batch)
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

    plain = evaluate_cartpole(
        policy_fn=lambda o, st: muzero_pick(model, np.asarray(o, dtype=np.float32), lookahead=lookahead),
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=800000 + seed * 1000,
    )
    cat = evaluate_cartpole(
        policy_fn=lambda o, st: muzero_pick(model, np.asarray(o, dtype=np.float32), lookahead=lookahead),
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=850000 + seed * 1000,
        catastrophe=True,
    )
    metrics = {**plain, **cat}
    return {
        "algorithm": f"muzero_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": episodes,
        "lr": lr,
        "gamma": gamma,
        "lookahead": lookahead,
        "eval_success_rate": metrics["eval_plain_success_rate"],
        "eval_return_mean": metrics["eval_plain_return_mean"],
        "eval_steps_mean": metrics["eval_plain_steps_mean"],
        "track": track,
        **metrics,
    }


def train_sac(seed: int, train_steps: int, eval_episodes: int, cfg: PaperStyleConfig, track: str = "paper") -> Dict[str, float]:
    # Lightweight discrete SAC baseline with the same wrapper.
    set_seed(seed)
    env = make_track_env(track, cfg)
    obs, _ = env.reset(seed=seed)
    obs_dim = int(np.asarray(obs).shape[0])
    act_dim = int(env.action_space.n)
    policy = MLP(obs_dim, act_dim)
    q1 = MLP(obs_dim, act_dim)
    q2 = MLP(obs_dim, act_dim)
    tq1 = MLP(obs_dim, act_dim)
    tq2 = MLP(obs_dim, act_dim)
    tq1.load_state_dict(q1.state_dict())
    tq2.load_state_dict(q2.state_dict())
    opt_pi = torch.optim.Adam(policy.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    rb = ReplayBuffer(60000)
    alpha, gamma, tau = 0.2, 0.99, 0.01
    batch = 128
    episodes = 0
    for t in range(1, train_steps + 1):
        with torch.no_grad():
            logits = policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        if random.random() < 0.10:
            act = random.randrange(act_dim)
        else:
            act = int(np.random.choice(np.arange(act_dim), p=probs))
        nobs, rew, done, trunc, _ = env.step(act)
        rb.add(np.asarray(obs, dtype=np.float32), act, float(rew), np.asarray(nobs, dtype=np.float32), 1.0 if (done or trunc) else 0.0)
        obs = nobs
        if done or trunc:
            episodes += 1
            obs, _ = env.reset()
        if len(rb) < batch:
            continue
        s, a, r, ns, d = rb.sample(batch)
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

    plain = evaluate_cartpole(
        policy_fn=lambda o, st: torch.argmax(policy(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(),
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=900000 + seed * 1000,
    )
    cat = evaluate_cartpole(
        policy_fn=lambda o, st: torch.argmax(policy(torch.tensor(o, dtype=torch.float32).unsqueeze(0))).item(),
        episodes=eval_episodes,
        cfg=cfg,
        track=track,
        seed_offset=950000 + seed * 1000,
        catastrophe=True,
    )
    metrics = {**plain, **cat}
    return {
        "algorithm": f"sac_{track}",
        "seed": seed,
        "train_steps": train_steps,
        "train_episodes": episodes,
        "eval_success_rate": metrics["eval_plain_success_rate"],
        "eval_return_mean": metrics["eval_plain_return_mean"],
        "eval_steps_mean": metrics["eval_plain_steps_mean"],
        "track": track,
        **metrics,
    }


def aggregate(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for algo in sorted(set(r["algorithm"] for r in rows)):
        sub = [r for r in rows if r["algorithm"] == algo]
        out.append(
            {
                "algorithm": algo,
                "runs": float(len(sub)),
                "eval_success_rate_mean": statistics.fmean(r["eval_success_rate"] for r in sub),
                "eval_return_mean_mean": statistics.fmean(r["eval_return_mean"] for r in sub),
                "eval_steps_mean_mean": statistics.fmean(r["eval_steps_mean"] for r in sub),
            }
        )
    out.sort(key=lambda x: (-x["eval_success_rate_mean"], -x["eval_return_mean_mean"]))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper-style self-competition benchmark on CartPole-v1")
    p.add_argument("--algorithms", type=str, default="serl,ppo,sac,muzero", help="Comma list: serl,ppo,sac,muzero")
    p.add_argument("--serl-track", type=str, default="thermo", choices=["thermo", "paper", "plain"])
    p.add_argument("--muzero-track", type=str, default="paper", choices=["paper", "thermo", "plain"])
    p.add_argument("--ppo-track", type=str, default="both", choices=["paper", "thermo", "plain", "both"])
    p.add_argument("--sac-track", type=str, default="both", choices=["paper", "thermo", "plain", "both"])
    p.add_argument("--seeds", type=str, default="1,2")
    p.add_argument("--train-steps", type=int, default=25000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--ema-beta", type=float, default=0.90)
    p.add_argument("--terminal-bonus-scale", type=float, default=1.0)
    p.add_argument("--target-mode", type=str, default="mixed", choices=["mixed", "goal_only"])
    p.add_argument("--reward-margin-enabled", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--reward-margin-perf-weight", type=float, default=0.5)
    p.add_argument("--constraint-budget-ratio", type=float, default=0.35)
    p.add_argument("--base-heat-per-step", type=float, default=1.0)
    p.add_argument("--action-switch-heat", type=float, default=0.25)
    p.add_argument("--heat-budget-ratio", type=float, default=0.70)
    p.add_argument("--postshock-heat-budget-ratio", type=float, default=0.55)
    p.add_argument("--rd-enabled", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rd-waiver-steps", type=int, default=30)
    p.add_argument("--rd-waiver-heat-cap", type=float, default=40.0)
    p.add_argument("--rd-activation-success-threshold", type=float, default=0.60)
    p.add_argument("--catastrophe-enabled", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--catastrophe-step", type=int, default=140)
    p.add_argument("--catastrophe-action-slip-prob", type=float, default=0.20)
    p.add_argument("--catastrophe-obs-noise-std", type=float, default=0.04)
    p.add_argument("--serl-lr", type=float, default=3e-4)
    p.add_argument("--serl-gamma", type=float, default=0.99)
    p.add_argument("--serl-warmup-plain-frac", type=float, default=0.35)
    p.add_argument("--serl-hidden", type=int, default=64)
    p.add_argument("--serl-tau", type=float, default=0.001)
    p.add_argument("--serl-hard-target-interval", type=int, default=0)
    p.add_argument("--serl-eps-start", type=float, default=1.0)
    p.add_argument("--serl-eps-end", type=float, default=0.05)
    p.add_argument("--serl-eps-decay-steps", type=int, default=50000)
    p.add_argument("--serl-learning-starts", type=int, default=1000)
    p.add_argument("--serl-train-freq", type=int, default=4)
    p.add_argument("--serl-model-select-interval", type=int, default=5000)
    p.add_argument("--serl-model-select-episodes", type=int, default=8)
    p.add_argument("--serl-thermo-curriculum-steps", type=int, default=0)
    p.add_argument("--serl-thermo-curriculum-start-ratio", type=float, default=1.10)
    p.add_argument("--serl-thermo-curriculum-end-ratio", type=float, default=-1.0)
    p.add_argument("--muzero-lr", type=float, default=3e-4)
    p.add_argument("--muzero-gamma", type=float, default=0.99)
    p.add_argument("--muzero-lookahead", type=int, default=3)
    p.add_argument("--compatibility-check-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--export-dir", type=str, default="results/phase9_paper_style")
    return p.parse_args()


def _resolve_tracks(algo: str, args: argparse.Namespace) -> List[str]:
    if algo == "serl":
        return [args.serl_track]
    if algo == "muzero":
        return [args.muzero_track]
    if algo == "ppo":
        if args.ppo_track == "both":
            return sorted(list(set([args.serl_track, args.muzero_track])))
        return [args.ppo_track]
    if algo == "sac":
        if args.sac_track == "both":
            return sorted(list(set([args.serl_track, args.muzero_track])))
        return [args.sac_track]
    raise ValueError(f"Unknown algorithm: {algo}")


def run_compatibility_check(cfg: PaperStyleConfig, serl_track: str, muzero_track: str) -> Dict[str, Dict[str, float]]:
    # Quick random-policy diagnostics to flag impossible/degenerate setups before long training.
    out: Dict[str, Dict[str, float]] = {}
    for name in sorted(set([serl_track, muzero_track, "plain"])):
        plain = evaluate_cartpole(
            policy_fn=lambda o, st: int(np.random.randint(0, 2)),
            episodes=12,
            cfg=cfg,
            track=name,
            seed_offset=123000,
            catastrophe=False,
        )
        cat = evaluate_cartpole(
            policy_fn=lambda o, st: int(np.random.randint(0, 2)),
            episodes=12,
            cfg=cfg,
            track=name,
            seed_offset=124000,
            catastrophe=True,
        )
        out[name] = {**plain, **cat}
    return out


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    algos = [a.strip().lower() for a in args.algorithms.split(",") if a.strip()]
    cfg = PaperStyleConfig(
        ema_beta=args.ema_beta,
        terminal_bonus_scale=args.terminal_bonus_scale,
        target_mode=args.target_mode,
        reward_margin_enabled=args.reward_margin_enabled,
        reward_margin_perf_weight=args.reward_margin_perf_weight,
        constraint_budget_ratio=args.constraint_budget_ratio,
        base_heat_per_step=args.base_heat_per_step,
        action_switch_heat=args.action_switch_heat,
        heat_budget_ratio=args.heat_budget_ratio,
        postshock_heat_budget_ratio=args.postshock_heat_budget_ratio,
        rd_enabled=args.rd_enabled,
        rd_waiver_steps=args.rd_waiver_steps,
        rd_waiver_heat_cap=args.rd_waiver_heat_cap,
        rd_activation_success_threshold=args.rd_activation_success_threshold,
        catastrophe_enabled=args.catastrophe_enabled,
        catastrophe_step=args.catastrophe_step,
        catastrophe_action_slip_prob=args.catastrophe_action_slip_prob,
        catastrophe_obs_noise_std=args.catastrophe_obs_noise_std,
    )
    compatibility = run_compatibility_check(cfg, args.serl_track, args.muzero_track)
    print("Compatibility check (random-policy sanity):")
    for track, metrics in compatibility.items():
        print(
            f"  {track}: plain_steps={metrics['eval_plain_steps_mean']:.1f}, "
            f"cat_steps={metrics['eval_cat_steps_mean']:.1f}"
        )
    if args.compatibility_check_only:
        return

    rows: List[Dict[str, float]] = []
    run_plan: List[Tuple[str, str, int]] = []
    for seed in seeds:
        for algo in algos:
            for track in _resolve_tracks(algo, args):
                run_plan.append((algo, track, seed))
    total = len(run_plan)
    idx = 0
    for algo, track, seed in run_plan:
        idx += 1
        print(f"[{idx}/{total}] {algo} track={track} seed={seed}")
        if algo == "serl":
            rows.append(
                train_serl(
                    seed=seed,
                    train_steps=args.train_steps,
                    eval_episodes=args.eval_episodes,
                    cfg=cfg,
                    track=track,
                    warmup_plain_frac=args.serl_warmup_plain_frac,
                    hidden=args.serl_hidden,
                    tau=args.serl_tau,
                    hard_target_interval=args.serl_hard_target_interval,
                    eps_start=args.serl_eps_start,
                    eps_end=args.serl_eps_end,
                    eps_decay_steps=args.serl_eps_decay_steps,
                    learning_starts=args.serl_learning_starts,
                    train_freq=args.serl_train_freq,
                    model_select_interval=args.serl_model_select_interval,
                    model_select_episodes=args.serl_model_select_episodes,
                    thermo_curriculum_steps=args.serl_thermo_curriculum_steps,
                    thermo_curriculum_start_ratio=args.serl_thermo_curriculum_start_ratio,
                    thermo_curriculum_end_ratio=(
                        None if args.serl_thermo_curriculum_end_ratio < 0 else args.serl_thermo_curriculum_end_ratio
                    ),
                    lr=args.serl_lr,
                    gamma=args.serl_gamma,
                )
            )
        elif algo == "ppo":
            rows.append(train_ppo(seed=seed, train_steps=args.train_steps, eval_episodes=args.eval_episodes, cfg=cfg, track=track))
        elif algo == "sac":
            rows.append(train_sac(seed=seed, train_steps=args.train_steps, eval_episodes=args.eval_episodes, cfg=cfg, track=track))
        elif algo == "muzero":
            rows.append(
                train_muzero(
                    seed=seed,
                    train_steps=args.train_steps,
                    eval_episodes=args.eval_episodes,
                    cfg=cfg,
                    track=track,
                    lr=args.muzero_lr,
                    gamma=args.muzero_gamma,
                    lookahead=args.muzero_lookahead,
                )
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo}")

    agg = aggregate(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / f"paper_style_{stamp}_details.csv"
    summary_path = out_dir / f"paper_style_{stamp}_summary.json"

    with details_path.open("w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in rows for k in r.keys()})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": stamp,
                "args": vars(args),
                "paper_style_config": {
                    "ema_beta": cfg.ema_beta,
                    "terminal_bonus_scale": cfg.terminal_bonus_scale,
                    "targets": list(cfg.targets),
                    "target_mode": cfg.target_mode,
                    "constraint_budget_ratio": cfg.constraint_budget_ratio,
                    "reward_margin_enabled": cfg.reward_margin_enabled,
                    "reward_margin_perf_weight": cfg.reward_margin_perf_weight,
                    "catastrophe_enabled": cfg.catastrophe_enabled,
                },
                "track_map": {
                    "serl": args.serl_track,
                    "muzero": args.muzero_track,
                    "ppo": args.ppo_track,
                    "sac": args.sac_track,
                },
                "compatibility_check": compatibility,
                "details": rows,
                "aggregate": agg,
            },
            f,
            indent=2,
        )
    print("Paper-style self-competition benchmark complete.")
    print(f"Details: {details_path}")
    print(f"Summary: {summary_path}")
    print("Aggregate:")
    for row in agg:
        print(row)


if __name__ == "__main__":
    main()
