import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from phase9.paper_style_selfcomp_benchmark import PaperStyleConfig, train_muzero, train_ppo, train_sac, train_serl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep SERL and MuZero under paper-style self-competition + R&D contracts")
    p.add_argument("--seeds", type=str, default="1,2")
    p.add_argument("--train-steps", type=int, default=20000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--profile", type=str, default="top", choices=["top", "full"])
    p.add_argument("--scenario", type=str, default="normal", choices=["normal", "catastrophe"])
    p.add_argument("--include-baselines", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--serl-track", type=str, default="thermo", choices=["thermo", "paper", "plain"])
    p.add_argument("--muzero-track", type=str, default="paper", choices=["paper", "thermo", "plain"])
    p.add_argument("--export-dir", type=str, default="results/phase9_paper_style_sweep")
    return p.parse_args()


def aggregate(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    groups: Dict[str, List[Dict[str, float]]] = {}
    for r in rows:
        key = f"{r['algorithm']}|{r['config_name']}"
        groups.setdefault(key, []).append(r)
    out: List[Dict[str, float]] = []
    for key, subset in groups.items():
        algo, cfg_name = key.split("|", 1)
        out.append(
            {
                "algorithm": algo,
                "config_name": cfg_name,
                "runs": float(len(subset)),
                "eval_success_rate_mean": statistics.fmean(x["eval_success_rate"] for x in subset),
                "eval_return_mean_mean": statistics.fmean(x["eval_return_mean"] for x in subset),
                "eval_steps_mean_mean": statistics.fmean(x["eval_steps_mean"] for x in subset),
            }
        )
    out.sort(key=lambda x: (-x["eval_success_rate_mean"], -x["eval_return_mean_mean"]))
    return out


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.profile == "full":
        serl_cfgs = [
            {"name": "serl_thermo_baseline", "rd_enabled": False, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.0, "target_mode": "goal_only"},
            {"name": "serl_thermo_rd_small", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.35, "target_mode": "goal_only"},
            {"name": "serl_thermo_margin_goal", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.35, "target_mode": "goal_only", "reward_margin_enabled": True},
            {"name": "serl_thermo_margin_mixed", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.35, "target_mode": "mixed", "reward_margin_enabled": True},
            {"name": "serl_thermo_tight_budget", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.35, "target_mode": "goal_only", "heat_budget_ratio": 0.62},
            {"name": "serl_thermo_lite_heat", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.50, "target_mode": "goal_only", "base_heat_per_step": 0.8, "action_switch_heat": 0.18},
        ]
        muzero_cfgs = [
            {"name": "muzero_paper_baseline_l3", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 3, "target_mode": "goal_only"},
            {"name": "muzero_paper_margin_l3", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 3, "target_mode": "goal_only", "reward_margin_enabled": True},
            {"name": "muzero_paper_margin_l4", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 4, "target_mode": "goal_only", "reward_margin_enabled": True},
            {"name": "muzero_paper_margin_l2", "rd_enabled": False, "muzero_lr": 2e-4, "muzero_gamma": 0.99, "lookahead": 2, "target_mode": "goal_only", "reward_margin_enabled": True},
            {"name": "muzero_paper_mixed_margin_l3", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 3, "target_mode": "mixed", "reward_margin_enabled": True},
            {"name": "muzero_paper_tight_constraint_l3", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 3, "target_mode": "goal_only", "constraint_budget_ratio": 0.30},
        ]
    else:
        # Targeted 50k sweep profile: only strongest candidates from previous run.
        serl_cfgs = [
            {"name": "serl_thermo_margin_goal", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.35, "target_mode": "goal_only", "reward_margin_enabled": True},
            {"name": "serl_thermo_rd_small", "rd_enabled": True, "rd_waiver_steps": 20, "rd_waiver_heat_cap": 20.0, "serl_lr": 3e-4, "serl_gamma": 0.99, "serl_warmup_plain_frac": 0.35, "target_mode": "goal_only"},
        ]
        muzero_cfgs = [
            {"name": "muzero_paper_margin_l3", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 3, "target_mode": "goal_only", "reward_margin_enabled": True},
            {"name": "muzero_paper_baseline_l3", "rd_enabled": False, "muzero_lr": 3e-4, "muzero_gamma": 0.99, "lookahead": 3, "target_mode": "goal_only"},
        ]

    rows: List[Dict[str, float]] = []
    baseline_cfgs = [{"name": "baseline_control", "target_mode": "goal_only"}, {"name": "baseline_margin", "target_mode": "goal_only", "reward_margin_enabled": True}] if args.include_baselines else []
    total = len(seeds) * (len(serl_cfgs) + len(muzero_cfgs) + 2 * len(baseline_cfgs))
    idx = 0
    for cfg in serl_cfgs:
        for seed in seeds:
            idx += 1
            print(f"[{idx}/{total}] {cfg['name']} seed={seed}")
            pcfg = PaperStyleConfig(
                ema_beta=0.90,
                terminal_bonus_scale=float(cfg.get("terminal_bonus_scale", 1.0)),
                target_mode=str(cfg.get("target_mode", "goal_only")),
                reward_margin_enabled=bool(cfg.get("reward_margin_enabled", False)),
                constraint_budget_ratio=float(cfg.get("constraint_budget_ratio", 0.35)),
                base_heat_per_step=float(cfg.get("base_heat_per_step", 1.0)),
                action_switch_heat=float(cfg.get("action_switch_heat", 0.25)),
                heat_budget_ratio=float(cfg.get("heat_budget_ratio", 0.70)),
                postshock_heat_budget_ratio=0.55,
                rd_enabled=bool(cfg.get("rd_enabled", False)),
                rd_waiver_steps=int(cfg.get("rd_waiver_steps", 30)),
                rd_waiver_heat_cap=float(cfg.get("rd_waiver_heat_cap", 40.0)),
                catastrophe_enabled=(args.scenario == "catastrophe"),
                catastrophe_step=140,
                catastrophe_action_slip_prob=0.20,
                catastrophe_obs_noise_std=0.04,
            )
            rec = train_serl(
                seed=seed,
                train_steps=args.train_steps,
                eval_episodes=args.eval_episodes,
                cfg=pcfg,
                track=args.serl_track,
                warmup_plain_frac=float(cfg.get("serl_warmup_plain_frac", 0.35)),
                lr=float(cfg["serl_lr"]),
                gamma=float(cfg["serl_gamma"]),
            )
            rec["config_name"] = cfg["name"]
            rec["rd_enabled"] = 1.0 if pcfg.rd_enabled else 0.0
            rec["rd_waiver_steps"] = float(pcfg.rd_waiver_steps)
            rec["rd_waiver_heat_cap"] = float(pcfg.rd_waiver_heat_cap)
            rec["terminal_bonus_scale"] = float(pcfg.terminal_bonus_scale)
            rec["heat_budget_ratio"] = float(pcfg.heat_budget_ratio)
            rec["serl_warmup_plain_frac"] = float(cfg.get("serl_warmup_plain_frac", 0.35))
            rec["target_mode"] = pcfg.target_mode
            rec["reward_margin_enabled"] = 1.0 if pcfg.reward_margin_enabled else 0.0
            rec["scenario"] = args.scenario
            rows.append(rec)

    for cfg in muzero_cfgs:
        for seed in seeds:
            idx += 1
            print(f"[{idx}/{total}] {cfg['name']} seed={seed}")
            pcfg = PaperStyleConfig(
                ema_beta=0.90,
                terminal_bonus_scale=float(cfg.get("terminal_bonus_scale", 1.0)),
                target_mode=str(cfg.get("target_mode", "goal_only")),
                reward_margin_enabled=bool(cfg.get("reward_margin_enabled", False)),
                constraint_budget_ratio=float(cfg.get("constraint_budget_ratio", 0.35)),
                heat_budget_ratio=float(cfg.get("heat_budget_ratio", 0.70)),
                postshock_heat_budget_ratio=0.55,
                rd_enabled=bool(cfg.get("rd_enabled", False)),
                rd_waiver_steps=int(cfg.get("rd_waiver_steps", 30)),
                rd_waiver_heat_cap=float(cfg.get("rd_waiver_heat_cap", 40.0)),
                catastrophe_enabled=(args.scenario == "catastrophe"),
                catastrophe_step=140,
                catastrophe_action_slip_prob=0.20,
                catastrophe_obs_noise_std=0.04,
            )
            rec = train_muzero(
                seed=seed,
                train_steps=args.train_steps,
                eval_episodes=args.eval_episodes,
                cfg=pcfg,
                track=args.muzero_track,
                lr=float(cfg["muzero_lr"]),
                gamma=float(cfg["muzero_gamma"]),
                lookahead=int(cfg["lookahead"]),
            )
            rec["config_name"] = cfg["name"]
            rec["rd_enabled"] = 1.0 if pcfg.rd_enabled else 0.0
            rec["rd_waiver_steps"] = float(pcfg.rd_waiver_steps)
            rec["rd_waiver_heat_cap"] = float(pcfg.rd_waiver_heat_cap)
            rec["terminal_bonus_scale"] = float(pcfg.terminal_bonus_scale)
            rec["heat_budget_ratio"] = float(pcfg.heat_budget_ratio)
            rec["target_mode"] = pcfg.target_mode
            rec["reward_margin_enabled"] = 1.0 if pcfg.reward_margin_enabled else 0.0
            rec["scenario"] = args.scenario
            rows.append(rec)

    if args.include_baselines:
        for cfg in baseline_cfgs:
            for seed in seeds:
                idx += 1
                print(f"[{idx}/{total}] ppo_{args.muzero_track}:{cfg['name']} seed={seed}")
                pcfg = PaperStyleConfig(
                    ema_beta=0.90,
                    target_mode=str(cfg.get("target_mode", "goal_only")),
                    reward_margin_enabled=bool(cfg.get("reward_margin_enabled", False)),
                    catastrophe_enabled=(args.scenario == "catastrophe"),
                    catastrophe_step=140,
                    catastrophe_action_slip_prob=0.20,
                    catastrophe_obs_noise_std=0.04,
                )
                rec = train_ppo(seed=seed, train_steps=args.train_steps, eval_episodes=args.eval_episodes, cfg=pcfg, track=args.muzero_track)
                rec["config_name"] = f"ppo_{cfg['name']}"
                rec["scenario"] = args.scenario
                rows.append(rec)
                idx += 1
                print(f"[{idx}/{total}] sac_{args.muzero_track}:{cfg['name']} seed={seed}")
                rec = train_sac(seed=seed, train_steps=args.train_steps, eval_episodes=args.eval_episodes, cfg=pcfg, track=args.muzero_track)
                rec["config_name"] = f"sac_{cfg['name']}"
                rec["scenario"] = args.scenario
                rows.append(rec)

    agg = aggregate(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details = out_dir / f"paper_style_sweep_{stamp}_details.csv"
    summary = out_dir / f"paper_style_sweep_{stamp}_summary.json"
    with details.open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({k for row in rows for k in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with summary.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": stamp,
                "args": vars(args),
                "serl_configs": serl_cfgs,
                "muzero_configs": muzero_cfgs,
                "details": rows,
                "aggregate": agg,
            },
            f,
            indent=2,
        )
    print("Paper-style sweep complete.")
    print(f"Details: {details}")
    print(f"Summary: {summary}")
    print("Top configs:")
    for row in agg[:8]:
        print(row)


if __name__ == "__main__":
    main()
