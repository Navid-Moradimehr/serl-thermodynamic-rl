import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from phase9.paper_style_selfcomp_benchmark import PaperStyleConfig, train_serl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SERL thermo reliability tuning sweep")
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--train-steps", type=int, default=20000)
    p.add_argument("--eval-episodes", type=int, default=25)
    p.add_argument("--scenario", type=str, default="normal", choices=["normal", "catastrophe"])
    p.add_argument("--export-dir", type=str, default="results/phase9_serl_tune")
    return p.parse_args()


def aggregate(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    groups: Dict[str, List[Dict[str, float]]] = {}
    for row in rows:
        groups.setdefault(str(row["config_name"]), []).append(row)
    out: List[Dict[str, float]] = []
    for name, sub in groups.items():
        succ = [float(x["eval_success_rate"]) for x in sub]
        ret = [float(x["eval_return_mean"]) for x in sub]
        out.append(
            {
                "config_name": name,
                "runs": float(len(sub)),
                "eval_success_rate_mean": statistics.fmean(succ),
                "eval_success_rate_std": statistics.pstdev(succ) if len(succ) > 1 else 0.0,
                "eval_return_mean_mean": statistics.fmean(ret),
            }
        )
    out.sort(key=lambda x: (-float(x["eval_success_rate_mean"]), float(x["eval_success_rate_std"]), -float(x["eval_return_mean_mean"])))
    return out


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cfgs = [
        {"name": "base_nowarm", "warmup": 0.0, "rd": False, "margin": False, "heat_budget_ratio": 0.70, "base_heat": 1.0, "switch_heat": 0.25},
        {"name": "base_warm35", "warmup": 0.35, "rd": False, "margin": False, "heat_budget_ratio": 0.70, "base_heat": 1.0, "switch_heat": 0.25},
        {"name": "rd_warm20", "warmup": 0.20, "rd": True, "margin": False, "heat_budget_ratio": 0.70, "base_heat": 1.0, "switch_heat": 0.25},
        {"name": "rd_warm35", "warmup": 0.35, "rd": True, "margin": False, "heat_budget_ratio": 0.70, "base_heat": 1.0, "switch_heat": 0.25},
        {"name": "rd_margin_warm20", "warmup": 0.20, "rd": True, "margin": True, "heat_budget_ratio": 0.70, "base_heat": 1.0, "switch_heat": 0.25},
        {"name": "rd_margin_warm35", "warmup": 0.35, "rd": True, "margin": True, "heat_budget_ratio": 0.70, "base_heat": 1.0, "switch_heat": 0.25},
        {"name": "rd_margin_looseheat", "warmup": 0.35, "rd": True, "margin": True, "heat_budget_ratio": 0.85, "base_heat": 0.7, "switch_heat": 0.15},
        {"name": "rd_looseheat_nowarm", "warmup": 0.0, "rd": True, "margin": False, "heat_budget_ratio": 0.85, "base_heat": 0.7, "switch_heat": 0.15},
    ]
    rows: List[Dict[str, float]] = []
    total = len(cfgs) * len(seeds)
    idx = 0
    for cfg in cfgs:
        for seed in seeds:
            idx += 1
            print(f"[{idx}/{total}] {cfg['name']} seed={seed}")
            pcfg = PaperStyleConfig(
                target_mode="goal_only",
                reward_margin_enabled=bool(cfg["margin"]),
                heat_budget_ratio=float(cfg["heat_budget_ratio"]),
                postshock_heat_budget_ratio=0.55,
                base_heat_per_step=float(cfg["base_heat"]),
                action_switch_heat=float(cfg["switch_heat"]),
                rd_enabled=bool(cfg["rd"]),
                rd_waiver_steps=20,
                rd_waiver_heat_cap=20.0,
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
                track="thermo",
                warmup_plain_frac=float(cfg["warmup"]),
                lr=3e-4,
                gamma=0.99,
            )
            rec["config_name"] = cfg["name"]
            rows.append(rec)

    agg = aggregate(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / f"serl_tune_{stamp}_details.csv"
    summary_path = out_dir / f"serl_tune_{stamp}_summary.json"
    fields = sorted({k for r in rows for k in r.keys()})
    with details_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"timestamp": stamp, "args": vars(args), "configs": cfgs, "details": rows, "aggregate": agg}, f, indent=2)
    print("SERL reliability tuning complete.")
    print(f"Details: {details_path}")
    print(f"Summary: {summary_path}")
    print("Top configs:")
    for row in agg[:8]:
        print(row)


if __name__ == "__main__":
    main()
