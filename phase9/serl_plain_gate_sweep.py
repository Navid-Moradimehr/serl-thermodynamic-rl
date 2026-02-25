import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from phase9.paper_style_selfcomp_benchmark import PaperStyleConfig, train_serl


def aggregate(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    groups: Dict[str, List[Dict[str, float]]] = {}
    for r in rows:
        groups.setdefault(str(r["config_name"]), []).append(r)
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
    seeds = [1, 2]
    train_steps = 80000
    eval_episodes = 20
    cfg = PaperStyleConfig(
        target_mode="goal_only",
        terminal_bonus_scale=0.0,
        rd_enabled=False,
        reward_margin_enabled=False,
        catastrophe_enabled=False,
    )
    configs = [
        {"name": "h64_lr3e4_soft", "hidden": 64, "lr": 3e-4, "tau": 0.001, "hard": 0, "eps_decay": 80000, "freq": 4},
        {"name": "h64_lr3e4_hard1000", "hidden": 64, "lr": 3e-4, "tau": 0.001, "hard": 1000, "eps_decay": 80000, "freq": 4},
        {"name": "h64_lr3e4_hard2000", "hidden": 64, "lr": 3e-4, "tau": 0.001, "hard": 2000, "eps_decay": 80000, "freq": 4},
        {"name": "h64_lr1e4_soft", "hidden": 64, "lr": 1e-4, "tau": 0.001, "hard": 0, "eps_decay": 100000, "freq": 4},
        {"name": "h64_lr5e4_soft", "hidden": 64, "lr": 5e-4, "tau": 0.001, "hard": 0, "eps_decay": 80000, "freq": 4},
        {"name": "h32_lr3e4_soft", "hidden": 32, "lr": 3e-4, "tau": 0.001, "hard": 0, "eps_decay": 80000, "freq": 4},
        {"name": "h32_lr3e4_hard1000", "hidden": 32, "lr": 3e-4, "tau": 0.001, "hard": 1000, "eps_decay": 80000, "freq": 4},
        {"name": "h64_lr3e4_soft_f1", "hidden": 64, "lr": 3e-4, "tau": 0.001, "hard": 0, "eps_decay": 80000, "freq": 1},
        {"name": "h64_lr3e4_soft_f8", "hidden": 64, "lr": 3e-4, "tau": 0.001, "hard": 0, "eps_decay": 80000, "freq": 8},
        {"name": "h64_lr3e4_soft_ls5000", "hidden": 64, "lr": 3e-4, "tau": 0.001, "hard": 0, "eps_decay": 80000, "freq": 4, "ls": 5000},
        {"name": "h64_lr3e4_soft_tau5e4", "hidden": 64, "lr": 3e-4, "tau": 5e-4, "hard": 0, "eps_decay": 80000, "freq": 4},
        {"name": "h64_lr3e4_soft_tau2e3", "hidden": 64, "lr": 3e-4, "tau": 0.002, "hard": 0, "eps_decay": 80000, "freq": 4},
    ]
    rows: List[Dict[str, float]] = []
    total = len(configs) * len(seeds)
    i = 0
    for c in configs:
        for seed in seeds:
            i += 1
            print(f"[{i}/{total}] {c['name']} seed={seed}")
            rec = train_serl(
                seed=seed,
                train_steps=train_steps,
                eval_episodes=eval_episodes,
                cfg=cfg,
                track="plain",
                warmup_plain_frac=0.0,
                hidden=int(c["hidden"]),
                tau=float(c["tau"]),
                hard_target_interval=int(c["hard"]),
                eps_start=1.0,
                eps_end=0.05,
                eps_decay_steps=int(c["eps_decay"]),
                learning_starts=int(c.get("ls", 1000)),
                train_freq=int(c["freq"]),
                lr=float(c["lr"]),
                gamma=0.99,
            )
            rec["config_name"] = c["name"]
            rows.append(rec)

    agg = aggregate(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path("results/phase9_serl_plain_gate")
    out_dir.mkdir(parents=True, exist_ok=True)
    details = out_dir / f"serl_plain_gate_{stamp}_details.csv"
    summary = out_dir / f"serl_plain_gate_{stamp}_summary.json"
    fields = sorted({k for r in rows for k in r.keys()})
    with details.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with summary.open("w", encoding="utf-8") as f:
        json.dump({"timestamp": stamp, "seeds": seeds, "train_steps": train_steps, "eval_episodes": eval_episodes, "configs": configs, "aggregate": agg, "details": rows}, f, indent=2)
    print("SERL plain gate sweep complete.")
    print(f"Details: {details}")
    print(f"Summary: {summary}")
    print("Top configs:")
    for row in agg[:8]:
        print(row)


if __name__ == "__main__":
    main()

