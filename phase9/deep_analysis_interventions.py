import argparse
import csv
import json
import statistics
import time
from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase9.paper_style_selfcomp_benchmark import PaperStyleConfig, train_muzero, train_serl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deep analysis: isolated fixes then smart combination")
    p.add_argument("--iso-seeds", type=str, default="1,2,3")
    p.add_argument("--combo-seeds", type=str, default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--iso-train-steps", type=int, default=12000)
    p.add_argument("--combo-train-steps", type=int, default=30000)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--export-dir", type=str, default="results/phase9_deep_analysis")
    return p.parse_args()


def score(row: Dict[str, float]) -> float:
    # Balanced score for normal+catastrophe validation.
    return (
        0.45 * float(row["eval_plain_success_rate"])
        + 0.25 * float(row["eval_cat_success_rate"])
        + 0.20 * (float(row["eval_plain_return_mean"]) / 500.0)
        + 0.10 * (float(row["eval_cat_return_mean"]) / 500.0)
    )


def summarize(rows: List[Dict[str, float]], group_key: str) -> List[Dict[str, float]]:
    groups: Dict[str, List[Dict[str, float]]] = {}
    for r in rows:
        key = str(r[group_key])
        groups.setdefault(key, []).append(r)
    out: List[Dict[str, float]] = []
    for key, sub in groups.items():
        item = {
            group_key: key,
            "runs": float(len(sub)),
            "eval_plain_success_rate_mean": statistics.fmean(float(r["eval_plain_success_rate"]) for r in sub),
            "eval_cat_success_rate_mean": statistics.fmean(float(r["eval_cat_success_rate"]) for r in sub),
            "eval_plain_return_mean_mean": statistics.fmean(float(r["eval_plain_return_mean"]) for r in sub),
            "eval_cat_return_mean_mean": statistics.fmean(float(r["eval_cat_return_mean"]) for r in sub),
        }
        item["score_mean"] = score(
            {
                "eval_plain_success_rate": item["eval_plain_success_rate_mean"],
                "eval_cat_success_rate": item["eval_cat_success_rate_mean"],
                "eval_plain_return_mean": item["eval_plain_return_mean_mean"],
                "eval_cat_return_mean": item["eval_cat_return_mean_mean"],
            }
        )
        out.append(item)
    out.sort(key=lambda x: -float(x["score_mean"]))
    return out


def run_iso_serl(seeds: List[int], train_steps: int, eval_eps: int) -> List[Dict[str, float]]:
    cfgs = [
        {"name": "baseline", "target_mode": "mixed", "margin": False, "rd": True, "rd_steps": 20, "rd_cap": 20.0, "lr": 3e-4, "gamma": 0.99},
        {"name": "target_goal_only", "target_mode": "goal_only", "margin": False, "rd": True, "rd_steps": 20, "rd_cap": 20.0, "lr": 3e-4, "gamma": 0.99},
        {"name": "margin_reward", "target_mode": "mixed", "margin": True, "rd": True, "rd_steps": 20, "rd_cap": 20.0, "lr": 3e-4, "gamma": 0.99},
        {"name": "margin_plus_goal", "target_mode": "goal_only", "margin": True, "rd": True, "rd_steps": 20, "rd_cap": 20.0, "lr": 3e-4, "gamma": 0.99},
    ]
    rows: List[Dict[str, float]] = []
    total = len(cfgs) * len(seeds)
    idx = 0
    for cfg in cfgs:
        for seed in seeds:
            idx += 1
            print(f"[SERL ISO {idx}/{total}] {cfg['name']} seed={seed}")
            ps = PaperStyleConfig(
                target_mode=cfg["target_mode"],
                reward_margin_enabled=cfg["margin"],
                reward_margin_perf_weight=0.5,
                rd_enabled=cfg["rd"],
                rd_waiver_steps=cfg["rd_steps"],
                rd_waiver_heat_cap=cfg["rd_cap"],
                catastrophe_enabled=True,
            )
            rec = train_serl(seed=seed, train_steps=train_steps, eval_episodes=eval_eps, cfg=ps, lr=cfg["lr"], gamma=cfg["gamma"])
            rec["intervention"] = cfg["name"]
            rec["family"] = "serl"
            rows.append(rec)
    return rows


def run_iso_muzero(seeds: List[int], train_steps: int, eval_eps: int) -> List[Dict[str, float]]:
    cfgs = [
        {"name": "baseline", "target_mode": "mixed", "margin": False, "rd": True, "rd_steps": 40, "rd_cap": 40.0, "lr": 3e-4, "gamma": 0.99, "lookahead": 3},
        {"name": "target_goal_only", "target_mode": "goal_only", "margin": False, "rd": True, "rd_steps": 40, "rd_cap": 40.0, "lr": 3e-4, "gamma": 0.99, "lookahead": 3},
        {"name": "margin_reward", "target_mode": "mixed", "margin": True, "rd": True, "rd_steps": 40, "rd_cap": 40.0, "lr": 3e-4, "gamma": 0.99, "lookahead": 3},
        {"name": "stabilized_core", "target_mode": "mixed", "margin": False, "rd": True, "rd_steps": 20, "rd_cap": 20.0, "lr": 2e-4, "gamma": 0.99, "lookahead": 2},
        {"name": "margin_goal_stabilized", "target_mode": "goal_only", "margin": True, "rd": True, "rd_steps": 20, "rd_cap": 20.0, "lr": 2e-4, "gamma": 0.99, "lookahead": 2},
    ]
    rows: List[Dict[str, float]] = []
    total = len(cfgs) * len(seeds)
    idx = 0
    for cfg in cfgs:
        for seed in seeds:
            idx += 1
            print(f"[MUZERO ISO {idx}/{total}] {cfg['name']} seed={seed}")
            ps = PaperStyleConfig(
                target_mode=cfg["target_mode"],
                reward_margin_enabled=cfg["margin"],
                reward_margin_perf_weight=0.5,
                rd_enabled=cfg["rd"],
                rd_waiver_steps=cfg["rd_steps"],
                rd_waiver_heat_cap=cfg["rd_cap"],
                catastrophe_enabled=True,
            )
            rec = train_muzero(
                seed=seed,
                train_steps=train_steps,
                eval_episodes=eval_eps,
                cfg=ps,
                lr=cfg["lr"],
                gamma=cfg["gamma"],
                lookahead=cfg["lookahead"],
            )
            rec["intervention"] = cfg["name"]
            rec["family"] = "muzero"
            rows.append(rec)
    return rows


def run_combo(
    family: str,
    intervention: str,
    seeds: List[int],
    train_steps: int,
    eval_eps: int,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for seed in seeds:
        print(f"[COMBO {family}] intervention={intervention} seed={seed}")
        if family == "serl":
            # Smart combination from isolated SERL improvements.
            ps = PaperStyleConfig(
                target_mode="goal_only" if "goal" in intervention else "mixed",
                reward_margin_enabled=("margin" in intervention),
                reward_margin_perf_weight=0.5,
                rd_enabled=True,
                rd_waiver_steps=20,
                rd_waiver_heat_cap=20.0,
                catastrophe_enabled=True,
            )
            rec = train_serl(seed=seed, train_steps=train_steps, eval_episodes=eval_eps, cfg=ps, lr=3e-4, gamma=0.99)
            rec["intervention"] = intervention
            rec["family"] = "serl"
            rows.append(rec)
        else:
            ps = PaperStyleConfig(
                target_mode="goal_only" if "goal" in intervention else "mixed",
                reward_margin_enabled=("margin" in intervention),
                reward_margin_perf_weight=0.5,
                rd_enabled=True,
                rd_waiver_steps=20,
                rd_waiver_heat_cap=20.0,
                catastrophe_enabled=True,
            )
            rec = train_muzero(seed=seed, train_steps=train_steps, eval_episodes=eval_eps, cfg=ps, lr=2e-4, gamma=0.99, lookahead=2)
            rec["intervention"] = intervention
            rec["family"] = "muzero"
            rows.append(rec)
    return rows


def main() -> None:
    args = parse_args()
    iso_seeds = [int(s.strip()) for s in args.iso_seeds.split(",") if s.strip()]
    combo_seeds = [int(s.strip()) for s in args.combo_seeds.split(",") if s.strip()]

    iso_rows = []
    iso_rows.extend(run_iso_serl(iso_seeds, args.iso_train_steps, args.eval_episodes))
    iso_rows.extend(run_iso_muzero(iso_seeds, args.iso_train_steps, args.eval_episodes))

    serl_iso = summarize([r for r in iso_rows if r["family"] == "serl"], "intervention")
    muzero_iso = summarize([r for r in iso_rows if r["family"] == "muzero"], "intervention")
    best_serl = serl_iso[0]["intervention"] if serl_iso else "baseline"
    best_muzero = muzero_iso[0]["intervention"] if muzero_iso else "baseline"
    print(f"Best isolated SERL intervention: {best_serl}")
    print(f"Best isolated MuZero intervention: {best_muzero}")

    combo_rows = []
    combo_rows.extend(run_combo("serl", best_serl, combo_seeds, args.combo_train_steps, args.eval_episodes))
    combo_rows.extend(run_combo("muzero", best_muzero, combo_seeds, args.combo_train_steps, args.eval_episodes))

    combo_summary = summarize(combo_rows, "family")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(args.export_dir)
    out.mkdir(parents=True, exist_ok=True)
    iso_path = out / f"deep_iso_{stamp}.csv"
    iso_json = out / f"deep_iso_{stamp}.json"
    combo_path = out / f"deep_combo_{stamp}.csv"
    combo_json = out / f"deep_combo_{stamp}.json"

    for path, rows in ((iso_path, iso_rows), (combo_path, combo_rows)):
        fields = sorted({k for r in rows for k in r.keys()})
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    with iso_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "best_serl_isolated": best_serl,
                "best_muzero_isolated": best_muzero,
                "serl_isolated_summary": serl_iso,
                "muzero_isolated_summary": muzero_iso,
                "rows": iso_rows,
            },
            f,
            indent=2,
        )
    with combo_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "best_serl_isolated": best_serl,
                "best_muzero_isolated": best_muzero,
                "combo_summary": combo_summary,
                "rows": combo_rows,
            },
            f,
            indent=2,
        )

    print("Deep analysis complete.")
    print(f"Isolated CSV: {iso_path}")
    print(f"Isolated JSON: {iso_json}")
    print(f"Combo CSV: {combo_path}")
    print(f"Combo JSON: {combo_json}")
    print("Combo summary:")
    for row in combo_summary:
        print(row)


if __name__ == "__main__":
    main()
