# Phase 9: Paper-Style Self-Competition + R&D Contract Sweep

Date: February 23, 2026

## Goal
Move closer to the MuZero + self-competition logic in arXiv:2202.06626 while testing your new manager-level R&D contract idea (temporary heat waiver).

## Implemented Components
1. `phase9/paper_style_selfcomp_benchmark.py`
   - Keyed self-competition baselines.
   - Lexicographic terminal reward:
     - constraint first (heat overshoot vs budget),
     - performance second (episode quality/return).
   - Heat as bitrate-equivalent analog:
     - per-step base heat,
     - action-switch heat penalty,
     - heat budget ratio by task key.
   - R&D contracts:
     - optional waiver window (`rd_waiver_steps`),
     - heat waiver cap (`rd_waiver_heat_cap`),
     - contract triggered when baseline quality for key is weak.
   - Supports SERL, PPO, SAC, MuZero under same wrapper.

2. `phase9/paper_style_sweep.py`
   - Multi-config sweep over SERL and MuZero with/without R&D contracts.

3. Runners:
   - `phase9/run_phase9_paper_style.ps1`
   - `phase9/run_phase9_paper_style_sweep.ps1`

## Sweep Run
Command executed:

```powershell
python .\phase9\paper_style_sweep.py --seeds 1,2 --train-steps 8000 --eval-episodes 20
```

Outputs:
1. `results/phase9_paper_style_sweep/paper_style_sweep_20260223_220424_details.csv`
2. `results/phase9_paper_style_sweep/paper_style_sweep_20260223_220424_summary.json`

## Config Families
SERL configs:
1. `serl_no_rd` (no contract)
2. `serl_rd_small` (R&D waiver: 20 steps / cap 20)
3. `serl_rd_medium` (R&D waiver: 40 steps / cap 40)
4. `serl_rd_medium_lr` (same waiver + higher LR)

MuZero configs:
1. `muzero_no_rd_l3`
2. `muzero_rd_small_l3`
3. `muzero_rd_medium_l3`
4. `muzero_rd_medium_l4`

## Main Findings
Top SERL config:
1. `serl_rd_small`
   - success rate mean: `0.05`
   - return mean: `335.75`

SERL baseline without R&D:
1. `serl_no_rd`
   - success rate mean: `0.025`
   - return mean: `308.925`

Interpretation:
1. Small R&D contracts improved SERL over no-contract baseline at this budget.
2. Larger waivers hurt SERL (`serl_rd_medium`, `serl_rd_medium_lr`), indicating too much unconstrained waiver can destabilize learning.

MuZero sweep:
1. Best was `muzero_rd_medium_l3` by return (`57.05`) but all MuZero configs had `0.0` success rate at this training budget.
2. Increasing lookahead to 4 (`muzero_rd_medium_l4`) degraded results strongly.

Interpretation:
1. MuZero implementation is currently undertrained relative to SERL in this setup.
2. It likely needs more training steps and/or better value/dynamics stabilization before contract effects can be judged.

## Practical Conclusion
1. The R&D contract mechanism is promising for SERL when conservative (`small waiver`).
2. Overly generous waivers are counterproductive.
3. For MuZero, current budget is too short; we need longer runs before fair winner selection.

## Recommended Next Runs
1. SERL focused:
   - keep `rd_small` and test `train_steps=25k, 50k`.
2. MuZero focused:
   - keep lookahead=3, tune LR + replay settings, increase to `50k+` steps.
3. Final comparison:
   - rerun best SERL vs best MuZero under identical seeds and episode counts.

## 50k Targeted Sweep (Completed)
Command:

```powershell
python .\phase9\paper_style_sweep.py --profile top --seeds 1,2 --train-steps 50000 --eval-episodes 30
```

Outputs:
1. `results/phase9_paper_style_sweep/paper_style_sweep_20260223_225231_details.csv`
2. `results/phase9_paper_style_sweep/paper_style_sweep_20260223_225231_summary.json`

Top configs at 50k:
1. `serl_rd_small`
   - success rate mean: `0.50`
   - return mean: `454.72`
2. `muzero_rd_medium_l3`
   - success rate mean: `0.50`
   - return mean: `314.53`
3. `serl_no_rd`
   - success rate mean: `0.283`
   - return mean: `380.43`
4. `muzero_no_rd_l3`
   - success rate mean: `0.167`
   - return mean: `235.78`

Interpretation:
1. R&D contracts improved both SERL and MuZero at 50k.
2. SERL remained stronger than MuZero on return at equal success rate.

## Longer Runs After 50k (Completed)
We ran longer single-family training on the best two settings:

1. SERL best candidate (`rd_small`), 80k:
   - Command:
     - `python .\phase9\paper_style_selfcomp_benchmark.py --algorithms serl --seeds 1,2 --train-steps 80000 --eval-episodes 30 --rd-enabled --rd-waiver-steps 20 --rd-waiver-heat-cap 20 --serl-lr 0.0003 --serl-gamma 0.99`
   - Output:
     - `results/phase9_paper_style/paper_style_20260223_230156_summary.json`
   - Aggregate:
     - success rate mean: `0.50`
     - return mean: `331.37`

2. MuZero best candidate (`rd_medium_l3`), 80k:
   - Command:
     - `python .\phase9\paper_style_selfcomp_benchmark.py --algorithms muzero --seeds 1,2 --train-steps 80000 --eval-episodes 30 --rd-enabled --rd-waiver-steps 40 --rd-waiver-heat-cap 40 --muzero-lr 0.0003 --muzero-gamma 0.99 --muzero-lookahead 3`
   - Output:
     - `results/phase9_paper_style/paper_style_20260223_231927_summary.json`
   - Aggregate:
     - success rate mean: `0.00`
     - return mean: `268.83`

Interpretation:
1. In these long runs, SERL stayed viable while MuZero was unstable/regressed in success.
2. Current best practical setting remains `serl_rd_small` around the 50k regime.

## Expanded Full-Grid Sweeps (Normal + Catastrophe)

### A) Normal scenario full grid
Command:

```powershell
python .\phase9\paper_style_sweep.py --profile full --scenario normal --seeds 1,2 --train-steps 12000 --eval-episodes 20
```

Outputs:
1. `results/phase9_paper_style_sweep/paper_style_sweep_20260224_045801_details.csv`
2. `results/phase9_paper_style_sweep/paper_style_sweep_20260224_045801_summary.json`

Top outcomes:
1. `serl_rd_medium`:
   - success `0.05`
   - return `296.55`
2. `serl_no_rd`:
   - success `0.025`
   - return `253.88`
3. best MuZero config in this sweep:
   - `muzero_rd_small_l2`
   - success `0.0`
   - return `220.50`

Takeaway:
1. In this shorter normal-grid run, SERL variants dominate.
2. MuZero needs either larger budget or different stabilization to recover success.

### B) Catastrophe scenario full grid
Command:

```powershell
python .\phase9\paper_style_sweep.py --profile full --scenario catastrophe --seeds 1,2 --train-steps 12000 --eval-episodes 20
```

Outputs:
1. `results/phase9_paper_style_sweep/paper_style_sweep_20260224_053154_details.csv`
2. `results/phase9_paper_style_sweep/paper_style_sweep_20260224_053154_summary.json`

Top outcomes:
1. `muzero_rd_medium_l4`:
   - success `0.50`
   - return `254.70`
2. best SERL config under catastrophe:
   - `serl_rd_medium`
   - success `0.05`
   - return `293.45`

Catastrophe takeaway:
1. MuZero with stronger planner depth + medium waiver can recover robustness under shock (success-wise).
2. SERL keeps higher average return in several configs but lower strict success in this short catastrophe regime.

## Latest Practical Recommendation
1. If target is normal-environment reliability:
   - prioritize SERL line (`serl_rd_small` or `serl_rd_medium` depending budget).
2. If target is catastrophe success:
   - include MuZero candidate `muzero_rd_medium_l4` in final A/B.
3. Final selection run should use:
   - `50k+` steps,
   - `5+` seeds,
   - both normal and catastrophe modes,
   - report both success and return to avoid single-metric bias.

## Deep Isolated-Then-Combined Intervention Study (Completed)

Goal:
1. Test all candidate fixes in isolation first.
2. Select the best isolated fix per algorithm family.
3. Run a smart combined validation with larger seed coverage.

Command:

```powershell
python .\phase9\deep_analysis_interventions.py --iso-seeds 1,2,3 --combo-seeds 1,2,3,4,5,6,7,8,9,10 --iso-train-steps 12000 --combo-train-steps 30000 --eval-episodes 30
```

Outputs:
1. `results/phase9_deep_analysis/deep_iso_20260224_072953.csv`
2. `results/phase9_deep_analysis/deep_iso_20260224_072953.json`
3. `results/phase9_deep_analysis/deep_combo_20260224_072953.csv`
4. `results/phase9_deep_analysis/deep_combo_20260224_072953.json`

Isolated winners:
1. SERL: `margin_plus_goal`
   - plain success mean: `0.00`
   - catastrophe success mean: `0.00`
   - plain return mean: `231.83`
   - catastrophe return mean: `214.74`
2. MuZero: `margin_reward`
   - plain success mean: `0.333`
   - catastrophe success mean: `0.256`
   - plain return mean: `234.92`
   - catastrophe return mean: `216.74`

Smart-combined validation (10 seeds):
1. MuZero (`margin_reward`):
   - plain success mean: `0.297`
   - catastrophe success mean: `0.270`
   - plain return mean: `240.52`
   - catastrophe return mean: `237.94`
2. SERL (`margin_plus_goal`):
   - plain success mean: `0.187`
   - catastrophe success mean: `0.147`
   - plain return mean: `245.64`
   - catastrophe return mean: `235.90`

Interpretation:
1. The isolated intervention pipeline confirms that reward-margin shaping is a strong stabilizer for MuZero in this benchmark.
2. SERL gains higher average return but remains less consistent on strict success under the selected combined policy.
3. There is still high seed sensitivity in both families, so final model choice should continue to use multi-seed reporting, not single-run wins.

## SERL Reliability Recovery (Split-Track, Completed)

Context:
1. After strict track separation (`SERL=thermo`, `MuZero=paper`), SERL initially collapsed even on plain/thermo runs.
2. Root issue was training instability, not environment impossibility (PPO remained strong and MuZero reached moderate reliability).

Stabilization changes applied to SERL trainer:
1. Observation normalization (`tanh(obs / scale)` for all 6 features).
2. Hard target network update option (best result at interval `2000` steps).
3. Delayed and sparse updates (`learning_starts=1000`, `train_freq=4`).
4. Smaller network default (`hidden=64`).
5. Thermodynamic curriculum knobs (`start_ratio -> end_ratio`).
6. Best-checkpoint selection during training:
   - periodic validation (`model_select_interval`, `model_select_episodes`),
   - restore best policy at end to prevent late-run collapse.

Plain-track gate result (SERL core viability):
1. Run:
   - `results/phase9_paper_style/paper_style_20260224_141449_summary.json`
2. Config:
   - `track=plain`, `train_steps=80000`, `seeds=1..5`
   - `hidden=64`, `lr=3e-4`, `hard_target_interval=2000`, `eps_decay=80000`
3. Outcome:
   - plain success mean: `0.60`
   - plain return mean: `348.55`

Thermo constrained result (reliable SERL configuration):
1. Normal regime run:
   - `results/phase9_paper_style/paper_style_20260224_155500_summary.json`
   - `track=thermo`, `train_steps=120000`, `seeds=1..5`
   - `terminal_bonus_scale=0.2`, `reward_margin_enabled=true`
   - `rd_enabled=true`, `rd_waiver_steps=20`, `rd_waiver_heat_cap=20`
   - `heat_budget_ratio=0.95`, `base_heat=0.8`, `switch_heat=0.18`
   - `serl_curriculum: 1.30 -> 0.95 over 70000 steps`
   - `model_select_interval=4000`, `model_select_episodes=8`
2. Outcome:
   - plain success mean: `0.973`
   - plain return mean: `498.22`
   - catastrophe eval (same trained models): success mean `0.593`, return `410.25`

Thermo constrained with catastrophe-enabled training:
1. Run:
   - `results/phase9_paper_style/paper_style_20260224_160504_summary.json`
2. Outcome:
   - plain success mean: `0.96`
   - plain return mean: `488.73`
   - catastrophe success mean: `0.127`
   - catastrophe return mean: `223.68`

Current interpretation:
1. SERL is now functional and highly reliable on the constrained thermo track in normal conditions.
2. The remaining gap is catastrophe robustness consistency across seeds.
3. Next comparison phase against PPO/SAC/MuZero should use the recovered SERL base config above as the locked SERL candidate.

## Cross-Algorithm Comparison After SERL Recovery (Completed)

Goal:
1. Run SERL (thermo), MuZero (paper), PPO (paper), SAC (paper) under the same benchmark harness.
2. Use the locked SERL recovery configuration.

### Normal-training comparison
Run:
1. `results/phase9_paper_style/paper_style_20260224_205751_summary.json`
2. `results/phase9_paper_style/paper_style_20260224_205751_details.csv`

Aggregate (plain eval):
1. `ppo_paper`: success `1.000`, return `500.00`
2. `serl_thermo`: success `0.567`, return `454.02`
3. `sac_paper`: success `0.017`, return `294.69`
4. `muzero_paper`: success `0.000`, return `76.65`

Catastrophe eval from same trained models:
1. `ppo_paper`: success `0.950`, return `494.85`
2. `serl_thermo`: success `0.217`, return `383.28`
3. `sac_paper`: success `0.000`, return `280.31`
4. `muzero_paper`: success `0.000`, return `78.89`

### Catastrophe-enabled training comparison
Run:
1. `results/phase9_paper_style/paper_style_20260224_214936_summary.json`
2. `results/phase9_paper_style/paper_style_20260224_214936_details.csv`

Aggregate (plain eval):
1. `ppo_paper`: success `1.000`, return `500.00`
2. `serl_thermo`: success `0.567`, return `454.02`
3. `muzero_paper`: success `0.300`, return `237.45`
4. `sac_paper`: success `0.017`, return `247.95`

Catastrophe eval from catastrophe-trained models:
1. `ppo_paper`: success `0.983`, return `495.37`
2. `serl_thermo`: success `0.300`, return `411.39`
3. `muzero_paper`: success `0.017`, return `147.34`
4. `sac_paper`: success `0.000`, return `247.75`

Comparison takeaway:
1. SERL is now clearly functional and competitive on return in this environment, but still below PPO on strict reliability.
2. MuZero remains sensitive at this budget: catastrophe-enabled training improved its plain success but did not improve catastrophe success.
3. PPO remains the strongest control baseline for this CartPole-derived benchmark.
