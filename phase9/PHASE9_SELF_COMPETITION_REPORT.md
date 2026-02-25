# Phase 9: Self-Competition Cross-Algorithm Benchmark

Date: February 23, 2026

## Objective
Build a clean benchmark where our algorithm (SERL), PPO, SAC, and MuZero all train under the same self-competition reward logic and compare training + evaluation performance.

## Dedicated Phase 9 Artifacts
1. Benchmark code:
   - `phase9/self_competition_mountaincar.py`
2. Runner script:
   - `phase9/run_phase9_self_competition.ps1`
3. Results:
   - `results/phase9_self_competition/phase9_self_comp_20260223_181110_details.csv`
   - `results/phase9_self_competition/phase9_self_comp_20260223_181110_summary.json`

## Environment Choice
We validated classic Gymnasium control tasks and selected `CartPole-v1` for the main comparison because it is:
1. available locally,
2. stable for all four implementations in one script,
3. fast enough for repeated self-competition experiments.

`MountainCar-v0` was tested first but remained too hard under the short initial budget for all methods.

## Shared Self-Competition Logic
Each algorithm was trained with episodic self-competition reward shaping:
1. Maintain EMA baselines of:
   - success,
   - energy,
   - steps.
2. At episode end:
   - compare current episode to EMA baseline,
   - give a constraint win/loss bonus,
   - give a performance win/loss bonus.
3. Update EMA baseline and continue training.

This mirrors the paper-style idea of competing against historical performance instead of only optimizing immediate reward.

## Algorithms Compared
1. `serl`:
   - custom value-based agent with energy-aware action objective and auxiliary energy prediction.
2. `ppo`:
   - Stable-Baselines3 PPO, trained in the same self-competition wrapper.
3. `sac`:
   - custom discrete SAC implementation with entropy regularization.
4. `muzero_true`:
   - in-script true MuZero-style model (representation + dynamics + policy/value heads + planning).

## Run Configuration
Command used:

```powershell
python .\phase9\self_competition_mountaincar.py --env-id CartPole-v1 --seeds 1,2 --train-steps 15000 --eval-episodes 20
```

Key settings:
1. seeds: `1,2`
2. train steps per algorithm/seed: `15000`
3. eval episodes: `20`
4. self-competition:
   - `ema_beta=0.90`
   - `constraint_bonus=3.0`
   - `performance_bonus=1.0`

## Results (Aggregate)
From `phase9_self_comp_20260223_181110_summary.json`:

1. PPO
   - success rate: `0.975`
   - mean steps: `499.0`
   - mean return: `499.0`
2. SERL
   - success rate: `0.025`
   - mean steps: `293.45`
   - mean return: `293.45`
3. SAC (custom discrete)
   - success rate: `0.0`
   - mean steps: `216.3`
   - mean return: `216.3`
4. MuZero (true in-script)
   - success rate: `0.0`
   - mean steps: `20.0`
   - mean return: `20.0`

## Interpretation
1. Under this budget, PPO is clearly strongest and nearly solves CartPole.
2. SERL shows partial learning but is far behind PPO in success reliability.
3. Current SAC and MuZero implementations are underperforming in this setup and need calibration/tuning.
4. The benchmark now provides exactly what we needed: one shared self-competition training regime with directly comparable outcomes.

## Next Tuning Plan
1. Increase training budget:
   - `train_steps` from `15000` to `50000+`.
2. Tune self-competition bonus schedule:
   - reduce penalty asymmetry for fragile learners (SAC/MuZero).
3. MuZero:
   - increase planning depth and replay diversity,
   - improve target construction for value/policy consistency.
4. SERL:
   - tune energy coefficient and epsilon schedule,
   - optionally add target networks for auxiliary head stabilization.
