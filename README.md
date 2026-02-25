# SERL Thermodynamic RL

## Overview
This repository presents **Sustainable Evolutionary Reinforcement Learning (SERL)** as a constrained reinforcement learning framework and compares it against MuZero-style planning and standard policy/value baselines.

The central objective is:
1. maximize task performance,
2. while respecting explicit long-horizon constraints (thermodynamic budget analogs),
3. and evaluate robustness under perturbed conditions.

## SERL Architecture (Manager-Agent View)
SERL is structured as cooperating **Agent** and **Manager** layers.

### 1. Agent Layer
1. Each Agent uses a value network (Q-function) to map state to action values.
2. Action selection is epsilon-greedy during training and greedy during evaluation.
3. Agent learning is off-policy TD learning from replayed transitions.

### 2. Manager Layer
1. The Manager enforces long-horizon constraints through budget accounting.
2. In thermodynamic mode, Manager tracks:
   1. `raw_heat`,
   2. `waived_heat`,
   3. `effective_heat = raw_heat - waived_heat`,
   4. `overshoot = max(0, effective_heat - heat_budget)`.
3. In switch-budget mode, Manager tracks action-switch overshoot against a non-thermodynamic budget.
4. Manager maintains EMA baselines for constraint quality and task quality.

### 3. Replay and Target Stabilization
1. Replay buffer stores `(state, action, reward, next_state, done)`.
2. Updates start after warmup (`learning_starts`) and run at `train_freq`.
3. Target network stabilizes bootstrapping:
   1. hard periodic copy, or
   2. soft update.

### 4. R&D Contract Channel
1. Manager can issue bounded waiver contracts.
2. Waivers temporarily reduce effective constraint pressure.
3. Contract controls:
   1. waiver steps,
   2. waiver cap,
   3. activation threshold.

### 5. Curriculum and Checkpoint Selection
1. Manager budget starts relaxed and is annealed to final target.
2. Periodic validation checkpoints are scored.
3. Best checkpoint is restored to prevent late-stage collapse.

### 6. Evaluation Layer
1. Evaluate nominal condition and perturbed condition.
2. Report success, return, horizon, and robustness.

## How Manager and Agents Cooperate
1. Agent proposes an action from current policy.
2. Environment executes action and returns task reward.
3. Manager computes constraint usage and overshoot for that trajectory.
4. Agent receives the resulting training signal (task reward plus configured constrained shaping when enabled).
5. Replay/target system updates Agent policy.
6. Manager updates baselines and budget schedule.
7. Best-performing policy checkpoint is preserved.

## How Each Part Is Trained
1. Agent network:
   1. trained with TD targets from replay batches,
   2. loss: smooth L1 (Huber) on Q targets.
2. Target network:
   1. no direct gradient updates,
   2. synchronized from Agent network by hard/soft rule.
3. Manager:
   1. deterministic rule-based controller in this release,
   2. updates baselines, budgets, and contract state from episode outcomes.
4. R&D contracts:
   1. rule-triggered by Manager,
   2. indirectly shape Agent learning via effective budget usage.

## Evolutionary Stage and Inheritance
SERL is designed as an evolutionary algorithm family with parent-child transfer.

### Current Implementation Status
The benchmark release focuses on stable single-agent Manager-Agent constrained training with validated thermodynamic budgets.

### Under Investigation: Population-Based and Evolutionary Extensions
Current research is extending SERL to population-based training with multiple cooperative agents:
1. **Population Structure**: Multiple parallel agents with role differentiation (normal vs R&D exploration agents)
2. **Evolutionary Mechanisms**:
   - Generation-based population replacement
   - Elite-based parent selection using multi-objective fitness
   - Parent-child parameter inheritance with controlled mutation
   - Ancestor knowledge transfer via epigenetic-style replay buffers
3. **Multi-Agent Cooperation**: Inter-agent knowledge sharing and coordinated exploration

Preliminary results from this line of work show population training is functional, with mutation rate tuning affecting agent reliability.

## Algorithm in Plain Terms
SERL in this repository is implemented as a constrained RL system with four core mechanisms:
1. Task optimization through temporal-difference learning.
2. Constraint accounting (budgeted cumulative "heat" analog).
3. Controlled exploration via optional R&D waivers.
4. Stability controls (curriculum, target-network control, checkpoint selection).

## Experimental Environment
The main benchmark environment is:
1. `Acrobot-v1`

This environment is used because it requires nontrivial long-horizon control and is suitable for comparing planning-oriented and value-based constrained methods.

## Training Tracks (Method Definitions)
The code uses explicit tracks so objective definitions are not mixed:
1. `thermo` track:
   1. thermodynamic-budget self-competition objective.
   2. primary method used to train SERL.
2. `paper` track:
   1. switch-budget self-competition objective (non-thermodynamic constraint).
   2. primary method used to train MuZero/PPO/SAC comparators.
3. `plain` track:
   1. control condition with task reward only.

Code label note:
1. `paper` is the code label for the switch-budget comparator method (not a separate publication-specific dependency).

## Algorithm-to-Method Mapping
Default benchmark mapping in this repository:
1. SERL trains on `thermo` track.
2. MuZero trains on `paper` track.
3. PPO and SAC train on `paper` track unless flags override this.
4. This keeps SERL thermodynamic logic and comparator switch-budget logic separated.

## Method Differences (Plain Language)
1. `plain` (reward-only):
   1. Structure: Agent-only task learning.
   2. Operation: maximize task reward with no explicit budget constraint.
2. `paper` (switch-budget):
   1. Structure: Agent + Manager with a behavior-switch budget.
   2. Operation: solve task while limiting action-switch overuse (constraint overshoot).
3. `thermo` (thermodynamic-budget):
   1. Structure: Agent + Manager + heat accounting + optional R&D waivers.
   2. Operation: solve task while keeping cumulative effective heat under budget.

## Current Performance Status
Based on the validated benchmark runs:
1. SERL with thermodynamic budget tracking (`thermo` track) is the best overall SERL mode for reliability and robustness.
2. SERL with plain reward-only training is useful as a baseline but less consistent.
3. SERL with switch-budget constraints (`paper` track) can work but has been tested less as a primary mode.

**Ongoing Research**: Population-based multi-agent training with evolutionary selection mechanisms is currently under investigation to further improve robustness and explore inter-agent knowledge transfer.

## Step-by-Step Method
### 1. State and Action Processing
1. Collect environment observations.
2. Normalize observations for stable optimization.
3. Select action using policy/value logic (algorithm-dependent).

### 2. Constraint Construction
1. Define per-episode budget.
2. Track cumulative constraint usage (heat analog or usage analog).
3. Compute overshoot:
   1. `overshoot = max(0, usage - budget)`.

### 3. Learning Update
1. Store transitions in replay buffer.
2. Sample mini-batches after warmup.
3. Compute TD targets with target network stabilization.
4. Apply gradient updates and clipping.

### 4. Stability and Curriculum
1. Use delayed training start and update frequency control.
2. Use hard or soft target updates.
3. Use budget curriculum: relaxed constraints early, tighter constraints later.
4. Periodically evaluate and keep best checkpoint.

### 5. Evaluation
1. Evaluate on nominal condition.
2. Evaluate on perturbed condition (catastrophe/noise setting).
3. Report success rate, return, and horizon statistics.

## Repository Contents
### Core Training and Benchmarking
1. `phase9/paper_style_selfcomp_benchmark.py`
    - Primary split-track benchmark runner with self-competition logic
    - Supports SERL, MuZero, PPO, and SAC under consistent constraint wrappers
2. `phase9/paper_style_sweep.py`
    - Parameter sweeps for SERL and comparator methods
3. `phase9/serl_plain_gate_sweep.py`
    - SERL core reliability gate experiments
4. `phase9/serl_reliability_tune.py`
    - Focused SERL stability tuning
5. `phase9/acrobot_split_benchmark.py`
    - Acrobot-focused SERL vs MuZero/PPO/SAC comparison
6. `phase9/taxi_split_benchmark.py`
    - Additional constrained benchmark variant (Taxi domain)

### Multi-Agent and Evolutionary Extensions (Under Investigation)
7. `phase10/population_serl.py`
    - Population SERL trainer with normal + R&D agents
    - Evolutionary mechanisms: death/birth cycles, parent selection, mutation
    - Ancestor memory transfer for intergenerational knowledge retention
8. `phase10/population_sweep.py`
    - Parameter sweeps for population-based training

### Reports and Analysis
9. Detailed run logs and interpretation documents

## Dependencies
1. Python 3.10+
2. `gymnasium`
3. `torch`
4. `stable-baselines3` (for PPO baseline runs)

Install:
```powershell
pip install gymnasium torch stable-baselines3
```

## Reproducible Commands
### SERL reliability run (thermo track)
```powershell
python .\phase9\paper_style_selfcomp_benchmark.py --algorithms serl --seeds 1,2,3,4,5 --train-steps 120000 --eval-episodes 30 --serl-track thermo --target-mode goal_only --terminal-bonus-scale 0.2 --reward-margin-enabled --rd-enabled --rd-waiver-steps 20 --rd-waiver-heat-cap 20 --heat-budget-ratio 0.95 --base-heat-per-step 0.8 --action-switch-heat 0.18 --serl-hidden 64 --serl-hard-target-interval 2000 --serl-learning-starts 1000 --serl-train-freq 4 --serl-model-select-interval 4000 --serl-model-select-episodes 8 --serl-thermo-curriculum-steps 70000 --serl-thermo-curriculum-start-ratio 1.30 --serl-thermo-curriculum-end-ratio 0.95
```

### Acrobot comparison (SERL vs MuZero)
```powershell
python .\phase9\acrobot_split_benchmark.py --algorithms serl,muzero --seeds 1 --train-steps 100000 --eval-episodes 20 --serl-track thermo --muzero-track paper --terminal-bonus-scale 0 --no-reward-margin-enabled --heat-budget-ratio 0.9 --constraint-budget-ratio 0.45 --rd-enabled --rd-waiver-steps 20 --rd-waiver-heat-cap 20 --muzero-lookahead 2
```

## Scientific Context
This repository is grounded in established RL and constrained RL literature:
1. Sutton, R. S., and Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.), 2018.
2. Mnih, V., et al. "Human-level control through deep reinforcement learning." *Nature* 518, 2015.
3. Van Hasselt, H., Guez, A., and Silver, D. "Deep Reinforcement Learning with Double Q-learning." AAAI, 2016.
4. Schulman, J., et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
5. Haarnoja, T., et al. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor." ICML, 2018.
6. Schrittwieser, J., et al. "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model." *Nature* 588, 2020.
7. Achiam, J., et al. "Constrained Policy Optimization." ICML, 2017.
8. Tessler, C., Mankowitz, D., and Mannor, S. "Reward Constrained Policy Optimization." ICLR, 2019.
9. Chow, Y., et al. "A Lyapunov-based Approach to Safe Reinforcement Learning." NeurIPS, 2018.
10. Landauer, R. "Irreversibility and Heat Generation in the Computing Process." *IBM Journal of Research and Development*, 1961.

