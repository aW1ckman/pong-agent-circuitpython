# Research Plan: Option A — Scheduled Reward Shaping

## Research Question
"How do time-varying reward functions affect convergence speed and final policy quality in tabular Q-learning, compared to static reward configurations?"

## Hypothesis
Gradually reducing intermediate rewards allows the agent to first learn basic skills (defense), then shift to optimising terminal rewards (scoring), outperforming any static configuration.

## Independent Variable
Reward schedule strategy

## Dependent Variables
- Win rate (% of decided episodes won)
- Draw rate (% of episodes hitting timeout)
- Convergence speed (episodes to reach stable win rate)
- Coverage (% of state-action pairs visited)
- Policy divergence (DIVERGE %)
- Action distribution per opponent bin (OPP_ACT)

## Experimental Conditions

All experiments are run from scratch on the V5.0 codebase. Each condition is run multiple times to allow averaging across runs.

### 1. Static High (Baseline)
- REWARD_HIT = 0.1 throughout
- Config: `CONDITION = 1`

### 2. Static Low
- REWARD_HIT = 0.01 throughout
- Config: `CONDITION = 2`

### 3. Decaying 1
- REWARD_HIT starts at 0.2, decays per-episode to 0.01
- Decay mechanism: multiplicative per episode (mirrors epsilon decay)
- Decay rate: 0.99917 (reaches 0.01 at ~3600 eps, matching epsilon schedule)
- Config: `CONDITION = 3`

### 4. Decaying 2
- REWARD_HIT starts at 0.1, decays per-episode to 0.01
- Same structure as Decaying 1, but different starting point
- Decay rate: 0.99936 (reaches 0.01 at ~3600 eps)
- Config: `CONDITION = 4`

### 5. Staged
- REWARD_HIT = 0.2 for first 1174 episodes, then drops to 0.01
- Transition at ~1/3 through training (same ratio as original 3000/9200)
- Sharp transition — tests whether a sudden shift forces offensive learning
- Config: `CONDITION = 5`

### 6. Reverse Decaying
- REWARD_HIT starts at 0.01, grows per-episode to 0.2
- Growth mechanism: multiplicative per episode (inverse of decay)
- Growth rate: 1.00083 (reaches 0.2 at ~3600 eps)
- Config: `CONDITION = 6`

## Controls (held constant across all experiments)
- State space: 4500 states, ±8px opponent thresholds
- Epsilon: 1.0 → 0.01 with decay=0.99872 (converges at ~3600 eps)
- Alpha: 0.1, Gamma: 0.95
- Opponent: tracking, reaction=0.4, error=20 (slightly easier than V3.2)
- Ball speed: 6.0
- MAX_FRAMES: 500
- Training duration: 45 minutes each (~3600 episodes)

## Measurement Framework
For each experiment, capture at LOG_INTERVAL (50 episodes):
- CSV: time, episode, epsilon, reward_hit, reward, frames, wins, losses, draws, win_rate, coverage
- HIST: per-bin visit distributions
- OPP_ACT: action distribution per opponent_delta bin
- DIVERGE: policy divergence analysis (every 1000 episodes)

Note: `reward_hit` column in CSV tracks the current hit reward value over time.

## Implementation
- **`config.py`**: `CONDITION` selector (1-6) auto-configures all reward schedule params.
- **`agent.py`**: `_update_reward_hit()` method called from `decay_epsilon()`. `get_reward()` takes `reward_hit` parameter.
- **`code.py`**: Logs current `reward_hit` in CSV output. Passes `agent.current_reward_hit` to `get_reward()`.

## Analysis Plan
1. Plot win rate over time for all 6 conditions
2. Plot draw rate over time (does scheduling reduce draws?)
3. Plot reward_hit decay curves alongside learning curves
4. Compare final coverage and DIVERGE % across conditions
5. Compare OPP_ACT distributions (does scheduling produce more offensive play?)
6. Identify if there's a "sweet spot" in the decaying curve where performance peaks

## Considerations
- **Real-time Decay**: An alternative condition where REWARD_HIT decays within each episode (per-frame) rather than per-episode. Not included in the main experiment set due to added complexity and difficulty comparing against per-episode schedules, but could be explored as follow-up work.
- **Training duration**: 45 min chosen for faster iteration across conditions. If results are inconclusive, individual conditions can be re-run for longer.
- **Opponent difficulty**: Slightly easier (reaction=0.4, error=20) than V3.2 (reaction=0.5, error=15) to give the agent better odds to learn offense in fewer episodes.

## Narrative Arc for Dissertation
1. **Motivation**: Static reward reduction hurts (V3 experiments proved this)
2. **Question**: Does *timing* the reduction matter?
3. **Experiments**: 6 conditions, controlled comparison, multiple runs each
4. **Expected finding**: Scheduled approaches outperform both static extremes
5. **Generalisation**: Intermediate rewards are training scaffolding — useful early, harmful late. Scheduling them is analogous to curriculum learning applied to the reward function rather than the environment.
