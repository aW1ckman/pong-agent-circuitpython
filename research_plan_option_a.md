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

All experiments are run from scratch on the V3.2 codebase. Each condition is run multiple times to allow averaging across runs.

### 1. Static High (Baseline)
- REWARD_HIT = 0.1 throughout
- Config: `REWARD_SCHEDULE = "static"`

### 2. Static Low
- REWARD_HIT = 0.01 throughout
- Config: `REWARD_SCHEDULE = "static"`, `REWARD_HIT = 0.01`

### 3. Decaying 1
- REWARD_HIT starts at 0.2, decays per-episode to 0.01
- Decay mechanism: multiplicative per episode (mirrors epsilon decay)
- Decay rate: 0.99967 (reaches 0.01 at ~9200 eps, matching epsilon schedule)
- Config: `REWARD_SCHEDULE = "decay"`, `REWARD_HIT = 0.2`, `REWARD_HIT_MIN = 0.01`, `REWARD_HIT_DECAY = 0.99967`

### 4. Decaying 2
- REWARD_HIT starts at 0.1, decays per-episode to 0.01
- Same structure as Decaying 1, but different starting point
- Decay rate: 0.99975 (reaches 0.01 at ~9200 eps)
- Config: `REWARD_SCHEDULE = "decay"`, `REWARD_HIT = 0.1`, `REWARD_HIT_MIN = 0.01`, `REWARD_HIT_DECAY = 0.99975`

### 5. Staged
- REWARD_HIT = 0.2 for first 3000 episodes, then drops to 0.01
- Sharp transition — tests whether a sudden shift forces offensive learning
- Config: `REWARD_SCHEDULE = "staged"`, `REWARD_HIT = 0.2`, `REWARD_HIT_MIN = 0.01`, `REWARD_HIT_TRANSITION_EP = 3000`

### 6. Reverse Decaying
- REWARD_HIT starts at 0.01, grows per-episode to 0.2
- Growth mechanism: multiplicative per episode (inverse of decay)
- Growth rate: 1.00033 (reaches 0.2 at ~9200 eps)
- Config: `REWARD_SCHEDULE = "reverse"`, `REWARD_HIT = 0.01`, `REWARD_HIT_MAX = 0.2`, `REWARD_HIT_DECAY = 1.00033`

## Controls (held constant across all experiments)
- State space: V3.2 (4500 states, ±8px opponent thresholds)
- Epsilon: 1.0 → 0.01 with decay=0.9995
- Alpha: 0.1, Gamma: 0.95
- Opponent: tracking, reaction=0.5, error=15
- Ball speed: 6.0
- MAX_FRAMES: 500
- Training duration: 120 minutes each (~9600+ episodes)

## Measurement Framework
For each experiment, capture at LOG_INTERVAL (50 episodes):
- CSV: time, episode, epsilon, reward_hit, reward, frames, wins, losses, draws, win_rate, coverage
- HIST: per-bin visit distributions
- OPP_ACT: action distribution per opponent_delta bin
- DIVERGE: policy divergence analysis (every 1000 episodes)

Note: `reward_hit` column added to CSV to track the current hit reward value over time.

## Implementation
- **`config.py`**: Add `REWARD_SCHEDULE`, `REWARD_HIT_MIN`, `REWARD_HIT_MAX`, `REWARD_HIT_DECAY`, `REWARD_HIT_TRANSITION_EP`
- **`agent.py`**: Add `decay_reward_hit()` method called from `decay_epsilon()`. Modify `get_reward()` to use `current_reward_hit` instead of static config.
- **`code.py`**: Log current `REWARD_HIT` in CSV output. Pass `reward_hit` to `get_reward()`.

## Analysis Plan
1. Plot win rate over time for all 6 conditions
2. Plot draw rate over time (does scheduling reduce draws?)
3. Plot reward_hit decay curves alongside learning curves
4. Compare final coverage and DIVERGE % across conditions
5. Compare OPP_ACT distributions (does scheduling produce more offensive play?)
6. Identify if there's a "sweet spot" in the decaying curve where performance peaks

## Considerations
- **Real-time Decay**: An alternative condition where REWARD_HIT decays within each episode (per-frame) rather than per-episode. Not included in the main experiment set due to added complexity and difficulty comparing against per-episode schedules, but could be explored as follow-up work.
- Could increase training duration or adjust epsilon decay rate to ensure all experiments consistently reach 9000+ episodes.

## Narrative Arc for Dissertation
1. **Motivation**: Static reward reduction hurts (V3 experiments proved this)
2. **Question**: Does *timing* the reduction matter?
3. **Experiments**: 6 conditions, controlled comparison, multiple runs each
4. **Expected finding**: Scheduled approaches outperform both static extremes
5. **Generalisation**: Intermediate rewards are training scaffolding — useful early, harmful late. Scheduling them is analogous to curriculum learning applied to the reward function rather than the environment.
