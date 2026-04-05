# Dissertation Project Export: Q-Learning Pong on Embedded Hardware

## Project Overview

This is an undergraduate dissertation project implementing tabular Q-learning for Pong on an **Adafruit CLUE nRF52840** microcontroller (ARM Cortex-M4F, 256KB RAM, ~89KB user heap, 4KB NVM). The agent learns to play Pong from scratch using reinforcement learning, constrained by embedded hardware limitations. The codebase is written in **CircuitPython 10.0.3**.

The research question: **"How do time-varying reward functions affect convergence speed and final policy quality in tabular Q-learning, compared to static reward configurations?"**

---

## Hardware & Platform Constraints

- **MCU**: nRF52840 (ARM Cortex-M4F @ 64MHz)
- **RAM**: 256KB total, ~89KB user heap after CircuitPython overhead
- **Storage**: 2MB flash (filesystem), 4KB NVM (always-writable)
- **Display**: 240x240 ST7789 TFT
- **Language**: CircuitPython (single-threaded, no JIT, no threading)
- **Libraries**: `ulab` (NumPy-like hardware-accelerated arrays), `vectorio` (compute-on-demand display shapes)
- **Input**: Two buttons (A: toggle fast training mode, B: force save)
- **Data capture**: Serial output over USB, captured by PC-side `tools/capture_log.py`

---

## Version History

```
5bcc706 Pong Q-learning agent v1              — Initial implementation
20f21a5 V2 initial changes                    — Logging overhaul
ee3c4c3 Solve logging and metadata issues     — NVM persistence fixes
769bce8 V2.1 change way logging is done       — Consistent CSV format
187127f v2.1 fix capture_log issues            — Serial capture tool fixes
2e5e938 Finish epsilon decrease experiment     — Epsilon decay comparison (0.998 vs 0.9995)
3e78f35 V3.0 add opponent delta               — 6th state dimension (opponent position)
973c565 V3.01 add histogram data              — Per-bin visit distribution tracking
7359764 Training data                         — Experiment logs
729bb70 v3.3 more Q-table data for analysis   — Q-table analysis tooling
3d4d557 Dates
6827c21 Delete testing logs
fd3f98c Formulate research question           — Reward scheduling system, condition selector
c81a7d9 Change decay rate for faster training — Recalibrate for 45-min runs
```

### Key Milestones

- **V1**: Basic Q-learning Pong. Agent learns to track the ball. ~5% win rate.
- **V2**: Proper logging, NVM metadata persistence, CSV output format, epsilon decay experiments. Found 0.9995 decay superior to 0.998.
- **V3.0**: Added opponent_delta as 6th state dimension (3000→4500 states). Win rate improved 9.1%→10.5%.
- **V3.2**: Tightened opponent_delta thresholds from ±20px to ±8px. Better bin distribution (37%|25%|37% vs 2.5%|95%|2.5%). Coverage improved 35%→42%.
- **V5.0**: Implemented scheduled reward shaping experiment framework. 7 experimental conditions with preset selector. Recalibrated for 45-min training runs. Made opponent slightly easier (reaction 0.5→0.4, error 15→20px).

---

## Architecture

### File Structure
```
dissertation-pong/
├── boot.py              # CircuitPython boot config (filesystem write control)
├── config.py            # Central config with CONDITION selector (1-7)
├── state.py             # State discretization (6 vars → 4500 states)
├── game.py              # Pong physics engine (Ball, Paddle, PongGame)
├── agent.py             # Q-learning agent + reward scheduling + divergence analysis
├── persistence.py       # Q-table save/load + NVM metadata (28 bytes)
├── code.py              # Main entry point (display, training loop, logging)
├── profile_test.py      # Performance profiling tool
├── analyze_qtable.py    # Standalone Q-table policy analysis
├── research_plan_option_a.md  # Formal research plan
├── tools/
│   └── capture_log.py   # PC-side serial log capture with auto-reconnect
└── logs/                # ~48 experiment log files
```

### Q-Learning Implementation

**State Space** (4500 discrete states):
- Ball X position: 5 bins (grid across 240px width)
- Ball Y position: 10 bins (grid across 240px height)
- Ball X velocity: 2 bins (left / right)
- Ball Y velocity: 3 bins (up / neutral / down)
- Paddle-ball delta: 5 bins (relative vertical position, thresholds at ±10px, ±40px)
- Opponent-ball delta: 3 bins (above / aligned / below, ±8px threshold)

**Actions**: 3 (UP, STAY, DOWN)

**Q-table**: 4500 × 3 = 13,500 entries, float32, ~54KB in memory via ulab numpy array.

**Update Rule**: Standard Q-learning
```
Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) − Q(s,a)]
```

**Hyperparameters** (held constant across experiments):
- α (learning rate) = 0.1
- γ (discount factor) = 0.95
- ε (exploration): 1.0 → 0.01, decay = 0.99872 per episode (converges at ~3600 eps)

**Reward Structure**:
- Player scores: +1.0
- Opponent scores: -1.0
- Player paddle hits ball: variable (the independent variable in our experiment)
- Episode timeout (500 frames): 0.0

### Reward Scheduling System

The `CONDITION` variable in config.py (1-7) auto-configures the entire reward schedule. The agent's `_update_reward_hit()` method applies the schedule each episode:

- **Static**: `current_reward_hit` stays constant
- **Decay**: `current_reward_hit = max(min, current * decay_factor)` per episode
- **Staged**: `current_reward_hit` drops to min at a specific episode threshold
- **Reverse**: `current_reward_hit = min(max, current * growth_factor)` per episode

The `get_reward()` function takes the current `reward_hit` value rather than reading from static config, enabling dynamic schedules.

### Analysis Tools

**Histogram Tracking**: Per-interval (50 episodes) visit distributions for all 6 state dimensions. Logged as `HIST,gx:...,gy:...,vx:...,vy:...,py:...,opp:...`

**OPP_ACT**: Per-opponent-bin action distribution. Shows what the agent does (UP/STAY/DOWN) when the opponent is above/aligned/below the ball. Logged as `OPP_ACT,0:up|stay|down,1:up|stay|down,2:up|stay|down`

**DIVERGE**: Policy divergence analysis (every 1000 episodes). For each of 1500 base states (excluding opponent_delta), checks whether the best action changes when opponent_delta varies. Measures whether the agent actually uses the opponent position dimension. Found ~58-62% divergence in trained agents.

**CSV Logging**: `time,episode,epsilon,reward_hit,reward,frames,wins,losses,draws,win_rate,coverage`

### Opponent

Tracking opponent with configurable difficulty:
- `OPPONENT_REACTION = 0.4`: Probability of moving each frame (60% idle)
- `OPPONENT_ERROR = 20`: Dead zone — doesn't move if ball is within ±20px of paddle center

### Persistence

- **NVM** (28 bytes, always writable): Episode count, epsilon, wins/losses, updates, visited count, checksum
- **Filesystem** (when writable): Full Q-table as numpy .npy file
- Metadata only restored if Q-table successfully loads (prevents stale NVM corrupting fresh runs)

---

## Experimental Design

### Research Question
"How do time-varying reward functions affect convergence speed and final policy quality in tabular Q-learning, compared to static reward configurations?"

### Hypothesis
Gradually reducing intermediate rewards allows the agent to first learn basic skills (defense), then shift to optimising terminal rewards (scoring), outperforming any static configuration.

### Independent Variable
Reward schedule strategy (7 conditions)

### Experimental Conditions

| Condition | Name | REWARD_HIT | Schedule |
|---|---|---|---|
| C1 | Static High | 0.1 constant | static |
| C2 | Static Very High | 0.2 constant | static |
| C3 | Decay 1 | 0.2 → 0.01 | decay (0.99917/ep, converges ~3600 eps) |
| C4 | Decay 2 | 0.1 → 0.01 | decay (0.99936/ep, converges ~3600 eps) |
| C5 | Staged | 0.2 then 0.01 | switch at episode 1174 (~1/3 through training) |
| C6 | Reverse Decay | 0.01 → 0.2 | growth (1.00083/ep, reaches 0.2 ~3600 eps) |
| C7 | Static Low | 0.01 constant | static |

### Controls (constant across all conditions)
- State space: 4500 states, ±8px opponent thresholds
- Epsilon: 1.0 → 0.01, decay = 0.99872
- Alpha = 0.1, Gamma = 0.95
- Opponent: tracking, reaction = 0.4, error = 20px
- Ball speed: 6.0, Paddle speed: 5
- MAX_FRAMES: 500
- Training duration: 45 minutes per run (~5000-6000 episodes)
- 5 runs per condition for averaging

---

## Experimental Results (V5.0)

### Win Rates by Condition (5 runs each, 45 min per run)

| Condition | R1 | R2 | R3 | R4 | R5 | **Average** | **Spread** |
|---|---|---|---|---|---|---|---|
| C1: Static 0.1 | 36.5 | 30.8 | 33.3 | 34.2 | 39.3 | **34.8%** | 30.8–39.3 |
| C7: Static 0.01 | 39.4 | 34.4 | 38.1 | 37.7 | 38.0 | **37.5%** | 34.4–39.4 |
| C6: Reverse 0.01→0.2 | 33.6 | 36.5 | 34.1 | 34.9 | 36.7 | **35.2%** | 33.6–36.7 |
| C2: Static 0.2 | 40.2 | 32.6 | 34.3 | 35.7 | 44.1 | **37.4%** | 32.6–44.1 |
| C4: Decay 0.1→0.01 | 40.8 | 39.6 | 37.8 | 42.8 | 39.8 | **40.2%** | 37.8–42.8 |
| C3: Decay 0.2→0.01 | 38.0 | 38.6 | 44.5 | 40.3 | 44.6 | **41.2%** | 38.0–44.6 |
| **C5: Staged 0.2→0.01** | 41.1 | 40.0 | 46.2 | 40.9 | 44.1 | **42.5%** | 40.0–46.2 |

### Key Findings

1. **Scheduled reward shaping outperforms static rewards.** All three scheduled conditions (C3: 41.2%, C4: 40.2%, C5: 42.5%) outperform all static conditions (C1: 34.8%, C2: 37.4%, C7: 37.5%).

2. **The schedule matters, not just the starting value.** C3 (Decay from 0.2) beats C2 (Static 0.2) by +3.8pp despite starting at the same reward value. This confirms the decay schedule itself adds value.

3. **Decay starting value has minimal impact.** C3 (0.2→0.01, avg 41.2%) and C4 (0.1→0.01, avg 40.2%) perform similarly. The schedule mechanism matters more than the magnitude.

4. **Staged (sharp transition) slightly edges out gradual decay.** C5 (42.5%) has the highest average and the highest floor (worst run 40.0% still beats static averages). The sharp transition may force cleaner adaptation.

5. **Reverse decay doesn't help.** C6 (35.2%) performs comparably to Static 0.1 (34.8%). Starting with sparse reward and growing it doesn't work — the agent needs strong signal during the high-exploration phase to build a good foundation.

6. **Direction matters: high→low works, low→high doesn't.** This supports the hypothesis that intermediate rewards serve as early training scaffolding — useful when the agent is exploring, counterproductive once it's exploiting.

7. **Scheduled conditions produce more consistent results.** C4 spread: 37.8–42.8 (5.0pp range). C5 spread: 40.0–46.2 (6.2pp range). Both tighter than static conditions which had runs dipping into the low 30s.

8. **Static low (0.01) surprisingly competitive.** C7 (37.5%) beat C1 (34.8%) with the easier opponent, unlike V3.2 results where low reward hurt. The easier opponent provides more scoring opportunities, reducing reliance on hit reward as learning signal.

### Sample Log Data (C5 Staged, Run 3 — best single run)

```
45:52,5800,0.0100,0.0100,+0.1,500,2283,2659,858,46.2,35.2
HIST,gx:2301|3013|3042|3048|1616,gy:1616|1132|1265|1161|1512|1343|1248|1437|1267|1039,vx:6385|6635,vy:4597|2136|6287,py:2907|4175|3453|2009|476,opp:4682|2253|6085
OPP_ACT,0:2212|1559|911,1:1014|734|505,2:1814|1354|2917
```

### Coverage Data

| Condition | Avg Coverage |
|---|---|
| C1: Static 0.1 | 34.3% |
| C2: Static 0.2 | 33.1% |
| C3: Decay 0.2→0.01 | 35.4% |
| C4: Decay 0.1→0.01 | 35.6% |
| C5: Staged | 36.1% |
| C6: Reverse | 34.7% |
| C7: Static 0.01 | 36.9% |

---

## Earlier Findings (Pre-V5.0)

These findings from V2-V3.2 informed the research direction:

### Epsilon Decay (V2)
- Compared decay=0.998 (fast) vs decay=0.9995 (slow)
- 0.9995 significantly outperformed — slower exploration decay gives more time to discover states

### Opponent Delta Dimension (V3.0)
- Adding opponent position as 6th state dimension improved win rate from 9.1% to 10.5%
- Despite 95% of visits falling in the "aligned" bin (with ±20px thresholds), the 5% of displaced states were disproportionately important

### Threshold Optimization (V3.2)
- Tightened opponent_delta thresholds from ±20px to ±8px
- Bin distribution improved from 2.5%|95%|2.5% to 37%|25%|37%
- Coverage improved from 35% to 42%

### Policy Divergence Analysis
- DIVERGE metric: ~62% of visited base states show different best actions depending on opponent position
- Proves the opponent_delta dimension carries genuine policy information, not just noise

### Static Reward Reduction (V3.x)
- Reducing REWARD_HIT from 0.1 to 0.05 dropped win rate from 9.5% to 8.9%
- Further reducing to 0.01 dropped to 8.5%
- Hit reward is the primary learning signal for paddle positioning — most steps return zero reward
- This finding motivated the scheduled reward shaping research: "what if timing the reduction matters?"

---

## Source Code (Key Files)

### config.py — Condition Selector

```python
# Change this single value to switch between experimental conditions:
#   1 = Static High   (REWARD_HIT = 0.1 constant)
#   2 = Static Very High (REWARD_HIT = 0.2 constant)
#   3 = Decay 1       (0.2 -> 0.01 over ~3600 episodes)
#   4 = Decay 2       (0.1 -> 0.01 over ~3600 episodes)
#   5 = Staged        (0.2 for first 1174 eps, then 0.01)
#   6 = Reverse Decay (0.01 -> 0.2 over ~3600 episodes)
#   7 = Static Low    (REWARD_HIT = 0.01 constant)
CONDITION = 7

# Each condition auto-configures:
# EXPERIMENT_NAME, EXPERIMENT_NOTES, REWARD_HIT, REWARD_SCHEDULE,
# REWARD_HIT_MIN, REWARD_HIT_MAX, REWARD_HIT_DECAY, REWARD_HIT_TRANSITION_EP
```

### state.py — State Discretization

```python
def discretize(ball_x, ball_y, ball_vx, ball_vy, paddle_y, opponent_y):
    # Ball position → 5×10 grid
    # Ball velocity → 2×3 bins (direction)
    # Paddle-ball delta → 5 bins (thresholds: ±10px, ±40px)
    # Opponent-ball delta → 3 bins (threshold: ±8px)
    # Combined via pre-computed strides → single index [0, 4499]
    state = (gx * _STRIDE_GX) + (gy * _STRIDE_GY) + (py_bin * _STRIDE_PY) + \
            (opp_bin * _STRIDE_OPP) + (vx_bin * _STRIDE_VX) + vy_bin
    return state
```

### agent.py — Q-Learning Agent with Reward Scheduling

```python
class QLearningAgent:
    def __init__(self):
        self.q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float)  # 4500×3
        self.current_reward_hit = config.REWARD_HIT  # Tracks scheduled value

    def update(self, state, action, reward, next_state, done):
        # Standard Q-learning: Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) − Q(s,a)]

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self._update_reward_hit()  # Apply reward schedule
        self.episode_count += 1

    def _update_reward_hit(self):
        schedule = config.REWARD_SCHEDULE
        if schedule == "decay":
            self.current_reward_hit = max(min_val, self.current_reward_hit * decay_factor)
        elif schedule == "staged":
            if self.episode_count >= transition_ep:
                self.current_reward_hit = min_val
        elif schedule == "reverse":
            self.current_reward_hit = min(max_val, self.current_reward_hit * growth_factor)

def get_reward(event, reward_hit):
    # Uses dynamic reward_hit instead of static config value
    if event == EVENT_HIT: return reward_hit

def analyze_opp_divergence(q_table):
    # For each base state, checks if best action differs across opponent bins
    # Returns: total, visited, divergent count, action distribution
```

### game.py — Pong Physics

```python
class PongGame:
    # Events: NONE, HIT, PLAYER_SCORE, OPPONENT_SCORE, TIMEOUT
    def step(player_action, opponent_action):
        # Move paddles, update ball, check collisions/scoring
        # Returns event code

    def get_tracking_action():
        # Opponent follows ball with reaction probability and error dead zone

    def get_state_tuple():
        # Returns (ball_x, ball_y, ball_vx, ball_vy, paddle_y, opponent_y)
```

### code.py — Main Training Loop

```python
# Training loop with two modes:
# - Visual mode: 30 FPS with display updates
# - Fast mode: 100 steps per iteration, no display (10-100x faster)

def run_episode_step():
    state = discretize(*game.get_state_tuple())
    action = agent.select_action(state)
    event = game.step(action, opponent_action)
    reward = get_reward(event, agent.current_reward_hit)
    next_state = discretize(*game.get_state_tuple())
    agent.update(state, action, reward, next_state, game.done)

def end_episode():
    agent.decay_epsilon()  # Also updates reward schedule
    # Logs CSV, HIST, OPP_ACT every 50 episodes
    # Logs DIVERGE every 1000 episodes

# CSV output: time,episode,epsilon,reward_hit,reward,frames,wins,losses,draws,win_rate,coverage
```

### persistence.py — NVM + Filesystem Storage

```python
# NVM (28 bytes): episode_count, epsilon, wins, losses, updates, visited, checksum
# Filesystem: Q-table as numpy .npy file
# Metadata only restored if Q-table loads successfully
```

---

## Narrative Arc for Dissertation

1. **Motivation**: Static reward reduction hurts learning (V3 experiments proved REWARD_HIT=0.01 drops win rate). But keeping it high incentivises defensive draws over scoring.
2. **Question**: Does *timing* the reduction matter? Can we use high rewards early (to learn positioning) then reduce them (to incentivise scoring)?
3. **Method**: 7 conditions tested on embedded hardware, 5 runs each, 45 min per run. Controlled comparison with consistent state space, exploration, and opponent.
4. **Finding**: Scheduled approaches (decay, staged) outperform all static configurations by 3-8 percentage points. The schedule itself matters — not just the starting value. Direction matters: high→low helps, low→high doesn't.
5. **Generalisation**: Intermediate rewards are training scaffolding — useful during exploration, counterproductive during exploitation. Scheduling them is analogous to curriculum learning applied to the reward function rather than the environment.
