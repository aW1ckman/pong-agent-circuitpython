"""
Experiment Configuration for Q-Learning Pong

All tunable parameters in one place.
Printed at startup for experiment reproducibility.
"""

# === Experiment Condition Selector ===
# Change this single value to switch between experimental conditions:
#   1 = Static High   (REWARD_HIT = 0.1 constant)
#   2 = Static Very high    (REWARD_HIT = 0.2 constant)
#   3 = Decay 1       (0.2 -> 0.01 over ~3600 episodes)
#   4 = Decay 2       (0.1 -> 0.01 over ~3600 episodes)
#   5 = Staged        (0.2 for first 1174 eps, then 0.01)
#   6 = Reverse Decay (0.01 -> 0.2 over ~3600 episodes)
#   2 = Static Low    (REWARD_HIT = 0.01 constant)
CONDITION = 7

# === Q-Learning Hyperparameters ===
ALPHA = 0.1             # Learning rate
GAMMA = 0.95            # Discount factor
EPSILON_START = 1.0     # Initial exploration rate
EPSILON_DECAY = 0.99872 # Per-episode multiplier (reaches 0.01 at ~3600 eps)
EPSILON_MIN = 0.01      # Minimum exploration rate

# === Reward Structure ===
REWARD_SCORE = 1.0      # Player scores a point
REWARD_MISS = -1.0      # Opponent scores a point
REWARD_TIMEOUT = 0.0    # Episode timeout (draw)

# Reward schedule parameters (auto-configured by CONDITION)
if CONDITION == 1:  # Static High
    EXPERIMENT_NAME = "v5.0-c1-static-high"
    EXPERIMENT_NOTES = "Static REWARD_HIT=0.1 baseline"
    REWARD_HIT = 0.1
    REWARD_SCHEDULE = "static"
    REWARD_HIT_MIN = 0.1
    REWARD_HIT_MAX = 0.1
    REWARD_HIT_DECAY = 1.0
    REWARD_HIT_TRANSITION_EP = 0
elif CONDITION == 2:  # Static Very high
    EXPERIMENT_NAME = "v5.0-c2-static-very-high"
    EXPERIMENT_NOTES = "Static REWARD_HIT=0.2 baseline"
    REWARD_HIT = 0.2
    REWARD_SCHEDULE = "static"
    REWARD_HIT_MIN = 0.2
    REWARD_HIT_MAX = 0.2
    REWARD_HIT_DECAY = 1.0
    REWARD_HIT_TRANSITION_EP = 0
elif CONDITION == 3:  # Decay 1
    EXPERIMENT_NAME = "v5.0-c3-decay1"
    EXPERIMENT_NOTES = "Decaying REWARD_HIT 0.2->0.01 over ~3600 eps"
    REWARD_HIT = 0.2
    REWARD_SCHEDULE = "decay"
    REWARD_HIT_MIN = 0.01
    REWARD_HIT_MAX = 0.2
    REWARD_HIT_DECAY = 0.99917
    REWARD_HIT_TRANSITION_EP = 0
elif CONDITION == 4:  # Decay 2
    EXPERIMENT_NAME = "v5.0-c4-decay2"
    EXPERIMENT_NOTES = "Decaying REWARD_HIT 0.1->0.01 over ~3600 eps"
    REWARD_HIT = 0.1
    REWARD_SCHEDULE = "decay"
    REWARD_HIT_MIN = 0.01
    REWARD_HIT_MAX = 0.1
    REWARD_HIT_DECAY = 0.99936
    REWARD_HIT_TRANSITION_EP = 0
elif CONDITION == 5:  # Staged
    EXPERIMENT_NAME = "v5.0-c5-staged"
    EXPERIMENT_NOTES = "Staged REWARD_HIT 0.2 for 1174 eps then 0.01"
    REWARD_HIT = 0.2
    REWARD_SCHEDULE = "staged"
    REWARD_HIT_MIN = 0.01
    REWARD_HIT_MAX = 0.2
    REWARD_HIT_DECAY = 1.0
    REWARD_HIT_TRANSITION_EP = 1174
elif CONDITION == 6:  # Reverse Decay
    EXPERIMENT_NAME = "v5.0-c6-reverse"
    EXPERIMENT_NOTES = "Reverse decaying REWARD_HIT 0.01->0.2 over ~3600 eps"
    REWARD_HIT = 0.01
    REWARD_SCHEDULE = "reverse"
    REWARD_HIT_MIN = 0.01
    REWARD_HIT_MAX = 0.2
    REWARD_HIT_DECAY = 1.00083
    REWARD_HIT_TRANSITION_EP = 0
if CONDITION == 7:  # Static Low
    EXPERIMENT_NAME = "v5.0-c7-static-low"
    EXPERIMENT_NOTES = "Static REWARD_HIT=0.01 baseline"
    REWARD_HIT = 0.01
    REWARD_SCHEDULE = "static"
    REWARD_HIT_MIN = 0.01
    REWARD_HIT_MAX = 0.01
    REWARD_HIT_DECAY = 1.0
    REWARD_HIT_TRANSITION_EP = 0
# === Game Physics ===
BALL_SPEED = 6.0        # Ball velocity (pixels/frame)
PADDLE_SPEED = 5        # Paddle velocity (pixels/frame)
BALL_SIZE = 8           # Ball dimensions (square)
PADDLE_WIDTH = 6
PADDLE_HEIGHT = 40
PADDLE_MARGIN = 10      # Distance from screen edge

# === Opponent Settings ===
OPPONENT_TYPE = "tracking"  # "random" or "tracking"
OPPONENT_REACTION = 0.4     # Tracking: probability of reacting per frame
OPPONENT_ERROR = 20         # Tracking: dead zone in pixels

# === Training Settings ===
MAX_FRAMES = 500            # Episode timeout (frames)
SAVE_INTERVAL_EPISODES = 500
SAVE_INTERVAL_SECONDS = 600
LOG_INTERVAL = 50           # Print stats every N episodes
TRACK_HISTOGRAMS = True     # Log per-bin visit distributions
DIVERGENCE_INTERVAL = 1000  # Run policy divergence analysis every N episodes (0=disabled)

# === State Space ===
BALL_X_BINS = 5
BALL_Y_BINS = 10
BALL_VX_BINS = 2
BALL_VY_BINS = 3
PADDLE_DELTA_BINS = 5
OPPONENT_DELTA_BINS = 3  # Ball vs opponent: above/aligned/below
N_STATES = BALL_X_BINS * BALL_Y_BINS * BALL_VX_BINS * BALL_VY_BINS * PADDLE_DELTA_BINS * OPPONENT_DELTA_BINS
# = 5 * 10 * 2 * 3 * 5 * 3 = 4500
N_ACTIONS = 3


def print_config():
    """Print full configuration for logging."""
    print("=" * 50)
    print(f"EXPERIMENT: {EXPERIMENT_NAME}")
    print(f"CONDITION: {CONDITION}")
    print(f"NOTES: {EXPERIMENT_NOTES}")
    print("-" * 50)
    print(f"ALPHA={ALPHA} GAMMA={GAMMA}")
    print(f"EPSILON={EPSILON_START}->{EPSILON_MIN} decay={EPSILON_DECAY}")
    print(f"REWARDS: score={REWARD_SCORE} miss={REWARD_MISS} hit={REWARD_HIT} timeout={REWARD_TIMEOUT}")
    print(f"REWARD_SCHEDULE={REWARD_SCHEDULE} min={REWARD_HIT_MIN} max={REWARD_HIT_MAX} decay={REWARD_HIT_DECAY} transition={REWARD_HIT_TRANSITION_EP}")
    print(f"BALL_SPEED={BALL_SPEED} PADDLE_SPEED={PADDLE_SPEED}")
    print(f"OPPONENT={OPPONENT_TYPE} reaction={OPPONENT_REACTION} error={OPPONENT_ERROR}")
    print(f"MAX_FRAMES={MAX_FRAMES} STATES={N_STATES} ACTIONS={N_ACTIONS}")
    print(f"STATE_BINS: x={BALL_X_BINS} y={BALL_Y_BINS} vx={BALL_VX_BINS} vy={BALL_VY_BINS} delta={PADDLE_DELTA_BINS} opp={OPPONENT_DELTA_BINS}")
    print("=" * 50)
