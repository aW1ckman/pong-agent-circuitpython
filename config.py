"""
Experiment Configuration for Q-Learning Pong

All tunable parameters in one place.
Printed at startup for experiment reproducibility.
"""

# === Experiment metadata ===
EXPERIMENT_NAME = "v3.2-opp-threshold-8px"
EXPERIMENT_NOTES = "Tightened opponent_delta thresholds from +-20px to +-8px. Same 4500 states, better bin distribution."

# === Q-Learning Hyperparameters ===
ALPHA = 0.1             # Learning rate
GAMMA = 0.95            # Discount factor
EPSILON_START = 1.0     # Initial exploration rate
EPSILON_DECAY = 0.9995  # Per-episode multiplier (reaches 0.01 at ~9200 eps)
EPSILON_MIN = 0.01      # Minimum exploration rate

# === Reward Structure ===
REWARD_SCORE = 1.0      # Player scores a point
REWARD_MISS = -1.0      # Opponent scores a point
REWARD_HIT = 0.1        # Player paddle hits ball
REWARD_TIMEOUT = 0.0    # Episode timeout (draw)

# === Game Physics ===
BALL_SPEED = 6.0        # Ball velocity (pixels/frame)
PADDLE_SPEED = 5        # Paddle velocity (pixels/frame)
BALL_SIZE = 8           # Ball dimensions (square)
PADDLE_WIDTH = 6
PADDLE_HEIGHT = 40
PADDLE_MARGIN = 10      # Distance from screen edge

# === Opponent Settings ===
OPPONENT_TYPE = "tracking"  # "random" or "tracking"
OPPONENT_REACTION = 0.5     # Tracking: probability of reacting per frame
OPPONENT_ERROR = 15         # Tracking: dead zone in pixels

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
    print(f"NOTES: {EXPERIMENT_NOTES}")
    print("-" * 50)
    print(f"ALPHA={ALPHA} GAMMA={GAMMA}")
    print(f"EPSILON={EPSILON_START}->{EPSILON_MIN} decay={EPSILON_DECAY}")
    print(f"REWARDS: score={REWARD_SCORE} miss={REWARD_MISS} hit={REWARD_HIT} timeout={REWARD_TIMEOUT}")
    print(f"BALL_SPEED={BALL_SPEED} PADDLE_SPEED={PADDLE_SPEED}")
    print(f"OPPONENT={OPPONENT_TYPE} reaction={OPPONENT_REACTION} error={OPPONENT_ERROR}")
    print(f"MAX_FRAMES={MAX_FRAMES} STATES={N_STATES} ACTIONS={N_ACTIONS}")
    print(f"STATE_BINS: x={BALL_X_BINS} y={BALL_Y_BINS} vx={BALL_VX_BINS} vy={BALL_VY_BINS} delta={PADDLE_DELTA_BINS} opp={OPPONENT_DELTA_BINS}")
    print("=" * 50)
