"""
State Discretization for Q-Learning

Converts continuous Pong state (5 variables) to discrete state index.
Uses config for all bin parameters.
"""
import config
from game import SCREEN_WIDTH, SCREEN_HEIGHT

# Re-export from config for other modules
N_STATES = config.N_STATES
N_ACTIONS = config.N_ACTIONS

# Pre-computed constants (avoid division per call)
_INV_BIN_X = config.BALL_X_BINS / SCREEN_WIDTH
_INV_BIN_Y = config.BALL_Y_BINS / SCREEN_HEIGHT
_HALF_PADDLE = config.PADDLE_HEIGHT // 2
_X_BINS = config.BALL_X_BINS
_Y_BINS = config.BALL_Y_BINS


def discretize(ball_x, ball_y, ball_vx, ball_vy, paddle_y):
    """
    Convert continuous state to discrete index.

    Args:
        ball_x: Ball X position (0-240)
        ball_y: Ball Y position (0-240)
        ball_vx: Ball X velocity (negative=left, positive=right)
        ball_vy: Ball Y velocity
        paddle_y: Player paddle Y position (0-200)

    Returns:
        int: State index in range [0, N_STATES-1]
    """
    # Ball X position: 10 bins
    gx = int(ball_x * _INV_BIN_X)
    if gx >= _X_BINS:
        gx = _X_BINS - 1
    elif gx < 0:
        gx = 0

    # Ball Y position: 10 bins
    gy = int(ball_y * _INV_BIN_Y)
    if gy >= _Y_BINS:
        gy = _Y_BINS - 1
    elif gy < 0:
        gy = 0

    # Ball X velocity: 2 bins (left=0, right=1)
    vx_bin = 0 if ball_vx < 0 else 1

    # Ball Y velocity: 3 bins (up=0, neutral=1, down=2)
    if ball_vy < -0.5:
        vy_bin = 0  # Moving up
    elif ball_vy > 0.5:
        vy_bin = 2  # Moving down
    else:
        vy_bin = 1  # Neutral

    # Paddle-ball relative position: 5 bins
    paddle_center = paddle_y + _HALF_PADDLE
    ball_center_y = ball_y + 4  # BALL_SIZE // 2
    delta = paddle_center - ball_center_y

    # Discretize delta into 5 zones
    if delta < -40:
        py_bin = 0  # Paddle way above ball (ball below)
    elif delta < -10:
        py_bin = 1  # Paddle slightly above ball
    elif delta < 10:
        py_bin = 2  # Paddle aligned with ball
    elif delta < 40:
        py_bin = 3  # Paddle slightly below ball
    else:
        py_bin = 4  # Paddle way below ball (ball above)

    # Combine into single index
    state = (gx * 300) + (gy * 30) + (py_bin * 6) + (vx_bin * 3) + vy_bin

    return state


def state_to_tuple(state_index):
    """
    Debug helper: Convert state index back to bin values.

    Returns:
        tuple: (gx, gy, py_bin, vx_bin, vy_bin)
    """
    vy_bin = state_index % 3
    state_index //= 3
    vx_bin = state_index % 2
    state_index //= 2
    py_bin = state_index % 5
    state_index //= 5
    gy = state_index % 10
    gx = state_index // 10

    return (gx, gy, py_bin, vx_bin, vy_bin)
