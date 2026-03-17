"""
Q-Learning Agent for Pong

Uses ulab for hardware-accelerated Q-table operations.
"""
import random
from ulab import numpy as np
import config
from state import N_STATES, N_ACTIONS
from game import PongGame


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(self):
        """Initialize Q-learning agent using config parameters."""
        self.alpha = config.ALPHA
        self.gamma = config.GAMMA
        self.epsilon = config.EPSILON_START
        self.epsilon_decay = config.EPSILON_DECAY
        self.min_epsilon = config.EPSILON_MIN

        # Reward schedule state
        self.current_reward_hit = config.REWARD_HIT

        # Allocate Q-table at startup to avoid heap fragmentation
        self.q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float)

        self.episode_count = 0
        self.total_updates = 0
        self.visited_count = 0  # Incremental tracking of non-zero state-actions

    def select_action(self, state):
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Discrete state index (0 to N_STATES-1)

        Returns:
            int: Action (0=UP, 1=STAY, 2=DOWN)
        """
        if random.random() < self.epsilon:
            # Explore: random action
            return random.randint(0, N_ACTIONS - 1)
        else:
            # Exploit: best action from Q-table
            return int(np.argmax(self.q_table[state]))

    def select_action_greedy(self, state):
        """
        Select best action (no exploration).
        Use for inference/evaluation.
        """
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, done):
        """
        Update Q-value using Q-learning update rule.

        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max(Q(s',a')) - Q(s,a)]

        Args:
            state: Current state index
            action: Action taken
            reward: Reward received
            next_state: Next state index
            done: Whether episode ended
        """
        current_q = self.q_table[state, action]

        if done:
            # Terminal state: no future rewards
            target = reward
        else:
            # Non-terminal: include discounted future value
            max_next_q = float(np.max(self.q_table[next_state]))
            target = reward + self.gamma * max_next_q

        was_zero = current_q == 0.0
        new_q = current_q + self.alpha * (target - current_q)
        self.q_table[state, action] = new_q

        # Track newly visited state-actions
        if was_zero and new_q != 0.0:
            self.visited_count += 1

        self.total_updates += 1

    def decay_epsilon(self):
        """Decay exploration rate and update reward schedule after each episode."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self._update_reward_hit()
        self.episode_count += 1

    def _update_reward_hit(self):
        """Apply reward schedule to current_reward_hit based on config."""
        schedule = config.REWARD_SCHEDULE
        if schedule == "decay":
            self.current_reward_hit = max(
                config.REWARD_HIT_MIN,
                self.current_reward_hit * config.REWARD_HIT_DECAY
            )
        elif schedule == "staged":
            if self.episode_count >= config.REWARD_HIT_TRANSITION_EP:
                self.current_reward_hit = config.REWARD_HIT_MIN
        elif schedule == "reverse":
            self.current_reward_hit = min(
                config.REWARD_HIT_MAX,
                self.current_reward_hit * config.REWARD_HIT_DECAY
            )

    def get_stats(self):
        """Return agent statistics for logging. O(1) using incremental tracking."""
        return {
            'episode': self.episode_count,
            'epsilon': self.epsilon,
            'updates': self.total_updates,
            'visited': self.visited_count,
            'coverage': self.visited_count / (N_STATES * N_ACTIONS) * 100
        }

    def set_hyperparameters(self, alpha=None, gamma=None, epsilon=None):
        """Update hyperparameters (for tuning)."""
        if alpha is not None:
            self.alpha = alpha
        if gamma is not None:
            self.gamma = gamma
        if epsilon is not None:
            self.epsilon = epsilon


def analyze_opp_divergence(q_table):
    """
    Measure policy divergence across opponent_delta bins.

    For each base state (gx, gy, vx, vy, py), checks whether the
    best action changes when only opp_bin varies. Returns a compact
    dict for serial logging.
    """
    from state import _STRIDE_GX, _STRIDE_GY, _STRIDE_PY, _STRIDE_OPP, _STRIDE_VX

    n_opp = config.OPPONENT_DELTA_BINS
    total = 0
    visited = 0
    divergent = 0
    # Per-opp-bin action counts in divergent states
    div_act = [0] * (n_opp * 3)

    for gx in range(config.BALL_X_BINS):
        for gy in range(config.BALL_Y_BINS):
            for py_b in range(config.PADDLE_DELTA_BINS):
                for vx_b in range(config.BALL_VX_BINS):
                    for vy_b in range(config.BALL_VY_BINS):
                        base = (gx * _STRIDE_GX + gy * _STRIDE_GY +
                                py_b * _STRIDE_PY + vx_b * _STRIDE_VX + vy_b)
                        total += 1

                        actions = []
                        any_visited = False
                        for opp in range(n_opp):
                            row = q_table[base + opp * _STRIDE_OPP]
                            if float(np.max(row)) != 0.0 or float(np.min(row)) != 0.0:
                                any_visited = True
                            actions.append(int(np.argmax(row)))

                        if not any_visited:
                            continue
                        visited += 1

                        if not all(a == actions[0] for a in actions):
                            divergent += 1
                            for opp in range(n_opp):
                                div_act[opp * 3 + actions[opp]] += 1

    return {
        'total': total,
        'visited': visited,
        'divergent': divergent,
        'div_act': div_act
    }


def get_reward(event, reward_hit):
    """
    Calculate reward from game event.

    Args:
        event: Game event constant (from PongGame)
        reward_hit: Current hit reward value (from agent's reward schedule)

    Returns:
        float: Reward value
    """
    if event == PongGame.EVENT_PLAYER_SCORE:
        return config.REWARD_SCORE
    elif event == PongGame.EVENT_OPPONENT_SCORE:
        return config.REWARD_MISS
    elif event == PongGame.EVENT_HIT:
        return reward_hit
    elif event == PongGame.EVENT_TIMEOUT:
        return config.REWARD_TIMEOUT
    else:
        return 0.0
