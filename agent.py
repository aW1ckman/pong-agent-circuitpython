"""
Q-Learning Agent for Pong

Uses ulab for hardware-accelerated Q-table operations.
Memory: 3000 states x 3 actions x 4 bytes (float32) = 36 KB
"""
import random
from ulab import numpy as np
from state import N_STATES, N_ACTIONS
from game import PongGame


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0,
                 epsilon_decay=0.998, min_epsilon=0.01):
        """
        Initialize Q-learning agent.

        Args:
            alpha: Learning rate (0.1 = moderate learning speed)
            gamma: Discount factor (0.95 = values future rewards)
            epsilon: Initial exploration rate (1.0 = full exploration)
            epsilon_decay: Per-episode epsilon multiplier
            min_epsilon: Minimum exploration rate
        """
        # Hyperparameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Q-table: 3000 states x 3 actions, float32
        # Allocate at startup to avoid fragmentation
        self.q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float)

        # Statistics
        self.episode_count = 0
        self.total_updates = 0
        self.visited_count = 0  # Incremental tracking of non-zero state-actions

    def select_action(self, state):
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Discrete state index (0-2999)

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

        # Track newly visited state-actions
        was_zero = current_q == 0.0

        # Update Q-value
        new_q = current_q + self.alpha * (target - current_q)
        self.q_table[state, action] = new_q

        # Increment visited count if this was a new state-action
        if was_zero and new_q != 0.0:
            self.visited_count += 1

        self.total_updates += 1

    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        self.episode_count += 1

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


def get_reward(event):
    """
    Calculate reward from game event.

    Simple reward structure:
    - Hit ball: +0.1 (small positive for survival)
    - Score point: +1.0
    - Opponent scores: -1.0
    - Otherwise: 0.0

    Args:
        event: Game event constant (from PongGame)

    Returns:
        float: Reward value
    """
    if event == PongGame.EVENT_PLAYER_SCORE:
        return 1.0
    elif event == PongGame.EVENT_OPPONENT_SCORE:
        return -1.0
    elif event == PongGame.EVENT_HIT:
        return 0.1  # Small reward for hitting ball
    else:
        return 0.0
