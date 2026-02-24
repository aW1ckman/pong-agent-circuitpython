"""
Persistence Module for Q-Learning Pong

Handles saving/loading:
- Q-table to filesystem (np.save/np.load)
- Metadata to NVM (episode count, epsilon, scores)

Flash wear considerations:
- NVM: 4KB, ~10,000 write cycles per page
- Use slice assignment to minimize erase cycles
- Save Q-table infrequently (every N episodes or time interval)
"""
import struct
import microcontroller
from ulab import numpy as np

# File paths
QTABLE_PATH = '/qtable.npy'

# NVM layout (28 bytes total)
# Bytes 0-3: Episode count (uint32)
# Bytes 4-7: Epsilon (float32)
# Bytes 8-11: Player wins (uint32)
# Bytes 12-15: Opponent wins (uint32)
# Bytes 16-19: Total Q-updates (uint32)
# Bytes 20-23: States visited (uint32) - for coverage calc
# Bytes 24-27: Reserved/checksum (uint32)
NVM_SIZE = 28


def save_qtable(q_table):
    """
    Save Q-table to filesystem.

    Args:
        q_table: ulab ndarray (3000 x 3, float32)

    Returns:
        bool: True if successful
    """
    try:
        np.save(QTABLE_PATH, q_table)
        return True
    except OSError as e:
        print(f"Save Q-table failed: {e}")
        return False


def load_qtable():
    """
    Load Q-table from filesystem.

    Returns:
        ulab ndarray or None if not found/error
    """
    try:
        return np.load(QTABLE_PATH)
    except (OSError, ValueError) as e:
        print(f"Load Q-table failed: {e}")
        return None


def save_metadata(episode, epsilon, player_wins, opponent_wins, total_updates=0, visited_states=0):
    """
    Save training metadata to NVM.

    Uses slice assignment to minimize flash wear (single page erase).

    Args:
        episode: Current episode count
        epsilon: Current exploration rate
        player_wins: Total player wins
        opponent_wins: Total opponent wins
        total_updates: Total Q-table updates performed
        visited_states: Number of unique state-actions visited
    """
    try:
        nvm = microcontroller.nvm
        # Pack all values into bytes, single write
        checksum = (episode + player_wins + opponent_wins) & 0xFFFFFFFF
        data = struct.pack('<IfIIIII', episode, epsilon, player_wins, opponent_wins,
                          total_updates, visited_states, checksum)
        nvm[0:NVM_SIZE] = data
    except Exception as e:
        print(f"Save metadata failed: {e}")


def load_metadata():
    """
    Load training metadata from NVM.

    Returns:
        dict with keys: episode, epsilon, player_wins, opponent_wins,
                       total_updates, visited_states
        Returns defaults if read fails
    """
    defaults = {
        'episode': 0,
        'epsilon': 1.0,
        'player_wins': 0,
        'opponent_wins': 0,
        'total_updates': 0,
        'visited_states': 0
    }
    try:
        nvm = microcontroller.nvm
        data = bytes(nvm[0:NVM_SIZE])
        episode, epsilon, player_wins, opponent_wins, total_updates, visited_states, checksum = struct.unpack('<IfIIIII', data)

        # Sanity check - if values look corrupted, return defaults
        expected_checksum = (episode + player_wins + opponent_wins) & 0xFFFFFFFF
        if episode > 1000000 or epsilon < 0 or epsilon > 1.0 or checksum != expected_checksum:
            print("Metadata checksum mismatch, using defaults")
            return defaults

        return {
            'episode': episode,
            'epsilon': epsilon,
            'player_wins': player_wins,
            'opponent_wins': opponent_wins,
            'total_updates': total_updates,
            'visited_states': visited_states
        }
    except Exception as e:
        print(f"Load metadata failed: {e}")
        return defaults


def check_filesystem_writable():
    """
    Check if filesystem is writable (training mode).

    Returns:
        bool: True if writable
    """
    try:
        with open('/test_write.tmp', 'w') as f:
            f.write('test')
        import os
        os.remove('/test_write.tmp')
        return True
    except OSError:
        return False


class PersistenceManager:
    """
    Manages periodic saves with wear-conscious intervals.
    """

    def __init__(self, save_interval_episodes=100, save_interval_seconds=300):
        """
        Args:
            save_interval_episodes: Save every N episodes
            save_interval_seconds: Save every N seconds (fallback)
        """
        self.save_interval_episodes = save_interval_episodes
        self.save_interval_seconds = save_interval_seconds
        self.last_save_episode = 0
        self.last_save_time = 0
        self.is_writable = check_filesystem_writable()

        if self.is_writable:
            print("Filesystem writable - persistence enabled")
        else:
            print("Filesystem read-only - persistence disabled")

    def maybe_save(self, agent, player_wins, opponent_wins, current_time):
        """
        Save if interval conditions are met.
        NVM metadata is always saved (always writable).
        Q-table is only saved if filesystem is writable.

        Args:
            agent: QLearningAgent instance
            player_wins: Total player wins
            opponent_wins: Total opponent wins
            current_time: Current time.monotonic() value
        """
        episode = agent.episode_count
        episodes_since = episode - self.last_save_episode
        time_since = current_time - self.last_save_time

        should_save = (
            episodes_since >= self.save_interval_episodes or
            time_since >= self.save_interval_seconds
        )

        if should_save and episode > 0:
            stats = agent.get_stats()

            # NVM metadata - always writable
            save_metadata(episode, agent.epsilon, player_wins, opponent_wins,
                         stats['updates'], stats['visited'])

            # Q-table to filesystem - only if writable
            if self.is_writable:
                save_qtable(agent.q_table)
                print(f"Saved (full) at episode {episode}")
            else:
                print(f"Saved (metadata only) at episode {episode}")

            self.last_save_episode = episode
            self.last_save_time = current_time
            return True

        return False

    def load_checkpoint(self, agent):
        """
        Load saved state into agent.
        Only restores metadata if Q-table was also loaded successfully.
        Prevents stale NVM data from corrupting a fresh training run.

        Args:
            agent: QLearningAgent instance

        Returns:
            tuple: (player_wins, opponent_wins) or (0, 0) if no checkpoint
        """
        # Try to load Q-table
        q_table = load_qtable()
        if q_table is not None:
            agent.q_table = q_table
            print(f"Loaded Q-table from {QTABLE_PATH}")

            # Only restore metadata if Q-table loaded (they go together)
            meta = load_metadata()
            if meta['episode'] > 0:
                agent.episode_count = meta['episode']
                agent.epsilon = meta['epsilon']
                agent.total_updates = meta['total_updates']
                agent.visited_count = meta['visited_states']

                win_rate = meta['player_wins'] / max(1, meta['player_wins'] + meta['opponent_wins']) * 100
                coverage = meta['visited_states'] / 9000 * 100  # 3000 states * 3 actions

                print(f"Resumed from episode {meta['episode']}, epsilon={meta['epsilon']:.4f}")
                print(f"Record: Player {meta['player_wins']} - Opponent {meta['opponent_wins']} ({win_rate:.1f}%)")
                print(f"Coverage: {coverage:.1f}% ({meta['visited_states']}/9000 state-actions)")
                return (meta['player_wins'], meta['opponent_wins'])
        else:
            print("No Q-table found - starting fresh (ignoring stale NVM)")

        return (0, 0)

    def force_save(self, agent, player_wins, opponent_wins):
        """Force immediate save (e.g., on button press)."""
        stats = agent.get_stats()

        # NVM metadata - always writable
        save_metadata(agent.episode_count, agent.epsilon, player_wins, opponent_wins,
                     stats['updates'], stats['visited'])

        # Q-table to filesystem - only if writable
        if self.is_writable:
            save_qtable(agent.q_table)
            print(f"Force saved (full) at episode {agent.episode_count}")
        else:
            print(f"Force saved (metadata only) at episode {agent.episode_count}")
        return True
