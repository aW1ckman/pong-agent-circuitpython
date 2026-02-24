"""
Pong Game Engine for Adafruit CLUE
Memory-efficient implementation using vectorio
"""
import random

# Display constants
SCREEN_WIDTH = 240
SCREEN_HEIGHT = 240

# Game object dimensions
BALL_SIZE = 8
PADDLE_WIDTH = 6
PADDLE_HEIGHT = 40
PADDLE_MARGIN = 10  # Distance from screen edge

# Physics constants
BALL_SPEED = 6.0  # Increased for faster training (was 3.0)
PADDLE_SPEED = 5


class Ball:
    """Ball with linear trajectory and elastic collisions."""

    def __init__(self):
        self.reset()

    def reset(self, direction=None):
        """Reset ball to center with random direction."""
        self.x = SCREEN_WIDTH // 2 - BALL_SIZE // 2
        self.y = SCREEN_HEIGHT // 2 - BALL_SIZE // 2

        # Random direction if not specified
        if direction is None:
            direction = random.choice([-1, 1])

        self.vx = BALL_SPEED * direction
        # Random vertical angle
        self.vy = random.uniform(-BALL_SPEED * 0.5, BALL_SPEED * 0.5)

    def update(self):
        """Update ball position. Returns collision events."""
        self.x += self.vx
        self.y += self.vy

        # Top/bottom wall collision
        if self.y <= 0:
            self.y = 0
            self.vy = -self.vy
        elif self.y >= SCREEN_HEIGHT - BALL_SIZE:
            self.y = SCREEN_HEIGHT - BALL_SIZE
            self.vy = -self.vy

    def get_center(self):
        """Return ball center coordinates."""
        return self.x + BALL_SIZE // 2, self.y + BALL_SIZE // 2


class Paddle:
    """Paddle that moves vertically."""

    def __init__(self, x):
        self.x = x
        self.y = SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2

    def move(self, action):
        """
        Move paddle based on action.
        action: 0=UP, 1=STAY, 2=DOWN
        """
        if action == 0:  # UP
            self.y -= PADDLE_SPEED
        elif action == 2:  # DOWN
            self.y += PADDLE_SPEED

        # Clamp to screen bounds
        if self.y < 0:
            self.y = 0
        elif self.y > SCREEN_HEIGHT - PADDLE_HEIGHT:
            self.y = SCREEN_HEIGHT - PADDLE_HEIGHT

    def get_center_y(self):
        """Return paddle center Y coordinate."""
        return self.y + PADDLE_HEIGHT // 2


class PongGame:
    """Main game logic coordinator."""

    # Game events
    EVENT_NONE = 0
    EVENT_HIT = 1
    EVENT_PLAYER_SCORE = 2
    EVENT_OPPONENT_SCORE = 3
    EVENT_TIMEOUT = 4

    # Episode length cap (prevents infinite rallies stalling training)
    MAX_FRAMES = 500

    def __init__(self):
        self.ball = Ball()
        # Player paddle on left
        self.player = Paddle(PADDLE_MARGIN)
        # Opponent paddle on right
        self.opponent = Paddle(SCREEN_WIDTH - PADDLE_MARGIN - PADDLE_WIDTH)
        self.done = False
        self.winner = None
        self.frame_count = 0

    def reset(self):
        """Reset game state for new episode."""
        # Random direction - trains both offense and defense
        self.ball.reset()
        self.player.y = SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.opponent.y = SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.done = False
        self.winner = None
        self.frame_count = 0

    def step(self, player_action, opponent_action):
        """
        Advance game by one frame.

        Args:
            player_action: 0=UP, 1=STAY, 2=DOWN
            opponent_action: 0=UP, 1=STAY, 2=DOWN

        Returns:
            event: EVENT_NONE, EVENT_HIT, EVENT_PLAYER_SCORE, or EVENT_OPPONENT_SCORE
        """
        if self.done:
            return self.EVENT_NONE

        self.frame_count += 1

        # Move paddles
        self.player.move(player_action)
        self.opponent.move(opponent_action)

        # Update ball
        self.ball.update()

        # Check paddle collisions
        event = self._check_paddle_collisions()
        if event != self.EVENT_NONE:
            return event

        # Check scoring (ball passed paddle)
        event = self._check_scoring()
        if event != self.EVENT_NONE:
            return event

        # Check timeout (prevents infinite rallies)
        if self.frame_count >= self.MAX_FRAMES:
            self.done = True
            self.winner = 'draw'
            return self.EVENT_TIMEOUT

        return self.EVENT_NONE

    def _check_paddle_collisions(self):
        """Check and handle ball-paddle collisions."""
        ball = self.ball

        # Player paddle collision (left side)
        if ball.vx < 0:  # Ball moving left
            paddle = self.player
            if (ball.x <= paddle.x + PADDLE_WIDTH and
                ball.x >= paddle.x and
                ball.y + BALL_SIZE >= paddle.y and
                ball.y <= paddle.y + PADDLE_HEIGHT):

                # Bounce back
                ball.x = paddle.x + PADDLE_WIDTH
                ball.vx = -ball.vx

                # Vary angle based on hit position
                hit_pos = (ball.y + BALL_SIZE // 2) - paddle.get_center_y()
                ball.vy = hit_pos * 0.1  # Convert offset to velocity

                # Clamp vy to prevent extreme angles
                max_vy = BALL_SPEED * 0.8
                if ball.vy > max_vy:
                    ball.vy = max_vy
                elif ball.vy < -max_vy:
                    ball.vy = -max_vy

                return self.EVENT_HIT

        # Opponent paddle collision (right side)
        if ball.vx > 0:  # Ball moving right
            paddle = self.opponent
            if (ball.x + BALL_SIZE >= paddle.x and
                ball.x + BALL_SIZE <= paddle.x + PADDLE_WIDTH and
                ball.y + BALL_SIZE >= paddle.y and
                ball.y <= paddle.y + PADDLE_HEIGHT):

                # Bounce back
                ball.x = paddle.x - BALL_SIZE
                ball.vx = -ball.vx

                # Vary angle based on hit position
                hit_pos = (ball.y + BALL_SIZE // 2) - paddle.get_center_y()
                ball.vy = hit_pos * 0.1

                # Clamp vy
                max_vy = BALL_SPEED * 0.8
                if ball.vy > max_vy:
                    ball.vy = max_vy
                elif ball.vy < -max_vy:
                    ball.vy = -max_vy

                return self.EVENT_HIT

        return self.EVENT_NONE

    def _check_scoring(self):
        """Check if ball passed a paddle (scoring)."""
        ball = self.ball

        # Ball passed player paddle (opponent scores)
        if ball.x < 0:
            self.done = True
            self.winner = 'opponent'
            return self.EVENT_OPPONENT_SCORE

        # Ball passed opponent paddle (player scores)
        if ball.x > SCREEN_WIDTH - BALL_SIZE:
            self.done = True
            self.winner = 'player'
            return self.EVENT_PLAYER_SCORE

        return self.EVENT_NONE

    def get_random_action(self):
        """Return a random action (for opponent)."""
        return random.randint(0, 2)

    def get_tracking_action(self, reaction_speed=0.8, error_margin=5):
        """
        Return action for a tracking opponent that follows the ball.

        Args:
            reaction_speed: Probability of actually reacting (0-1).
                           Lower = easier opponent, higher = harder.
            error_margin: Pixels of tolerance before moving.
                         Higher = more forgiving, easier opponent.

        Returns:
            int: Action (0=UP, 1=STAY, 2=DOWN)
        """
        # Sometimes don't react (simulates reaction time / imperfection)
        if random.random() > reaction_speed:
            return 1  # STAY

        # Get ball and paddle centers
        ball_center_y = self.ball.y + BALL_SIZE // 2
        paddle_center_y = self.opponent.get_center_y()

        # Calculate difference
        diff = ball_center_y - paddle_center_y

        # Move towards ball if outside error margin
        if diff < -error_margin:
            return 0  # UP
        elif diff > error_margin:
            return 2  # DOWN
        else:
            return 1  # STAY (close enough)

    def get_state_tuple(self):
        """Return current state as tuple for discretization."""
        return (
            self.ball.x,
            self.ball.y,
            self.ball.vx,
            self.ball.vy,
            self.player.y
        )
