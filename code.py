"""
Q-Learning Pong for Adafruit CLUE

Main entry point - handles display, game loop, and training.

Controls:
- Button A: Toggle fast training mode (no display, 10-100x faster)
- Button B: Force save checkpoint
"""
import gc
import time
import board
import displayio
import vectorio
import digitalio

# Wait for serial connection to establish before printing
import supervisor
while not supervisor.runtime.serial_connected:
    pass
time.sleep(0.5)

# Force garbage collection before large allocations
gc.collect()
print(f"Initial free memory: {gc.mem_free()} bytes")

# Import config first, then game modules
import config
from game import (
    PongGame, SCREEN_WIDTH, SCREEN_HEIGHT,
    BALL_SIZE, PADDLE_WIDTH, PADDLE_HEIGHT, PADDLE_MARGIN
)
from state import discretise, state_to_tuple, N_STATES
from agent import QLearningAgent, get_reward, analyze_opp_divergence
from persistence import PersistenceManager

config.print_config()

display = board.DISPLAY
display.auto_refresh = False

palette = displayio.Palette(3)
palette[0] = 0x000000  # Black (background)
palette[1] = 0xFFFFFF  # White (game objects)
palette[2] = 0x404040  # Gray (center line)

group = displayio.Group()

# Ball (white square)
ball_shape = vectorio.Rectangle(
    pixel_shader=palette,
    width=BALL_SIZE,
    height=BALL_SIZE,
    x=SCREEN_WIDTH // 2,
    y=SCREEN_HEIGHT // 2,
    color_index=1
)
group.append(ball_shape)

# Player paddle (left, white)
player_paddle = vectorio.Rectangle(
    pixel_shader=palette,
    width=PADDLE_WIDTH,
    height=PADDLE_HEIGHT,
    x=PADDLE_MARGIN,
    y=SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2,
    color_index=1
)
group.append(player_paddle)

# Opponent paddle (right, white)
opponent_paddle = vectorio.Rectangle(
    pixel_shader=palette,
    width=PADDLE_WIDTH,
    height=PADDLE_HEIGHT,
    x=SCREEN_WIDTH - PADDLE_MARGIN - PADDLE_WIDTH,
    y=SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2,
    color_index=1
)
group.append(opponent_paddle)

# Center line (dashed effect with gray rectangles)
CENTER_LINE_X = SCREEN_WIDTH // 2 - 1
for i in range(0, SCREEN_HEIGHT, 20):
    line_segment = vectorio.Rectangle(
        pixel_shader=palette,
        width=2,
        height=10,
        x=CENTER_LINE_X,
        y=i,
        color_index=2
    )
    group.append(line_segment)

display.root_group = group

btn_a = digitalio.DigitalInOut(board.BUTTON_A)
btn_a.direction = digitalio.Direction.INPUT
btn_a.pull = digitalio.Pull.UP

btn_b = digitalio.DigitalInOut(board.BUTTON_B)
btn_b.direction = digitalio.Direction.INPUT
btn_b.pull = digitalio.Pull.UP

game = PongGame()
agent = QLearningAgent()
persistence = PersistenceManager(
    save_interval_episodes=config.SAVE_INTERVAL_EPISODES,
    save_interval_seconds=config.SAVE_INTERVAL_SECONDS
)

player_wins, opponent_wins = persistence.load_checkpoint(agent)

gc.collect()
print(f"After init free memory: {gc.mem_free()} bytes")
print(f"Q-table size: {N_STATES * config.N_ACTIONS * 4} bytes (estimated)")

FRAME_TIME = 1 / 30  # 30 FPS for visual mode
fast_mode = False
start_time = time.monotonic()
last_frame_time = start_time
frames_this_episode = 0
last_btn_a = True  # Buttons are active LOW
last_btn_b = True

episode_rewards = 0.0
wins_this_session = 0
losses_this_session = 0
draws_this_session = 0

# Per-interval bin visit histograms (reset after each log print)
if config.TRACK_HISTOGRAMS:
    hist_gx = [0] * config.BALL_X_BINS
    hist_gy = [0] * config.BALL_Y_BINS
    hist_vx = [0] * config.BALL_VX_BINS
    hist_vy = [0] * config.BALL_VY_BINS
    hist_py = [0] * config.PADDLE_DELTA_BINS
    hist_opp = [0] * config.OPPONENT_DELTA_BINS
    # Per-opp-bin action choices: flat array [opp0_up, opp0_stay, opp0_down, opp1_up, ...]
    hist_opp_act = [0] * (config.OPPONENT_DELTA_BINS * config.N_ACTIONS)

print("--- TRAINING LOG ---")
print("time,episode,epsilon,reward_hit,reward,frames,wins,losses,draws,win_rate,coverage")


def update_display():
    """Update display positions from game state."""
    ball_shape.x = int(game.ball.x)
    ball_shape.y = int(game.ball.y)
    player_paddle.y = int(game.player.y)
    opponent_paddle.y = int(game.opponent.y)
    display.refresh()


def get_opponent_action():
    """Get opponent action based on config."""
    if config.OPPONENT_TYPE == "tracking":
        return game.get_tracking_action()
    else:
        return game.get_random_action()


def run_episode_step():
    """Run one frame of the game with Q-learning."""
    global episode_rewards, frames_this_episode

    # Get current state
    ball_x, ball_y, ball_vx, ball_vy, paddle_y, opponent_y = game.get_state_tuple()
    state = discretise(ball_x, ball_y, ball_vx, ball_vy, paddle_y, opponent_y)

    if config.TRACK_HISTOGRAMS:
        gx, gy, py_bin, opp_bin, vx_bin, vy_bin = state_to_tuple(state)
        hist_gx[gx] += 1
        hist_gy[gy] += 1
        hist_vx[vx_bin] += 1
        hist_vy[vy_bin] += 1
        hist_py[py_bin] += 1
        hist_opp[opp_bin] += 1

    player_action = agent.select_action(state)
    opponent_action = get_opponent_action()

    if config.TRACK_HISTOGRAMS:
        hist_opp_act[opp_bin * 3 + player_action] += 1

    # Step game
    event = game.step(player_action, opponent_action)

    # Get reward
    reward = get_reward(event, agent.current_reward_hit)
    episode_rewards += reward

    # Get next state
    ball_x, ball_y, ball_vx, ball_vy, paddle_y, opponent_y = game.get_state_tuple()
    next_state = discretise(ball_x, ball_y, ball_vx, ball_vy, paddle_y, opponent_y)

    # Q-learning update
    agent.update(state, player_action, reward, next_state, game.done)

    frames_this_episode += 1

    return game.done


def end_episode():
    """Handle end of episode - stats, decay, reset."""
    global episode_rewards, frames_this_episode
    global player_wins, opponent_wins
    global wins_this_session, losses_this_session, draws_this_session

    # Update win/loss/draw counts
    if game.winner == 'player':
        player_wins += 1
        wins_this_session += 1
    elif game.winner == 'draw':
        draws_this_session += 1
    else:
        opponent_wins += 1
        losses_this_session += 1

    # Decay exploration
    agent.decay_epsilon()

    # Log progress at configured interval
    if agent.episode_count % config.LOG_INTERVAL == 0:
        stats = agent.get_stats()
        total_decided = wins_this_session + losses_this_session
        win_rate = wins_this_session / max(1, total_decided) * 100
        elapsed = time.monotonic() - start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)

        # CSV format for parsing
        print(f"{mins:02d}:{secs:02d},{stats['episode']},{stats['epsilon']:.4f},"
              f"{agent.current_reward_hit:.4f},"
              f"{episode_rewards:+.1f},{frames_this_episode},"
              f"{wins_this_session},{losses_this_session},{draws_this_session},"
              f"{win_rate:.1f},{stats['coverage']:.1f}")

        if config.TRACK_HISTOGRAMS:
            _j = '|'.join
            print(f"HIST,gx:{_j(str(x) for x in hist_gx)},"
                  f"gy:{_j(str(x) for x in hist_gy)},"
                  f"vx:{_j(str(x) for x in hist_vx)},"
                  f"vy:{_j(str(x) for x in hist_vy)},"
                  f"py:{_j(str(x) for x in hist_py)},"
                  f"opp:{_j(str(x) for x in hist_opp)}")
            h = hist_opp_act
            print(f"OPP_ACT,0:{h[0]}|{h[1]}|{h[2]},1:{h[3]}|{h[4]}|{h[5]},2:{h[6]}|{h[7]}|{h[8]}")
            # Reset for next interval
            for i in range(len(hist_gx)): hist_gx[i] = 0
            for i in range(len(hist_gy)): hist_gy[i] = 0
            for i in range(len(hist_vx)): hist_vx[i] = 0
            for i in range(len(hist_vy)): hist_vy[i] = 0
            for i in range(len(hist_py)): hist_py[i] = 0
            for i in range(len(hist_opp)): hist_opp[i] = 0
            for i in range(len(hist_opp_act)): hist_opp_act[i] = 0

    # Policy divergence analysis (runs infrequently — iterates full Q-table)
    if (config.DIVERGENCE_INTERVAL > 0 and
            agent.episode_count > 0 and
            agent.episode_count % config.DIVERGENCE_INTERVAL == 0):
        d = analyze_opp_divergence(agent.q_table)
        pct = d['divergent'] / max(1, d['visited']) * 100
        h = d['div_act']
        print(f"DIVERGE,visited:{d['visited']}/{d['total']},"
              f"divergent:{d['divergent']}({pct:.1f}%),"
              f"0:{h[0]}|{h[1]}|{h[2]},1:{h[3]}|{h[4]}|{h[5]},2:{h[6]}|{h[7]}|{h[8]}")

    # Maybe save
    persistence.maybe_save(agent, player_wins, opponent_wins, time.monotonic())

    # Reset for next episode
    episode_rewards = 0.0
    frames_this_episode = 0
    game.reset()

    # Collect garbage less frequently in fast mode (GC is slow)
    if not fast_mode or agent.episode_count % 10 == 0:
        gc.collect()


def check_buttons():
    """Check button inputs for mode toggles."""
    global fast_mode, last_btn_a, last_btn_b

    btn_a_pressed = not btn_a.value
    btn_b_pressed = not btn_b.value

    # Button A: Toggle fast mode (on press)
    if btn_a_pressed and not last_btn_a:
        fast_mode = not fast_mode
        if fast_mode:
            print("# FAST MODE ON")
        else:
            print("# FAST MODE OFF")

    # Button B: Force save (on press)
    if btn_b_pressed and not last_btn_b:
        persistence.force_save(agent, player_wins, opponent_wins)

    last_btn_a = btn_a_pressed
    last_btn_b = btn_b_pressed


# Main loop
print("# Button A: Toggle fast training")
print("# Button B: Force save")

# Initial display
update_display()

while True:
    now = time.monotonic()

    # Check buttons
    check_buttons()

    if fast_mode:
        # Fast mode: Run many steps per iteration, no display
        for _ in range(100):
            done = run_episode_step()
            if done:
                end_episode()
    else:
        # Visual mode: Frame-limited with display updates
        if now - last_frame_time >= FRAME_TIME:
            done = run_episode_step()

            if done:
                end_episode()

            update_display()
            last_frame_time = now
