import time
from game import PongGame
from state import discretize
from agent import QLearningAgent

game = PongGame()
agent = QLearningAgent()

# Test 1: Raw physics speed
start = time.monotonic()
for _ in range(1000):
    game.step(1, 1)
    if game.done:
        game.reset()
print(f"1000 physics steps: {time.monotonic() - start:.3f}s")

# Test 2: Discretization speed
start = time.monotonic()
for _ in range(1000):
    s = discretize(100, 100, 1.0, 0.5, 100)
print(f"1000 discretize: {time.monotonic() - start:.3f}s")

# Test 3: Q-table operations
start = time.monotonic()
for _ in range(1000):
    a = agent.select_action(500)
print(f"1000 select_action: {time.monotonic() - start:.3f}s")

# Test 4: Q-update
start = time.monotonic()
for _ in range(1000):
    agent.update(500, 1, 0.1, 501, False)
print(f"1000 Q-updates: {time.monotonic() - start:.3f}s")
