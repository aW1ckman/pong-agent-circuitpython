"""
Performance profiling for Q-Learning Pong
Rename to code.py to run, or import from REPL
"""
import time
import gc

gc.collect()
print(f"Free memory: {gc.mem_free()}")

print("Loading modules...")
from game import PongGame
from state import discretize
from agent import QLearningAgent

gc.collect()
print(f"After imports: {gc.mem_free()}")

game = PongGame()
agent = QLearningAgent()

gc.collect()
print(f"After init: {gc.mem_free()}")
print()
print("=" * 40)
print("PROFILING 1000 iterations each")
print("=" * 40)

# Test 1: Raw physics
game.reset()
start = time.monotonic()
for i in range(1000):
    game.step(1, 1)
    if game.done:
        game.reset()
t1 = time.monotonic() - start
print(f"Physics steps:    {t1:.3f}s ({t1*1000:.1f}ms per 1000)")

# Test 2: Discretization
start = time.monotonic()
for i in range(1000):
    s = discretize(100.0, 100.0, 1.0, 0.5, 100.0, 100.0)
t2 = time.monotonic() - start
print(f"Discretize:       {t2:.3f}s ({t2*1000:.1f}ms per 1000)")

# Test 3: Action selection
start = time.monotonic()
for i in range(1000):
    a = agent.select_action(500)
t3 = time.monotonic() - start
print(f"Select action:    {t3:.3f}s ({t3*1000:.1f}ms per 1000)")

# Test 4: Q-update
start = time.monotonic()
for i in range(1000):
    agent.update(500, 1, 0.1, 501, False)
t4 = time.monotonic() - start
print(f"Q-update:         {t4:.3f}s ({t4*1000:.1f}ms per 1000)")

# Test 5: GC collect
start = time.monotonic()
for i in range(100):
    gc.collect()
t5 = time.monotonic() - start
print(f"GC collect x100:  {t5:.3f}s ({t5*10:.1f}ms per 1000)")

# Test 6: Full step (combined)
game.reset()
start = time.monotonic()
for i in range(1000):
    bx, by, vx, vy, py, oy = game.get_state_tuple()
    state = discretize(bx, by, vx, vy, py, oy)
    action = agent.select_action(state)
    event = game.step(action, 1)
    bx, by, vx, vy, py, oy = game.get_state_tuple()
    next_state = discretize(bx, by, vx, vy, py, oy)
    agent.update(state, action, 0.0, next_state, game.done)
    if game.done:
        game.reset()
t6 = time.monotonic() - start
print(f"Full step:        {t6:.3f}s ({t6*1000:.1f}ms per 1000)")

print()
print("=" * 40)
sum_parts = t1 + t2*2 + t3 + t4
print(f"Sum of parts:     {sum_parts:.3f}s")
print(f"Full step:        {t6:.3f}s")
print(f"Overhead:         {t6 - sum_parts:.3f}s")
print("=" * 40)

print()
print("Done. Reset to run normal code.")
