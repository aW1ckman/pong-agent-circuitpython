"""
Q-Table Policy Divergence Analysis (standalone)

Runs analyze_opp_divergence() with verbose output.
Loads Q-table from file if available, otherwise requires
the agent to be passed in from REPL.

Usage: Rename to code.py, or from REPL:
  import analyze_qtable
"""
import gc

gc.collect()
print(f"Free memory: {gc.mem_free()}")

print("Loading modules...")
import config
from ulab import numpy as np
from agent import QLearningAgent, analyze_opp_divergence

agent = QLearningAgent()

gc.collect()
print(f"After init: {gc.mem_free()}")

# Try to load trained Q-table
from persistence import load_qtable
q_table = load_qtable()
if q_table is not None:
    agent.q_table = q_table
    print("Loaded trained Q-table")
else:
    print("No Q-table file found.")
    print("To analyze in-memory: run during training via DIVERGE output,")
    print("or enable filesystem writes to save qtable.npy first.")
    raise SystemExit

print()
print("=" * 50)
print("POLICY DIVERGENCE ANALYSIS: opponent_delta")
print("=" * 50)

d = analyze_opp_divergence(agent.q_table)

pct_visited = d['visited'] / max(1, d['total']) * 100
pct_divergent = d['divergent'] / max(1, d['visited']) * 100

print(f"Base states:         {d['total']}")
print(f"Visited base states: {d['visited']} ({pct_visited:.1f}%)")
print(f"Policy divergent:    {d['divergent']} ({pct_divergent:.1f}% of visited)")
print()

if d['divergent'] > 0:
    labels = ["UP", "STAY", "DOWN"]
    h = d['div_act']
    n_opp = config.OPPONENT_DELTA_BINS
    print("Action distribution in divergent states:")
    for opp in range(n_opp):
        opp_total = sum(h[opp * 3 + a] for a in range(3))
        parts = []
        for a in range(3):
            count = h[opp * 3 + a]
            pct = count / max(1, opp_total) * 100
            parts.append(f"{labels[a]}={count}({pct:.0f}%)")
        print(f"  opp_bin={opp}: {', '.join(parts)}")
    print()
    print("Different actions across bins = agent uses opponent position.")
else:
    print("No divergence found — opponent_delta is not influencing policy.")

print()
print("Done. Reset to run normal code.")
