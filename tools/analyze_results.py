"""
Experiment Results Analysis for Q-Learning Pong Dissertation

Parses all V5 log files, generates publication-quality charts and
statistical analysis. Outputs PNG charts to results/ directory.

Usage:
    python tools/analyze_results.py
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────

LOGS_DIR = Path(__file__).parent.parent / "logs"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Episode at which to compare all conditions (must be a LOG_INTERVAL multiple)
COMPARE_EPISODE = 5000

# Condition metadata: number → (label, color, linestyle)
CONDITIONS = {
    1: ("Static 0.1",         "#1f77b4", "-"),
    2: ("Static 0.2",         "#2ca02c", "-"),
    3: ("Decay 0.2>0.01",     "#d62728", "-"),
    4: ("Decay 0.1>0.01",     "#ff7f0e", "-"),
    5: ("Staged 0.2>0.01",    "#9467bd", "-"),
    6: ("Reverse 0.01>0.2",   "#8c564b", "--"),
    7: ("Static 0.01",        "#7f7f7f", "-"),
}

# Plot style
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.fontsize": 9,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
})


# ── Parsing ────────────────────────────────────────────────────

def parse_log_file(filepath):
    """Parse a single log file. Returns dict with CSV rows, HIST, OPP_ACT, DIVERGE data."""
    csv_rows = []
    diverge_rows = []
    opp_act_rows = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            # Reset on training start (handles stale data from previous runs in same log)
            if "--- TRAINING LOG ---" in line:
                csv_rows = []
                diverge_rows = []
                opp_act_rows = []
                continue
            line = line.strip()

            # CSV data line: starts with MM:SS,episode,...
            m = re.match(
                r"(\d+:\d+),(\d+),([\d.]+),([\d.]+),([+\-]?[\d.]+),(\d+),"
                r"(\d+),(\d+),(\d+),([\d.]+),([\d.]+)",
                line,
            )
            if m:
                csv_rows.append({
                    "time": m.group(1),
                    "episode": int(m.group(2)),
                    "epsilon": float(m.group(3)),
                    "reward_hit": float(m.group(4)),
                    "reward": float(m.group(5)),
                    "frames": int(m.group(6)),
                    "wins": int(m.group(7)),
                    "losses": int(m.group(8)),
                    "draws": int(m.group(9)),
                    "win_rate": float(m.group(10)),
                    "coverage": float(m.group(11)),
                })
                continue

            # DIVERGE line
            dm = re.match(
                r"DIVERGE,visited:(\d+)/(\d+),divergent:(\d+)\(([\d.]+)%\),"
                r"0:(\d+)\|(\d+)\|(\d+),1:(\d+)\|(\d+)\|(\d+),2:(\d+)\|(\d+)\|(\d+)",
                line,
            )
            if dm:
                diverge_rows.append({
                    "visited": int(dm.group(1)),
                    "total": int(dm.group(2)),
                    "divergent": int(dm.group(3)),
                    "diverge_pct": float(dm.group(4)),
                    "actions": [int(dm.group(i)) for i in range(5, 14)],
                })
                continue

            # OPP_ACT line
            om = re.match(
                r"OPP_ACT,0:(\d+)\|(\d+)\|(\d+),1:(\d+)\|(\d+)\|(\d+),2:(\d+)\|(\d+)\|(\d+)",
                line,
            )
            if om:
                opp_act_rows.append([int(om.group(i)) for i in range(1, 10)])
                continue

    return {
        "csv": csv_rows,
        "diverge": diverge_rows,
        "opp_act": opp_act_rows,
    }


def load_all_logs():
    """Load all v5 log files, grouped by condition and run."""
    data = {}  # {condition: {run: parsed_data}}

    for f in sorted(LOGS_DIR.glob("*v5-C*-R*.log")):
        m = re.search(r"v5-C(\d+)-R(\d+)", f.name)
        if not m:
            continue
        cond = int(m.group(1))
        run = int(m.group(2))

        if cond not in data:
            data[cond] = {}
        data[cond][run] = parse_log_file(f)

    return data


# ── Data Extraction Helpers ────────────────────────────────────

def get_win_rate_series(run_data):
    """Extract (episodes, win_rates) arrays from a single run."""
    episodes = [r["episode"] for r in run_data["csv"]]
    win_rates = [r["win_rate"] for r in run_data["csv"]]
    return np.array(episodes), np.array(win_rates)


def get_reward_hit_series(run_data):
    """Extract (episodes, reward_hit) arrays from a single run."""
    episodes = [r["episode"] for r in run_data["csv"]]
    reward_hit = [r["reward_hit"] for r in run_data["csv"]]
    return np.array(episodes), np.array(reward_hit)


def interpolate_to_common_episodes(all_data, field="win_rate", max_ep=5000, step=50):
    """Interpolate all runs to common episode grid for averaging."""
    common_eps = np.arange(step, max_ep + 1, step)
    results = {}  # {condition: array of shape (n_runs, n_points)}

    for cond, runs in all_data.items():
        run_arrays = []
        for run_id, run_data in sorted(runs.items()):
            eps = np.array([r["episode"] for r in run_data["csv"]])
            vals = np.array([r[field] for r in run_data["csv"]])
            # Interpolate to common grid, clipping to available range
            interp_vals = np.interp(common_eps, eps, vals,
                                     left=np.nan, right=np.nan)
            run_arrays.append(interp_vals)
        results[cond] = np.array(run_arrays)

    return common_eps, results


def get_row_at_episode(run_data, target_ep):
    """Get the CSV row closest to (but not exceeding) target_ep. Returns None if not reached."""
    best = None
    for r in run_data["csv"]:
        if r["episode"] <= target_ep:
            best = r
        else:
            break
    # Only return if we actually reached the target episode
    if best is not None and best["episode"] >= target_ep:
        return best
    # Also accept if within one LOG_INTERVAL (50) of target
    if best is not None and best["episode"] >= target_ep - 50:
        return best
    return None


def get_diverge_at_episode(run_data, target_ep):
    """Get DIVERGE data at or just before target_ep. DIVERGE fires every 1000 eps."""
    best = None
    for i, d in enumerate(run_data["diverge"]):
        ep = (i + 1) * 1000
        if ep <= target_ep:
            best = d
    return best


def get_win_rates_at_episode(all_data, target_ep=None):
    """Get win rate at target episode from each run."""
    if target_ep is None:
        target_ep = COMPARE_EPISODE
    results = {}
    for cond, runs in all_data.items():
        rates = []
        for run_id, run_data in sorted(runs.items()):
            row = get_row_at_episode(run_data, target_ep)
            if row is not None:
                rates.append(row["win_rate"])
        results[cond] = np.array(rates)
    return results


def get_coverage_at_episode(all_data, target_ep=None):
    """Get coverage at target episode from each run."""
    if target_ep is None:
        target_ep = COMPARE_EPISODE
    results = {}
    for cond, runs in all_data.items():
        covs = []
        for run_id, run_data in sorted(runs.items()):
            row = get_row_at_episode(run_data, target_ep)
            if row is not None:
                covs.append(row["coverage"])
        results[cond] = np.array(covs)
    return results


def get_diverge_at_ep(all_data, target_ep=None):
    """Get divergence % at target episode from each run."""
    if target_ep is None:
        target_ep = COMPARE_EPISODE
    results = {}
    for cond, runs in all_data.items():
        divs = []
        for run_id, run_data in sorted(runs.items()):
            d = get_diverge_at_episode(run_data, target_ep)
            if d is not None:
                divs.append(d["diverge_pct"])
        results[cond] = np.array(divs)
    return results


def get_cumulative_opp_act(all_data):
    """Sum all OPP_ACT rows per condition into a 3x3 matrix (opp_bin x action)."""
    results = {}
    for cond, runs in all_data.items():
        total = np.zeros((3, 3))
        for run_id, run_data in sorted(runs.items()):
            for row in run_data["opp_act"]:
                for opp_bin in range(3):
                    for act in range(3):
                        total[opp_bin, act] += row[opp_bin * 3 + act]
        # Normalize each row to percentages
        row_sums = total.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        results[cond] = total / row_sums * 100
    return results


# ── Chart Generation ───────────────────────────────────────────

def plot_win_rate_over_time(all_data):
    """Win rate over episodes with confidence bands per condition."""
    common_eps, interp = interpolate_to_common_episodes(all_data, "win_rate")

    fig, ax = plt.subplots(figsize=(12, 7))

    # Sort conditions by final average for legend ordering
    order = sorted(interp.keys(),
                   key=lambda c: np.nanmean(interp[c][:, -10:]) if interp[c].shape[1] > 10 else 0,
                   reverse=True)

    for cond in order:
        arr = interp[cond]
        label, color, ls = CONDITIONS[cond]
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        n = np.sum(~np.isnan(arr), axis=0)
        se = std / np.sqrt(np.maximum(n, 1))

        valid = ~np.isnan(mean)
        ax.plot(common_eps[valid], mean[valid], color=color, ls=ls, lw=2, label=label)
        ax.fill_between(common_eps[valid], (mean - se)[valid], (mean + se)[valid],
                        color=color, alpha=0.15)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("Win Rate Over Training — All Conditions (mean +/- SE, n=5 runs)")
    ax.legend(loc="upper left")
    ax.set_xlim(0, common_eps[-1])
    ax.set_ylim(0, 55)

    fig.savefig(RESULTS_DIR / "win_rate_over_time.png")
    plt.close(fig)
    print("  Saved: win_rate_over_time.png")


def plot_win_rate_over_time_grouped(all_data):
    """Two subplots: static conditions vs scheduled conditions."""
    common_eps, interp = interpolate_to_common_episodes(all_data, "win_rate")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    static_conds = [1, 2, 7]
    sched_conds = [3, 4, 5, 6]

    for ax, conds, title in [
        (ax1, static_conds, "Static Conditions"),
        (ax2, sched_conds, "Scheduled Conditions"),
    ]:
        for cond in conds:
            if cond not in interp:
                continue
            arr = interp[cond]
            label, color, ls = CONDITIONS[cond]
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)
            n = np.sum(~np.isnan(arr), axis=0)
            se = std / np.sqrt(np.maximum(n, 1))
            valid = ~np.isnan(mean)

            ax.plot(common_eps[valid], mean[valid], color=color, ls=ls, lw=2, label=label)
            ax.fill_between(common_eps[valid], (mean - se)[valid], (mean + se)[valid],
                            color=color, alpha=0.15)

        ax.set_xlabel("Episode")
        ax.set_title(title)
        ax.legend(loc="upper left")
        ax.set_xlim(0, common_eps[-1])
        ax.set_ylim(0, 55)
        ax.grid(True, alpha=0.3)

    ax1.set_ylabel("Win Rate (%)")

    fig.suptitle("Win Rate Over Training — Static vs Scheduled", fontsize=13)
    fig.savefig(RESULTS_DIR / "win_rate_grouped.png")
    plt.close(fig)
    print("  Saved: win_rate_grouped.png")


def plot_final_win_rate_bar(all_data):
    """Bar chart of final win rates with error bars."""
    final = get_win_rates_at_episode(all_data)

    # Order: static group, then scheduled group
    order = [7, 1, 2, 6, 4, 3, 5]
    order = [c for c in order if c in final]

    labels = [CONDITIONS[c][0] for c in order]
    means = [np.mean(final[c]) for c in order]
    stds = [np.std(final[c]) for c in order]
    colors = [CONDITIONS[c][1] for c in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(order))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black",
                  linewidth=0.5, alpha=0.85)

    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.5,
                f"{mean:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(f"Win Rate at Ep {COMPARE_EPISODE} (%)")
    ax.set_title(f"Win Rate at Episode {COMPARE_EPISODE} by Condition (mean +/- SD, n=5 runs)")
    ax.set_ylim(0, 55)

    # Add group separator
    ax.axvline(x=2.5, color="gray", ls=":", alpha=0.5)
    ax.text(1.0, 52, "Static", ha="center", fontsize=10, color="gray")
    ax.text(4.5, 52, "Scheduled", ha="center", fontsize=10, color="gray")

    fig.savefig(RESULTS_DIR / f"win_rate_ep{COMPARE_EPISODE}_bar.png")
    plt.close(fig)
    print(f"  Saved: win_rate_ep{COMPARE_EPISODE}_bar.png")


def plot_reward_hit_curves(all_data):
    """Show how reward_hit evolves over episodes for each condition."""
    fig, ax = plt.subplots(figsize=(10, 5))

    # Just plot one run per condition (they're all deterministic schedules)
    for cond in [1, 2, 7, 3, 4, 5, 6]:
        if cond not in all_data or not all_data[cond]:
            continue
        first_run = sorted(all_data[cond].keys())[0]
        eps, rh = get_reward_hit_series(all_data[cond][first_run])
        label, color, ls = CONDITIONS[cond]
        ax.plot(eps, rh, color=color, ls=ls, lw=2, label=label)

    ax.set_xlabel("Episode")
    ax.set_ylabel("REWARD_HIT Value")
    ax.set_title("Reward Hit Schedule Over Training")
    ax.legend(loc="upper right")
    ax.set_xlim(0)
    ax.set_ylim(-0.01, 0.25)

    fig.savefig(RESULTS_DIR / "reward_hit_curves.png")
    plt.close(fig)
    print("  Saved: reward_hit_curves.png")


def plot_coverage_bar(all_data):
    """Bar chart of final coverage with error bars."""
    final = get_coverage_at_episode(all_data)

    order = [7, 1, 2, 6, 4, 3, 5]
    order = [c for c in order if c in final]

    labels = [CONDITIONS[c][0] for c in order]
    means = [np.mean(final[c]) for c in order]
    stds = [np.std(final[c]) for c in order]
    colors = [CONDITIONS[c][1] for c in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(order))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black",
                  linewidth=0.5, alpha=0.85)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.2,
                f"{mean:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("State-Action Coverage (%)")
    ax.set_title(f"State-Action Coverage at Episode {COMPARE_EPISODE} by Condition (mean +/- SD, n=5 runs)")
    ax.set_ylim(0, 50)

    ax.axvline(x=2.5, color="gray", ls=":", alpha=0.5)

    fig.savefig(RESULTS_DIR / "coverage_bar.png")
    plt.close(fig)
    print("  Saved: coverage_bar.png")


def plot_divergence_over_time(all_data):
    """Plot policy divergence % over episodes for conditions that have DIVERGE data."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for cond in sorted(all_data.keys()):
        all_eps = []
        all_divs = []
        for run_id, run_data in sorted(all_data[cond].items()):
            if not run_data["diverge"]:
                continue
            # DIVERGE fires every 1000 episodes
            for i, d in enumerate(run_data["diverge"]):
                ep = (i + 1) * 1000
                all_eps.append(ep)
                all_divs.append(d["diverge_pct"])

        if not all_eps:
            continue

        # Group by episode and average
        eps_unique = sorted(set(all_eps))
        means = []
        for ep in eps_unique:
            vals = [d for e, d in zip(all_eps, all_divs) if e == ep]
            means.append(np.mean(vals))

        label, color, ls = CONDITIONS[cond]
        ax.plot(eps_unique, means, color=color, ls=ls, lw=2, marker="o",
                markersize=4, label=label)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Policy Divergence (%)")
    ax.set_title("Policy Divergence Across Opponent Bins Over Training (mean of 5 runs)")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 80)

    fig.savefig(RESULTS_DIR / "divergence_over_time.png")
    plt.close(fig)
    print("  Saved: divergence_over_time.png")


def plot_divergence_bar(all_data):
    """Bar chart of final divergence % per condition."""
    final = get_diverge_at_ep(all_data)

    order = [7, 1, 2, 6, 4, 3, 5]
    order = [c for c in order if c in final and len(final[c]) > 0]

    labels = [CONDITIONS[c][0] for c in order]
    means = [np.mean(final[c]) for c in order]
    stds = [np.std(final[c]) for c in order]
    colors = [CONDITIONS[c][1] for c in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(order))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor="black",
                  linewidth=0.5, alpha=0.85)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.5,
                f"{mean:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Policy Divergence (%)")
    ax.set_title(f"Policy Divergence at Episode {COMPARE_EPISODE} by Condition (mean +/- SD)")
    ax.set_ylim(0, 80)

    ax.axvline(x=2.5, color="gray", ls=":", alpha=0.5)

    fig.savefig(RESULTS_DIR / "divergence_bar.png")
    plt.close(fig)
    print("  Saved: divergence_bar.png")


def plot_opp_act_heatmaps(all_data):
    """Heatmaps showing action distribution per opponent bin for each condition."""
    opp_acts = get_cumulative_opp_act(all_data)

    order = [1, 2, 7, 3, 4, 5, 6]
    order = [c for c in order if c in opp_acts]
    n = len(order)

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    opp_labels = ["Above", "Aligned", "Below"]
    act_labels = ["UP", "STAY", "DOWN"]

    for ax, cond in zip(axes, order):
        mat = opp_acts[cond]
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=60, aspect="auto")

        ax.set_xticks(range(3))
        ax.set_xticklabels(act_labels, fontsize=9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(opp_labels if cond == order[0] else [], fontsize=9)
        ax.set_title(CONDITIONS[cond][0], fontsize=10)

        # Annotate cells
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center",
                        fontsize=8, color="black" if mat[i, j] < 40 else "white")

    if order[0] == order[0]:
        axes[0].set_ylabel("Opponent Position")

    fig.suptitle("Action Distribution by Opponent Position (%)", fontsize=13)
    fig.colorbar(im, ax=axes, shrink=0.8, label="% of actions")
    fig.savefig(RESULTS_DIR / "opp_act_heatmaps.png")
    plt.close(fig)
    print("  Saved: opp_act_heatmaps.png")


def plot_individual_runs(all_data):
    """Spaghetti plot showing all individual runs per condition."""
    fig, ax = plt.subplots(figsize=(12, 7))

    for cond in sorted(all_data.keys()):
        label, color, ls = CONDITIONS[cond]
        for i, (run_id, run_data) in enumerate(sorted(all_data[cond].items())):
            eps, wr = get_win_rate_series(run_data)
            ax.plot(eps, wr, color=color, alpha=0.4, lw=0.8,
                    label=label if i == 0 else None)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("All Individual Runs (5 per condition)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 55)

    fig.savefig(RESULTS_DIR / "individual_runs.png")
    plt.close(fig)
    print("  Saved: individual_runs.png")


# ── Statistical Analysis ───────────────────────────────────────

def run_statistical_tests(all_data):
    """Run pairwise statistical tests between conditions."""
    final = get_win_rates_at_episode(all_data)

    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS")
    print("=" * 70)

    # Summary table
    print(f"\nWin Rate at Episode {COMPARE_EPISODE}:")
    print(f"{'Condition':<22} {'Mean':>7} {'SD':>7} {'Min':>7} {'Max':>7} {'n':>3}")
    print("-" * 55)
    for cond in [7, 1, 2, 6, 4, 3, 5]:
        if cond not in final:
            continue
        vals = final[cond]
        label = CONDITIONS[cond][0]
        print(f"{label:<22} {np.mean(vals):>6.1f}% {np.std(vals):>6.1f}% "
              f"{np.min(vals):>6.1f}% {np.max(vals):>6.1f}% {len(vals):>3}")

    # Key pairwise comparisons
    comparisons = [
        (5, 1, "Staged vs Static 0.1 (best scheduled vs baseline)"),
        (5, 2, "Staged vs Static 0.2 (schedule vs same starting value)"),
        (3, 2, "Decay 0.2 vs Static 0.2 (decay effect, same start)"),
        (3, 4, "Decay 0.2 vs Decay 0.1 (starting value effect in decay)"),
        (5, 3, "Staged vs Decay 0.2 (sharp vs gradual transition)"),
        (3, 6, "Decay vs Reverse (high>low vs low>high)"),
        (1, 7, "Static 0.1 vs Static 0.01 (hit reward magnitude)"),
    ]

    print("\nPairwise Comparisons (Mann-Whitney U test):")
    print(f"{'Comparison':<55} {'U':>8} {'p-value':>10} {'Effect':>8} {'Sig':>5}")
    print("-" * 90)

    for c1, c2, desc in comparisons:
        if c1 not in final or c2 not in final:
            continue
        v1, v2 = final[c1], final[c2]
        u_stat, p_value = stats.mannwhitneyu(v1, v2, alternative="two-sided")

        # Effect size (rank-biserial correlation)
        n1, n2 = len(v1), len(v2)
        effect = 1 - (2 * u_stat) / (n1 * n2)

        sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
        print(f"{desc:<55} {u_stat:>8.1f} {p_value:>10.4f} {effect:>+7.3f} {sig:>5}")

    print("\nSignificance: * p<0.05, ** p<0.01, *** p<0.001, ns = not significant")
    print("Effect size: rank-biserial correlation (positive = first condition higher)")

    # Group comparison: scheduled vs static
    scheduled = np.concatenate([final[c] for c in [3, 4, 5] if c in final])
    static = np.concatenate([final[c] for c in [1, 2, 7] if c in final])

    if len(scheduled) > 0 and len(static) > 0:
        u, p = stats.mannwhitneyu(scheduled, static, alternative="greater")
        print(f"\nGroup test — Scheduled (C3+C4+C5) vs Static (C1+C2+C7):")
        print(f"  Scheduled mean: {np.mean(scheduled):.1f}% (n={len(scheduled)})")
        print(f"  Static mean:    {np.mean(static):.1f}% (n={len(static)})")
        print(f"  Mann-Whitney U={u:.1f}, p={p:.6f} (one-sided, scheduled > static)")

    # Save to file
    with open(RESULTS_DIR / "statistical_analysis.txt", "w") as f:
        import io, contextlib
        # Re-run with output captured
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            # Repeat the print statements (simpler than refactoring)
            print("STATISTICAL ANALYSIS — Q-Learning Pong Reward Scheduling")
            print("=" * 70)
            print(f"\nWin Rate at Episode {COMPARE_EPISODE}:")
            print(f"{'Condition':<22} {'Mean':>7} {'SD':>7} {'Min':>7} {'Max':>7} {'n':>3}")
            print("-" * 55)
            for cond in [7, 1, 2, 6, 4, 3, 5]:
                if cond not in final:
                    continue
                vals = final[cond]
                label = CONDITIONS[cond][0]
                print(f"{label:<22} {np.mean(vals):>6.1f}% {np.std(vals):>6.1f}% "
                      f"{np.min(vals):>6.1f}% {np.max(vals):>6.1f}% {len(vals):>3}")

            print(f"\nPairwise Comparisons (Mann-Whitney U test):")
            print(f"{'Comparison':<55} {'U':>8} {'p-value':>10} {'Effect':>8} {'Sig':>5}")
            print("-" * 90)
            for c1, c2, desc in comparisons:
                if c1 not in final or c2 not in final:
                    continue
                v1, v2 = final[c1], final[c2]
                u_stat, p_value = stats.mannwhitneyu(v1, v2, alternative="two-sided")
                n1, n2 = len(v1), len(v2)
                effect = 1 - (2 * u_stat) / (n1 * n2)
                sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
                print(f"{desc:<55} {u_stat:>8.1f} {p_value:>10.4f} {effect:>+7.3f} {sig:>5}")

            print("\nSignificance: * p<0.05, ** p<0.01, *** p<0.001, ns = not significant")
            print("Effect size: rank-biserial correlation (positive = first condition higher)")

            if len(scheduled) > 0 and len(static) > 0:
                u, p = stats.mannwhitneyu(scheduled, static, alternative="greater")
                print(f"\nGroup test — Scheduled (C3+C4+C5) vs Static (C1+C2+C7):")
                print(f"  Scheduled mean: {np.mean(scheduled):.1f}% (n={len(scheduled)})")
                print(f"  Static mean:    {np.mean(static):.1f}% (n={len(static)})")
                print(f"  Mann-Whitney U={u:.1f}, p={p:.6f} (one-sided, scheduled > static)")

        f.write(buf.getvalue())

    print("  Saved: statistical_analysis.txt")


# ── Main ───────────────────────────────────────────────────────

def main():
    print("Loading log files...")
    all_data = load_all_logs()

    for cond in sorted(all_data.keys()):
        n_runs = len(all_data[cond])
        label = CONDITIONS.get(cond, (f"C{cond}", "", ""))[0]
        print(f"  C{cond} ({label}): {n_runs} runs")

    print(f"\nGenerating charts in {RESULTS_DIR}/...")

    plot_win_rate_over_time(all_data)
    plot_win_rate_over_time_grouped(all_data)
    plot_final_win_rate_bar(all_data)
    plot_reward_hit_curves(all_data)
    plot_coverage_bar(all_data)
    plot_divergence_over_time(all_data)
    plot_divergence_bar(all_data)
    plot_opp_act_heatmaps(all_data)
    plot_individual_runs(all_data)

    run_statistical_tests(all_data)

    print(f"\nDone! All results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
