"""
Generates a crisp, dark-themed terminal console output image for the PowerPoint deck
by capturing the real stdout of minimal_swarm_allocation_ml.py.
File: generate_terminal_card.py
"""
import os
import sys
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_terminal_image():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(base_dir, "minimal_swarm_allocation_ml.py")
    proc = subprocess.run(
        [sys.executable, script_path],
        cwd=base_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    terminal_text = proc.stdout.strip()

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
    fig.patch.set_facecolor("#030712")
    ax.set_facecolor("#0a0f1d")

    # Remove all axes
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#1e293b")

    # Terminal header bar
    header_rect = plt.Rectangle((0, 0.92), 1, 0.08, transform=ax.transAxes, color="#0f172a", zorder=2)
    ax.add_patch(header_rect)

    # Mac/Linux style window buttons
    ax.scatter([0.025, 0.045, 0.065], [0.96, 0.96, 0.96], color=["#ef4444", "#f59e0b", "#10b981"], s=45, transform=ax.transAxes, zorder=3)
    ax.text(0.5, 0.96, "python minimal_swarm_allocation_ml.py", color="#94a3b8", fontsize=10,
            family="monospace", ha="center", va="center", transform=ax.transAxes, zorder=3)

    ax.text(0.03, 0.88, terminal_text, color="#38bdf8", fontsize=7.6, family="monospace",
            va="top", transform=ax.transAxes, linespacing=1.22)

    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_file = os.path.join(fig_dir, "terminal_training_output.png")
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Generated terminal image: {out_file}")


if __name__ == "__main__":
    generate_terminal_image()
