"""
Presentation Visualizer — 3 Static Figures for ML Theory Defense
Generates:
  figures/viz1_greedy_collapse.png       — The Problem
  figures/viz2_cooperative_ml.png        — The ML Solution
  figures/viz3_attrition_recovery.png    — Attrition (Missile Shot Down → Model Adapts)

Run: python presentation_visualizer.py
"""

import os, sys, time
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── resolve imports ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from step01_kinematics_and_guidance import (
    MissileState, TargetState, G_ACCEL,
    step_kinematics, calculate_los_geometry, proportional_navigation_law,
)
from step02_swarm_graph_and_flocking import (
    compute_swarm_graph_laplacian, compute_flocking_acceleration,
)
from step03_gnn_target_allocation import SwarmTargetAllocationPolicy


def load_trained_policy():
    weights_path = os.path.join(BASE_DIR, "trained_swarm_policy.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Trained policy weights not found at {weights_path}. Run step04_train_mappo.py first."
        )
    policy = SwarmTargetAllocationPolicy(
        agent_feature_dim=4, target_feature_dim=5, max_targets=3, hidden_dim=64
    )
    policy.load_state_dict(torch.load(weights_path, weights_only=True))
    policy.eval()
    return policy

# ── palette ──────────────────────────────────────────────────────────────────
BG       = "#070d19"
CARD     = "#0f172a"
BORDER   = "#1e293b"
M_COLS   = ["#38bdf8", "#4ade80", "#f43f5e", "#fbbf24"]
T_COLS   = ["#ef4444", "#f97316", "#a855f7"]
CYAN     = "#38bdf8"
GREEN    = "#22c55e"
RED      = "#ef4444"
GOLD     = "#fbbf24"
MUTED    = "#64748b"
TEXT     = "#f1f5f9"

TARGET_NAMES = ["T0: SAM Radar (P=10)", "T1: Cmd Bunker (P=6)", "T2: Fuel Depot (P=4)"]

def make_missiles():
    return [
        MissileState(x=0,    y=0,    heading=0, velocity=500, max_lateral_accel=25*G_ACCEL),
        MissileState(x=-150, y=300,  heading=0, velocity=500, max_lateral_accel=25*G_ACCEL),
        MissileState(x=-150, y=-300, heading=0, velocity=500, max_lateral_accel=25*G_ACCEL),
        MissileState(x=-300, y=0,    heading=0, velocity=500, max_lateral_accel=25*G_ACCEL),
    ]

def make_targets():
    return [
        TargetState(0, 10000,  1000, 0, 30,  10),
        TargetState(1, 10000,  4000, 0, -20,  6),
        TargetState(2, 10000, -3000, 0,  15,  4),
    ]

def simulate(assignments, active_mask=None, dt=0.05, max_t=22.0,
             comm=12000, sep=200, leth=10):
    missiles  = make_missiles()
    targets   = make_targets()
    n         = len(missiles)
    active    = [True]*n if active_mask is None else list(active_mask)
    prev_r    = [float("inf")]*n

    hist_m  = [[] for _ in range(n)]
    hist_t  = [[] for _ in range(3)]
    hist_time, hist_fiedler, hist_sep, hist_g = [], [], [], [[] for _ in range(n)]
    hist_dist = [[] for _ in range(n)]
    intercept_events = []

    t = 0.0
    while t < max_t and any(active):
        for j,t_ in enumerate(targets):
            hist_t[j].append((t_.x, t_.y))

        living = [m for i,m in enumerate(missiles) if active[i]]
        if len(living)>=2:
            _, _, metrics = compute_swarm_graph_laplacian(living)
            fiedler = metrics.fiedler_value
            min_d = metrics.min_inter_agent_dist
        else:
            fiedler, min_d = 0.0, 0.0

        hist_time.append(t)
        hist_fiedler.append(fiedler)
        hist_sep.append(min_d)

        snapshot_active = list(active)
        new_m = []
        for i,m in enumerate(missiles):
            if len(hist_m[i]) == 0 or snapshot_active[i]:
                hist_m[i].append((m.x, m.y))
            if not snapshot_active[i]:
                hist_g[i].append(0.0)
                hist_dist[i].append(None)
                new_m.append(m); continue

            tgt = targets[assignments[i]]
            r, vc, los = calculate_los_geometry(m, tgt)
            hist_dist[i].append(r)

            if r <= leth or (vc<=0 and r<prev_r[i] and r<=15):
                active[i] = False
                intercept_events.append((t, m.x, m.y))
                hist_g[i].append(0.0)
                new_m.append(m); continue

            prev_r[i] = r
            a_pn  = proportional_navigation_law(4.0, vc, los, m.max_lateral_accel)
            a_flo = compute_flocking_acceleration(i, missiles, active_mask=snapshot_active)
            wf    = min(1.0, max(0.0, (r-2000)/4000))
            a_tot = max(-m.max_lateral_accel, min(m.max_lateral_accel, a_pn+wf*a_flo))
            hist_g[i].append(abs(a_tot)/G_ACCEL)
            new_m.append(step_kinematics(m, a_tot, dt))

        targets = [TargetState(t_.target_id, t_.x+t_.vx*dt, t_.y+t_.vy*dt,
                               t_.vx, t_.vy, t_.priority) for t_ in targets]
        missiles = new_m
        t += dt

    return dict(hist_m=hist_m, hist_t=hist_t, hist_time=hist_time,
                hist_fiedler=hist_fiedler, hist_sep=hist_sep,
                hist_g=hist_g, hist_dist=hist_dist,
                intercept_events=intercept_events)

def style_ax(ax, title="", xlabel="", ylabel="", col=CYAN):
    ax.set_facecolor(CARD)
    ax.set_title(title, color=col, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=8)
    ax.tick_params(colors=MUTED, labelsize=7)
    for sp in ax.spines.values(): sp.set_color(BORDER)
    ax.grid(True, linestyle="--", alpha=0.2, color=MUTED)

def draw_map(ax, data, assignments, active_mask, title, badge, badge_col, show_mesh=True):
    style_ax(ax, title=title, xlabel="Downrange X (m)", ylabel="Crossrange Y (m)", col=CYAN)
    for r in [2000,4000,6000,8000,10000]:
        ax.add_patch(mpatches.Circle((0,0), r, fill=False, edgecolor=BORDER, linestyle=":", lw=0.8))
        ax.text(r-300, 150, f"{r//1000}km", color=BORDER, fontsize=6.5)

    ax.set_xlim(-800, 11500)
    ax.set_ylim(-4800, 5400)

    for j, traj in enumerate(data["hist_t"]):
        if traj:
            tx,ty = traj[-1]
            ax.scatter(tx, ty, marker="X", s=160, color=T_COLS[j], edgecolors="white", lw=1.2, zorder=5)
            ax.text(tx+200, ty+150, TARGET_NAMES[j], color=T_COLS[j], fontsize=7.5, fontweight="bold")

    for i,traj in enumerate(data["hist_m"]):
        if not traj: continue
        xs,ys = zip(*traj)
        col = M_COLS[i]
        lbl = f"M{i}" + (" [DESTROYED]" if (active_mask and not active_mask[i]) else "")
        ax.plot(xs, ys, color=col, lw=1.8, alpha=0.85, zorder=3, label=lbl)
        ax.scatter(xs[-1], ys[-1], color=col, s=80, zorder=6, edgecolors="white", lw=1.0)
        ax.text(xs[-1]-300, ys[-1]+180, f"M{i}->T{assignments[i]}", color=col, fontsize=7.5, fontweight="bold")

    for (et, ex, ey) in data["intercept_events"]:
        ax.scatter(ex, ey, marker="*", s=300, color=GOLD, zorder=7, edgecolors="white", lw=0.8)

    if show_mesh:
        si = min(100, len(data["hist_m"][0])-1)
        pts = [(data["hist_m"][i][si], i) for i in range(4) if len(data["hist_m"][i])>si]
        for a in range(len(pts)):
            for b in range(a+1, len(pts)):
                (xa,ya),_ = pts[a]; (xb,yb),_ = pts[b]
                ax.plot([xa,xb],[ya,yb], color=CYAN, lw=0.9, linestyle="--", alpha=0.35)

    ax.text(0.5, 0.97, badge, transform=ax.transAxes, color=badge_col, fontsize=10,
            fontweight="bold", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD, edgecolor=badge_col, alpha=0.9))
    ax.legend(loc="lower left", fontsize=7, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

def draw_telemetry(axes, data):
    ax_sep, ax_fie, ax_g = axes
    T = data["hist_time"]

    style_ax(ax_sep, "Min Separation (m)", "Time (s)", "Distance (m)", GREEN)
    ax_sep.plot(T, data["hist_sep"], color=GREEN, lw=1.8)
    ax_sep.axhline(200, color=RED, lw=1.2, linestyle="--", label="200m Safety")
    ax_sep.legend(fontsize=7, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

    style_ax(ax_fie, "Graph Connectivity lambda_2", "Time (s)", "lambda_2", CYAN)
    ax_fie.plot(T, data["hist_fiedler"], color=CYAN, lw=1.8)
    ax_fie.axhline(0, color=RED, lw=0.8, linestyle="--")

    style_ax(ax_g, "G-Load per Missile", "Time (s)", "G-Force", GOLD)
    for i in range(4):
        g = data["hist_g"][i]
        if any(v>0 for v in g):
            ax_g.plot(T[:len(g)], g, color=M_COLS[i], lw=1.4, label=f"M{i}", alpha=0.85)
    ax_g.axhline(25, color=RED, lw=1.2, linestyle="--", label="25G Limit")
    ax_g.legend(fontsize=7, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)

def add_hud_panel(ax, data, assignments, title, active_mask=None):
    style_ax(ax, title, col=CYAN)
    ax.axis("off")

    sep_f  = data["hist_sep"][-1]  if data["hist_sep"]  else 0
    fie_f  = data["hist_fiedler"][-1] if data["hist_fiedler"] else 0
    t_f    = data["hist_time"][-1]    if data["hist_time"]   else 0
    n_int  = len(data["intercept_events"])
    peak_g = [max(g) if g else 0 for g in data["hist_g"]]

    assn = "  ".join([f"M{i}->T{assignments[i]}" for i in range(4)])
    dead = ""
    if active_mask:
        dd = [f"M{i}" for i in range(4) if not active_mask[i]]
        dead = ", ".join(dd) if dd else "None"
    else:
        dead = "None"

    snap = min(100, len(data["hist_time"])-1)
    dist_lines = ""
    for i in range(4):
        d = data["hist_dist"][i]
        if d and snap < len(d) and d[snap] is not None:
            dist_lines += f"  M{i}->T{assignments[i]}: {d[snap]/1000:.1f}km\n"

    lines = [
        ("ENGAGEMENT PARAMETERS", CYAN),
        (f"Duration       : {t_f:.1f}s", TEXT),
        (f"Hits           : {n_int}/3 targets", GREEN if n_int==3 else RED),
        (f"Speed          : 500 m/s (Mach 1.5)", TEXT),
        ("", TEXT),
        ("ML TARGET ASSIGNMENTS", CYAN),
        (assn, GOLD),
        ("", TEXT),
        ("DISTANCES @ t=5s", CYAN),
        (dist_lines.strip(), GREEN),
        ("", TEXT),
        ("REAL-TIME METRICS", CYAN),
        (f"Min Separation : {sep_f:.0f}m", TEXT),
        (f"Graph lambda_2 : {fie_f:.2f}", TEXT),
        (f"Peak G-Loads   :", TEXT),
        ("  ".join([f"M{i}:{peak_g[i]:.1f}G" for i in range(4)]), GOLD),
        ("", TEXT),
        ("ATTRITION", CYAN),
        (f"Destroyed      : {dead}", RED if "M" in dead else GREEN),
    ]

    y = 0.95
    for (line, col) in lines:
        bold = col == CYAN
        ax.text(0.05, y, line, transform=ax.transAxes, color=col,
                fontsize=8, fontweight="bold" if bold else "normal",
                va="top", fontfamily="monospace")
        y -= 0.052

# ── FIGURE 1: GREEDY COLLAPSE ────────────────────────────────────────────────
def make_fig1():
    print("[1/3] Simulating greedy collapse...")
    assign = [0,0,0,0]
    data   = simulate(assign)

    fig = plt.figure(figsize=(18, 9), dpi=140)
    fig.patch.set_facecolor(BG)
    fig.suptitle("VIZ 1 — THE PROBLEM: Greedy Homogeneous Collapse (No ML)",
                 color=RED, fontsize=13, fontweight="bold", y=0.98)

    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.04, right=0.97, top=0.93, bottom=0.06)

    draw_map(fig.add_subplot(gs[:, :2]), data, assign, None,
             "All 4 Missiles Attack T0", "OVERKILL — T1 & T2 Survive!", RED)
    draw_telemetry([fig.add_subplot(gs[0,2]), fig.add_subplot(gs[0,3]),
                    fig.add_subplot(gs[1,2])], data)
    add_hud_panel(fig.add_subplot(gs[1,3]), data, assign, "System Status")

    fig_dir = os.path.join(BASE_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, "viz1_greedy_collapse.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("   Saved figures/viz1_greedy_collapse.png")

# ── FIGURE 2: COOPERATIVE ML ─────────────────────────────────────────────────
def make_fig2():
    print("[2/3] Simulating cooperative ML bifurcation...")
    policy = load_trained_policy()
    missiles = make_missiles()
    targets = make_targets()
    adj, _, _ = compute_swarm_graph_laplacian(missiles)
    assign = policy.select_targets(missiles, targets, adj, greedy=True)
    data = simulate(assign)
    cov = len(set(assign))

    fig = plt.figure(figsize=(18, 9), dpi=140)
    fig.patch.set_facecolor(BG)
    fig.suptitle("VIZ 2 — THE ML SOLUTION: GAT-Trained Cooperative Bifurcation",
                 color=GREEN, fontsize=13, fontweight="bold", y=0.98)

    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.04, right=0.97, top=0.93, bottom=0.06)

    badge = f"{cov}/3 TARGETS COVERED — {assign}"
    draw_map(fig.add_subplot(gs[:, :2]), data, assign, None,
             "ML-Assigned Cooperative Bifurcation",
             badge, GREEN if cov == 3 else GOLD)
    draw_telemetry([fig.add_subplot(gs[0,2]), fig.add_subplot(gs[0,3]),
                    fig.add_subplot(gs[1,2])], data)
    add_hud_panel(fig.add_subplot(gs[1,3]), data, assign, "System Status")

    fig_dir = os.path.join(BASE_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, "viz2_cooperative_ml.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"   Saved figures/viz2_cooperative_ml.png (assign={assign})")

# ── FIGURE 3: ATTRITION RECOVERY ─────────────────────────────────────────────
def make_fig3():
    print("[3/3] Simulating mid-flight attrition recovery...")
    policy = load_trained_policy()
    missiles = make_missiles()
    targets = make_targets()

    adj_pre, _, _ = compute_swarm_graph_laplacian(missiles)
    assign_pre = policy.select_targets(missiles, targets, adj_pre, greedy=True)
    data_pre = simulate(assign_pre)

    active_mask = [True, False, True, True]
    survivor_indices = [i for i, a in enumerate(active_mask) if a]
    survivors = [missiles[i] for i in survivor_indices]
    adj_post, _, _ = compute_swarm_graph_laplacian(survivors)

    t0 = time.perf_counter()
    survivor_assign = policy.select_targets(survivors, targets, adj_post, greedy=True)
    realloc_ms = (time.perf_counter() - t0) * 1000.0

    assign_post = list(assign_pre)
    for k, m_idx in enumerate(survivor_indices):
        assign_post[m_idx] = survivor_assign[k]

    data_post = simulate(assign_post, active_mask=active_mask)

    pre_str = ", ".join(f"M{i}->T{assign_pre[i]}" for i in range(4))
    post_str = ", ".join(f"M{m_idx}->T{assign_post[m_idx]}" for m_idx in survivor_indices)
    post_cov = len(set(survivor_assign))

    fig = plt.figure(figsize=(18, 9), dpi=140)
    fig.patch.set_facecolor(BG)
    fig.suptitle(f"VIZ 3 — ATTRITION RECOVERY: M1 Destroyed → GAT Re-Allocates in {realloc_ms:.2f}ms",
                 color=GOLD, fontsize=12, fontweight="bold", y=0.98)

    gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.04, right=0.97, top=0.93, bottom=0.06)

    draw_map(fig.add_subplot(gs[0, :2]), data_pre, assign_pre, [True]*4,
             "BEFORE: N=4 Original Plan", f"N=4  [{pre_str}]", CYAN)
    draw_map(fig.add_subplot(gs[1, :2]), data_post, assign_post, active_mask,
             "AFTER: M1 Down — GAT Re-Allocates",
             f"N=3  [{post_str}] — {post_cov}/3 Covered", GOLD)
    draw_telemetry([fig.add_subplot(gs[0,2]), fig.add_subplot(gs[0,3]),
                    fig.add_subplot(gs[1,2])], data_post)
    add_hud_panel(fig.add_subplot(gs[1,3]), data_post, assign_post,
                  "Post-Attrition Status", active_mask)

    fig_dir = os.path.join(BASE_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, "viz3_attrition_recovery.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"   Saved figures/viz3_attrition_recovery.png (pre={assign_pre}, post_survivors={survivor_assign}, latency={realloc_ms:.2f}ms)")
    return {"assign_pre": assign_pre, "survivor_assign": survivor_assign, "realloc_ms": realloc_ms}

if __name__ == "__main__":
    print("=" * 55)
    print("  PRESENTATION VISUALIZER — Generating 3 Figures")
    print("=" * 55)
    make_fig1()
    make_fig2()
    make_fig3()
    print("=" * 55)
    print("  All 3 figures saved to figures/ directory.")
    print("=" * 55)
