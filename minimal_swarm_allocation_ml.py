"""
Minimal Machine Learning Core: Cooperative Target Allocation via GAT & Policy Gradients
Pure PyTorch implementation with zero external dependencies (no physics simulation bloat).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from typing import Optional, List

# -------------------------------------------------------------
# 1. MINIMAL GRAPH ATTENTION LAYER WITH RESIDUAL CONNECTION
# -------------------------------------------------------------
class SwarmGATLayer(nn.Module):
    """
    Graph Attention Layer with Residual Self-Connection to prevent GNN Over-Smoothing.
    Computes dynamic attention weights alpha_ij over communication neighbors.
    """
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.W_self = nn.Linear(in_dim, hidden_dim)
        self.W_neigh = nn.Linear(in_dim, hidden_dim, bias=False)
        self.attn = nn.Linear(2 * hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: (N, in_dim) - node features for N agents
        adj: (N, N) - communication adjacency matrix
        """
        N = x.size(0)
        h_self = self.W_self(x)      # (N, hidden_dim)
        h_neigh = self.W_neigh(x)    # (N, hidden_dim)

        # Pairwise attention scores between agents
        h_i = h_neigh.unsqueeze(1).repeat(1, N, 1)  # (N, N, hidden_dim)
        h_j = h_neigh.unsqueeze(0).repeat(N, 1, 1)  # (N, N, hidden_dim)
        scores = F.leaky_relu(self.attn(torch.cat([h_i, h_j], dim=-1)).squeeze(-1))

        # Mask non-connected agents (off-diagonal zeros)
        scores = scores.masked_fill(adj == 0, -1e9)
        alpha = F.softmax(scores, dim=-1)  # (N, N)

        # Aggregate neighbor context
        h_agg = torch.matmul(alpha, h_neigh)

        # Concatenate self-identity with swarm context (avoids over-smoothing)
        return torch.cat([h_self, h_agg], dim=-1)  # (N, 2 * hidden_dim)


# -------------------------------------------------------------
# 2. ACTOR POLICY NETWORK (Target Assignment Classifier)
# -------------------------------------------------------------
class SwarmPolicy(nn.Module):
    def __init__(self, in_dim: int = 5, hidden_dim: int = 32, num_targets: int = 3):
        super().__init__()
        self.gat = SwarmGATLayer(in_dim, hidden_dim)
        self.actor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_targets)
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        h = self.gat(x, adj)
        logits = self.actor(h)
        return Categorical(logits=logits)


# -------------------------------------------------------------
# 3. MULTI-OBJECTIVE REWARD FUNCTION
# -------------------------------------------------------------
def compute_reward(actions: torch.Tensor, target_priorities: torch.Tensor, distances: torch.Tensor, overkill_weight: float = 30.0) -> float:
    """
    Rewards hitting high-priority targets and full target coverage.
    Penalizes duplicate target assignments (overkill) and distance inefficiency.
    """
    N = actions.size(0)
    num_targets = target_priorities.size(0)
    
    unique_targets = torch.unique(actions)
    coverage_ratio = len(unique_targets) / num_targets
    
    # Priority reward
    priority_score = sum(target_priorities[t].item() for t in unique_targets)
    
    # Overkill penalty: penalty for every duplicate agent on the same target
    overkill_penalty = (N - len(unique_targets)) * overkill_weight
    
    # Proximity efficiency: reward agents attacking closer targets
    chosen_dist = distances[torch.arange(N), actions].sum().item()
    dist_bonus = (4.0 - chosen_dist) * 10.0
    
    return priority_score + (coverage_ratio * 50.0) - overkill_penalty + dist_bonus


# -------------------------------------------------------------
# 4. TRAINING DEMONSTRATION
# -------------------------------------------------------------
def train_minimal_swarm(epochs: int = 120, overkill_weight: float = 30.0, priorities: Optional[List[float]] = None):
    torch.manual_seed(42)
    num_agents = 4
    num_targets = 3

    if priorities is None:
        target_priorities = torch.tensor([10.0, 6.0, 6.0])
    else:
        target_priorities = torch.tensor(priorities)

    # Distance matrix between 4 missiles and 3 targets
    # Missile 0 is closest to T0 (0.2)
    # Missile 1 is closest to T1 (0.2)
    # Missile 2 is closest to T2 (0.2)
    # Missile 3 is close to T0 (0.3)
    distances = torch.tensor([
        [0.2, 0.8, 0.9],  # M0
        [0.8, 0.2, 0.9],  # M1
        [0.9, 0.8, 0.2],  # M2
        [0.3, 0.7, 0.8],  # M3
    ])

    # Agent features: [x, y, dist_T0, dist_T1, dist_T2]
    features = torch.tensor([
        [0.1, 0.2, 0.2, 0.8, 0.9],
        [0.2, 0.8, 0.8, 0.2, 0.9],
        [0.8, 0.1, 0.9, 0.8, 0.2],
        [0.5, 0.5, 0.3, 0.7, 0.8],
    ], dtype=torch.float32)

    # Ad-hoc mesh communication matrix (each agent talks to its neighbors)
    adj = torch.ones(num_agents, num_agents)

    policy = SwarmPolicy(in_dim=5, hidden_dim=32, num_targets=num_targets)
    optimizer = optim.Adam(policy.parameters(), lr=0.015)

    print("=================================================================")
    print("                SWARM TARGET ALLOCATION USING GAT                ")
    print("=================================================================\n")

    print("--- [1. BEFORE TRAINING: Initial Greedy / Overkill Policy] ---")
    with torch.no_grad():
        dist = policy(features, adj)
        init_actions = dist.probs.argmax(dim=-1)
        init_r = compute_reward(init_actions, target_priorities, distances, overkill_weight)
        init_covered = len(set(init_actions.tolist()))
        init_status = (
            "100% Target Coverage"
            if init_covered == num_targets
            else f"Collapsed / Incomplete ({init_covered}/{num_targets} targets covered)"
        )
        print(f"Target Assignments : {['T' + str(a.item()) for a in init_actions]}")
        print(f"Target Probabilities:\n{dist.probs.round(decimals=2)}")
        print(f"Team Reward        : {init_r:.2f} ({init_status})\n")

    # Batched Policy Gradient (REINFORCE with normalized advantages + entropy regularization)
    batch_size = 16
    entropy_coeff = 0.05
    for epoch in range(1, epochs + 1):
        dist = policy(features, adj)
        log_probs = []
        rewards = []
        last_actions = None
        for _ in range(batch_size):
            actions = dist.sample()
            log_probs.append(dist.log_prob(actions).sum())
            rewards.append(compute_reward(actions, target_priorities, distances, overkill_weight))
            last_actions = actions

        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        advantages = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
        log_probs_t = torch.stack(log_probs)
        entropy = dist.entropy().mean()

        loss = -(log_probs_t * advantages).mean() - entropy_coeff * entropy

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch in [20, 60, 100, epochs]:
            print(
                f"Epoch {epoch:3d} | Policy Loss: {loss.item():6.2f} | "
                f"Sampled: {['T' + str(a.item()) for a in last_actions]} | "
                f"Mean Reward: {rewards_t.mean().item():5.1f}"
            )

    print("\n--- [2. AFTER TRAINING: Learned Decentralized Cooperative Policy] ---")
    with torch.no_grad():
        final_dist = policy(features, adj)
        final_actions = final_dist.probs.argmax(dim=-1)
        final_r = compute_reward(final_actions, target_priorities, distances, overkill_weight)
        final_list = final_actions.tolist()
        covered = sorted(set(final_list))
        if len(covered) == num_targets:
            status_msg = f"Success: 100% Target Coverage ({len(covered)}/{num_targets} targets covered)"
        else:
            status_msg = f"Partial/Incomplete: {len(covered)}/{num_targets} targets covered"

        by_target = {
            t: [f"M{m}" for m, a in enumerate(final_list) if a == t]
            for t in range(num_targets)
        }
        summary_parts = [
            f"{', '.join(ms) if ms else 'None'} -> T{t}" for t, ms in by_target.items()
        ]
        print(f"Final Assignments  : {['T' + str(a) for a in final_list]}")
        print(f"Target Probabilities:\n{final_dist.probs.round(decimals=2)}")
        print(f"Team Reward        : {final_r:.2f} ({status_msg})")
        print(f"\nConclusion: {' | '.join(summary_parts)}.")
        print("=================================================================")

    # Generate Side-by-Side Visualization
    visualize_allocations(init_actions, final_actions)

def visualize_allocations(init_actions, final_actions):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    missile_coords = [(1.0, 3.5), (1.0, 2.5), (1.0, 1.5), (1.0, 0.5)]
    target_coords = [(8.0, 3.5), (8.0, 2.0), (8.0, 0.5)]
    target_names = ["Target 0 (Radar)", "Target 1 (Command)", "Target 2 (Fuel Depot)"]
    num_targets = len(target_coords)

    def make_badge(acts):
        covered = set(acts.tolist())
        missing = [f"T{t}" for t in range(num_targets) if t not in covered]
        if not missing:
            return "#22c55e", f"SUCCESS: {len(covered)}/{num_targets} Targets Covered"
        return "#ef4444", f"FAIL: {', '.join(missing)} Untouched"

    init_col, init_badge = make_badge(init_actions)
    final_col, final_badge = make_badge(final_actions)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=120)
    fig.patch.set_facecolor("#0b1120")

    for ax, acts, title, color_theme, badge in [
        (ax1, init_actions, "BEFORE TRAINING: Initial Policy", init_col, init_badge),
        (ax2, final_actions, "AFTER TRAINING: Learned GAT Policy", final_col, final_badge),
    ]:
        ax.set_facecolor("#0f172a")
        ax.set_xlim(-0.5, 9.5)
        ax.set_ylim(-0.5, 4.5)
        ax.set_title(title, color="#38bdf8", fontsize=12, fontweight="bold", pad=15)
        ax.grid(True, linestyle="--", alpha=0.2, color="#64748b")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values(): spine.set_color("#334155")

        # Plot Targets
        for t_idx, (tx, ty) in enumerate(target_coords):
            is_hit = t_idx in acts.tolist()
            t_col = "#38bdf8" if is_hit else "#64748b"
            ax.scatter(tx, ty, marker="s", s=300, color=t_col, edgecolors="white", lw=1.5, zorder=5)
            ax.text(tx + 0.3, ty, target_names[t_idx], color="#f8fafc", fontsize=9, va="center", fontweight="bold")

        # Plot Missiles and Assignment Arrows
        m_colors = ["#38bdf8", "#4ade80", "#fbbf24", "#f43f5e"]
        for m_idx, (mx, my) in enumerate(missile_coords):
            assigned_t = acts[m_idx].item()
            tx, ty = target_coords[assigned_t]
            ax.scatter(mx, my, marker=">", s=250, color=m_colors[m_idx], edgecolors="white", lw=1.5, zorder=5)
            ax.text(mx - 0.9, my, f"M{m_idx}", color=m_colors[m_idx], fontsize=10, va="center", fontweight="bold")
            ax.annotate("", xy=(tx - 0.2, ty), xytext=(mx + 0.3, my),
                        arrowprops=dict(arrowstyle="->", color=m_colors[m_idx], lw=2.2, linestyle="--"))

        ax.text(4.5, 4.1, badge, color=color_theme, fontsize=11, fontweight="bold",
                ha="center", bbox=dict(boxstyle="round,pad=0.4", facecolor="#1e293b", edgecolor=color_theme))

    plt.tight_layout()
    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_path = os.path.join(fig_dir, "minimal_allocation_visual.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Visualization Saved] -> {out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Minimal GAT Target Allocation with Parameter Controls")
    parser.add_argument("--overkill", type=float, default=30.0,
                        help="Penalty weight for duplicate target assignment (set 0.0 for greedy collapse, 30.0 for cooperation)")
    parser.add_argument("--priorities", type=float, nargs=3, default=[10.0, 6.0, 6.0],
                        help="Priorities for targets T0, T1, T2 (e.g. 10.0 6.0 6.0)")
    parser.add_argument("--epochs", type=int, default=120, help="Number of training epochs")
    args = parser.parse_args()

    train_minimal_swarm(epochs=args.epochs, overkill_weight=args.overkill, priorities=args.priorities)

