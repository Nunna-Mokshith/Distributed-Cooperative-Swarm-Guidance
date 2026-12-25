"""
Distributed Cooperative Swarm Guidance (DCSG)
Module 4: Multi-Agent Reinforcement Learning (PPO) Training Engine
File: 01_applied_ml/distributed_swarm_guidance/step04_train_mappo.py

Candidate: Nunna Mokshith (Robotics & AI)
Core Concept:
- Multi-Agent PPO with Centralized Training and Decentralized Execution (CTDE)
- Multi-objective reward shaping: (Target coverage + Priority weighting - Overkill penalty - Collision risk)
- Trains the Graph Attention Network (GAT) to dynamically allocate targets across the swarm
"""

from typing import List, Tuple, Dict
import math
import os
import random
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from step01_kinematics_and_guidance import MissileState, TargetState, G_ACCEL
from step02_swarm_graph_and_flocking import compute_swarm_graph_laplacian, simulate_cooperative_swarm_salvo
from step03_gnn_target_allocation import SwarmTargetAllocationPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MAPPOTrainer")


class SwarmEngagementEnvironment:
    """
    Simulation environment for training the GNN tactical allocation policy.
    Generates varied tactical scenarios with moving targets and evaluates team performance.
    """
    def __init__(self, num_missiles: int = 4, num_targets: int = 3):
        self.num_missiles = num_missiles
        self.num_targets = num_targets

    def reset(self) -> Tuple[List[MissileState], List[TargetState]]:
        """Generates a randomized tactical engagement scenario."""
        # 1. Swarm launch with slight dispersion
        missiles = []
        for i in range(self.num_missiles):
            offset_y = (i - (self.num_missiles - 1) / 2.0) * 300.0 + random.uniform(-50.0, 50.0)
            offset_x = -abs(offset_y) * 0.5 + random.uniform(-20.0, 20.0)
            missiles.append(
                MissileState(
                    x=offset_x,
                    y=offset_y,
                    heading=random.uniform(-0.05, 0.05),
                    velocity=500.0,
                    max_lateral_accel=25.0 * G_ACCEL,
                )
            )

        # 2. Hostile Targets 9-12 km downrange
        targets = []
        priorities = [10.0, 6.0, 4.0]
        y_positions = [1000.0, 4000.0, -3500.0]

        for j in range(self.num_targets):
            t_x = random.uniform(9500.0, 11000.0)
            t_y = y_positions[j] + random.uniform(-500.0, 500.0)
            vy = random.uniform(-25.0, 25.0)
            targets.append(
                TargetState(
                    target_id=j,
                    x=t_x,
                    y=t_y,
                    vx=0.0,
                    vy=vy,
                    priority=priorities[j],
                )
            )

        return missiles, targets

    def evaluate_allocation(
        self,
        missiles: List[MissileState],
        targets: List[TargetState],
        assignments: List[int],
        run_physics: bool = True,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Computes the tactical reward for a given assignment across the swarm.

        Reward Components:
        - Target Coverage: Reward each unique target assigned (+60 normalized by target count)
        - Priority Weighting: Bonus for assigning missiles to high-priority targets
        - Overkill Penalty: Severe penalty for leaving targets uncovered
        - Distance Efficiency: Slight preference for shorter cumulative slant ranges
        - Physical Intercept Simulation (optional for fast training): Reward confirmed intercepts
        """
        # Count allocations per target
        target_counts = {t.target_id: 0 for t in targets}
        for a in assignments:
            if a in target_counts:
                target_counts[a] += 1

        # 1. Coverage reward
        num_covered = sum(1 for count in target_counts.values() if count > 0)
        r_coverage = (num_covered / self.num_targets) * 60.0

        # 2. Priority alignment reward
        r_priority = 0.0
        for t in targets:
            count = target_counts[t.target_id]
            if count == 1:
                r_priority += t.priority * 3.0
            elif count == 2 and t.priority >= 8.0:
                # High priority SAM justifies a 2-missile salvo
                r_priority += t.priority * 4.0

        # 3. Overkill penalty: penalize leaving targets uncovered
        uncovered = sum(1 for count in target_counts.values() if count == 0)
        r_overkill = -uncovered * 40.0

        # 4. Geometric distance efficiency (breaks symmetry in favor of non-crossing assignments)
        dist_sum = sum(
            math.hypot(targets[a].x - missiles[i].x, targets[a].y - missiles[i].y)
            for i, a in enumerate(assignments)
        )
        r_distance = -0.02 * (dist_sum - 10000.0 * len(missiles))

        # 5. Physics check
        if run_physics:
            sim = simulate_cooperative_swarm_salvo(
                initial_swarm=missiles,
                targets=targets,
                target_assignments=assignments,
                comm_range_m=12000.0,
                safe_separation_m=200.0,
                lethal_radius_m=10.0,
            )
            r_intercept = 50.0 if sim["all_intercepted"] else -20.0
            r_connectivity = min(sim["mean_fiedler_connectivity"], 3.0) * 5.0
        else:
            r_intercept = 0.0
            r_connectivity = 0.0

        total_reward = r_coverage + r_priority + r_overkill + r_distance + r_intercept + r_connectivity

        breakdown = {
            "coverage": r_coverage,
            "priority": r_priority,
            "overkill_penalty": r_overkill,
            "distance": r_distance,
            "intercept": r_intercept,
            "total": total_reward,
        }
        return total_reward, breakdown


def train_swarm_policy(
    num_epochs: int = 200,
    episodes_per_epoch: int = 16,
    lr: float = 5e-3,
    clip_epsilon: float = 0.2,
    entropy_coeff: float = 0.01,
    ppo_epochs: int = 2,
    seed: int = 42,
) -> SwarmTargetAllocationPolicy:
    """
    Trains the SwarmTargetAllocationPolicy using Multi-Agent PPO (clipped surrogate + entropy).
    """
    random.seed(seed)
    torch.manual_seed(seed)

    env = SwarmEngagementEnvironment(num_missiles=4, num_targets=3)
    policy = SwarmTargetAllocationPolicy(
        agent_feature_dim=4,
        target_feature_dim=5,
        max_targets=3,
        hidden_dim=64,
    )
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    logger.info("Beginning Multi-Agent PPO Training...")
    for epoch in range(1, num_epochs + 1):
        batch_agent_t = []
        batch_target_t = []
        batch_adj_t = []
        batch_actions = []
        batch_old_log_probs = []
        batch_rewards = []
        batch_values = []
        epoch_rewards = []
        overkill_penalties = []

        # Collect rollout batch under current policy (no grad for behavior log_probs)
        for _ in range(episodes_per_epoch):
            missiles, targets = env.reset()
            # Include attrition scenarios (drop 1 missile) ~30% of episodes for N=3 robustness
            if random.random() < 0.30 and len(missiles) > 3:
                drop_idx = random.randrange(len(missiles))
                missiles = [m for k, m in enumerate(missiles) if k != drop_idx]

            adj, _, _ = compute_swarm_graph_laplacian(missiles, comm_range_m=12000.0)
            agent_t, target_t = policy.extract_features(missiles, targets)
            adj_t = torch.from_numpy(adj).float()

            with torch.no_grad():
                logits, value = policy(agent_t, target_t, adj_t)
                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()
                old_log_prob = dist.log_prob(actions).sum()

            assignments = actions.tolist()
            reward, breakdown = env.evaluate_allocation(
                missiles, targets, assignments, run_physics=False
            )

            batch_agent_t.append(agent_t)
            batch_target_t.append(target_t)
            batch_adj_t.append(adj_t)
            batch_actions.append(actions)
            batch_old_log_probs.append(old_log_prob)
            batch_rewards.append(reward)
            batch_values.append(value.squeeze(-1))
            epoch_rewards.append(reward)
            overkill_penalties.append(breakdown["overkill_penalty"])

        # Scale rewards for balanced actor/critic gradients and compute normalized advantages
        rewards_t = torch.tensor(batch_rewards, dtype=torch.float32) / 100.0
        old_values_t = torch.stack(batch_values).squeeze(-1)
        old_log_probs_t = torch.stack(batch_old_log_probs)
        advantages = rewards_t - old_values_t
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Anneal entropy coefficient linearly to preserve exploration early and sharpen late
        cur_entropy_coeff = max(0.001, entropy_coeff * (1.0 - epoch / num_epochs))

        # PPO clipped surrogate updates
        last_loss = 0.0
        last_entropy = 0.0
        for _ in range(ppo_epochs):
            new_log_probs = []
            new_values = []
            entropies = []
            for agent_t, target_t, adj_t, actions in zip(
                batch_agent_t, batch_target_t, batch_adj_t, batch_actions
            ):
                logits, value = policy(agent_t, target_t, adj_t)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs.append(dist.log_prob(actions).sum())
                new_values.append(value.squeeze(-1))
                entropies.append(dist.entropy().mean())

            new_log_probs_t = torch.stack(new_log_probs)
            new_values_t = torch.stack(new_values).squeeze(-1)
            entropy_t = torch.stack(entropies).mean()

            ratios = torch.exp(new_log_probs_t - old_log_probs_t)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.smooth_l1_loss(new_values_t, rewards_t)
            total_loss = policy_loss + 0.25 * value_loss - cur_entropy_coeff * entropy_t

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            last_loss = total_loss.item()
            last_entropy = entropy_t.item()

        if epoch % 25 == 0 or epoch == 1:
            mean_r = sum(epoch_rewards) / len(epoch_rewards)
            mean_overkill = sum(overkill_penalties) / len(overkill_penalties)
            logger.info(
                f"Epoch {epoch:03d}/{num_epochs:03d} | "
                f"Mean Reward: {mean_r:6.1f} | "
                f"Overkill Penalty: {mean_overkill:5.1f} | "
                f"Entropy: {last_entropy:.3f} | "
                f"Loss: {last_loss:.4f}"
            )

    weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_swarm_policy.pt")
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    logger.info(f"Training complete! Saving trained policy weights to: {weights_path}")
    torch.save(policy.state_dict(), weights_path)
    return policy


if __name__ == "__main__":
    trained_policy = train_swarm_policy(num_epochs=200, episodes_per_epoch=16, lr=5e-3)

    # Evaluate on the canonical default 4-missile / 3-target scenario + attrition cases
    env = SwarmEngagementEnvironment(num_missiles=4, num_targets=3)
    default_swarm = [
        MissileState(x=0.0, y=0.0, heading=0.0, velocity=500.0, max_lateral_accel=25.0 * G_ACCEL),
        MissileState(x=-150.0, y=300.0, heading=0.0, velocity=500.0, max_lateral_accel=25.0 * G_ACCEL),
        MissileState(x=-150.0, y=-300.0, heading=0.0, velocity=500.0, max_lateral_accel=25.0 * G_ACCEL),
        MissileState(x=-300.0, y=0.0, heading=0.0, velocity=500.0, max_lateral_accel=25.0 * G_ACCEL),
    ]
    default_targets = [
        TargetState(target_id=0, x=10000.0, y=1000.0, vx=0.0, vy=30.0, priority=10.0),
        TargetState(target_id=1, x=10000.0, y=4000.0, vx=0.0, vy=-20.0, priority=6.0),
        TargetState(target_id=2, x=10000.0, y=-3000.0, vx=0.0, vy=15.0, priority=4.0),
    ]

    adj, _, _ = compute_swarm_graph_laplacian(default_swarm, comm_range_m=12000.0)
    trained_assignments = trained_policy.select_targets(default_swarm, default_targets, adj, greedy=True)
    reward, breakdown = env.evaluate_allocation(default_swarm, default_targets, trained_assignments)

    # Attrition evaluations (M0 lost, M1 lost)
    m0_lost_swarm = default_swarm[1:]
    adj_m0, _, _ = compute_swarm_graph_laplacian(m0_lost_swarm, comm_range_m=12000.0)
    m0_lost_assign = trained_policy.select_targets(m0_lost_swarm, default_targets, adj_m0, greedy=True)

    m1_lost_swarm = [m for idx, m in enumerate(default_swarm) if idx != 1]
    adj_m1, _, _ = compute_swarm_graph_laplacian(m1_lost_swarm, comm_range_m=12000.0)
    m1_lost_assign = trained_policy.select_targets(m1_lost_swarm, default_targets, adj_m1, greedy=True)

    print("\n================ TRAINED POLICY TEST EVALUATION ================")
    print(f"Default 4-Missile Allocation: {trained_assignments} (unique targets: {sorted(set(trained_assignments))})")
    print(f"Target Coverage Score:        {breakdown['coverage']:.1f}")
    print(f"Priority Score:               {breakdown['priority']:.1f}")
    print(f"Overkill Penalty:             {breakdown['overkill_penalty']:.1f} (0.0 means full coverage)")
    print(f"Total Tactical Reward:        {reward:.1f}")
    print(f"Attrition (M0 lost -> M1,M2,M3): {m0_lost_assign} (unique: {sorted(set(m0_lost_assign))})")
    print(f"Attrition (M1 lost -> M0,M2,M3): {m1_lost_assign} (unique: {sorted(set(m1_lost_assign))})")
    print("=================================================================\n")
