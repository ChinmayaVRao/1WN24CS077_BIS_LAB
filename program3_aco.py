"""
Program 3: Ant Colony Optimization (ACO)
Application: Robot Path Planning on a 2D Grid with Dynamic Obstacle Recalculation
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

import math
import os
import random
import numpy as np
import matplotlib

if os.environ.get("SAVE_ONLY") == "1":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

# 10x10 2D grid environment (0 = free cell, 1 = obstacle)
GRID_SIZE = 10
START = (0, 0)
GOAL = (9, 9)

STATIC_OBSTACLES = [
    (1, 3), (2, 3), (3, 3), (4, 3),
    (2, 6), (3, 6),
    (5, 1), (5, 2), (5, 5), (5, 6), (5, 7),
    (6, 8), (7, 8),
    (7, 4), (7, 5),
    (8, 5),
]
DYNAMIC_OBSTACLE = (6, 4)

# 8-directional robot movements (orthogonal + diagonal)
MOVES = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]


def build_grid(obstacles):
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for r, c in obstacles:
        grid[r, c] = 1
    return grid


def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def aco_robot_path(
    grid,
    start=START,
    goal=GOAL,
    num_ants=30,
    max_iter=80,
    alpha=1.0,
    beta=3.0,
    rho=0.4,
    q=100.0,
    max_steps=60,
):
    """Find an obstacle-free shortest robot path on a 2D grid using ACO."""
    pheromone = np.ones((GRID_SIZE, GRID_SIZE), dtype=float)
    best_path = None
    best_cost = float("inf")

    for _ in range(max_iter):
        iter_paths = []
        for _ in range(num_ants):
            current = start
            path = [current]
            visited = {current}
            cost = 0.0

            for _ in range(max_steps):
                if current == goal:
                    break
                r, c = current
                candidates = []
                weights = []
                for dr, dc in MOVES:
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < GRID_SIZE
                        and 0 <= nc < GRID_SIZE
                        and grid[nr, nc] == 0
                        and (nr, nc) not in visited
                    ):
                        tau = pheromone[nr, nc]
                        dist_goal = euclidean((nr, nc), goal)
                        eta = 1.0 / (dist_goal + 0.5)
                        candidates.append((nr, nc))
                        weights.append((tau ** alpha) * (eta ** beta))

                if not candidates:
                    break
                total = sum(weights)
                probs = [w / total for w in weights]
                nxt = random.choices(candidates, weights=probs, k=1)[0]
                cost += euclidean(current, nxt)
                path.append(nxt)
                visited.add(nxt)
                current = nxt

            if current == goal:
                iter_paths.append((path, cost))
                if cost < best_cost:
                    best_cost = cost
                    best_path = path[:]

        pheromone *= (1.0 - rho)
        pheromone = np.clip(pheromone, 0.05, None)
        for path, cost in iter_paths:
            deposit = q / cost
            for r, c in path:
                pheromone[r, c] += deposit

    return best_path, best_cost, pheromone


def visualize_paths(grid_init, path_init, pher_init, grid_dyn, path_dyn, pher_dyn, save_path=None):
    """Plot initial optimal robot path alongside dynamic obstacle recalculation."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    panels = [
        (axes[0], grid_init, path_init, pher_init, "Initial Optimal Robot Path (ACO)", None),
        (axes[1], grid_dyn, path_dyn, pher_dyn, f"Dynamic Obstacle at {DYNAMIC_OBSTACLE} & Recalculated Path", DYNAMIC_OBSTACLE),
    ]

    for ax, grid, path, pher, title, dyn_obs in panels:
        ax.imshow(pher, cmap="YlGn", origin="upper", alpha=0.85)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if grid[r, c] == 1:
                    color = "#DC143C" if (r, c) == dyn_obs else "#2B3A4A"
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=color, zorder=3))

        if path:
            ys = [p[0] for p in path]
            xs = [p[1] for p in path]
            ax.plot(xs, ys, "-o", color="#4169E1", linewidth=2.5, markersize=5, label="Robot Path", zorder=4)

        ax.scatter(START[1], START[0], s=180, color="limegreen", edgecolors="black", zorder=5, label=f"Start {START}")
        ax.scatter(GOAL[1], GOAL[0], s=220, marker="*", color="gold", edgecolors="black", zorder=5, label=f"Goal {GOAL}")
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if os.environ.get("SAVE_ONLY") != "1":
        plt.show()
    plt.close()


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)

    grid_initial = build_grid(STATIC_OBSTACLES)
    init_path, init_cost, init_pher = aco_robot_path(grid_initial)

    grid_dynamic = build_grid(STATIC_OBSTACLES + [DYNAMIC_OBSTACLE])
    dyn_path, dyn_cost, dyn_pher = aco_robot_path(grid_dynamic)

    print("ACO - Robot Path Planning Simulation (10x10 Grid)")
    print(f"Start: {START}, Goal: {GOAL}")
    print(f"Initial Optimal Path ({len(init_path) - 1} steps, cost = {init_cost:.2f}):")
    print(" -> ".join(map(str, init_path)))
    print(f"\nDynamic Obstacle Added at: {DYNAMIC_OBSTACLE}")
    print(f"Recalculated Path ({len(dyn_path) - 1} steps, cost = {dyn_cost:.2f}):")
    print(" -> ".join(map(str, dyn_path)))

    out_fig = None if os.path.exists("aco_robot_path.png") else "aco_robot_path.png"
    visualize_paths(grid_initial, init_path, init_pher, grid_dynamic, dyn_path, dyn_pher, save_path=out_fig)
