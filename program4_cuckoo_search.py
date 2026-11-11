"""
Program 4: Cuckoo Search (CS)
Application: Obstacle-Avoiding Robot Path Planning (Point A to Point B)
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

import math
import numpy as np

# Workspace: robot navigates from Start A to Goal B while avoiding obstacles
START = np.array([0.0, 0.0])
GOAL = np.array([9.0, 9.0])
NUM_WAYPOINTS = 3
DIM = NUM_WAYPOINTS * 2  # (x, y) coordinates for each intermediate waypoint
BOUNDS = (0.0, 9.0)

# Circular obstacles: (center_x, center_y, radius)
OBSTACLES = [
    (3.0, 3.2, 1.0),
    (6.0, 5.8, 1.1),
    (4.5, 7.0, 0.9),
]


def segment_intersects_circle(p1, p2, center, radius):
    """Check whether line segment p1->p2 collides with a circular obstacle."""
    d = p2 - p1
    length_sq = float(np.dot(d, d))
    if length_sq == 0.0:
        return np.linalg.norm(p1 - center) < radius
    t = max(0.0, min(1.0, float(np.dot(center - p1, d)) / length_sq))
    closest = p1 + t * d
    return np.linalg.norm(closest - center) < radius


def path_length_fitness(nest):
    """Fitness function: total Euclidean path length plus collision penalty (minimise)."""
    waypoints = nest.reshape(NUM_WAYPOINTS, 2)
    points = [START] + [waypoints[i] for i in range(NUM_WAYPOINTS)] + [GOAL]

    total_length = 0.0
    penalty = 0.0
    for i in range(len(points) - 1):
        p1, p2 = points[i], points[i + 1]
        total_length += float(np.linalg.norm(p2 - p1))
        for cx, cy, rad in OBSTACLES:
            if segment_intersects_circle(p1, p2, np.array([cx, cy]), rad):
                penalty += 25.0

    return total_length + penalty


def levy_flight(beta=1.5):
    """Generate a Levy-distributed step vector via Mantegna's algorithm."""
    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)
    u = np.random.normal(0, sigma, DIM)
    v = np.random.normal(0, 1, DIM)
    return u / (np.abs(v) ** (1 / beta))


def cuckoo_search_robot_path(n_nests=15, pa=0.25, max_iter=200, alpha=0.1):
    """Run Cuckoo Search to find the shortest obstacle-free robot path from A to B."""
    nests = np.random.uniform(BOUNDS[0], BOUNDS[1], (n_nests, DIM))
    fitness = np.array([path_length_fitness(nest) for nest in nests])

    best_idx = int(np.argmin(fitness))
    best_nest = nests[best_idx].copy()
    best_fit = float(fitness[best_idx])

    initial_sample = fitness[:5].copy()

    for _ in range(max_iter):
        for i in range(n_nests):
            step = alpha * levy_flight() * (nests[i] - best_nest)
            new_nest = np.clip(nests[i] + step, BOUNDS[0], BOUNDS[1])
            new_fit = path_length_fitness(new_nest)

            j = np.random.randint(n_nests)
            if new_fit < fitness[j]:
                nests[j] = new_nest
                fitness[j] = new_fit

        # Abandon worst pa fraction of nests and generate new ones
        num_abandon = max(1, int(pa * n_nests))
        worst_indices = np.argsort(fitness)[-num_abandon:]
        for idx in worst_indices:
            r1, r2 = np.random.randint(n_nests, size=2)
            nests[idx] = np.clip(
                nests[idx] + np.random.rand() * (nests[r1] - nests[r2]),
                BOUNDS[0],
                BOUNDS[1],
            )
            fitness[idx] = path_length_fitness(nests[idx])

        cur_best = int(np.argmin(fitness))
        if fitness[cur_best] < best_fit:
            best_fit = float(fitness[cur_best])
            best_nest = nests[cur_best].copy()

    return best_nest.reshape(NUM_WAYPOINTS, 2), best_fit, initial_sample


if __name__ == "__main__":
    np.random.seed(14)
    best_waypoints, best_length, init_sample = cuckoo_search_robot_path()
    print("Cuckoo Search - Obstacle-Avoiding Robot Path Planning (A -> B)")
    print("Initial Sample Nest Path Lengths (5 nests):", [round(float(v), 2) for v in init_sample])
    print(f"Optimal Obstacle-Free Path Length: {best_length:.2f} units")
    print("Optimal Waypoints (Start -> Waypoints -> Goal):")
    pts = [START] + list(best_waypoints) + [GOAL]
    print(" -> ".join(f"({p[0]:.2f}, {p[1]:.2f})" for p in pts))
