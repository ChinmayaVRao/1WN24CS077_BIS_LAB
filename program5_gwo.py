"""
Program 5: Grey Wolf Optimizer (GWO)
Application: Traffic Signal Timing Optimization (Minimizing Traffic Congestion & Waiting Time)
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

import numpy as np

# 4-way intersection traffic data (N, S, E, W)
DIRECTIONS = ["N", "S", "E", "W"]
CYCLE_TIME = 120.0   # Total signal cycle duration (seconds)
MIN_GREEN = 10.0     # Minimum green time per direction (seconds)
MAX_GREEN = 90.0     # Maximum green time per direction (seconds)

# Vehicle arrival rates (vehicles/second) on each approach: [N, S, E, W]
ARRIVAL_RATES = np.array([0.0347, 0.0336, 1.4995, 0.5175])


def normalize_timings(x):
    """Project raw green durations into feasible timings summing to CYCLE_TIME."""
    g = np.clip(x, MIN_GREEN, MAX_GREEN)
    excess = CYCLE_TIME - 4 * MIN_GREEN
    weights = np.maximum(g - MIN_GREEN, 1e-6)
    return MIN_GREEN + excess * (weights / np.sum(weights))


def total_wait_time(x):
    """
    Fitness function: total intersection waiting time (seconds) over the signal cycle.
    For each approach i with arrival rate q_i and green duration g_i:
        Wait_i = q_i * C * (C - g_i)^2 / (2 * g_i)
    """
    g = normalize_timings(x)
    red = CYCLE_TIME - g
    return float(np.sum(ARRIVAL_RATES * CYCLE_TIME * (red ** 2) / (2.0 * g)))


def grey_wolf_optimizer(obj, lb, ub, num_wolves=30, max_iter=200):
    """Run Grey Wolf Optimizer to find optimal green signal durations."""
    dim = len(lb)
    wolves = np.random.uniform(lb, ub, (num_wolves, dim))

    alpha_pos = np.zeros(dim)
    beta_pos = np.zeros(dim)
    delta_pos = np.zeros(dim)
    alpha_score = beta_score = delta_score = np.inf

    for t in range(max_iter):
        for i in range(num_wolves):
            wolves[i] = np.clip(wolves[i], lb, ub)
            fit = obj(wolves[i])
            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fit, wolves[i].copy()
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fit, wolves[i].copy()
            elif fit < delta_score:
                delta_score, delta_pos = fit, wolves[i].copy()

        # Linearly decrease control parameter a from 2 to 0
        a = 2.0 - t * (2.0 / max_iter)

        for i in range(num_wolves):
            for j in range(dim):
                r1, r2 = np.random.rand(), np.random.rand()
                A1, C1 = 2 * a * r1 - a, 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - wolves[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha

                r1, r2 = np.random.rand(), np.random.rand()
                A2, C2 = 2 * a * r1 - a, 2 * r2
                D_beta = abs(C2 * beta_pos[j] - wolves[i, j])
                X2 = beta_pos[j] - A2 * D_beta

                r1, r2 = np.random.rand(), np.random.rand()
                A3, C3 = 2 * a * r1 - a, 2 * r2
                D_delta = abs(C3 * delta_pos[j] - wolves[i, j])
                X3 = delta_pos[j] - A3 * D_delta

                wolves[i, j] = (X1 + X2 + X3) / 3.0

    return normalize_timings(alpha_pos), alpha_score


if __name__ == "__main__":
    np.random.seed(42)
    lb = np.full(4, MIN_GREEN)
    ub = np.full(4, MAX_GREEN)
    best_timings, min_wait = grey_wolf_optimizer(total_wait_time, lb, ub)

    print("Grey Wolf Optimizer - Traffic Signal Timing Optimization")
    print("Objective: Minimize traffic congestion & waiting time")
    print("Optimal Traffic Signal Timings:")
    for direction, secs in zip(DIRECTIONS, best_timings):
        print(f"  {direction} : {secs:.2f} sec")
    print(f"Total Cycle Time: {np.sum(best_timings):.2f} sec")
    print(f"Total Wait Time : {min_wait:.1f} sec")
