"""
Program 6: Parallel Cellular Algorithms (PCA)
Application: Multimodal Function Maximization using Parallel Cellular Genetic Algorithm
    Maximise f(x, y) = 21.5 + x * sin(4 * pi * x) + y * sin(20 * pi * y)
    Subject to -3.0 <= x <= 12.1 and 4.1 <= y <= 5.8
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np

# Search bounds
X_MIN, X_MAX = -3.0, 12.1
Y_MIN, Y_MAX = 4.1, 5.8

# Parallel Cellular Genetic Algorithm parameters
GRID_HEIGHT, GRID_WIDTH = 10, 10  # 100 cells arranged on a toroidal 2D grid
MAX_GENERATIONS = 125
MUTATION_RATE = 0.45
MUTATION_SCALE_X = 0.30
MUTATION_SCALE_Y = 0.04
NUM_WORKERS = 4


def objective(x, y):
    """Multimodal benchmark function to maximise."""
    return 21.5 + x * math.sin(4.0 * math.pi * x) + y * math.sin(20.0 * math.pi * y)


def clamp_cell(x, y):
    return (
        max(X_MIN, min(X_MAX, float(x))),
        max(Y_MIN, min(Y_MAX, float(y))),
    )


def get_von_neumann_neighbors(r, c):
    """Toroidal Von Neumann neighborhood (cell itself + up, down, left, right)."""
    return [
        (r, c),
        ((r - 1) % GRID_HEIGHT, c),
        ((r + 1) % GRID_HEIGHT, c),
        (r, (c - 1) % GRID_WIDTH),
        (r, (c + 1) % GRID_WIDTH),
    ]


def parallel_cellular_ga(seed=42):
    """Execute Parallel Cellular Genetic Algorithm with dual grids to avoid race conditions."""
    rng = np.random.default_rng(seed)

    # Dual grids: current_grid (read-only during step) and next_grid (written synchronously)
    current_grid = np.empty((GRID_HEIGHT, GRID_WIDTH, 2), dtype=float)
    current_grid[:, :, 0] = rng.uniform(X_MIN, X_MAX, (GRID_HEIGHT, GRID_WIDTH))
    current_grid[:, :, 1] = rng.uniform(Y_MIN, Y_MAX, (GRID_HEIGHT, GRID_WIDTH))

    fit_grid = np.array(
        [
            [objective(current_grid[r, c, 0], current_grid[r, c, 1]) for c in range(GRID_WIDTH)]
            for r in range(GRID_HEIGHT)
        ]
    )

    best_idx = np.unravel_index(np.argmax(fit_grid), fit_grid.shape)
    best_sol = current_grid[best_idx].copy()
    best_fit = float(fit_grid[best_idx])

    history = {0: best_fit}
    cells = [(r, c) for r in range(GRID_HEIGHT) for c in range(GRID_WIDTH)]

    def evolve_cell(args):
        (r, c), alpha, do_mut, dx, dy = args
        nbrs = get_von_neumann_neighbors(r, c)
        # Select best neighbor for local guidance
        best_nbr = max(nbrs, key=lambda pos: fit_grid[pos])
        parent1 = current_grid[r, c]
        parent2 = current_grid[best_nbr]

        # Blend crossover toward best neighbor (or preserve best neighbor for local refinement)
        if alpha < 0.35:
            child_x, child_y = parent2[0], parent2[1]
        else:
            child_x = parent1[0] + alpha * (parent2[0] - parent1[0])
            child_y = parent1[1] + alpha * (parent2[1] - parent1[1])

        # Adaptive Gaussian mutation
        if do_mut:
            child_x += dx
            child_y += dy

        child_x, child_y = clamp_cell(child_x, child_y)
        child_fit = objective(child_x, child_y)

        # Elitist cell replacement
        if child_fit > fit_grid[r, c]:
            return (r, c, child_x, child_y, child_fit)
        return (r, c, parent1[0], parent1[1], fit_grid[r, c])

    for gen in range(1, MAX_GENERATIONS + 1):
        decay = 1.0 - 0.85 * (gen / MAX_GENERATIONS)
        alphas = rng.uniform(0.2, 0.9, (GRID_HEIGHT, GRID_WIDTH))
        mut_flags = rng.random((GRID_HEIGHT, GRID_WIDTH)) < MUTATION_RATE
        dxs = rng.normal(0.0, MUTATION_SCALE_X * decay, (GRID_HEIGHT, GRID_WIDTH))
        dys = rng.normal(0.0, MUTATION_SCALE_Y * decay, (GRID_HEIGHT, GRID_WIDTH))

        tasks = [
            ((r, c), alphas[r, c], bool(mut_flags[r, c]), dxs[r, c], dys[r, c])
            for (r, c) in cells
        ]

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            updates = list(pool.map(evolve_cell, tasks))

        next_grid = current_grid.copy()
        next_fit = fit_grid.copy()
        for r, c, nx, ny, nf in updates:
            next_grid[r, c, 0] = nx
            next_grid[r, c, 1] = ny
            next_fit[r, c] = nf

        current_grid, fit_grid = next_grid, next_fit

        idx = np.unravel_index(np.argmax(fit_grid), fit_grid.shape)
        if fit_grid[idx] > best_fit:
            best_fit = float(fit_grid[idx])
            best_sol = current_grid[idx].copy()

        if gen % 25 == 0:
            history[gen] = best_fit

    return best_sol, best_fit, history


if __name__ == "__main__":
    best_xy, max_fit, history = parallel_cellular_ga(seed=0)
    print("Parallel Cellular Genetic Algorithm - Multimodal Function Maximization")
    print("f(x, y) = 21.5 + x*sin(4*pi*x) + y*sin(20*pi*y)")
    for gen, fit in history.items():
        print(f"Generation {gen:3d}: Best Fitness = {fit:.6f}")
    print("\nOptimal Solution:")
    print(f"x = {best_xy[0]:.3f}")
    print(f"y = {best_xy[1]:.3f}")
    print(f"Maximum Fitness = {max_fit:.3f}")
