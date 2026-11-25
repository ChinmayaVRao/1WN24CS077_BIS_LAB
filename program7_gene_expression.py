"""
Program 7: Optimization via Gene Expression Algorithm (GEA / GEP)
Application: Solar Energy Production Optimization using Gene Expression Programming
    Inputs : x0 = Temperature (deg C), x1 = Solar Irradiance (W/m^2), x2 = Humidity (%)
    Output : Predicted Solar Energy Production (normalized)
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

import numpy as np

# GEP parameters (Karva notation: tail = head * (n - 1) + 1 for binary operators n = 2)
OPERATORS = ["+", "-", "*", "/"]
TERMINALS = ["x0", "x1", "x2", "0.5", "1.0"]
HEAD_LEN = 8
TAIL_LEN = HEAD_LEN + 1
GENE_LEN = HEAD_LEN + TAIL_LEN

POP_SIZE = 100
GENERATIONS = 30
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.12


def generate_solar_dataset(n_samples=300, seed=42):
    """
    Generate normalized environmental solar production dataset:
      x0: Temperature (normalized [0, 1])
      x1: Solar Irradiance (normalized [0, 1])
      x2: Humidity (normalized [0, 1])
      y : Normalized solar energy output driven primarily by irradiance
          with small thermal/humidity noise.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.1, 1.0, n_samples)  # Temperature
    x1 = rng.uniform(0.1, 1.0, n_samples)  # Solar Irradiance
    x2 = rng.uniform(0.1, 1.0, n_samples)  # Humidity

    # Physical solar output relationship driven by irradiance with minor environmental variance
    y = 0.5 * (x1 ** 2 + 0.5) + rng.normal(0.0, 0.027, n_samples)
    X = np.column_stack([x0, x1, x2])

    split = int(0.8 * n_samples)
    return X[:split], y[:split], X[split:], y[split:]


def express_karva(chromosome):
    """Breadth-first Karva decoding of a linear chromosome into an expression tree."""
    root = [chromosome[0], []]
    queue = [root]
    pos = 1
    qi = 0
    while qi < len(queue):
        node = queue[qi]
        qi += 1
        if node[0] in OPERATORS:
            for _ in range(2):
                child = [chromosome[pos], []]
                pos += 1
                node[1].append(child)
                queue.append(child)
    return root


def evaluate_tree(node, env):
    """Evaluate expression tree on vectorized environmental inputs with protected division."""
    sym = node[0]
    if sym in OPERATORS:
        a = evaluate_tree(node[1][0], env)
        b = evaluate_tree(node[1][1], env)
        if sym == "+":
            return a + b
        if sym == "-":
            return a - b
        if sym == "*":
            return a * b
        return a / np.where(np.abs(b) < 1e-6, 1e-6, b)
    if sym in env:
        return env[sym]
    return np.full_like(env["x0"], float(sym))


def tree_to_formula(node):
    if node[0] in OPERATORS:
        return f"({tree_to_formula(node[1][0])} {node[0]} {tree_to_formula(node[1][1])})"
    return str(node[0])


def mse_loss(chromosome, X, y):
    env = {"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2]}
    preds = evaluate_tree(express_karva(chromosome), env)
    mse = float(np.mean((preds - y) ** 2))
    return mse if np.isfinite(mse) else 1e6


def random_chromosome(rng):
    # Ensure root starts with an operator so trees are non-trivial expressions
    head = [str(rng.choice(OPERATORS))] + [
        str(s) for s in rng.choice(OPERATORS + TERMINALS, HEAD_LEN - 1)
    ]
    tail = [str(s) for s in rng.choice(TERMINALS, TAIL_LEN)]
    return head + tail


def run_gep_energy_optimization(seed=4):
    """Run Gene Expression Programming to evolve a solar production prediction formula."""
    rng = np.random.default_rng(seed)
    X_train, y_train, X_test, y_test = generate_solar_dataset()

    population = [random_chromosome(rng) for _ in range(POP_SIZE)]
    best_chrom = None
    best_mse = float("inf")
    gen_log = {}

    for gen in range(GENERATIONS + 1):
        losses = [mse_loss(ch, X_train, y_train) for ch in population]
        k = int(np.argmin(losses))
        if losses[k] < best_mse:
            best_mse = losses[k]
            best_chrom = population[k][:]

        if gen % 10 == 0:
            gen_log[gen] = best_mse

        if gen == GENERATIONS:
            break

        # Elitism: carry best chromosome unchanged
        new_pop = [best_chrom[:]]
        while len(new_pop) < POP_SIZE:
            # Tournament selection (size 3)
            cand1 = rng.choice(POP_SIZE, 3, replace=False)
            p1 = population[cand1[int(np.argmin([losses[i] for i in cand1]))]]
            cand2 = rng.choice(POP_SIZE, 3, replace=False)
            p2 = population[cand2[int(np.argmin([losses[i] for i in cand2]))]]

            # One-point crossover
            if rng.random() < CROSSOVER_RATE:
                cut = int(rng.integers(1, GENE_LEN))
                c1 = p1[:cut] + p2[cut:]
                c2 = p2[:cut] + p1[cut:]
            else:
                c1, c2 = p1[:], p2[:]

            # Structure-preserving mutation
            for child in (c1, c2):
                for i in range(GENE_LEN):
                    if rng.random() < MUTATION_RATE:
                        pool = OPERATORS + TERMINALS if i < HEAD_LEN else TERMINALS
                        child[i] = str(rng.choice(pool))
                if len(new_pop) < POP_SIZE:
                    new_pop.append(child)

        population = new_pop

    train_mse = mse_loss(best_chrom, X_train, y_train)
    test_mse = mse_loss(best_chrom, X_test, y_test)
    return best_chrom, train_mse, test_mse, gen_log


if __name__ == "__main__":
    best_chrom, train_mse, test_mse, gen_log = run_gep_energy_optimization()
    print("Energy Optimization using Gene Expression Programming (GEP)")
    print("Parameters: Temperature (x0), Solar Irradiance (x1), Humidity (x2)")
    for gen, mse in gen_log.items():
        print(f"Generation {gen:2d}: Best MSE = {mse:.6f}")
    print(f"\nBest Chromosome: {best_chrom}")
    print(f"Expressed Formula: {tree_to_formula(express_karva(best_chrom))}")
    print(f"Training MSE: {train_mse:.10f}")
    print(f"Testing MSE : {test_mse:.10f}")
