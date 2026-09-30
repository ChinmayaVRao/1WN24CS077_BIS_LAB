"""
Program 1: Genetic Algorithm for Optimization
Application: Delivery Route Optimization (Traveling Salesman Problem)
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

import math
import random

# City coordinates; index 0 is the Delivery Depot
CITIES = [
    (0, 0),  # 0: Depot
    (2, 3),  # 1
    (5, 2),  # 2
    (6, 6),  # 3
    (3, 7),  # 4
    (1, 5),  # 5
]
DEPOT = 0


def euclidean_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def total_route_distance(route):
    """Compute total closed-loop delivery distance starting and ending at the depot."""
    return sum(
        euclidean_distance(CITIES[route[i]], CITIES[route[i + 1]])
        for i in range(len(route) - 1)
    )


def evaluate_chromosome(chromosome):
    """Return full route, distance, and fitness (1 / distance)."""
    route = [DEPOT] + chromosome + [DEPOT]
    dist = total_route_distance(route)
    return route, dist, 1.0 / dist


def tournament_select(population, k=3):
    candidates = random.sample(population, k)
    return max(candidates, key=lambda ch: evaluate_chromosome(ch)[2])


def order_crossover(parent1, parent2):
    """Order Crossover (OX) producing a valid permutation child."""
    n = len(parent1)
    start, end = sorted(random.sample(range(n), 2))
    child = [None] * n
    child[start : end + 1] = parent1[start : end + 1]
    remaining = [gene for gene in parent2 if gene not in child]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = remaining[idx]
            idx += 1
    return child


def swap_mutation(chromosome):
    """Swap two randomly chosen cities in the delivery sequence."""
    mutated = chromosome[:]
    i, j = random.sample(range(len(mutated)), 2)
    mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def genetic_algorithm_tsp(pop_size=40, generations=100, crossover_rate=0.8, mutation_rate=0.2):
    """Optimize delivery route using Genetic Algorithm with elitism, OX, and swap mutation."""
    delivery_cities = [i for i in range(len(CITIES)) if i != DEPOT]
    population = [random.sample(delivery_cities, len(delivery_cities)) for _ in range(pop_size)]

    best_route = None
    best_distance = float("inf")

    for _ in range(generations):
        scored = [(ch, *evaluate_chromosome(ch)) for ch in population]
        scored.sort(key=lambda item: item[2])  # smallest distance first

        current_best_ch, current_best_route, current_best_dist, _ = scored[0]
        if current_best_dist < best_distance:
            best_distance = current_best_dist
            best_route = current_best_route[:]

        # Elitism: preserve the top 2 routes
        new_population = [scored[0][0][:], scored[1][0][:]]

        while len(new_population) < pop_size:
            p1 = tournament_select(population)
            p2 = tournament_select(population)
            if random.random() < crossover_rate:
                child = order_crossover(p1, p2)
            else:
                child = p1[:]
            if random.random() < mutation_rate:
                child = swap_mutation(child)
            new_population.append(child)

        population = new_population

    return best_route, best_distance


if __name__ == "__main__":
    random.seed(5)
    best_route, best_distance = genetic_algorithm_tsp()
    print(f"Cities: {CITIES}")
    print(f"Best Route: {best_route}")
    print(f"Best Distance: {best_distance:.4f}")
