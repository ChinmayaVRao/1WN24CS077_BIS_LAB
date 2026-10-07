"""
Program 2: Particle Swarm Optimization (PSO)
Application: Solar Panel Maximum Power Point Tracking (MPPT) / Tilt Angle Optimization
Author: Chinmaya V Rao (1WN24CS077)
Course: Bio Inspired Systems (23CS5BSBIS)
"""

import math
import random

# Solar panel operating bounds and peak rating
ANGLE_MIN = 0.0     # Minimum tilt angle (degrees)
ANGLE_MAX = 90.0    # Maximum tilt angle (degrees)
OPTIMAL_SUN_ANGLE = 60.0  # Incident sunlight angle (degrees)
V_MAX = 20.0        # Operating voltage at MPP (V)
I_MAX = 5.0         # Operating current at MPP (A) -> P_max = V * I = 100 W


def solar_power(angle):
    """
    Fitness function: electrical power P = V * I produced by the solar panel
    as a function of tilt angle (degrees). Peak power of 100 W occurs at 60 deg.
    """
    delta_rad = math.radians(angle - OPTIMAL_SUN_ANGLE)
    cos_factor = max(0.0, math.cos(delta_rad))
    voltage = V_MAX * cos_factor
    current = I_MAX * cos_factor
    return voltage * current


def pso_solar_mppt(num_particles=25, max_iter=100, w=0.6, c1=1.5, c2=1.5):
    """Run PSO to continuously track the solar panel angle yielding maximum power."""
    pos = [random.uniform(ANGLE_MIN, ANGLE_MAX) for _ in range(num_particles)]
    vel = [random.uniform(-2.0, 2.0) for _ in range(num_particles)]

    pbest = pos[:]
    pbest_fit = [solar_power(x) for x in pos]

    best_idx = pbest_fit.index(max(pbest_fit))
    gbest = pbest[best_idx]
    gbest_fit = pbest_fit[best_idx]

    for _ in range(max_iter):
        for i in range(num_particles):
            r1, r2 = random.random(), random.random()
            vel[i] = (
                w * vel[i]
                + c1 * r1 * (pbest[i] - pos[i])
                + c2 * r2 * (gbest - pos[i])
            )
            pos[i] = max(ANGLE_MIN, min(ANGLE_MAX, pos[i] + vel[i]))

            fit = solar_power(pos[i])
            if fit > pbest_fit[i]:
                pbest[i] = pos[i]
                pbest_fit[i] = fit
            if fit > gbest_fit:
                gbest = pos[i]
                gbest_fit = fit

    return gbest, gbest_fit


if __name__ == "__main__":
    random.seed(42)
    best_angle, max_power = pso_solar_mppt()
    print("PSO - Solar Panel Maximum Power Point Tracking (MPPT)")
    print(f"Best Solar Panel Angle = {best_angle:.2f} deg")
    print(f"Max Power = {max_power:.2f} W")
