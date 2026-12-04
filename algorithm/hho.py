"""
Harris Hawks Optimization (HHO) algorithm with exploration and surprise-pounce exploitation.
"""

import math
import numpy as np


class HHO:
    def __init__(self, func, pop_size=50, max_iter=200, beta=1.5):
        self.func = func
        self.dim = func.dim
        self.bounds = func.bounds
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.beta = beta
        num = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
        den = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
        self._levy_sigma = (num / den) ** (1.0 / beta)

    def _levy_flight(self):
        """Sample a Levy flight step vector."""
        u = np.random.normal(0.0, self._levy_sigma, self.dim)
        v = np.random.normal(0.0, 1.0, self.dim)
        return 0.01 * u / (np.abs(v) ** (1.0 / self.beta))

    def _rapid_dive(self, candidate, current_pos, current_fit, lb, ub):
        """Try candidate position; if not better, fall back to a Levy-flight dive."""
        y = np.clip(candidate, lb, ub)
        if self.func.evaluate(y) < current_fit:
            return y
        z = np.clip(y + np.random.rand(self.dim) * self._levy_flight(), lb, ub)
        if self.func.evaluate(z) < current_fit:
            return z
        return current_pos

    def optimize(self):
        lb, ub = self.bounds
        dim = self.dim

        pos = np.random.uniform(lb, ub, (self.pop_size, dim))
        fitness = self.func.evaluate(pos)

        best_idx = np.argmin(fitness)
        g_best = pos[best_idx].copy()
        g_best_fit = fitness[best_idx]
        convergence = [g_best_fit]

        for t in range(self.max_iter):
            e1 = 2.0 * (1.0 - t / self.max_iter)
            mean_pos = np.mean(pos, axis=0)
            new_pos = np.empty_like(pos)

            for i in range(self.pop_size):
                e0 = 2.0 * np.random.rand() - 1.0
                e = e1 * e0

                if abs(e) >= 1.0:
                    # Exploration phase
                    if np.random.rand() < 0.5:
                        rand_hawk = pos[np.random.randint(self.pop_size)]
                        new_pos[i] = rand_hawk - np.random.rand() * np.abs(
                            rand_hawk - 2.0 * np.random.rand() * pos[i]
                        )
                    else:
                        new_pos[i] = (g_best - mean_pos) - np.random.rand() * (
                            (ub - lb) * np.random.rand() + lb
                        )
                else:
                    # Exploitation phase
                    r = np.random.rand()
                    j = 2.0 * (1.0 - np.random.rand())

                    if r >= 0.5 and abs(e) >= 0.5:
                        new_pos[i] = (g_best - pos[i]) - e * np.abs(j * g_best - pos[i])
                    elif r >= 0.5 and abs(e) < 0.5:
                        new_pos[i] = g_best - e * np.abs(g_best - pos[i])
                    elif r < 0.5 and abs(e) >= 0.5:
                        y = g_best - e * np.abs(j * g_best - pos[i])
                        new_pos[i] = self._rapid_dive(y, pos[i], fitness[i], lb, ub)
                    else:
                        y = g_best - e * np.abs(j * g_best - mean_pos)
                        new_pos[i] = self._rapid_dive(y, pos[i], fitness[i], lb, ub)

            pos = np.clip(new_pos, lb, ub)
            fitness = self.func.evaluate(pos)

            best_idx = np.argmin(fitness)
            if fitness[best_idx] < g_best_fit:
                g_best = pos[best_idx].copy()
                g_best_fit = fitness[best_idx]

            convergence.append(g_best_fit)

        return g_best, g_best_fit, convergence
