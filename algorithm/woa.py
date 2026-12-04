"""
Whale Optimization Algorithm (WOA) based on humpback whale bubble-net hunting.
"""

import numpy as np


class WOA:
    def __init__(self, func, pop_size=50, max_iter=200, b=1.0):
        self.func = func
        self.dim = func.dim
        self.bounds = func.bounds
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.b = b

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
            a = 2.0 * (1.0 - t / self.max_iter)
            a2 = -1.0 - t / self.max_iter  # linearly decreases from -1 to -2

            new_pos = np.empty_like(pos)
            for i in range(self.pop_size):
                r1 = np.random.rand()
                r2 = np.random.rand()
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                l = (a2 - 1.0) * np.random.rand() + 1.0
                p = np.random.rand()

                if p < 0.5:
                    if abs(A) < 1.0:
                        D = np.abs(C * g_best - pos[i])
                        new_pos[i] = g_best - A * D
                    else:
                        rand_idx = np.random.randint(self.pop_size)
                        rand_whale = pos[rand_idx]
                        D = np.abs(C * rand_whale - pos[i])
                        new_pos[i] = rand_whale - A * D
                else:
                    D_prime = np.abs(g_best - pos[i])
                    new_pos[i] = (
                        D_prime * np.exp(self.b * l) * np.cos(2.0 * np.pi * l) + g_best
                    )

            pos = np.clip(new_pos, lb, ub)
            fitness = self.func.evaluate(pos)

            best_idx = np.argmin(fitness)
            if fitness[best_idx] < g_best_fit:
                g_best = pos[best_idx].copy()
                g_best_fit = fitness[best_idx]

            convergence.append(g_best_fit)

        return g_best, g_best_fit, convergence
