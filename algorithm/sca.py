"""
Sine Cosine Algorithm (SCA) using trigonometric oscillation for exploration and exploitation.
"""

import numpy as np


class SCA:
    def __init__(self, func, pop_size=50, max_iter=200, a=2.0):
        self.func = func
        self.dim = func.dim
        self.bounds = func.bounds
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.a = a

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
            r1 = self.a * (1.0 - t / self.max_iter)
            r2 = 2.0 * np.pi * np.random.rand(self.pop_size, dim)
            r3 = 2.0 * np.random.rand(self.pop_size, dim)
            r4 = np.random.rand(self.pop_size, dim)

            dist = np.abs(r3 * g_best - pos)
            sin_step = pos + r1 * np.sin(r2) * dist
            cos_step = pos + r1 * np.cos(r2) * dist

            pos = np.where(r4 < 0.5, sin_step, cos_step)
            pos = np.clip(pos, lb, ub)
            fitness = self.func.evaluate(pos)

            best_idx = np.argmin(fitness)
            if fitness[best_idx] < g_best_fit:
                g_best = pos[best_idx].copy()
                g_best_fit = fitness[best_idx]

            convergence.append(g_best_fit)

        return g_best, g_best_fit, convergence
