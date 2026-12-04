"""
Whale Optimization Algorithm (WOA) with encircling prey, bubble-net attacking,
and random search mechanisms.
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
        best_pos = pos[best_idx].copy()
        best_fit = fitness[best_idx]
        convergence = [best_fit]

        for t in range(self.max_iter):
            a = 2.0 * (1.0 - t / self.max_iter)
            a2 = -1.0 - t / self.max_iter  # linearly decreases from -1 to -2

            for i in range(self.pop_size):
                r1 = np.random.rand()
                r2 = np.random.rand()
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                l = (a2 - 1.0) * np.random.rand() + 1.0
                p = np.random.rand()

                if p < 0.5:
                    if abs(A) < 1.0:
                        D = np.abs(C * best_pos - pos[i])
                        pos[i] = best_pos - A * D
                    else:
                        rand_idx = np.random.randint(0, self.pop_size)
                        rand_pos = pos[rand_idx]
                        D = np.abs(C * rand_pos - pos[i])
                        pos[i] = rand_pos - A * D
                else:
                    D_prime = np.abs(best_pos - pos[i])
                    pos[i] = D_prime * np.exp(self.b * l) * np.cos(2.0 * np.pi * l) + best_pos

            pos = np.clip(pos, lb, ub)
            fitness = self.func.evaluate(pos)

            cur_best_idx = np.argmin(fitness)
            if fitness[cur_best_idx] < best_fit:
                best_fit = fitness[cur_best_idx]
                best_pos = pos[cur_best_idx].copy()

            convergence.append(best_fit)

        return best_pos, best_fit, convergence
