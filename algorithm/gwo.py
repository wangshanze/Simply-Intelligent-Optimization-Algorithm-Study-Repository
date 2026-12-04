"""
Grey Wolf Optimizer (GWO) with alpha, beta, and delta leadership hierarchy.
"""

import numpy as np


class GWO:
    def __init__(self, func, pop_size=50, max_iter=200):
        self.func = func
        self.dim = func.dim
        self.bounds = func.bounds
        self.pop_size = pop_size
        self.max_iter = max_iter

    def optimize(self):
        lb, ub = self.bounds
        dim = self.dim

        pos = np.random.uniform(lb, ub, (self.pop_size, dim))
        fitness = self.func.evaluate(pos)

        sorted_idx = np.argsort(fitness)
        alpha_pos = pos[sorted_idx[0]].copy()
        alpha_fit = fitness[sorted_idx[0]]
        beta_pos = pos[sorted_idx[1]].copy()
        beta_fit = fitness[sorted_idx[1]]
        delta_pos = pos[sorted_idx[2]].copy()
        delta_fit = fitness[sorted_idx[2]]

        convergence = [alpha_fit]

        for t in range(self.max_iter):
            a = 2.0 * (1.0 - t / self.max_iter)

            r1 = np.random.rand(self.pop_size, dim)
            r2 = np.random.rand(self.pop_size, dim)
            A1 = 2.0 * a * r1 - a
            C1 = 2.0 * r2
            X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - pos)

            r1 = np.random.rand(self.pop_size, dim)
            r2 = np.random.rand(self.pop_size, dim)
            A2 = 2.0 * a * r1 - a
            C2 = 2.0 * r2
            X2 = beta_pos - A2 * np.abs(C2 * beta_pos - pos)

            r1 = np.random.rand(self.pop_size, dim)
            r2 = np.random.rand(self.pop_size, dim)
            A3 = 2.0 * a * r1 - a
            C3 = 2.0 * r2
            X3 = delta_pos - A3 * np.abs(C3 * delta_pos - pos)

            pos = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
            fitness = self.func.evaluate(pos)

            for i in range(self.pop_size):
                fit = fitness[i]
                if fit < alpha_fit:
                    delta_fit, delta_pos = beta_fit, beta_pos.copy()
                    beta_fit, beta_pos = alpha_fit, alpha_pos.copy()
                    alpha_fit, alpha_pos = fit, pos[i].copy()
                elif fit < beta_fit:
                    delta_fit, delta_pos = beta_fit, beta_pos.copy()
                    beta_fit, beta_pos = fit, pos[i].copy()
                elif fit < delta_fit:
                    delta_fit, delta_pos = fit, pos[i].copy()

            convergence.append(alpha_fit)

        return alpha_pos, alpha_fit, convergence
