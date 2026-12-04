"""
Differential Evolution (DE/rand/1/bin).
"""

import numpy as np


class DE:
    def __init__(self, func, pop_size=50, max_iter=200, F=0.5, CR=0.9):
        self.func = func
        self.dim = func.dim
        self.bounds = func.bounds
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.F = F
        self.CR = CR

    def optimize(self):
        lb, ub = self.bounds
        dim = self.dim

        pop = np.random.uniform(lb, ub, (self.pop_size, dim))
        fitness = self.func.evaluate(pop)

        best_idx = np.argmin(fitness)
        g_best = pop[best_idx].copy()
        g_best_fit = fitness[best_idx]
        convergence = [g_best_fit]

        for _ in range(self.max_iter):
            trials = np.empty_like(pop)
            for i in range(self.pop_size):
                candidates = [idx for idx in range(self.pop_size) if idx != i]
                r1, r2, r3 = np.random.choice(candidates, 3, replace=False)
                mutant = pop[r1] + self.F * (pop[r2] - pop[r3])
                mutant = np.clip(mutant, lb, ub)

                cross_mask = np.random.rand(dim) < self.CR
                j_rand = np.random.randint(dim)
                cross_mask[j_rand] = True

                trials[i] = np.where(cross_mask, mutant, pop[i])

            trial_fitness = self.func.evaluate(trials)
            improved = trial_fitness < fitness
            pop[improved] = trials[improved]
            fitness[improved] = trial_fitness[improved]

            best_idx = np.argmin(fitness)
            if fitness[best_idx] < g_best_fit:
                g_best = pop[best_idx].copy()
                g_best_fit = fitness[best_idx]

            convergence.append(g_best_fit)

        return g_best, g_best_fit, convergence
