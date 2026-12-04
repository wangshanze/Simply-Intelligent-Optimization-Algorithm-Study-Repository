"""
Artificial Bee Colony (ABC) algorithm with employed, onlooker, and scout bee phases.
"""

import numpy as np


class ABC:
    def __init__(self, func, pop_size=50, max_iter=200, limit=None):
        self.func = func
        self.dim = func.dim
        self.bounds = func.bounds
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.limit = limit if limit is not None else max(10, pop_size // 2)

    def _neighbor_search(self, pos, fitness, trial, i, lb, ub):
        """Generate and greedily evaluate a neighbor solution for food source i."""
        k = np.random.randint(self.pop_size - 1)
        if k >= i:
            k += 1
        j = np.random.randint(self.dim)
        phi = np.random.uniform(-1.0, 1.0)

        candidate = pos[i].copy()
        candidate[j] = np.clip(pos[i, j] + phi * (pos[i, j] - pos[k, j]), lb, ub)
        cand_fit = self.func.evaluate(candidate)

        if cand_fit < fitness[i]:
            pos[i] = candidate
            fitness[i] = cand_fit
            trial[i] = 0
        else:
            trial[i] += 1

    def optimize(self):
        lb, ub = self.bounds
        dim = self.dim

        pos = np.random.uniform(lb, ub, (self.pop_size, dim))
        fitness = self.func.evaluate(pos)
        trial = np.zeros(self.pop_size, dtype=int)

        best_idx = np.argmin(fitness)
        g_best = pos[best_idx].copy()
        g_best_fit = fitness[best_idx]
        convergence = [g_best_fit]

        for _ in range(self.max_iter):
            # Employed bee phase
            for i in range(self.pop_size):
                self._neighbor_search(pos, fitness, trial, i, lb, ub)

            # Onlooker bee phase (fitness-proportionate selection)
            qualities = np.where(
                fitness >= 0, 1.0 / (1.0 + fitness), 1.0 + np.abs(fitness)
            )
            probs = qualities / np.sum(qualities)
            selected = np.random.choice(self.pop_size, size=self.pop_size, p=probs)
            for i in selected:
                self._neighbor_search(pos, fitness, trial, i, lb, ub)

            # Scout bee phase: abandon the most stagnant source if past limit
            max_trial_idx = np.argmax(trial)
            if trial[max_trial_idx] >= self.limit:
                pos[max_trial_idx] = np.random.uniform(lb, ub, dim)
                fitness[max_trial_idx] = self.func.evaluate(pos[max_trial_idx])
                trial[max_trial_idx] = 0

            best_idx = np.argmin(fitness)
            if fitness[best_idx] < g_best_fit:
                g_best = pos[best_idx].copy()
                g_best_fit = fitness[best_idx]

            convergence.append(g_best_fit)

        return g_best, g_best_fit, convergence
