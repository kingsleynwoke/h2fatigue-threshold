"""Adaptive time step tied to the load period.

Rules, fixed for every model:

* the step never exceeds period / n_min, so every load cycle is resolved;
* steps land exactly on every peak and valley of the load, so peak values are never missed;
* after a converged step the next step grows if Newton needed few iterations, shrinks if it
  needed many, and stays the same otherwise;
* after a failed step the same step is retried with half the size, down to dt_min.

With fixed steps (convergence studies) every step is period / n_min. A failed step is split in
halves until it converges, and the run returns to the full step as soon as it reaches the next
point of the grid t = k period / n_min, so the step size of the study is kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


class StepTooSmall(RuntimeError):
    """Raised when the step would fall below dt_min."""


@dataclass
class StepController:
    period: float
    n_min: int = 20
    dt_min: float | None = None
    grow: float = 1.2
    shrink: float = 0.8
    few_iterations: int = 3
    many_iterations: int = 5
    dt: float | None = None
    fixed: bool = False
    rejections: int = 0

    def __post_init__(self):
        if self.n_min < 4:
            raise ValueError("n_min must be at least 4 steps per load cycle")
        self.dt_max = self.period / self.n_min
        if self.dt_min is None:
            self.dt_min = self.dt_max * 1e-6
        if self.dt is None:
            self.dt = self.dt_max if self.fixed else self.dt_max / 4
        self._lands_on_grid = False

    def propose(self, t, t_end, next_turning_point):
        """Step to take from time t: capped, and shortened to land on the next turning point."""
        if self.fixed:
            return self._propose_fixed(t, t_end, next_turning_point)
        dt = min(self.dt, self.dt_max, t_end - t)
        hit = next_turning_point - t
        if dt > hit * (1.0 - 1e-9):
            dt = hit
        elif dt > 0.5 * hit:
            dt = 0.5 * hit             # two even steps instead of one long and one tiny step
        return dt

    def _propose_fixed(self, t, t_end, next_turning_point):
        u = t / self.dt_max
        grid = (math.floor(u + 1e-12 * max(1.0, u) + 1e-9) + 1) * self.dt_max
        if grid <= t:                                   # t / dt_max rounded down by one unit in the last place
            grid += self.dt_max
        to_grid = min(grid, t_end, next_turning_point) - t
        self._lands_on_grid = self.dt >= to_grid * (1.0 - 1e-9)
        return to_grid if self._lands_on_grid else self.dt

    def accepted(self, iterations):
        if self.fixed:
            if self._lands_on_grid:
                self.dt = self.dt_max
            return
        if iterations <= self.few_iterations:
            self.dt = min(self.dt * self.grow, self.dt_max)
        elif iterations > self.many_iterations:
            self.dt = max(self.dt * self.shrink, self.dt_min)

    def rejected(self, dt_tried):
        self.rejections += 1
        self.dt = 0.5 * dt_tried
        if self.dt < self.dt_min:
            raise StepTooSmall(f"time step {self.dt:.3e} below dt_min = {self.dt_min:.3e}")
