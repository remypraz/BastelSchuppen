import numpy as np

from probability_density import ProbabilityDensity
from typing import Callable


class StateSpaceGrid:
    def __init__(
            self,
            lower_bound: float,
            upper_bound: float,
            grid_size: int = 1024,
    ) -> None:
        if not (np.isfinite(lower_bound) and np.isfinite(upper_bound)):
            raise ValueError(
                "Both lower_bound and upper_bound must be finite."
            )

        if grid_size <= 0:
            raise ValueError("grid_size must be a positive integer.")

        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.grid_size = grid_size
        self.grid_step  = (self.upper_bound - self.lower_bound) / grid_size
        self.grid_points = self.lower_bound + (0.5 + np.arange(grid_size)) * self.grid_step

class ProbabilityDensityDiscretized(ProbabilityDensity):
    def __init__(self, evaluator: Callable[[float], float], grid: StateSpaceGrid, core: Callable[[float], float]) -> None:
        super().__init__(core)
        self.evaluator = evaluator
        self.grid = grid

    def __call__(self, x: float) -> float:
        return self.evaluator(x)


