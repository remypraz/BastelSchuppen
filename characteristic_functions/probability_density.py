from typing import Callable

import numpy as np


class ProbabilityDensity:
    def __init__(
            self,
            pdf: Callable[[float], float],
            lower_for_numerics = -np.inf,
            upper_for_numerics = np.inf,
    ) -> None:
        self.pdf = pdf
        self.lower_for_numerics = lower_for_numerics
        self.upper_for_numerics = upper_for_numerics

    def __call__(self, x: float) -> float:
        return self.pdf(x)
    