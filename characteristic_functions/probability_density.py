from typing import Callable

class ProbabilityDensity:
    def __init__(
            self,
            core: Callable[[float], float],
    ) -> None:
        self.core = core

    def __call__(self, x: float) -> float:
        return self.core(x)


    