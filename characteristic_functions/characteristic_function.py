from typing import Callable

import numpy as np


class CharacteristicFunction:
    def __init__(
            self,
            core: Callable[[float], complex],
    ) -> None:
        self.core = core

    def __call__(self, x: float) -> complex:
        return self.core(x)

class CharacteristicFunctionNumerical(CharacteristicFunction):
    def __init__(
            self,
            chf: CharacteristicFunction,
            lower_for_numerics: float = -np.inf,
            upper_for_numerics: float = np.inf,
            grid_size: int | None = 1024,
    ) -> None:
        self.chf = chf
        self.lower_for_numerics = lower_for_numerics
        self.upper_for_numerics = upper_for_numerics
        self.grid_size = grid_size

    def __call__(self, x: float) -> complex:
        return self.chf(x)