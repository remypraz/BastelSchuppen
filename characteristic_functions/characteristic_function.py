from typing import Callable

import numpy as np


class CharacteristicFunction:
    def __init__(
            self,
            chf: Callable[[float], complex],
            lower_for_numerics: float = -np.inf,
            upper_for_numerics: float = np.inf
    ) -> None:
        self.chf = chf
        self.lower = lower_for_numerics
        self.upper = upper_for_numerics

    def __call__(self, x: float) -> complex:
        return self.chf(x)
