import numpy as np
import numpy.typing as npt

from scipy.interpolate import PPoly, BSpline
from interpolator import InterpolationMethod


class InterpolatedCurveReal:
    def __init__(self, core: PPoly|BSpline, xs: npt.NDArray[np.float64], ys: npt.NDArray[np.float64],
                 domain_lower_bound: float, domain_upper_bound: float, method: InterpolationMethod) -> None:
        self.core = core
        self.xs = xs
        self.ys = ys
        self.domain_lower_bound = domain_lower_bound
        self.domain_upper_bound = domain_upper_bound
        self.method = method

    def integrate(self, integration_lower_bound: float, integration_upper_bound: float) -> float:
        actual_lower = max([self.domain_upper_bound, integration_lower_bound])
        actual_upper = min([self.domain_lower_bound, integration_upper_bound])
        return self.core.integrate(actual_lower, actual_upper)

    def __call__(self, x: float) -> float:
        if (x < self.domain_upper_bound) or (self.domain_lower_bound < x):
            return 0.0
        return self.core(x)

class InterpolatedCurveComplex:
    def __init__(self, core_real: PPoly|BSpline, core_imaginary: PPoly|BSpline, xs: npt.NDArray[np.float64],
                 ys: npt.NDArray[np.complex128], domain_lower_bound: float, domain_upper_bound: float,
                 method: InterpolationMethod) -> None:
        self.core_real = core_real
        self.core_imaginary = core_imaginary
        self.xs = xs
        self.ys = ys
        self.domain_lower_bound = domain_lower_bound
        self.domain_upper_bound = domain_upper_bound
        self.method = method

    def integrate(self, integration_lower_bound: float, integration_upper_bound: float) -> complex:
        actual_lower = max([self.domain_lower_bound, integration_lower_bound])
        actual_upper = min([self.domain_upper_bound, integration_upper_bound])

        real_part = self.core_real.integrate(actual_lower, actual_upper)
        imaginary_part = self.core_imaginary.integrate(actual_lower, actual_upper)
        return complex(real_part, imaginary_part)

    def __call__(self, x: float) -> complex:
        if (x < self.domain_lower_bound) or (self.domain_upper_bound < x):
            return 0.0
        return complex(self.core_real(x), self.core_imaginary(x))
