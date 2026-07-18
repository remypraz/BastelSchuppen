from typing import Callable, Literal

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, Akima1DInterpolator, make_interp_spline


InterpolationMethod = Literal['linear', 'cubic', 'pchip', 'akima']


def _build_core(
    xs: np.ndarray,
    ys: np.ndarray,
    interp_method: InterpolationMethod,
) -> Callable:
    if interp_method == 'linear':
        return make_interp_spline(xs, ys, k=1)
    if interp_method == 'cubic':
        return CubicSpline(xs, ys, extrapolate=True)
    if interp_method == 'pchip':
        return PchipInterpolator(xs, ys, extrapolate=True)
    if interp_method == 'akima':
        return Akima1DInterpolator(xs, ys, extrapolate=True)
    raise ValueError(f"Unknown interpolation method: {interp_method!r}")


def _wrap_real(
    core: Callable,
    lower_for_numerics: float,
    upper_for_numerics: float
) -> Callable[[float], float]:

    def f(x: float) -> float:
        if x < lower_for_numerics or x > upper_for_numerics:
            return 0.0
        return float(core(x))  # 'linear': core extrapolates

    return f

def interpolate_real(
    xs: np.ndarray,
    ys: np.ndarray,
    lower_for_numerics: float = -np.inf,
    upper_for_numerics: float = np.inf,
    interp_method: InterpolationMethod = 'pchip'
) -> Callable[[float], float]:
    """Interpolate a real-valued function from a discrete sample.

    Args:
        xs: Sample points (must be sorted in ascending order).
        ys: Function values at xs.
        lower_for_numerics: Left endpoint of the support; f returns 0 for x < lower.
        upper_for_numerics: Right endpoint of the support; f returns 0 for x > upper.
        interp_method: Interpolation scheme within the data range.

    Returns:
        A callable f(x) -> float.
    """
    core = _build_core(xs, ys, interp_method)
    return _wrap_real(core, lower_for_numerics, upper_for_numerics)


def interpolate_complex(
    xs: np.ndarray,
    ys: np.ndarray,
    lower_for_numerics: float = -np.inf,
    upper_for_numerics: float = np.inf,
    interp_method: InterpolationMethod = 'cubic'
) -> Callable[[float], complex]:
    """Interpolate a complex-valued function from a discrete sample.

    Real and imaginary parts are interpolated independently.

    Args:
        xs: Sample points (must be sorted in ascending order).
        ys: Complex function values at xs.
        lower_for_numerics: Left endpoint of the support; f returns 0 for x < lower.
        upper_for_numerics: Right endpoint of the support; f returns 0 for x > upper.
        interp_method: Interpolation scheme within the data range.

    Returns:
        A callable f(x) -> complex.
    """
    real_f = interpolate_real(xs, ys.real, lower_for_numerics, upper_for_numerics, interp_method)
    imag_f = interpolate_real(xs, ys.imag, lower_for_numerics, upper_for_numerics, interp_method)

    def f(x: float) -> complex:
        return complex(real_f(x), imag_f(x))

    return f
