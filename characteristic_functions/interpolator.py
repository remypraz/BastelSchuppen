import numpy as np

from interpolated_curve import InterpolatedCurveReal, InterpolatedCurveComplex
from scipy.interpolate import CubicSpline, PchipInterpolator, Akima1DInterpolator, make_interp_spline, PPoly, BSpline
from typing import Literal


InterpolationMethod = Literal['linear', 'cubic', 'pchip', 'akima']

def _build_core(
    xs: np.ndarray,
    ys: np.ndarray,
    interp_method: InterpolationMethod,
) -> PPoly|BSpline:
    if interp_method == 'linear':
        return make_interp_spline(xs, ys, k=1)
    if interp_method == 'cubic':
        return CubicSpline(xs, ys, extrapolate=True)
    if interp_method == 'pchip':
        return PchipInterpolator(xs, ys, extrapolate=True)
    if interp_method == 'akima':
        return Akima1DInterpolator(xs, ys, extrapolate=True)
    raise ValueError(f"Unknown interpolation method: {interp_method!r}")

def interpolate_real(
    xs: np.ndarray,
    ys: np.ndarray,
    domain_lower_bound: float = -np.inf,
    domain_upper_bound: float = np.inf,
    interp_method: InterpolationMethod = 'pchip'
) -> InterpolatedCurveReal:
    """Interpolate a real-valued function from a discrete sample.

    Args:
        xs: Sample points (must be sorted in ascending order).
        ys: Function values at xs.
        domain_lower_bound: Left endpoint of the support; f returns 0 for x < lower.
        domain_upper_bound: Right endpoint of the support; f returns 0 for x > upper.
        interp_method: Interpolation scheme within the data range.

    Returns:
        An InterpolatedCurveReal
    """
    core = _build_core(xs, ys, interp_method)
    return InterpolatedCurveReal(core, xs, ys, domain_lower_bound, domain_upper_bound, interp_method)


def interpolate_complex(
    xs: np.ndarray,
    ys: np.ndarray,
    domain_lower_bound: float = -np.inf,
    domain_upper_bound: float = np.inf,
    interp_method: InterpolationMethod = 'cubic'
) -> InterpolatedCurveComplex:
    """Interpolate a complex-valued function from a discrete sample.

    Real and imaginary parts are interpolated independently.

    Args:
        xs: Sample points (must be sorted in ascending order).
        ys: Complex function values at xs.
        domain_lower_bound: Left endpoint of the support; f returns 0 for x < lower_bound_domain.
        domain_upper_bound: Right endpoint of the support; f returns 0 for x > upper_bound_domain.
        interp_method: Interpolation scheme within the data range.

    Returns:
        An InterpolatedCurveComplex
    """

    core_real = _build_core(xs, ys.real, interp_method)
    core_imaginary = _build_core(xs, ys.imag, interp_method)
    return InterpolatedCurveComplex(core_real, core_imaginary, xs, ys, domain_lower_bound, domain_upper_bound,
                                    interp_method)

def rescale_real(interpolation_in: InterpolatedCurveReal, scaling_factor: float) -> InterpolatedCurveReal:
    ys_rescaled = scaling_factor * interpolation_in.ys
    return interpolate_real(interpolation_in.xs, ys_rescaled, interpolation_in.domain_upper_bound,
                            interpolation_in.domain_lower_bound, interpolation_in.method)
