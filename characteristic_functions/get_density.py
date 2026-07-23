import numpy as np
from scipy import integrate

from .characteristic_function import CharacteristicFunction
from .interpolator import interpolate_real
from .probability_density import ProbabilityDensity


def get_from_characteristic_function_pointwise(
        chf: CharacteristicFunction,
        quad_kwargs: dict | None = None,
) -> ProbabilityDensity:
    """Return the PDF f(x) = (1/2π) ∫ φ(t) e^{-itx} dt via pointwise numerical integration.

    Args:
        chf: Characteristic function φ(t) with finite lower_for_numerics and upper_for_numerics.
        quad_kwargs: Extra keyword arguments forwarded to scipy.integrate.quad.

    Returns:
        A ProbabilityDensity callable on the entire real line.
    """
    t_min = chf.lower_for_numerics
    t_max = chf.upper_for_numerics
    kw = quad_kwargs or {}

    def f(x: float) -> float:
        integrand = lambda t: (chf(t) * np.exp(-1j * t * x)).real
        result, _ = integrate.quad(integrand, t_min, t_max, **kw)
        return result / (2.0 * np.pi)

    return ProbabilityDensity(f)


def get_from_characteristic_function_fft(
        chf: CharacteristicFunction,
        grid_size: int = 1024
) -> ProbabilityDensity:
    """Return the PDF f(x) = (1/2π) ∫ φ(t) e^{-itx} dt via FFT.

    Exact discrete inverse of get_from_pdf_fft: evaluates φ on the left-endpoint
    t-grid [0, dt, …, (N/2−1)dt, −N/2·dt, …, −dt] (FFT order), applies a phase
    correction for the midpoint x-grid, then recovers f via FFT.

    The formula is: f_n = (1/(b−a)) · FFT[φ(t_k) · e^{−i·t_k·x_offset}][n]
    where x_offset = a + ½dx is stored in chf.x_midpoint_offset.

    The output x-grid x_n = x_offset + n·dx is already sorted in ascending order;
    no fftshift is needed.

    Args:
        chf: Characteristic function with finite lower_for_numerics and upper_for_numerics.
            If produced by get_from_pdf_fft, chf.x_midpoint_offset enables exact inversion.
            Otherwise the x-grid is centred at 0.
        grid_size: Number of grid points N. Must match the N used in get_from_pdf_fft
            for an exact roundtrip. A power of 2 is strongly recommended.

    Returns:
        A ProbabilityDensity on the Nyquist x-interval [a, b] = [x_offset − ½dx, x_offset + (N−½)dx].
    """
    t_min = chf.lower_for_numerics
    t_max = chf.upper_for_numerics
    if not (np.isfinite(t_min) and np.isfinite(t_max)):
        raise ValueError(
            "chf.lower_for_numerics and chf.upper_for_numerics must be finite; "
            "set them when constructing CharacteristicFunction."
        )
    if grid_size <= 1:
        raise ValueError("grid_size must be greater than 1. A power of 2 is strongly recommended.")

    # The fftshifted t-grid has N points and N-1 intervals, so dt = range / (N-1).
    dt = (t_max - t_min) / (grid_size - 1)
    dx = 2.0 * np.pi / (grid_size * dt)
    b_minus_a = grid_size * dx  # = 2π / dt

    # x_midpoint_offset = a + ½dx; default centres the x-grid at 0.
    if chf.x_midpoint_offset is not None:
        x_midpoint_offset = chf.x_midpoint_offset
    else:
        x_midpoint_offset = -(grid_size - 1) / 2.0 * dx

    # Left-endpoint t-grid in FFT order: [0, dt, …, (N/2-1)dt, -N/2·dt, …, -dt]
    # fftfreq(N) * N gives [0, 1, …, N/2-1, -N/2, …, -1], so multiplying by dt gives t_k.
    t_unshifted = np.fft.fftfreq(grid_size) * grid_size * dt
    phi_vals = np.array([chf(t) for t in t_unshifted])

    # Phase correction for the midpoint x-grid offset
    phase = np.exp(-1j * t_unshifted * x_midpoint_offset)

    # Exact inverse: f_n = (1/(b-a)) * FFT[φ * phase][n], output already sorted
    f_vals = (np.fft.fft(phi_vals * phase) / b_minus_a).real

    x_grid = x_midpoint_offset + np.arange(grid_size) * dx
    a = x_midpoint_offset - 0.5 * dx
    b = a + b_minus_a

    f_interp = interpolate_real(x_grid, f_vals, lower_for_numerics=a, upper_for_numerics=b)
    return ProbabilityDensity(f_interp, lower_for_numerics=a, upper_for_numerics=b)
