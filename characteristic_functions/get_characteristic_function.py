import numpy as np
from scipy import integrate

from .characteristic_function import CharacteristicFunction
from .interpolator import interpolate_complex
from .probability_density import ProbabilityDensity


def get_from_pdf_pointwise(
        pdf: ProbabilityDensity,
        quad_kwargs: dict | None = None,
) -> CharacteristicFunction:
    """Return the characteristic function φ(t) = E[e^{itX}] for a distribution given its PDF.

    Args:
        pdf: Probability density function f(x).
        quad_kwargs: Extra keyword arguments forwarded to scipy.integrate.quad.

    Returns:
        A callable φ such that φ(t) = ∫ e^{itx} f(x) dx.
    """
    lower = pdf.lower_for_numerics
    upper = pdf.upper_for_numerics
    kw = quad_kwargs or {}

    def phi(t: float) -> complex:
        real, _ = integrate.quad(lambda x: np.cos(t * x) * pdf(x), lower, upper, **kw)
        imag, _ = integrate.quad(lambda x: np.sin(t * x) * pdf(x), lower, upper, **kw)
        return complex(real, imag)

    return CharacteristicFunction(phi)

def get_from_pdf_fft(
        pdf: ProbabilityDensity,
        grid_size: int = 1024
) -> CharacteristicFunction:
    """Return the characteristic function φ(t) = E[e^{itX}] computed via FFT.

    Evaluates the PDF on a uniform grid of sample_size points over
    [pdf.lower_for_numerics, pdf.upper_for_numerics], applies the IFFT to obtain
    φ at the DFT frequency grid, then returns an interpolated CharacteristicFunction.

    The formula is: φ(t_k) ≈ (b - a) · exp(i · t_k · a) · IFFT[f][k]
    where a = lower_for_numerics, b = upper_for_numerics, t_k = 2πk / (N · dx).

    Args:
        pdf: Probability density with finite lower_for_numerics and upper_for_numerics.
        grid_size: Number of grid points N. Must be a positive integer;
            a power of 2 is strongly recommended for FFT efficiency.

    Returns:
        A CharacteristicFunction valid on the Nyquist interval [−π/dx, +π/dx] = [−πN/(b−a), +πN/(b−a)].
    """
    a = pdf.lower_for_numerics
    b = pdf.upper_for_numerics
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError(
            "pdf.lower_for_numerics and pdf.upper_for_numerics must be finite; "
            "set them when constructing ProbabilityDensity."
        )

    if grid_size <= 0:
        raise ValueError("grid_size must be a positive integer. A power of 2 is strongly recommended for efficiency.")

    dx = (b - a) / grid_size
    x_grid = a + (np.arange(grid_size) + 0.5) * dx
    f_vals = np.array([pdf(x) for x in x_grid])

    t_unshifted = np.fft.fftfreq(grid_size, d=dx) * 2.0 * np.pi
    phi_unshifted = (b - a) * np.exp(1j * t_unshifted * (a + 0.5 * dx)) * np.fft.ifft(f_vals)

    t_grid = np.fft.fftshift(t_unshifted)
    phi_vals = np.fft.fftshift(phi_unshifted)

    t_min, t_max = float(t_grid[0]), float(t_grid[-1])
    phi_interp = interpolate_complex(t_grid, phi_vals, lower_for_numerics=t_min, upper_for_numerics=t_max)

    return CharacteristicFunction(phi_interp, lower_for_numerics=t_min, upper_for_numerics=t_max)

