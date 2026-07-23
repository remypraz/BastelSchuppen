import numpy as np
from scipy.ndimage import interpolation

from characteristic_functions.probability_density import ProbabilityDensity
from characteristic_functions import interpolator
from interpolator import InterpolationMethod
from characteristic_functions.probability_density_discretized import ProbabilityDensityDiscretized, StateSpaceGrid


def build_from_density(
        density: ProbabilityDensity,
        lower_bound: float,
        upper_bound: float,
        grid_size: int = 1024,
        interpolation_method: InterpolationMethod = 'pchip'
) -> ProbabilityDensityDiscretized:
    grid = StateSpaceGrid(lower_bound, upper_bound, grid_size)
    xs = grid.grid_points
    ys = np.array([density(x) for x in xs])
    ys_non_negative = np.array([abs(y) for y in ys])
    interpolated_density_first_pass = interpolator.interpolate_real(xs, ys_non_negative, grid.lower_bound,
                                                                    grid.upper_bound, interpolation_method)
    full_probability_mass = interpolated_density_first_pass.integrate(grid.lower_bound, grid.upper_bound)
    interpolated_density = interpolator.rescale_real(interpolated_density_first_pass, 1 / full_probability_mass)
    return ProbabilityDensityDiscretized(interpolated_density, grid)
