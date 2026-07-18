"""Tests for get_from_pdf_pointwise and get_from_pdf_fft."""

import numpy as np
import pytest
from scipy.stats import norm, expon

from characteristic_functions import ProbabilityDensity, get_from_pdf_pointwise, get_from_pdf_fft


TOL = 1e-6
TOL_FFT = 1e-4


# --- Densities ---

def standard_normal_density() -> ProbabilityDensity:
    return ProbabilityDensity(norm.pdf, lower_for_numerics=-8.0, upper_for_numerics=8.0)


def standard_exponential_density() -> ProbabilityDensity:
    return ProbabilityDensity(expon.pdf, lower_for_numerics=0.0, upper_for_numerics=40.0)


# --- Closed-form characteristic functions ---

def standard_normal_cf(t: float) -> complex:
    """φ(t) = exp(-t²/2)"""
    return complex(np.exp(-t**2 / 2), 0.0)


def standard_exponential_cf(t: float) -> complex:
    """φ(t) = 1 / (1 - it)  for Exp(1)"""
    return 1.0 / (1.0 - 1j * t)


# --- Pointwise tests ---

class TestPointwiseStandardNormal:
    def setup_method(self):
        self.phi = get_from_pdf_pointwise(standard_normal_density())

    @pytest.mark.parametrize("t", [0.0, 0.5, 1.0, 2.0, -1.0])
    def test_real_part(self, t):
        assert abs(self.phi(t).real - standard_normal_cf(t).real) < TOL

    @pytest.mark.parametrize("t", [0.5, 1.0, 2.0, -1.0])
    def test_imag_part_is_zero(self, t):
        assert abs(self.phi(t).imag) < TOL

    def test_phi_zero_is_one(self):
        assert abs(self.phi(0) - 1.0) < TOL


class TestPointwiseExponential:
    def setup_method(self):
        self.phi = get_from_pdf_pointwise(standard_exponential_density())

    @pytest.mark.parametrize("t", [0.5, 1.0, 2.0])
    def test_value(self, t):
        assert abs(self.phi(t) - standard_exponential_cf(t)) < TOL

    def test_phi_zero_is_one(self):
        assert abs(self.phi(0) - 1.0) < TOL


# --- FFT tests ---

class TestFFTStandardNormal:
    def setup_method(self):
        self.phi = get_from_pdf_fft(standard_normal_density(), grid_size=1024)

    def test_phi_zero_is_one(self):
        assert abs(self.phi(0) - 1.0) < TOL

    @pytest.mark.parametrize("t", [0.5, 1.0, 2.0, -1.0])
    def test_real_part(self, t):
        assert abs(self.phi(t).real - standard_normal_cf(t).real) < TOL_FFT

    @pytest.mark.parametrize("t", [0.5, 1.0, 2.0, -1.0])
    def test_imag_part_is_zero(self, t):
        assert abs(self.phi(t).imag) < TOL_FFT

    def test_returns_zero_beyond_nyquist(self):
        dx = 16.0 / 1024
        t_beyond = np.pi / dx * 1.1
        assert self.phi(t_beyond) == 0j


class TestFFTExponential:
    def setup_method(self):
        self.phi = get_from_pdf_fft(standard_exponential_density(), grid_size=2048)

    def test_phi_zero_is_one(self):
        assert abs(self.phi(0) - 1.0) < TOL_FFT

    @pytest.mark.parametrize("t", [0.5, 1.0, 2.0])
    def test_value(self, t):
        assert abs(self.phi(t) - standard_exponential_cf(t)) < TOL_FFT


# --- Validation tests ---

class TestFFTValidation:
    def test_raises_on_infinite_bounds(self):
        pdf = ProbabilityDensity(norm.pdf)
        with pytest.raises(ValueError, match="finite"):
            get_from_pdf_fft(pdf, grid_size=64)

    def test_raises_on_zero_sample_size(self):
        pdf = ProbabilityDensity(norm.pdf, lower_for_numerics=-4.0, upper_for_numerics=4.0)
        with pytest.raises(ValueError, match="positive"):
            get_from_pdf_fft(pdf, grid_size=0)
