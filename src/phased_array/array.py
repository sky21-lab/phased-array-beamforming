from __future__ import annotations

import numpy as np
from dataclasses import dataclass

C0 = 299_792_458.0  # speed of light [m/s]


@dataclass
class ArrayConfig:
    """Hardware description of a uniform linear array (ULA)."""
    n_elements: int            # number of antenna elements
    spacing_m: float           # inter-element spacing [m] (typ. lambda/2)
    design_freq_hz: float      # center / design frequency [Hz]

    @property
    def design_wavelength(self) -> float:
        return C0 / self.design_freq_hz


class UniformLinearArray:
    """Uniform linear array (ULA) with isotropic elements."""

    def __init__(self, cfg: ArrayConfig) -> None:
        self.cfg = cfg
        self.n = np.arange(cfg.n_elements)

    # ---------- core primitives ----------
    def wavelength(self, freq_hz: float) -> float:
        return C0 / freq_hz

    def wavenumber(self, freq_hz: float) -> float:
        return 2.0 * np.pi / self.wavelength(freq_hz)

    def steering_vector(self, theta_deg: float, freq_hz: float) -> np.ndarray:
        """
        Narrowband steering vector a(theta, f) for a ULA.
        a_n = exp(j * k * d * n * sin(theta))
        """
        theta = np.deg2rad(theta_deg)
        k = self.wavenumber(freq_hz)
        phase = k * self.cfg.spacing_m * self.n * np.sin(theta)
        return np.exp(1j * phase)

    def manifold(self, theta_grid_deg: np.ndarray, freq_hz: float) -> np.ndarray:
        """Stack steering vectors for a grid of angles -> shape (N, len(theta))."""
        return np.column_stack(
            [self.steering_vector(t, freq_hz) for t in theta_grid_deg]
        )