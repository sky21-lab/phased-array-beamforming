"""Uniform Planar Array (UPA) model and 3D beamforming."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array import C0


@dataclass
class PlanarArrayConfig:
    n_cols: int           # elements along x
    n_rows: int           # elements along y
    spacing_x_m: float    # element spacing along x [m]
    spacing_y_m: float    # element spacing along y [m]
    design_freq_hz: float

    @property
    def n_elements(self) -> int:
        return self.n_cols * self.n_rows


class UniformPlanarArray:
    """
    UPA lying in the x-y plane, boresight along +z.

    Angle convention
    ----------------
    * azimuth   phi   : measured from +x toward +y
    * elevation theta : measured from +z (boresight); 0° = broadside, 90° = grazing
    """

    def __init__(self, cfg: PlanarArrayConfig) -> None:
        self.cfg = cfg
        mx = np.arange(cfg.n_cols) - (cfg.n_cols - 1) / 2.0
        ny = np.arange(cfg.n_rows) - (cfg.n_rows - 1) / 2.0
        X, Y = np.meshgrid(mx * cfg.spacing_x_m, ny * cfg.spacing_y_m, indexing='xy')
        self.x = X.ravel()
        self.y = Y.ravel()
        self.n_elements = self.x.size

    def wavelength(self, freq_hz: float) -> float:
        return C0 / freq_hz

    @staticmethod
    def direction_cosines(az_deg: float, el_deg: float):
        az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
        u = np.sin(el) * np.cos(az)
        v = np.sin(el) * np.sin(az)
        w = np.cos(el)
        return u, v, w

    def steering_vector(self, az_deg: float, el_deg: float, freq_hz: float) -> np.ndarray:
        k = 2.0 * np.pi / self.wavelength(freq_hz)
        u, v, _ = self.direction_cosines(az_deg, el_deg)
        return np.exp(1j * k * (self.x * u + self.y * v))

    def tx_weights(self, az_deg: float, el_deg: float, freq_hz: float) -> np.ndarray:
        return self.steering_vector(az_deg, el_deg, freq_hz) / np.sqrt(self.n_elements)

    def rx_weights(self, az_deg: float, el_deg: float, freq_hz: float) -> np.ndarray:
        return self.steering_vector(az_deg, el_deg, freq_hz).conj() / self.n_elements

    def array_factor(self, az_steer, el_steer, az_grid, el_grid, freq_hz, mode='tx'):
        """
        Normalized power pattern over the (azimuth, elevation) grid.

        Returns
        -------
        ndarray of shape (len(el_grid), len(az_grid)), values in [0, 1].
        """
        w = self.tx_weights(az_steer, el_steer, freq_hz) if mode == 'tx' \
            else self.rx_weights(az_steer, el_steer, freq_hz)

        k = 2.0 * np.pi / self.wavelength(freq_hz)
        AZ, EL = np.meshgrid(az_grid, el_grid, indexing='xy')
        u = np.sin(EL) * np.cos(AZ)
        v = np.sin(EL) * np.sin(AZ)

        phase = k * (self.x[:, None, None] * u[None, :, :]
                     + self.y[:, None, None] * v[None, :, :])
        resp = np.abs(np.einsum('n,nij->ij', w.conj(), np.exp(1j * phase))) ** 2
        return resp / resp.max()