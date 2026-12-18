from __future__ import annotations

import numpy as np
from .array import UniformLinearArray


class PhasedArrayBeamformer:
    """
    Narrowband and wideband beamforming for a ULA.

    Conventions
    -----------
    * TX weights  w_tx = a(theta0, f) / sqrt(N)        (conventional BF)
    * RX weights  w_rx = a(theta0, f) / N              (MRT / MRC for unit-power signals)
    * Array factor AF(theta) = |w^H a(theta)|^2, normalized to 1 at boresight.
    """

    def __init__(self, array: UniformLinearArray) -> None:
        self.array = array

    # ---------- weights ----------
    def tx_weights(self, theta0_deg: float, freq_hz: float) -> np.ndarray:
        a = self.array.steering_vector(theta0_deg, freq_hz)
        return a / np.sqrt(self.array.cfg.n_elements)

    def rx_weights(self, theta0_deg: float, freq_hz: float) -> np.ndarray:
        a = self.array.steering_vector(theta0_deg, freq_hz)
        return a.conj() / self.array.cfg.n_elements

    # ---------- patterns ----------
    def array_factor(
        self,
        theta0_deg: float,
        theta_grid_deg: np.ndarray,
        freq_hz: float,
        mode: str = "tx",
    ) -> np.ndarray:
        """Normalized power pattern |w^H a(theta)|^2 / max over the grid."""
        w = self.tx_weights(theta0_deg, freq_hz) if mode == "tx" \
            else self.rx_weights(theta0_deg, freq_hz)
        A = self.array.manifold(theta_grid_deg, freq_hz)        # (N, M)
        resp = np.abs(w.conj() @ A) ** 2                        # (M,)
        return resp / resp.max()

    def pattern_db(
        self,
        theta0_deg: float,
        theta_grid_deg: np.ndarray,
        freq_hz: float,
        mode: str = "tx",
    ) -> np.ndarray:
        af = self.array_factor(theta0_deg, theta_grid_deg, freq_hz, mode=mode)
        return 10.0 * np.log10(np.clip(af, 1e-12, None))

    # ---------- wideband ----------
    def wideband_pattern_db(
        self,
        theta0_deg: float,
        theta_grid_deg: np.ndarray,
        freqs_hz: np.ndarray,
        mode: str = "tx",
    ) -> np.ndarray:
        """
        Returns a (len(freqs), len(theta)) array of patterns in dB.
        Weights are computed at each frequency (true-time-delay per subband).
        """
        out = np.empty((len(freqs_hz), len(theta_grid_deg)))
        for i, f in enumerate(freqs_hz):
            out[i, :] = self.pattern_db(theta0_deg, theta_grid_deg, f, mode=mode)
        return out