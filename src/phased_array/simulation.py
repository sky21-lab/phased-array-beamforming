from __future__ import annotations

import numpy as np
import pandas as pd
from .array import UniformLinearArray, ArrayConfig
from .beamformer import PhasedArrayBeamformer


def _narrowband_channel(
    array: UniformLinearArray,
    freq_hz: float,
    theta_tx_deg: float,
    theta_rx_deg: float,
    distance_m: float,
) -> np.ndarray:
    """
    MIMO channel H(f) = (lambda / (4 pi d)) * a_rx(theta_rx) a_tx(theta_tx)^T
    for a single LoS path. Returns shape (N_rx, N_tx).
    """
    lam = array.wavelengthumber(freq_hz) if False else array.wavelength(freq_hz)
    a_tx = array.steering_vector(theta_tx_deg, freq_hz)
    a_rx = array.steering_vector(theta_rx_deg, freq_hz)
    alpha = lam / (4.0 * np.pi * distance_m)
    return alpha * np.outer(a_rx, a_tx.conj())


def simulate_links(
    freq_df: pd.DataFrame,
    cfg: ArrayConfig,
    theta_tx_deg: float,
    theta_rx_deg: float,
    distance_m: float = 100.0,
) -> pd.DataFrame:
    """
    For each row in `freq_df` (must contain 'frequency_hz'), compute:
      - TX beam gain toward theta_tx
      - RX beam gain toward theta_rx
      - End-to-end complex channel gain after TX/RX beamforming
      - Received power (dB) assuming 0 dBm EIRP per tone

    Returns a DataFrame with the original columns plus simulation outputs.
    """
    arr = UniformLinearArray(cfg)
    bf = PhasedArrayBeamformer(arr)

    out_rows = []
    for _, row in freq_df.iterrows():
        f = float(row["frequency_hz"])
        H = _narrowband_channel(arr, f, theta_tx_deg, theta_rx_deg, distance_m)

        w_tx = bf.tx_weights(theta_tx_deg, f)
        w_rx = bf.rx_weights(theta_rx_deg, f)

        g = w_rx.conj() @ H @ w_tx                 # scalar complex gain
        g_tx = np.abs(w_tx.conj() @ arr.steering_vector(theta_tx_deg, f))
        g_rx = np.abs(w_rx.conj() @ arr.steering_vector(theta_rx_deg, f))

        out_rows.append({
            **row.to_dict(),
            "freq_hz": f,
            "tx_gain_lin": float(g_tx),
            "rx_gain_lin": float(g_rx),
            "channel_gain_lin": float(np.abs(g)),
            "rx_power_dbm": float(20.0 * np.log10(np.abs(g) + 1e-30)),
        })
    return pd.DataFrame(out_rows)


def run_simulation(
    freq_df: pd.DataFrame,
    n_elements: int = 16,
    spacing_lambda: float = 0.5,
    design_freq_hz: float = 28e9,
    theta_tx_deg: float = 20.0,
    theta_rx_deg: float = 20.0,
    distance_m: float = 100.0,
) -> pd.DataFrame:
    """Convenience entry point."""
    lam0 = 299_792_458.0 / design_freq_hz
    cfg = ArrayConfig(
        n_elements=n_elements,
        spacing_m=spacing_lambda * lam0,
        design_freq_hz=design_freq_hz,
    )
    return simulate_links(freq_df, cfg, theta_tx_deg, theta_rx_deg, distance_m)