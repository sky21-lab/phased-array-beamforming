"""
Demo: build a frequency DataFrame, run TX/RX beamforming, and plot results.

Run with:
    uv run python scripts/demo.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from phased_array import (
    ArrayConfig,
    UniformLinearArray,
    PhasedArrayBeamformer,
    run_simulation,
)


def build_frequency_dataframe() -> pd.DataFrame:
    """
    Example input DataFrame: a 5G-NR-like FR2 carrier with 8 subbands.
    Columns: frequency_hz, channel_id, power_dbm.
    """
    fc = 28.0e9
    bw = 400e6
    n = 8
    freqs = np.linspace(fc - bw / 2, fc + bw / 2, n)
    return pd.DataFrame({
        "frequency_hz": freqs,
        "channel_id": np.arange(n),
        "power_dbm": np.linspace(-60, -50, n),
    })


def plot_patterns(bf: PhasedArrayBeamformer, theta0: float, freqs: np.ndarray):
    theta = np.linspace(-90, 90, 721)
    fig, ax = plt.subplots(figsize=(8, 5))
    for f in freqs[[0, len(freqs) // 2, -1]]:
        p = bf.pattern_db(theta0, theta, f, mode="tx")
        ax.plot(theta, p, label=f"f = {f/1e9:.2f} GHz")
    ax.set_xlabel("Angle [deg]")
    ax.set_ylabel("Normalized power [dB]")
    ax.set_title(f"TX beam pattern steered to {theta0}° (wideband beam squint)")
    ax.set_ylim(-40, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()


def plot_rx_power(result_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(result_df["freq_hz"] / 1e9, result_df["rx_power_dbm"], "o-")
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("RX power [dBm] (0 dBm EIRP assumed)")
    ax.set_title("Received power per subband after TX/RX beamforming")
    ax.grid(alpha=0.3)
    fig.tight_layout()


def main() -> None:
    # ---- 1. Build input DataFrame -----------------------------------------
    freq_df = build_frequency_dataframe()
    print("Input DataFrame:")
    print(freq_df.to_string(index=False))
    print()

    # ---- 2. Array + beamformer -------------------------------------------
    fc = 28e9
    lam = 299_792_458.0 / fc
    cfg = ArrayConfig(n_elements=16, spacing_m=0.5 * lam, design_freq_hz=fc)
    arr = UniformLinearArray(cfg)
    bf = PhasedArrayBeamformer(arr)

    # ---- 3. Narrowband pattern + wideband squint -------------------------
    theta0 = 20.0
    freqs = freq_df["frequency_hz"].to_numpy()
    plot_patterns(bf, theta0, freqs)

    # ---- 4. End-to-end TX -> channel -> RX simulation --------------------
    result_df = run_simulation(
        freq_df,
        n_elements=cfg.n_elements,
        spacing_lambda=0.5,
        design_freq_hz=fc,
        theta_tx_deg=theta0,
        theta_rx_deg=theta0,
        distance_m=100.0,
    )
    print("Simulation results:")
    print(result_df.to_string(index=False))
    plot_rx_power(result_df)

    plt.show()


if __name__ == "__main__":
    main()