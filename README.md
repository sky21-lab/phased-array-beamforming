# Phased-Array Beamforming Simulator

Simulates TX and RX beamforming for a Uniform Linear Array (ULA) driven by a
pandas DataFrame of frequency information.

## Features

- **ULA model** with arbitrary element count, spacing, and design frequency.
- **Narrowband TX/RX beamforming** (conventional / MRT weights).
- **Wideband simulation** showing beam squint across a DataFrame of subbands.
- **End-to-end LoS link** simulation: TX beamformer → free-space channel →
  RX beamformer, reporting per-frequency received power.

## Quickstart

```bash
uv sync
uv run python scripts/demo.py
```

## Input DataFrame format

The simulator expects a `pandas.DataFrame` with at least a `frequency_hz` column.
Additional columns (e.g. `channel_id`, `power_dbm`) are preserved in the output.

| frequency_hz | channel_id | power_dbm |
|--------------|------------|-----------|
| 2.78e10      | 0          | -60.0     |
| 2.80e10      | 1          | -58.6     |
| ...          | ...        | ...       |

## Output

The simulation returns a DataFrame with extra columns:

- `tx_gain_lin` – TX beamformer gain toward the target angle.
- `rx_gain_lin` – RX combiner gain toward the target angle.
- `channel_gain_lin` – end-to-end complex channel magnitude after beamforming.
- `rx_power_dbm` – received power assuming 0 dBm EIRP per tone.