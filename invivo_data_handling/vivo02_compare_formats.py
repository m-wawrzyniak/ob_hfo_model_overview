"""
02_compare_formats.py

Overlays raw Intan (.rhd) traces against anti-alias downsampled (.nwb) traces
on the same subplots for identical channels and time windows.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pynwb import NWBHDF5IO

import paths
import rhd_reader
from vivo00_inspect_rhd import inspect_rhd, plot_rhd_channel

logger = logging.getLogger(__name__)


def _sanitize_nwb_name(raw_name: str) -> str:
    """Matches the sanitization rule used in `01_rhd_converter.py`."""
    return re.sub(r"[^0-9A-Za-z_.-]", "_", raw_name.strip())


def _extract_nwb_window(
    nwbfile,
    channel: str,
    t_range: tuple[float, float],
    lfp_prefix: str = "LFP_",
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """
    Retrieves `(t_window_s, y_window, is_digital, label)` for `channel` from `nwbfile`
    without loading the full waveform array into RAM.
    """
    ecephys = nwbfile.processing.get("ecephys")
    if ecephys is None:
        raise KeyError("Processing module 'ecephys' not found in NWB file.")

    t0, t1 = float(t_range[0]), float(t_range[1])

    # 1. Continuous TimeSeries (amplifier LFP_* or board ADC)
    candidates = [
        _sanitize_nwb_name(f"{lfp_prefix}{channel}"),
        _sanitize_nwb_name(channel),
    ]
    for name in candidates:
        if name in ecephys.data_interfaces:
            ts = ecephys[name]
            fs = float(ts.rate)
            start_s = float(getattr(ts, "starting_time", 0.0))
            n_total = len(ts.data)

            idx0 = max(0, int(np.floor((t0 - start_s) * fs)))
            idx1 = min(n_total, int(np.ceil((t1 - start_s) * fs)) + 1)
            if idx1 <= idx0:
                raise ValueError(f"No NWB samples in t_range=({t0}, {t1}) s for '{name}'.")

            y_slice = np.asarray(ts.data[idx0:idx1])
            t_slice = start_s + np.arange(idx0, idx1) / fs
            mask = (t_slice >= t0) & (t_slice <= t1)
            return t_slice[mask], y_slice[mask], False, name

    # 2. Digital input transitions stored in `ecephys/digital_events`
    if "digital_events" in ecephys.data_interfaces:
        df_dig = ecephys["digital_events"].to_dataframe()
        ch_df = df_dig[df_dig["channel"] == channel].sort_values("timestamp_s")

        # Determine initial logic state at t0 from the last edge before t0
        prior = ch_df[ch_df["timestamp_s"] <= t0]
        if not prior.empty:
            init_state = int(prior.iloc[-1]["state"])
        elif not ch_df.empty:
            # Before first recorded edge: inverse of first transition's target state
            init_state = 1 - int(ch_df.iloc[0]["state"])
        else:
            init_state = 0

        in_win = ch_df[(ch_df["timestamp_s"] > t0) & (ch_df["timestamp_s"] <= t1)]
        t_pts = np.concatenate(([t0], in_win["timestamp_s"].to_numpy(dtype=float), [t1]))
        s_pts = np.concatenate(([init_state], in_win["state"].to_numpy(dtype=int), [init_state if in_win.empty else int(in_win.iloc[-1]["state"])]))
        return t_pts, s_pts, True, f"digital_events[{channel}]"

    raise KeyError(
        f"Channel '{channel}' not found in NWB `ecephys` (checked {candidates} and `digital_events`)."
    )


def compare_rhd_and_nwb(
    rhd_path: str | Path,
    nwb_path: str | Path,
    channels: list[str] | tuple[str, ...] = ("AMP-A1-001", "ADC-001", "DIN-001"),
    t_range: tuple[float, float] = (2.0, 2.5),
    lfp_prefix: str = "LFP_",
    output_png: str | Path | None = None,
    show: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Plots raw `.rhd` channels and overlays the corresponding downsampled `.nwb`
    signals on top of each other in shared subplots.
    """
    rhd_path = Path(rhd_path)
    nwb_path = Path(nwb_path)
    if not nwb_path.exists():
        raise FileNotFoundError(f"NWB file not found: {nwb_path}")

    meta = inspect_rhd(rhd_path, header_only=True)
    rhd_data = rhd_reader.read_data(str(rhd_path))

    n_ch = len(channels)
    fig, axes = plt.subplots(n_ch, 1, figsize=(14, 3.2 * n_ch), sharex=True, squeeze=False)
    axes_flat = axes[:, 0]

    with NWBHDF5IO(str(nwb_path), mode="r") as io:
        nwbfile = io.read()

        for idx, (ax, ch) in enumerate(zip(axes_flat, channels)):
            # 1. Plot raw RHD trace underneath
            plot_rhd_channel(
                rhd_data,
                channel=ch,
                t_range=t_range,
                ax=ax,
                show=False,
            )
            # Style the RHD line so the overlaid NWB trace stands out clearly
            if ax.lines:
                ax.lines[-1].set_label(f"RHD raw ({meta['sample_rate_hz']:,.0f} Hz)")
                ax.lines[-1].set_alpha(0.65)
                ax.lines[-1].set_linewidth(0.9)

            # 2. Overlay NWB trace on top of the exact same Axes
            try:
                t_nwb, y_nwb, is_dig, nwb_label = _extract_nwb_window(
                    nwbfile, channel=ch, t_range=t_range, lfp_prefix=lfp_prefix
                )
                if is_dig:
                    ax.step(
                        t_nwb,
                        y_nwb,
                        where="post",
                        color="dodgerblue",
                        linestyle="--",
                        linewidth=1.6,
                        label=f"NWB ({nwb_label})",
                        zorder=4,
                    )
                else:
                    fs_nwb = 1.0 / float(np.median(np.diff(t_nwb))) if len(t_nwb) > 1 else 0.0
                    ax.plot(
                        t_nwb,
                        y_nwb,
                        color="crimson",
                        linewidth=1.2,
                        alpha=0.9,
                        label=f"NWB ({nwb_label}, {fs_nwb:,.0f} Hz)",
                        zorder=4,
                    )
            except (KeyError, ValueError) as exc:
                logger.warning(f"Could not overlay NWB channel '{ch}': {exc}")

            ax.set_title(
                f"{ch} — RHD vs. NWB ({t_range[0]:.2f}–{t_range[1]:.2f} s)",
                fontsize=12,
                fontweight="bold",
            )
            if idx < n_ch - 1:
                ax.set_xlabel("")
            ax.legend(loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()

    if output_png is not None:
        out_png = Path(output_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        logger.info(f"Saved format comparison figure to {out_png}")

    if show:
        plt.show()

    return fig, axes_flat


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    compare_rhd_and_nwb(
        rhd_path=paths.sample_rhd,
        nwb_path=paths.sample_nwb,
        channels=["AMP-A1-001", "ADC-001", "DIN-001"],
        t_range=(2.0, 2.5),
        show=True,
    )