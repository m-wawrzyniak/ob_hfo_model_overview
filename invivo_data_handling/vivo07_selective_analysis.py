"""
vivo06_sliding_psd.py

Generates an interactive Plotly sliding-window Welch PSD animation (.html) for a
chosen channel and time window from an in vivo `.nwb` recording.
"""

from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from pynwb import NWBHDF5IO
from pynwb.base import TimeSeries
from scipy import signal

from src.pipeline.pipe05_visualization.vis_style import PSD_BAND_COLORS

logger = logging.getLogger(__name__)

DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "Theta": (3.5, 8.5),
    "Beta": (12.0, 25.0),
    "LowGamma": (25.0, 70.0),
    "HighGamma": (70.0, 100.0),
    "HFO": (130.0, 180.0),
}


def _resolve_channel_timeseries(ecephys, channel: str, prefer_filtered: bool = True) -> tuple[str, TimeSeries]:
    """
    Resolves user-supplied channel name (e.g. 'AMP-A1-001', 'LFP_AMP-A1-001',
    or 'LFP_AMP-A1-001_filtered') to the matching `TimeSeries` in `ecephys`.
    """
    base = channel.strip()
    if base.endswith("_filtered"):
        candidates = [base]
    else:
        prefixed = base if base.startswith("LFP_") else f"LFP_{base}"
        if prefer_filtered:
            candidates = [f"{prefixed}_filtered", prefixed, base]
        else:
            candidates = [prefixed, base, f"{prefixed}_filtered"]

    for name in candidates:
        if name in ecephys.data_interfaces and isinstance(ecephys[name], TimeSeries):
            return name, ecephys[name]

    raise KeyError(
        f"Channel '{channel}' not found in NWB `ecephys` (checked candidates: {candidates})."
    )


def _decimate_trace(
    t_s: np.ndarray,
    sig: np.ndarray,
    target_fs_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Anti-alias resamples `(t_s, sig)` down to `target_fs_hz` if `fs > target_fs_hz`."""
    if len(t_s) < 2:
        return t_s, sig, 0.0

    fs_in = 1.0 / float(np.median(np.diff(t_s)))
    if fs_in <= target_fs_hz * 1.05:
        return t_s, sig, fs_in

    ratio = Fraction(target_fs_hz / fs_in).limit_denominator(100)
    up, down = ratio.numerator, ratio.denominator
    sig_ds = signal.resample_poly(sig, up=up, down=down, axis=-1)
    fs_out = fs_in * (up / down)
    t_ds = t_s[0] + np.arange(len(sig_ds)) / fs_out
    return t_ds, sig_ds, fs_out


def plot_sliding_psd_animation(
    nwb_path: str | Path,
    channel: str,
    output_html: str | Path,
    t_range_s: tuple[float, float] | None = None,
    window_ms: float = 250.0,
    step_ms: float = 25.0,
    fps: float = 12.5,
    x_limit: tuple[float, float] = (0.0, 250.0),
    prefer_filtered: bool = True,
    target_fs_hz: float = 1000.0,
    bands: dict[str, tuple[float, float]] | None = None,
    title_prefix: str | None = None,
) -> Path | None:
    """
    Generates an interactive Plotly animation of Welch PSD evolving across
    sliding time windows `[t, t + window_ms]` shifted by `step_ms`.

    Parameters
    ----------
    nwb_path : str | Path
        Path to the `.nwb` file.
    channel : str
        Channel name to analyze (e.g., `'AMP-A1-001'`, `'LFP_AMP-A1-001'`,
        or `'LFP_AMP-A1-001_filtered'`).
    output_html : str | Path
        Exact destination file path for the generated `.html` animation
        (including filename).
    t_range_s : tuple[float, float] | None, default None
        Time window `(t_start_s, t_end_s)` in seconds to animate. Strongly
        recommended for long in vivo recordings to keep frame count and HTML
        size responsive. If None, uses the full recording.
    window_ms : float, default 250.0
        Sliding Welch window length in milliseconds.
    step_ms : float, default 25.0
        Step size between consecutive frames in milliseconds.
    fps : float, default 12.5
        Playback frame rate (frames per second) when pressing Play (`fps > 0`).
    x_limit : tuple[float, float], default (0.0, 250.0)
        Frequency display range `(f_min, f_max)` in Hz.
    prefer_filtered : bool, default True
        If True and `channel` does not explicitly end with `_filtered`, uses
        `LFP_<channel>_filtered` when present in `ecephys`, falling back to raw.
    target_fs_hz : float, default 1000.0
        Internal resampling ceiling (Hz) prior to Welch PSD calculation for fast
        execution and compact HTML size (automatically raised if `2.5 * x_limit[1]`
        is higher).
    bands : dict[str, tuple[float, float]] | None, default None
        Canonical frequency bands for shaded background highlights.
    title_prefix : str | None, default None
        Optional title prefix (defaults to NWB filename stem).

    Returns
    -------
    Path | None
        Path to the saved `.html` file, or None if skipped.
    """
    nwb_path = Path(nwb_path)
    out_path = Path(output_html)
    if not nwb_path.exists():
        raise FileNotFoundError(f"NWB file not found: {nwb_path}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}.")

    frame_duration_ms = max(1, int(round(1000.0 / float(fps))))

    with NWBHDF5IO(str(nwb_path), mode="r") as io:
        nwbfile = io.read()
        if "ecephys" not in nwbfile.processing:
            raise KeyError("'ecephys' processing module not found in NWB file.")
        ecephys = nwbfile.processing["ecephys"]

        resolved_name, ts = _resolve_channel_timeseries(
            ecephys, channel=channel, prefer_filtered=prefer_filtered
        )
        fs_raw = float(ts.rate)
        start_s = float(getattr(ts, "starting_time", 0.0))
        n_total = len(ts.data)
        unit = getattr(ts, "unit", "uV") or "uV"

        # Lazy slice only the requested time window from HDF5
        if t_range_s is not None:
            t0_req, t1_req = float(t_range_s[0]), float(t_range_s[1])
            idx0 = max(0, int(np.floor((t0_req - start_s) * fs_raw)))
            idx1 = min(n_total, int(np.ceil((t1_req - start_s) * fs_raw)) + 1)
        else:
            idx0, idx1 = 0, n_total

        if idx1 - idx0 < 8:
            logger.warning(f"Signal slice too short for '{resolved_name}'. Skipping animation.")
            return None

        sig_raw = np.asarray(ts.data[idx0:idx1], dtype=np.float64)
        t_raw = start_s + np.arange(idx0, idx1) / fs_raw

    # Decimate to target_fs_hz (Nyquist >= 500 Hz > 250 Hz x_limit) for fast Welch & compact HTML
    decim_fs = max(float(target_fs_hz), 2.5 * float(x_limit[1]))
    t_arr, sig_active, fs = _decimate_trace(t_raw, sig_raw, target_fs_hz=decim_fs)
    dt_s = 1.0 / fs

    win_s = float(window_ms) / 1000.0
    st_s = float(step_ms) / 1000.0
    win_samples = int(round(win_s * fs))
    step_samples = max(1, int(round(st_s * fs)))

    if len(sig_active) < win_samples or win_samples < 8:
        logger.warning(
            f"Signal slice ({len(sig_active) * dt_s:.3f} s) shorter than window_ms={window_ms} ms "
            f"for '{resolved_name}'. Skipping animation."
        )
        return None

    n_est_frames = (len(sig_active) - win_samples) // step_samples + 1
    if n_est_frames > 2000:
        logger.warning(
            f"Generating {n_est_frames} frames may produce a large HTML file; "
            f"consider narrowing `t_range_s` or increasing `step_ms`."
        )

    logger.info(
        f"[SlidingPSD] '{resolved_name}' | span={t_arr[0]:.2f}–{t_arr[-1]:.2f} s | "
        f"window={window_ms:.0f} ms, step={step_ms:.0f} ms, playback={fps:.1f} fps ({n_est_frames} frames)..."
    )

    frames_data = []
    freqs_cropped = None
    global_max_pwr = 0.0

    for start_idx in range(0, len(sig_active) - win_samples + 1, step_samples):
        end_idx = start_idx + win_samples
        seg = sig_active[start_idx:end_idx]
        t0 = float(t_arr[start_idx])
        t1 = t0 + win_s

        freqs, psd = signal.welch(seg, fs=fs, window="hann", nperseg=win_samples, scaling="density")
        f_mask = (freqs >= x_limit[0]) & (freqs <= x_limit[1])
        if freqs_cropped is None:
            freqs_cropped = np.round(freqs[f_mask], 3)
        psd_cropped = np.round(psd[f_mask], 6)

        if len(psd_cropped) == 0:
            continue

        local_max = float(np.max(psd_cropped))
        if local_max > global_max_pwr:
            global_max_pwr = local_max

        dom_idx = int(np.argmax(psd_cropped))
        frames_data.append(
            (t0, t1, psd_cropped, float(freqs_cropped[dom_idx]), float(psd_cropped[dom_idx]))
        )

    if not frames_data:
        return None

    safe_y_max = global_max_pwr * 1.15 if global_max_pwr > 0 else 1.0
    session_lbl = title_prefix or nwb_path.stem
    base_title = f"{session_lbl} — {resolved_name} ({fps:.1f} fps)"
    t0_init, t1_init, psd_init, dom_f_init, dom_p_init = frames_data[0]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=freqs_cropped,
                y=psd_init,
                mode="lines",
                line=dict(color="black", width=2.2),
                name="PSD",
                hovertemplate="Freq: %{x:.1f} Hz<br>Power: %{y:.3e}<extra></extra>",
            ),
            go.Scatter(
                x=[dom_f_init],
                y=[dom_p_init],
                mode="markers+text",
                marker=dict(color="crimson", size=10),
                text=[f"{dom_f_init:.1f} Hz"],
                textposition="top center",
                textfont=dict(color="crimson", size=12, family="Arial Black"),
                name="Dominant Peak",
            ),
        ]
    )

    active_bands = bands or DEFAULT_BANDS
    for band_name, (low, high) in active_bands.items():
        if high <= x_limit[0] or low >= x_limit[1]:
            continue
        color = PSD_BAND_COLORS.get(band_name, "blue")
        fig.add_vrect(
            x0=max(low, x_limit[0]),
            x1=min(high, x_limit[1]),
            fillcolor=color,
            opacity=0.20,
            layer="below",
            line_width=0,
            annotation_text=band_name,
            annotation_position="top",
            annotation_font=dict(size=11, color="black"),
        )

    plotly_frames = []
    slider_steps = []
    for t0, t1, psd_vals, dom_f, dom_p in frames_data:
        frame_name = f"{t0:.3f}-{t1:.3f} s"
        plotly_frames.append(
            go.Frame(
                name=frame_name,
                data=[
                    go.Scatter(x=freqs_cropped, y=psd_vals),
                    go.Scatter(x=[dom_f], y=[dom_p], text=[f"{dom_f:.1f} Hz"]),
                ],
                layout=go.Layout(
                    title_text=f"{base_title} | Window: {t0:.3f}–{t1:.3f} s | Peak: {dom_f:.1f} Hz"
                ),
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                args=[
                    [frame_name],
                    dict(
                        mode="immediate",
                        frame=dict(duration=frame_duration_ms, redraw=False),
                        transition=dict(duration=0),
                    ),
                ],
                label=f"{t0:.2f}",
            )
        )

    fig.frames = plotly_frames
    fig.update_layout(
        title=f"{base_title} | Window: {t0_init:.3f}–{t1_init:.3f} s | Peak: {dom_f_init:.1f} Hz",
        xaxis=dict(title="Frequency (Hz)", range=list(x_limit), dtick=20, showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title=f"Power Spectral Density ({unit}²/Hz)",
            range=[0, safe_y_max],
            showgrid=True,
            gridcolor="lightgray",
        ),
        plot_bgcolor="white",
        height=620,
        margin=dict(t=80, b=110),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.0,
                y=-0.18,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(
                        label=f"▶ Play ({fps:.1f} fps)",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=frame_duration_ms, redraw=False),
                                fromcurrent=True,
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                mode="immediate",
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.18,
                y=-0.16,
                len=0.82,
                currentvalue=dict(prefix="Window Start (s): ", visible=True, xanchor="right"),
                steps=slider_steps,
            )
        ],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), auto_open=False, include_plotlyjs="cdn")
    logger.info(f"[SlidingPSD] Saved animation ({len(frames_data)} frames @ {fps:.1f} fps) to {out_path}")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    rat = "RAT362"
    episode = "KET1"
    recording = "D"
    site = "AMP-A1DDR-010"

    out_html = Path(
        "/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/invivo_handling/invivo_data/" + f"{rat}_{episode}_{recording}/{site}_anim_spectr.html"
    )

    plot_sliding_psd_animation(
        nwb_path=f"/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/invivo_handling/invivo_data/{rat}_{episode}_{recording}/{rat}_{episode}_{recording}.nwb",
        channel=site,       # Automatically resolves to LFP_AMP-A1-001_filtered (or raw if unfiltered)
        output_html=out_html,
        t_range_s=(60.0, 70.0),   # 10 s window -> 391 frames @ 25 ms step
        window_ms=100.0,
        step_ms=10.0,
        fps=5.0,                   # Playback rate: 10 frames per second (100 ms/frame)
        x_limit=(0.0, 250.0),
    )