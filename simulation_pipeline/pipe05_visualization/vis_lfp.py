import logging
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.patches as mpatches
import plotly.graph_objects as go
from scipy import signal

from src.pipeline.pipe03_NWBhandler.NWBReader import NWBReader
from src.pipeline.pipe05_visualization.vis_style import (
    PSD_BAND_COLORS,
    get_canonical_bands,
    draw_wavelet_band_brackets,
)

logger = logging.getLogger(__name__)


def _downsample_trace(
    t_arr: np.ndarray,
    y_arr: np.ndarray,
    target_fs_hz: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly strides a high-rate time series down to `target_fs_hz` for fast plotting."""
    if len(t_arr) < 2 or target_fs_hz <= 0:
        return t_arr, y_arr
    dt_ms = float(t_arr[1] - t_arr[0])
    if dt_ms <= 0:
        return t_arr, y_arr
    current_fs = 1000.0 / dt_ms
    step = max(1, int(round(current_fs / target_fs_hz)))
    if step == 1:
        return t_arr, y_arr
    return t_arr[::step], y_arr[::step]


def _read_ts_from_group(
    ecephys_grp: h5py.Group, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Reads (time_ms, data) directly from an already-open HDF5 /processing/ecephys group."""
    if name not in ecephys_grp:
        return np.array([]), np.array([])
    grp = ecephys_grp[name]
    if "data" not in grp:
        return np.array([]), np.array([])
    data = grp["data"][:]
    if "starting_time" in grp:
        st_ds = grp["starting_time"]
        start_s = float(st_ds[()])
        rate = float(st_ds.attrs.get("rate", 0.0))
        if rate > 0.0:
            t_ms = (np.arange(len(data), dtype=np.float64) / rate + start_s) * 1000.0
            return t_ms, data
    if "timestamps" in grp:
        return grp["timestamps"][:] * 1000.0, data
    return np.arange(len(data), dtype=np.float64), data


def _read_table_from_group(
    ecephys_grp: h5py.Group, name: str
) -> dict[str, np.ndarray | list]:
    """Reads an NWB DynamicTable from an already-open HDF5 group into a column dict."""
    if name not in ecephys_grp:
        return {}
    grp = ecephys_grp[name]
    col_names = grp.attrs.get("colnames", None)
    if col_names is None:
        col_names = [
            k
            for k, v in grp.items()
            if isinstance(v, h5py.Dataset) and k != "id" and not k.endswith("_index")
        ]
    else:
        col_names = [
            c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in col_names
        ]

    out: dict[str, np.ndarray | list] = {}
    for col in col_names:
        if col not in grp or f"{col}_index" in grp:
            continue
        arr = grp[col][:]
        if arr.ndim == 1 and arr.dtype.kind in ("S", "O"):
            out[col] = [
                x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr
            ]
        else:
            out[col] = arr
    return out


def plot_slfp(
    nwb_path: Path | None = None,
    vis_dir: Path | None = None,
    raw_name: str = "sLFP_raw",
    filt_name: str = "sLFP_filtered",
    output_filename: str = "sLFP_signal_plot.png",
    title_prefix: str = "Somatic sLFP",
    unit: str = "mV",
    *,
    preloaded_raw: tuple[np.ndarray, np.ndarray] | None = None,
    preloaded_filt: tuple[np.ndarray, np.ndarray] | None = None,
    max_plot_fs_hz: float = 1000.0,
    dpi: int = 180,
) -> None:
    """Plots raw and bandpass-filtered LFP signals with display downsampling."""
    if preloaded_raw is not None and preloaded_filt is not None:
        t_raw, raw_lfp = preloaded_raw
        t_filt, filt_lfp = preloaded_filt
    else:
        if nwb_path is None or not nwb_path.exists():
            logger.warning(f"Skipping LFP plot: {nwb_path} not found.")
            return
        t_raw, raw_lfp = NWBReader.fast_read_timeseries(
            nwb_path, f"processing/ecephys/{raw_name}"
        )
        t_filt, filt_lfp = NWBReader.fast_read_timeseries(
            nwb_path, f"processing/ecephys/{filt_name}"
        )

    if len(raw_lfp) == 0:
        logger.warning(f"No '{raw_name}' TimeSeries found in NWB dataset. Skipping.")
        return

    t_raw_ds, raw_ds = _downsample_trace(t_raw, raw_lfp, target_fs_hz=max_plot_fs_hz)
    t_filt_ds, filt_ds = _downsample_trace(t_filt, filt_lfp, target_fs_hz=max_plot_fs_hz)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(t_raw_ds, raw_ds, color="gray", linewidth=0.8, alpha=0.75)
    ax1.set_title(f"Raw {title_prefix}")
    ax1.set_ylabel(f"Potential ({unit})")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.plot(t_filt_ds, filt_ds, color="forestgreen", linewidth=1.0)
    ax2.set_title(f"Filtered {title_prefix} (Bandpass)")
    ax2.set_ylabel(f"Potential ({unit})")
    ax2.set_xlabel("Time (ms)")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    output_path = vis_dir / output_filename
    plt.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_power_spectrum(
    nwb_path: Path | None = None,
    vis_dir: Path | None = None,
    config=None,
    x_limit: tuple[float, float] = (0, 250),
    psd_table_name: str = "pwr_spectrum",
    bw_table_name: str = "pwr_bandwidths",
    output_filename: str = "slfp_pwr_spectrum.png",
    title_suffix: str = "",
    *,
    preloaded_spec: dict | None = None,
    preloaded_bw: dict | None = None,
    dpi: int = 180,
) -> None:
    """Plots the Welch power spectrum and renders the bandwidth AUC table."""
    if preloaded_spec is not None and preloaded_bw is not None:
        spec_cols, bw_cols = preloaded_spec, preloaded_bw
    else:
        if nwb_path is None or not nwb_path.exists():
            return
        with h5py.File(nwb_path, "r") as f:
            ece = f.get("processing/ecephys")
            if ece is None:
                return
            spec_cols = _read_table_from_group(ece, psd_table_name)
            bw_cols = _read_table_from_group(ece, bw_table_name)

    if not spec_cols or "frequency_hz" not in spec_cols:
        logger.warning(f"Skipping power spectrum plot: '{psd_table_name}' table missing in NWB.")
        return

    freqs = np.asarray(spec_cols["frequency_hz"])
    power_raw = np.asarray(spec_cols["power_density"])

    fig, ax1 = plt.subplots(figsize=(12, 7))
    fig.subplots_adjust(bottom=0.35)

    ax1.plot(freqs, power_raw, color="black", linewidth=1.5, zorder=3)
    ax1.set_xlabel("Frequency (Hz)", fontsize=14, fontweight="bold", labelpad=10)
    ax1.set_ylabel("Absolute Power (a.u.)", fontsize=14, fontweight="bold")
    ax1.set_xlim(x_limit)

    max_power = float(np.max(power_raw)) if len(power_raw) > 0 else 1.0
    ax1.set_ylim(0, max_power * 1.1)

    sim_name = getattr(config, "sim_name", "Simulation")
    title_str = f"{sim_name} ({title_suffix})" if title_suffix else sim_name
    ax1.set_title(title_str, fontsize=18, fontweight="bold", pad=20)

    legend_patches = []
    table_data = []

    if bw_cols and "band" in bw_cols:
        for name, f_min, f_max, abs_pwr, frac_pwr in zip(
            bw_cols["band"],
            bw_cols["freq_min_hz"],
            bw_cols["freq_max_hz"],
            bw_cols["absolute_power"],
            bw_cols["fractional_power"],
        ):
            name = str(name)
            f_min, f_max = float(f_min), float(f_max)
            abs_pwr, frac_pwr = float(abs_pwr), float(frac_pwr)

            if name == "Total":
                table_data.append(
                    [name, f"{f_min:.1f}-{f_max:.1f}", f"{abs_pwr:.3e}", f"{frac_pwr:.3f}"]
                )
                continue

            color = PSD_BAND_COLORS.get(name, "blue")
            if f_max > x_limit[0] and f_min < x_limit[1]:
                plot_low = max(f_min, x_limit[0])
                plot_high = min(f_max, x_limit[1])

                ax1.axvspan(plot_low, plot_high, color=color, alpha=0.25, zorder=1)
                legend_patches.append(
                    mpatches.Patch(
                        color=color, alpha=0.6, label=f"{name} ({f_min:.1f}-{f_max:.1f} Hz)"
                    )
                )

            table_data.append(
                [name, f"{f_min:.1f}-{f_max:.1f}", f"{abs_pwr:.3e}", f"{frac_pwr:.3f}"]
            )

    ax1.xaxis.set_major_locator(MultipleLocator(20))
    ax1.xaxis.set_minor_locator(MultipleLocator(5))
    ax1.grid(True, which="major", linestyle="-", alpha=0.3, color="gray", zorder=0)
    ax1.grid(True, which="minor", linestyle=":", alpha=0.1, color="gray", zorder=0)

    ax1.legend(
        handles=legend_patches,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=11,
        frameon=True,
        title="Frequency Bands",
        title_fontsize=12,
    )

    if table_data:
        columns = ["Band", "Range (Hz)", "Absolute Power", "Fractional Power"]
        the_table = ax1.table(
            cellText=table_data,
            colLabels=columns,
            loc="bottom",
            cellLoc="center",
            bbox=[0, -0.45, 1, 0.28],
        )
        the_table.auto_set_font_size(False)
        the_table.set_fontsize(11)

        for (row, _), cell in the_table.get_celld().items():
            if row == 0:
                cell.set_text_props(weight="bold")
                cell.set_facecolor("#f0f0f0")
            elif row == len(table_data):
                cell.set_facecolor("#fafafa")
                cell.set_text_props(style="italic")

    output_path = vis_dir / output_filename
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_wavelet_spectrogram(
    nwb_path: Path | None = None,
    vis_dir: Path | None = None,
    config=None,
    params=None,
    vmin_norm: float = 0.05,
    f_range: tuple[float, float] = (10, 250),
    wavelet_table_name: str = "wavelet_power",
    output_filename: str = "slfp_adaptive_wavelet.png",
    title_suffix: str = "",
    cycle_averaged: bool = False,
    *,
    preloaded_wavelet: dict | None = None,
    dpi: int = 180,
) -> None:
    """
    Plots either the continuous (time in s) or respiration-cycle-averaged (time in ms)
    Morlet wavelet spectrogram using fast `shading='auto'` rasterization.
    """
    if preloaded_wavelet is not None:
        wv_cols = preloaded_wavelet
    else:
        if nwb_path is None or not nwb_path.exists():
            return
        with h5py.File(nwb_path, "r") as f:
            ece = f.get("processing/ecephys")
            if ece is None:
                return
            wv_cols = _read_table_from_group(ece, wavelet_table_name)

    if not wv_cols or "frequency_hz" not in wv_cols:
        logger.warning(f"[Visualizer] '{wavelet_table_name}' table missing in NWB. Skipping spectrogram.")
        return

    freqs = np.asarray(wv_cols["frequency_hz"])
    power_matrix = np.asarray(wv_cols["power_matrix"], dtype=np.float32)
    time_raw = np.asarray(wv_cols["time_ms"], dtype=np.float64)
    time_ms = time_raw[0] if time_raw.ndim == 2 else time_raw

    if power_matrix.size == 0 or len(time_ms) == 0:
        return

    max_power = float(np.max(power_matrix))
    if max_power == 0.0:
        max_power = 1.0
    power_norm = power_matrix / max_power

    sim_name = getattr(config, "sim_name", "Simulation")
    if cycle_averaged:
        x_vals = time_ms
        x_label = "Cycle Time from STIM_MC_ONSET (ms)"
        cbar_label = "Normalized Mean Power (a.u.)"
        n_cycles = int(wv_cols["n_cycles"][0]) if "n_cycles" in wv_cols else None
        cycle_info = f"Cycle Avg, n={n_cycles}" if n_cycles is not None else "Cycle Avg"
        full_suffix = f"{title_suffix} | {cycle_info}" if title_suffix else cycle_info
        title_str = f"{sim_name} ({full_suffix})"
    else:
        x_vals = time_ms / 1000.0
        x_label = "Time (s)"
        cbar_label = "Normalized Power (a.u.)"
        title_str = f"{sim_name} ({title_suffix})" if title_suffix else sim_name

    fig, ax = plt.subplots(figsize=(12, 7))
    pcm = ax.pcolormesh(
        x_vals,
        freqs,
        power_norm,
        shading="auto",
        cmap="magma",
        vmin=vmin_norm,
        vmax=1.0,
        rasterized=True,
    )

    cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=12, fontweight="bold", labelpad=15)
    cbar.ax.tick_params(labelsize=10)

    ax.set_ylim(f_range)
    if cycle_averaged:
        ax.set_xlim(x_vals[0], x_vals[-1])
    ax.set_ylabel("Frequency (Hz)", fontsize=14, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=14, fontweight="bold")
    ax.set_title(title_str, fontsize=18, fontweight="bold", pad=20)
    ax.text(
        1.0,
        1.02,
        f"Abs. power peak: {max_power:.2e}",
        transform=ax.transAxes,
        fontsize=12,
        color="crimson",
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    draw_wavelet_band_brackets(ax, float(x_vals[0]), float(x_vals[-1]), f_range, params)

    out_path = vis_dir / output_filename
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_sliding_psd_animation(
    nwb_path: Path | None = None,
    vis_dir: Path | None = None,
    config=None,
    params=None,
    lfp_name: str = "sLFP_filtered",
    window_ms: float | None = None,
    step_ms: float | None = None,
    x_limit: tuple[float, float] = (0, 250),
    output_filename: str = "slfp_sliding_psd.html",
    title_suffix: str = "",
    *,
    preloaded_filt: tuple[np.ndarray, np.ndarray] | None = None,
    target_fs_hz: float = 1000.0,
) -> None:
    """Generates an interactive Plotly animation of Welch PSD using vectorized batched FFT."""
    if preloaded_filt is not None:
        t_arr, lfp_data = preloaded_filt
    else:
        if nwb_path is None or not nwb_path.exists():
            return
        t_arr, lfp_data = NWBReader.fast_read_timeseries(
            nwb_path, f"processing/ecephys/{lfp_name}"
        )

    if len(lfp_data) < 4:
        return

    decim_fs = max(target_fs_hz, 2.5 * x_limit[1])
    t_arr, lfp_data = _downsample_trace(t_arr, lfp_data, target_fs_hz=decim_fs)

    dt_ms = float(t_arr[1] - t_arr[0])
    fs = 1000.0 / dt_ms

    win_ms = float(
        window_ms if window_ms is not None else getattr(params, "sliding_psd_window_ms", 250.0)
    )
    st_ms = float(
        step_ms if step_ms is not None else getattr(params, "sliding_psd_step_ms", 25.0)
    )

    t_start = float(getattr(params, "vis_start_t", t_arr[0]))
    t_stop = float(getattr(params, "vis_stop_t", t_arr[-1]))
    mask = (t_arr >= t_start) & (t_arr <= t_stop)
    t_active = t_arr[mask]
    sig_active = np.asarray(lfp_data[mask], dtype=np.float64)

    win_samples = int(round(win_ms / dt_ms))
    step_samples = max(1, int(round(st_ms / dt_ms)))

    if len(sig_active) < win_samples or win_samples < 8:
        return

    # Vectorized sliding-window Welch periodogram across all windows in one FFT call
    win = signal.windows.hann(win_samples, sym=False)
    scale = 1.0 / (fs * float(np.sum(win * win)))
    freqs = np.fft.rfftfreq(win_samples, d=1.0 / fs)
    f_mask = (freqs >= x_limit[0]) & (freqs <= x_limit[1])
    freqs_cropped = freqs[f_mask]
    if len(freqs_cropped) == 0:
        return

    windows = np.lib.stride_tricks.sliding_window_view(sig_active, win_samples)[::step_samples]
    t0_arr = t_active[: len(sig_active) - win_samples + 1 : step_samples]

    windows_centered = windows - np.mean(windows, axis=1, keepdims=True)
    fft_mat = np.fft.rfft(windows_centered * win[None, :], axis=1)
    psd_mat = (fft_mat.real * fft_mat.real + fft_mat.imag * fft_mat.imag) * scale
    if win_samples % 2 == 0:
        psd_mat[:, 1:-1] *= 2.0
    else:
        psd_mat[:, 1:] *= 2.0

    psd_cropped_mat = np.round(psd_mat[:, f_mask], 5)
    global_max_pwr = float(np.max(psd_cropped_mat))
    dom_indices = np.argmax(psd_cropped_mat, axis=1)

    safe_y_max = global_max_pwr * 1.15 if global_max_pwr > 0 else 1.0
    sim_name = getattr(config, "sim_name", "Simulation")
    base_title = f"{sim_name} ({title_suffix})" if title_suffix else sim_name

    t0_init = float(t0_arr[0])
    t1_init = t0_init + win_ms
    psd_init = psd_cropped_mat[0].tolist()
    dom_f_init = float(freqs_cropped[dom_indices[0]])
    dom_p_init = float(psd_cropped_mat[0, dom_indices[0]])
    freqs_list = np.round(freqs_cropped, 3).tolist()

    fig = go.Figure(
        data=[
            go.Scatter(
                x=freqs_list,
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

    for name, ((low, high), color) in get_canonical_bands(params).items():
        if high <= x_limit[0] or low >= x_limit[1]:
            continue
        fig.add_vrect(
            x0=max(low, x_limit[0]),
            x1=min(high, x_limit[1]),
            fillcolor=color,
            opacity=0.22,
            layer="below",
            line_width=0,
            annotation_text=name,
            annotation_position="top",
            annotation_font=dict(size=11, color="black"),
        )

    plotly_frames = []
    slider_steps = []
    for idx_w in range(len(t0_arr)):
        t0 = float(t0_arr[idx_w])
        t1 = t0 + win_ms
        d_idx = int(dom_indices[idx_w])
        dom_f = float(freqs_cropped[d_idx])
        dom_p = float(psd_cropped_mat[idx_w, d_idx])
        frame_name = f"{t0:.0f}-{t1:.0f} ms"

        plotly_frames.append(
            go.Frame(
                name=frame_name,
                data=[
                    go.Scatter(x=freqs_list, y=psd_cropped_mat[idx_w].tolist()),
                    go.Scatter(x=[dom_f], y=[dom_p], text=[f"{dom_f:.1f} Hz"]),
                ],
                layout=go.Layout(
                    title_text=f"{base_title} | Window: {t0:.0f}–{t1:.0f} ms | Peak: {dom_f:.1f} Hz"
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
                        frame=dict(duration=80, redraw=False),
                        transition=dict(duration=0),
                    ),
                ],
                label=f"{t0:.0f}",
            )
        )

    fig.frames = plotly_frames
    fig.update_layout(
        title=f"{base_title} | Window: {t0_init:.0f}–{t1_init:.0f} ms | Peak: {dom_f_init:.1f} Hz",
        xaxis=dict(
            title="Frequency (Hz)", range=list(x_limit), dtick=20, showgrid=True, gridcolor="lightgray"
        ),
        yaxis=dict(
            title="Power Spectral Density (a.u.)",
            range=[0, safe_y_max],
            showgrid=True,
            gridcolor="lightgray",
        ),
        plot_bgcolor="white",
        height=600,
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
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=80, redraw=False),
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
                x=0.14,
                y=-0.16,
                len=0.86,
                currentvalue=dict(prefix="Window Start (ms): ", visible=True, xanchor="right"),
                steps=slider_steps,
            )
        ],
    )

    output_path = vis_dir / output_filename
    fig.write_html(str(output_path), auto_open=False, include_plotlyjs="cdn")


def plot_lfp_channel_suite(
    nwb_path: Path,
    vis_dir: Path,
    config,
    params,
    *,
    raw_name: str,
    filt_name: str,
    psd_table: str,
    bw_table: str,
    wavelet_table: str,
    cycle_wavelet_table: str,
    signal_file: str,
    psd_file: str,
    wavelet_file: str,
    cycle_wavelet_file: str,
    sliding_psd_file: str,
    signal_title: str,
    spectral_suffix: str,
    unit: str = "mV",
) -> None:
    """
    Loads all channel series and tables in a single h5py file open and renders
    the full 5-figure LFP suite (traces, PSD, continuous wavelet, cycle-averaged
    wavelet, and sliding PSD animation).
    """
    if not nwb_path.exists():
        logger.warning(f"Skipping LFP suite: {nwb_path} not found.")
        return

    max_plot_fs_hz = float(getattr(params, "vis_max_fs_hz", 1000.0))
    dpi = int(getattr(params, "vis_dpi", 180))

    with h5py.File(nwb_path, "r") as f:
        ece = f.get("processing/ecephys")
        if ece is None:
            return
        raw_pair = _read_ts_from_group(ece, raw_name)
        filt_pair = _read_ts_from_group(ece, filt_name)
        spec_cols = _read_table_from_group(ece, psd_table)
        bw_cols = _read_table_from_group(ece, bw_table)
        wv_cols = _read_table_from_group(ece, wavelet_table)
        cycle_wv_cols = _read_table_from_group(ece, cycle_wavelet_table)

    plot_slfp(
        vis_dir=vis_dir,
        raw_name=raw_name,
        filt_name=filt_name,
        output_filename=signal_file,
        title_prefix=signal_title,
        unit=unit,
        preloaded_raw=raw_pair,
        preloaded_filt=filt_pair,
        max_plot_fs_hz=max_plot_fs_hz,
        dpi=dpi,
    )

    plot_power_spectrum(
        vis_dir=vis_dir,
        config=config,
        x_limit=(0, 250),
        psd_table_name=psd_table,
        bw_table_name=bw_table,
        output_filename=psd_file,
        title_suffix=spectral_suffix,
        preloaded_spec=spec_cols,
        preloaded_bw=bw_cols,
        dpi=dpi,
    )

    plot_wavelet_spectrogram(
        vis_dir=vis_dir,
        config=config,
        params=params,
        f_range=(10, 250),
        wavelet_table_name=wavelet_table,
        output_filename=wavelet_file,
        title_suffix=spectral_suffix,
        cycle_averaged=False,
        preloaded_wavelet=wv_cols,
        dpi=dpi,
    )

    if cycle_wv_cols:
        plot_wavelet_spectrogram(
            vis_dir=vis_dir,
            config=config,
            params=params,
            f_range=(10, 250),
            wavelet_table_name=cycle_wavelet_table,
            output_filename=cycle_wavelet_file,
            title_suffix=spectral_suffix,
            cycle_averaged=True,
            preloaded_wavelet=cycle_wv_cols,
            dpi=dpi,
        )

    plot_sliding_psd_animation(
        vis_dir=vis_dir,
        config=config,
        params=params,
        lfp_name=filt_name,
        x_limit=(0, 250),
        output_filename=sliding_psd_file,
        title_suffix=spectral_suffix or signal_title,
        preloaded_filt=filt_pair,
        target_fs_hz=max_plot_fs_hz,
    )