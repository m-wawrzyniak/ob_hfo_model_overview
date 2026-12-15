import logging
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

from src.pipeline.pipe05_visualization.vis_style import POP_COLOR_MAP, POP_TITLE_MAP

logger = logging.getLogger(__name__)


def _load_units_spikes_raw(
    nwb_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reads raw ragged spike arrays directly from /units via h5py without DataFrame
    or string-ID allocation.
    Returns (all_spikes_ms, starts, ends, populations).
    """
    if not nwb_path.exists():
        empty = np.array([])
        return empty, empty, empty, empty

    with h5py.File(nwb_path, "r") as f:
        if "units" not in f or "spike_times" not in f["units"]:
            empty = np.array([])
            return empty, empty, empty, empty

        u = f["units"]
        all_spikes_ms = u["spike_times"][:] * 1000.0
        ends = u["spike_times_index"][:]
        starts = np.concatenate(([0], ends[:-1]))

        if "population" in u:
            raw_pop = u["population"][:]
            pops = np.array(
                [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in raw_pop],
                dtype=object,
            )
        else:
            pops = np.full(len(ends), "Unknown", dtype=object)

    return all_spikes_ms, starts, ends, pops


def plot_spiking_summary(
    nwb_path: Path,
    vis_dir: Path,
    active_pops: list[str],
    xlim: tuple[float, float],
    bin_size_ms: float = 50.0,
) -> None:
    """
    Reads HDF5 /units once and renders both the multi-population raster plot
    (`rasterplot.png`) and per-population binned firing rate plots (`fr_<pop>.png`).
    """
    all_spikes_ms, starts, ends, pops = _load_units_spikes_raw(nwb_path)
    if len(ends) == 0:
        logger.warning("NWB Units table is empty. Skipping spiking plots.")
        return

    unique_pops = set(pops.tolist())
    present_pops = [pop for pop in active_pops if pop in unique_pops]
    if not present_pops:
        return

    # 1. Combined Raster Plot
    if len(all_spikes_ms) > 0:
        fig, axes = plt.subplots(
            len(present_pops),
            1,
            figsize=(12, 3 * len(present_pops)),
            sharex=True,
            squeeze=False,
        )

        for idx, pop in enumerate(present_pops):
            ax = axes[idx, 0]
            unit_indices = np.flatnonzero(pops == pop)
            pop_starts = starts[unit_indices]
            pop_ends = ends[unit_indices]
            counts = pop_ends - pop_starts

            color = POP_COLOR_MAP.get(pop, "black")
            title = f"{POP_TITLE_MAP.get(pop, pop)} Raster Plot"

            if np.any(counts > 0):
                x_spikes = np.concatenate(
                    [all_spikes_ms[s:e] for s, e in zip(pop_starts, pop_ends) if e > s]
                )
                y_rows = np.repeat(np.arange(len(unit_indices)), counts)
                ax.vlines(x_spikes, y_rows - 0.4, y_rows + 0.4, color=color, linewidth=0.8)

            ax.set_ylim(-0.5, len(unit_indices) - 0.5)
            ax.set_ylabel(f"{pop} ID")
            ax.set_title(title)

            if idx == len(present_pops) - 1:
                ax.set_xlabel("Time (ms)")

        plt.xlim(xlim[0], xlim[1])
        plt.tight_layout()

        raster_out = vis_dir / "rasterplot.png"
        plt.savefig(raster_out, dpi=200)
        plt.close(fig)
        logger.info(f"Raster plots saved to {raster_out}")

    # 2. Per-Population Binned Firing Rates
    bins = np.arange(xlim[0], xlim[1] + bin_size_ms, bin_size_ms)
    bin_dur_s = bin_size_ms / 1000.0

    for pop in present_pops:
        unit_indices = np.flatnonzero(pops == pop)
        n_cells = len(unit_indices)
        if n_cells == 0:
            continue

        pop_starts = starts[unit_indices]
        pop_ends = ends[unit_indices]
        slices = [all_spikes_ms[s:e] for s, e in zip(pop_starts, pop_ends) if e > s]
        if not slices:
            continue

        pop_spike_times = np.concatenate(slices)
        counts, edges = np.histogram(pop_spike_times, bins=bins)
        rates = counts / (n_cells * bin_dur_s)

        color = POP_COLOR_MAP.get(pop, "black")
        title_name = POP_TITLE_MAP.get(pop, pop)

        fig = plt.figure(figsize=(10, 4))
        plt.step(edges[:-1], rates, where="post", color=color, linewidth=0.7)
        plt.fill_between(edges[:-1], rates, step="post", alpha=0.1, color=color)

        plt.title(f"Mean {title_name} Population Firing Rate")
        plt.xlabel("Time (ms)")
        plt.ylabel("Firing Rate (Hz)")
        plt.xlim(xlim[0], xlim[1])
        plt.grid(True, linestyle=":", alpha=0.6)

        fr_out = vis_dir / f"fr_{pop}.png"
        plt.savefig(fr_out, dpi=200)
        plt.close(fig)
        logger.info(f"Spike rate plot saved to {fr_out}")


def generate_raster_plots(
    nwb_path: Path,
    vis_dir: Path,
    active_pops: list[str],
    xlim: tuple[float, float],
) -> None:
    """Standalone wrapper for raster plots."""
    all_spikes_ms, starts, ends, pops = _load_units_spikes_raw(nwb_path)
    if len(ends) == 0 or len(all_spikes_ms) == 0:
        return

    unique_pops = set(pops.tolist())
    present_pops = [pop for pop in active_pops if pop in unique_pops]
    if not present_pops:
        return

    fig, axes = plt.subplots(
        len(present_pops), 1, figsize=(12, 3 * len(present_pops)), sharex=True, squeeze=False
    )
    for idx, pop in enumerate(present_pops):
        ax = axes[idx, 0]
        unit_indices = np.flatnonzero(pops == pop)
        pop_starts = starts[unit_indices]
        pop_ends = ends[unit_indices]
        counts = pop_ends - pop_starts
        color = POP_COLOR_MAP.get(pop, "black")

        if np.any(counts > 0):
            x_spikes = np.concatenate(
                [all_spikes_ms[s:e] for s, e in zip(pop_starts, pop_ends) if e > s]
            )
            y_rows = np.repeat(np.arange(len(unit_indices)), counts)
            ax.vlines(x_spikes, y_rows - 0.4, y_rows + 0.4, color=color, linewidth=0.8)

        ax.set_ylim(-0.5, len(unit_indices) - 0.5)
        ax.set_ylabel(f"{pop} ID")
        ax.set_title(f"{POP_TITLE_MAP.get(pop, pop)} Raster Plot")
        if idx == len(present_pops) - 1:
            ax.set_xlabel("Time (ms)")

    plt.xlim(xlim[0], xlim[1])
    plt.tight_layout()
    plt.savefig(vis_dir / "rasterplot.png", dpi=200)
    plt.close(fig)


def plot_population_spike_rate(
    nwb_path: Path,
    vis_dir: Path,
    cell_type: str = "MC",
    xlim: tuple[float, float] = (0, 2500),
    bin_size_ms: float = 50.0,
) -> None:
    """Standalone wrapper for single-population firing rate."""
    all_spikes_ms, starts, ends, pops = _load_units_spikes_raw(nwb_path)
    if len(ends) == 0:
        return

    unit_indices = np.flatnonzero(pops == cell_type)
    n_cells = len(unit_indices)
    if n_cells == 0:
        return

    slices = [
        all_spikes_ms[s:e]
        for s, e in zip(starts[unit_indices], ends[unit_indices])
        if e > s
    ]
    if not slices:
        return

    bins = np.arange(xlim[0], xlim[1] + bin_size_ms, bin_size_ms)
    counts, edges = np.histogram(np.concatenate(slices), bins=bins)
    rates = counts / (n_cells * (bin_size_ms / 1000.0))

    color = POP_COLOR_MAP.get(cell_type, "black")
    fig = plt.figure(figsize=(10, 4))
    plt.step(edges[:-1], rates, where="post", color=color, linewidth=0.7)
    plt.fill_between(edges[:-1], rates, step="post", alpha=0.1, color=color)
    plt.title(f"Mean {POP_TITLE_MAP.get(cell_type, cell_type)} Population Firing Rate")
    plt.xlabel("Time (ms)")
    plt.ylabel("Firing Rate (Hz)")
    plt.xlim(xlim[0], xlim[1])
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.savefig(vis_dir / f"fr_{cell_type}.png", dpi=200)
    plt.close(fig)