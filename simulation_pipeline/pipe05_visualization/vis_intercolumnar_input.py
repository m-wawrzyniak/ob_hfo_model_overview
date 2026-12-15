import logging
import re
from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt

from src.pipeline.pipe05_visualization.vis_style import POP_COLOR_MAP

logger = logging.getLogger(__name__)


def _generate_hex_centers(
    sheet_len: float,
    col_diam: float,
    n_rings: int = 1,
) -> dict[int, tuple[float, float]]:
    """Reconstructs hexagonal column centers (ID 0 = center, 1..6 = first ring)."""
    cx, cy = sheet_len / 2.0, sheet_len / 2.0
    centers: dict[int, tuple[float, float]] = {0: (cx, cy)}
    if n_rings < 1:
        return centers

    cid = 1
    for ring in range(1, n_rings + 1):
        for side in range(6):
            angle_corner = np.deg2rad(60.0 * side + 30.0)
            vx = cx + ring * col_diam * np.cos(angle_corner)
            vy = cy + ring * col_diam * np.sin(angle_corner)

            angle_step = np.deg2rad(60.0 * (side + 2) + 30.0)
            for step in range(ring):
                hx = vx + step * col_diam * np.cos(angle_step)
                hy = vy + step * col_diam * np.sin(angle_step)
                centers[cid] = (float(hx), float(hy))
                cid += 1
    return centers


def _assign_cells_to_hex_columns(
    cell_coords: dict[int, tuple[float, float]],
    sheet_len: float,
    col_diam: float,
    n_rings: int = 1,
) -> dict[int, int]:
    """Maps each cell GID to its enclosing hexagonal column ID (-1 if outside cluster)."""
    centers = _generate_hex_centers(sheet_len, col_diam, n_rings)
    cids = list(centers.keys())
    center_xy = np.array([centers[c] for c in cids], dtype=np.float64)
    hex_radius = col_diam / np.sqrt(3.0)

    gid_to_col: dict[int, int] = {}
    for gid, (x, y) in cell_coords.items():
        dists = np.hypot(center_xy[:, 0] - x, center_xy[:, 1] - y)
        min_idx = int(np.argmin(dists))
        if dists[min_idx] <= hex_radius * 1.05:
            gid_to_col[gid] = cids[min_idx]
        else:
            gid_to_col[gid] = -1
    return gid_to_col


def _read_h5_labels(ece_grp: h5py.Group | None, label_ds_name: str) -> list[str] | None:
    """Reads string labels whether `label_ds_name` is a bare Dataset or a DynamicTable Group."""
    if ece_grp is None or label_ds_name not in ece_grp:
        return None
    node = ece_grp[label_ds_name]
    raw = None
    if isinstance(node, h5py.Dataset):
        raw = node[:]
    elif isinstance(node, h5py.Group):
        for candidate in ("label", "labels", label_ds_name, "data"):
            if candidate in node and isinstance(node[candidate], h5py.Dataset):
                raw = node[candidate][:]
                break
        if raw is None:
            for k, v in node.items():
                if k != "id" and isinstance(v, h5py.Dataset):
                    raw = v[:]
                    break
    if raw is None:
        return None
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw]


def _load_mc_data_single_pass(
    nwb_path: Path,
    params,
) -> tuple[
    dict[int, int],
    dict[int, str],
    dict[int, np.ndarray],
    np.ndarray | None,
    dict[int, np.ndarray],
]:
    """
    Single-pass HDF5 extraction of:
      1. gid_to_col:     {mc_gid: column_id}
      2. gid_to_label:   {mc_gid: "MC [i,j]" or "MC_gid"}
      3. spikes_by_gid:  {mc_gid: 1D spike times in ms}
      4. stim_time_ms:   1D numpy time array for recorded I_resp traces (or None)
      5. gid_to_iresp:   {mc_gid: 1D numpy array in pA}
    Supports both packed 2D `I_resp_MC` (+ `I_resp_MC_labels`) and legacy 1D `I_resp_MC_*`.
    """
    gid_to_col: dict[int, int] = {}
    gid_to_label: dict[int, str] = {}
    gid_to_xy: dict[int, tuple[float, float]] = {}
    grid_to_gid: dict[tuple[int, int], int] = {}
    spikes_by_gid: dict[int, np.ndarray] = {}

    sheet_len = float(getattr(params, "LEN", 750.0))
    col_diam = float(getattr(params, "COLUMN_DIAM", 250.0))
    n_rings = int(getattr(params, "N_COLUMN_RINGS", 1))
    dmc = float(getattr(params, "DMC", 75.0))

    stim_time_ms: np.ndarray | None = None
    gid_to_iresp: dict[int, np.ndarray] = {}

    with h5py.File(nwb_path, "r") as f:
        # 1. Read MC units metadata & spike trains from /units
        if "units" in f:
            u_grp = f["units"]
            n_units = len(u_grp["id"])
            pops = (
                u_grp["Population"].asstr()[:]
                if "Population" in u_grp
                else (
                    u_grp["population"].asstr()[:]
                    if "population" in u_grp
                    else np.array(["MC"] * n_units)
                )
            )
            gids = u_grp["gid"][:] if "gid" in u_grp else u_grp["id"][:]
            cell_ids = (
                u_grp["grid_label"].asstr()[:]
                if "grid_label" in u_grp
                else (
                    u_grp["Cell_ID"].asstr()[:]
                    if "Cell_ID" in u_grp
                    else np.array([f"MC_{g}" for g in gids])
                )
            )
            has_col_id = "column_id" in u_grp
            col_ids = u_grp["column_id"][:] if has_col_id else None
            has_xy = ("x_um" in u_grp) and ("y_um" in u_grp)
            xs = u_grp["x_um"][:] if has_xy else None
            ys = u_grp["y_um"][:] if has_xy else None
            has_ij = ("grid_i" in u_grp) and ("grid_j" in u_grp)
            gis = u_grp["grid_i"][:] if has_ij else None
            gjs = u_grp["grid_j"][:] if has_ij else None

            has_spikes = ("spike_times" in u_grp) and ("spike_times_index" in u_grp)
            all_spikes_ms = u_grp["spike_times"][:] * 1000.0 if has_spikes else np.array([])
            spk_ends = u_grp["spike_times_index"][:] if has_spikes else np.array([])

            for idx in range(n_units):
                if str(pops[idx]) != "MC":
                    continue
                gid = int(gids[idx])
                cid_str = str(cell_ids[idx])

                if has_ij and int(gis[idx]) >= 0:
                    gi, gj = int(gis[idx]), int(gjs[idx])
                    grid_to_gid[(gi, gj)] = gid
                    gid_to_label[gid] = f"MC [{gi},{gj}]"
                    gid_to_xy[gid] = (
                        float(xs[idx]) if (has_xy and not np.isnan(xs[idx])) else gi * dmc,
                        float(ys[idx]) if (has_xy and not np.isnan(ys[idx])) else gj * dmc,
                    )
                else:
                    gid_to_label[gid] = cid_str
                    if has_xy and not np.isnan(xs[idx]):
                        gid_to_xy[gid] = (float(xs[idx]), float(ys[idx]))

                if has_col_id and int(col_ids[idx]) >= 0:
                    gid_to_col[gid] = int(col_ids[idx])

                if has_spikes:
                    s_start = int(spk_ends[idx - 1]) if idx > 0 else 0
                    s_end = int(spk_ends[idx])
                    if s_end > s_start:
                        spikes_by_gid[gid] = all_spikes_ms[s_start:s_end]

        # 2. Fallback to /processing/ecephys/lfp_segments for coordinates if needed
        if not gid_to_xy and "processing/ecephys/lfp_segments" in f:
            seg_grp = f["processing/ecephys/lfp_segments"]
            s_pops = seg_grp["population"].asstr()[:]
            s_gids = seg_grp["cell_gid"][:]
            s_xs = seg_grp["x_um"][:]
            s_ys = seg_grp["y_um"][:]
            s_gis = seg_grp["grid_i"][:]
            s_gjs = seg_grp["grid_j"][:]
            s_pids = seg_grp["parent_seg_id"][:]

            for idx in range(len(s_gids)):
                if str(s_pops[idx]) != "MC" or int(s_pids[idx]) != -1:
                    continue
                gid = int(s_gids[idx])
                gi, gj = int(s_gis[idx]), int(s_gjs[idx])
                grid_to_gid[(gi, gj)] = gid
                gid_to_xy[gid] = (float(s_xs[idx]), float(s_ys[idx]))
                gid_to_label.setdefault(gid, f"MC [{gi},{gj}]")

        # 3. Assign hexagonal columns if not explicitly saved in /units
        if not gid_to_col and gid_to_xy:
            gid_to_col = _assign_cells_to_hex_columns(
                gid_to_xy, sheet_len=sheet_len, col_diam=col_diam, n_rings=n_rings
            )

        # 4. Extract recorded MC respiratory current traces (nA -> pA)
        ece_grp = f.get("processing/ecephys")
        candidate_containers = [
            "stimulus/presentation",
            "processing/stimulus",
            "processing/externals",
            "processing/ecephys",
            "acquisition",
        ]
        for path in candidate_containers:
            if path not in f:
                continue
            grp = f[path]
            for ts_name in grp.keys():
                ts = grp[ts_name]
                if not isinstance(ts, h5py.Group) or "data" not in ts:
                    continue
                if "resp" not in ts_name.lower() and "stim" not in ts_name.lower():
                    continue
                data = np.asarray(ts["data"][:], dtype=np.float64)

                if stim_time_ms is None:
                    if "timestamps" in ts:
                        t_raw = np.asarray(ts["timestamps"][:], dtype=np.float64)
                        stim_time_ms = t_raw * 1000.0 if t_raw.max() <= 50.0 else t_raw
                    elif "starting_time" in ts:
                        st = ts["starting_time"]
                        t0 = float(st[()])
                        rate = float(st.attrs.get("rate", 1000.0))
                        dt_ms = (1000.0 / rate) if rate > 50.0 else (1.0 / rate)
                        stim_time_ms = (
                            (t0 * 1000.0 if rate > 50.0 else t0)
                            + np.arange(data.shape[0]) * dt_ms
                        )

                # Case A: Packed 2D matrix TimeSeries (e.g., I_resp_MC [T x N_MC])
                if data.ndim == 2 and "MC" in ts_name:
                    labels = _read_h5_labels(ece_grp, f"{ts_name}_labels")
                    if labels is not None:
                        for col_idx, lbl in enumerate(labels):
                            if col_idx >= data.shape[1]:
                                break
                            m_grid = re.search(r"MC_(\d+)_(\d+)", lbl)
                            if m_grid:
                                gi, gj = int(m_grid.group(1)), int(m_grid.group(2))
                                gid = grid_to_gid.get((gi, gj))
                                if gid is not None:
                                    gid_to_iresp[gid] = data[:, col_idx] * 1000.0
                    else:
                        sorted_mc_gids = sorted(gid_to_col.keys())
                        if data.shape[1] == len(sorted_mc_gids):
                            for col_idx, gid in enumerate(sorted_mc_gids):
                                gid_to_iresp[gid] = data[:, col_idx] * 1000.0

                # Case B: Per-cell 1D TimeSeries named like I_resp_MC_0_1 or MC_gid_12
                elif data.ndim == 1 and "MC" in ts_name:
                    m_grid = re.search(r"MC_(\d+)_(\d+)", ts_name)
                    m_gid = re.search(r"MC_(?:gid_)?(\d+)$", ts_name)
                    if m_grid:
                        gi, gj = int(m_grid.group(1)), int(m_grid.group(2))
                        gid = grid_to_gid.get((gi, gj))
                        if gid is not None:
                            gid_to_iresp[gid] = data * 1000.0
                    elif m_gid:
                        gid = int(m_gid.group(1))
                        if gid in gid_to_col:
                            gid_to_iresp[gid] = data * 1000.0

    return gid_to_col, gid_to_label, spikes_by_gid, stim_time_ms, gid_to_iresp


def plot_column_respiration_rasters(
    nwb_path: Path,
    vis_dir: Path,
    params,
    xlim: tuple[float, float] | None = None,
    include_unassigned: bool = False,
    output_filename: str = "column_respiration_mc_rasters.png",
) -> Path | None:
    """
    Plots per-column respiratory input waveforms (with shared X and Y axes across
    all columns) paired tightly beneath with the spike raster of Mitral cells
    receiving input from each column's RespirationInput instance.
    """
    if not nwb_path.exists():
        logger.warning(f"[Visualizer] Skipping column respiration plot: {nwb_path} not found.")
        return None

    gid_to_col, gid_to_label, spikes_by_gid, stim_time_ms, gid_to_iresp = (
        _load_mc_data_single_pass(nwb_path, params)
    )

    if not gid_to_col:
        logger.warning("[Visualizer] No Mitral cell column mappings found. Skipping column respiration plot.")
        return None

    col_to_gids: dict[int, list[int]] = {}
    for gid, cid in sorted(gid_to_col.items()):
        if cid < 0 and not include_unassigned:
            continue
        col_to_gids.setdefault(cid, []).append(gid)

    if not col_to_gids:
        logger.warning("[Visualizer] No MC cells mapped to active hexagonal columns.")
        return None

    ordered_cols = sorted(col_to_gids.keys())
    n_cols = len(ordered_cols)

    sim_time = float(getattr(params, "SIM_TIME", 1500.0))
    x_min, x_max = xlim if xlim is not None else (0.0, sim_time)

    if gid_to_iresp:
        all_iresp = np.concatenate(list(gid_to_iresp.values()))
        i_min = min(0.0, float(np.nanmin(all_iresp)))
        i_max = float(np.nanmax(all_iresp))
        i_pad = max(1.0, 0.08 * (i_max - i_min))
        global_i_ylim = (i_min, i_max + i_pad)
    else:
        global_i_ylim = (0.0, 1.0)

    fig = plt.figure(figsize=(13, 1.85 * n_cols + 0.6))
    outer_gs = fig.add_gridspec(nrows=n_cols, ncols=1, hspace=0.22)

    col_palette = plt.get_cmap("tab10")
    mc_base_color = POP_COLOR_MAP.get("MC", "#111827")

    first_resp_ax = None
    last_rast_ax = None

    for idx, cid in enumerate(ordered_cols):
        inner_gs = outer_gs[idx].subgridspec(
            nrows=2,
            ncols=1,
            height_ratios=[0.85, 1.15],
            hspace=0.06,
        )

        if idx == 0:
            ax_resp = fig.add_subplot(inner_gs[0])
            first_resp_ax = ax_resp
        else:
            ax_resp = fig.add_subplot(inner_gs[0], sharex=first_resp_ax, sharey=first_resp_ax)

        ax_rast = fig.add_subplot(inner_gs[1], sharex=first_resp_ax)
        last_rast_ax = ax_rast

        gids = sorted(col_to_gids[cid])
        n_cells = len(gids)
        col_title = (
            f"Col {cid} ({'Center' if cid == 0 else f'Neighbor {cid}'}) — n={n_cells} MCs"
            if cid >= 0
            else f"Unassigned Border — n={n_cells} MCs"
        )
        trace_color = col_palette(idx % 10)

        col_traces = [gid_to_iresp[g] for g in gids if g in gid_to_iresp]
        if stim_time_ms is not None and col_traces:
            traces_mat = np.vstack(col_traces)
            for tr in traces_mat:
                ax_resp.plot(stim_time_ms, tr, color=trace_color, alpha=0.22, linewidth=0.8)
            mean_trace = traces_mat.mean(axis=0)
            ax_resp.plot(
                stim_time_ms,
                mean_trace,
                color=trace_color,
                linewidth=1.8,
                label=f"Mean (min={mean_trace.min():.1f}, peak={mean_trace.max():.1f} pA)",
            )
            ax_resp.legend(loc="upper right", fontsize=7.5, frameon=True, borderpad=0.25)
        else:
            ax_resp.text(
                0.5,
                0.5,
                "I_resp not in NWB — re-run simulation with updated Recorder & NWBExporter",
                transform=ax_resp.transAxes,
                ha="center",
                va="center",
                fontsize=8.5,
                color="#64748b",
            )

        ax_resp.set_ylim(global_i_ylim)
        ax_resp.set_ylabel("I_resp (pA)", fontsize=8.5)
        ax_resp.set_title(col_title, loc="left", fontsize=9.5, fontweight="bold", pad=2.5)
        ax_resp.tick_params(axis="y", labelsize=8)
        ax_resp.tick_params(axis="x", labelbottom=False)
        ax_resp.grid(True, linestyle=":", alpha=0.45)

        spike_x_list = []
        spike_y_list = []
        total_col_spikes = 0

        for row_y, gid in enumerate(gids):
            sp = spikes_by_gid.get(gid)
            if sp is not None and len(sp) > 0:
                spike_x_list.append(sp)
                spike_y_list.append(np.full(len(sp), row_y, dtype=np.float64))
                total_col_spikes += len(sp)

        if spike_x_list:
            all_x = np.concatenate(spike_x_list)
            all_y = np.concatenate(spike_y_list)
            ax_rast.vlines(
                all_x,
                all_y - 0.38,
                all_y + 0.38,
                color=mc_base_color,
                linewidth=1.05,
            )

        active_dur_s = max(1e-6, (x_max - x_min) / 1000.0)
        mean_col_rate = total_col_spikes / (max(1, n_cells) * active_dur_s)

        ax_rast.set_ylim(-0.6, max(0.6, n_cells - 0.4))
        ax_rast.set_ylabel(f"Col {cid} MC", fontsize=8.5)
        ax_rast.tick_params(axis="y", labelsize=7.5)
        ax_rast.grid(True, axis="x", linestyle=":", alpha=0.45)

        if idx < n_cols - 1:
            ax_rast.tick_params(axis="x", labelbottom=False)

        ax_rast.text(
            0.996,
            0.86,
            f"{mean_col_rate:.1f} Hz",
            transform=ax_rast.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.85),
        )

        if n_cells <= 10:
            ax_rast.set_yticks(range(n_cells))
            ax_rast.set_yticklabels([gid_to_label.get(g, f"MC_{g}") for g in gids], fontsize=7.0)

    if last_rast_ax is not None:
        last_rast_ax.set_xlim(x_min, x_max)
        last_rast_ax.set_xlabel("Time (ms)", fontsize=9.5)
        last_rast_ax.tick_params(axis="x", labelsize=8.5)

    vis_dir.mkdir(parents=True, exist_ok=True)
    out_path = vis_dir / output_filename
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"[Visualizer] Column respiration + MC raster plot saved to {out_path}")
    return out_path