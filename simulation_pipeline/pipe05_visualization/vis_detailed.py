import logging
from pathlib import Path
import h5py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.colors as pcolors

logger = logging.getLogger(__name__)


def _decode_str_array(raw_arr) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_arr]


def _read_label_dataset(ecephys_grp: h5py.Group, label_key: str) -> list[str] | None:
    """Reads string labels whether `label_key` is a bare HDF5 Dataset or a Group wrapper."""
    if label_key not in ecephys_grp:
        return None
    node = ecephys_grp[label_key]
    if isinstance(node, h5py.Dataset):
        return _decode_str_array(node[:])
    if isinstance(node, h5py.Group):
        for candidate in ("label", "labels", label_key, "data"):
            if candidate in node and isinstance(node[candidate], h5py.Dataset):
                return _decode_str_array(node[candidate][:])
        for k, v in node.items():
            if k != "id" and isinstance(v, h5py.Dataset):
                return _decode_str_array(v[:])
    return None


def _extract_time_axis(grp: h5py.Group, n_samples: int, fallback_dt_ms: float) -> np.ndarray:
    if "starting_time" in grp:
        st_ds = grp["starting_time"]
        start_s = float(st_ds[()])
        rate = float(st_ds.attrs.get("rate", 0.0))
        if rate > 0.0:
            return (np.arange(n_samples, dtype=np.float64) / rate + start_s) * 1000.0
    if "timestamps" in grp:
        return grp["timestamps"][:] * 1000.0
    return np.arange(n_samples, dtype=np.float64) * fallback_dt_ms


def _read_unpacked_group(
    ecephys_grp: h5py.Group,
    packed_name: str,
    legacy_prefix: str,
    fallback_dt_ms: float,
    ds_factor: int = 1,
    decimals: int = 3,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Reads traces matching either:
      1) Packed 2D TimeSeries `ecephys_grp[packed_name]` (shape: (T, N)) paired
         with `ecephys_grp[f"{packed_name}_labels"]`, OR
      2) Legacy 1D TimeSeries starting with `legacy_prefix`.
    Returns `{trace_name: (time_ms_ds, values_ds)}`.
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if packed_name in ecephys_grp and isinstance(ecephys_grp[packed_name], h5py.Group):
        ts_grp = ecephys_grp[packed_name]
        if "data" in ts_grp:
            raw_data = ts_grp["data"][:]
            if raw_data.ndim == 2 and raw_data.shape[0] > 0 and raw_data.shape[1] > 0:
                t_ms = _extract_time_axis(ts_grp, raw_data.shape[0], fallback_dt_ms)[::ds_factor]
                data_ds = np.round(raw_data[::ds_factor, :], decimals)

                labels = _read_label_dataset(ecephys_grp, f"{packed_name}_labels")
                if labels is None:
                    labels = [f"{packed_name}_{idx}" for idx in range(data_ds.shape[1])]

                for col_idx, lbl in enumerate(labels):
                    if col_idx < data_ds.shape[1]:
                        out[lbl] = (t_ms, data_ds[:, col_idx])
                return out

    matching_keys = sorted(
        k
        for k, v in ecephys_grp.items()
        if isinstance(v, h5py.Group) and k.startswith(legacy_prefix) and "data" in v
    )
    for k in matching_keys:
        ts_grp = ecephys_grp[k]
        raw_arr = ts_grp["data"][:]
        if raw_arr.ndim == 1 and len(raw_arr) > 0:
            t_ms = _extract_time_axis(ts_grp, len(raw_arr), fallback_dt_ms)[::ds_factor]
            out[k] = (t_ms, np.round(raw_arr[::ds_factor], decimals))

    return out


def _read_sensory_input(
    f: h5py.File,
    ecephys_grp: h5py.Group,
    fallback_dt_ms: float,
    ds_factor: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Reads `Sensory_Stimulus` or falls back to mean `I_resp_MC` stimulus current."""
    if "Sensory_Stimulus" in ecephys_grp and "data" in ecephys_grp["Sensory_Stimulus"]:
        ts_grp = ecephys_grp["Sensory_Stimulus"]
        arr = ts_grp["data"][:]
        if len(arr) > 0:
            t_ms = _extract_time_axis(ts_grp, len(arr), fallback_dt_ms)[::ds_factor]
            return t_ms, np.round(arr[::ds_factor], 4)

    stim_grp = f.get("stimulus/presentation")
    if stim_grp is not None:
        if "I_resp_MC" in stim_grp and "data" in stim_grp["I_resp_MC"]:
            ts_grp = stim_grp["I_resp_MC"]
            mat = ts_grp["data"][:]
            if mat.ndim == 2 and mat.shape[0] > 0:
                t_ms = _extract_time_axis(ts_grp, mat.shape[0], fallback_dt_ms)[::ds_factor]
                return t_ms, np.round(np.mean(mat[::ds_factor, :], axis=1), 4)

        resp_1d = [
            stim_grp[k]["data"][::ds_factor]
            for k in sorted(stim_grp.keys())
            if isinstance(stim_grp[k], h5py.Group)
            and k.startswith("I_resp_MC_")
            and "data" in stim_grp[k]
        ]
        if resp_1d:
            first_key = sorted(k for k in stim_grp.keys() if k.startswith("I_resp_MC_"))[0]
            first_ts = stim_grp[first_key]
            n_full = len(first_ts["data"])
            t_ms = _extract_time_axis(first_ts, n_full, fallback_dt_ms)[::ds_factor]
            return t_ms, np.round(np.mean(np.vstack(resp_1d), axis=0), 4)

    return np.array([]), np.array([])


def _build_triad_connectome_map_from_file(f: h5py.File) -> dict[str, str]:
    """Reads NWB connectome table directly from open HDF5 and formats 'MC_0_1 -> GC_I[0,3] G:2'."""
    conn_grp = f.get("processing/connectome/connections")
    if conn_grp is None or "gemm_key" not in conn_grp:
        return {}

    gemm_keys = _decode_str_array(conn_grp["gemm_key"][:])
    pre_grids = _decode_str_array(conn_grp["pre_grid"][:])
    post_grids = _decode_str_array(conn_grp["post_grid"][:])
    gemm_idxs = conn_grp["gemm_idx"][:]

    connectome: dict[str, str] = {}
    for g_key, pre_g, post_g, g_idx in zip(gemm_keys, pre_grids, post_grids, gemm_idxs):
        if not g_key:
            continue
        post_parts = post_g.split("_")
        gc_pop = "_".join(post_parts[:-2])
        gc_coords = f"{post_parts[-2]},{post_parts[-1]}"
        connectome[g_key] = f"{pre_g} -> {gc_pop}[{gc_coords}] G:{int(g_idx)}"
    return connectome


def plot_detailed_v(
    nwb_path: Path,
    vis_dir: Path,
    config,
    params,
    active_pops: list[str],
) -> None:
    """
    Builds the interactive HTML trace explorer using somatic voltages,
    optional dynamic gemmules, and stimulus currents stored in NWB (supporting
    both packed 2D matrices and legacy 1D series).
    """
    if not nwb_path.exists():
        logger.warning(f"Skipping detailed voltage traces: {nwb_path} not found.")
        return

    logger.info("Generating interactive HTML traces plot from NWB...")
    record_dt = float(getattr(params, "record_dt", 0.2))
    target_fs_hz = float(getattr(params, "vis_max_fs_hz", 1000.0))
    ds_factor = max(1, int(round((1000.0 / record_dt) / target_fs_hz)))

    with h5py.File(nwb_path, "r") as f:
        if "processing" not in f or "ecephys" not in f["processing"]:
            return

        ecephys_grp = f["processing"]["ecephys"]
        row_names = []
        pop_somas: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        pop_gemms: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

        for pop in active_pops:
            s_dict = _read_unpacked_group(
                ecephys_grp,
                packed_name=f"V_soma_{pop}",
                legacy_prefix=f"V_soma_{pop}_",
                fallback_dt_ms=record_dt,
                ds_factor=ds_factor,
                decimals=3,
            )
            if s_dict:
                row_names.append(f"{pop} Soma")
                pop_somas[pop] = s_dict

        for pop in active_pops:
            if "GC" in pop:
                g_dict = _read_unpacked_group(
                    ecephys_grp,
                    packed_name=f"V_gemm_{pop}",
                    legacy_prefix=f"V_gemm_{pop}_gemmules_",
                    fallback_dt_ms=record_dt,
                    ds_factor=ds_factor,
                    decimals=3,
                )
                if g_dict:
                    row_names.append(f"{pop} Gemmules")
                    pop_gemms[pop] = g_dict

        t_stim, stim_val = _read_sensory_input(f, ecephys_grp, record_dt, ds_factor=ds_factor)
        if len(stim_val) > 0:
            row_names.append("Sensory Input")

    num_rows = len(row_names)
    if num_rows == 0:
        logger.info("[Visualizer] No intracellular voltage or stimulus traces found. Skipping detailed_v_plot.")
        return

    fig = make_subplots(
        rows=num_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=row_names,
    )
    palette = pcolors.qualitative.Plotly + pcolors.qualitative.Alphabet + pcolors.qualitative.Dark24
    current_row = 1
    added_titles = set()

    # 1. Plot Somas
    for pop in active_pops:
        if pop not in pop_somas:
            continue
        for i, (name, (time_ms, trace)) in enumerate(sorted(pop_somas[pop].items())):
            coords = "_".join(name.split("_")[-2:])
            cell_group_id = f"{pop}_{coords}"
            title_text = f"{pop} [{coords}]"
            cell_color = palette[i % len(palette)]
            is_visible = True if i == 0 else "legendonly"

            fig.add_trace(
                go.Scatter(
                    x=time_ms,
                    y=trace,
                    mode="lines",
                    name="Soma",
                    legendgroup=cell_group_id,
                    legendgrouptitle_text=title_text if cell_group_id not in added_titles else None,
                    line=dict(color=cell_color, width=1.5),
                    opacity=0.9,
                    visible=is_visible,
                    showlegend=True,
                    hovertemplate="Soma<br>V: %{y:.2f} mV<br>T: %{x:.1f} ms<extra></extra>",
                ),
                row=current_row,
                col=1,
            )
            added_titles.add(cell_group_id)

        current_row += 1

    # 2. Plot Gemmules (only if recorded)
    for pop in active_pops:
        if "GC" not in pop or pop not in pop_gemms:
            continue
        g_dict = pop_gemms[pop]

        cell_gemms: dict[str, list[str]] = {}
        for name in sorted(g_dict.keys()):
            parts = name.split("_")
            coords = f"{parts[-3]}_{parts[-2]}"
            cell_group_id = f"{pop}_{coords}"
            cell_gemms.setdefault(cell_group_id, []).append(name)

        for cell_idx, (cell_group_id, g_names) in enumerate(cell_gemms.items()):
            coords = "_".join(cell_group_id.split("_")[-2:])
            is_visible = True if cell_idx == 0 else "legendonly"
            cell_color = palette[cell_idx % len(palette)]

            for g_idx, g_name in enumerate(g_names):
                time_ms, trace = g_dict[g_name]
                title_text = f"{pop} [{coords}]"

                fig.add_trace(
                    go.Scatter(
                        x=time_ms,
                        y=trace,
                        mode="lines",
                        name=f"Gemmule {g_idx + 1}",
                        legendgroup=cell_group_id,
                        legendgrouptitle_text=title_text if cell_group_id not in added_titles else None,
                        line=dict(color=cell_color, width=0.8),
                        opacity=0.7,
                        visible=is_visible,
                        showlegend=True,
                        hovertemplate=f"Gemmule {g_idx + 1}<br>V: %{{y:.2f}} mV<br>T: %{{x:.1f}} ms<extra></extra>",
                    ),
                    row=current_row,
                    col=1,
                )
                added_titles.add(cell_group_id)

        current_row += 1

    # 3. Plot Sensory Stimulus
    if len(stim_val) > 0:
        fig.add_trace(
            go.Scatter(
                x=t_stim,
                y=stim_val,
                mode="lines",
                name="Mean Sensory Stimulus",
                legendgroup="Inputs",
                legendgrouptitle_text="External Inputs",
                line=dict(color="magenta", width=2.0),
            ),
            row=current_row,
            col=1,
        )

    sim_name = getattr(config, "sim_name", "Simulation")
    fig.update_layout(
        title=f"Interactive Neural Traces: {sim_name}",
        plot_bgcolor="white",
        hovermode="x unified",
        legend=dict(groupclick="toggleitem", traceorder="grouped"),
        height=max(800, 250 * num_rows),
    )
    fig.update_xaxes(
        dtick=100,
        minor=dict(dtick=10, showgrid=True, gridcolor="#f0f0f0"),
        showgrid=True,
        gridwidth=1,
        gridcolor="lightgray",
        zeroline=False,
    )
    fig.update_xaxes(title_text="Time (ms)", row=num_rows, col=1)

    for r, title in enumerate(row_names, start=1):
        if "Soma" in title or "Gemmules" in title:
            fig.update_yaxes(
                title_text="Voltage (mV)",
                dtick=20,
                minor=dict(dtick=10, showgrid=True, gridcolor="#f0f0f0"),
                showgrid=True,
                gridwidth=1,
                gridcolor="lightgray",
                zeroline=True,
                zerolinecolor="black",
                zerolinewidth=1.5,
                row=r,
                col=1,
            )
        else:
            fig.update_yaxes(
                title_text="Current (nA)",
                showgrid=True,
                gridwidth=1,
                gridcolor="lightgray",
                minor=dict(showgrid=True, gridcolor="#f0f0f0"),
                zeroline=True,
                zerolinecolor="black",
                zerolinewidth=1.5,
                row=r,
                col=1,
            )

    output_path = vis_dir / "detailed_v_plot.html"
    fig.write_html(str(output_path), auto_open=False, include_plotlyjs="cdn")
    logger.info(f"Interactive traces plot saved to {output_path}")


def plot_detailed_dds(
    nwb_path: Path,
    vis_dir: Path,
    config,
    params,
    active_pops: list[str],
    ds_factor: int = 3,
) -> None:
    """
    Generates the 8-row dendrodendritic synaptic triad interactive Plotly view
    when synaptic triad or gemmule traces are present in NWB; skips cleanly otherwise.
    """
    if not nwb_path.exists():
        logger.warning(f"Skipping synaptic triad plot: {nwb_path} not found.")
        return

    record_dt = float(getattr(params, "record_dt", 0.2))
    target_fs_hz = float(getattr(params, "vis_max_fs_hz", 1000.0))
    eff_ds = max(ds_factor, int(round((1000.0 / record_dt) / target_fs_hz)))

    row_names = [
        "MC Somata",
        "AMPA Currents (Gemmule)",
        "NMDA Currents (Gemmule)",
        "GABAA Currents (Gemmule)",
        "GABAA Receptor State (R)",
        "Calcium Concentration (Gemmule)",
        "GC Gemmule Potentials",
        "GC Somata",
    ]

    with h5py.File(nwb_path, "r") as f:
        if "processing" not in f or "ecephys" not in f["processing"]:
            logger.warning("[Visualizer] ecephys module missing in NWB. Skipping synaptic triad.")
            return

        ecephys_grp = f["processing"]["ecephys"]

        ampa_map = _read_unpacked_group(
            ecephys_grp, "I_AMPA", "I_AMPA_", record_dt, ds_factor=eff_ds, decimals=5
        )
        nmda_map = _read_unpacked_group(
            ecephys_grp, "I_NMDA", "I_NMDA_", record_dt, ds_factor=eff_ds, decimals=5
        )
        gaba_map = _read_unpacked_group(
            ecephys_grp, "I_GABA", "I_GABA_", record_dt, ds_factor=eff_ds, decimals=5
        )
        gaba_r_map = _read_unpacked_group(
            ecephys_grp, "GABA_R", "GABA_R_", record_dt, ds_factor=eff_ds, decimals=4
        )

        cai_gemm_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        v_gemm_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for pop in [p for p in active_pops if "GC" in p]:
            cai_gemm_map.update(
                _read_unpacked_group(
                    ecephys_grp,
                    f"Cai_gemm_{pop}",
                    f"Cai_gemm_{pop}_gemmules_",
                    record_dt,
                    ds_factor=eff_ds,
                    decimals=6,
                )
            )
            v_gemm_map.update(
                _read_unpacked_group(
                    ecephys_grp,
                    f"V_gemm_{pop}",
                    f"V_gemm_{pop}_gemmules_",
                    record_dt,
                    ds_factor=eff_ds,
                    decimals=3,
                )
            )

        all_triad_keys = (
            {k.removeprefix("I_AMPA_") for k in ampa_map}
            | {k.removeprefix("I_NMDA_") for k in nmda_map}
            | {k.removeprefix("I_GABA_") for k in gaba_map}
            | {k.removeprefix("V_gemm_") for k in v_gemm_map}
        )

        if not all_triad_keys:
            logger.info(
                "[Visualizer] No synaptic triad or gemmule traces recorded in NWB. "
                "Skipping detailed_dds_plot."
            )
            return

        logger.info("Generating Dendrodendritic Triad visualization from NWB...")
        connectome = _build_triad_connectome_map_from_file(f)

        mc_somas = _read_unpacked_group(
            ecephys_grp, "V_soma_MC", "V_soma_MC_", record_dt, ds_factor=eff_ds, decimals=3
        )
        gc_somas_by_pop: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
            pop: _read_unpacked_group(
                ecephys_grp,
                f"V_soma_{pop}",
                f"V_soma_{pop}_",
                record_dt,
                ds_factor=eff_ds,
                decimals=3,
            )
            for pop in active_pops
            if "GC" in pop
        }

    fig = make_subplots(
        rows=8,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=row_names,
    )
    palette = pcolors.qualitative.Plotly + pcolors.qualitative.Alphabet + pcolors.qualitative.Dark24
    added_groups = set()
    color_idx = 0

    # Row 1: MC Somata
    for col_name, (t_arr, v) in sorted(mc_somas.items()):
        fig.add_trace(
            go.Scatter(
                x=t_arr,
                y=v,
                mode="lines",
                name=col_name,
                legendgroup="Mitral Cells",
                legendgrouptitle_text="Mitral Cells" if "Mitral Cells" not in added_groups else None,
                line=dict(width=1.5),
                visible="legendonly",
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        added_groups.add("Mitral Cells")

    triad_specs = [
        (ampa_map, "I_AMPA_", "AMPA", 2, dict(width=1.2)),
        (nmda_map, "I_NMDA_", "NMDA", 3, dict(width=1.2)),
        (gaba_map, "I_GABA_", "GABA Current", 4, dict(width=1.2, dash="dash")),
        (gaba_r_map, "GABA_R_", "GABA State (R)", 5, dict(width=1.5, dash="longdash")),
        (cai_gemm_map, "Cai_gemm_", "[Ca2+]i", 6, dict(width=1.2, dash="dot")),
        (v_gemm_map, "V_gemm_", "V_gemm", 7, dict(width=1.5)),
    ]

    # Rows 2-7: Synaptic Triad streams per gemmule
    for pop in [p for p in active_pops if "GC" in p]:
        pop_keys = sorted(k for k in all_triad_keys if k.startswith(f"{pop}_gemmules_"))
        for col in pop_keys:
            legend_name = connectome.get(col, col)
            legend_group = f"Synapses_{col}"
            cell_color = palette[color_idx % len(palette)]
            color_idx += 1

            for stream_map, prefix, trace_label, row_idx, line_style in triad_specs:
                pair = stream_map.get(f"{prefix}{col}")
                if pair is None:
                    continue
                t_arr, series = pair
                if len(series) == 0:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=t_arr,
                        y=series,
                        mode="lines",
                        name=trace_label,
                        legendgroup=legend_group,
                        legendgrouptitle_text=legend_name if legend_group not in added_groups else None,
                        line=dict(color=cell_color, **line_style),
                        visible="legendonly",
                        showlegend=True,
                    ),
                    row=row_idx,
                    col=1,
                )
                added_groups.add(legend_group)

    # Row 8: GC Somata
    for pop in [p for p in active_pops if "GC" in p]:
        for col_name, (t_arr, v) in sorted(gc_somas_by_pop.get(pop, {}).items()):
            fig.add_trace(
                go.Scatter(
                    x=t_arr,
                    y=v,
                    mode="lines",
                    name=col_name,
                    legendgroup=f"Somas_{pop}",
                    legendgrouptitle_text=f"{pop} Somata" if f"Somas_{pop}" not in added_groups else None,
                    line=dict(width=1.5),
                    visible="legendonly",
                    showlegend=True,
                ),
                row=8,
                col=1,
            )
            added_groups.add(f"Somas_{pop}")

    fig.update_layout(
        title=f"Dendrodendritic Triad Activity: {config.sim_name}",
        plot_bgcolor="white",
        hovermode="x unified",
        legend=dict(groupclick="toggleitem", traceorder="grouped"),
        height=1600,
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="lightgray", zeroline=False)
    fig.update_xaxes(title_text="Time (ms)", row=8, col=1)

    y_labels = [
        "Voltage (mV)",
        "Current (nA)",
        "Current (nA)",
        "Current (nA)",
        "Fraction",
        "Conc. (mM)",
        "Voltage (mV)",
        "Voltage (mV)",
    ]
    for r, label in enumerate(y_labels, start=1):
        fig.update_yaxes(title_text=label, showgrid=True, gridcolor="lightgray", zeroline=False, row=r, col=1)

    output_path = vis_dir / "detailed_dds_plot.html"
    fig.write_html(str(output_path), auto_open=False, include_plotlyjs="cdn")
    logger.info(f"Synaptic Triad interactive plot saved to {output_path}")