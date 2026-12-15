import logging
from pathlib import Path
import h5py
import numpy as np
import plotly.graph_objects as go

from src.pipeline.pipe05_visualization.vis_style import POP_COLOR_MAP

logger = logging.getLogger(__name__)


def _infer_layer_tag(z_um: float) -> str:
    """Returns a concise anatomical layer tag based on Z depth relative to MCL (z=0)."""
    if z_um < -20.0:
        return "GCL"
    if z_um <= 20.0:
        return "MCL"
    if z_um <= 370.0:
        return "EPL"
    return "GL"


def _build_column_volume_traces(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
) -> list[go.Scatter3d | go.Mesh3d]:
    """Creates the 3D OB column wireframe and translucent MCL reference plane."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    z0, z1 = z_bounds

    bx = [x0, x1, x1, x0, x0, None, x0, x1, x1, x0, x0, None, x0, x0, None, x1, x1, None, x1, x1, None, x0, x0]
    by = [y0, y0, y1, y1, y0, None, y0, y0, y1, y1, y0, None, y0, y0, None, y0, y0, None, y1, y1, None, y1, y1]
    bz = [z0, z0, z0, z0, z0, None, z1, z1, z1, z1, z1, None, z0, z1, None, z0, z1, None, z0, z1, None, z0, z1]

    wireframe = go.Scatter3d(
        x=bx,
        y=by,
        z=bz,
        mode="lines",
        line=dict(color="#cbd5e1", width=2),
        hoverinfo="skip",
        showlegend=False,
        name="Column Bounds",
    )

    mcl_plane = go.Mesh3d(
        x=[x0, x1, x1, x0],
        y=[y0, y0, y1, y1],
        z=[0.0, 0.0, 0.0, 0.0],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="#93c5fd",
        opacity=0.12,
        hoverinfo="skip",
        showlegend=False,
        name="MCL (z=0 µm)",
    )

    return [wireframe, mcl_plane]


def plot_model_topology_3d(
    nwb_path: Path,
    vis_dir: Path,
    config,
    params,
    output_filename: str = "model_topology_3d.html",
) -> Path | None:
    """
    Renders a lightweight interactive 3D topology of the OB sheet from `lfp_segments`
    and `lfp_electrodes` stored in `simulation.nwb`. Reads raw HDF5 column arrays
    directly in a single file open and batches traces per population for fast WebGL.
    """
    if not nwb_path.exists():
        logger.warning(f"[Visualizer] Skipping 3D topology plot: {nwb_path} not found.")
        return None

    with h5py.File(nwb_path, "r") as f:
        seg_grp = f.get("processing/ecephys/lfp_segments")
        if seg_grp is None or "seg_id" not in seg_grp or len(seg_grp["seg_id"]) == 0:
            logger.warning(
                "[Visualizer] 'lfp_segments' table missing or empty in NWB. "
                "Re-run simulation with updated LFPMonitor & NWBExporter to persist segment geometry."
            )
            return None

        seg_ids = np.asarray(seg_grp["seg_id"][:], dtype=np.int64)
        parent_ids = np.asarray(seg_grp["parent_seg_id"][:], dtype=np.int64)
        cell_gids = np.asarray(seg_grp["cell_gid"][:], dtype=np.int64)
        grid_is = np.asarray(seg_grp["grid_i"][:], dtype=np.int64)
        grid_js = np.asarray(seg_grp["grid_j"][:], dtype=np.int64)
        x_arr = np.asarray(seg_grp["x_um"][:], dtype=np.float64)
        y_arr = np.asarray(seg_grp["y_um"][:], dtype=np.float64)
        z_arr = np.asarray(seg_grp["z_um"][:], dtype=np.float64)
        pop_arr = np.array(
            [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in seg_grp["population"][:]],
            dtype=object,
        )
        sec_arr = np.array(
            [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in seg_grp["section"][:]],
            dtype=object,
        )

        elec_grp = f.get("processing/ecephys/lfp_electrodes")
        if elec_grp is not None and "channel" in elec_grp and len(elec_grp["channel"]) > 0:
            elec_chs = [
                c.decode("utf-8") if isinstance(c, bytes) else str(c)
                for c in elec_grp["channel"][:]
            ]
            elec_xs = np.asarray(elec_grp["x_um"][:], dtype=np.float64)
            elec_ys = np.asarray(elec_grp["y_um"][:], dtype=np.float64)
            elec_zs = np.asarray(elec_grp["z_um"][:], dtype=np.float64)
        else:
            elec_chs = []
            elec_xs = np.array([])
            elec_ys = np.array([])
            elec_zs = np.array([])

    n_unique_cells = int(np.unique(cell_gids).size)
    logger.info(
        f"[Visualizer] Building lightweight 3D topology ({len(seg_ids)} segments across "
        f"{n_unique_cells} cells)..."
    )

    max_seg_id = int(seg_ids.max())
    coord_lookup = np.full((max_seg_id + 1, 3), np.nan, dtype=np.float64)
    coord_lookup[seg_ids, 0] = x_arr
    coord_lookup[seg_ids, 1] = y_arr
    coord_lookup[seg_ids, 2] = z_arr

    col_len = float(getattr(params, "LEN", 1000.0))
    all_x = [float(x_arr.min()), float(x_arr.max())]
    all_y = [float(y_arr.min()), float(y_arr.max())]
    all_z = [float(z_arr.min()), float(z_arr.max())]

    if len(elec_chs) > 0:
        all_x.extend(elec_xs.tolist())
        all_y.extend(elec_ys.tolist())
        all_z.extend(elec_zs.tolist())

    x_bounds = (min(0.0, min(all_x) - 40.0), max(col_len, max(all_x) + 40.0))
    y_bounds = (min(0.0, min(all_y) - 40.0), max(col_len, max(all_y) + 40.0))
    z_bounds = (min(-150.0, min(all_z) - 30.0), max(400.0, max(all_z) + 30.0))

    fig = go.Figure()

    for tr in _build_column_volume_traces(x_bounds, y_bounds, z_bounds):
        fig.add_trace(tr)

    pop_trace_indices: dict[str, list[int]] = {}
    soma_trace_indices: list[int] = []
    dend_trace_indices: list[int] = []
    electrode_trace_indices: list[int] = []

    fallback_colors = {
        "MC": "#111827",
        "TC": "#d97706",
        "PV": "#16a34a",
        "GC_I": "#2563eb",
        "GC_II": "#0284c7",
        "GC_III": "#1d4ed8",
        "GC": "#2563eb",
    }

    pop_order = list(dict.fromkeys(pop_arr.tolist()))
    is_soma_global = (parent_ids == -1) | np.array([s.startswith("soma") for s in sec_arr], dtype=bool)

    for pop_name in pop_order:
        pop_mask = pop_arr == pop_name
        pop_color = POP_COLOR_MAP.get(pop_name, fallback_colors.get(pop_name, "#334155"))
        pop_trace_indices[pop_name] = []

        # A. Batched dendritic/axonal branches
        edge_mask = pop_mask & (parent_ids >= 0) & (parent_ids <= max_seg_id)
        if np.any(edge_mask):
            p_idx = parent_ids[edge_mask]
            p_xyz = coord_lookup[p_idx]
            valid_parents = ~np.isnan(p_xyz[:, 0])

            px = np.round(p_xyz[valid_parents, 0], 2)
            py = np.round(p_xyz[valid_parents, 1], 2)
            pz = np.round(p_xyz[valid_parents, 2], 2)
            cx = np.round(x_arr[edge_mask][valid_parents], 2)
            cy = np.round(y_arr[edge_mask][valid_parents], 2)
            cz = np.round(z_arr[edge_mask][valid_parents], 2)

            n_edges = len(cx)
            xs = np.empty(n_edges * 3, dtype=object)
            ys = np.empty(n_edges * 3, dtype=object)
            zs = np.empty(n_edges * 3, dtype=object)

            xs[0::3], xs[1::3], xs[2::3] = px, cx, None
            ys[0::3], ys[1::3], ys[2::3] = py, cy, None
            zs[0::3], zs[1::3], zs[2::3] = pz, cz, None

            dend_idx = len(fig.data)
            fig.add_trace(
                go.Scatter3d(
                    x=xs.tolist(),
                    y=ys.tolist(),
                    z=zs.tolist(),
                    mode="lines",
                    name=f"{pop_name} Arbors",
                    legendgroup=f"pop_{pop_name}",
                    legendgrouptitle_text=f"Population: {pop_name}",
                    line=dict(
                        color=pop_color,
                        width=2.0 if pop_name in ("MC", "TC") else 1.2,
                    ),
                    opacity=0.45 if pop_name in ("MC", "TC") else 0.30,
                    hoverinfo="skip",
                    showlegend=True,
                )
            )
            pop_trace_indices[pop_name].append(dend_idx)
            dend_trace_indices.append(dend_idx)

        # B. Batched Soma Markers (deduplicated by cell_gid)
        soma_indices = np.flatnonzero(pop_mask & is_soma_global)
        if len(soma_indices) > 0:
            _, first_pos = np.unique(cell_gids[soma_indices], return_index=True)
            uniq_soma_idx = soma_indices[np.sort(first_pos)]

            sx = np.round(x_arr[uniq_soma_idx], 2)
            sy = np.round(y_arr[uniq_soma_idx], 2)
            sz = np.round(z_arr[uniq_soma_idx], 2)
            sgids = cell_gids[uniq_soma_idx]
            sgi = grid_is[uniq_soma_idx]
            sgj = grid_js[uniq_soma_idx]

            soma_hover = [
                f"<b>{pop_name} [{int(gi)},{int(gj)}]</b> (GID {int(gid)})<br>"
                f"Pos: ({x:.1f}, {y:.1f}, {z:.1f}) µm"
                for gi, gj, gid, x, y, z in zip(sgi, sgj, sgids, sx, sy, sz)
            ]
            soma_idx = len(fig.data)
            fig.add_trace(
                go.Scatter3d(
                    x=sx,
                    y=sy,
                    z=sz,
                    mode="markers",
                    name=f"{pop_name} Somata ({len(uniq_soma_idx)})",
                    legendgroup=f"pop_{pop_name}",
                    marker=dict(
                        size=6.0 if pop_name in ("MC", "TC") else 4.0,
                        color=pop_color,
                        opacity=0.92,
                        line=dict(color="#ffffff", width=0.8),
                    ),
                    text=soma_hover,
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=True,
                )
            )
            pop_trace_indices[pop_name].append(soma_idx)
            soma_trace_indices.append(soma_idx)

    # 3. Individual Electrode Registration Sites
    titled_elecs = False
    for ch, xe, ye, ze in zip(elec_chs, elec_xs, elec_ys, elec_zs):
        layer = _infer_layer_tag(float(ze))
        elec_idx = len(fig.data)

        fig.add_trace(
            go.Scatter3d(
                x=[float(xe)],
                y=[float(ye)],
                z=[float(ze)],
                mode="markers+text",
                name=f"{ch} ({layer}, z={ze:.0f} µm)",
                legendgroup=f"electrode_{ch}",
                legendgrouptitle_text="Electrode Registration Sites" if not titled_elecs else None,
                text=[ch],
                textposition="top center",
                textfont=dict(size=10, color="#dc2626"),
                marker=dict(
                    size=7.5,
                    color="#dc2626",
                    symbol="diamond",
                    line=dict(color="#ffffff", width=1.2),
                ),
                hovertemplate=(
                    f"<b>Electrode: {ch}</b> ({layer})<br>"
                    f"Pos: ({xe:.1f}, {ye:.1f}, {ze:.1f}) µm<extra></extra>"
                ),
                showlegend=True,
            )
        )
        titled_elecs = True
        electrode_trace_indices.append(elec_idx)

    # 4. Bulk Toggle Buttons
    all_cell_indices = [idx for idxs in pop_trace_indices.values() for idx in idxs]

    buttons = [
        dict(
            label="Show All",
            method="restyle",
            args=[{"visible": True}, all_cell_indices + electrode_trace_indices],
        ),
        dict(
            label="Somas + Sites Only",
            method="restyle",
            args=[
                {
                    "visible": [True] * len(soma_trace_indices)
                    + [False] * len(dend_trace_indices)
                    + [True] * len(electrode_trace_indices)
                },
                soma_trace_indices + dend_trace_indices + electrode_trace_indices,
            ],
        ),
    ]

    for pop_name, idxs in pop_trace_indices.items():
        if idxs:
            buttons.append(
                dict(
                    label=f"Toggle {pop_name}",
                    method="restyle",
                    args=[{"visible": "legendonly"}, idxs],
                    args2=[{"visible": True}, idxs],
                )
            )

    if electrode_trace_indices:
        buttons.append(
            dict(
                label="Toggle All Sites",
                method="restyle",
                args=[{"visible": "legendonly"}, electrode_trace_indices],
                args2=[{"visible": True}, electrode_trace_indices],
            )
        )

    sim_name = getattr(config, "sim_name", "Simulation")
    fig.update_layout(
        title=dict(
            text=f"<b>3D OB Column Morphology & Probe Topology — {sim_name}</b>",
            font=dict(size=16),
        ),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        scene=dict(
            xaxis=dict(title="X (µm)", range=list(x_bounds), backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            yaxis=dict(title="Y (µm)", range=list(y_bounds), backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            zaxis=dict(title="Z Depth (µm)", range=list(z_bounds), backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.85)),
        ),
        legend=dict(
            groupclick="toggleitem",
            traceorder="grouped",
            itemsizing="constant",
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=11),
            title=dict(
                text=(
                    "<b>Populations & Sites</b><br>"
                    "<span style='font-size:10px'>Click item: toggle layer | Double-click: isolate</span>"
                )
            ),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.01,
                y=1.06,
                xanchor="left",
                yanchor="top",
                bgcolor="#f1f5f9",
                bordercolor="#cbd5e1",
                font=dict(size=11),
                buttons=buttons,
            )
        ],
        margin=dict(l=10, r=10, t=85, b=10),
        height=850,
    )

    vis_dir.mkdir(parents=True, exist_ok=True)
    out_path = vis_dir / output_filename
    fig.write_html(str(out_path), auto_open=False, include_plotlyjs="cdn")
    logger.info(f"[Visualizer] 3D model topology saved to {out_path}")
    return out_path