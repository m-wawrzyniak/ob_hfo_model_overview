import json
import logging
from pathlib import Path
import h5py
import numpy as np

from src.pipeline.pipe04_processor.proc_lfp_handler import (
    KNOWN_LFP_COMPONENTS,
    KNOWN_LFP_POPULATIONS,
    resolve_target_lfp_channels,
)
from src.pipeline.pipe05_visualization.vis_style import (
    PSD_BAND_COLORS,
    get_canonical_bands,
)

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


def _parse_channel_parts(ts_name: str) -> tuple[str, str, str]:
    """
    Parses 'LFP_<loc>[_<pop>][_<comp>]' into (location, population_label, component_label).
    """
    stem = ts_name.removeprefix("LFP_").removesuffix("_filtered")
    parts = stem.split("_")

    comp = "total"
    if len(parts) > 1 and parts[-1] in KNOWN_LFP_COMPONENTS:
        comp = parts[-1]
        parts = parts[:-1]

    pop = "Network"
    if len(parts) > 1 and parts[-1] in KNOWN_LFP_POPULATIONS:
        pop = parts[-1]
        parts = parts[:-1]

    loc = "_".join(parts) if parts else stem
    return loc, pop, comp


def _get_trace_style(pop: str, comp: str) -> dict:
    """Assigns consistent colors and dash styles across populations and components."""
    comp_colors = {
        "total": "#111111",
        "ampa": "#d62728",
        "nmda": "#ff7f0e",
        "gaba": "#1f77b4",
        "ik": "#2ca02c",
        "ina": "#9467bd",
        "ica": "#17becf",
        "pas_cap": "#7f7f7f",
    }
    pop_dashes = {
        "Network": "solid",
        "MC": "dash",
        "TC": "dashdot",
        "GC": "dot",
        "GC_I": "dot",
        "GC_II": "dot",
        "GC_III": "dot",
        "PV": "longdash",
    }
    is_primary_total = pop == "Network" and comp == "total"
    return {
        "color": comp_colors.get(comp, "#333333"),
        "dash": pop_dashes.get(pop, "solid"),
        "width": 2.6 if is_primary_total else 1.8,
    }


class _H5SeriesProxy:
    """Minimal proxy exposing `.data` for lazy HDF5 slicing inside resolve_target_lfp_channels."""

    def __init__(self, ds):
        self.data = ds


class _H5EcephysProxy:
    """Lightweight dict-like wrapper around HDF5 /processing/ecephys for resolve_target_lfp_channels."""

    def __init__(self, ecephys_grp: h5py.Group):
        self.data_interfaces = {}
        for k, v in ecephys_grp.items():
            if not isinstance(v, h5py.Group):
                continue
            if "data" in v:
                self.data_interfaces[k] = _H5SeriesProxy(v["data"])
            elif k == "lfp_electrodes":
                self.data_interfaces[k] = v

    def __getitem__(self, key: str):
        return self.data_interfaces[key]

    def __contains__(self, key: str) -> bool:
        return key in self.data_interfaces


def _extract_soma_landmarks_from_file(f: h5py.File) -> list[dict]:
    """Fetches stored cell soma coordinates directly from an open HDF5 /units group."""
    if "units" not in f:
        return []
    u = f["units"]
    keys = set(u.keys())

    x_col = next((c for c in ("x_um", "x") if c in keys), None)
    y_col = next((c for c in ("y_um", "y") if c in keys), None)
    if x_col is None or y_col is None:
        return []

    z_col = next((c for c in ("z_um", "z") if c in keys), None)
    pop_col = next((c for c in ("population", "cell_type") if c in keys), None)

    xs = u[x_col][:]
    ys = u[y_col][:]
    zs = u[z_col][:] if z_col is not None else None
    raw_pops = u[pop_col][:] if pop_col is not None else None

    default_z = {
        "MC": 0.0,
        "TC": 180.0,
        "GC": -100.0,
        "GC_I": -100.0,
        "GC_II": -80.0,
        "GC_III": -60.0,
    }

    somas = []
    for idx in range(len(xs)):
        if raw_pops is not None:
            p_val = raw_pops[idx]
            pop = p_val.decode("utf-8") if isinstance(p_val, bytes) else str(p_val)
        else:
            pop = "Cell"
        z_val = float(zs[idx]) if zs is not None else default_z.get(pop, 0.0)
        somas.append(
            {
                "x": round(float(xs[idx]), 2),
                "y": round(float(ys[idx]), 2),
                "z": round(z_val, 2),
                "pop": pop,
            }
        )
    return somas


def plot_lfp_decomposition_explorer(
    nwb_path: Path,
    vis_dir: Path,
    config,
    params,
    x_limit: tuple[float, float] = (0, 250),
    output_filename: str = "lfp_decomposition_explorer.html",
) -> Path | None:
    """
    Builds an interactive HTML explorer with:
      - Top-left: Interactive 3D OB column volume showing fetched electrode coordinates
        from `lfp_electrodes`, laminar layer planes, and optional cell somata.
      - Bottom-left: Synchronized clickable list of processed registration sites + 3D coords.
      - Right: Interactive Plotly Welch PSD spectrogram overlaying decomposed components.
    """
    if not nwb_path.exists():
        logger.warning(f"[Visualizer] Skipping LFP decomposition explorer: {nwb_path} not found.")
        return None

    with h5py.File(nwb_path, "r") as f:
        if "processing" not in f or "ecephys" not in f["processing"]:
            logger.warning("[Visualizer] 'ecephys' module missing in NWB. Skipping decomposition explorer.")
            return None

        ecephys_grp = f["processing"]["ecephys"]
        ecephys_proxy = _H5EcephysProxy(ecephys_grp)
        target_channels = resolve_target_lfp_channels(ecephys_proxy, params)
        if not target_channels:
            logger.info("[Visualizer] No target LFP channels found for decomposition explorer.")
            return None

        # 1. Load 3D coordinates directly from `lfp_electrodes`
        coord_lookup: dict[str, tuple[float, float, float]] = {}
        all_electrodes: list[dict] = []

        if "lfp_electrodes" in ecephys_grp:
            el_grp = ecephys_grp["lfp_electrodes"]
            raw_chs = el_grp["channel"][:]
            el_xs = el_grp["x_um"][:]
            el_ys = el_grp["y_um"][:]
            el_zs = el_grp["z_um"][:]
            el_layers = el_grp["layer"][:] if "layer" in el_grp else None

            for idx in range(len(raw_chs)):
                ch_raw = raw_chs[idx]
                ch = (ch_raw.decode("utf-8") if isinstance(ch_raw, bytes) else str(ch_raw)).removeprefix("LFP_")
                x_u, y_u, z_u = float(el_xs[idx]), float(el_ys[idx]), float(el_zs[idx])
                if el_layers is not None:
                    l_raw = el_layers[idx]
                    layer = l_raw.decode("utf-8") if isinstance(l_raw, bytes) else str(l_raw)
                else:
                    layer = _infer_layer_tag(z_u)

                coord_lookup[ch] = (x_u, y_u, z_u)
                all_electrodes.append(
                    {
                        "loc": ch,
                        "x_um": x_u,
                        "y_um": y_u,
                        "z_um": z_u,
                        "layer": layer,
                    }
                )

        # 2. Group processed Welch PSD spectra by registration site
        sites_traces: dict[str, list[dict]] = {}
        freqs_ref: list[float] = []

        for raw_name in target_channels:
            psd_table = f"pwr_spectrum_{raw_name}"
            if psd_table not in ecephys_grp:
                continue

            spec_grp = ecephys_grp[psd_table]
            freqs = spec_grp["frequency_hz"][:]
            power = spec_grp["power_density"][:]
            f_mask = (freqs >= x_limit[0]) & (freqs <= x_limit[1])
            freqs_crop = freqs[f_mask]
            power_crop = power[f_mask]

            if len(freqs_crop) == 0:
                continue
            if not freqs_ref:
                freqs_ref = np.round(freqs_crop, 4).tolist()

            loc, pop, comp = _parse_channel_parts(raw_name)
            style = _get_trace_style(pop, comp)
            trace_label = f"{pop} | {comp.upper()}"

            sites_traces.setdefault(loc, []).append(
                {
                    "raw_name": raw_name,
                    "label": trace_label,
                    "pop": pop,
                    "comp": comp,
                    "power": np.round(power_crop, 6).tolist(),
                    "peak_freq": float(freqs_crop[int(np.argmax(power_crop))]),
                    "peak_power": float(np.max(power_crop)),
                    "style": style,
                }
            )

        soma_landmarks = _extract_soma_landmarks_from_file(f)

    if not sites_traces:
        logger.warning("[Visualizer] No processed PSD tables found for target LFP channels.")
        return None

    ordered_locs = [e["loc"] for e in all_electrodes if e["loc"] in sites_traces]
    for loc in sites_traces:
        if loc not in ordered_locs:
            ordered_locs.append(loc)

    sites_payload: list[dict] = []
    for loc in ordered_locs:
        coords = coord_lookup.get(loc)
        if coords is not None:
            x_um, y_um, z_um = coords
            coords_str = f"x={x_um:.1f}, y={y_um:.1f}, z={z_um:.1f} µm"
            layer_tag = _infer_layer_tag(z_um)
        else:
            x_um, y_um, z_um = None, None, None
            coords_str = "3D coordinates unavailable"
            layer_tag = "N/A"

        traces_sorted = sorted(
            sites_traces[loc],
            key=lambda t: (
                0 if (t["pop"] == "Network" and t["comp"] == "total") else 1,
                0 if t["pop"] == "Network" else 1,
                t["pop"],
                t["comp"],
            ),
        )

        sites_payload.append(
            {
                "loc": loc,
                "x_um": x_um,
                "y_um": y_um,
                "z_um": z_um,
                "coords_str": coords_str,
                "layer": layer_tag,
                "n_traces": len(traces_sorted),
                "traces": traces_sorted,
            }
        )

    active_loc_set = set(ordered_locs)
    for elec in all_electrodes:
        elec["active"] = elec["loc"] in active_loc_set

    col_len = float(getattr(params, "LEN", 1000.0))
    all_x = [e["x_um"] for e in all_electrodes] or [0.0, col_len]
    all_y = [e["y_um"] for e in all_electrodes] or [0.0, col_len]
    all_z = [e["z_um"] for e in all_electrodes] or [-150.0, 390.0]

    vol_bounds = {
        "x_min": min(0.0, min(all_x) - 50.0),
        "x_max": max(col_len, max(all_x) + 50.0),
        "y_min": min(0.0, min(all_y) - 50.0),
        "y_max": max(col_len, max(all_y) + 50.0),
        "z_min": min(-150.0, min(all_z) - 30.0),
        "z_max": max(400.0, max(all_z) + 30.0),
    }

    shapes = []
    annotations = []
    for band_name, ((low, high), _) in get_canonical_bands(params).items():
        if high <= x_limit[0] or low >= x_limit[1]:
            continue
        color = PSD_BAND_COLORS.get(band_name, "blue")
        p_low = max(low, x_limit[0])
        p_high = min(high, x_limit[1])
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": p_low,
                "y0": 0,
                "x1": p_high,
                "y1": 1,
                "fillcolor": color,
                "opacity": 0.16,
                "layer": "below",
                "line": {"width": 0},
            }
        )
        annotations.append(
            {
                "x": 0.5 * (p_low + p_high),
                "y": 1.03,
                "yref": "paper",
                "text": f"<b>{band_name}</b>",
                "showarrow": False,
                "font": {"color": color, "size": 12},
            }
        )

    sim_name = getattr(config, "sim_name", "Simulation")
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <title>LFP Decomposition Spectrogram Explorer — {sim_name}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
            margin: 0;
            padding: 14px;
            background-color: #f4f6f9;
            color: #1f2937;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }}
        .header-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
            padding: 10px 16px;
            background: #ffffff;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }}
        .header-bar h1 {{
            margin: 0;
            font-size: 17px;
            font-weight: 700;
        }}
        .controls-group {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
        }}
        .scale-btn {{
            padding: 5px 12px;
            border: 1px solid #cbd5e1;
            background: #f8fafc;
            border-radius: 5px;
            cursor: pointer;
            font-weight: 600;
            color: #334155;
        }}
        .scale-btn.active {{
            background: #1e293b;
            color: #ffffff;
            border-color: #1e293b;
        }}
        .main-container {{
            display: flex;
            flex: 1;
            gap: 14px;
            min-height: 0;
        }}
        .sidebar {{
            width: 390px;
            flex-shrink: 0;
            background: #ffffff;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .volume-box {{
            height: 310px;
            flex-shrink: 0;
            border-bottom: 1px solid #e2e8f0;
            position: relative;
        }}
        #probe-3d-plot {{
            width: 100%;
            height: 100%;
        }}
        .sidebar-header {{
            padding: 10px 14px;
            border-bottom: 1px solid #e2e8f0;
            background: #f8fafc;
        }}
        .sidebar-header h2 {{
            margin: 0 0 2px 0;
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
        }}
        .sidebar-sub {{
            font-size: 11px;
            color: #64748b;
        }}
        .site-list {{
            overflow-y: auto;
            padding: 8px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            flex: 1;
        }}
        .site-card {{
            padding: 9px 12px;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.12s ease;
            background: #ffffff;
        }}
        .site-card:hover {{
            border-color: #94a3b8;
            background: #f8fafc;
        }}
        .site-card.active {{
            border-color: #2563eb;
            background: #eff6ff;
            box-shadow: inset 3px 0 0 #2563eb;
        }}
        .site-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 3px;
        }}
        .site-name {{
            font-weight: 700;
            font-size: 13px;
            color: #0f172a;
        }}
        .layer-badge {{
            font-size: 11px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 999px;
            background: #e2e8f0;
            color: #334155;
        }}
        .site-card.active .layer-badge {{
            background: #dbeafe;
            color: #1d4ed8;
        }}
        .site-coords {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 11.5px;
            color: #475569;
        }}
        .site-meta {{
            font-size: 11px;
            color: #64748b;
            margin-top: 2px;
        }}
        .plot-panel {{
            flex: 1;
            background: #ffffff;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
            padding: 12px;
            display: flex;
            flex-direction: column;
            min-width: 0;
        }}
        #psd-plot {{
            width: 100%;
            height: 100%;
        }}
    </style>
</head>
<body>
    <div class="header-bar">
        <h1>Extracellular LFP Decomposition Spectrogram — {sim_name}</h1>
        <div class="controls-group">
            <span>Y-Axis Scale:</span>
            <button id="btn-linear" class="scale-btn active" onclick="setYScale('linear')">Linear</button>
            <button id="btn-log" class="scale-btn" onclick="setYScale('log')">Log10</button>
        </div>
    </div>

    <div class="main-container">
        <div class="sidebar">
            <div class="volume-box">
                <div id="probe-3d-plot"></div>
            </div>
            <div class="sidebar-header">
                <h2>Registration Sites ({len(sites_payload)})</h2>
                <div class="sidebar-sub">Click a site in 3D or below to inspect its PSD</div>
            </div>
            <div id="site-list" class="site-list"></div>
        </div>

        <div class="plot-panel">
            <div id="psd-plot"></div>
        </div>
    </div>

    <script>
        const FREQS = {json.dumps(freqs_ref)};
        const SITES = {json.dumps(sites_payload)};
        const ALL_ELECTRODES = {json.dumps(all_electrodes)};
        const SOMA_LANDMARKS = {json.dumps(soma_landmarks)};
        const VOL = {json.dumps(vol_bounds)};
        const BAND_SHAPES = {json.dumps(shapes)};
        const BAND_ANNOTATIONS = {json.dumps(annotations)};
        const X_LIMIT = [{x_limit[0]}, {x_limit[1]}];

        let selectedIdx = 0;
        let yAxisType = 'linear';
        let volumeInitialized = false;

        function buildVolumeBoxTraces() {{
            const x0 = VOL.x_min, x1 = VOL.x_max;
            const y0 = VOL.y_min, y1 = VOL.y_max;
            const z0 = VOL.z_min, z1 = VOL.z_max;

            const bx = [x0,x1,x1,x0,x0, null, x0,x1,x1,x0,x0, null, x0,x0, null, x1,x1, null, x1,x1, null, x0,x0];
            const by = [y0,y0,y1,y1,y0, null, y0,y0,y1,y1,y0, null, y0,y0, null, y0,y0, null, y1,y1, null, y1,y1];
            const bz = [z0,z0,z0,z0,z0, null, z1,z1,z1,z1,z1, null, z0,z1, null, z0,z1, null, z0,z1, null, z0,z1];

            const boxTrace = {{
                type: 'scatter3d',
                mode: 'lines',
                x: bx, y: by, z: bz,
                line: {{ color: '#cbd5e1', width: 2 }},
                hoverinfo: 'skip',
                showlegend: false
            }};

            const mclPlane = {{
                type: 'mesh3d',
                x: [x0, x1, x1, x0],
                y: [y0, y0, y1, y1],
                z: [0, 0, 0, 0],
                i: [0, 0],
                j: [1, 2],
                k: [2, 3],
                color: '#93c5fd',
                opacity: 0.14,
                hoverinfo: 'skip',
                showlegend: false
            }};

            const traces = [boxTrace, mclPlane];

            if (SOMA_LANDMARKS.length > 0) {{
                traces.push({{
                    type: 'scatter3d',
                    mode: 'markers',
                    x: SOMA_LANDMARKS.map(s => s.x),
                    y: SOMA_LANDMARKS.map(s => s.y),
                    z: SOMA_LANDMARKS.map(s => s.z),
                    text: SOMA_LANDMARKS.map(s => `${{s.pop}} soma`),
                    marker: {{ size: 2.5, color: '#94a3b8', opacity: 0.35 }},
                    hovertemplate: '%{{text}}<br>(%{{x:.0f}}, %{{y:.0f}}, %{{z:.0f}} µm)<extra></extra>',
                    showlegend: false
                }});
            }}

            return traces;
        }}

        function render3DVolume() {{
            const activeSite = SITES[selectedIdx];
            const activeLoc = activeSite ? activeSite.loc : null;

            const sourceElecs = ALL_ELECTRODES.length > 0
                ? ALL_ELECTRODES
                : SITES.filter(s => s.x_um !== null).map(s => ({{
                    loc: s.loc, x_um: s.x_um, y_um: s.y_um, z_um: s.z_um, layer: s.layer, active: true
                }}));

            const baseTraces = buildVolumeBoxTraces();

            const otherElecs = sourceElecs.filter(e => e.loc !== activeLoc);
            const otherTrace = {{
                type: 'scatter3d',
                mode: 'markers',
                name: 'Other Sites',
                x: otherElecs.map(e => e.x_um),
                y: otherElecs.map(e => e.y_um),
                z: otherElecs.map(e => e.z_um),
                customdata: otherElecs.map(e => e.loc),
                text: otherElecs.map(e =>
                    `<b>${{e.loc}}</b> (${{e.layer}})${{e.active ? '' : ' [unprocessed]'}}<br>` +
                    `x=${{e.x_um.toFixed(1)}}, y=${{e.y_um.toFixed(1)}}, z=${{e.z_um.toFixed(1)}} µm`
                ),
                marker: {{
                    size: otherElecs.map(e => e.active ? 5.5 : 3.5),
                    color: otherElecs.map(e => e.active ? '#475569' : '#cbd5e1'),
                    opacity: 0.85,
                    line: {{ color: '#ffffff', width: 0.8 }}
                }},
                hovertemplate: '%{{text}}<extra></extra>',
                showlegend: false
            }};

            const selElecs = sourceElecs.filter(e => e.loc === activeLoc);
            const selTrace = {{
                type: 'scatter3d',
                mode: 'markers+text',
                name: 'Selected Site',
                x: selElecs.map(e => e.x_um),
                y: selElecs.map(e => e.y_um),
                z: selElecs.map(e => e.z_um),
                text: selElecs.map(e => e.loc),
                textposition: 'top center',
                textfont: {{ size: 11, color: '#1d4ed8', family: 'Arial Black' }},
                marker: {{
                    size: 9.5,
                    color: '#2563eb',
                    symbol: 'diamond',
                    line: {{ color: '#ffffff', width: 1.5 }}
                }},
                hovertemplate: selElecs.map(e =>
                    `<b>${{e.loc}}</b> (${{e.layer}}) [ACTIVE]<br>` +
                    `x=${{e.x_um.toFixed(1)}}, y=${{e.y_um.toFixed(1)}}, z=${{e.z_um.toFixed(1)}} µm<extra></extra>`
                ),
                showlegend: false
            }};

            const layout3d = {{
                title: {{
                    text: '<b>3D Column & Probe Sites (µm)</b>',
                    font: {{ size: 12, color: '#334155' }},
                    y: 0.96
                }},
                margin: {{ l: 0, r: 0, t: 26, b: 0 }},
                paper_bgcolor: '#ffffff',
                uirevision: 'keep-camera',
                scene: {{
                    xaxis: {{
                        title: {{ text: 'X', font: {{ size: 10 }} }},
                        range: [VOL.x_min, VOL.x_max],
                        tickfont: {{ size: 9 }}
                    }},
                    yaxis: {{
                        title: {{ text: 'Y', font: {{ size: 10 }} }},
                        range: [VOL.y_min, VOL.y_max],
                        tickfont: {{ size: 9 }}
                    }},
                    zaxis: {{
                        title: {{ text: 'Z (Depth)', font: {{ size: 10 }} }},
                        range: [VOL.z_min, VOL.z_max],
                        tickfont: {{ size: 9 }}
                    }},
                    aspectmode: 'manual',
                    aspectratio: {{ x: 1, y: 1, z: 0.85 }},
                    camera: {{ eye: {{ x: 1.55, y: 1.55, z: 0.85 }} }}
                }}
            }};

            const plotDiv = document.getElementById('probe-3d-plot');
            Plotly.react(plotDiv, [...baseTraces, otherTrace, selTrace], layout3d, {{
                responsive: true,
                displayModeBar: false
            }});

            if (!volumeInitialized) {{
                volumeInitialized = true;
                plotDiv.on('plotly_click', (evt) => {{
                    if (!evt || !evt.points || evt.points.length === 0) return;
                    const clickedLoc = evt.points[0].customdata;
                    if (!clickedLoc) return;
                    const targetIdx = SITES.findIndex(s => s.loc === clickedLoc);
                    if (targetIdx !== -1) {{
                        selectSite(targetIdx, true);
                    }}
                }});
            }}
        }}

        function renderSidebar(scrollToActive = false) {{
            const listEl = document.getElementById('site-list');
            listEl.innerHTML = '';

            SITES.forEach((site, idx) => {{
                const card = document.createElement('div');
                card.className = 'site-card' + (idx === selectedIdx ? ' active' : '');
                card.onclick = () => selectSite(idx, false);

                card.innerHTML = `
                    <div class="site-top">
                        <span class="site-name">${{site.loc}}</span>
                        <span class="layer-badge">${{site.layer}}</span>
                    </div>
                    <div class="site-coords">${{site.coords_str}}</div>
                    <div class="site-meta">${{site.n_traces}} decomposed trace(s)</div>
                `;
                listEl.appendChild(card);

                if (idx === selectedIdx && scrollToActive) {{
                    card.scrollIntoView({{ block: 'nearest', behavior: 'smooth' }});
                }}
            }});
        }}

        function setYScale(mode) {{
            yAxisType = mode;
            document.getElementById('btn-linear').classList.toggle('active', mode === 'linear');
            document.getElementById('btn-log').classList.toggle('active', mode === 'log');
            renderPlot();
        }}

        function selectSite(idx, scrollCard = false) {{
            selectedIdx = idx;
            render3DVolume();
            renderSidebar(scrollCard);
            renderPlot();
        }}

        function renderPlot() {{
            const site = SITES[selectedIdx];
            if (!site) return;

            const traces = site.traces.map((tr) => ({{
                x: FREQS,
                y: tr.power,
                mode: 'lines',
                name: `${{tr.label}} (peak: ${{tr.peak_freq.toFixed(1)}} Hz)`,
                line: {{
                    color: tr.style.color,
                    width: tr.style.width,
                    dash: tr.style.dash
                }},
                hovertemplate:
                    `<b>${{tr.label}}</b><br>` +
                    `Freq: %{{x:.2f}} Hz<br>` +
                    `PSD: %{{y:.4e}} uV²/Hz<extra></extra>`
            }}));

            const layout = {{
                title: {{
                    text: `<b>Site: ${{site.loc}}</b> (${{site.layer}} | ${{site.coords_str}})`,
                    font: {{ size: 16 }}
                }},
                xaxis: {{
                    title: 'Frequency (Hz)',
                    range: X_LIMIT,
                    dtick: 20,
                    showgrid: true,
                    gridcolor: '#e2e8f0',
                    zeroline: false
                }},
                yaxis: {{
                    title: yAxisType === 'log' ? 'Power Spectral Density (log₁₀ uV²/Hz)' : 'Power Spectral Density (uV²/Hz)',
                    type: yAxisType,
                    rangemode: yAxisType === 'linear' ? 'tozero' : 'normal',
                    showgrid: true,
                    gridcolor: '#e2e8f0'
                }},
                shapes: BAND_SHAPES,
                annotations: BAND_ANNOTATIONS,
                plot_bgcolor: '#ffffff',
                paper_bgcolor: '#ffffff',
                hovermode: 'closest',
                legend: {{
                    title: {{ text: '<b>Decomposed Components</b><br><span style="font-size:11px">(Click to toggle, double-click to isolate)</span>' }},
                    orientation: 'v',
                    x: 1.02,
                    y: 1.0,
                    bgcolor: 'rgba(255,255,255,0.9)',
                    bordercolor: '#e2e8f0',
                    borderwidth: 1
                }},
                margin: {{ t: 70, r: 240, b: 60, l: 75 }}
            }};

            const config = {{
                responsive: true,
                displaylogo: false,
                modeBarButtonsToRemove: ['lasso2d', 'select2d']
            }};

            Plotly.react('psd-plot', traces, layout, config);
        }}

        render3DVolume();
        renderSidebar();
        renderPlot();
    </script>
</body>
</html>
"""

    vis_dir.mkdir(parents=True, exist_ok=True)
    out_path = vis_dir / output_filename
    out_path.write_text(html_content, encoding="utf-8")
    logger.info(f"[Visualizer] LFP decomposition spectrogram explorer saved to {out_path}")
    return out_path