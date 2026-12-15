"""
vivo08_compare_sessions.py

Generates an interactive 3D probe + overlaid Welch PSD comparison explorer (.html)
for two in vivo sessions (e.g., Pre-Ketamine segment A vs. Post-Ketamine segment D).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from pynwb.base import TimeSeries

from src.pipeline.pipe03_NWBhandler.NWBReader import NWBReader
from src.pipeline.pipe05_visualization.vis_style import PSD_BAND_COLORS

logger = logging.getLogger(__name__)

DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "Theta": (3.5, 8.5),
    "Beta": (12.0, 25.0),
    "LowGamma": (25.0, 70.0),
    "HighGamma": (70.0, 100.0),
    "HFO": (130.0, 180.0),
}


def _infer_layer_tag(z_um: float) -> str:
    """Returns an anatomical OB layer tag based on Z depth relative to MCL (z=0 um)."""
    if z_um < -20.0:
        return "GCL"
    if z_um <= 20.0:
        return "MCL"
    if z_um <= 370.0:
        return "EPL"
    return "GL"


def _resolve_nwb_path(session_or_nwb: str | Path) -> Path:
    """Resolves either a session directory (`.../RAT362_KET1_A`) or a direct `.nwb` path."""
    p = Path(session_or_nwb)
    if p.is_file() and p.suffix.lower() == ".nwb":
        return p
    if p.is_dir():
        expected = p / f"{p.name}.nwb"
        if expected.exists():
            return expected
        nwb_files = sorted(p.glob("*.nwb"))
        if len(nwb_files) == 1:
            return nwb_files[0]
        if nwb_files:
            raise FileNotFoundError(
                f"Multiple .nwb files found in {p}; pass the exact .nwb path instead."
            )
    raise FileNotFoundError(f"Could not find an .nwb file at: {p}")


def _load_session_spectra(
    nwb_path: Path,
    x_limit: tuple[float, float],
) -> tuple[dict[str, dict], list[dict], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    Loads electrode metadata and cropped Welch PSD curves `(freqs, power)` for every
    processed `LFP_*` channel in `nwb_path`.
    """
    meta_lookup: dict[str, dict] = {}
    ordered_electrodes: list[dict] = []
    spectra: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    with NWBReader(nwb_path) as reader:
        if not reader.ecephys:
            raise KeyError(f"'ecephys' processing module missing in {nwb_path}")

        if "lfp_electrodes" in reader.ecephys.data_interfaces:
            df_elec = reader.ecephys["lfp_electrodes"].to_dataframe()
            has_shank = "shank_idx" in df_elec.columns
            has_site = "site_idx" in df_elec.columns
            for _, row in df_elec.iterrows():
                loc_key = str(row["channel"]).removeprefix("LFP_")
                x_um = float(row["x_um"])
                y_um = float(row["y_um"])
                z_um = float(row["z_um"])
                shank_idx = int(row["shank_idx"]) if has_shank else None
                site_idx = int(row["site_idx"]) if has_site else None
                layer = str(row["layer"]) if "layer" in df_elec.columns else _infer_layer_tag(z_um)
                info = {
                    "loc": loc_key,
                    "x_um": x_um,
                    "y_um": y_um,
                    "z_um": z_um,
                    "shank_idx": shank_idx,
                    "site_idx": site_idx,
                    "layer": layer,
                }
                meta_lookup[loc_key] = info
                ordered_electrodes.append(info)

        raw_lfp_names = [
            name
            for name, obj in reader.ecephys.data_interfaces.items()
            if isinstance(obj, TimeSeries)
            and name.startswith("LFP_")
            and not name.endswith("_filtered")
        ]

        for raw_name in raw_lfp_names:
            df_spec = reader.get_table_as_df(f"pwr_spectrum_{raw_name}")
            if df_spec.empty:
                continue
            freqs = df_spec["frequency_hz"].to_numpy(dtype=float)
            power = df_spec["power_density"].to_numpy(dtype=float)
            mask = (freqs >= x_limit[0]) & (freqs <= x_limit[1])
            if not np.any(mask):
                continue
            loc_key = raw_name.removeprefix("LFP_")
            spectra[loc_key] = (freqs[mask], power[mask])

    return meta_lookup, ordered_electrodes, spectra


def plot_invivo_session_comparison(
    session_a: str | Path,
    session_b: str | Path,
    output_html: str | Path,
    label_a: str | None = None,
    label_b: str | None = None,
    target_channels: list[str] | None = None,
    x_limit: tuple[float, float] = (0.0, 250.0),
    bands: dict[str, tuple[float, float]] | None = None,
    title: str | None = None,
) -> Path:
    """
    Builds an interactive HTML explorer overlaying Welch PSDs from two in vivo
    recordings (`session_a` vs. `session_b`, e.g. Pre-Ketamine vs. Post-Ketamine)
    across all 3D probe contacts.

    Parameters
    ----------
    session_a : str | Path
        Baseline recording directory (e.g. `.../RAT362_KET1_A`) or `.nwb` path.
    session_b : str | Path
        Comparison recording directory (e.g. `.../RAT362_KET1_D`) or `.nwb` path.
    output_html : str | Path
        Full destination path (including `.html` filename) where the plot will be saved.
    label_a : str | None, default None
        Legend label for session A (defaults to `<session_a_stem> (Baseline)`).
    label_b : str | None, default None
        Legend label for session B (defaults to `<session_b_stem> (Post)`).
    target_channels : list[str] | None, default None
        Optional subset of channels (e.g. `["AMP-A1-001", "AMP-A1DDR-001"]`).
        If None, includes all common channels present in both recordings.
    x_limit : tuple[float, float], default (0.0, 250.0)
        Frequency display range in Hz.
    bands : dict[str, tuple[float, float]] | None, default None
        Canonical frequency bands for background highlights.
    title : str | None, default None
        Custom page header title.

    Returns
    -------
    Path
        Path to the written HTML file.
    """
    nwb_a = _resolve_nwb_path(session_a)
    nwb_b = _resolve_nwb_path(session_b)
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lbl_a = label_a or f"{nwb_a.stem} (Pre)"
    lbl_b = label_b or f"{nwb_b.stem} (Post)"
    page_title = title or f"In Vivo PSD Comparison: {nwb_a.stem} vs. {nwb_b.stem}"

    meta_a, elecs_a, spec_a = _load_session_spectra(nwb_a, x_limit=x_limit)
    meta_b, elecs_b, spec_b = _load_session_spectra(nwb_b, x_limit=x_limit)

    common_locs = set(spec_a.keys()) & set(spec_b.keys())
    if target_channels is not None:
        wanted = {ch.removeprefix("LFP_") for ch in target_channels}
        common_locs &= wanted

    if not common_locs:
        raise ValueError(
            f"No overlapping processed channels with PSD tables found between {nwb_a.name} and {nwb_b.name}."
        )

    all_electrodes = elecs_a if elecs_a else elecs_b
    meta_lookup = meta_a if meta_a else meta_b

    ordered_locs = [e["loc"] for e in all_electrodes if e["loc"] in common_locs]
    for loc in sorted(common_locs):
        if loc not in ordered_locs:
            ordered_locs.append(loc)

    freqs_ref: list[float] = []
    sites_payload: list[dict] = []

    for loc in ordered_locs:
        fa, pa = spec_a[loc]
        fb, pb = spec_b[loc]

        if not freqs_ref:
            freqs_ref = np.round(fa, 4).tolist()
        f_axis = np.asarray(freqs_ref, dtype=float)

        # Interpolate onto shared frequency grid if sampling rates / nperseg differed slightly
        pa_aligned = pa if (len(fa) == len(f_axis) and np.allclose(fa, f_axis)) else np.interp(f_axis, fa, pa)
        pb_aligned = pb if (len(fb) == len(f_axis) and np.allclose(fb, f_axis)) else np.interp(f_axis, fb, pb)

        eps = 1e-18
        ratio_ba = pb_aligned / np.maximum(pa_aligned, eps)
        diff_ba = pb_aligned - pa_aligned

        meta = meta_lookup.get(loc)
        if meta is not None:
            x_um, y_um, z_um = meta["x_um"], meta["y_um"], meta["z_um"]
            shank_idx, site_idx = meta["shank_idx"], meta["site_idx"]
            layer_tag = meta["layer"]
            coords_str = f"x={x_um:.0f}, y={y_um:.0f}, z={z_um:.0f} µm"
            probe_str = (
                f"Shank {shank_idx} | Site {site_idx}"
                if (shank_idx is not None and site_idx is not None)
                else "In vivo channel"
            )
        else:
            x_um = y_um = z_um = None
            shank_idx = site_idx = None
            layer_tag = "N/A"
            coords_str = "3D coordinates unavailable"
            probe_str = "Unmapped channel"

        peak_a_idx = int(np.argmax(pa_aligned))
        peak_b_idx = int(np.argmax(pb_aligned))

        sites_payload.append(
            {
                "loc": loc,
                "x_um": x_um,
                "y_um": y_um,
                "z_um": z_um,
                "shank_idx": shank_idx,
                "site_idx": site_idx,
                "coords_str": coords_str,
                "probe_str": probe_str,
                "layer": layer_tag,
                "power_a": np.round(pa_aligned, 6).tolist(),
                "power_b": np.round(pb_aligned, 6).tolist(),
                "ratio_ba": np.round(ratio_ba, 4).tolist(),
                "diff_ba": np.round(diff_ba, 6).tolist(),
                "peak_freq_a": float(f_axis[peak_a_idx]),
                "peak_power_a": float(pa_aligned[peak_a_idx]),
                "peak_freq_b": float(f_axis[peak_b_idx]),
                "peak_power_b": float(pb_aligned[peak_b_idx]),
            }
        )

    active_set = set(ordered_locs)
    for elec in all_electrodes:
        elec["active"] = elec["loc"] in active_set

    all_x = [e["x_um"] for e in all_electrodes] or [0.0, 1400.0]
    all_y = [e["y_um"] for e in all_electrodes] or [0.0, 1000.0]
    all_z = [e["z_um"] for e in all_electrodes] or [-400.0, 1000.0]
    vol_bounds = {
        "x_min": min(0.0, min(all_x) - 100.0),
        "x_max": max(all_x) + 100.0,
        "y_min": min(0.0, min(all_y) - 100.0),
        "y_max": max(all_y) + 100.0,
        "z_min": min(all_z) - 80.0,
        "z_max": max(all_z) + 80.0,
    }

    active_bands = bands or DEFAULT_BANDS
    shapes = []
    annotations = []
    for band_name, (low, high) in active_bands.items():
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

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <title>{page_title}</title>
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
            gap: 12px;
            flex-wrap: wrap;
        }}
        .header-bar h1 {{
            margin: 0;
            font-size: 16px;
            font-weight: 700;
        }}
        .controls-row {{
            display: flex;
            align-items: center;
            gap: 16px;
            flex-wrap: wrap;
        }}
        .controls-group {{
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 12.5px;
        }}
        .scale-btn {{
            padding: 5px 11px;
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
        <h1>{page_title}</h1>
        <div class="controls-row">
            <div class="controls-group">
                <span>View:</span>
                <button id="mode-overlay" class="scale-btn active" onclick="setCompareMode('overlay')">Overlay (Pre vs Post)</button>
                <button id="mode-ratio" class="scale-btn" onclick="setCompareMode('ratio')">Ratio (Post / Pre)</button>
                <button id="mode-diff" class="scale-btn" onclick="setCompareMode('diff')">Diff (Post − Pre)</button>
            </div>
            <div class="controls-group">
                <span>Y-Axis:</span>
                <button id="btn-linear" class="scale-btn active" onclick="setYScale('linear')">Linear</button>
                <button id="btn-log" class="scale-btn" onclick="setYScale('log')">Log10</button>
            </div>
        </div>
    </div>

    <div class="main-container">
        <div class="sidebar">
            <div class="volume-box">
                <div id="probe-3d-plot"></div>
            </div>
            <div class="sidebar-header">
                <h2>Probe Contacts ({len(sites_payload)})</h2>
                <div class="sidebar-sub">Click a contact in 3D or below to compare PSDs</div>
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
        const VOL = {json.dumps(vol_bounds)};
        const BAND_SHAPES = {json.dumps(shapes)};
        const BAND_ANNOTATIONS = {json.dumps(annotations)};
        const X_LIMIT = [{x_limit[0]}, {x_limit[1]}];
        const LABEL_A = {json.dumps(lbl_a)};
        const LABEL_B = {json.dumps(lbl_b)};

        let selectedIdx = 0;
        let yAxisType = 'linear';
        let compareMode = 'overlay';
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

            return [boxTrace, mclPlane];
        }}

        function render3DVolume() {{
            const activeSite = SITES[selectedIdx];
            const activeLoc = activeSite ? activeSite.loc : null;

            const sourceElecs = ALL_ELECTRODES.length > 0
                ? ALL_ELECTRODES
                : SITES.filter(s => s.x_um !== null);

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
                    `<b>${{e.loc}}</b> (${{e.layer}})${{e.shank_idx !== null ? ` | S${{e.shank_idx}}:C${{e.site_idx}}` : ''}}<br>` +
                    `x=${{e.x_um.toFixed(0)}}, y=${{e.y_um.toFixed(0)}}, z=${{e.z_um.toFixed(0)}} µm`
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
                    `x=${{e.x_um.toFixed(0)}}, y=${{e.y_um.toFixed(0)}}, z=${{e.z_um.toFixed(0)}} µm<extra></extra>`
                ),
                showlegend: false
            }};

            const layout3d = {{
                title: {{
                    text: '<b>NeuroNexus 8×8 Probe Geometry (µm)</b>',
                    font: {{ size: 12, color: '#334155' }},
                    y: 0.96
                }},
                margin: {{ l: 0, r: 0, t: 26, b: 0 }},
                paper_bgcolor: '#ffffff',
                uirevision: 'keep-camera',
                scene: {{
                    xaxis: {{
                        title: {{ text: 'X (Shanks)', font: {{ size: 10 }} }},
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
                    aspectratio: {{ x: 1.1, y: 0.8, z: 1.0 }},
                    camera: {{ eye: {{ x: 1.45, y: 1.65, z: 0.85 }} }}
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
                    <div class="site-meta">${{site.probe_str}}</div>
                `;
                listEl.appendChild(card);

                if (idx === selectedIdx && scrollToActive) {{
                    card.scrollIntoView({{ block: 'nearest', behavior: 'smooth' }});
                }}
            }});
        }}

        function setYScale(mode) {{
            if (compareMode === 'diff' && mode === 'log') {{
                // Signed difference contains negative values; keep linear axis
                return;
            }}
            yAxisType = mode;
            document.getElementById('btn-linear').classList.toggle('active', mode === 'linear');
            document.getElementById('btn-log').classList.toggle('active', mode === 'log');
            renderPlot();
        }}

        function setCompareMode(mode) {{
            compareMode = mode;
            document.getElementById('mode-overlay').classList.toggle('active', mode === 'overlay');
            document.getElementById('mode-ratio').classList.toggle('active', mode === 'ratio');
            document.getElementById('mode-diff').classList.toggle('active', mode === 'diff');
            if (mode === 'diff' && yAxisType === 'log') {{
                yAxisType = 'linear';
                document.getElementById('btn-linear').classList.add('active');
                document.getElementById('btn-log').classList.remove('active');
            }}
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

            let traces = [];
            let yTitle = '';
            let extraShapes = [...BAND_SHAPES];

            if (compareMode === 'overlay') {{
                traces = [
                    {{
                        x: FREQS,
                        y: site.power_a,
                        mode: 'lines',
                        name: `${{LABEL_A}} (peak: ${{site.peak_freq_a.toFixed(1)}} Hz)`,
                        line: {{ color: '#1d4ed8', width: 2.2, dash: 'dash' }},
                        hovertemplate: `<b>${{LABEL_A}}</b><br>Freq: %{{x:.2f}} Hz<br>PSD: %{{y:.4e}} uV²/Hz<extra></extra>`
                    }},
                    {{
                        x: FREQS,
                        y: site.power_b,
                        mode: 'lines',
                        name: `${{LABEL_B}} (peak: ${{site.peak_freq_b.toFixed(1)}} Hz)`,
                        line: {{ color: '#dc2626', width: 2.4, dash: 'solid' }},
                        fill: 'tonexty',
                        fillcolor: 'rgba(220, 38, 38, 0.08)',
                        hovertemplate: `<b>${{LABEL_B}}</b><br>Freq: %{{x:.2f}} Hz<br>PSD: %{{y:.4e}} uV²/Hz<extra></extra>`
                    }}
                ];
                yTitle = yAxisType === 'log'
                    ? 'Power Spectral Density (log₁₀ uV²/Hz)'
                    : 'Power Spectral Density (uV²/Hz)';
            }} else if (compareMode === 'ratio') {{
                traces = [
                    {{
                        x: FREQS,
                        y: site.ratio_ba,
                        mode: 'lines',
                        name: `Ratio: ${{LABEL_B}} / ${{LABEL_A}}`,
                        line: {{ color: '#7c3aed', width: 2.3 }},
                        hovertemplate: `<b>Post / Pre Ratio</b><br>Freq: %{{x:.2f}} Hz<br>Ratio: %{{y:.2f}}×<extra></extra>`
                    }}
                ];
                extraShapes.push({{
                    type: 'line',
                    xref: 'paper',
                    yref: 'y',
                    x0: 0,
                    x1: 1,
                    y0: 1.0,
                    y1: 1.0,
                    line: {{ color: '#475569', width: 1.4, dash: 'dot' }}
                }});
                yTitle = yAxisType === 'log'
                    ? 'Power Ratio (log₁₀ Post / Pre)'
                    : 'Power Ratio (Post / Pre, 1.0 = No Change)';
            }} else {{
                traces = [
                    {{
                        x: FREQS,
                        y: site.diff_ba,
                        mode: 'lines',
                        name: `Difference: ${{LABEL_B}} − ${{LABEL_A}}`,
                        line: {{ color: '#0f766e', width: 2.3 }},
                        fill: 'tozeroy',
                        fillcolor: 'rgba(15, 118, 110, 0.12)',
                        hovertemplate: `<b>Post − Pre Diff</b><br>Freq: %{{x:.2f}} Hz<br>ΔPSD: %{{y:.4e}} uV²/Hz<extra></extra>`
                    }}
                ];
                extraShapes.push({{
                    type: 'line',
                    xref: 'paper',
                    yref: 'y',
                    x0: 0,
                    x1: 1,
                    y0: 0.0,
                    y1: 0.0,
                    line: {{ color: '#475569', width: 1.4, dash: 'dot' }}
                }});
                yTitle = 'Signed PSD Change (Post − Pre, uV²/Hz)';
            }}

            const layout = {{
                title: {{
                    text: `<b>${{site.loc}}</b> (${{site.probe_str}} | ${{site.layer}} | ${{site.coords_str}})`,
                    font: {{ size: 15 }}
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
                    title: yTitle,
                    type: yAxisType,
                    rangemode: (yAxisType === 'linear' && compareMode === 'overlay') ? 'tozero' : 'normal',
                    showgrid: true,
                    gridcolor: '#e2e8f0'
                }},
                shapes: extraShapes,
                annotations: BAND_ANNOTATIONS,
                plot_bgcolor: '#ffffff',
                paper_bgcolor: '#ffffff',
                hovermode: 'x unified',
                showlegend: true,
                legend: {{
                    orientation: 'h',
                    x: 0,
                    y: -0.15
                }},
                margin: {{ t: 70, r: 40, b: 85, l: 80 }}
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

    out_path.write_text(html_content, encoding="utf-8")
    logger.info(f"[InVivoCompare] Interactive session comparison saved to {out_path}")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    base_processed = Path("/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/invivo_handling/invivo_data")

    dir_pre = base_processed / "RAT362_KET1_A"
    dir_post = base_processed / "RAT362_KET1_D"
    out_file = "/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/invivo_handling/invivo_vis/" + "RAT362_KET1_A_vs_D_explorer.html"

    plot_invivo_session_comparison(
        session_a=dir_pre,
        session_b=dir_post,
        output_html=out_file,
        label_a="RAT362_KET1_A (Pre-Ketamine)",
        label_b="RAT362_KET1_D (Post-Ketamine)",
        x_limit=(0.0, 250.0),
    )