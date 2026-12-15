"""
vivo05_visualizer.py

Visualization suite for processed in vivo NWB files.
Generates the interactive 3D NeuroNexus probe & Welch PSD explorer alongside
optional per-channel trace, PSD, and Morlet wavelet figures.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pynwb.base import TimeSeries

from src.pipeline.pipe03_NWBhandler.NWBReader import NWBReader
from src.pipeline.pipe05_visualization.vis_lfp import (
    plot_power_spectrum,
    plot_slfp,
    plot_wavelet_spectrogram,
)
from src.pipeline.pipe05_visualization.vis_style import (
    PSD_BAND_COLORS,
    get_canonical_bands,
)

import paths

logger = logging.getLogger(__name__)


def _infer_layer_tag(z_um: float) -> str:
    """Returns an anatomical OB layer tag based on Z depth relative to MCL (z=0 um)."""
    if z_um < -20.0:
        return "GCL"
    if z_um <= 20.0:
        return "MCL"
    if z_um <= 370.0:
        return "EPL"
    return "GL"


class InVivoVisualizer:
    """
    Generates interactive and static LFP/spectral visualizations from a processed
    in vivo `.nwb` file (created by `01_rhd_converter.py`, `vivo03_map_probe.py`,
    and `vivo04_invivoprocessor.py`).
    """

    def __init__(
        self,
        nwb_path: str | Path,
        vis_dir: str | Path,
        session_label: str | None = None,
        x_limit: tuple[float, float] = (0.0, 250.0),
        f_range_wavelet: tuple[float, float] = (10.0, 250.0),
        target_channels: list[str] | None = None,
        bands: dict[str, tuple[float, float]] | None = None,
        dpi: int = 200,
        custom_logger: logging.Logger | None = None,
    ):
        self.nwb_path = Path(nwb_path)
        self.vis_dir = Path(vis_dir)
        self.vis_dir.mkdir(parents=True, exist_ok=True)
        self.logger = custom_logger or logger

        self.session_label = session_label or self.nwb_path.stem
        self.x_limit = (float(x_limit[0]), float(x_limit[1]))
        self.f_range_wavelet = (float(f_range_wavelet[0]), float(f_range_wavelet[1]))
        self.target_channels = set(target_channels) if target_channels is not None else None
        self.dpi = int(dpi)

        default_bands = {
            "Theta": (3.5, 8.5),
            "Beta": (12.0, 25.0),
            "LowGamma": (25.0, 70.0),
            "HighGamma": (70.0, 100.0),
            "HFO": (130.0, 180.0),
            "Total": (2.0, 230.0),
        }
        active_bands = bands or default_bands

        # Lightweight compatibility namespaces for shared `vis_lfp` / `vis_style` functions
        self._config = SimpleNamespace(sim_name=self.session_label)
        self._params = SimpleNamespace(
            theta_band=active_bands.get("Theta", (3.5, 8.5)),
            beta_band=active_bands.get("Beta", (12.0, 25.0)),
            lowgamma_band=active_bands.get("LowGamma", (25.0, 70.0)),
            highgamma_band=active_bands.get("HighGamma", (70.0, 100.0)),
            hfo_band=active_bands.get("HFO", (130.0, 180.0)),
            total_band=active_bands.get("Total", (2.0, 230.0)),
            vis_dpi=self.dpi,
        )

    def _discover_channels(self, ecephys) -> list[str]:
        """Discovers processed `LFP_*` channels in `lfp_electrodes` table order."""
        available = {
            name
            for name, obj in ecephys.data_interfaces.items()
            if isinstance(obj, TimeSeries)
            and name.startswith("LFP_")
            and not name.endswith("_filtered")
        }
        if self.target_channels is not None:
            available = {
                ch for ch in available
                if ch in self.target_channels or ch.removeprefix("LFP_") in self.target_channels
            }

        ordered: list[str] = []
        if "lfp_electrodes" in ecephys.data_interfaces:
            df_elec = ecephys["lfp_electrodes"].to_dataframe()
            col = "channel" if "channel" in df_elec.columns else "timeseries_name"
            if col in df_elec.columns:
                for ch in df_elec[col].astype(str):
                    if ch in available and ch not in ordered:
                        ordered.append(ch)

        for ch in sorted(available):
            if ch not in ordered:
                ordered.append(ch)
        return ordered

    def build_decomposition_explorer(
        self,
        output_filename: str = "invivo_lfp_explorer.html",
    ) -> Path | None:
        """
        Builds the interactive HTML dashboard with:
          - Top-left: 3D view of all NeuroNexus 8x8 sites fetched from `lfp_electrodes`.
          - Bottom-left: Synchronized clickable channel list with shank/site & 3D coords.
          - Right: Interactive Plotly Welch PSD viewer (Linear/Log10 toggle, zoom, band highlights).
        """
        if not self.nwb_path.exists():
            self.logger.warning(f"[InVivoVisualizer] NWB file not found: {self.nwb_path}")
            return None

        with NWBReader(self.nwb_path) as reader:
            if not reader.ecephys:
                self.logger.warning("[InVivoVisualizer] 'ecephys' module missing in NWB.")
                return None

            channels = self._discover_channels(reader.ecephys)
            if not channels:
                self.logger.warning("[InVivoVisualizer] No target LFP_* channels found.")
                return None

            # 1. Fetch all saved electrode coordinates & shank/site indices from `lfp_electrodes`
            all_electrodes: list[dict] = []
            meta_lookup: dict[str, dict] = {}
            if "lfp_electrodes" in reader.ecephys.data_interfaces:
                df_elec = reader.ecephys["lfp_electrodes"].to_dataframe()
                has_shank = "shank_idx" in df_elec.columns
                has_site = "site_idx" in df_elec.columns
                for _, row in df_elec.iterrows():
                    ch_raw = str(row["channel"])
                    loc_key = ch_raw.removeprefix("LFP_")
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
                    all_electrodes.append(info)

            # 2. Load processed Welch PSDs for each target channel
            sites_payload: list[dict] = []
            freqs_ref: list[float] = []

            for raw_name in channels:
                psd_table = f"pwr_spectrum_{raw_name}"
                df_spec = reader.get_table_as_df(psd_table)
                if df_spec.empty:
                    continue

                freqs = df_spec["frequency_hz"].to_numpy()
                power = df_spec["power_density"].to_numpy()
                f_mask = (freqs >= self.x_limit[0]) & (freqs <= self.x_limit[1])
                freqs_crop = freqs[f_mask]
                power_crop = power[f_mask]
                if len(freqs_crop) == 0:
                    continue
                if not freqs_ref:
                    freqs_ref = np.round(freqs_crop, 4).tolist()

                loc_key = raw_name.removeprefix("LFP_")
                meta = meta_lookup.get(loc_key)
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

                peak_idx = int(np.argmax(power_crop))
                sites_payload.append(
                    {
                        "loc": loc_key,
                        "x_um": x_um,
                        "y_um": y_um,
                        "z_um": z_um,
                        "shank_idx": shank_idx,
                        "site_idx": site_idx,
                        "coords_str": coords_str,
                        "probe_str": probe_str,
                        "layer": layer_tag,
                        "traces": [
                            {
                                "label": f"{loc_key} | LFP",
                                "power": power_crop.tolist(),
                                "peak_freq": float(freqs_crop[peak_idx]),
                                "peak_power": float(power_crop[peak_idx]),
                                "style": {"color": "#111111", "dash": "solid", "width": 2.2},
                            }
                        ],
                    }
                )

        if not sites_payload:
            self.logger.warning("[InVivoVisualizer] No processed PSD tables found. Run `InVivoProcessor` first.")
            return None

        active_set = {s["loc"] for s in sites_payload}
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

        shapes = []
        annotations = []
        for band_name, ((low, high), _) in get_canonical_bands(self._params).items():
            if high <= self.x_limit[0] or low >= self.x_limit[1]:
                continue
            color = PSD_BAND_COLORS.get(band_name, "blue")
            p_low = max(low, self.x_limit[0])
            p_high = min(high, self.x_limit[1])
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
    <title>In Vivo LFP Spectrogram Explorer — {self.session_label}</title>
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
            height: 320px;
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
        <h1>In Vivo LFP Spectrogram Explorer — {self.session_label}</h1>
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
                <h2>Probe Contacts ({len(sites_payload)})</h2>
                <div class="sidebar-sub">Click a contact in 3D or below to inspect its PSD</div>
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
        const X_LIMIT = [{self.x_limit[0]}, {self.x_limit[1]}];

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
                showlegend: true,
                legend: {{
                    orientation: 'h',
                    x: 0,
                    y: -0.15
                }},
                margin: {{ t: 70, r: 40, b: 80, l: 75 }}
            }};

            Plotly.react('psd-plot', traces, layout, {{
                responsive: true,
                displaylogo: false,
                modeBarButtonsToRemove: ['lasso2d', 'select2d']
            }});
        }}

        render3DVolume();
        renderSidebar();
        renderPlot();
    </script>
</body>
</html>
"""

        out_path = self.vis_dir / output_filename
        out_path.write_text(html_content, encoding="utf-8")
        self.logger.info(f"[InVivoVisualizer] Interactive probe & PSD explorer saved to {out_path}")
        return out_path

    def plot_channel_suites(self, include_time_trace: bool = False) -> None:
        """
        Generates static Welch PSD + band-AUC table and Morlet wavelet spectrograms
        (plus optional raw/filtered traces) for each target channel.
        """
        if not self.nwb_path.exists():
            self.logger.warning(f"[InVivoVisualizer] NWB file not found: {self.nwb_path}")
            return

        with NWBReader(self.nwb_path) as reader:
            if not reader.ecephys:
                return
            channels = self._discover_channels(reader.ecephys)
            if not channels:
                return

            n_total = len(channels)
            for idx, ch in enumerate(channels, start=1):
                label = ch.removeprefix("LFP_")
                ch_dir = self.vis_dir / "channels" / label
                ch_dir.mkdir(parents=True, exist_ok=True)
                self.logger.info(f"[InVivoVisualizer] [{idx}/{n_total}] Rendering static figures for {label}...")

                df_spec = reader.get_table_as_df(f"pwr_spectrum_{ch}")
                df_bw = reader.get_table_as_df(f"pwr_bandwidths_{ch}")
                df_wvlt = reader.get_table_as_df(f"wavelet_power_{ch}")

                if include_time_trace:
                    raw_pair = reader.get_time_series(ch)
                    filt_pair = reader.get_time_series(f"{ch}_filtered")
                    plot_slfp(
                        vis_dir=ch_dir,
                        raw_name=ch,
                        filt_name=f"{ch}_filtered",
                        output_filename=f"{label}_signal.png",
                        title_prefix=f"In Vivo LFP ({label})",
                        unit="uV",
                        preloaded_raw=raw_pair,
                        preloaded_filt=filt_pair,
                        dpi=self.dpi,
                    )

                plot_power_spectrum(
                    vis_dir=ch_dir,
                    config=self._config,
                    x_limit=self.x_limit,
                    psd_table_name=f"pwr_spectrum_{ch}",
                    bw_table_name=f"pwr_bandwidths_{ch}",
                    output_filename=f"{label}_spct.png",
                    title_suffix=label,
                    preloaded_spec=df_spec,
                    preloaded_bw=df_bw,
                    dpi=self.dpi,
                )

                plot_wavelet_spectrogram(
                    vis_dir=ch_dir,
                    config=self._config,
                    params=self._params,
                    f_range=self.f_range_wavelet,
                    wavelet_table_name=f"wavelet_power_{ch}",
                    output_filename=f"{label}_wvlt.png",
                    title_suffix=label,
                    cycle_averaged=False,
                    preloaded_wavelet=df_wvlt,
                    dpi=self.dpi,
                )

    def main_visualize(self, plot_all: bool = False, include_time_trace: bool = False) -> Path | None:
        """
        Entry point mirroring `Visualizer.main_visualize()`:
          - Always builds the interactive 3D probe & PSD explorer (`invivo_lfp_explorer.html`).
          - When `plot_all=True`, also exports static PSD & wavelet PNGs per channel.
        """
        self.logger.info(f"=== Starting In Vivo Visualization: {self.session_label} ===")
        explorer_path = self.build_decomposition_explorer()
        if plot_all:
            self.plot_channel_suites(include_time_trace=include_time_trace)
        self.logger.info("=== In Vivo Visualization Complete ===")
        return explorer_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


    vis = InVivoVisualizer(
        nwb_path=paths.sample_nwb,
        vis_dir=paths.sample_vis_out,
        x_limit=(0.0, 250.0),
        # Optionally restrict static PNGs to a few channels (e.g., ["AMP-A1-001", "AMP-A1DDR-001"])
        target_channels=None,
    )

    # Builds `invivo_lfp_explorer.html` immediately; set `plot_all=True` to also export static PNGs
    vis.main_visualize(plot_all=True)