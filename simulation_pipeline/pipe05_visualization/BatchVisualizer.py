import concurrent.futures
import itertools
import json
import logging
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import plotly.express as px

from src.pipeline.pipe03_NWBhandler.NWBReader import NWBReader

logger = logging.getLogger(__name__)


class BatchVisualizer:
    """
    Generates cross-simulation interactive visualizations for batch runs:
      1. Unified multi-slider HTML dashboards for somatic, MC synapse-site,
         and 3D transmembrane-current extracellular (MCL, EPL, ...) PSD sweeps
      2. 3D parameter interaction scatter plots across oscillation metrics
    """

    def __init__(self, config, parameters=None):
        self.config = config
        self.params = parameters
        self.agg_data_dir = Path(self.config.agg_data_dir)
        self.agg_vis_dir = Path(self.config.agg_vis_dir)
        self.ind_results_dir = Path(self.config.ind_results)

        self.agg_vis_dir.mkdir(parents=True, exist_ok=True)

        self.bands = {
            "Theta": ((3.5, 8.5), "cyan"),
            "Beta": ((12.0, 25.0), "limegreen"),
            "LowGamma": ((25.0, 70.0), "yellow"),
            "HighGamma": ((70.0, 100.0), "darkorange"),
            "HFO": ((130.0, 180.0), "crimson"),
        }

    def _get_varied_parameters(self) -> list[str]:
        """Identifies parameters with >1 unique value across completed simulations."""
        status_dict = self.config.load_status()
        if not status_dict:
            logger.error("[BatchVisualizer] Cannot load batch_status.json to identify parameters.")
            return []

        param_values = {}
        for _, info in status_dict.items():
            if info.get("status") == "complete" and "params" in info:
                for k, v in info["params"].items():
                    param_values.setdefault(k, set())
                    try:
                        param_values[k].add(v)
                    except TypeError:
                        param_values[k].add(str(v))

        varied_params = [k for k, v in param_values.items() if len(v) > 1]
        logger.info(f"[BatchVisualizer] Identified varied parameters: {varied_params}")
        return varied_params

    def _discover_extracellular_psd_tables(self) -> list[str]:
        """
        Inspects the first available completed simulation.nwb to discover all
        extracellular PSD DynamicTables (e.g., 'pwr_spectrum_LFP_MCL', 'pwr_spectrum_LFP_EPL').
        """
        status_dict = self.config.load_status() or {}
        for sim_name, info in sorted(status_dict.items()):
            if info.get("status") != "complete":
                continue
            nwb_path = self.config.get_sim_nwb_path(sim_name)
            if not nwb_path.exists():
                continue
            try:
                with h5py.File(nwb_path, "r") as f:
                    ecephys = f["processing"]["ecephys"]
                    tables = sorted(
                        k for k in ecephys.keys() if k.startswith("pwr_spectrum_LFP_")
                    )
                    if tables:
                        return tables
            except Exception:
                with NWBReader(nwb_path) as reader:
                    if reader.ecephys:
                        tables = sorted(
                            k
                            for k in reader.ecephys.data_interfaces.keys()
                            if k.startswith("pwr_spectrum_LFP_")
                        )
                        if tables:
                            return tables
        return []

    @staticmethod
    def _read_spectrum_fast(
        nwb_path: Path,
        max_freq: float,
        table_name: str = "pwr_spectrum",
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fast HDF5 direct read of a spectral DynamicTable (e.g. 'pwr_spectrum',
        'pwr_spectrum_mc_syn', 'pwr_spectrum_LFP_MCL', 'pwr_spectrum_LFP_EPL')
        cropped to max_freq, avoiding full PyNWB validation.
        """
        if not nwb_path.exists():
            return np.array([]), np.array([])

        try:
            with h5py.File(nwb_path, "r") as f:
                ecephys = f["processing"]["ecephys"]
                if table_name not in ecephys:
                    return np.array([]), np.array([])
                spec_grp = ecephys[table_name]
                freqs = spec_grp["frequency_hz"][:]
                power = spec_grp["power_density"][:]
        except Exception:
            with NWBReader(nwb_path) as reader:
                df_spec = reader.get_table_as_df(table_name)
            if df_spec.empty:
                return np.array([]), np.array([])
            freqs = df_spec["frequency_hz"].values
            power = df_spec["power_density"].values

        mask = freqs <= max_freq
        return freqs[mask], power[mask]

    # =========================================================================
    # 1. UNIFIED MULTI-SLIDER PSD DASHBOARD
    # =========================================================================
    def generate_unified_psd_dashboard(
        self,
        x_limit: tuple[float, float] = (0, 250),
        table_name: str = "pwr_spectrum",
        output_filename: str = "unified_psd_dashboard.html",
        title_prefix: str = "Somatic sLFP",
        line_color: str = "black",
    ):
        """
        Builds a standalone HTML dashboard with interactive UI sliders for every
        varied parameter, updating a live Plotly PSD trace on slider movement.
        """
        varied_params = self._get_varied_parameters()
        status_dict = self.config.load_status()

        if not varied_params:
            logger.warning("[BatchVisualizer] No varied parameters found. Skipping unified dashboard.")
            return

        logger.info(
            f"[BatchVisualizer] Building unified multi-slider PSD dashboard "
            f"for '{table_name}' ({title_prefix})..."
        )

        # 1. Build sorted parameter grids and slider index mappings
        raw_grids = {p: set() for p in varied_params}
        completed_sims = []

        for sim_name, info in sorted(status_dict.items()):
            if info.get("status") == "complete" and "params" in info:
                completed_sims.append((sim_name, info["params"]))
                for p in varied_params:
                    val = info["params"][p]
                    raw_grids[p].add(json.dumps(val, sort_keys=True) if isinstance(val, dict) else val)

        sorted_grids = {p: sorted(raw_grids[p]) for p in varied_params}
        val_to_idx = {
            p: {val: idx for idx, val in enumerate(sorted_grids[p])}
            for p in varied_params
        }

        # 2. Load spectra concurrently via HDF5 direct reads
        def _load_task(item):
            sim_name, sim_params = item
            nwb_path = self.config.get_sim_nwb_path(sim_name)
            f_arr, p_arr = self._read_spectrum_fast(
                nwb_path, max_freq=x_limit[1], table_name=table_name
            )
            key_indices = []
            for p in varied_params:
                raw_val = sim_params[p]
                lookup_val = json.dumps(raw_val, sort_keys=True) if isinstance(raw_val, dict) else raw_val
                key_indices.append(str(val_to_idx[p][lookup_val]))
            idx_key = "|".join(key_indices)
            return idx_key, f_arr, p_arr

        sim_data = {}
        freqs = []
        max_y_global = 0.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for idx_key, f_arr, p_arr in pool.map(_load_task, completed_sims):
                if len(p_arr) == 0:
                    continue
                if len(freqs) == 0:
                    freqs = np.round(f_arr, 3).tolist()
                local_max = float(np.max(p_arr))
                if local_max > max_y_global:
                    max_y_global = local_max
                sim_data[idx_key] = np.round(p_arr, 6).tolist()

        if not sim_data:
            logger.warning(
                f"[BatchVisualizer] No spectral datasets found for '{table_name}'. "
                f"Skipping '{output_filename}'."
            )
            return

        # 3. Setup background frequency band highlights
        shapes = []
        annotations = []
        for name, ((low, high), color) in self.bands.items():
            if high <= x_limit[0] or low >= x_limit[1]:
                continue
            plot_low = max(low, x_limit[0])
            plot_high = min(high, x_limit[1])
            shapes.append({
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": plot_low,
                "y0": 0,
                "x1": plot_high,
                "y1": 1,
                "fillcolor": color,
                "opacity": 0.2,
                "layer": "below",
                "line": {"width": 0},
            })
            annotations.append({
                "x": (plot_low + plot_high) / 2,
                "y": 1.05,
                "yref": "paper",
                "text": f"<b>{name}</b>",
                "showarrow": False,
                "font": {"color": color, "size": 14},
            })

        # 4. Construct slider HTML and JS expressions
        html_sliders = ""
        js_get_key_parts = []
        js_update_labels = []

        for p in varied_params:
            steps = len(sorted_grids[p]) - 1
            html_sliders += f"""
            <div class="slider-container">
                <label><b>{p}</b>: <span id="label_{p}" class="val-label"></span></label>
                <input type="range" id="slider_{p}" min="0" max="{steps}" step="1" value="0" oninput="updatePlot()">
            </div>
            """
            js_get_key_parts.append(f"document.getElementById('slider_{p}').value")
            js_update_labels.append(
                f"document.getElementById('label_{p}').innerText = param_grids['{p}'][document.getElementById('slider_{p}').value];"
            )

        js_key_constructor = " + '|' + ".join(js_get_key_parts)
        js_label_updater = "\n            ".join(js_update_labels)

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{title_prefix} PSD Batch Dashboard: {self.config.batch_name}</title>
            <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; display: flex; flex-direction: column; align-items: center; background-color: #f8f9fa; }}
                #dashboard {{ display: flex; width: 95%; max-width: 1400px; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
                #controls {{ width: 320px; padding-right: 20px; border-right: 1px solid #ddd; display: flex; flex-direction: column; gap: 15px; }}
                #plot-container {{ flex-grow: 1; padding-left: 20px; }}
                .slider-container {{ display: flex; flex-direction: column; gap: 5px; }}
                .val-label {{ color: crimson; font-weight: bold; }}
                input[type=range] {{ width: 100%; cursor: pointer; }}
                h2 {{ margin-top: 0; color: #333; }}
                #warning {{ color: red; font-weight: bold; margin-top: 10px; display: none; }}
            </style>
        </head>
        <body>
            <div id="dashboard">
                <div id="controls">
                    <h2>Parameters</h2>
                    {html_sliders}
                    <div id="warning">Simulation data not found for this combination.</div>
                </div>
                <div id="plot-container">
                    <div id="plotly-div"></div>
                </div>
            </div>

            <script>
                const freqs = {json.dumps(freqs, separators=(",", ":"))};
                const sim_data = {json.dumps(sim_data, separators=(",", ":"))};
                const param_grids = {json.dumps(sorted_grids)};
                const shapes = {json.dumps(shapes)};
                const annotations = {json.dumps(annotations)};

                const layout = {{
                    title: "{title_prefix} PSD Sweep: {self.config.batch_name}",
                    xaxis: {{ title: "Frequency (Hz)", range: [{x_limit[0]}, {x_limit[1]}] }},
                    yaxis: {{ title: "Power Spectral Density (a.u.)", range: [0, {max_y_global * 1.15}] }},
                    shapes: shapes,
                    annotations: annotations,
                    plot_bgcolor: 'white'
                }};

                function updatePlot() {{
                    {js_label_updater}
                    const current_key = {js_key_constructor};
                    const warningDiv = document.getElementById('warning');

                    let y_data = [];
                    if (sim_data.hasOwnProperty(current_key)) {{
                        y_data = sim_data[current_key];
                        warningDiv.style.display = 'none';
                    }} else {{
                        warningDiv.style.display = 'block';
                    }}

                    const trace = {{
                        x: freqs,
                        y: y_data,
                        mode: 'lines',
                        line: {{ color: '{line_color}', width: 2.5 }},
                        name: '{title_prefix} Power Spectrum'
                    }};

                    Plotly.react('plotly-div', [trace], layout);
                }}

                updatePlot();
            </script>
        </body>
        </html>
        """

        out_path = self.agg_vis_dir / output_filename
        with open(out_path, "w") as f:
            f.write(html_content)

        logger.info(f"[BatchVisualizer] Saved Unified PSD Dashboard ({title_prefix}) to: {out_path}")

    # =========================================================================
    # 2. 3D PARAMETER INTERACTION SCATTER PLOTS
    # =========================================================================
    def plot_3d_scatter(
        self,
        params_tuple: tuple[str, str, str],
        color_metric: str,
        size_metric: str | None = None,
        freq_band_limit: tuple[float, float] | None = None,
    ):
        """Generates an interactive 3D scatter plot in Plotly spanning 3 varied parameters."""
        if len(params_tuple) != 3:
            logger.error("[BatchVisualizer] plot_3d_scatter requires exactly three parameter names.")
            return

        pwr_csv_path = self.agg_data_dir / "pwr_peaks.csv"
        if not pwr_csv_path.exists():
            summary_path = self.agg_data_dir / "batch_summary.csv"
            if summary_path.exists():
                pwr_csv_path = summary_path
            else:
                logger.error(f"[BatchVisualizer] Cannot generate 3D plot: Data not found at {pwr_csv_path}")
                return

        df_peaks = pd.read_csv(pwr_csv_path)
        id_col = "sim_name" if "sim_name" in df_peaks.columns else ("sim_id" if "sim_id" in df_peaks.columns else None)
        if not id_col:
            logger.error("[BatchVisualizer] Neither 'sim_name' nor 'sim_id' found in aggregated metrics table.")
            return

        status_dict = self.config.load_status()
        param_records = []
        param_keys = list(params_tuple)

        for s_name, info in status_dict.items():
            if info.get("status") == "complete" and "params" in info:
                s_params = info["params"]
                if all(k in s_params for k in param_keys):
                    record = {id_col: s_name}
                    for k in param_keys:
                        record[k] = s_params[k]
                    param_records.append(record)

        df_params = pd.DataFrame(param_records)
        if df_params.empty:
            logger.error(f"[BatchVisualizer] Parameters {param_keys} not found in batch status.")
            return

        overlap_cols = [c for c in df_peaks.columns if c in df_params.columns and c != id_col]
        df_merged = pd.merge(df_params, df_peaks.drop(columns=overlap_cols), on=id_col)

        if color_metric not in df_merged.columns:
            if f"{color_metric}_hz" in df_merged.columns:
                color_metric = f"{color_metric}_hz"
            elif color_metric == "peak_pwr_total" and "abs_pwr_Total" in df_merged.columns:
                color_metric = "abs_pwr_Total"

        if size_metric and size_metric not in df_merged.columns:
            if f"{size_metric}_hz" in df_merged.columns:
                size_metric = f"{size_metric}_hz"
            elif size_metric == "peak_pwr_total" and "abs_pwr_Total" in df_merged.columns:
                size_metric = "abs_pwr_Total"

        freq_col = "peak_freq_hz" if "peak_freq_hz" in df_merged.columns else "peak_freq"
        if freq_band_limit and freq_col in df_merged.columns:
            min_hz, max_hz = freq_band_limit
            df_merged = df_merged[(df_merged[freq_col] >= min_hz) & (df_merged[freq_col] <= max_hz)]

        subset_drop = [color_metric] + ([size_metric] if size_metric else [])
        df_merged.dropna(subset=[c for c in subset_drop if c in df_merged.columns], inplace=True)

        if df_merged.empty:
            logger.warning(f"[BatchVisualizer] No valid data remaining for axes {param_keys} with color={color_metric}.")
            return

        x_col, y_col, z_col = param_keys

        numeric_cols = df_merged.select_dtypes(include=[np.number]).columns.tolist()
        agg_dict = {col: "mean" for col in numeric_cols if col not in [x_col, y_col, z_col]}
        agg_dict[id_col] = "count"

        df_agg = df_merged.groupby([x_col, y_col, z_col]).agg(agg_dict).reset_index()
        df_agg.rename(columns={id_col: "sim_count"}, inplace=True)

        plot_size_col = size_metric
        if size_metric and size_metric in df_agg.columns:
            min_val = df_agg[size_metric].min()
            if min_val <= 0:
                plot_size_col = f"{size_metric}_scaled"
                df_agg[plot_size_col] = df_agg[size_metric] - min_val + np.abs(min_val * 0.1) + 1e-5

        unique_x = np.sort(df_agg[x_col].unique())
        unique_y = np.sort(df_agg[y_col].unique())
        unique_z = np.sort(df_agg[z_col].unique())

        hover_data_dict = {
            x_col: True,
            y_col: True,
            z_col: True,
            color_metric: ":.3f",
            "sim_count": True,
        }
        if size_metric and size_metric in df_agg.columns:
            hover_data_dict[size_metric] = ":.3f"
        if plot_size_col and plot_size_col != size_metric:
            hover_data_dict[plot_size_col] = False
        if freq_col in df_agg.columns and freq_col not in hover_data_dict:
            hover_data_dict[freq_col] = ":.1f"

        title_str = f"{color_metric} vs ({x_col}, {y_col}, {z_col})"
        if freq_band_limit:
            title_str += f" [Band: {freq_band_limit[0]}-{freq_band_limit[1]} Hz]"

        color_scale = "Magma" if "freq" in color_metric.lower() else "Viridis"

        fig = px.scatter_3d(
            df_agg,
            x=x_col,
            y=y_col,
            z=z_col,
            color=color_metric,
            size=plot_size_col if size_metric and size_metric in df_agg.columns else None,
            size_max=40 if size_metric else None,
            color_continuous_scale=color_scale,
            hover_data=hover_data_dict,
            title=title_str,
        )

        fig.update_layout(
            scene=dict(
                aspectmode="cube",
                xaxis=dict(
                    title=dict(text=x_col),
                    tickmode="array",
                    tickvals=unique_x,
                    ticktext=[f"{val:.3g}" for val in unique_x],
                ),
                yaxis=dict(
                    title=dict(text=y_col),
                    tickmode="array",
                    tickvals=unique_y,
                    ticktext=[f"{val:.3g}" for val in unique_y],
                ),
                zaxis=dict(
                    title=dict(text=z_col),
                    tickmode="array",
                    tickvals=unique_z,
                    ticktext=[f"{val:.3g}" for val in unique_z],
                ),
            ),
            margin=dict(l=0, r=0, b=0, t=50),
        )

        band_str = f"_{freq_band_limit[0]}-{freq_band_limit[1]}Hz" if freq_band_limit else ""
        size_str = f"_size-{size_metric}" if size_metric else ""
        filename = f"3d_{color_metric}{size_str}{band_str}_over_{x_col}_{y_col}_{z_col}.html"
        output_path = self.agg_vis_dir / filename

        fig.write_html(str(output_path), include_plotlyjs="cdn")
        logger.info(f"[BatchVisualizer] Saved 3D plot to: {output_path}")

    def plot_all_3d_combinations(
        self,
        color_metric: str,
        size_metric: str | None = None,
        freq_band_limit: tuple[float, float] | None = None,
    ):
        """Finds all actively varied parameters and plots every unique 3-parameter combination."""
        varied_params = self._get_varied_parameters()
        if len(varied_params) < 3:
            logger.warning(
                f"[BatchVisualizer] Fewer than 3 varied parameters found ({len(varied_params)}). "
                "Skipping 3D scatter generation."
            )
            return

        combinations = list(itertools.combinations(varied_params, 3))
        logger.info(f"[BatchVisualizer] Generating {len(combinations)} 3D plots for metric '{color_metric}'...")

        for combo in combinations:
            self.plot_3d_scatter(
                params_tuple=combo,
                color_metric=color_metric,
                size_metric=size_metric,
                freq_band_limit=freq_band_limit,
            )

    def main_visualize(
        self,
        color_metric: str = "peak_freq_hz",
        size_metric: str = "abs_pwr_Total",
        freq_band_limit: tuple[float, float] | None = None,
    ):
        """Master orchestrator generating all aggregated batch figures."""
        logger.info("=== Starting Aggregate Batch Visualizations ===")
        try:
            self.plot_all_3d_combinations(
                color_metric=color_metric,
                size_metric=size_metric,
                freq_band_limit=freq_band_limit,
            )

            # 1. Somatic sLFP PSD Dashboard
            self.generate_unified_psd_dashboard(
                table_name="pwr_spectrum",
                output_filename="unified_psd_dashboard.html",
                title_prefix="Somatic sLFP",
                line_color="black",
            )

            # 2. MC Lateral-Dendrite Synapse-Site sLFP PSD Dashboard
            self.generate_unified_psd_dashboard(
                table_name="pwr_spectrum_mc_syn",
                output_filename="unified_psd_dashboard_mc_syn.html",
                title_prefix="MC Synapse-Site sLFP",
                line_color="darkblue",
            )

            # 3. 3D Transmembrane-Current Extracellular LFP Dashboards (MCL, EPL, ...)
            extracellular_color_map = {
                "MCL": "crimson",
                "EPL": "teal",
            }
            for table_name in self._discover_extracellular_psd_tables():
                # e.g. 'pwr_spectrum_LFP_MCL' -> channel='LFP_MCL', elec='MCL'
                channel_name = table_name[len("pwr_spectrum_"):]
                elec_label = channel_name[len("LFP_"):] if channel_name.startswith("LFP_") else channel_name
                self.generate_unified_psd_dashboard(
                    table_name=table_name,
                    output_filename=f"unified_psd_dashboard_{channel_name}.html",
                    title_prefix=f"Extracellular LFP ({elec_label})",
                    line_color=extracellular_color_map.get(elec_label, "purple"),
                )

            logger.info("=== Aggregate Batch Visualizations Complete ===")
        except Exception as e:
            logger.error(f"[BatchVisualizer] Critical error during batch visualization: {str(e)}")
            raise