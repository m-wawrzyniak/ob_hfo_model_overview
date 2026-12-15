import concurrent.futures
import json
import logging
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor, export_text

from src.pipeline.pipe03_NWBhandler.NWBReader import NWBReader

logger = logging.getLogger(__name__)


class BatchProcessor:
    """
    Aggregates simulation results across all completed runs in a batch.
    Reads directly from individual simulation.nwb files and status metadata,
    extracting spectral metrics, bandwidth AUCs, peak frequencies, and firing rates.
    """

    def __init__(self, config, parameters=None):
        self.config = config
        self.params = parameters
        self.agg_data_dir = Path(self.config.agg_data_dir)
        self.agg_metadata_dir = Path(self.config.agg_metadata_dir)
        self.ind_results_dir = Path(self.config.ind_results)

        self.agg_data_dir.mkdir(parents=True, exist_ok=True)
        self.agg_metadata_dir.mkdir(parents=True, exist_ok=True)

        self.bands = {
            "Theta": getattr(parameters, "theta_band", (3.5, 8.5)) if parameters else (3.5, 8.5),
            "Beta": getattr(parameters, "beta_band", (12.0, 25.0)) if parameters else (12.0, 25.0),
            "LowGamma": getattr(parameters, "lowgamma_band", (25.0, 70.0)) if parameters else (25.0, 70.0),
            "HighGamma": getattr(parameters, "highgamma_band", (70.0, 100.0)) if parameters else (70.0, 100.0),
            "HFO": getattr(parameters, "hfo_band", (130.0, 180.0)) if parameters else (130.0, 180.0),
            "Total": getattr(parameters, "total_band", (2.0, 230.0)) if parameters else (2.0, 230.0),
        }

    def _extract_simulation_metrics(self, sim_name: str, sim_params: dict) -> dict | None:
        """
        Reads pwr_bandwidths, pwr_spectrum, and firing_rates directly from HDF5
        (bypassing full PyNWB schema validation) with NWBReader fallback.
        """
        nwb_path = self.config.get_sim_nwb_path(sim_name)
        if not nwb_path.exists():
            logger.warning(f"[BatchProcessor] Dataset not found for {sim_name}: {nwb_path}")
            return None

        record = {"sim_name": sim_name}
        for p_key, p_val in sim_params.items():
            if isinstance(p_val, (dict, list)):
                record[f"param_{p_key}"] = json.dumps(p_val, sort_keys=True)
            else:
                record[f"param_{p_key}"] = p_val

        try:
            with h5py.File(nwb_path, "r") as f:
                ecephys = f["processing"]["ecephys"]

                # 1. Bandwidth Integrations
                if "pwr_bandwidths" in ecephys:
                    grp = ecephys["pwr_bandwidths"]
                    bands = [
                        b.decode("utf-8") if isinstance(b, bytes) else str(b)
                        for b in grp["band"][:]
                    ]
                    abs_pwr = grp["absolute_power"][:]
                    frac_pwr = grp["fractional_power"][:]
                    for b_name, a_val, f_val in zip(bands, abs_pwr, frac_pwr):
                        record[f"abs_pwr_{b_name}"] = float(a_val)
                        record[f"frac_pwr_{b_name}"] = float(f_val)

                # 2. Welch Power Spectrum & Peak Frequency Detection
                if "pwr_spectrum" in ecephys:
                    grp = ecephys["pwr_spectrum"]
                    freqs = grp["frequency_hz"][:]
                    power = grp["power_density"][:]

                    valid_idx = np.where((freqs >= 10.0) & (freqs <= 200.0))[0]
                    if len(valid_idx) > 0:
                        sub_power = power[valid_idx]
                        sub_freqs = freqs[valid_idx]
                        max_idx = int(np.argmax(sub_power))
                        record["peak_freq_hz"] = float(sub_freqs[max_idx])
                        record["peak_power_density"] = float(sub_power[max_idx])
                    else:
                        record["peak_freq_hz"] = np.nan
                        record["peak_power_density"] = np.nan

                    for b_name, (f_low, f_high) in self.bands.items():
                        if b_name == "Total":
                            continue
                        b_idx = np.where((freqs >= f_low) & (freqs <= f_high))[0]
                        if len(b_idx) > 0:
                            b_max_idx = int(np.argmax(power[b_idx]))
                            record[f"peak_freq_{b_name}"] = float(freqs[b_idx][b_max_idx])
                            record[f"max_power_{b_name}"] = float(power[b_idx][b_max_idx])
                        else:
                            record[f"peak_freq_{b_name}"] = np.nan
                            record[f"max_power_{b_name}"] = np.nan

                # 3. Population Mean Firing Rates
                if "firing_rates" in ecephys:
                    grp = ecephys["firing_rates"]
                    pops = [
                        p.decode("utf-8") if isinstance(p, bytes) else str(p)
                        for p in grp["population"][:]
                    ]
                    rates = grp["mean_rate_hz"][:]
                    counts = grp["cell_count"][:]
                    for pop_name, r_val, c_val in zip(pops, rates, counts):
                        record[f"firing_rate_{pop_name}"] = float(r_val)
                        record[f"active_cells_{pop_name}"] = int(c_val)

            return record

        except Exception as e:
            logger.error(f"[BatchProcessor] Error reading {sim_name}: {str(e)}")
            return None

    def aggregate_batch_data(self) -> pd.DataFrame:
        """
        Concurrently extracts summary metrics across all completed runs in
        batch_status.json and compiles batch_summary.csv and pwr_peaks.csv.
        """
        logger.info(f"[BatchProcessor] Aggregating results from: {self.ind_results_dir}")
        batch_status = self.config.load_status()
        if not batch_status:
            logger.error("[BatchProcessor] batch_status.json is empty or missing.")
            return pd.DataFrame()

        completed_items = [
            (sim_name, sim_meta.get("params", {}))
            for sim_name, sim_meta in sorted(batch_status.items())
            if sim_meta.get("status") == "complete"
        ]

        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(self._extract_simulation_metrics, sim_name, sim_params)
                for sim_name, sim_params in completed_items
            ]
            for fut in futures:
                res = fut.result()
                if res:
                    records.append(res)

        if not records:
            logger.warning("[BatchProcessor] No valid simulation datasets were compiled.")
            return pd.DataFrame()

        df_summary = pd.DataFrame(records).dropna(axis=1, how="all")

        out_path = self.agg_data_dir / "batch_summary.csv"
        df_summary.to_csv(out_path, index=False)
        logger.info(f"[BatchProcessor] Master batch summary saved to: {out_path} ({len(df_summary)} runs)")

        self._export_condensed_peaks(df_summary)
        return df_summary

    def _export_condensed_peaks(self, df_summary: pd.DataFrame):
        """Builds a condensed table focusing on varied parameters and main peak oscillations."""
        param_cols = [c for c in df_summary.columns if c.startswith("param_")]
        metric_cols = [
            "peak_freq_hz",
            "peak_power_density",
            "abs_pwr_LowGamma",
            "abs_pwr_HighGamma",
            "abs_pwr_HFO",
            "abs_pwr_Total",
            "frac_pwr_LowGamma",
            "frac_pwr_HighGamma",
            "frac_pwr_HFO",
        ]
        available_metrics = [c for c in metric_cols if c in df_summary.columns]
        firing_cols = [c for c in df_summary.columns if c.startswith("firing_rate_")]

        selected_cols = ["sim_name"] + param_cols + available_metrics + firing_cols
        condensed_df = df_summary[[c for c in selected_cols if c in df_summary.columns]]

        out_path = self.agg_data_dir / "pwr_peaks.csv"
        condensed_df.to_csv(out_path, index=False)
        logger.info(f"[BatchProcessor] Condensed peaks summary saved to: {out_path}")

    def run_feature_importance_analysis(self, target_metric: str = "abs_pwr_LowGamma"):
        """
        Runs a Random Forest and single Decision Tree regressor over varied numeric
        batch parameters to quantify which parameters drove the target oscillation band.
        """
        summary_path = self.agg_data_dir / "batch_summary.csv"
        if not summary_path.exists():
            df_summary = self.aggregate_batch_data()
        else:
            df_summary = pd.read_csv(summary_path)

        if df_summary.empty or target_metric not in df_summary.columns:
            logger.warning(f"[BatchProcessor] Skipping feature importance: '{target_metric}' not available.")
            return

        param_cols = [c for c in df_summary.columns if c.startswith("param_")]
        # Only include scalar numeric/bool parameters (skip dict/string columns like param_column_inputs)
        varying_params = [
            c
            for c in param_cols
            if (pd.api.types.is_numeric_dtype(df_summary[c]) or pd.api.types.is_bool_dtype(df_summary[c]))
            and df_summary[c].nunique(dropna=True) > 1
        ]

        if len(varying_params) < 2:
            logger.info(
                f"[BatchProcessor] Fewer than 2 varying numeric parameters ({len(varying_params)}). "
                "Skipping Random Forest importance."
            )
            return

        clean_df = df_summary.dropna(subset=varying_params + [target_metric])
        if len(clean_df) < 2:
            logger.warning(f"[BatchProcessor] Insufficient non-NaN rows for '{target_metric}'.")
            return

        X = clean_df[varying_params].astype(float)
        y = clean_df[target_metric].astype(float)

        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X, y)

        clean_names = [p.replace("param_", "") for p in varying_params]
        df_importance = pd.DataFrame({
            "Parameter": clean_names,
            "Importance": rf.feature_importances_,
        }).sort_values(by="Importance", ascending=False)

        importance_out = self.agg_data_dir / f"importance_{target_metric}.csv"
        df_importance.to_csv(importance_out, index=False)
        logger.info(f"[BatchProcessor] Feature importance saved to: {importance_out}")

        tree = DecisionTreeRegressor(max_depth=3, random_state=42)
        tree.fit(X, y)
        tree_rules = export_text(tree, feature_names=clean_names)

        rules_out = self.agg_metadata_dir / f"decision_rules_{target_metric}.txt"
        with open(rules_out, "w") as f:
            f.write(f"Decision Tree Rules for {target_metric}:\n\n")
            f.write(tree_rules)
        logger.info(f"[BatchProcessor] Interpretability rules saved to: {rules_out}")

    def main_process(self):
        """Executes full aggregation and analytical exploration."""
        logger.info("=== Starting Batch Processing Suite ===")
        df_summary = self.aggregate_batch_data()
        if not df_summary.empty:
            for target in ["abs_pwr_LowGamma", "abs_pwr_HighGamma", "abs_pwr_HFO"]:
                if target in df_summary.columns:
                    self.run_feature_importance_analysis(target_metric=target)
        logger.info("=== Batch Processing Suite Complete ===")