import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import optimization_config as c
from opt0_setup_helpers import setup_neuron_environment


# =============================================================================
# 1. DIVERSE MODEL MINING (K-MEANS CLUSTERING)
# =============================================================================
def extract_diverse_models(
    csv_path: str,
    output_py_path: str,
    cell_type: str = "GC",
    num_clusters: int = 5,
    top_n_pool: int = 150,
):
    """Mines the optimization history to find structurally distinct parameter sets

    that achieve high fitness across diverse regions of parameter space.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find optimization history: {csv_path}")

    tag = cell_type.lower()
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["Total_Fitness"])
    df = df.sort_values(by="Total_Fitness", ascending=True).reset_index(drop=True)

    actual_pool_size = min(top_n_pool, len(df))
    top_pool = df.head(actual_pool_size).copy()

    # Dynamic column slicing: columns between Eval_ID and first feature
    feat_start_idx = [i for i, col in enumerate(df.columns) if col.startswith("feat_")][0]
    param_cols = df.columns[1:feat_start_idx].tolist()

    # Standardize parameters so scale differences (e.g. RM=30000 vs ICan=0.001) don't skew distances
    scaler = StandardScaler()
    scaled_params = scaler.fit_transform(top_pool[param_cols])

    actual_clusters = min(num_clusters, len(top_pool))
    kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init="auto")
    top_pool["Cluster"] = kmeans.fit_predict(scaled_params)

    # Extract champion from each cluster
    champions = top_pool.loc[top_pool.groupby("Cluster")["Total_Fitness"].idxmin()]
    champions = champions.sort_values("Total_Fitness", ascending=True)

    print("\n" + "=" * 65)
    print(f" DIVERSE {cell_type.upper()} PARAMETER SETS EXTRACTED ({actual_clusters} CLUSTERS)")
    print("=" * 65)

    py_lines = [
        f"# Automatically generated diverse {cell_type.upper()} parameter sets\n",
        f"# Source CSV: {os.path.basename(csv_path)}\n",
        f"# Clusters: {actual_clusters}\n\n",
    ]

    var_names = []
    for i, (_, row) in enumerate(champions.iterrows(), 1):
        var_name = f"{tag}_params_{i}"
        var_names.append(var_name)

        header_comment = f"# Variant {i} | Eval_ID: {int(row['Eval_ID'])} | Fitness: {row['Total_Fitness']:.4f}"
        print(f"\n{header_comment}\n{var_name} = {{")

        py_lines.append(f"{header_comment}\n{var_name} = {{\n")
        for param in param_cols:
            val = row[param]
            fmt_str = f"    '{param}': {val:.6e}," if (abs(val) < 1e-2 and val != 0) else f"    '{param}': {val:.6f},"
            print(fmt_str)
            py_lines.append(f"{fmt_str}\n")

        print("}")
        py_lines.append("}\n\n")

    # Grouped dictionary
    py_lines.append(f"# Grouped dictionary of extracted sets\n")
    py_lines.append(f"best_{tag}_sets = {{\n")
    for i, name in enumerate(var_names, 1):
        py_lines.append(f"    'variant_{i}': {name},\n")
    py_lines.append("}\n")

    os.makedirs(os.path.dirname(output_py_path), exist_ok=True)
    with open(output_py_path, "w") as f:
        f.writelines(py_lines)

    print(f"\n[Done] Diverse parameter sets saved to: {output_py_path}\n")


# =============================================================================
# 2. DYNAMIC MODULE LOADER
# =============================================================================
def load_parameter_sets(file_path: Path | str, cell_type: str = "GC") -> dict:
    """Dynamically loads parameter dictionaries from a generated Python file."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Parameter file not found: {path}")

    tag = cell_type.lower()
    spec = importlib.util.spec_from_file_location(f"best_{tag}_sets_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Look for grouped dictionary
    group_attr = f"best_{tag}_sets"
    if hasattr(mod, group_attr):
        return getattr(mod, group_attr)

    # 2. Collect individually named dictionaries
    sets = {}
    for attr in dir(mod):
        if attr.startswith(f"{tag}_params_") or attr == f"best_{tag}_params":
            val = getattr(mod, attr)
            if isinstance(val, dict):
                sets[attr] = val

    if not sets:
        raise AttributeError(f"No valid {cell_type} parameter dictionaries found inside {path}")

    return sets


def format_num(val: float) -> str:
    """Formats numeric values cleanly."""
    if np.isnan(val):
        return "NaN"
    if abs(val) < 1e-2 and val != 0:
        return f"{val:.3e}"
    return f"{val:.3f}"


# =============================================================================
# 3. UNIVERSAL POST-OPTIMIZATION EVALUATOR
# =============================================================================
def evaluate_all_variants(
    param_file_path: Path | str,
    output_dir: Path | str,
    cell_type: str = "GC",
    nrn_files_dir: Path | str = "/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/src/nrn",
    envi_name: str = "validation_env",
    v_rest: float = None,
    nominal_baseline: dict = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Iterates through extracted variants, executes characterization,

    and saves comparison tables and Plotly dashboards.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = cell_type.lower()

    # Dynamic target and measurement bindings
    if cell_type.upper() == "GC":
        from opt7_gc_emp_measurement import measure_gc_empirical_properties as measure_func
        from target_values import GC_target_val as target_val
        default_vrest = getattr(c, "GC_TARGET_VREST", -71.2)
    else:
        from opt3_mc_emp_measurement import measure_mc_empirical_properties as measure_func
        from target_values import MC_target_val as target_val
        default_vrest = getattr(c, "MC_TARGET_VREST", -58.44)

    v_rest = v_rest if v_rest is not None else default_vrest

    setup_neuron_environment(neuron_files_dir=Path(nrn_files_dir), envi_name=envi_name)

    param_sets = load_parameter_sets(param_file_path, cell_type=cell_type)
    print("\n" + "=" * 70)
    print(f" EVALUATING {len(param_sets)} {cell_type.upper()} CANDIDATE PARAMETER SETS ")
    print("=" * 70)

    all_metrics = {}
    for name, params in param_sets.items():
        html_save_path = out_dir / f"{tag}_{name}_interactive.html"
        print(f"\n>>> Running Characterization for: {name}")

        results = measure_func(
            param_dict=params,
            v_rest=v_rest,
            visualize=True,
            save_html=str(html_save_path),
        )
        all_metrics[name] = results

    # -------------------------------------------------------------------------
    # PARAMETER COMPARISON TABLE (% DIFFERENCE VS BASELINE)
    # -------------------------------------------------------------------------
    all_param_keys = []
    for params in param_sets.values():
        for k in params.keys():
            if k not in all_param_keys:
                all_param_keys.append(k)

    param_rows_detailed = []
    param_rows_display = []

    for param in all_param_keys:
        base_val = nominal_baseline.get(param, np.nan)
        base_formatted = format_num(base_val) if not np.isnan(base_val) else "N/A"

        detailed_row = {"Parameter": param, "Baseline_Nominal": base_val}
        display_row = {"Parameter": param, "Baseline": base_formatted}

        for name, params in param_sets.items():
            val = params.get(param, np.nan)
            detailed_row[f"{name}_Value"] = val

            if not np.isnan(base_val) and not np.isnan(val) and base_val != 0:
                pct_diff = ((val - base_val) / abs(base_val)) * 100.0
                detailed_row[f"{name}_Diff_%"] = round(pct_diff, 2)
                display_row[name] = f"{format_num(val)} ({pct_diff:+.1f}%)"
            else:
                detailed_row[f"{name}_Diff_%"] = np.nan
                display_row[name] = format_num(val)

        param_rows_detailed.append(detailed_row)
        param_rows_display.append(display_row)

    params_df_detailed = pd.DataFrame(param_rows_detailed)
    params_df_display = pd.DataFrame(param_rows_display)
    params_csv_path = out_dir / "all_variants_parameters_comparison.csv"
    params_df_detailed.to_csv(params_csv_path, index=False)
    print(f"\n[Export] Parameter comparison exported to: {params_csv_path}")

    # -------------------------------------------------------------------------
    # METRICS COMPARISON TABLE (VS BIOLOGICAL TARGETS)
    # -------------------------------------------------------------------------
    metric_rows = []
    for feat, (mean, std, unit, f_class) in target_val.items():
        row = {
            "Feature": feat,
            "Target (Mean ± SD)": f"{mean:.2f} ± {std:.2f} {unit}",
            "Class": f_class,
        }
        for name, res in all_metrics.items():
            # Robust key alias check for delay
            if feat == "del_theobase" and "del_theobase" not in res:
                val = res.get("del_rheobase", np.nan)
            elif feat == "del_rheobase" and "del_rheobase" not in res:
                val = res.get("del_theobase", np.nan)
            else:
                val = res.get(feat, np.nan)

            if not np.isnan(val):
                row[name] = round(val, 2)
                sd_diff = abs(val - mean) / std if std != 0 else np.nan
                row[f"{name}_SD_Diff"] = round(sd_diff, 2)
            else:
                row[name] = np.nan
                row[f"{name}_SD_Diff"] = np.nan

        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv_path = out_dir / "all_variants_metrics_comparison.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"[Export] Metrics comparison exported to: {metrics_csv_path}")

    # -------------------------------------------------------------------------
    # CONSOLE SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f" {cell_type.upper()} PARAMETERS: VARIANTS VS NOMINAL BASELINE (% DIFFERENCE)")
    print("=" * 70)
    print(params_df_display.to_string(index=False))

    print("\n" + "=" * 70)
    print(f" {cell_type.upper()} BIOPHYSICAL METRICS: VARIANTS VS TARGET VALUES")
    print("=" * 70)
    print(metrics_df.to_string(index=False))
    print("=" * 70 + "\n")

    return metrics_df, params_df_detailed
