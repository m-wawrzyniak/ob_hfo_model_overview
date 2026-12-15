import os

from opt11_result_analysis import extract_diverse_models, evaluate_all_variants
import optimization_config as c

if __name__ == "__main__":
    gc_baseline_params = {
        "RM": 30e3,
        "Ra": 80.0,
        "cm": 2.0,
        "EL": -60.0,
        "soma_nax": 50e-3,
        "soma_kdrmt": 20e-3,
        "soma_kamt": 20e-3,
        "soma_kM": 0.5e-3,
        "dend_Icat": 0.1e-3,
        "dend_Icapn": 0.2e-3,
        "dend_Ican": 1.0e-3,
        "dend_Ikca": 0.5e-3,
    }
    TARGET_CELL = "GC"

    res_name = getattr(c, "GC_OPT_RES_NAME", "gc_opt_results")
    history_name = "gc_optimization_history.csv"
    sets_filename = "best_gc_sets.py"
    n_clusters = getattr(c, "GC_N_CLUSTERS", 5)
    top_pool = getattr(c, "GC_TOP_N_POOL", 150)

    results_path = os.path.join(c.GC_OPT_RES_PATH, res_name)
    csv_file = os.path.join(results_path, history_name)
    sets_file = os.path.join(results_path, sets_filename)

    # 1. Cluster and extract champions
    extract_diverse_models(
        csv_path=csv_file,
        output_py_path=sets_file,
        num_clusters=n_clusters,
        cell_type=TARGET_CELL,
        top_n_pool=top_pool,
    )

    # 2. Run post-mining empirical validation and visualization
    evaluate_all_variants(
        param_file_path=sets_file,
        output_dir=os.path.join(results_path, "variant_evaluations"),
        cell_type=TARGET_CELL,
        nrn_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        v_rest=c.GC_TARGET_VREST,
        nominal_baseline=gc_baseline_params
    )