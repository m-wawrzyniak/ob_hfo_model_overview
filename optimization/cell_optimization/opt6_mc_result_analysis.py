import os

from opt11_result_analysis import extract_diverse_models, evaluate_all_variants
import optimization_config as c

if __name__ == '__main__':
    mc_baseline_params = {
        "RM": 35e3,
        "Ra": 70.0,
        "cm": 2.01,
        "EL": -60.0,
        "soma_nafast": 50e-3,
        "soma_kfasttab": 30e-3,
        "soma_kamt": 10e-3,
        "soma_IKs": 42e-3,
        "soma_INaP": 0.2e-3,
        "soma_ICa": 0.4e-3,
        "soma_Ikca": 5e-3,
    }
    TARGET_CELL = "MC"

    res_name = getattr(c, "MC_OPT_RES_NAME", getattr(c, "OPT_RES_NAME", "mc_opt_results"))
    history_name = "mc_optimization_history.csv"
    sets_filename = "best_mc_sets.py"
    n_clusters = getattr(c, "MC_N_CLUSTERS", 5)
    top_pool = getattr(c, "MC_TOP_N_POOL", 150)

    results_path = os.path.join(c.MC_OPT_RES_PATH, c.MC_OPT_RES_NAME)
    csv_file = os.path.join(results_path, 'mc_optimization_history.csv')
    sets_file = os.path.join(results_path, 'best_mc_sets.py')

    extract_diverse_models(
        csv_path=csv_file,
        output_py_path=sets_file,
        cell_type=TARGET_CELL,
        num_clusters=c.MC_N_CLUSTERS,
        top_n_pool=c.MC_TOP_N_POOL,
    )

    evaluate_all_variants(
        param_file_path=sets_file,
        output_dir=os.path.join(results_path, "variant_evaluations"),
        cell_type=TARGET_CELL,
        nrn_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        v_rest=c.MC_TARGET_VREST,
        nominal_baseline=mc_baseline_params,
    )