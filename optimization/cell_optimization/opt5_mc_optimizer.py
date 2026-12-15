import logging
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import bluepyopt as bpop
import numpy as np
import pandas as pd

import optimization_config as c
from opt0_setup_helpers import setup_neuron_environment
from opt3_mc_emp_measurement import measure_mc_empirical_properties
from opt4_mc_evaluator import MitralEvaluator, init_eval_pool
from target_values import MC_target_val

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def worker_initializer(counter, total_evals, nrn_path, envi_name):
    """Initializes worker memory and ensures compiled NEURON mechanisms are loaded."""
    # 1. Initialize global evaluation tracking in opt4_mc_evaluator
    init_eval_pool(counter, total_evals)

    # 2. Ensure NEURON mechanisms & tables are accessible in child process
    try:
        setup_neuron_environment(
            neuron_files_dir=Path(nrn_path), envi_name=envi_name
        )
    except Exception as e:
        logger.warning(f"Worker NEURON setup notification: {e}")


if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # 1. PATHS & DIRECTORY STRUCTURE
    # -------------------------------------------------------------------------
    result_dir = os.path.join(c.OPT_RES_PATH, c.OPT_RES_NAME)
    os.makedirs(result_dir, exist_ok=True)

    checkpoint_file = os.path.join(result_dir, "mc_optimization_checkpoint.pkl")
    tracker_file = os.path.join(result_dir, "mc_optimization_history.csv")
    best_params_path = os.path.join(result_dir, "best_mc_params.py")
    best_metrics_path = os.path.join(result_dir, "best_mc_metrics.csv")

    TOTAL_EVALS = (c.MAX_GENERATIONS + 1) * c.OFFSPRING_SIZE

    # Main process environment setup
    setup_neuron_environment(
        neuron_files_dir=Path(c.NRN_ENVI_PATH), envi_name=c.NRN_ENVI_NAME
    )

    # -------------------------------------------------------------------------
    # 2. CHECKPOINT & PROGRESS SYNCHRONIZATION
    # -------------------------------------------------------------------------
    start_evals = 0
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "rb") as f:
                cp_data = pickle.load(f)
            last_gen = cp_data.get("generation", 0)
            start_evals = (last_gen + 1) * c.OFFSPRING_SIZE
            pct = (start_evals / TOTAL_EVALS) * 100
            logger.info(
                f"--> CHECKPOINT DETECTED: Resuming from Generation "
                f"{last_gen}/{c.MAX_GENERATIONS} ({start_evals}/{TOTAL_EVALS} evals "
                f"~ {pct:.1f}%)."
            )
        except Exception as e:
            logger.warning(
                f"Failed to read checkpoint ({e}). Removing corrupted history and "
                f"starting fresh."
            )
            if os.path.exists(tracker_file):
                os.remove(tracker_file)
    else:
        logger.info(
            f"--> NO CHECKPOINT FOUND at {checkpoint_file}. Starting fresh run."
        )
        if os.path.exists(tracker_file):
            os.remove(tracker_file)

    # -------------------------------------------------------------------------
    # 3. EVALUATOR & TRACKER INITIALIZATION
    # -------------------------------------------------------------------------
    eval_counter = multiprocessing.Value("i", start_evals)
    evaluator = MitralEvaluator(
        targets=MC_target_val,
        tracker_path=tracker_file,
    )

    # Initialize history tracker CSV if starting fresh
    if not os.path.exists(tracker_file):
        param_names = [p.name for p in evaluator.params]
        feat_names = [f"feat_{t[0]}" for t in evaluator.active_targets]
        zscore_names = [f"zscore_{t[0]}" for t in evaluator.active_targets]
        header = (
            ["Eval_ID"]
            + param_names
            + feat_names
            + zscore_names
            + ["Total_Fitness"]
        )
        with open(tracker_file, "w") as f:
            f.write(",".join(header) + "\n")

    # -------------------------------------------------------------------------
    # 4. MULTIPROCESSING POOL & OPTIMIZER CONFIGURATION
    # -------------------------------------------------------------------------
    num_processes = c.MC_NUM_PROCESSES
    pool = multiprocessing.Pool(
        processes=num_processes,
        initializer=init_eval_pool,
        initargs=(eval_counter, TOTAL_EVALS),
    )

    optimisation = bpop.optimisations.DEAPOptimisation(
        evaluator=evaluator,
        offspring_size=c.OFFSPRING_SIZE,
        map_function=pool.map,
        seed=c.OPT_SEED,
    )

    logger.info(
        f"Launching MC Optimization (Max Gen: {c.MAX_GENERATIONS}, Offspring: "
        f"{c.OFFSPRING_SIZE}, Cores: {num_processes})..."
    )

    try:
        final_pop, hall_of_fame, logs, hist = optimisation.run(
            max_ngen=c.MAX_GENERATIONS,
            cp_filename=checkpoint_file,
            cp_frequency=1,
            continue_cp=os.path.exists(checkpoint_file),
        )
    finally:
        pool.close()
        pool.join()

    # -------------------------------------------------------------------------
    # 5. FINAL REPORT & EXPORTS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("              MC OPTIMIZATION COMPLETE              ")
    print("=" * 60)

    best_ind = hall_of_fame[0]
    best_params = dict(zip([p.name for p in evaluator.params], best_ind))

    # [Export 1] Python executable dictionary
    print(f"\n[1] Saving Best Parameter Dictionary: {best_params_path}")
    with open(best_params_path, "w") as f:
        f.write("# Automatically generated best Mitral Cell parameter set\n")
        f.write("best_mc_params = {\n")
        for k, v in best_params.items():
            if abs(v) < 1e-2 and v != 0:
                f.write(f"    '{k}': {v:.6e},\n")
            else:
                f.write(f"    '{k}': {v:.6f},\n")
        f.write("}\n")
    print("    -> Parameter dictionary written successfully.")

    # [Export 2] Filtered metrics evaluation CSV
    print(f"\n[2] Re-evaluating Best Parameters & Saving CSV: {best_metrics_path}")
    best_metrics_raw = measure_mc_empirical_properties(
        best_params, v_rest=c.MC_TARGET_VREST, visualize=False
    )

    filtered_rows = []
    for key, (mean, std, unit, f_class) in MC_target_val.items():
        sim_val = best_metrics_raw.get(key, np.nan)
        z_score = abs(sim_val - mean) / std if not np.isnan(sim_val) else np.nan
        filtered_rows.append({
            "Feature": key,
            "Simulated_Value": round(sim_val, 4) if not np.isnan(sim_val) else np.nan,
            "Target_Mean": mean,
            "Target_Std": std,
            "Unit": unit,
            "Class": f_class,
            "Z_Score": round(z_score, 4) if not np.isnan(z_score) else np.nan,
        })

    metrics_df = pd.DataFrame(filtered_rows)
    metrics_df.to_csv(best_metrics_path, index=False)
    print("    -> Metrics summary exported successfully.")

    # [Summary Printout]
    print("\n[3] Console Summary (Active Fitness Scores):")
    best_fitness = evaluator.evaluate_with_lists(best_ind)
    for obj, fit in zip(evaluator.objectives, best_fitness):
        print(f"    {obj.name:<22}: {fit:.4f}")
    print("=" * 60 + "\n")