from src.executables.BatchRunner import BatchRunner
from src.pipeline.pipe00_parameters.custom_parameter_sets import parameter_lists

if __name__ == "__main__":
    # --- LIST BATCH MODE ---
    batch = BatchRunner(
        batch_name="batch_1512_01",
        nominal_params={},
        param_list=parameter_lists.BATCH_1512_01,
        envi_name="OB_envi",
    )

    # --- GRID BATCH MODE (still works identically) ---
    # batch = BatchRunner(
    #     batch_name="initial_batch_07",
    #     nominal_params=parameter_sets.gc_repair,
    #     param_bounds=parameter_grids.INITIAL_BATCH_05,
    #     envi_name="OB_envi",
    # )

    batch.main_run(
        run_simulation=True,
        run_individual_vis=False,
        run_batch_vis=False,
        run_individual_rep=False,
        run_batch_rep=False,
        force_overwrite=False,
        max_workers=6,
        recompile=False,
        color_metric="peak_freq_hz",
        size_metric="abs_pwr_Total",
        freq_band_limit=None,
    )