from src.executables.Runner import Runner
from src.pipeline.pipe00_parameters.custom_parameter_sets import parameter_sets as prm

if __name__ == "__main__":
    column_inputs = {
        0: {"amp_scale": 1.0, "phase": 0.0},
        1: {"amp_scale": 0.8, "phase": 0.0},
        2: {"amp_scale": 0.9, "phase": 0.0},
        3: {"amp_scale": 0.6, "phase": 0.0},
        4: {"amp_scale": 1.2, "phase": 0.0},
        5: {"amp_scale": 1.0, "phase": 0.0},
        6: {"amp_scale": 1.1, "phase": 0.0},
    }

    runner = Runner(
        sim_name="mltcol_high_mcinput",
        envi_name="OB_envi",
        custom_params=prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.corrected_gc_input,
        column_inputs=column_inputs
    )
    runner.main_run(run_simulation=True,
                    run_processing=True,
                    run_visualization=True,
                    run_reporting=False,
                    force_overwrite=True)