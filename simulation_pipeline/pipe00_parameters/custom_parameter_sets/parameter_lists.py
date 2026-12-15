import src.pipeline.pipe00_parameters.custom_parameter_sets.parameter_sets as prm

TEMPLATE_LIST = [
    {
        "name": "01_baseline",
        "params": {},
    },
    {
        "name": "02_test",
        "nominal_params": prm.nominal,
        "params": {
            "STIM_INTENSITY": 0.8,
        },
        "column_inputs": {
            0: {"amp_scale": 1.2, "phase": 0.0},
            1: {"amp_scale": 0.8, "phase": 0},
            2: {"amp_scale": 0.8, "phase": 0},
            3: {"amp_scale": 0.0},
            4: {"amp_scale": 0.0},
            5: {"amp_scale": 0.0},
            6: {"amp_scale": 0.0},
        },
    },
]

BATCH_1412 = [
    {
        "name": "01_baseline",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.uniform_column_input,
    },
    {
        "name": "02_noinput",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.no_column_input,
    },
    {
        "name": "03_amp_latinh",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_latinh_column_input,
    },
    {
        "name": "04_amp_phase_latinh",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_phase_latinh_column_input,
    },
    {
        "name": "05_amp_noise",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_noise_column_input,
    },
    {
        "name": "06_amp_phase_noise",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "07_amp_phase_noise_nonmda",
        "params": prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.nonmda_conn | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "08_amp_grad",
        "params": prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_grad_column_input,
    },
    {
        "name": "09_amp_phase_grad",
        "params": prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_phase_grad_column_input,
    },
    {
        "name": "10_amp_odor",
        "params": prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_odor_column_input,
    },
    {
        "name": "11_amp_phase_odor",
        "params": prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition,
        "column_inputs": prm.amp_phase_odor_column_input,
    },

]

BATCH_1512_01 = [
    {
        "name": "01_lowmc_uncurgc",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.low_mc_input_variant | prm.corrected_gc_input | prm.gc_optimized_uncurated,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "02_medmc_uncurgc",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.medium_mc_input_variant | prm.corrected_gc_input | prm.gc_optimized_uncurated,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "03_highmc_uncurgc",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.high_mc_input_variant | prm.corrected_gc_input | prm.gc_optimized_uncurated,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "04_lowmc_curgc",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.low_mc_input_variant | prm.corrected_gc_input | prm.gc_optimized_curated,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "05_medmc_curgc",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.medium_mc_input_variant | prm.corrected_gc_input | prm.gc_optimized_curated,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "06_highmc_curgc",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.high_mc_input_variant | prm.corrected_gc_input | prm.gc_optimized_curated,
        "column_inputs": prm.amp_phase_noise_column_input,
    },

]

BATCH_1512_02 = [
    {
        "name": "01_baseline",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.uniform_column_input,
    },
    {
        "name": "02_noinput",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.no_column_input,
    },
    {
        "name": "03_amp_latinh",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_latinh_column_input,
    },
    {
        "name": "04_amp_phase_latinh",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_phase_latinh_column_input,
    },
    {
        "name": "05_amp_noise",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_noise_column_input,
    },
    {
        "name": "06_amp_phase_noise",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "07_amp_phase_noise_nonmda",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_phase_noise_column_input,
    },
    {
        "name": "08_amp_grad",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_grad_column_input,
    },
    {
        "name": "09_amp_phase_grad",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_phase_grad_column_input,
    },
    {
        "name": "10_amp_odor",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_odor_column_input,
    },
    {
        "name": "11_amp_phase_odor",
        "params":
            prm.nominal | prm.low_grid_resolution | prm.high_mc_input_variant | prm.neuronexus88_probe | prm.basic_lfp_decomposition |
            prm.corrected_gc_input,
        "column_inputs": prm.amp_phase_odor_column_input,
    },

]