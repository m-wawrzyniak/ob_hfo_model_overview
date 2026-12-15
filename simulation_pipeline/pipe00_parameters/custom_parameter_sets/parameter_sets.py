import numpy as np

nominal = {
    "MC_GC_I_DEND_PROB":0.213,
    "STIM_MC_ONSET": 250,
    "SIM_TIME": 10,#3000,
    "W_GABAA_GC_MC": 1.0,
    "W_AMPA_MC_GC": 0.65,
    "W_NMDA_MC_GC": 0.3,
}

# Parameters relating to topology
medium_grid_resolution = {
    "LEN": 750.0,            # Total square sheet side length (encloses 7-hex cluster)
    "COLUMN_DIAM": 250.0,    # Glomerular hexagon flat-to-flat diameter
    "N_COLUMN_RINGS": 1,     # 1 center column (ID 0) + 6 surrounding columns (IDs 1..6)
    "DMC": 75.0,             # 11 x 11 = 121 MCs (~17 MCs per hexagonal column)
    "DGG_I": 37.5,           # 21 x 21 = 441 GC_Is (3.64 : 1 GC/MC ratio)
    "DGG_II": 37.5,          # Kept matched (inactive when ENABLE_GC_II = False)
    "DGG_III": 37.5,         # Kept matched (inactive when ENABLE_GC_III = False)
    "DTC": 75.0,             # Kept matched (inactive when ENABLE_TC = False)
    "DPV": 75.0,             # Kept matched (inactive when ENABLE_PV = False)
    "MC_GC_DIST": 500.0,     # MC lateral dendrite radial projection length
    "MC_GC_Z_DIST": 100.0,   # Vertical separation between MCL (z=0) and GCL (z=-100)
}

low_grid_resolution = {
    "LEN": 750.0,            # Total square sheet side length (encloses 7-hex cluster)
    "COLUMN_DIAM": 250.0,    # Glomerular hexagon flat-to-flat diameter
    "N_COLUMN_RINGS": 1,     # 1 center column (ID 0) + 6 surrounding columns (IDs 1..6)
    "DMC": 100.0,            # 8 x 8 = 64 MCs (~9 MCs per hexagonal column)
    "DGG_I": 50.0,           # 16 x 16 = 256 GC_Is (exact 4.0 : 1 GC/MC ratio)
    "DGG_II": 50.0,          # Kept matched (inactive when ENABLE_GC_II = False)
    "DGG_III": 50.0,         # Kept matched (inactive when ENABLE_GC_III = False)
    "DTC": 100.0,            # Kept matched (inactive when ENABLE_TC = False)
    "DPV": 100.0,            # Kept matched (inactive when ENABLE_PV = False)
    "MC_GC_DIST": 500.0,     # MC lateral dendrite radial projection length
    "MC_GC_Z_DIST": 100.0,   # Vertical separation between MCL (z=0) and GCL (z=-100)
}

# Parameters relating to external inputs
high_mc_input_variant = {
    # Resting: 8.0Hz; Min. transient: 30.8Hz, Max.transient: 50.9Hz
    "STIM_MIN_MC_L": 0.0,  # nA
    "STIM_MIN_MC_U": 0.0,  # nA
    "STIM_AMP_MC_L": 190e-3,  # nA
    "STIM_AMP_MC_U": 490e-3,  # nA
    "WSTIM_MC": 1.0,  # unitless
    "Wb_MC": 0.8e-3,  # uS
    "STIM_FREQ": 3.0  # Hz
}

medium_mc_input_variant = {
    # Resting: 4.0Hz; Min. transient: 20.9Hz, Max.transient: 33.7Hz
    "STIM_MIN_MC_L": 0.0,  # nA
    "STIM_MIN_MC_U": 0.0,  # nA
    "STIM_AMP_MC_L": 100e-3,  # nA
    "STIM_AMP_MC_U": 250e-3,  # nA
    "WSTIM_MC": 1.0,  # unitless
    "Wb_MC": 0.4e-3,  # uS
    "STIM_FREQ": 3.0  # Hz
}

low_mc_input_variant = {
    # Resting: 1.0Hz; Min. transient: 10.0Hz; Max. transient: 15.2Hz
    "STIM_MIN_MC_L": 0,  # nA
    "STIM_MIN_MC_U": 0,  # nA
    "STIM_AMP_MC_L": 45e-3,  # nA
    "STIM_AMP_MC_U": 90e-3,  # nA
    "WSTIM_MC": 1.0,  # unitless
    "Wb_MC": 0.1e-3,  # uS
    "STIM_FREQ": 3.0  # Hz
}

corrected_gc_input = {
    "Wb_GC": 2.5e-4,
    "bckgnd_tau_gc": 5.0,
    "bckgnd_isi_gc": 60.0
}

# Parameters relating to GC cell

gc_optimized_uncurated = {
    "GC_PARAMS": {
        # --- Passive Cable Properties ---
        "RM": 49136.269050,
        "Ra": 54.740480,
        "cm": 4.799970,
        "EL": -60.0,
        "shaft_Ra": 800.0,

        # --- Morphology & Discretization ---
        "soma_L": 8.0,
        "soma_diam": 8.0,
        "dend_L": 220.0,
        "dend_diam": 1.0,
        "dend_nseg": 3,
        "basal_dend_L": 50.0,
        "basal_dend_diam": 1.0,

        # --- Somatic Peak Conductances (S/cm^2) ---
        "soma_nax": 0.033840,
        "soma_kdrmt": 0.033470,
        "soma_kamt": 0.024960,
        "soma_kM": 9.600000e-04,

        # --- Dendritic Scaling Ratios ---
        "dend_nax_scale": 0.40,
        "dend_kdrmt_scale": 0.25,
        "dend_kamt_scale": 3.0,

        # --- Adjusted Dendritic & Gemmule Ca2+ / KCa Conductances (S/cm^2) ---
        "dend_Icat": 1.500000e-04,
        "dend_Icapn": 2.000000e-04,
        "dend_Ican": 8.000000e-04,
        "dend_Ikca": 1.200000e-03,

        # --- Channel Kinetics & Calcium Buffering ---
        "sh_nax": 5.0,
        "sha_kamt": 0.0,
        "shi_kamt": -20.0,
        "k_tauH_kamt": 2.5,
        "sh_tauH_kamt": 0.0,
        "tau_cad2": 120.0,
        "shell_depth": 0.2,

        # --- Ionic Reversal Potentials (mV) ---
        "ENA": 45.0,
        "EK": -80.0,
        "ECA": 100.0,
    }
}

gc_optimized_curated = {
    "GC_PARAMS": {
        # --- Passive Cable Properties ---
        "RM": 40000, # !!! CHANGED
        "Ra": 54.740480,
        "cm": 3.8, # !!! CHANGED
        "EL": -60.0,
        "shaft_Ra": 800.0,

        # --- Morphology & Discretization ---
        "soma_L": 8.0,
        "soma_diam": 8.0,
        "dend_L": 220.0,
        "dend_diam": 1.0,
        "dend_nseg": 3,
        "basal_dend_L": 50.0,
        "basal_dend_diam": 1.0,

        # --- Somatic Peak Conductances (S/cm^2) ---
        "soma_nax": 0.033840,
        "soma_kdrmt": 0.033470,
        "soma_kamt": 0.024960,
        "soma_kM": 9.600000e-04,

        # --- Dendritic Scaling Ratios ---
        "dend_nax_scale": 0.40,
        "dend_kdrmt_scale": 0.25,
        "dend_kamt_scale": 3.0,

        # --- Adjusted Dendritic & Gemmule Ca2+ / KCa Conductances (S/cm^2) ---
        "dend_Icat": 1.500000e-04,
        "dend_Icapn": 2.000000e-04,
        "dend_Ican": 8.000000e-04,
        "dend_Ikca": 1.200000e-03,

        # --- Channel Kinetics & Calcium Buffering ---
        "sh_nax": 5.0,
        "sha_kamt": 0.0,
        "shi_kamt": -20.0,
        "k_tauH_kamt": 2.5,
        "sh_tauH_kamt": 0.0,
        "tau_cad2": 120.0,
        "shell_depth": 0.2,

        # --- Ionic Reversal Potentials (mV) ---
        "ENA": 45.0,
        "EK": -80.0,
        "ECA": 100.0,
    }
}

# Parameters relating to probe template
realisitic_probe = {
    "LFP_PROBE_TYPE": "realistic",
    "LFP_TARGET_LOCATIONS": (0, 3, 6, 9, 12),
    "LFP_N_CHANNELS": 16,
    "LFP_PITCH_UM": 25,
    "LFP_Z_ANCHOR_UM": -100,
    "LFP_ANCHOR_MODE": "bottom",
    "LFP_SHANK_OFFSETS_XY": ((0.0, 0.0),),
    "LFP_TILT_DEG": (0.0, 0.0)
}

neuronexus88_probe = {
    "LFP_PROBE_TYPE": "neuronexus_8x8",
    "LFP_TARGET_LOCATIONS": ("ch43", "ch34", "ch45", "ch38", "ch44", "ch42", "ch47", "ch46"),
    "LFP_DX_PITCH_UM": 200.0,
    "LFP_DZ_PITCH_UM": 200.0,
    "LFP_BOTTOM_LEFT_XYZ_UM": (None, None, -400.0),
    "LFP_TILT_DEG": (0.0, 0.0)
}

uniform_3d_probe = {
    "LFP_PROBE_TYPE": "uniform_grid",
    "LFP_TARGET_LOCATIONS": ("grid_2_2_0", "grid_2_2_2", "grid_2_2_4", "grid_2_2_6"),
    "LFP_GRID_NX": 4,
    "LFP_GRID_NY": 4,
    "LFP_GRID_NZ": 8,
    "LFP_Z_BOUNDS_UM": (-150.0, 400.0)
}

# Parameters relating to recording variables
full_lfp_decomposition = {
    "LFP_POPULATIONS": ("MC", "GC"),
    "LFP_COMPONENTS": ("total", "ampa", "nmda", "gaba", "ik", "ina", "ica"),
    "LFP_DECOMPOSE_POP": True,
    "RECORD_SOMA_CAI": True,
    "RECORD_GEMMULE_TRACES": True,
    "RECORD_SYNAPTIC_TRACES": False,
    "RECORD_MC_SYN_V": False,
    "MAX_RECORDED_TRIADS": None,
    "PACK_INTRACELLULAR_MATRICES": True,
}

basic_lfp_decomposition = {
    "LFP_POPULATIONS": ("MC", "GC"),
    "LFP_COMPONENTS": ("total", ),
    "LFP_DECOMPOSE_POP": False,
    "RECORD_SOMA_CAI": False,
    "RECORD_GEMMULE_TRACES": False,
    "RECORD_SYNAPTIC_TRACES": False,
    "RECORD_MC_SYN_V": False,
    "MAX_RECORDED_TRIADS": 0,
    "PACK_INTRACELLULAR_MATRICES": True,
}

# Parameters relating to connectivity
nogaba_conn = {
    "W_GABAA_GC_MC": 0.0,
    "W_AMPA_MC_GC": 0.65,
    "W_NMDA_MC_GC": 0.3,
}

nonmda_conn = {
    "W_GABAA_GC_MC": 1.0,
    "W_AMPA_MC_GC": 0.65,
    "W_NMDA_MC_GC": 0.0,
}

noampa_conn = {
    "W_GABAA_GC_MC": 1.0,
    "W_AMPA_MC_GC": 0.0,
    "W_NMDA_MC_GC": 0.3,
}

# Parameters relating to columnar input

# Uniform input to all columns
uniform_column_input = {
    0: {"amp_scale": 1.0}, # middle
    1: {"amp_scale": 1.0},
    2: {"amp_scale": 1.0},
    3: {"amp_scale": 1.0},
    4: {"amp_scale": 1.0},
    5: {"amp_scale": 1.0},
    6: {"amp_scale": 1.0},
}

no_column_input = {
    0: {"amp_scale": 0.0}, # middle
    1: {"amp_scale": 0.0},
    2: {"amp_scale": 0.0},
    3: {"amp_scale": 0.0},
    4: {"amp_scale": 0.0},
    5: {"amp_scale": 0.0},
    6: {"amp_scale": 0.0},
}

amp_noise_column_input = {
    0: {"amp_scale": 1.12},  # middle
    1: {"amp_scale": 0.64},
    2: {"amp_scale": 1.35},
    3: {"amp_scale": 0.81},
    4: {"amp_scale": 0.48},
    5: {"amp_scale": 1.24},
    6: {"amp_scale": 0.93},
}

# Interpreted as lateral inhibition, only central column is properly excited
amp_latinh_column_input = {
    0: {"amp_scale": 1.2}, # middle
    1: {"amp_scale": 0.4},
    2: {"amp_scale": 0.3},
    3: {"amp_scale": 0.4},
    4: {"amp_scale": 0.3},
    5: {"amp_scale": 0.4},
    6: {"amp_scale": 0.3},
}

amp_odor_column_input = {
    0: {"amp_scale": 1.2}, # primary active glomerulus
    1: {"amp_scale": 0.3},
    2: {"amp_scale": 0.2},
    3: {"amp_scale": 1.15}, # co-active neighbor
    4: {"amp_scale": 0.3},
    5: {"amp_scale": 0.4},
    6: {"amp_scale": 0.9},
}

amp_grad_column_input = {
    0: {"amp_scale": 1.1},
    1: {"amp_scale": 1.3},  # gradient peak on one side
    2: {"amp_scale": 1.2},
    3: {"amp_scale": 0.9},
    4: {"amp_scale": 0.6},  # gradient trough on opposite side
    5: {"amp_scale": 0.7},
    6: {"amp_scale": 0.9},
}

amp_phase_latinh_column_input = {
    0: {"amp_scale": 1.2, "phase": 0.0}, # middle
    1: {"amp_scale": 0.4, "phase": np.pi/4},
    2: {"amp_scale": 0.3, "phase": np.pi/4},
    3: {"amp_scale": 0.4, "phase": np.pi/4},
    4: {"amp_scale": 0.3, "phase": np.pi/4},
    5: {"amp_scale": 0.4, "phase": np.pi/4},
    6: {"amp_scale": 0.3, "phase": np.pi/4},
}

amp_phase_odor_column_input = {
    0: {"amp_scale": 1.2, "phase": 0.0}, # primary active glomerulus
    1: {"amp_scale": 0.3, "phase": np.pi/4},
    2: {"amp_scale": 0.2, "phase": np.pi/3},
    3: {"amp_scale": 1.15, "phase": 0.0}, # co-active neighbor
    4: {"amp_scale": 0.3, "phase": np.pi/3},
    5: {"amp_scale": 0.4, "phase": np.pi/4},
    6: {"amp_scale": 0.9, "phase": 0.0},
}

amp_phase_grad_column_input = {
    0: {"amp_scale": 1.1, "phase": 0.1},
    1: {"amp_scale": 1.3, "phase": 0.0},  # gradient peak on one side
    2: {"amp_scale": 1.2, "phase": 0.1},
    3: {"amp_scale": 0.9, "phase": 0.2},
    4: {"amp_scale": 0.6, "phase": 0.6},  # gradient trough on opposite side
    5: {"amp_scale": 0.7, "phase": 0.4},
    6: {"amp_scale": 0.9, "phase": 0.2},
}

amp_phase_noise_column_input = {
    0: {"amp_scale": 1.12, "phase": 0.18},  # middle (~8 ms lag)
    1: {"amp_scale": 0.64, "phase": 0.76},  # ~35 ms lag
    2: {"amp_scale": 1.35, "phase": 0.05},  # ~2 ms lag
    3: {"amp_scale": 0.81, "phase": 0.52},  # ~24 ms lag
    4: {"amp_scale": 0.48, "phase": 1.02},  # ~46 ms lag
    5: {"amp_scale": 1.24, "phase": 0.29},  # ~13 ms lag
    6: {"amp_scale": 0.93, "phase": 0.61},  # ~28 ms lag
}