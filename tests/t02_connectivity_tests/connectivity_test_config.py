# General paths
NRN_ENVI_PATH = "../../src/nrn"
NRN_ENVI_NAME = "validation_envi"
SIM_TEMP = 25.0
SIM_DT = 0.025

MC_DDT_POS = 0.1
MC_TARGET_VREST = -58.44
MC_PARAMS = {
    # ALGORITHMIC OPTIMIZATION:
    'RM': 49452.070630, # Membrane resistivity (kohm·cm^2)
    'Ra': 147.260870, # Axial resistivity (ohm·cm)
    'cm': 4.022310, # Membrane capacitance (uF/cm^2)
    'soma_nafast': 0.068220,
    'soma_kfasttab': 0.036610,
    'soma_kamt': 0.019000,
    'soma_IKs': 0.021920,
    'soma_INaP': 2.000000e-04,
    'soma_ICa': 6.300000e-04,
    'soma_Ikca': 7.740000e-03,
    # MANUAL OPTIMIZATION:
    'dend_gna_scale': 1.0, # def=0.12; with lower, AP does not propagate even 100um in.
    # OTHER PARAMETERS ARE WRITTEN IN DEFAULT IN Mitral() CLASS
}

GC_DDT_POS = 0.6
GC_TARGET_VREST = -71.2
GC_PARAMS = {
    'RM': 49136.269050,
    'Ra': 54.740480,
    'cm': 4.799970,
    'soma_nax': 0.033840,
    'soma_kdrmt': 0.033470,
    'soma_kamt': 0.024960,
    'soma_kM': 9.600000e-04,
    'dend_Icat': 3.900000e-04,
    'dend_Icapn': 2.900000e-04,
    'dend_Ican': 3.060000e-03,
    'dend_Ikca': 3.900000e-04,
    # MANUAL CHANGES:
    "dend_tau_cad": 120, # def=120
    "shaft_Ra": 800, # def=800
    "dend_nax_scale": 0.40, # def=0.40
}

AMPA_PARAMS = {
    "gmax": 5e-3,
    "thetasyn": 0.0,
    "sigma": 2.0,
    "alpha": 1.0,
    "beta": 0.1818,
    "e": 0.0
}

NMDA_PARAMS = {
    "gmax": 9e-3, #1e-3,       # 1 nS
    "alpha_T": 1.0,
    "beta_T": 0.35,
    "alpha": 0.0163,    # Forward binding rate (/ms)
    "beta": 0.00292,    # Unbinding rate (/ms)
    "e": 0.0,  # Reversal potential (mV)
    "thetasyn": 0.0,  # Presynaptic spike threshold
    "mg": 1.0,
    "sigma": 2.0,  # Activation steepness
    "ca_ratio": 0.01,    # 0.1 Ca fraction
}

GABA_PARAMS = {
    "gmax": 5e-4,#0.0125,  # 12.5 nS max conductance
    "e": -80.0,  # Chloride reversal potential
    "alpha": 0.8,  # 1/ms forward rate
    "beta": 0.0556,  # 1/ms unbinding rate (tau ~ 18 ms)
    "thetasyn": -40.0,  # Voltage threshold
    "sigma": 2.0,  # Threshold steepness,
    "ca_baseline": 0.008,
    "ca_thresh": 0.050,
}
"""
PROPOSED BY GEMINI:
GABA_PARAMS = {
    "gmax": 1e-3,             # 1.0 nS nominal -> ~0.4-0.5 nS realized at P_rel ~ 0.5
    "e": -80.0,               # Chloride reversal potential (mV)
    "alpha": 0.8,             # Forward binding rate (/ms)
    "beta": 0.0556,           # Unbinding rate (/ms) -> tau_decay = 18.0 ms (Schoppa et al., 1998)
    "thetasyn": -58.0,        # Lowered from -40 mV so residual NMDA depolarization sustains asynchronous release
    "sigma": 3.0,             # Smooth subthreshold gating (F(-71.2 mV) = 0.012 at rest)
    "ca_baseline": 0.008,     # 8.0 uM: blocks false release on isolated NMDA (6.22 uM) & AMPA-only
    "ca_thresh": 0.050,       # 50.0 uM: 1 AP (27.9 uM) -> P_rel = 0.47; 5-AP burst (79.3 uM) -> P_rel = 1.0
}
"""

# AMPA Characterizer
AMPA_TEST_DIR = "../../results/tests_results/synapse_tests/mc_gc_ampa_test_new"
AMPA_STIM_SEC = "soma"
AMPA_STIM_AMP = 1.8 #nA
AMPA_STIM_DEL = 50.0 #ms
AMPA_STIM_DUR = 3.0 #ms

# NMDA Characterizer
NMDA_TEST_DIR = "../../results/tests_results/synapse_tests/mc_gc_nmda_test_new"
NMDA_STIM_SEC = "soma"
NMDA_STIM_AMP = 1.2 #nA
NMDA_STIM_DEL = 50.0 #ms
NMDA_STIM_DUR = 3.0 #ms

# GABA Characterizer
GABA_TEST_DIR = "../../results/tests_results/synapse_tests/mc_gc_gabaa_test_new"
GABA_STIM_SEC = "gc_soma"
GABA_STIM_AMP = 0.8 #nA
GABA_STIM_DEL = 50.0 #ms
GABA_STIM_DUR = 3.0 #ms

# AMPA+NMDA Characterizer
AMPA_NMDA_TEST_DIR = "../../results/tests_results/synapse_tests/ampa_nmda_test_new"

# Full DDT Characterizer
DDT_TEST_DIR = "../../results/tests_results/synapse_tests/ddt_HFO_test"
DDT_STIM_AMP = 1.8 #nA
DDT_STIM_DEL = 50.0 #ms
DDT_STIM_DUR = 3.0 #ms
DDT_STIM_SEC = "soma"