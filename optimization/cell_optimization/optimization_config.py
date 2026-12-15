NRN_ENVI_PATH = "/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/src/nrn"
NRN_ENVI_NAME = "optimization_envi"
SIM_TEMP = 37.0
SIM_DT = 0.025

### ------MC------
MC_OPT_RES_PATH = "/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/optimization/cell_optimization/results"
MC_OPT_RES_NAME = "mc_opt_results"

# MC EMPIRICAL MEASUREMENT PARAMETERS
MC_STIM_START = 500.0
MC_STIM_DUR = 2000.0
MC_POST_STIM_DUR = 150.0
### PROTOCOL A: PASSIVE PROPERTIES THROUGH ICLAMP HOLD
MC_STIM_CURR = -0.05 #nA
### PROTOCOL B: RHEOBASE SEARCH, AP and AHP
MC_RHEO_MIN_CURR = 0.02 #nA
MC_RHEO_MAX_CURR = 0.35 #nA
MC_RHEO_STEP = 0.01 #nA
MC_AP_POST_RHEO_STIM = 1.0 #ms
MC_AHP_POST_STIM_DUR = 400.0 #ms
### PROTOCOL C: F-I GAIN
MC_FI_MIN_CURR = 0.05 #nA
MC_FI_MAX_CURR = 0.35 #nA
MC_FI_STEP = 0.05 #nA

# MC EVALUATOR PARAMETERS
MC_EVAL_WEIGHTS = {
    1: 1.0,
    2: 0.35,
    3: 0.15
}
"""
MC_PARAM_BOUNDS = {
    'RM': [15e3, 45e3],
    'Ra': [50.0, 150.0],
    'cm': [0.6, 1.8],
    'sh_nafast': [-8.0, 2.0],
    'soma_kamt': [5e-3, 25e-3],
    'tauM_IKs': [5.0, 30.0],
    'soma_ICa': [0.1e-3, 1.5e-3],
    'soma_Ikca': [1e-3, 15e-3],
    'sha_kamt': [5.0, 15.0],
    'shi_kamt': [2.0, 10.0]
}
"""
MC_PARAM_BOUNDS = {
    'RM': [30e3, 50e3],
    'Ra': [50.0, 150.0],
    'cm': [1.0, 4.8],
    'soma_nafast': [0.5*50e-3, 2.0*50e-3],
    'soma_kfasttab': [0.5*30e-3, 2.0*30e-3],
    'soma_kamt': [0.5*10e-3, 2.0*10e-3],
    'soma_IKs': [0.5*42e-3, 2.0*42e-3],
    'soma_INaP': [0.5*0.2e-3, 2.0*0.2e-3],
    'soma_ICa': [0.5*0.4e-3, 2.0*0.4e-3],
    'soma_Ikca': [0.5*5e-3, 2.0*5e-3],
}
MC_TARGET_VREST = -58.44

# MC OPTIMIZER PARAMETERS
MC_NUM_PROCESSES = 26
OFFSPRING_SIZE = 25
MAX_GENERATIONS = 50
OPT_SEED = 121

# MC RESULTS ANALYSIS
MC_N_CLUSTERS = 5
MC_TOP_N_POOL = 200


### ------GC------
GC_OPT_RES_PATH = "/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/optimization/cell_optimization/results"
GC_OPT_RES_NAME = "gc_opt_results_lr025_hr4"

# GC EMPIRICAL MEASUREMENT PARAMETERS
GC_STIM_START = 300.0
GC_STIM_DUR = 1000.0
GC_POST_STIM_DUR = 200.0
### PROTOCOL A: PASSIVE PROPERTIES THROUGH ICLAMP HOLD
GC_STIM_CURR = -0.005 #nA
### PROTOCOL B: RHEOBASE SEARCH, AP and AHP
GC_RHEO_MIN_CURR = 0.01 #nA
GC_RHEO_MAX_CURR = 0.125 #nA
GC_RHEO_STEP = 0.005 #nA
GC_AP_POST_RHEO_STIM = 1.0 #ms
### PROTOCOL C: F-I GAIN
GC_FI_MIN_CURR = 0.02 #nA
GC_FI_MAX_CURR = 0.14 #nA
GC_FI_STEP = 0.02 #nA

# GC EVALUATOR PARAMETERS
GC_EVAL_WEIGHTS = {
    1: 1.0,
    2: 0.35,
    3: 0.15
}
lr, hr = 0.25, 4.0
GC_PARAM_BOUNDS = {
    'RM': [20e3, 60e3],             # ohm * cm^2 (sets Rin ~ 600 MOhm)
    'Ra': [50.0, 150.0],            # ohm * cm
    'cm': [1.6, 4.8],               # uF / cm^2 (calibrated for tau_m ~ 44.5 ms)
    'soma_nax': [lr*50e-3, hr*50e-3],  # Nominal: 50e-3  (AP rise & peak)
    'soma_kdrmt': [lr*20e-3, hr*20e-3],   # Nominal: 20e-3  (AP repolarization)
    'soma_kamt': [lr*20e-3, hr*20e-3],   # Nominal: 20e-3  (Delayed firing / rheobase)
    'soma_kM': [lr*0.5e-3, hr*0.5e-3], # Nominal: 0.5e-3 (M-current adaptation)
    'dend_Icat': [lr*0.1e-3, hr*0.1e-3],  # Nominal: 0.1e-3 (T-type low-threshold Ca2+)
    'dend_Icapn': [lr*0.2e-3, hr*0.2e-3],  # Nominal: 0.2e-3 (P/Q-type persistent high-threshold Ca2+)
    'dend_Ican': [lr*1.0e-3, hr*1.0e-3],  # Nominal: 1.0e-3 (N-type high-threshold Ca2+)
    'dend_Ikca': [lr*0.5e-3, hr*0.5e-3],  # Nominal: 0.5e-3 (KCa; calcium-activated potassium)
}

GC_TARGET_VREST = -71.2

# GC OPTIMIZER PARAMETERS
GC_NUM_PROCESSES = 26
GC_OFFSPRING_SIZE = 30
GC_MAX_GENERATIONS = 125
GC_OPT_SEED = 121

# MC RESULTS ANALYSIS
GC_N_CLUSTERS = 5
GC_TOP_N_POOL = 200