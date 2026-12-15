class ExtParamsMixin:
    # --- Respiration / Sensory Influx Drive ---
    WSTIM_MC: float = 0.1
    WSTIM_TC: float = 2.5

    # Unscaled sinusoid trough (minimum) bounds (nA)
    STIM_MIN_MC_L: float = 0.05
    STIM_MIN_MC_U: float = 0.15
    STIM_MIN_TC_L: float = 0.05
    STIM_MIN_TC_U: float = 0.40

    # Unscaled sinusoid peak-to-trough amplitude bounds (nA), added on top of minimum
    STIM_AMP_MC_L: float = 0.10
    STIM_AMP_MC_U: float = 0.30
    STIM_AMP_TC_L: float = 0.15
    STIM_AMP_TC_U: float = 0.65

    # Temporal parameters (direct, no intensity-coupled phase lag)
    STIM_FREQ: float = 3.5            # Sniffing oscillation frequency (Hz)
    STIM_TC_ONSET: float = 100.0      # Base Tufted onset time (ms)
    STIM_TC_ONSET_STD: float = 5.0    # Gaussian jitter (ms)
    STIM_MC_ONSET: float = 250.0      # Base Mitral onset time (ms)
    STIM_MC_ONSET_STD: float = 10.0   # Gaussian jitter (ms)

    # --- Background Synaptic Noise ---
    Tb_Start: float = 0.0             # Background onset time (ms)
    Thresh: float = 0.0               # NetCon threshold (mV)
    BACK_TAU: float = 18.0            # Fallback tau (ms)

    bckgnd_tau_mc: float = 18.0
    bckgnd_isi_mc: float = 10.0       # Mean inter-spike interval (ms)
    Wb_MC: float = 2.8e-3

    bckgnd_tau_tc: float = 18.0
    bckgnd_isi_tc: float = 10.0
    Wb_TC: float = 2.8e-3

    bckgnd_tau_gc: float = 5.0
    bckgnd_isi_gc: float = 60.0
    Wb_GC: float = 2.5e-4

    Wb_PV: float = 5.0