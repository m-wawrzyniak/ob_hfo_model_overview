class SimParamsMixin:
    # --- Randomisation Seeds ---
    SEED_U: int = 244  # Uniform distribution sampling seed
    SEED_N: int = 121  # Normal distribution sampling seed
    NSSEED: int = 10   # Base seed for background inputs

    # --- Simulation Timing & Physics ---
    v_init: float = -70.0    # Initial membrane potential (mV)
    SIM_TIME: float = 2500.0 # Simulation duration (ms)[cite: 6]
    celsius: float = 35.0    # Temperature (°C)[cite: 6]
    dt: float = 0.025        # Simulation integration step (ms)[cite: 6]

    # --- Recording & Integration Engine ---
    record_dt: float = 0.2   # Downsampled recording resolution (ms)[cite: 6]
    steps_per_ms: float = 5  # Sampling points per ms (1/ms)[cite: 6]
    secondorder: int = 2     # Crank-Nicolson integration method flag[cite: 6]
    RECORD_SOMA_CAI: bool = True
    RECORD_GEMMULE_TRACES: bool = True
    RECORD_SYNAPTIC_TRACES: bool = True
    RECORD_MC_SYN_V: bool = True
    MAX_RECORDED_TRIADS: int | None = None
    PACK_INTRACELLULAR_MATRICES: bool = True

    # --- LFP registration ---
    LFP_PROBE_TYPE = "realistic"
    LFP_POPULATIONS = ("MC", "GC")
    LFP_COMPONENTS = ("total", "ampa", "nmda", "gaba", "ik", "ina", "ica")
    LFP_DECOMPOSE_POP= True
    LFP_GROUP_SUBPOP = True
    LFP_NET_SUM = True
    LFP_COMP_RETURN = True
    LFP_RETURN_WEIGHTING = 'area'

    # uniform grid
    LFP_GRID_NX = 4
    LFP_GRID_NY = 4
    LFP_GRID_NZ = 8
    LFP_Z_BOUNDS_UM = (-150, 400)
    # realistic probe
    LFP_N_CHANNELS = 16
    LFP_PITCH_UM = 25.0
    LFP_Z_ANCHOR_UM = -100.0
    LFP_ANCHOR_MODE = "bottom"
    LFP_SHANK_OFFSETS_XY = ((0.0, 0.0),)
    LFP_TILT_DEG = (0.0, 0.0)

    # --- Visualization & Processing ---
    # 1. Location
    LFP_TARGET_LOCATIONS: tuple[int | str, ...] | str = (0, 3, 6, 9, 12)
    # 2. Population:
    LFP_TARGET_POPULATIONS: tuple[str, ...] | str = ("network",)
    # 3. Component:
    LFP_TARGET_COMPONENTS: tuple[str, ...] | str = ("total",)

    LFP_SKIP_ZERO_TRACES: bool = True


    # --- Spectral Bands for visualization (Hz) ---
    hp_freq: float = 10.0
    lp_freq: float = 250.0
    theta_band: tuple = (3.5, 8.5)   #[cite: 6]
    beta_band: tuple = (12.0, 25.0)  #[cite: 6]
    lowgamma_band: tuple = (25.0, 70.0) #[cite: 6]
    highgamma_band: tuple = (70.0, 100.0) #[cite: 6]
    hfo_band: tuple = (130.0, 180.0) #[cite: 6]
    total_band: tuple = (2.0, 230.0) #[cite: 6]

    @property
    def vis_start_t(self) -> float:
        return getattr(self, "STIM_TC_ONSET", 100.0)

    @property
    def vis_stop_t(self) -> float:
        return self.SIM_TIME
