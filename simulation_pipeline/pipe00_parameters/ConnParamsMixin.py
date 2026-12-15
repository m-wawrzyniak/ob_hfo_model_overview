class ConnParamsMixin:
    
    # --- Pathway Enable Flags ---
    # ----- MC-GC -----
    ENABLE_MC_GC_I_DEND: bool = True
    ENABLE_MC_GC_I_AXO: bool = False
    ENABLE_MC_GC_II_DEND: bool = False
    ENABLE_MC_GC_II_AXO: bool = False
    ENABLE_MC_GC_III_DEND: bool = False
    ENABLE_MC_GC_III_AXO: bool = False
    # ----- TC-GC -----
    ENABLE_TC_GC_I_DEND: bool = False
    ENABLE_TC_GC_I_AXO: bool = False
    ENABLE_TC_GC_III_DEND: bool = False
    ENABLE_TC_GC_III_AXO: bool = False
    # ----- PV -----
    ENABLE_MC_PV: bool = False
    ENABLE_TC_PV: bool = False
    # ----- MC-TC gap junctions -----
    ENABLE_MC_MC_GAP: bool = False
    ENABLE_TC_TC_GAP: bool = False
    ENABLE_MC_TC_GAP: bool = False

    # --- Connection Probabilities ---
    MC_GC_I_DEND_PROB: float = 0.3
    MC_GC_I_AXO_PROB: float = 0.3
    MC_GC_II_DEND_PROB: float = 0.3
    MC_GC_II_AXO_PROB: float = 0.3
    MC_GC_III_DEND_PROB: float = 0.3
    MC_GC_III_AXO_PROB: float = 0.3
    TC_GC_I_DEND_PROB: float = 0.3
    TC_GC_I_AXO_PROB: float = 0.3
    TC_GC_III_DEND_PROB: float = 0.3   
    TC_GC_III_AXO_PROB: float = 0.3    

    # SYNAPSE TRANSMISSION
    # AMPA
    ## KINETICS
    TAU1_AMPA: float = 1.0
    TAU2_AMPA: float = 5.5
    AMPA_REV: float = 0.0
    AMPA_ACT: float = 0.0
    AMPA_SIGMA: float = 0.2
    # CONDUCTANCES / WEIGHTS
    W_AMPA_MC_GC: float = 1.0
    AMPA_GMAX_MC_GC: float = 5e-3

    # NMDA
    ## KINETICS
    TAU1_NMDA: float = 61.35 #52.0
    TAU2_NMDA: float = 343.0
    FAST_TAU1_NMDA: float = 1.0
    FAST_TAU2_NMDA: float = 2.86
    NMDA_REV: float = 0.0
    NMDA_ACT: float = 0.0
    NMDA_SIGMA: float = 0.2
    ## CONDUCTANCES / WEIGHTS
    W_NMDA_MC_GC: float = 1.0
    NMDA_GMAX_MC_GC_DEND: float = 9e-3
    ## MAGNESIUM BLOCK
    NMDA_MG: float = 1.0
    ## CALCIUM CURRENT
    NMDA_CA_RATIO: float = 0.8

    # GABAA
    ## KINETICS
    TAU1_GABA_GC: float = 1.25
    TAU2_GABA_GC: float = 18.0
    GABAA_REV: float = -80.0
    GABAA_ACT: float = -40.0
    GABAA_SIGMA: float = 2.0
    ## CONDUCTANCES / WEIGHTS
    W_GABAA_GC_MC: float = 1.0
    GABAA_GMAX_GC_MC_DEND: float = 5e-4
    ## CALCIUM DEPENDENCY
    GABAA_CA_BASELINE: float = 0.008
    GABAA_CA_THRESH: float = 0.050

    # --- Dynamic Rate Constants ---
    @property
    def AMPA_ALPHA(self) -> float:
        return 1.0 / self.TAU1_AMPA

    @property
    def AMPA_BETA(self) -> float:
        return 1.0 / self.TAU2_AMPA

    @property
    def NMDA_ALPHA_T(self) -> float:
        return 1.0 / self.FAST_TAU1_NMDA

    @property
    def NMDA_BETA_T(self) -> float:
        return 1.0 / self.FAST_TAU2_NMDA

    @property
    def NMDA_ALPHA(self) -> float:
        return 1.0 / self.TAU1_NMDA

    @property
    def NMDA_BETA(self) -> float:
        return 1.0 / self.TAU2_NMDA

    @property
    def GABAA_ALPHA_GC(self) -> float:
        return 1.0 / self.TAU1_GABA_GC

    @property
    def GABAA_BETA_GC(self) -> float:
        return 1.0 / self.TAU2_GABA_GC