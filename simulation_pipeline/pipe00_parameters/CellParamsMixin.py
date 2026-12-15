class CellParamsMixin:
    MC_TARGET_VREST = -58.44
    MC_PARAMS = {
        # --- ALGORITHMIC OPTIMIZATION ---
        "RM": 49452.070630,  # Membrane resistivity (ohm·cm^2)
        "Ra": 147.260870,  # Axial resistivity (ohm·cm)
        "cm": 4.022310,  # Membrane capacitance (uF/cm^2)
        "soma_nafast": 0.068220,
        "soma_kfasttab": 0.036610,
        "soma_kamt": 0.019000,
        "soma_IKs": 0.021920,
        "soma_INaP": 2.000000e-04,
        "soma_ICa": 6.300000e-04,
        "soma_Ikca": 7.740000e-03,

        # --- MANUAL OPTIMIZATION ---
        "dend_gna_scale": 1.0,  # def=0.12; with lower, AP does not propagate even 100um in.

        # --- PASSIVE & REVERSAL POTENTIALS ---
        "EL": -60.0,
        "ENA": 45.0,
        "EK": -80.0,
        "shell_depth": 1.0,

        # --- MORPHOLOGY & 3D ELEVATION (MATCHES PopParamsMixin) ---
        "dend_L": 650.0,  # Matches MC_DEND_EXTENT (µm)
        "dend_diam": 2.7,  # Equivalent dendritic diameter (µm)
        "dend_nseg": 21,  # Spatial discretization segments
        "dend_z_start": 10.0,  # Proximal height above MC soma (µm)
        "dend_z_elevation": 100.0,  # Upward Z-rise to distal tip (µm)

        # --- LATERAL DENDRITE SCALING RATIOS ---
        "dend_kfast_scale": 20.0 / 30.0,
        "dend_kamt_scale": 2.5,
        "dend_IKs_scale": 8.0 / 42.0,
        "dend_INaP_scale": 0.10,
        "dend_ICa_scale": 0.125,

        # --- PRIMARY TRUNK & TUFT SCALING RATIOS ---
        "prim_na_scale": 0.40,
        "prim_kfast_scale": 10.0 / 30.0,
        "prim_IKs_scale": 18.0 / 42.0,
        "prim_INaP_scale": 0.50,
        "prim_ICa_scale": 0.50,

        # --- CHANNEL KINETICS ---
        "sh_nafast": -3.0,
        "sha_kamt": 9.9,
        "shi_kamt": 5.7,
        "tauM_IKs": 10.0,
        "kh_IKs": 1.5,
    }

    GC_TARGET_VREST = -71.2
    GC_PARAMS = {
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