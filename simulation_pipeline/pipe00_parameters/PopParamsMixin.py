class PopParamsMixin:
    # --- Population Inclusion Flags ---
    ENABLE_MC: bool = True
    ENABLE_TC: bool = False
    ENABLE_PV: bool = False
    ENABLE_GC_I: bool = True
    ENABLE_GC_II: bool = False
    ENABLE_GC_III: bool = False

    # --- Hexagonal Columnar Architecture (µm) ---
    COLUMN_DIAM: float = 180.0       # Diameter of a single glomerular input hexagon
    N_COLUMN_RINGS: int = 1          # 1 = 7 hexagons (1 center + 6 surrounding), 2 = 19 hexagons

    # --- Mitral Cell Grid & Somatic Spacing (µm) ---
    NMCX: int = 16                   # Number of MCs along X-axis (16 cells * 40 µm = 600 µm sheet)
    NMCY: int = 16                   # Number of MCs along Y-axis
    MC_MC_DIST: float = 40.0         # Center-to-center spacing between adjacent MCs

    # --- Granule Cell Somatic Spacing (µm) ---
    GC_GC_DIST: float = 20.0         # Center-to-center spacing between adjacent GCs
    MC_GC_Z_DIST: float = 100.0      # Vertical depth of GC somata below MCL (z = -100 µm)

    # --- 3D Dendritic Morphology (µm) ---
    MC_DEND_EXTENT: float = 650.0    # Horizontal (XY) projection radius of MC lateral dendrites
    MC_DEND_Z_START: float = 10.0    # Proximal height of MC lateral dendrites above MC soma
    MC_DEND_ELEVATION: float = 100.0 # Total upward Z-rise from proximal (seg.x=0) to distal tip (seg.x=1)
    GC_DEND_LEN: float = 220.0       # Length of vertical GC apical shaft (reaches z = +120 µm from -100 µm)

    # --- Secondary Populations (TC & PV) ---
    NTCX: int = 5
    NTCY: int = 5
    TC_GC_DIST: float = 500.0
    NPVX: int = 8
    NPVY: int = 8
    PV_MC_DIST: float = 1000.0
    PV_TC_DIST: float = 1000.0

    # --- Dynamic Sheet Dimensions & Population Counts ---
    @property
    def LEN(self) -> float:
        """Total physical side length (µm) of the square tissue sheet."""
        return max(1, self.NMCX - 1) * self.MC_MC_DIST

    @property
    def N_MC(self) -> int:
        return self.NMCX * self.NMCY

    @property
    def DMC(self) -> float:
        return self.MC_MC_DIST

    @property
    def MC_GC_DIST(self) -> float:
        """Alias keeping MCGCConnectivity compatible with MC_DEND_EXTENT."""
        return self.MC_DEND_EXTENT

    @property
    def MC_DEND_Z_MAX(self) -> float:
        """Maximum Z-height (µm) reached by distal MC lateral dendrite tips."""
        return self.MC_DEND_Z_START + self.MC_DEND_ELEVATION

    @property
    def GC_APICAL_Z_MAX(self) -> float:
        """Maximum Z-height (µm) reached by GC apical shafts."""
        return -self.MC_GC_Z_DIST + self.GC_DEND_LEN

    # --- Dynamic Granule Cell Grids (Auto-matched to sheet LEN) ---
    @property
    def NGCIX(self) -> int:
        return int(round(self.LEN / self.GC_GC_DIST)) + 1

    @property
    def NGCIY(self) -> int:
        return int(round(self.LEN / self.GC_GC_DIST)) + 1

    @property
    def N_GC_I(self) -> int:
        return self.NGCIX * self.NGCIY

    @property
    def HGC_I(self) -> float:
        return self.NGCIX / 2.0

    @property
    def GC_I_RATIO(self) -> float:
        return self.N_GC_I / 100.0

    @property
    def DGG_I(self) -> float:
        return self.LEN / max(1, self.NGCIX - 1)

    @property
    def NGCIIX(self) -> int:
        return int(round(self.LEN / self.GC_GC_DIST)) + 1

    @property
    def NGCIIY(self) -> int:
        return int(round(self.LEN / self.GC_GC_DIST)) + 1

    @property
    def N_GC_II(self) -> int:
        return self.NGCIIX * self.NGCIIY

    @property
    def HGC_II(self) -> float:
        return self.NGCIIX / 2.0

    @property
    def GC_II_RATIO(self) -> float:
        return self.N_GC_II / 100.0

    @property
    def DGG_II(self) -> float:
        return self.LEN / max(1, self.NGCIIX - 1)

    @property
    def NGCIIIX(self) -> int:
        return int(round(self.LEN / self.GC_GC_DIST)) + 1

    @property
    def NGCIIIY(self) -> int:
        return int(round(self.LEN / self.GC_GC_DIST)) + 1

    @property
    def N_GC_III(self) -> int:
        return self.NGCIIIX * self.NGCIIIY

    @property
    def HGC_III(self) -> float:
        return self.NGCIIIX / 2.0

    @property
    def GC_III_RATIO(self) -> float:
        return self.N_GC_III / 100.0

    @property
    def DGG_III(self) -> float:
        return self.LEN / max(1, self.NGCIIIX - 1)

    # --- Dynamic Secondary Population Properties ---
    @property
    def N_TC(self) -> int:
        return self.NTCX * self.NTCY

    @property
    def DTC(self) -> float:
        return self.LEN / max(1, self.NTCX - 1)

    @property
    def N_PV(self) -> int:
        return self.NPVX * self.NPVY

    @property
    def DPV(self) -> float:
        return self.LEN / max(1, self.NPVX - 1)