import json
import logging
import shutil
import subprocess
from pathlib import Path
from neuron import h

logger = logging.getLogger(__name__)


class SimEnvi:
    """
    Manages the NEURON runtime environment:
      - Mechanism compilation and dynamic loading (libnrnmech.so)
      - Auxiliary rate-table HOC loading (tabchannels.hoc)
      - Global physics enforcement (celsius, dt, steps_per_ms)
      - Cross-process memory guarding to prevent double-loading crashes
    """
    _loaded_dlls = set()
    _loaded_hocs = set()

    DEFAULT_MECHANISMS = [
        "cadecay.mod", "cadecay2.mod", "Caint.mod", "Can.mod", "CaPN.mod",
        "CaT.mod", "hpg.mod", "izh_pv.mod", "kAmt.mod", "KCa.mod", "KDRmt.mod",
        "kfasttab.mod", "kM.mod", "KS.mod", "kslowtab.mod", "LCa.mod",
        "nafast.mod", "NaP.mod", "Naxn.mod", "nmdanet.mod",
        "OdorInput.mod", "SineInput.mod",
        "GradeAMPA.mod", # AMPA
        "gradNMDA_cai_twostate.mod", # NMDA
        "gradGABA_Ca_V_dep.mod" # GABAA
    ]

    # All cell templates are Python classes now; only tabchannels.hoc is needed
    DEFAULT_HOCS = ["tabchannels.hoc"]

    def __init__(
        self,
        neuron_files_dir: str | Path,
        envi_name: str = "OB_envi",
        mechanism_list: list = None,
        hoc_templates_list: list = None,
        celsius: float = 35.0,
        dt: float = 0.025
    ):
        self.neuron_files_dir = Path(neuron_files_dir).resolve()
        self.envi_name = envi_name
        self.base_mech_dir = self.neuron_files_dir / "base_mechanisms"
        self.base_temp_dir = self.neuron_files_dir / "base_templates"
        self.envi_dir = self.neuron_files_dir / envi_name
        self.dll_path = self.envi_dir / "x86_64" / "libnrnmech.so"

        self.mechanism_list = mechanism_list if mechanism_list is not None else self.DEFAULT_MECHANISMS
        self.hoc_templates_list = hoc_templates_list if hoc_templates_list is not None else self.DEFAULT_HOCS

        self.celsius = celsius
        self.dt = dt

    def prepare_environment(self, recompile: bool = False):
        """Prepares compilation, loads compiled DLL, loads auxiliary HOCs, and sets physics."""
        # Headless standard runtime
        h.load_file("stdrun.hoc")

        # 1. Compile mechanisms if needed
        if recompile or not self.dll_path.exists():
            logger.info(f"[{self.envi_name}] Compiling mechanisms in '{self.envi_dir}'...")
            self.envi_dir.mkdir(parents=True, exist_ok=True)

            for mod_file in self.mechanism_list:
                src = self.base_mech_dir / mod_file
                dst = self.envi_dir / mod_file
                if not src.exists():
                    raise FileNotFoundError(f"Mechanism '{mod_file}' not found in {self.base_mech_dir}")
                shutil.copy(src, dst)

            subprocess.run(["nrnivmodl"], cwd=self.envi_dir, check=True)

            for mod_file in self.mechanism_list:
                (self.envi_dir / mod_file).unlink()

        # 2. Dynamic DLL loading with memory guard
        if self.dll_path.exists():
            if str(self.dll_path) not in SimEnvi._loaded_dlls:
                h.nrn_load_dll(str(self.dll_path))
                SimEnvi._loaded_dlls.add(str(self.dll_path))
                logger.info(f"[{self.envi_name}] Mechanism library loaded successfully.")
            else:
                logger.debug(f"[{self.envi_name}] Mechanism library already loaded in memory.")
        else:
            raise FileNotFoundError(f"Could not find compiled library at {self.dll_path}")

        # 3. Load auxiliary HOC files (e.g. rate tables)
        for hoc_file in self.hoc_templates_list:
            if hoc_file not in SimEnvi._loaded_hocs:
                hoc_path = self.base_temp_dir / hoc_file
                if hoc_path.exists():
                    h.load_file(str(hoc_path))
                    SimEnvi._loaded_hocs.add(hoc_file)
                    logger.info(f"[{self.envi_name}] Loaded auxiliary HOC: {hoc_file}")
                else:
                    raise FileNotFoundError(f"HOC file '{hoc_file}' not found in {self.base_temp_dir}")

        # 4. Enforce global physics
        self.apply_global_physics()

    def apply_global_physics(self):
        """Enforces temperature and integration step in NEURON."""
        h.celsius = self.celsius
        h.dt = self.dt
        h.steps_per_ms = 1.0 / self.dt

    def save_snapshot(self, output_dir: Path):
        """Saves environment state for reproducibility."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "envi_name": self.envi_name,
            "mechanisms_used": self.mechanism_list,
            "hoc_templates_used": self.hoc_templates_list,
            "celsius": self.celsius,
            "dt": self.dt,
            "dll_loaded": str(self.dll_path)
        }
        with open(output_dir / "envi_snapshot.json", "w") as f:
            json.dump(snapshot, f, indent=4)