import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from neuron import h

logger = logging.getLogger(__name__)


class BaseSynapseCharacterizer:
    """
    Self-contained abstract characterizer for synaptic connections between cellular sites.
    Manages isolated NEURON environment compilation, DLL loading, global physics,
    and memory persistence, leaving morphology, wiring, and experimental protocols
    to concrete subclasses.
    """

    # Class-level trackers to prevent NEURON crashes from double-loading DLLs/HOCs
    _loaded_dlls = set()
    _loaded_hocs = set()

    def __init__(
        self,
        save_dir: Union[str, Path],
        neuron_files_dir: Union[str, Path],
        envi_name: str = "validation_env",
        mechanism_list: Optional[List[str]] = None,
        hoc_files_list: Optional[List[str]] = None,
        celsius: float = 35.0,
        dt: float = 0.025,
        recompile: bool = False,
    ):
        # 1. Directory Setup
        self.save_dir = Path(save_dir).resolve()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 2. NEURON Environment & Mechanism Setup
        self.neuron_files_dir = Path(neuron_files_dir).resolve()
        self.envi_name = envi_name
        self.mechanism_list = mechanism_list
        self.hoc_files_list = hoc_files_list
        self._setup_neuron_environment(recompile=recompile)

        # 3. Global Physics Setup
        self.celsius = celsius
        self.dt = dt
        self._apply_global_physics()

        # 4. Containers (prevents garbage collection of NEURON objects)
        self.cell_a = None
        self.cell_b = None
        self.synapses: Dict[str, Any] = {}
        self.recordings: Dict[str, Any] = {}
        self.stimuli: List[Any] = []

    # -------------------------------------------------------------------------
    # Environment & Physics Management
    # -------------------------------------------------------------------------
    def _setup_neuron_environment(self, recompile: bool = False):
        """Compiles .mod files if needed, loads libnrnmech.so, and loads auxiliary .hoc files."""
        h.load_file("stdrun.hoc")

        base_mech_dir = self.neuron_files_dir / "base_mechanisms"
        base_temp_dir = self.neuron_files_dir / "base_templates"
        envi_dir = self.neuron_files_dir / "environments" / self.envi_name
        dll_path = envi_dir / "x86_64" / "libnrnmech.so"

        if self.mechanism_list is None:
            self.mechanism_list = [
                "cadecay.mod", "cadecay2.mod", "Caint.mod", "Can.mod", "CaPN.mod",
                "CaT.mod", "GradeAMPA.mod", "GradeGABA.mod", "GradNMDA.mod",
                "hpg.mod", "izh_pv.mod", "kAmt.mod", "KCa.mod", "KDRmt.mod",
                "kfasttab.mod", "kM.mod", "KS.mod", "kslowtab.mod", "LCa.mod",
                "nafast.mod", "NaP.mod", "Naxn.mod", "Nicotin.mod", "nmdanet.mod",
                "OdorInput.mod", "SineInput.mod", "halfgap.mod",
                "gradGABA_Ca_V_dep.mod", "gradNMDA_cai_twostate.mod"
                #"gradNMDA_cai.mod"
            ]

        # Rate tables required by channels like kfasttab/kslowtab
        if self.hoc_files_list is None:
            self.hoc_files_list = ["tabchannels.hoc"]

        # Compile mechanisms if DLL doesn't exist or recompile is forced
        if recompile or not dll_path.exists():
            print(f"[NEURON Env] Compiling mechanisms into '{envi_dir}'...")
            envi_dir.mkdir(parents=True, exist_ok=True)

            for mod_file in self.mechanism_list:
                src = base_mech_dir / mod_file
                dst = envi_dir / mod_file
                if not src.exists():
                    raise FileNotFoundError(f"Mechanism '{mod_file}' not found in {base_mech_dir}")
                shutil.copy(src, dst)

            subprocess.run(["nrnivmodl"], cwd=str(envi_dir), check=True)

            for mod_file in self.mechanism_list:
                (envi_dir / mod_file).unlink()

        # Load compiled DLL once per session
        if dll_path.exists():
            if str(dll_path) not in BaseSynapseCharacterizer._loaded_dlls:
                h.nrn_load_dll(str(dll_path))
                BaseSynapseCharacterizer._loaded_dlls.add(str(dll_path))
                print(f"[NEURON Env] Loaded mechanism library: {dll_path}")
        else:
            raise FileNotFoundError(f"Compiled library not found at {dll_path}")

        # Load auxiliary HOC files once per session
        for hoc_file in self.hoc_files_list:
            if hoc_file not in BaseSynapseCharacterizer._loaded_hocs:
                hoc_path = base_temp_dir / hoc_file
                if hoc_path.exists():
                    h.load_file(str(hoc_path))
                    BaseSynapseCharacterizer._loaded_hocs.add(hoc_file)
                    print(f"[NEURON Env] Loaded auxiliary HOC file: {hoc_file}")
                else:
                    raise FileNotFoundError(f"HOC file '{hoc_file}' not found in {base_temp_dir}")

    def _apply_global_physics(self):
        """Enforces global temperature and integration step before simulation runs."""
        h.celsius = self.celsius
        h.dt = self.dt
        h.steps_per_ms = 1.0 / self.dt

    # -------------------------------------------------------------------------
    # Abstract Contracts to be Implemented by Subclasses
    # -------------------------------------------------------------------------
    def _build_cells(self):
        """
        Instantiate self.cell_a and self.cell_b.
        Handle dynamic morphology (e.g., adding gemmules) here.
        """
        raise NotImplementedError("Subclasses must implement _build_cells()")

    def _build_synapses(self):
        """
        Instantiate point processes (1, 2, or 3 synapses), set conductances,
        wire pointers (h.setpointer), and store them in self.synapses.
        """
        raise NotImplementedError("Subclasses must implement _build_synapses()")

    def _setup_recordings(self):
        """
        Attach h.Vector().record() to voltages, synaptic currents, states, or [Ca]i,
        and store them in self.recordings.
        """
        raise NotImplementedError("Subclasses must implement _setup_recordings()")

    def run(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Define stimulus application, finitialize, run duration, and return extracted results.
        """
        raise NotImplementedError("Subclasses must implement run()")