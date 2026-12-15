from pathlib import Path
from neuron import h

import optimization_config as c

_NEURON_INITIALIZED = False


def setup_neuron_environment(
    neuron_files_dir: Path, envi_name: str = "validation_env"
):
    """Loads compiled DLL and required rate tables with memory guards."""
    global _NEURON_INITIALIZED
    if _NEURON_INITIALIZED:
        return

    h.load_file("stdrun.hoc")

    # 1. Load compiled mechanisms DLL
    dll_path = (
        neuron_files_dir
        / "environments"
        / envi_name
        / "x86_64"
        / "libnrnmech.so"
    )
    if not dll_path.exists():
        dll_path = neuron_files_dir / "OB_envi" / "x86_64" / "libnrnmech.so"

    if dll_path.exists():
        try:
            h.nrn_load_dll(str(dll_path))
        except Exception:
            pass
    else:
        raise FileNotFoundError(
            f"Compiled mechanism library not found at: {dll_path}"
        )

    # 2. Load tabchannels.hoc
    hoc_path = neuron_files_dir / "base_templates" / "tabchannels.hoc"
    if hoc_path.exists():
        h.load_file(str(hoc_path))
    else:
        raise FileNotFoundError(f"Missing auxiliary HOC file: {hoc_path}")

    # 3. Apply global physics
    h.celsius = c.SIM_TEMP
    h.dt = c.SIM_DT
    h.steps_per_ms = 1.0 / h.dt

    _NEURON_INITIALIZED = True