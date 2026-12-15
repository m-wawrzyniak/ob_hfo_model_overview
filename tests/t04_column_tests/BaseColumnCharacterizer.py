import shutil
import subprocess
from pathlib import Path
import pandas as pd
from neuron import h


class BaseColumnCharacterizer:
    """
    Base characterization and validation suite for column-level networks.
    Ensures NEURON mechanisms and tables are compiled and loaded, instantiates
    the specified Column class, triggers network assembly, and provides structural
    audit methods (population sizes, connectivities, external inputs).
    """

    _loaded_dlls = set()
    _loaded_hocs = set()

    def __init__(
        self,
        column_class,
        prm,
        neuron_files_dir: str | Path | None = None,
        envi_name: str = "validation_env",
        recompile: bool = False,
        auto_build: bool = True,
        **column_kwargs
    ):
        self.column_class = column_class
        self.prm = prm
        self.column_kwargs = column_kwargs

        # 1. Setup NEURON environment & compile mechanisms if needed
        if neuron_files_dir is not None:
            self.neuron_files_dir = Path(neuron_files_dir).resolve()
            self._setup_neuron_environment(envi_name=envi_name, recompile=recompile)
        else:
            h.load_file("stdrun.hoc")

        # 2. Instantiate and build the column network
        self.column = self._create_column(auto_build=auto_build)

    def _setup_neuron_environment(self, envi_name: str, recompile: bool = False):
        """Loads required compiled mechanisms and auxiliary HOC rate tables."""
        h.load_file("stdrun.hoc")

        base_mech_dir = self.neuron_files_dir / "base_mechanisms"
        base_temp_dir = self.neuron_files_dir / "base_templates"
        envi_dir = self.neuron_files_dir / envi_name
        dll_path = envi_dir / "x86_64" / "libnrnmech.so"

        # Compile mechanisms if DLL doesn't exist or recompile is requested
        if recompile or not dll_path.exists():
            envi_dir.mkdir(parents=True, exist_ok=True)
            for mod_path in base_mech_dir.glob("*.mod"):
                shutil.copy(mod_path, envi_dir / mod_path.name)

            subprocess.run(["nrnivmodl"], cwd=envi_dir, check=True)

            for mod_path in envi_dir.glob("*.mod"):
                mod_path.unlink()

        # Load compiled DLL once per session
        if dll_path.exists() and str(dll_path) not in BaseColumnCharacterizer._loaded_dlls:
            h.nrn_load_dll(str(dll_path))
            BaseColumnCharacterizer._loaded_dlls.add(str(dll_path))

        # Load auxiliary HOC files (e.g., tabchannels.hoc for rate tables)
        tabchannels_path = base_temp_dir / "tabchannels.hoc"
        if tabchannels_path.exists() and "tabchannels.hoc" not in BaseColumnCharacterizer._loaded_hocs:
            h.load_file(str(tabchannels_path))
            BaseColumnCharacterizer._loaded_hocs.add("tabchannels.hoc")

    def _create_column(self, auto_build: bool = True):
        """Instantiates the column and executes its assembly pipeline."""
        col = self.column_class(self.prm, **self.column_kwargs)
        if auto_build and hasattr(col, "build_column"):
            col.build_column()
        return col

    def verify_structure(self) -> dict:
        """
        Audits and prints a comprehensive inventory of all populations,
        connectivities, and external inputs in the column.
        """
        print(f"\n{'=' * 60}")
        print(f"[{self.column.name}] Column Structural Verification")
        print(f"{'=' * 60}")

        # 1. Population Audit
        pop_records = []
        for pop_name, pop in self.column.populations.items():
            pop_records.append({
                "Population": pop_name,
                "Enabled": pop.enabled,
                "Grid Size": f"{pop.nx}x{pop.ny}",
                "Total Cells": len(pop),
                "Start GID": getattr(pop, "start_gid", "N/A"),
                "Next GID": getattr(pop, "next_gid", "N/A")
            })

        df_pops = pd.DataFrame(pop_records)
        print("\n--- Populations ---")
        print(df_pops.to_string(index=False))

        # 2. Connectivity Audit
        conn_records = []
        for conn in self.column.connectivities:
            pre_name = getattr(conn.pre_pop, "name", "Unknown")
            post_name = getattr(conn.post_pop, "name", "Unknown")
            conn_records.append({
                "Connectivity": conn.name,
                "Pre Population": pre_name,
                "Post Population": post_name,
                "Synapses/Units": len(conn)
            })

        df_conns = pd.DataFrame(conn_records)
        print("\n--- Connectivities ---")
        if not df_conns.empty:
            print(df_conns.to_string(index=False))
        else:
            print("  (None registered)")

        # 3. External Inputs Audit
        input_records = []
        for ext in self.column.external_inputs:
            target_name = getattr(ext.target_pop, "name", "Unknown")
            input_records.append({
                "External Input": ext.name,
                "Target Population": target_name,
                "Enabled": getattr(ext, "enabled", True),
                "Units Attached": len(ext)
            })

        df_inputs = pd.DataFrame(input_records)
        print("\n--- External Inputs ---")
        if not df_inputs.empty:
            print(df_inputs.to_string(index=False))
        else:
            print("  (None registered)")

        print(f"\nFinal GID counter: {getattr(self.column, 'next_gid', 'N/A')}")
        print(f"{'=' * 60}\n")

        return {
            "populations": df_pops,
            "connectivities": df_conns,
            "external_inputs": df_inputs
        }


if __name__ == "__main__":
    # Adjust import paths to match your structure
    from src.python_files.src01_setup.SimParameters01 import Parameters01
    from src.model.mod04_columns.OBColumn import OBColumn

    prm = Parameters01()

    # Scale down for rapid testing
    prm.NMCX, prm.NMCY = 3, 3
    prm.NGCIX, prm.NGCIY = 4, 4
    prm.ENABLE_GC_II = False
    prm.ENABLE_GC_III = False

    char = BaseColumnCharacterizer(
        column_class=OBColumn,
        prm=prm,
        neuron_files_dir="../../src/nrn",
        recompile=False,
        auto_build=True
    )

    char.verify_structure()