import shutil
import subprocess
from pathlib import Path
from neuron import h
import numpy as np
import pandas as pd


class BasePopulationCharacterizer:
    """
    Base characterization and validation suite for cell populations.
    Ensures NEURON mechanisms are loaded, instantiates the population,
    and provides foundational verification methods (cell counts and distance matrices).
    """
    _loaded_dlls = set()
    _loaded_hocs = set()

    def __init__(
        self,
        population_class,
        prm,
        neuron_files_dir: str | Path | None = None,
        envi_name: str = "validation_env",
        start_gid: int = 0,
        recompile: bool = False,
        **pop_kwargs
    ):
        self.population_class = population_class
        self.prm = prm
        self.start_gid = start_gid
        self.pop_kwargs = pop_kwargs
        self.max_len = getattr(prm, "LEN", 1000.0)

        # 1. Environment & Mechanism Setup (if mechanisms path provided)
        if neuron_files_dir is not None:
            self.neuron_files_dir = Path(neuron_files_dir).resolve()
            self._setup_neuron_environment(envi_name=envi_name, recompile=recompile)
        else:
            h.load_file("stdrun.hoc")

        # 2. Instantiate Population
        self.population = self._create_population()

    def _setup_neuron_environment(self, envi_name: str, recompile: bool = False):
        """Loads required compiled mechanisms and auxiliary HOC rate tables."""
        h.load_file("stdrun.hoc")

        base_mech_dir = self.neuron_files_dir / "base_mechanisms"
        base_temp_dir = self.neuron_files_dir / "base_templates"
        envi_dir = self.neuron_files_dir / envi_name
        dll_path = envi_dir / "x86_64" / "libnrnmech.so"

        if recompile or not dll_path.exists():
            envi_dir.mkdir(parents=True, exist_ok=True)
            for mod_path in base_mech_dir.glob("*.mod"):
                shutil.copy(mod_path, envi_dir / mod_path.name)
            subprocess.run(["nrnivmodl"], cwd=envi_dir, check=True)
            for mod_path in envi_dir.glob("*.mod"):
                mod_path.unlink()

        if dll_path.exists() and str(dll_path) not in BasePopulationCharacterizer._loaded_dlls:
            h.nrn_load_dll(str(dll_path))
            BasePopulationCharacterizer._loaded_dlls.add(str(dll_path))

        tabchannels_path = base_temp_dir / "tabchannels.hoc"
        if tabchannels_path.exists() and "tabchannels.hoc" not in BasePopulationCharacterizer._loaded_hocs:
            h.load_file(str(tabchannels_path))
            BasePopulationCharacterizer._loaded_hocs.add("tabchannels.hoc")

    def _create_population(self):
        """Instantiates the specified population with parameters."""
        return self.population_class(self.prm, start_gid=self.start_gid, **self.pop_kwargs)

    def count_cells(self) -> int:
        """
        Verifies population construction size and dimension consistency.
        """
        total_cells = len(self.population)
        grid_rows = len(self.population.grid)
        grid_cols = len(self.population.grid[0]) if grid_rows > 0 else 0

        print(f"\n[{self.population.name}] Population Count Verification:")
        print(f"  - Configured Dimensions: nx={self.population.nx}, ny={self.population.ny}")
        print(f"  - Grid Dimensions: {grid_rows} rows x {grid_cols} cols")
        print(f"  - Total Flattened Cells: {total_cells}")
        print(f"  - Start GID: {self.population.start_gid} | Next Available GID: {self.population.next_gid}")

        return total_cells

    def print_distance_matrix_from_origin(self, origin_idx: tuple[int, int] = (0, 0)) -> pd.DataFrame:
        """
        Computes and prints the 2D toroidal distance matrix (in um)
        from cell [0, 0] (or specified origin) to all other cells in the population grid.
        """
        nx, ny = self.population.nx, self.population.ny
        if nx == 0 or ny == 0:
            print(f"[{self.population.name}] Population is empty or disabled.")
            return pd.DataFrame()

        origin_pos = self.population.get_pos(*origin_idx)
        dist_matrix = np.zeros((nx, ny))

        for i in range(nx):
            for j in range(ny):
                cell_pos = self.population.get_pos(i, j)
                dist_matrix[i, j] = self.population.torus_dist(origin_pos, cell_pos, max_len=self.max_len)

        df = pd.DataFrame(
            dist_matrix,
            index=[f"x_{i}" for i in range(nx)],
            columns=[f"y_{j}" for j in range(ny)]
        )

        print(f"\n[{self.population.name}] Toroidal Distance Matrix from Cell {origin_idx} at {origin_pos} µm (Box: {self.max_len} µm):")
        print(df.round(2).to_string())

        return df


if __name__ == "__main__":
    from src.python_files.src01_setup.SimParameters01 import Parameters01
    from src.model.mod01_populations.MC_pop import MCPopulation

    prm = Parameters01()
    char = BasePopulationCharacterizer(
        population_class=MCPopulation,
        prm=prm,
        neuron_files_dir="../../src/nrn"
    )

    char.count_cells()
    char.print_distance_matrix_from_origin(origin_idx=(0, 0))