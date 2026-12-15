import gc
import logging
import sys
import traceback
from pathlib import Path
from neuron import h

from src.pipeline.pipe00_parameters.Parameters import Parameters
from src.pipeline.pipe01_setup.SimConfig import SimConfig
from src.pipeline.pipe01_setup.SimEnvi import SimEnvi
from src.pipeline.pipe02_recorder.Recorder import Recorder
from src.pipeline.pipe03_NWBhandler.NWBExporter import NWBExporter
from src.pipeline.pipe04_processor.Processor import Processor
from src.pipeline.pipe05_visualization.Visualizer import Visualizer
from src.pipeline.pipe06_reporter.Reporter import Reporter

from src.model.mod01_populations.BasePopulation import balance_and_initialize
from src.model.mod04_columns.OBColumn import OBColumn

logger = logging.getLogger(__name__)


class Runner:
    """
    Master orchestrator for single simulation runs.
    Coordinates environment compilation, network assembly, multi-population
    leak balancing, NEURON execution, NWB archiving, signal processing, and reporting.
    """

    def __init__(
        self,
        sim_name: str,
        envi_name: str = "OB_envi",
        base_dir: str | Path = "../../results/sim_results",
        neuron_files_dir: str | Path = "../nrn",
        mechanism_list: list | None = None,
        hoc_templates_list: list | None = None,
        custom_params: dict | None = None,
        column_inputs: dict[int, dict] | None = None,
    ):
        self.sim_name = sim_name
        self.base_dir = Path(base_dir).resolve()
        self.neuron_files_dir = Path(neuron_files_dir).resolve()
        self.envi_name = envi_name
        self.mechanism_list = mechanism_list
        self.hoc_templates_list = hoc_templates_list
        self.custom_params = custom_params or {}
        self.column_inputs = column_inputs

        # Core pipeline handles
        self.config = None
        self.params = None
        self.envi = None
        self.column = None
        self.recorder = None
        self.logger = None

    def _setup_logger(self):
        """Configures logger to output to both console and sim-specific log file."""
        self.logger = logging.getLogger(f"Runner_{self.sim_name}")
        self.logger.setLevel(logging.INFO)

        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        formatter = logging.Formatter(
            "%(asctime)s - [%(name)s] - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        fh = logging.FileHandler(self.config.log_file)
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

    def _setup_infrastructure(self):
        """Builds directory structure, initializes logging, and instantiates Parameters."""
        if not self.config:
            self.config = SimConfig(base_dir=self.base_dir, sim_name=self.sim_name)
            self.config.construct_structure()

        if not self.logger:
            self._setup_logger()

        self.logger.info(f"--- Infrastructure Initialized for: {self.sim_name} ---")

        if not self.params:
            self.params = Parameters(**self.custom_params)

    def _setup_environment(self, recompile: bool = False):
        """Prepares NEURON compilation, loads mechanisms, and saves configuration snapshots."""
        self.logger.info("--- Setting up NEURON Environment ---")
        self.envi = SimEnvi(
            neuron_files_dir=self.neuron_files_dir,
            envi_name=self.envi_name,
            mechanism_list=self.mechanism_list,
            hoc_templates_list=self.hoc_templates_list,
            celsius=self.params.celsius,
            dt=self.params.dt,
        )
        self.envi.prepare_environment(recompile=recompile)

        # Snapshot parameters, filesystem paths, and environment settings
        self.envi.save_snapshot(self.config.metadata_dir)
        self.config.save_snapshot()
        self.params.save_snapshot(self.config.metadata_dir)
        self.logger.info("Configuration snapshots successfully saved to metadata.")

    def _collect_vrest_map(self) -> dict:
        """Collects {cell: target_vrest} across all biophysical populations in the column."""
        vrest_map = {}
        for pop in self.column.populations.values():
            vrest_map.update(pop.get_vrest_map())
        return vrest_map

    def _release_simulation_memory(self):
        """Releases NEURON column, recorder vectors, and LFP matrices before downstream stages."""
        self.recorder = None
        self.column = None
        gc.collect()

    def _execute_simulation(self):
        """Assembles the OB column, balances leak currents, runs NEURON, and exports to NWB."""
        self.logger.info(f"--- Building Network Column: {self.sim_name} ---")
        extracted_data = None

        try:
            # 1. Assemble network architecture (populations, gemmules, synapses, inputs)
            self.column = OBColumn(self.params, column_inputs=self.column_inputs)
            self.column.build_column()

            # 2. Attach in-memory NEURON recordings
            self.logger.info("Attaching recording vectors...")
            self.recorder = Recorder(self.column, self.params)
            self.recorder.setup_recordings()

            # 3. Analytically balance e_pas per cell at its own target V_rest and initialize NEURON
            vrest_map = self._collect_vrest_map()
            self.logger.info(
                f"Balancing leak currents and initializing {len(vrest_map)} biophysical cells..."
            )
            balance_and_initialize(vrest_map)

            # 4. Run NEURON simulation loop (do NOT call h.finitialize() again)
            sim_time = self.params.SIM_TIME
            self.logger.info(
                f"Running NEURON simulation: {sim_time} ms (dt={self.params.dt} ms)..."
            )
            dt_chunk = max(10.0, sim_time / 10.0)

            while h.t < (sim_time - (h.dt / 2.0)):
                h.continuerun(min(h.t + dt_chunk, sim_time))
                self.logger.info(f"\t t = {h.t:.1f} / {sim_time:.1f} ms")

            self.logger.info("NEURON integration loop completed.")

            # 5. Extract data and serialize directly into NWB
            self.logger.info("Extracting in-memory traces and serializing to NWB...")
            extracted_data = self.recorder.extract()

            exporter = NWBExporter(self.config, self.params)
            nwb_path = exporter.export(extracted_data)
            self.logger.info(f"Primary raw simulation data exported to {nwb_path}")

        finally:
            del extracted_data
            self._release_simulation_memory()

    def _process_data(self):
        """Executes post-processing (sLFP, Welch PSD, firing rates) and appends to NWB."""
        self.logger.info(f"--- Signal Processing: {self.sim_name} ---")
        processor = Processor(self.config, self.params)
        processor.main_process()
        gc.collect()

    def _visualize(self):
        """Generates all figures (sLFP, PSD, rasters, Plotly interactive traces) from NWB."""
        self.logger.info(f"--- Visualizations: {self.sim_name} ---")
        visualizer = Visualizer(self.config, self.params)
        visualizer.main_visualize()
        gc.collect()

    def _report(self):
        """Compiles parameter snapshots, analysis tables, and figures into a PDF report."""
        self.logger.info(f"--- Report Generation: {self.sim_name} ---")
        reporter = Reporter(self.config, self.params)
        reporter.generate_report()

    def _results_exist(self) -> bool:
        """Verifies if the NWB dataset already exists in the data directory."""
        if not self.config:
            self.config = SimConfig(base_dir=self.base_dir, sim_name=self.sim_name)
        nwb_path = self.config.data_dir / "simulation.nwb"
        return nwb_path.exists()

    def main_run(
        self,
        run_simulation: bool = True,
        force_overwrite: bool = False,
        run_processing: bool = True,
        run_visualization: bool = True,
        run_reporting: bool = True,
        recompile: bool = False,
    ) -> bool:
        """
        Main pipeline orchestrator. Returns True on success, False on failure.
        Fully compatible with ProcessPoolExecutor batch runners.
        """
        try:
            # 1. Infrastructure (Config, Logger, Parameters)
            self._setup_infrastructure()

            # 2. Simulation Block
            if run_simulation:
                if not force_overwrite and self._results_exist():
                    self.logger.info(
                        f"=== SKIPPING SIMULATION: '{self.sim_name}' already exists. ==="
                    )
                else:
                    self._setup_environment(recompile=recompile)
                    self._execute_simulation()
            else:
                self.logger.info("=== SIMULATION SKIPPED (Manual Override) ===")

            # 3. Post-Processing Block
            if run_processing:
                self._process_data()

            # 4. Visualization Block
            if run_visualization:
                self._visualize()

            # 5. Reporting Block
            if run_reporting:
                self._report()

            self.logger.info(f"=== SUCCESS: {self.sim_name} completed entirely. ===")
            return True

        except Exception as e:
            error_msg = f"=== FAILED: {self.sim_name} encountered an error: {str(e)} ==="
            if self.logger:
                self.logger.error(error_msg)
                self.logger.error(traceback.format_exc())
            else:
                print(error_msg)
                traceback.print_exc()
            return False