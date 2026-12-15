import concurrent.futures
import logging
from pathlib import Path
import sys
import traceback

from src.pipeline.pipe00_parameters.BatchParameters import BatchParameters
from src.pipeline.pipe01_setup.BatchConfig import BatchConfig
from src.pipeline.pipe01_setup.SimEnvi import SimEnvi
from src.pipeline.pipe04_processor.BatchProcessor import BatchProcessor
from src.pipeline.pipe05_visualization.BatchVisualizer import BatchVisualizer
from src.pipeline.pipe06_reporter.BatchReporter import BatchReporter
from src.executables.Runner import Runner

logger = logging.getLogger(__name__)


def _batch_worker(task_payload: dict) -> tuple[str, bool]:
    """
    Top-level worker function executed in an isolated process by ProcessPoolExecutor.
    Instantiates Runner and invokes main_run with the requested pipeline flags.
    """
    sim_name = task_payload["runner_kwargs"]["sim_name"]
    try:
        runner = Runner(**task_payload["runner_kwargs"])
        success = runner.main_run(**task_payload["run_flags"])
        return sim_name, success
    except Exception as e:
        print(f"\nCRITICAL FAILURE IN WORKER [{sim_name}]: {str(e)}")
        traceback.print_exc()
        return sim_name, False


class BatchRunner:
    """
    Master orchestrator for multi-simulation parameter sweeps and predefined list batches.

    Supports both:
      - `param_bounds`: Cartesian grid sweeps
      - `param_list`: Predefined list of named simulation dictionaries (with optional
        per-run `nominal_params` and `column_inputs`)

    Supports decoupled execution modes:
      1. Full run: Simulations + Individual Vis + Batch Vis
      2. Visualization only: Regenerate Individual Vis + Batch Vis (skipping simulation)
      3. Batch visualization only: Regenerate only aggregate plots/dashboards (skipping workers)
    """

    def __init__(
        self,
        batch_name: str,
        nominal_params: dict | None = None,
        param_bounds: dict | None = None,
        param_list: list[dict] | None = None,
        column_inputs: dict[int, dict] | None = None,
        mode: str | None = None,
        envi_name: str = "OB_envi",
        mechanism_list: list | None = None,
        hoc_templates_list: list | None = None,
        batch_root: str | Path = "../../results/batch_results",
        neuron_files_dir: str | Path = "../nrn",
    ):
        self.batch_name = batch_name
        self.batch_root = Path(batch_root).resolve()
        self.neuron_files_dir = Path(neuron_files_dir).resolve()
        self.envi_name = envi_name
        self.mechanism_list = mechanism_list
        self.hoc_templates_list = hoc_templates_list

        self.nominal_params = nominal_params or {}
        self.param_bounds = param_bounds or {}
        self.param_list = param_list or []
        self.column_inputs = column_inputs

        # Core batch pipeline handles
        self.config = BatchConfig(batch_root=self.batch_root, batch_name=self.batch_name)
        self.params = BatchParameters(
            param_bounds=self.param_bounds,
            param_list=self.param_list,
            mode=mode,
        )
        self.logger = None

    def _setup_batch_infrastructure(self):
        """Builds directory hierarchy and initializes batch-level logging."""
        self.config.construct_structure()

        self.logger = logging.getLogger(f"Batch_{self.batch_name}")
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s - [BATCH] - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            fh = logging.FileHandler(self.config.log_file)
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)

            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(formatter)
            self.logger.addHandler(sh)

        self.logger.info(
            f"=== Initialized Batch Infrastructure: {self.batch_name} "
            f"(mode='{self.params.mode}', runs={len(self.params)}) ==="
        )

    def _precompile_environment(self, recompile: bool = False):
        """
        Pre-compiles NEURON mechanisms on the main process once before launching
        parallel workers to prevent filesystem race conditions.
        """
        self.logger.info("Pre-compiling shared NEURON environment...")
        shared_envi = SimEnvi(
            neuron_files_dir=self.neuron_files_dir,
            envi_name=self.envi_name,
            mechanism_list=self.mechanism_list,
            hoc_templates_list=self.hoc_templates_list,
        )
        shared_envi.prepare_environment(recompile=recompile)
        self.logger.info("Shared environment verified and compiled.")

    def _dispatch_worker_tasks(
        self,
        run_simulation: bool,
        run_individual_vis: bool,
        run_individual_rep: bool,
        force_overwrite: bool,
        max_workers: int | None,
        recompile: bool,
    ):
        """Builds simulation parameter sets and distributes execution across the worker pool."""
        runs = list(self.params.iter_runs(self.batch_name))
        total_runs = len(runs)
        self.logger.info(f"Total simulations scheduled ({self.params.mode} mode): {total_runs}")

        if total_runs == 0:
            self.logger.warning("No simulations found to dispatch.")
            return

        tasks = []
        for sim_name, override_params, custom_nominal, run_col_inputs in runs:
            effective_col_inputs = run_col_inputs if run_col_inputs is not None else self.column_inputs

            # If simulating, mark initial status as pending
            if run_simulation:
                status_params = dict(override_params)
                if effective_col_inputs is not None:
                    status_params["column_inputs"] = effective_col_inputs
                self.config.update_sim_status(sim_name, "pending", params=status_params)

            base_params = custom_nominal if custom_nominal is not None else self.nominal_params
            merged_params = base_params.copy()
            merged_params.update(override_params)

            task_payload = {
                "runner_kwargs": {
                    "sim_name": sim_name,
                    "envi_name": self.envi_name,
                    "mechanism_list": self.mechanism_list,
                    "hoc_templates_list": self.hoc_templates_list,
                    "base_dir": str(self.config.ind_results),
                    "neuron_files_dir": self.neuron_files_dir,
                    "custom_params": merged_params,
                    "column_inputs": effective_col_inputs,
                },
                "run_flags": {
                    "run_simulation": run_simulation,
                    "force_overwrite": force_overwrite,
                    "run_processing": run_simulation,
                    "run_visualization": run_individual_vis,
                    "run_reporting": run_individual_rep,
                    "recompile": recompile,
                },
            }
            tasks.append(task_payload)

        action_label = "Running Simulations & Processing" if run_simulation else "Generating Individual Visualizations"
        self.logger.info(f"Spinning up process pool with {max_workers or 'all available'} cores for: {action_label}...")

        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_batch_worker, task): task["runner_kwargs"]["sim_name"]
                for task in tasks
            }

            completed_count = 0
            for future in concurrent.futures.as_completed(futures):
                sim_name, success = future.result()
                completed_count += 1

                if success:
                    if run_simulation:
                        self.config.update_sim_status(sim_name, "complete")
                    self.logger.info(f"[{completed_count}/{total_runs}] --- {sim_name} Finished Successfully ---")
                else:
                    if run_simulation:
                        self.config.update_sim_status(sim_name, "failed")
                    self.logger.error(f"[{completed_count}/{total_runs}] --- {sim_name} FAILED ---")

        self.logger.info("Worker pool execution finished.")

    def _run_batch_processing(self):
        """Aggregates summary metrics across all completed simulation NWB files."""
        self.logger.info("--- Starting Aggregate Batch Processing ---")
        processor = BatchProcessor(self.config)
        processor.main_process()
        self.logger.info("--- Aggregate Batch Processing Complete ---")

    def _run_batch_visualization(self, color_metric: str, size_metric: str | None, freq_band_limit: tuple | None):
        """Generates interactive 3D scatter plots and the multi-slider PSD dashboards."""
        self.logger.info("--- Starting Aggregate Batch Visualizations ---")
        visualizer = BatchVisualizer(self.config, parameters=self.params)
        visualizer.main_visualize(
            color_metric=color_metric,
            size_metric=size_metric,
            freq_band_limit=freq_band_limit,
        )
        self.logger.info("--- Aggregate Batch Visualizations Complete ---")

    def _run_batch_reporting(self):
        """Compiles the aggregate PDF report."""
        self.logger.info("--- Starting Aggregate Batch Reporting ---")
        if self.params.mode == "grid":
            effective_bounds = self.param_bounds
        else:
            varied_keys = {k for entry in self.params._normalized_list for k in entry["params"]}
            if any(entry["column_inputs"] is not None for entry in self.params._normalized_list):
                varied_keys.add("column_inputs")
            effective_bounds = {k: ["list_override"] for k in varied_keys}

        reporter = BatchReporter(
            config=self.config,
            nominal_params=self.nominal_params,
            param_bounds=effective_bounds,
            batch_name=self.batch_name,
        )
        reporter.generate_report()
        self.logger.info("--- Aggregate Batch Reporting Complete ---")

    # =========================================================================
    # MASTER EXECUTION PIPELINE
    # =========================================================================
    def main_run(
        self,
        run_simulation: bool = True,
        run_individual_vis: bool = True,
        run_batch_vis: bool = True,
        run_individual_rep: bool = True,
        run_batch_rep: bool = True,
        force_overwrite: bool = False,
        max_workers: int | None = None,
        recompile: bool = False,
        color_metric: str = "peak_freq_hz",
        size_metric: str | None = "abs_pwr_Total",
        freq_band_limit: tuple | None = None,
    ) -> bool:
        """
        Main execution controller. Configure the boolean flags to control execution scope.
        """
        try:
            # 1. Initialize filesystem and logger
            self._setup_batch_infrastructure()

            # 2. Worker Execution Block (Simulation and/or Individual Visualizations)
            if run_simulation:
                self._precompile_environment(recompile=recompile)
                self._dispatch_worker_tasks(
                    run_simulation=True,
                    run_individual_vis=run_individual_vis,
                    run_individual_rep=run_individual_rep,
                    force_overwrite=force_overwrite,
                    max_workers=max_workers,
                    recompile=recompile,
                )
            elif run_individual_vis or run_individual_rep:
                self.logger.info("=== SIMULATION SKIPPED: Re-generating Individual Visualizations/Reports only ===")
                self._dispatch_worker_tasks(
                    run_simulation=False,
                    run_individual_vis=run_individual_vis,
                    run_individual_rep=run_individual_rep,
                    force_overwrite=False,
                    max_workers=max_workers,
                    recompile=False,
                )
            else:
                self.logger.info("=== INDIVIDUAL WORKERS SKIPPED: Focusing exclusively on aggregate batch outputs ===")

            # 3. Batch Aggregation & Master Visualizations
            self._run_batch_processing()

            if run_batch_vis:
                self._run_batch_visualization(
                    color_metric=color_metric,
                    size_metric=size_metric,
                    freq_band_limit=freq_band_limit,
                )

            # 4. Master Batch PDF Report
            if run_batch_rep:
                self._run_batch_reporting()

            # 5. Save parameter snapshot
            self.params.save_snapshot(self.config.agg_metadata_dir)
            self.logger.info(f"=== SUCCESS: Batch '{self.batch_name}' completed. ===")
            return True

        except Exception as e:
            error_msg = f"=== FAILED: Batch '{self.batch_name}' encountered an error: {str(e)} ==="
            if getattr(self, "logger", None):
                self.logger.error(error_msg)
                self.logger.error(traceback.format_exc())
            else:
                print(error_msg)
                traceback.print_exc()
            return False