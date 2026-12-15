import json
import logging
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class BatchConfig:
    """
    Manages filesystem layout, directory trees, simulation status tracking,
    and artifact paths for multi-simulation batch runs.
    """

    def __init__(self, batch_root: str | Path, batch_name: str):
        self.batch_name = batch_name
        self.batch_dir = Path(batch_root).resolve() / self.batch_name

        # Top-level batch separation directories
        self.agg_results = self.batch_dir / "agg_results"
        self.ind_results = self.batch_dir / "ind_results"
        self.status_file = self.batch_dir / "batch_status.json"

        # Standard subdirectories inside agg_results
        self.agg_data_dir = self.agg_results / "data"
        self.agg_metadata_dir = self.agg_results / "metadata"
        self.agg_vis_dir = self.agg_results / "visualizations"
        self.agg_reports_dir = self.agg_results / "reports"
        self.log_file = self.agg_metadata_dir / "log.txt"

    def construct_structure(self):
        """Creates batch-level directory trees and initializes the status tracking JSON."""
        for directory in [
            self.ind_results,
            self.agg_results,
            self.agg_data_dir,
            self.agg_metadata_dir,
            self.agg_vis_dir,
            self.agg_reports_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

        if not self.status_file.exists():
            self._write_status({})

    @staticmethod
    def _sanitize(obj):
        """Converts NumPy scalars and arrays to native Python types for clean JSON dumping."""
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: BatchConfig._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [BatchConfig._sanitize(v) for v in obj]
        return obj

    def _write_status(self, status_dict: dict):
        """Writes the batch status dictionary atomically to avoid partial read corruption."""
        sanitized = self._sanitize(status_dict)
        temp_file = self.batch_dir / f"{self.status_file.name}.tmp"
        with open(temp_file, "w") as f:
            json.dump(sanitized, f, indent=4)
        temp_file.replace(self.status_file)

    def load_status(self) -> dict:
        """Loads and returns the batch execution tracker dictionary."""
        if self.status_file.exists():
            try:
                with open(self.status_file, "r") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                logger.warning(f"Could not read {self.status_file}, attempting retry...")
        return {}

    def update_sim_status(self, sim_name: str, status: str, params: dict | None = None):
        """
        Updates the status ('pending', 'complete', 'failed') and custom parameters
        for an individual simulation run.
        """
        current_status = self.load_status()

        if sim_name not in current_status:
            current_status[sim_name] = {}

        current_status[sim_name]["status"] = status

        if params is not None:
            current_status[sim_name]["params"] = params

        self._write_status(current_status)

    def get_completed_sims(self) -> list[str]:
        """Returns a list of all simulation names marked as 'complete' in the status tracker."""
        status_dict = self.load_status()
        return [
            sim_name
            for sim_name, info in status_dict.items()
            if info.get("status") == "complete"
        ]

    def get_failed_sims(self) -> list[str]:
        """Returns a list of all simulation names marked as 'failed' in the status tracker."""
        status_dict = self.load_status()
        return [
            sim_name
            for sim_name, info in status_dict.items()
            if info.get("status") == "failed"
        ]

    def get_sim_nwb_path(self, sim_name: str, nwb_filename: str = "simulation.nwb") -> Path:
        """Helper pointing directly to the individual simulation NWB file."""
        return self.ind_results / sim_name / "data" / nwb_filename

    def save_snapshot(self):
        """Serializes batch directory configuration to metadata for reproducibility."""
        self.agg_metadata_dir.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "batch_name": self.batch_name,
            "batch_dir": str(self.batch_dir),
            "ind_results": str(self.ind_results),
            "agg_results": str(self.agg_results),
            "agg_data_dir": str(self.agg_data_dir),
            "agg_metadata_dir": str(self.agg_metadata_dir),
            "agg_vis_dir": str(self.agg_vis_dir),
            "agg_reports_dir": str(self.agg_reports_dir),
            "status_file": str(self.status_file),
            "log_file": str(self.log_file),
        }
        with open(self.agg_metadata_dir / "batch_config_snapshot.json", "w") as f:
            json.dump(snapshot, f, indent=4)