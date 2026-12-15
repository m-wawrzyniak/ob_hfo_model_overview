import json
from pathlib import Path


class SimConfig:
    """
    Manages filesystem layout, directory trees, and standard artifact paths
    for an individual simulation run.
    """
    def __init__(self, base_dir: str | Path, sim_name: str):
        self.sim_name = sim_name
        self.sim_root = Path(base_dir).resolve() / self.sim_name

        # Standard subdirectories
        self.data_dir = self.sim_root / "data"
        self.metadata_dir = self.sim_root / "metadata"
        self.vis_dir = self.sim_root / "visualizations"
        self.reports_dir = self.sim_root / "reports"

        # Standard file paths
        self.log_file = self.metadata_dir / "simulation.log"
        self.all_spikes_file = self.data_dir / "all_spike_times.csv"
        self.lfp_file = self.data_dir / "slfp_signal.csv"

    def construct_structure(self):
        """Creates the directory tree for this specific simulation."""
        for directory in [self.data_dir, self.metadata_dir, self.vis_dir, self.reports_dir]:
            directory.mkdir(parents=True, exist_ok=True)

    def save_snapshot(self):
        """Saves configured paths to metadata."""
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "sim_name": self.sim_name,
            "sim_root": str(self.sim_root),
            "data_dir": str(self.data_dir),
            "metadata_dir": str(self.metadata_dir),
            "vis_dir": str(self.vis_dir),
            "reports_dir": str(self.reports_dir),
            "log_file": str(self.log_file)
        }
        with open(self.metadata_dir / "config_snapshot.json", "w") as f:
            json.dump(snapshot, f, indent=4)