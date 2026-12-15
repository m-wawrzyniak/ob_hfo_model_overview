import json
from pathlib import Path

# Adjust imports to your project module paths
from src.pipeline.pipe00_parameters.SimParamsMixin import SimParamsMixin
from  src.pipeline.pipe00_parameters.PopParamsMixin import PopParamsMixin
from src.pipeline.pipe00_parameters.CellParamsMixin import CellParamsMixin
from src.pipeline.pipe00_parameters.ConnParamsMixin import ConnParamsMixin
from src.pipeline.pipe00_parameters.ExtParamsMixin import ExtParamsMixin


class Parameters(
    SimParamsMixin,
    PopParamsMixin,
    CellParamsMixin,
    ConnParamsMixin,
    ExtParamsMixin
):
    """
    Unified parameters configuration class constructed via Modular Mixins.
    Guarantees flat variable access across the codebase while providing
    full isolation for parallel batch executions and dynamic updating.
    """

    def __init__(self, **kwargs):
        # 1. Apply any keyword argument overrides passed at instantiation[cite: 6]
        self.update(kwargs)

    def update(self, param_dict: dict):
        """
        Dynamically updates parameters from a flat dictionary.
        Safeguards @property descriptors from being overwritten by raw values.
        """
        if not param_dict:
            return

        for key, value in param_dict.items():
            # If the attribute is a dynamic property descriptor, bypass direct assignment[cite: 6]
            attr = getattr(self.__class__, key, None)
            if isinstance(attr, property):
                continue
            setattr(self, key, value) #[cite: 6]

    def save_snapshot(self, metadata_dir: Path):
        """
        Dumps all active parameters and dynamically evaluated @properties
        into a clean, serializable JSON snapshot for reproducibility[cite: 2, 6].
        """
        metadata_dir = Path(metadata_dir)
        metadata_dir.mkdir(parents=True, exist_ok=True) #[cite: 2, 4]

        snapshot = {}
        for key in dir(self):
            if not key.startswith('_') and key not in ('update', 'save_snapshot'):
                val = getattr(self, key)
                if isinstance(val, (int, float, str, list, bool, tuple)):
                    snapshot[key] = val #[cite: 6]

        with open(metadata_dir / "params_snapshot.json", "w") as f:
            json.dump(snapshot, f, indent=4) #[cite: 6]

    def __repr__(self) -> str:
        return f"<Parameters (LEN={self.LEN}um, SIM_TIME={self.SIM_TIME}ms, MC={self.NMCX}x{self.NMCY})>"