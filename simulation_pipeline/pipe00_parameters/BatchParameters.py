import itertools
import json
import logging
from collections.abc import Generator
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class BatchParameters:
    """
    Manages parameter spaces, grid sweeps, predefined experiment lists, and
    parameter exploration histories for multi-simulation batch runs.

    Supported modes:
      - "grid": Cartesian product over `param_bounds`
      - "list": Explicit sequence of named simulation configurations via `param_list`
    """

    def __init__(
        self,
        param_bounds: dict | None = None,
        param_list: list[dict] | None = None,
        mode: str | None = None,
    ):
        self.param_bounds = param_bounds or {}
        self.param_list = param_list or []
        self.history = []

        # Auto-infer mode if not explicitly passed
        if mode is None:
            self.mode = "list" if self.param_list else "grid"
        else:
            self.mode = mode

        if self.mode == "grid" and self.param_list:
            raise ValueError("Cannot pass 'param_list' when mode='grid'. Use mode='list' or omit mode.")
        if self.mode == "list" and self.param_bounds:
            raise ValueError("Cannot pass 'param_bounds' when mode='list'. Use mode='grid' or omit mode.")

        self._normalized_bounds = self._normalize_bounds(self.param_bounds)
        self._normalized_list = self._normalize_list(self.param_list)

    @staticmethod
    def _normalize_bounds(bounds: dict) -> dict:
        """
        Ensures all values in `param_bounds` are converted into iterable lists,
        converting NumPy ndarrays or scalar values to native Python lists.
        """
        normalized = {}
        for key, val in bounds.items():
            if isinstance(val, np.ndarray):
                normalized[key] = val.tolist()
            elif isinstance(val, (list, tuple)):
                normalized[key] = list(val)
            else:
                normalized[key] = [val]
        return normalized

    @staticmethod
    def _normalize_list(param_list: list[dict]) -> list[dict]:
        """
        Validates predefined simulation dicts and enforces unique simulation names.
        Expected dict keys:
          - "name": str (optional; defaults to 'sim_0000', 'sim_0001', ...)
          - "params" (or "custom_params"): dict of parameter overrides
          - "nominal_params": dict (optional per-simulation baseline override)
          - "column_inputs": dict[int, dict] (optional per-column RespirationInput configs)
        """
        normalized = []
        seen_names = set()

        for i, entry in enumerate(param_list):
            if not isinstance(entry, dict):
                raise TypeError(f"Each item in param_list must be a dict, got {type(entry).__name__}.")

            sim_name = entry.get("name") or f"sim_{i:04d}"
            if sim_name in seen_names:
                raise ValueError(f"Duplicate simulation name '{sim_name}' found in param_list.")
            seen_names.add(sim_name)

            overrides = entry.get("params") if "params" in entry else entry.get("custom_params", {})
            if overrides is None:
                overrides = {}
            if not isinstance(overrides, dict):
                raise TypeError(f"'params' for '{sim_name}' must be a dict, got {type(overrides).__name__}.")

            custom_nominal = entry.get("nominal_params")
            if custom_nominal is not None and not isinstance(custom_nominal, dict):
                raise TypeError(
                    f"'nominal_params' for '{sim_name}' must be a dict or None, "
                    f"got {type(custom_nominal).__name__}."
                )

            column_inputs = entry.get("column_inputs")
            if column_inputs is not None and not isinstance(column_inputs, dict):
                raise TypeError(
                    f"'column_inputs' for '{sim_name}' must be a dict or None, "
                    f"got {type(column_inputs).__name__}."
                )

            normalized.append({
                "name": str(sim_name),
                "params": dict(overrides),
                "nominal_params": dict(custom_nominal) if custom_nominal is not None else None,
                "column_inputs": dict(column_inputs) if column_inputs is not None else None,
            })

        return normalized

    @property
    def total_combinations(self) -> int:
        """Returns the total number of runs in the batch without exhausting generators."""
        if self.mode == "list":
            return len(self._normalized_list)
        if not self._normalized_bounds:
            return 0
        total = 1
        for val_list in self._normalized_bounds.values():
            total *= len(val_list)
        return total

    def __len__(self) -> int:
        return self.total_combinations

    def iter_runs(
        self, batch_name: str
    ) -> Generator[tuple[str, dict, dict | None, dict | None], None, None]:
        """
        Unified generator yielding:
          (sim_name, override_params, custom_nominal_params, column_inputs)
        for both 'grid' and 'list' modes.
        """
        if self.mode == "grid":
            if not self._normalized_bounds:
                yield f"{batch_name}_sim_0000", {}, None, None
                return

            keys = list(self._normalized_bounds.keys())
            values = list(self._normalized_bounds.values())
            for i, combination in enumerate(itertools.product(*values)):
                yield f"{batch_name}_sim_{i:04d}", dict(zip(keys, combination)), None, None

        elif self.mode == "list":
            for entry in self._normalized_list:
                yield (
                    entry["name"],
                    entry["params"],
                    entry["nominal_params"],
                    entry["column_inputs"],
                )

        elif self.mode == "dynamic":
            raise NotImplementedError("Dynamic mode is not yet implemented.")
        else:
            raise ValueError(f"Unknown exploration mode: '{self.mode}'")

    def suggest_next_params(self) -> Generator[dict, None, None]:
        """
        Backward-compatible generator yielding parameter override dicts only.
        """
        for _, override_params, _, _ in self.iter_runs(batch_name="batch"):
            yield override_params

    def update_history(self, params: dict, cost: float, **metadata):
        """Records the parameter set and evaluation cost for optimization tracking."""
        record = {
            "params": params,
            "cost": float(cost),
            **metadata,
        }
        self.history.append(record)

    def save_snapshot(self, output_dir: Path | str):
        """
        Dumps active parameter definitions (grid bounds or list entries) and
        search history into a clean JSON file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        target_path = output_dir / "batch_params_snapshot.json"

        def _sanitize(obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {str(k): _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_sanitize(v) for v in obj]
            return obj

        snapshot_data = {
            "mode": self.mode,
            "total_combinations": self.total_combinations,
            "param_bounds": _sanitize(self._normalized_bounds),
            "param_list": _sanitize(self._normalized_list),
            "history": _sanitize(self.history),
        }

        with open(target_path, "w") as f:
            json.dump(snapshot_data, f, indent=4)

        logger.info(f"[BatchParameters] Snapshot successfully written to: {target_path}")

    def __repr__(self) -> str:
        if self.mode == "list":
            names = [item["name"] for item in self._normalized_list]
            return f"<BatchParameters (mode='list', total_runs={len(names)}, runs={names})>"
        return (
            f"<BatchParameters (mode='{self.mode}', "
            f"varying_params={list(self.param_bounds.keys())}, "
            f"total_runs={self.total_combinations})>"
        )