import bluepyopt as bpop
import numpy as np

import optimization_config as c
from opt7_gc_emp_measurement import measure_gc_empirical_properties

_eval_counter = None
_total_evals = 0


def init_eval_pool(counter, total_evals):
    """Initializes global shared memory objects in each worker process without pickling them."""
    global _eval_counter, _total_evals
    _eval_counter = counter
    _total_evals = total_evals


class GranuleEvaluator(bpop.evaluators.Evaluator):
    def __init__(self, targets, tracker_path):
        super(GranuleEvaluator, self).__init__()
        self.targets = targets
        self.tracker_path = tracker_path

        # Use GC-specific weight mapping and parameter bounds from config
        self.weight_map = getattr(c, "GC_EVAL_WEIGHTS", {1: 1.0, 2: 0.5, 3: 0.2})
        param_bounds = getattr(c, "GC_PARAM_BOUNDS", {
            "RM": [20e3, 60e3],
            "Ra": [50.0, 150.0],
            "cm": [1.2, 2.5],
            "soma_nax": [25e-3, 100e-3],
            "soma_kdrmt": [10e-3, 40e-3],
            "soma_kamt": [10e-3, 40e-3],
            "soma_kM": [0.25e-3, 1.0e-3],
            "dend_Icat": [0.05e-3, 0.25e-3],
            "dend_Icapn": [0.1e-3, 0.5e-3],
            "dend_Ican": [0.5e-3, 2.5e-3],
            "dend_Ikca": [0.25e-3, 1.25e-3],
        })

        self.params = [
            bpop.parameters.Parameter(name=key, bounds=val)
            for key, val in param_bounds.items()
        ]

        # Extract active objectives (filter out class 0 features)
        self.objectives = []
        self.active_targets = []
        for key, (mean, std, unit, f_class) in self.targets.items():
            if f_class > 0:
                self.objectives.append(bpop.objectives.Objective(key))
                self.active_targets.append((key, mean, std, f_class))

    def evaluate_with_lists(self, param_values):
        # Safely reference the worker-level inherited counter
        global _eval_counter, _total_evals
        current = 0
        if _eval_counter is not None:
            with _eval_counter.get_lock():
                _eval_counter.value += 1
                current = _eval_counter.value

            offspring_size = getattr(c, "GC_OFFSPRING_SIZE", getattr(c, "OFFSPRING_SIZE", 20))
            if current % offspring_size == 0:
                pct = (current / _total_evals) * 100 if _total_evals > 0 else 0
                print(f"[GC Run Progress] {current}/{_total_evals} ({pct:.1f}%)")

        param_dict = dict(zip([p.name for p in self.params], param_values))

        fitness_scores = []
        feat_values = []
        z_scores = []
        total_fitness = 0.0

        target_vrest = getattr(c, "GC_TARGET_VREST", -71.2)

        try:
            extracted_metrics = measure_gc_empirical_properties(
                param_dict,
                v_rest=target_vrest,
                visualize=False,
            )

            for key, mean, std, f_class in self.active_targets:
                # Key alias guard: accommodates both 'del_theobase' and 'del_rheobase'
                if key == "del_theobase" and "del_theobase" not in extracted_metrics:
                    sim_val = extracted_metrics.get("del_rheobase", np.nan)
                elif key == "del_rheobase" and "del_rheobase" not in extracted_metrics:
                    sim_val = extracted_metrics.get("del_theobase", np.nan)
                else:
                    sim_val = extracted_metrics.get(key, np.nan)

                weight = self.weight_map.get(f_class, 0.0)

                if np.isnan(sim_val):
                    score = 250.0
                else:
                    score = (abs(sim_val - mean) / std) * weight

                fitness_scores.append(score)
                feat_values.append(f"{sim_val:.5f}")
                z_scores.append(f"{score:.5f}")
                total_fitness += score

        except Exception:
            fitness_scores = [250.0] * len(self.objectives)
            feat_values = ["NaN"] * len(self.objectives)
            z_scores = ["250.0"] * len(self.objectives)
            total_fitness = 250.0 * len(self.objectives)

        row = [str(current)] + [f"{v:.5f}" for v in param_values] + feat_values + z_scores + [f"{total_fitness:.5f}"]
        row_str = ",".join(row) + "\n"
        with open(self.tracker_path, "a") as f:
            f.write(row_str)

        return fitness_scores

    def init_simulator_and_evaluate_with_lists(self, param_values):
        return self.evaluate_with_lists(param_values)