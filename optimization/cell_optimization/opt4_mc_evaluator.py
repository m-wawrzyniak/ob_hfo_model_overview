import bluepyopt as bpop
import numpy as np

import optimization_config as c
from opt3_mc_emp_measurement import measure_mc_empirical_properties

_eval_counter = None
_total_evals = 0

def init_eval_pool(counter, total_evals):
    """Initializes global shared memory objects in each worker process without pickling them."""
    global _eval_counter, _total_evals
    _eval_counter = counter
    _total_evals = total_evals

class MitralEvaluator(bpop.evaluators.Evaluator):

    def __init__(self, targets, tracker_path):
        super(MitralEvaluator, self).__init__()
        self.targets = targets
        self.tracker_path = tracker_path

        self.weight_map = c.MC_EVAL_WEIGHTS
        self.params = [bpop.parameters.Parameter(name=key, bounds=val) for key,val in c.MC_PARAM_BOUNDS.items()]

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

            if current % c.OFFSPRING_SIZE == 0:
                pct = (current / _total_evals) * 100 if _total_evals > 0 else 0
                print(f"[Run Progress] {current}/{_total_evals} ({pct:.1f}%)")

        param_dict = dict(zip([p.name for p in self.params], param_values))

        fitness_scores = []
        feat_values = []
        z_scores = []
        total_fitness = 0.0

        try:
            extracted_metrics = measure_mc_empirical_properties(
                param_dict,
                v_rest=c.MC_TARGET_VREST,
                visualize=False
            )
            for key, mean, std, f_class in self.active_targets:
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


