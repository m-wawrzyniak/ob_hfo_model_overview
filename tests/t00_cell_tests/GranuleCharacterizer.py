import numpy as np
import matplotlib.pyplot as plt
from neuron import h

from tests.t00_cell_tests.BaseCellCharacterizer import BaseCellCharacterizer
from src.model.mod00_cells.GC import Granule
from optimization.cell_optimization.opt2_empirical_measurement import _balance_leak_currents


class GranuleCharacterizer(BaseCellCharacterizer):
    """
    Type-specific characterization for Granule cells.
    Configures standard somatic protocols and provides methods for dynamic
    gemmule placement (cell.add_gemmule) and local spine electrophysiology.
    """

    def __init__(self, *args, gemmule_locs: list[float] | None = None, **kwargs):
        # List of normalized dendritic locations [0.0 to 1.0] where gemmules are attached
        self.gemmule_locs = gemmule_locs if gemmule_locs is not None else []
        super().__init__(*args, **kwargs)

    def _create_cell(self):
        """
        Overrides BaseCellCharacterizer._create_cell.
        Instantiates the Granule cell and attaches gemmules at self.gemmule_locs
        so that EVERY measurement (RMP, Rin, f-I, Rheobase, AP, gemmule tests)
        consistently reflects the exact same spine morphology.
        """
        self._apply_global_physics()
        cell = self.cell_class(gid=0, **self.cell_params)

        cell.attached_gemmules = []
        for pos in self.gemmule_locs:
            try:
                gemm_sec = cell.add_gemmule(location=pos)
            except TypeError:
                gemm_sec = cell.add_gemmule(pos)
            cell.attached_gemmules.append({"pos": pos, "sec": gemm_sec})

        return cell

    # =========================================================================
    # Gemmule-Specific Electrophysiology Methods
    # =========================================================================

    def measure_gemmule_attenuation(
        self,
        gemm_idx: int = 0,
        rest_v: float = -65.0,
        stim_amp: float = 0.05,
        stim_dur: float = 5.0,
        delay: float = 50.0,
        sim_time: float = 120.0,
    ):
        """
        Injects a current pulse into the head of the gemmule at attached_gemmules[gemm_idx]
        and measures forward voltage transfer (Gemmule -> Dendritic shaft -> Soma).
        """
        cell = self._create_cell()
        if not getattr(cell, "attached_gemmules", None):
            raise ValueError(f"[{self.cell_type_name}] Cannot measure gemmule attenuation: cell has no attached gemmules.")

        gemm_info = cell.attached_gemmules[gemm_idx]
        gemm_pos = gemm_info["pos"]
        gemm_sec = gemm_info["sec"]

        t_vec = h.Vector().record(h._ref_t)
        v_soma_vec = h.Vector().record(cell.soma(0.5)._ref_v)
        v_dend_vec = h.Vector().record(cell.dend(gemm_pos)._ref_v)
        v_gemm_vec = h.Vector().record(gemm_sec(0.5)._ref_v)

        iclamp = h.IClamp(gemm_sec(0.5))
        iclamp.delay = delay
        iclamp.dur = stim_dur
        iclamp.amp = stim_amp

        _balance_leak_currents(cell, rest_v)
        h.continuerun(sim_time)

        t_arr = np.array(t_vec)
        v_soma = np.array(v_soma_vec)
        v_dend = np.array(v_dend_vec)
        v_gemm = np.array(v_gemm_vec)

        base_idx = int((delay - 1) / h.dt)
        dv_gemm = float(np.max(v_gemm) - v_gemm[base_idx])
        dv_dend = float(np.max(v_dend) - v_dend[base_idx])
        dv_soma = float(np.max(v_soma) - v_soma[base_idx])
        attenuation_ratio = (dv_soma / dv_gemm) if dv_gemm != 0 else np.nan

        # Plotting
        plt.figure(figsize=(7, 5))
        plt.plot(t_arr, v_gemm, label=f"Gemmule Head (dV = {dv_gemm:.2f} mV)", color="crimson", lw=1.5)
        plt.plot(t_arr, v_dend, label=f"Dendrite @ {gemm_pos:.2f} (dV = {dv_dend:.2f} mV)", color="darkorange", lw=1.5)
        plt.plot(t_arr, v_soma, label=f"Soma (dV = {dv_soma:.2f} mV)", color="black", lw=1.5)

        title = (
            f"{self.cell_type_name} Voltage Transfer (Spine #{gemm_idx} @ pos={gemm_pos:.2f})\n"
            f"Transfer Ratio (Soma/Gemm): {attenuation_ratio:.3f}"
        )
        if self.param_str:
            title += f"\n{self.param_str}"
        plt.title(title, fontsize=10)
        plt.xlabel("Time (ms)")
        plt.ylabel("Voltage (mV)")
        plt.xlim(delay - 5, delay + stim_dur + 30)
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        out_path = self.save_dir / f"{self.cell_type_name}_Gemmule_{gemm_idx}_Attenuation.png"
        plt.savefig(out_path, dpi=150)
        plt.close()

        print(f"[{self.cell_type_name}] Gemmule #{gemm_idx} (@{gemm_pos:.2f}) | Gemm dV: {dv_gemm:.2f} mV | Soma dV: {dv_soma:.2f} mV | Transfer: {attenuation_ratio:.3f}")

        return {
            "gemm_idx": gemm_idx,
            "gemm_pos": gemm_pos,
            "dv_gemm_mV": dv_gemm,
            "dv_dend_mV": dv_dend,
            "dv_soma_mV": dv_soma,
            "transfer_ratio": attenuation_ratio,
        }

    def measure_gemmule_input_resistance(
        self,
        gemm_idx: int = 0,
        rest_v: float = -65.0,
        i_test: float = -0.002,
        delay: float = 100.0,
        dur: float = 200.0,
    ):
        """
        Measures the local input resistance directly inside the gemmule head.
        """
        cell = self._create_cell()
        if not getattr(cell, "attached_gemmules", None):
            raise ValueError(f"[{self.cell_type_name}] Cannot measure gemmule Rin: cell has no attached gemmules.")

        gemm_info = cell.attached_gemmules[gemm_idx]
        gemm_sec = gemm_info["sec"]
        gemm_pos = gemm_info["pos"]

        t_vec = h.Vector().record(h._ref_t)
        v_vec = h.Vector().record(gemm_sec(0.5)._ref_v)

        iclamp = h.IClamp(gemm_sec(0.5))
        iclamp.delay = delay
        iclamp.dur = dur
        iclamp.amp = i_test

        _balance_leak_currents(cell, rest_v)
        h.continuerun(delay + dur + 50)

        v_arr = np.array(v_vec)
        idx_base = int((delay - 5) / h.dt)
        idx_ss = int((delay + dur - 5) / h.dt)

        dv = v_arr[idx_ss] - v_arr[idx_base]
        rin_gemm = dv / i_test

        print(f"[{self.cell_type_name}] Gemmule #{gemm_idx} (@{gemm_pos:.2f}) Local Rin: {rin_gemm:.2f} MΩ")
        return rin_gemm

    # =========================================================================
    # Master Granule Suite
    # =========================================================================

    def run_validation_suite(self, prepulse_amp: float = 0.015, rmp=-71.2):
        """
        Executes the full validation suite.
        Because _create_cell() is overridden, RMP, Rin, f-I, spike threshold,
        and AP waveforms all evaluate the cell WITH the configured gemmule_locs.
        """
        print(f"--- Starting Validation Suite for {self.cell_type_name} (Gemmules: {self.gemmule_locs}) ---")

        # 1. Somatic Measurements (all include gemmules)
        rin, tau = self.measure_input_resistance(
            rest_v=rmp,
            test_currents_nA=(-0.005, -0.001, 0.001),
        )
        rheobase, thresh_v, spike_amp = self.measure_spike_threshold(
            rest_v=rmp,
            dvdt_thresh=15.0,
            rheobase_sim_time=800,
        )

        if not self.optimize_mode:
            fi_df, fi_gain = self.generate_fi_curve(
                currents_nA=np.arange(0.0, 1.6, 0.1),
                dur_ms=750,
            )

        ap_metrics = self.measure_action_potential(
            rest_v=rmp,
            prepulse_amp=prepulse_amp,
        )
        train_metrics = self.measure_ap_train_properties(
            rest_v=rmp,
            rheobase_nA=rheobase,
        )


        results = {
            "rmp": rmp,
            "rin": rin,
            "tau": tau,
            "rheobase": rheobase,
            "threshold_v": thresh_v,
            "spike_amp": spike_amp,
            "fwhm": ap_metrics["fwhm_ms"],
            "rise_slope": ap_metrics["rise_slope_mV_ms"],
            "fall_slope": ap_metrics["fall_slope_mV_ms"],
            "ahp_depth": ap_metrics["ahp_depth"],
            "ahp_period": ap_metrics["ahp_period_ms"],
            "rheobase_pA": train_metrics["rheobase_pA"],
            "rheobase_latency_ms": train_metrics["rheobase_latency_ms"],
            "peak_inst_rate_Hz": train_metrics["peak_inst_rate_Hz"],
            "fi_gain_50pA": train_metrics["fi_gain_50pA"],
            "cv_isi_20Hz": None,
        }

        if not self.optimize_mode:
            for idx in range(len(self.gemmule_locs)):
                pos = self.gemmule_locs[idx]
                g_att = self.measure_gemmule_attenuation(gemm_idx=idx, rest_v=rmp)
                g_rin = self.measure_gemmule_input_resistance(gemm_idx=idx, rest_v=rmp)

                results[f"gemm_{idx}_pos_{pos:.2f}_transfer_ratio"] = g_att["transfer_ratio"]
                results[f"gemm_{idx}_pos_{pos:.2f}_dv_gemm_mV"] = g_att["dv_gemm_mV"]
                results[f"gemm_{idx}_pos_{pos:.2f}_rin_Mohm"] = g_rin

            self.export_summary_csv(results)
            self.generate_parameter_report(save_to_file=True)
            print(f"--- Completed Validation Suite for {self.cell_type_name} ---")

        return results


if __name__ == "__main__":
    gc_custom_params = {
        'RM': 49136.269050,
        'Ra': 54.740480,
        'cm': 4.799970,
        'soma_nax': 0.033840,
        'soma_kdrmt': 0.033470,
        'soma_kamt': 0.024960,
        'soma_kM': 9.600000e-04,
        'dend_Icat': 3.900000e-04,
        'dend_Icapn': 2.900000e-04,
        'dend_Ican': 3.060000e-03,
        'dend_Ikca': 3.900000e-04,
    }
    gc_gemmules_loc = [0.2, 0.5, 0.8]

    char = GranuleCharacterizer(
        cell_class=Granule,
        save_dir="../../results/tests_results/cell_tests/optimized_gc_proposal_v1",
        neuron_files_dir="../../src/nrn",
        cell_params={},
        gemmule_locs=gc_gemmules_loc
    )
    char.run_validation_suite()