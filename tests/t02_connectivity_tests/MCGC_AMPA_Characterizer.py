import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import matplotlib.pyplot as plt
import numpy as np
import plotly.colors as pcolors
import plotly.graph_objects as go
from neuron import h
from plotly.subplots import make_subplots

from tests.t02_connectivity_tests.BaseSynapseCharacterizer import BaseSynapseCharacterizer
from src.model.mod00_cells.MC_branched import Mitral
from src.model.mod00_cells.GC import Granule
from conn00_helpers import balance_and_initialize
import connectivity_test_config as c

logger = logging.getLogger(__name__)


class MCGCAmpaCharacterizer(BaseSynapseCharacterizer):
    """
    Validation characterizer for an isolated MC -> GC forward AMPA synapse.

    Supports:
      1. Single-run multi-pulse protocols (run).
      2. MC lateral dendrite attenuation sweeps (run_spatial_attenuation_sweep).
      3. GC gemmule apical position sweeps (run_gc_spatial_attenuation_sweep).
    """

    def __init__(
        self,
        save_dir: Union[str, Path],
        neuron_files_dir: Union[str, Path],
        envi_name: str = c.NRN_ENVI_NAME,
        syn_params: Optional[Dict[str, Any]] = c.AMPA_PARAMS,
        mc_dend_pos: float = c.MC_DDT_POS,
        gc_apic_pos: float = c.GC_DDT_POS,
        stim_target: str = c.AMPA_STIM_SEC,
        stim_dend_pos: float = 0.0,
        mc_params: Optional[Dict[str, Any]] = c.MC_PARAMS,
        gc_params: Optional[Dict[str, Any]] = c.GC_PARAMS,
        mc_vinit: float = c.MC_TARGET_VREST,
        gc_vinit: float = c.GC_TARGET_VREST,
        celsius: float = c.SIM_TEMP,
        dt: float = c.SIM_DT,
        recompile: bool = False,
    ):
        super().__init__(
            save_dir=save_dir,
            neuron_files_dir=neuron_files_dir,
            envi_name=envi_name,
            celsius=celsius,
            dt=dt,
            recompile=recompile,
        )

        self.syn_params = syn_params or {}
        self.mc_dend_pos = mc_dend_pos
        self.gc_apic_pos = gc_apic_pos
        self.stim_target = stim_target.lower()
        self.stim_dend_pos = stim_dend_pos

        self.mc_params = mc_params or {}
        self.gc_params = gc_params or {}
        self.mc_vinit = mc_vinit
        self.gc_vinit = gc_vinit

        # Internal target references
        self.mc_syn_seg = None
        self.mc_stim_seg = None
        self.gc_gemm_body = None

    # -------------------------------------------------------------------------
    # Network Assembly
    # -------------------------------------------------------------------------
    def _build_cells(self):
        """Instantiates Mitral and Granule cells and attaches dynamic gemmule."""
        self.cell_a = Mitral(gid=0, **self.mc_params)
        self.cell_b = Granule(gid=1, **self.gc_params)

        # 1. Resolve MC lateral dendrite section (handles single dend or 3-branch dends)
        mc_dend_sec = (
            self.cell_a.dends[0] if hasattr(self.cell_a, "dends") else self.cell_a.dend
        )
        self.mc_syn_seg = mc_dend_sec(self.mc_dend_pos)

        # 2. Resolve MC stimulation compartment
        if self.stim_target == "soma":
            self.mc_stim_seg = self.cell_a.soma(0.5)
        elif self.stim_target in ("dend", "lateral_dend"):
            self.mc_stim_seg = mc_dend_sec(self.stim_dend_pos)
        else:
            raise ValueError(
                f"Unknown stim_target '{self.stim_target}'. Must be 'soma' or 'dend'."
            )

        # 3. Dynamic gemmule attachment to GC apical dendrite
        self.gc_gemm_body = self.cell_b.add_gemmule(location=self.gc_apic_pos)

    def _build_synapses(self):
        """Builds gradAMPA on the GC gemmule and wires pointer to MC lateral dendrite."""
        gc_target_seg = self.gc_gemm_body(0.5)

        s_ampa = h.gradAMPA(gc_target_seg)
        h.setpointer(self.mc_syn_seg._ref_v, "vpre", s_ampa)

        # Apply synaptic conductances and parameters
        s_ampa.gmax = self.syn_params.get("gmax", 2e-3)
        if "thetasyn" in self.syn_params:
            s_ampa.thetasyn = self.syn_params["thetasyn"]
        if "sigma" in self.syn_params:
            s_ampa.sigma = self.syn_params["sigma"]
        if "e" in self.syn_params:
            s_ampa.e = self.syn_params["e"]

        self.synapses = {"AMPA": s_ampa}

    def _setup_recordings(self):
        """Attaches continuous Vector monitors."""
        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            "v_mc_stim": h.Vector().record(self.mc_stim_seg._ref_v),
            "v_mc_syn": h.Vector().record(self.mc_syn_seg._ref_v),
            "v_gc_gemm": h.Vector().record(self.gc_gemm_body(0.5)._ref_v),
            "v_gc_soma": h.Vector().record(self.cell_b.soma(0.5)._ref_v),
            "i_ampa": h.Vector().record(self.synapses["AMPA"]._ref_i),
        }

    def _init_simulation(self):
        """Balances leak currents and initializes MC and GC at their respective V_init."""
        balance_and_initialize({
            self.cell_a: self.mc_vinit,
            self.cell_b: self.gc_vinit,
        })

    # -------------------------------------------------------------------------
    # Protocol 1: Single-Position Multi-Pulse Test
    # -------------------------------------------------------------------------
    def run(
        self,
        stim_times: List[float],
        stim_amps: Union[float, List[float]],
        stim_dur: float = 4.0,
        sim_time: float = 300.0,
        filename: str = "mc_gc_ampa_train.png",
    ) -> Dict[str, np.ndarray]:
        """Runs single-position simulation and generates static matplotlib diagnostic plot."""
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        if isinstance(stim_amps, (int, float)):
            amps = [float(stim_amps)] * len(stim_times)
        else:
            if len(stim_amps) != len(stim_times):
                raise ValueError("stim_amps list length must match stim_times length.")
            amps = [float(a) for a in stim_amps]

        self.stimuli.clear()
        for t_onset, amp in zip(stim_times, amps):
            clamp = h.IClamp(self.mc_stim_seg)
            clamp.delay = t_onset
            clamp.dur = stim_dur
            clamp.amp = amp
            self.stimuli.append(clamp)

        self._init_simulation()
        h.continuerun(sim_time)
        data = {k: np.array(v) for k, v in self.recordings.items()}

        self._plot_static_results(
            data, stim_times, amps, stim_dur, self.save_dir / filename
        )
        return data

    def _plot_static_results(
        self,
        data: Dict[str, np.ndarray],
        stim_times: List[float],
        stim_amps: List[float],
        stim_dur: float,
        save_path: Path,
    ):
        t = data["t"]
        i_inj = np.zeros_like(t)
        for t_onset, amp in zip(stim_times, stim_amps):
            mask = (t >= t_onset) & (t <= (t_onset + stim_dur))
            i_inj[mask] += amp

        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

        axes[0].plot(t, i_inj, color="darkmagenta", lw=1.5)
        axes[0].set_ylabel("I_inj (nA)", fontweight="bold")
        axes[0].set_title(
            f"MC-GC AMPA Synapse | Stim: MC {self.stim_target} | Syn: MC dend({self.mc_dend_pos}) -> GC gemm({self.gc_apic_pos})",
            fontsize=11,
        )
        axes[0].grid(True, linestyle=":", alpha=0.6)

        axes[1].plot(t, data["v_mc_stim"], color="black", lw=1.5)
        axes[1].set_ylabel("MC Stim V (mV)", fontweight="bold")
        axes[1].grid(True, linestyle=":", alpha=0.6)

        axes[2].plot(t, data["v_mc_syn"], color="crimson", lw=1.5)
        axes[2].set_ylabel("MC Syn V (mV)", fontweight="bold")
        axes[2].grid(True, linestyle=":", alpha=0.6)

        axes[3].plot(t, data["v_gc_gemm"], color="darkorange", lw=1.5)
        axes[3].set_ylabel("GC Gemm V (mV)", fontweight="bold")
        axes[3].grid(True, linestyle=":", alpha=0.6)

        axes[4].plot(t, data["v_gc_soma"], color="navy", lw=1.5)
        axes[4].set_ylabel("GC Soma V (mV)", fontweight="bold")
        axes[4].set_xlabel("Time (ms)", fontweight="bold")
        axes[4].grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        plt.savefig(save_path, dpi=180)
        plt.close()
        print(f"[MCGCAmpaCharacterizer] Static plot exported to: {save_path}")

    # -------------------------------------------------------------------------
    # Protocol 2: MC Lateral Dendrite Distance Sweep
    # -------------------------------------------------------------------------
    def run_mc_spatial_attenuation_sweep(
        self,
        mc_positions: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 4.0,
        sim_time: float = 200.0,
        filename: str = "mc_gc_ampa_spatial_attenuation.html",
    ) -> Dict[str, Any]:
        """Sweeps MC lateral dendrite positions with GC gemmule position held constant."""
        return self._execute_sweep_protocol(
            sweep_target="MC",
            positions=mc_positions,
            stim_time=stim_time,
            stim_amp=stim_amp,
            stim_dur=stim_dur,
            sim_time=sim_time,
            filename=filename,
        )

    # -------------------------------------------------------------------------
    # Protocol 3: GC Gemmule Distance Sweep
    # -------------------------------------------------------------------------
    def run_gc_spatial_attenuation_sweep(
        self,
        gc_positions: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 4.0,
        sim_time: float = 200.0,
        filename: str = "mc_gc_ampa_gc_distance_sweep.html",
    ) -> Dict[str, Any]:
        """Sweeps GC gemmule attachment positions with MC lateral dendrite position held constant."""
        return self._execute_sweep_protocol(
            sweep_target="GC",
            positions=gc_positions,
            stim_time=stim_time,
            stim_amp=stim_amp,
            stim_dur=stim_dur,
            sim_time=sim_time,
            filename=filename,
        )

    # -------------------------------------------------------------------------
    # Protocol 4: Unitary Transmission Quantitative Characterization
    # -------------------------------------------------------------------------
    def measure_unitary_transmission(
            self,
            mc_dend_pos: Optional[float] = None,
            gc_apic_pos: Optional[float] = None,
            stim_time: float = 50.0,
            stim_amp: float = 1.2,
            stim_dur: float = 3.0,
            sim_time: float = 150.0,
            export_csv: bool = True,
            plot_verification: bool = True,
            filename_prefix: str = "mc_gc_ampa_unitary",
    ) -> Dict[str, Any]:
        """
        Quantitatively evaluates unitary synaptic transmission evoked by a single MC AP.

        Extracts:
          - Pre- and postsynaptic baseline voltages and peak amplitudes
          - Stage-by-stage transmission latencies:
              * dt_mcsomapeak_mcsegpeak
              * dt_mcsegpeak_gcgemmpeak
              * dt_gcgemmpeak_gcsomapeak
              * dt_mcsomapeak_gcsomapeak
          - Synaptic current kinetics (Peak inward current, charge Q, 10-90% rise, decay tau)
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = mc_dend_pos
        if gc_apic_pos is not None:
            self.gc_apic_pos = gc_apic_pos

        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # Place single current clamp on MC
        self.stimuli.clear()
        clamp = h.IClamp(self.mc_stim_seg)
        clamp.delay = stim_time
        clamp.dur = stim_dur
        clamp.amp = stim_amp
        self.stimuli.append(clamp)

        self._init_simulation()
        h.continuerun(sim_time)

        # 2. Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_soma = np.array(self.recordings["v_mc_stim"])
        v_mc_seg = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa = np.array(self.recordings["i_ampa"])

        # 3. Baseline calculation (1 ms prior to stimulus onset)
        base_idx = int((stim_time - 1.0) / dt)
        v_mc_soma_base = float(v_mc_soma[base_idx])
        v_mc_seg_base = float(v_mc_seg[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        v_gc_soma_base = float(v_gc_soma[base_idx])

        # 4. Post-stimulus windowing for peak detection (t >= stim_time)
        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        idx_mc_soma_peak = stim_indices[np.argmax(v_mc_soma[stim_mask])]
        idx_mc_seg_peak = stim_indices[np.argmax(v_mc_seg[stim_mask])]
        idx_gc_gemm_peak = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        idx_gc_soma_peak = stim_indices[np.argmax(v_gc_soma[stim_mask])]

        # Peak voltages
        v_mc_soma_peak = float(v_mc_soma[idx_mc_soma_peak])
        v_mc_seg_peak = float(v_mc_seg[idx_mc_seg_peak])
        v_gc_gemm_peak = float(v_gc_gemm[idx_gc_gemm_peak])
        v_gc_soma_peak = float(v_gc_soma[idx_gc_soma_peak])

        # Peak timestamps
        t_mcsomapeak = float(t[idx_mc_soma_peak])
        t_mcsegpeak = float(t[idx_mc_seg_peak])
        t_gcgemmpeak = float(t[idx_gc_gemm_peak])
        t_gcsomapeak = float(t[idx_gc_soma_peak])

        # Amplitudes
        mc_soma_ap_amp = v_mc_soma_peak - v_mc_soma_base
        mc_seg_ap_amp = v_mc_seg_peak - v_mc_seg_base
        gc_gemm_epsp_amp = v_gc_gemm_peak - v_gc_gemm_base
        gc_soma_epsp_amp = v_gc_soma_peak - v_gc_soma_base

        transfer_ratio = (
            gc_soma_epsp_amp / gc_gemm_epsp_amp if gc_gemm_epsp_amp > 1e-4 else 0.0
        )

        thetasyn = self.syn_params.get("thetasyn", 0.0)
        sigma = self.syn_params.get("sigma", 2.0)
        f_release_max = 1.0 / (1.0 + np.exp(-(v_mc_seg_peak - thetasyn) / sigma))

        # 5. Stage Delays
        dt_mcsomapeak_mcsegpeak = t_mcsegpeak - t_mcsomapeak
        dt_mcsegpeak_gcgemmpeak = t_gcgemmpeak - t_mcsegpeak
        dt_gcgemmpeak_gcsomapeak = t_gcsomapeak - t_gcgemmpeak
        dt_mcsomapeak_gcsomapeak = t_gcsomapeak - t_mcsomapeak

        # 6. Synaptic Current (I_AMPA) Kinetics & Charge
        i_inward = -i_ampa  # Inward current is positive for analysis
        i_inward_stim = i_inward[stim_mask]
        idx_i_peak = stim_indices[np.argmax(i_inward_stim)]
        i_ampa_peak_nA = float(i_inward[idx_i_peak])
        t_i_peak = float(t[idx_i_peak])

        # Total charge influx (Q = integral(|I| dt) in pC)
        q_ampa_pC = float(np.sum(np.maximum(0.0, i_inward[stim_mask])) * dt)

        # 10% - 90% Rise Time
        i_10 = 0.10 * i_ampa_peak_nA
        i_90 = 0.90 * i_ampa_peak_nA
        pre_peak_indices = np.where((t <= t_i_peak) & (t >= stim_time))[0]

        t_10, t_90, rise_time_10_90 = np.nan, np.nan, np.nan
        if len(pre_peak_indices) > 0 and i_ampa_peak_nA > 1e-4:
            sub_t = t[pre_peak_indices]
            sub_i = i_inward[pre_peak_indices]
            idx_10 = np.where(sub_i >= i_10)[0]
            idx_90 = np.where(sub_i >= i_90)[0]
            if len(idx_10) > 0 and len(idx_90) > 0:
                t_10 = float(sub_t[idx_10[0]])
                t_90 = float(sub_t[idx_90[0]])
                rise_time_10_90 = t_90 - t_10

        # Decay Time Constant (time from peak to 36.8% of peak)
        decay_target = i_ampa_peak_nA / np.e
        post_peak_indices = np.where(t >= t_i_peak)[0]
        t_decay, decay_tau = np.nan, np.nan
        if len(post_peak_indices) > 0 and i_ampa_peak_nA > 1e-4:
            sub_t_post = t[post_peak_indices]
            sub_i_post = i_inward[post_peak_indices]
            decay_cross = np.where(sub_i_post <= decay_target)[0]
            if len(decay_cross) > 0:
                t_decay = float(sub_t_post[decay_cross[0]])
                decay_tau = t_decay - t_i_peak

        # 7. Package Metrics
        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "mc_soma_ap_amp_mV": float(mc_soma_ap_amp),
            "mc_seg_ap_amp_mV": float(mc_seg_ap_amp),
            "f_release_max": float(f_release_max),
            "gc_gemm_epsp_amp_mV": float(gc_gemm_epsp_amp),
            "gc_soma_epsp_amp_mV": float(gc_soma_epsp_amp),
            "gemm_to_soma_transfer_ratio": float(transfer_ratio),
            "i_ampa_peak_nA": float(i_ampa_peak_nA),
            "q_ampa_pC": float(q_ampa_pC),
            "i_ampa_rise_10_90_ms": float(rise_time_10_90),
            "i_ampa_decay_tau_ms": float(decay_tau),
            "dt_mcsomapeak_mcsegpeak_ms": float(dt_mcsomapeak_mcsegpeak),
            "dt_mcsegpeak_gcgemmpeak_ms": float(dt_mcsegpeak_gcgemmpeak),
            "dt_gcgemmpeak_gcsomapeak_ms": float(dt_gcgemmpeak_gcsomapeak),
            "dt_mcsomapeak_gcsomapeak_ms": float(dt_mcsomapeak_gcsomapeak),
        }

        # Structure points for the visualizer
        eval_points = {
            "t": t,
            "v_mc_soma": v_mc_soma,
            "v_mc_seg": v_mc_seg,
            "v_gc_gemm": v_gc_gemm,
            "v_gc_soma": v_gc_soma,
            "i_inward": i_inward,
            "stim_time": stim_time,
            "v_mc_soma_base": v_mc_soma_base,
            "v_mc_seg_base": v_mc_seg_base,
            "v_gc_gemm_base": v_gc_gemm_base,
            "v_gc_soma_base": v_gc_soma_base,
            "t_mcsomapeak": t_mcsomapeak,
            "v_mc_soma_peak": v_mc_soma_peak,
            "t_mcsegpeak": t_mcsegpeak,
            "v_mc_seg_peak": v_mc_seg_peak,
            "t_gcgemmpeak": t_gcgemmpeak,
            "v_gc_gemm_peak": v_gc_gemm_peak,
            "t_gcsomapeak": t_gcsomapeak,
            "v_gc_soma_peak": v_gc_soma_peak,
            "t_i_peak": t_i_peak,
            "i_ampa_peak_nA": i_ampa_peak_nA,
            "t_10": t_10,
            "t_90": t_90,
            "i_10": i_10,
            "i_90": i_90,
            "t_decay": t_decay,
            "decay_target": decay_target,
        }

        # Terminal formatted display
        print("\n" + "=" * 65)
        print(f" UNITARY AMPA TRANSMISSION [MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})]")
        print("=" * 65)
        print("  [Amplitudes & Release]")
        print(f"    • MC Soma AP Amplitude         : {metrics['mc_soma_ap_amp_mV']:.2f} mV")
        print(f"    • MC Synapse Segment AP Amp    : {metrics['mc_seg_ap_amp_mV']:.2f} mV")
        print(f"    • gradAMPA Release Drive F     : {metrics['f_release_max']:.4f}")
        print(f"    • GC Gemmule EPSP Amplitude    : {metrics['gc_gemm_epsp_amp_mV']:.2f} mV")
        print(f"    • GC Soma EPSP Amplitude       : {metrics['gc_soma_epsp_amp_mV']:.3f} mV")
        print(f"    • Gemmule-to-Soma Transfer     : {metrics['gemm_to_soma_transfer_ratio']:.4f}")
        print("  [Synaptic Current & Charge]")
        print(f"    • Peak Inward Current (I_AMPA) : {metrics['i_ampa_peak_nA']:.4f} nA")
        print(f"    • Total Charge Influx (Q_AMPA) : {metrics['q_ampa_pC']:.4f} pC")
        print(f"    • 10-90% Rise Time             : {metrics['i_ampa_rise_10_90_ms']:.2f} ms")
        print(f"    • Decay Tau (1/e)              : {metrics['i_ampa_decay_tau_ms']:.2f} ms")
        print("  [Stage Delays]")
        print(f"    • dt_mcsomapeak_mcsegpeak      : {metrics['dt_mcsomapeak_mcsegpeak_ms']:.2f} ms")
        print(f"    • dt_mcsegpeak_gcgemmpeak      : {metrics['dt_mcsegpeak_gcgemmpeak_ms']:.2f} ms")
        print(f"    • dt_gcgemmpeak_gcsomapeak     : {metrics['dt_gcgemmpeak_gcsomapeak_ms']:.2f} ms")
        print(f"    • dt_mcsomapeak_gcsomapeak     : {metrics['dt_mcsomapeak_gcsomapeak_ms']:.2f} ms")
        print("=" * 65 + "\n")

        # Optional CSV export
        if export_csv:
            import pandas as pd
            df_rows = [
                {"Metric": "mc_soma_ap_amp", "Value": round(metrics["mc_soma_ap_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "mc_seg_ap_amp", "Value": round(metrics["mc_seg_ap_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "f_release_max", "Value": round(metrics["f_release_max"], 4), "Unit": "Fraction"},
                {"Metric": "gc_gemm_epsp_amp", "Value": round(metrics["gc_gemm_epsp_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "gc_soma_epsp_amp", "Value": round(metrics["gc_soma_epsp_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "gemm_to_soma_transfer_ratio", "Value": round(metrics["gemm_to_soma_transfer_ratio"], 4),
                 "Unit": "Fraction"},
                {"Metric": "i_ampa_peak", "Value": round(metrics["i_ampa_peak_nA"], 4), "Unit": "nA"},
                {"Metric": "q_ampa", "Value": round(metrics["q_ampa_pC"], 4), "Unit": "pC"},
                {"Metric": "i_ampa_rise_10_90", "Value": round(metrics["i_ampa_rise_10_90_ms"], 3), "Unit": "ms"},
                {"Metric": "i_ampa_decay_tau", "Value": round(metrics["i_ampa_decay_tau_ms"], 3), "Unit": "ms"},
                {"Metric": "dt_mcsomapeak_mcsegpeak", "Value": round(metrics["dt_mcsomapeak_mcsegpeak_ms"], 3),
                 "Unit": "ms"},
                {"Metric": "dt_mcsegpeak_gcgemmpeak", "Value": round(metrics["dt_mcsegpeak_gcgemmpeak_ms"], 3),
                 "Unit": "ms"},
                {"Metric": "dt_gcgemmpeak_gcsomapeak", "Value": round(metrics["dt_gcgemmpeak_gcsomapeak_ms"], 3),
                 "Unit": "ms"},
                {"Metric": "dt_mcsomapeak_gcsomapeak", "Value": round(metrics["dt_mcsomapeak_gcsomapeak_ms"], 3),
                 "Unit": "ms"},
            ]
            csv_path = self.save_dir / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGCAmpaCharacterizer] Unitary metrics exported to: {csv_path}")

        # Optional verification figure
        if plot_verification:
            plot_path = self.save_dir / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            self._plot_unitary_verification(eval_points, metrics, plot_path)

        return metrics

    # -------------------------------------------------------------------------
    # Verification Plotter
    # -------------------------------------------------------------------------
    def _plot_unitary_verification(
            self,
            p: Dict[str, Any],
            m: Dict[str, Any],
            save_path: Path,
    ):
        """
        Generates a 5-panel verification plot rendering all extracted sampling points,
        amplitudes, baselines, and delay brackets.
        """
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 2.0
        t_zoom_max = max(p["t_gcsomapeak"] + 7.5, p["t_i_peak"] + 10.0)

        fig, axes = plt.subplots(5, 1, figsize=(11, 14), sharex=True)

        # -------------------------------------------------------------
        # 1. MC Soma Potential & AP Amplitude
        # -------------------------------------------------------------
        ax = axes[0]
        ax.plot(t, p["v_mc_soma"], color="black", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mc_soma_base"], color="gray", ls=":", lw=1.2, label=f"Base: {p['v_mc_soma_base']:.1f} mV")
        ax.plot(p["t_mcsomapeak"], p["v_mc_soma_peak"], "ro", ms=7, zorder=5,
                label=f"Peak: {p['v_mc_soma_peak']:.1f} mV")

        ax.annotate(
            "", xy=(p["t_mcsomapeak"], p["v_mc_soma_peak"]),
            xytext=(p["t_mcsomapeak"], p["v_mc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.text(
            p["t_mcsomapeak"] + 0.5, (p["v_mc_soma_peak"] + p["v_mc_soma_base"]) / 2,
            f"  mc_soma_ap_amp = {m['mc_soma_ap_amp_mV']:.1f} mV",
            color="crimson", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="crimson"),
        )
        ax.axvline(p["t_mcsomapeak"], color="crimson", ls="--", alpha=0.5, lw=1.2)
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell AP", fontsize=11, loc="left",
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 2. MC Presynaptic Segment & dt_mcsomapeak_mcsegpeak
        # -------------------------------------------------------------
        ax = axes[1]
        ax.plot(t, p["v_mc_seg"], color="firebrick", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_seg_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsegpeak"], p["v_mc_seg_peak"], "ro", ms=7, zorder=5,
                label=f"Peak: {p['v_mc_seg_peak']:.1f} mV")

        ax.annotate(
            "", xy=(p["t_mcsegpeak"], p["v_mc_seg_peak"]),
            xytext=(p["t_mcsegpeak"], p["v_mc_seg_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.text(
            p["t_mcsegpeak"] + 0.5, (p["v_mc_seg_peak"] + p["v_mc_seg_base"]) / 2,
            f"  mc_seg_ap_amp = {m['mc_seg_ap_amp_mV']:.1f} mV",
            color="firebrick", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="firebrick"),
        )

        ax.axvline(p["t_mcsomapeak"], color="black", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_mcsegpeak"], color="firebrick", ls="--", alpha=0.5, lw=1.2)
        y_bar = p["v_mc_seg_base"] + 10.0
        ax.annotate(
            "", xy=(p["t_mcsegpeak"], y_bar), xytext=(p["t_mcsomapeak"], y_bar),
            arrowprops=dict(arrowstyle="<->", color="purple", lw=1.6),
        )
        ax.text(
            (p["t_mcsomapeak"] + p["t_mcsegpeak"]) / 2, y_bar + 3.0,
            f"dt_mcsomapeak_mcsegpeak = {m['dt_mcsomapeak_mcsegpeak_ms']:.2f} ms",
            ha="center", color="purple", fontweight="bold", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="lavender", alpha=0.9, edgecolor="purple"),
        )
        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title(f"2. Mitral cell Lateral Dendrite potential (dend {self.mc_dend_pos:.1f})",
                     fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 3. Inward Current (I_AMPA), Charge Q, Rise & Decay
        # -------------------------------------------------------------
        ax = axes[2]
        ax.plot(t, p["i_inward"], color="darkmagenta", lw=1.6, label="Inward I_AMPA")

        mask_q = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(t[mask_q], 0, p["i_inward"][mask_q], color="mediumpurple", alpha=0.2,
                        label=f"Q = {m['q_ampa_pC']:.3f} pC")

        ax.plot(p["t_i_peak"], p["i_ampa_peak_nA"], "mo", ms=7, zorder=5)
        ax.annotate(
            f"  i_ampa_peak = {m['i_ampa_peak_nA']:.4f} nA",
            xy=(p["t_i_peak"], p["i_ampa_peak_nA"]),
            xytext=(p["t_i_peak"] + 1.0, p["i_ampa_peak_nA"] * 0.95),
            color="darkmagenta", fontweight="bold", fontsize=9,
            arrowprops=dict(arrowstyle="->", color="darkmagenta", lw=1.2),
        )

        if not np.isnan(p["t_10"]) and not np.isnan(p["t_90"]):
            ax.plot([p["t_10"], p["t_90"]], [p["i_10"], p["i_90"]], "co", ms=6)
            ax.annotate(
                "", xy=(p["t_90"], p["i_90"]), xytext=(p["t_10"], p["i_10"]),
                arrowprops=dict(arrowstyle="<->", color="teal", lw=1.6),
            )
            ax.text(
                p["t_10"] - 0.5, (p["i_10"] + p["i_90"]) / 2,
                f"Rise 10-90%: {m['i_ampa_rise_10_90_ms']:.2f} ms  ",
                ha="right", color="teal", fontweight="bold", fontsize=8,
            )

        if not np.isnan(p["t_decay"]):
            ax.plot(p["t_decay"], p["decay_target"], "s", color="darkorange", ms=6, label="1/e Target")
            ax.annotate(
                "", xy=(p["t_decay"], p["decay_target"]), xytext=(p["t_i_peak"], p["decay_target"]),
                arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.6),
            )
            ax.text(
                (p["t_i_peak"] + p["t_decay"]) / 2, p["decay_target"] + (p["i_ampa_peak_nA"] * 0.05),
                f"tau_decay: {m['i_ampa_decay_tau_ms']:.2f} ms",
                ha="center", color="darkorange", fontweight="bold", fontsize=8,
            )

        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title("3. AMPA synaptic current", fontsize=11, loc="left",
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 4. GC Gemmule Potential & dt_mcsegpeak_gcgemmpeak
        # -------------------------------------------------------------
        ax = axes[3]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.6, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        ax.axhline(p["v_gc_gemm_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gcgemmpeak"], p["v_gc_gemm_peak"], "o", color="darkorange", ms=7, zorder=5)

        ax.annotate(
            "", xy=(p["t_gcgemmpeak"], p["v_gc_gemm_peak"]),
            xytext=(p["t_gcgemmpeak"], p["v_gc_gemm_base"]),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.8),
        )
        ax.text(
            p["t_gcgemmpeak"] + 0.5, (p["v_gc_gemm_peak"] + p["v_gc_gemm_base"]) / 2,
            f"  gc_gemm_epsp_amp = {m['gc_gemm_epsp_amp_mV']:.2f} mV",
            color="darkorange", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="darkorange"),
        )

        ax.axvline(p["t_mcsegpeak"], color="firebrick", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcgemmpeak"], color="darkorange", ls="--", alpha=0.5, lw=1.2)
        y_bar_syn = p["v_gc_gemm_base"] + (m["gc_gemm_epsp_amp_mV"] * 0.3)
        ax.annotate(
            "", xy=(p["t_gcgemmpeak"], y_bar_syn), xytext=(p["t_mcsegpeak"], y_bar_syn),
            arrowprops=dict(arrowstyle="<->", color="blue", lw=1.6),
        )
        ax.text(
            (p["t_mcsegpeak"] + p["t_gcgemmpeak"]) / 2, y_bar_syn + 0.4,
            f"dt_mcsegpeak_gcgemmpeak = {m['dt_mcsegpeak_gcgemmpeak_ms']:.2f} ms",
            ha="center", color="blue", fontweight="bold", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="azure", alpha=0.9, edgecolor="blue"),
        )

        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("4. Postsynaptic GC Gemmule body potential", fontsize=11, loc="left",
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 5. GC Soma Potential, EPSP, & Delays
        # -------------------------------------------------------------
        ax = axes[4]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.6, label="GC Soma V")
        ax.axhline(p["v_gc_soma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gcsomapeak"], p["v_gc_soma_peak"], "o", color="navy", ms=7, zorder=5)

        ax.annotate(
            "", xy=(p["t_gcsomapeak"], p["v_gc_soma_peak"]),
            xytext=(p["t_gcsomapeak"], p["v_gc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="navy", lw=1.8),
        )
        ax.text(
            p["t_gcsomapeak"] + 0.8, (p["v_gc_soma_peak"] + p["v_gc_soma_base"]) / 2,
            f"  gc_soma_epsp_amp = {m['gc_soma_epsp_amp_mV']:.3f} mV\n  transfer_ratio = {m['gemm_to_soma_transfer_ratio']:.4f}",
            color="navy", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="navy"),
        )

        # dt_gcgemmpeak_gcsomapeak
        ax.axvline(p["t_gcgemmpeak"], color="darkorange", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcsomapeak"], color="navy", ls="--", alpha=0.5, lw=1.2)
        y_bar_gc = p["v_gc_soma_base"] + (m["gc_soma_epsp_amp_mV"] * 0.4)
        ax.annotate(
            "", xy=(p["t_gcsomapeak"], y_bar_gc), xytext=(p["t_gcgemmpeak"], y_bar_gc),
            arrowprops=dict(arrowstyle="<->", color="green", lw=1.6),
        )
        ax.text(
            (p["t_gcgemmpeak"] + p["t_gcsomapeak"]) / 2, y_bar_gc + 0.04,
            f"dt_gcgemmpeak_gcsomapeak = {m['dt_gcgemmpeak_gcsomapeak_ms']:.2f} ms",
            ha="center", color="green", fontweight="bold", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="honeydew", alpha=0.9, edgecolor="green"),
        )

        # dt_mcsomapeak_gcsomapeak (Total End-to-End Latency)
        y_bar_total = p["v_gc_soma_base"] - (m["gc_soma_epsp_amp_mV"] * 0.4)
        ax.axvline(p["t_mcsomapeak"], color="black", ls="--", alpha=0.3, lw=1.0)
        ax.annotate(
            "", xy=(p["t_gcsomapeak"], y_bar_total), xytext=(p["t_mcsomapeak"], y_bar_total),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.text(
            (p["t_mcsomapeak"] + p["t_gcsomapeak"]) / 2, y_bar_total - 0.05,
            f"dt_mcsomapeak_gcsomapeak = {m['dt_mcsomapeak_gcsomapeak_ms']:.2f} ms",
            ha="center", color="crimson", fontweight="bold", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="mistyrose", alpha=0.9, edgecolor="crimson"),
        )

        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("5. Postsynaptic GC cell somata potential", fontsize=11, loc="left",
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        ax.set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"AMPA transmission validation | MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13, fontweight="bold", y=0.995,
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"[MCGCAmpaCharacterizer] Verification plot saved to: {save_path}")

    def plot_graded_response(
            self,
            v_post: float = -60.0,
            v_pre_range: tuple = (-80.0, 30.0),
            n_points: int = 1000,
            filename: str = "ampa_graded_static.png",
            save_plot: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Calculates and plots the steady-state graded AMPA activation curves:
          - Left Axis (Blue solid): Inward synaptic current I_syn (nA)
          - Right Axis (Red dashed): Receptor gating variable s (0 to 1)
          - Vertical Dotted Line: Presynaptic activation threshold (thetasyn)
        """
        # 1. Fetch kinetic parameters from syn_params (defaults from gradAMPA.mod)
        thetasyn = float(self.syn_params.get("thetasyn", 0.0))
        sigma = float(self.syn_params.get("sigma", 2.0))
        gmax = float(self.syn_params.get("gmax", 1e-3))  # uS
        alpha = float(self.syn_params.get("alpha", 1.0))  # /ms
        beta = float(self.syn_params.get("beta", 0.1818))  # /ms (~5.5 ms decay)
        e_rev = float(self.syn_params.get("e", 0.0))  # mV

        # 2. Compute steady-state transfer functions
        v_pre = np.linspace(v_pre_range[0], v_pre_range[1], n_points)
        f_vpre = 1.0 / (1.0 + np.exp(-(v_pre - thetasyn) / sigma))
        s_inf = (alpha * f_vpre) / (alpha * f_vpre + beta)

        # I_syn in nA: gmax (uS) * (V_post - E_rev) (mV) = nA
        i_syn = gmax * s_inf * (v_post - e_rev)

        # 3. Dual-Axis Matplotlib Plot
        fig, ax1 = plt.subplots(figsize=(8.5, 5), dpi=200)

        # Left Axis: Synaptic Current (Blue)
        color_i = "#1f77b4"
        line1 = ax1.plot(v_pre, i_syn, color=color_i, lw=2.0, label="I_syn (nA)")
        ax1.set_xlabel("V_pre (mV)", fontsize=11)
        ax1.set_ylabel("I_syn (nA)", color=color_i, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color_i)
        ax1.grid(True, color="lightgray", linestyle="-", alpha=0.5)

        # Right Axis: Gating Variable s (Red/Coral)
        ax2 = ax1.twinx()
        color_s = "#e06666"
        line2 = ax2.plot(v_pre, s_inf, color=color_s, lw=1.8, linestyle="--", label="Gating s")
        ax2.set_ylabel("Gating s", color=color_s, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=color_s)
        ax2.grid(False)  # Avoid conflicting dual grids

        # Vertical threshold marker
        ax1.axvline(thetasyn, color="black", linestyle=":", lw=1.5, label=f"theta = {thetasyn:.1f} mV")

        # Title formatting matching your template
        plt.title(
            f"Graded AMPA synapse response: theta={thetasyn:g}, sigma={sigma:g}, v_post={v_post:g}",
            fontsize=12,
            pad=10,
        )

        plt.tight_layout()

        if save_plot:
            out_path = self.save_dir / filename
            plt.savefig(out_path, dpi=200)
            plt.close()
            print(f"[MCGCAmpaCharacterizer] Graded response curve saved to: {out_path}")

        return {
            "v_pre": v_pre,
            "s_inf": s_inf,
            "i_syn": i_syn,
            "f_vpre": f_vpre,
        }
    # -------------------------------------------------------------------------
    # Unified Sweep Execution Engine
    # -------------------------------------------------------------------------
    def _execute_sweep_protocol(
        self,
        sweep_target: str,
        positions: Sequence[float],
        stim_time: float,
        stim_amp: float,
        stim_dur: float,
        sim_time: float,
        filename: str,
    ) -> Dict[str, Any]:
        """Shared execution engine iterating through spatial increments."""
        sweep_results = {
            "t": None,
            "i_inj": None,
            "v_mc_stim": None,
            "positions": list(positions),
            "mc_syn_traces": {},
            "gc_gemm_traces": {},
            "gc_soma_traces": {},
        }

        prefix = "dend" if sweep_target == "MC" else "gemm"
        print(f"[MCGCAmpaCharacterizer] Running {sweep_target} sweep over {len(positions)} positions...")

        for idx, pos in enumerate(positions):
            if sweep_target == "MC":
                self.mc_dend_pos = pos
            else:
                self.gc_apic_pos = pos

            self._apply_global_physics()
            self._build_cells()
            self._build_synapses()
            self._setup_recordings()

            # Single current injection
            self.stimuli.clear()
            clamp = h.IClamp(self.mc_stim_seg)
            clamp.delay = stim_time
            clamp.dur = stim_dur
            clamp.amp = stim_amp
            self.stimuli.append(clamp)

            # Initialize
            self._init_simulation()
            h.continuerun(sim_time)

            t_arr = np.array(self.recordings["t"])
            pos_label = f"{prefix}({pos:.1f})"

            if idx == 0:
                sweep_results["t"] = t_arr
                i_arr = np.zeros_like(t_arr)
                mask = (t_arr >= stim_time) & (t_arr <= (stim_time + stim_dur))
                i_arr[mask] = stim_amp
                sweep_results["i_inj"] = i_arr
                sweep_results["v_mc_stim"] = np.array(self.recordings["v_mc_stim"])

            sweep_results["mc_syn_traces"][pos_label] = np.array(self.recordings["v_mc_syn"])
            sweep_results["gc_gemm_traces"][pos_label] = np.array(self.recordings["v_gc_gemm"])
            sweep_results["gc_soma_traces"][pos_label] = np.array(self.recordings["v_gc_soma"])

        # Delegate to unified interactive plotter
        self._plot_interactive_sweep(
            sweep_results=sweep_results,
            amp=stim_amp,
            dur=stim_dur,
            out_file=self.save_dir / filename,
            sweep_target=sweep_target,
        )

        return sweep_results

    # -------------------------------------------------------------------------
    # Reusable Interactive Plotting Engine
    # -------------------------------------------------------------------------
    def _plot_interactive_sweep(
        self,
        sweep_results: Dict[str, Any],
        amp: float,
        dur: float,
        out_file: Path,
        sweep_target: str = "MC",
    ):
        """
        Builds and exports a 5-row interactive Plotly diagnostic figure.
        Supports both MC dendritic sweeps and GC gemmule sweeps.
        """
        t = sweep_results["t"]
        positions = sweep_results["positions"]
        num_pos = len(positions)
        prefix = "dend" if sweep_target == "MC" else "gemm"

        # Sequential gradient indicating distance along the dendritic arbor
        color_palette = pcolors.sample_colorscale("Plasma", np.linspace(0, 0.9, num_pos))

        if sweep_target == "MC":
            row3_title = "Mitral Cell Presynaptic Potential at Lateral Dendrite Positions (v_pre)"
            row4_title = f"Granule Cell Gemmule Head Potential (v_post at GC apic {self.gc_apic_pos})"
            main_title = f"MC-GC AMPA Spatial Attenuation Sweep (Sweep: MC Lateral Dendrite | Fixed GC Gemmule: {self.gc_apic_pos})"
        else:
            row3_title = f"Mitral Cell Presynaptic Potential at Lateral Dendrite (v_pre at MC dend {self.mc_dend_pos})"
            row4_title = "Granule Cell Gemmule Head Potential at Apical Positions (v_post)"
            main_title = f"MC-GC AMPA Spatial Attenuation Sweep (Sweep: GC Gemmule Position | Fixed MC Dendrite: {self.mc_dend_pos})"

        fig = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=[
                f"Injected Current Pulse ({amp} nA, {dur} ms)",
                f"Mitral Cell Soma Potential ({self.stim_target})",
                row3_title,
                row4_title,
                "Granule Cell Somatic Potential (v_gc_soma)",
            ],
        )

        added_groups = set()

        # -------------------------------------------------------------
        # Row 1 & 2: Stimulus & Somatic Injection
        # -------------------------------------------------------------
        stim_group = "Stimulus & Soma"
        fig.add_trace(
            go.Scatter(
                x=t,
                y=sweep_results["i_inj"],
                mode="lines",
                name="I_inj",
                legendgroup=stim_group,
                legendgrouptitle_text=stim_group if stim_group not in added_groups else None,
                line=dict(color="mediumpurple", width=1.5),
                visible=True,
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        added_groups.add(stim_group)

        fig.add_trace(
            go.Scatter(
                x=t,
                y=sweep_results["v_mc_stim"],
                mode="lines",
                name="MC Soma",
                legendgroup=stim_group,
                legendgrouptitle_text=stim_group if stim_group not in added_groups else None,
                line=dict(color="black", width=2.0),
                visible=True,
                showlegend=True,
            ),
            row=2,
            col=1,
        )

        # -------------------------------------------------------------
        # Rows 3, 4, 5: Spatial Increments (All Visible by Default)
        # -------------------------------------------------------------
        for idx, pos in enumerate(positions):
            pos_label = f"{prefix}({pos:.1f})"
            legend_group = f"Distance_{pos_label}"
            cell_color = color_palette[idx]
            group_title = f"{sweep_target} {pos_label}"

            # Row 3: Presynaptic segment trace (v_pre)
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=sweep_results["mc_syn_traces"][pos_label],
                    mode="lines",
                    name="v_pre",
                    legendgroup=legend_group,
                    legendgrouptitle_text=group_title if legend_group not in added_groups else None,
                    line=dict(color=cell_color, width=1.5),
                    visible=True,
                    showlegend=True,
                ),
                row=3,
                col=1,
            )
            added_groups.add(legend_group)

            # Row 4: Postsynaptic gemmule head trace (v_post)
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=sweep_results["gc_gemm_traces"][pos_label],
                    mode="lines",
                    name="v_post",
                    legendgroup=legend_group,
                    legendgrouptitle_text=group_title if legend_group not in added_groups else None,
                    line=dict(color=cell_color, width=1.3, dash="dash"),
                    visible=True,
                    showlegend=True,
                ),
                row=4,
                col=1,
            )
            added_groups.add(legend_group)

            # Row 5: Postsynaptic GC soma trace (v_gc_soma)
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=sweep_results["gc_soma_traces"][pos_label],
                    mode="lines",
                    name="v_gc_soma",
                    legendgroup=legend_group,
                    legendgrouptitle_text=group_title if legend_group not in added_groups else None,
                    line=dict(color=cell_color, width=1.3, dash="dot"),
                    visible=True,
                    showlegend=True,
                ),
                row=5,
                col=1,
            )
            added_groups.add(legend_group)

        # -------------------------------------------------------------
        # Global Layout Formatting (Right-Side Grouped Legend)
        # -------------------------------------------------------------
        fig.update_layout(
            title=main_title,
            plot_bgcolor="white",
            hovermode="x unified",
            legend=dict(
                groupclick="toggleitem",
                traceorder="grouped",
            ),
            height=1300,
        )

        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="lightgray", zeroline=False)
        fig.update_xaxes(title_text="Time (ms)", row=5, col=1)

        y_labels = [
            "Current (nA)",  # Row 1: I_inj
            "Voltage (mV)",  # Row 2: MC Soma
            "Voltage (mV)",  # Row 3: MC Syn (v_pre)
            "Voltage (mV)",  # Row 4: GC Gemm (v_post)
            "Voltage (mV)",  # Row 5: GC Soma
        ]
        for r, label in enumerate(y_labels, start=1):
            fig.update_yaxes(
                title_text=label,
                showgrid=True,
                gridcolor="lightgray",
                zeroline=False,
                row=r,
                col=1,
            )

        fig.write_html(str(out_file), auto_open=False)
        print(f"[MCGCAmpaCharacterizer] Interactive sweep saved to: {out_file}")

# -------------------------------------------------------------------------
    # Protocol 5: Somatic Voltage-Clamp EPSC Measurement (Schoppa et al. Style)
    # -------------------------------------------------------------------------
    def measure_somatic_vc_epsc(
        self,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        v_hold: float = -75.0,
        rs_mohm: float = 10.0,
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 150.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_ampa_somatic_vc",
    ) -> Dict[str, Any]:
        """
        Measures the AMPA EPSC under somatic whole-cell voltage clamp on the GC
        (matching Schoppa et al., 1998: V_hold = -70 to -80 mV, uncompensated Rs < 15 MOhm)
        and compares it directly against the true local synaptic current at the gemmule.
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = mc_dend_pos
        if gc_apic_pos is not None:
            self.gc_apic_pos = gc_apic_pos

        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # 1. Presynaptic MC current clamp to evoke single AP
        self.stimuli.clear()
        mc_clamp = h.IClamp(self.mc_stim_seg)
        mc_clamp.delay = stim_time
        mc_clamp.dur = stim_dur
        mc_clamp.amp = stim_amp
        self.stimuli.append(mc_clamp)

        # 2. Postsynaptic GC somatic single-electrode voltage clamp (SEClamp)
        gc_seclamp = h.SEClamp(self.cell_b.soma(0.5))
        gc_seclamp.dur1 = sim_time + 10.0
        gc_seclamp.amp1 = v_hold
        gc_seclamp.rs = rs_mohm
        self.stimuli.append(gc_seclamp)

        i_clamp_vec = h.Vector().record(gc_seclamp._ref_i)

        self._init_simulation()
        # Hold GC soma at v_hold from t = 0 so baseline settles before stimulus
        self.cell_b.soma(0.5).v = v_hold
        h.continuerun(sim_time)

        # 3. Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_soma = np.array(self.recordings["v_mc_stim"])
        v_mc_seg = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa_local = -np.array(self.recordings["i_ampa"])  # Positive = inward
        i_clamp_raw = np.array(i_clamp_vec)

        # 4. Baseline calculations (1 ms prior to stimulus onset)
        base_idx = int((stim_time - 1.0) / dt)
        v_mc_soma_base = float(v_mc_soma[base_idx])
        v_mc_seg_base = float(v_mc_seg[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        i_hold_nA = float(i_clamp_raw[base_idx])

        # Subtract steady-state holding current; invert so inward EPSC is positive
        i_soma_vc = -(i_clamp_raw - i_hold_nA)

        # 5. Post-stimulus peak detection
        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        idx_mc_soma_peak = stim_indices[np.argmax(v_mc_soma[stim_mask])]
        idx_mc_seg_peak = stim_indices[np.argmax(v_mc_seg[stim_mask])]
        idx_gc_gemm_peak = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        idx_local_i_peak = stim_indices[np.argmax(i_ampa_local[stim_mask])]
        idx_soma_i_peak = stim_indices[np.argmax(i_soma_vc[stim_mask])]

        v_mc_soma_peak = float(v_mc_soma[idx_mc_soma_peak])
        v_mc_seg_peak = float(v_mc_seg[idx_mc_seg_peak])
        v_gc_gemm_peak = float(v_gc_gemm[idx_gc_gemm_peak])

        t_mcsomapeak = float(t[idx_mc_soma_peak])
        t_mcsegpeak = float(t[idx_mc_seg_peak])
        t_local_ipeak = float(t[idx_local_i_peak])
        t_soma_ipeak = float(t[idx_soma_i_peak])

        mc_soma_ap_amp = v_mc_soma_peak - v_mc_soma_base
        mc_seg_ap_amp = v_mc_seg_peak - v_mc_seg_base
        gc_gemm_escape_amp = v_gc_gemm_peak - v_gc_gemm_base

        i_local_peak_nA = float(i_ampa_local[idx_local_i_peak])
        i_soma_peak_nA = float(i_soma_vc[idx_soma_i_peak])

        q_local_pC = float(np.sum(np.maximum(0.0, i_ampa_local[stim_mask])) * dt)
        q_soma_pC = float(np.sum(np.maximum(0.0, i_soma_vc[stim_mask])) * dt)

        peak_attenuation_ratio = (
            i_soma_peak_nA / i_local_peak_nA if i_local_peak_nA > 1e-5 else 0.0
        )
        charge_transfer_ratio = (
            q_soma_pC / q_local_pC if q_local_pC > 1e-5 else 0.0
        )

        # Helper to extract 10-90% rise and 1/e decay kinetics
        def _extract_current_kinetics(i_trace: np.ndarray, i_peak: float, t_peak: float):
            i_10, i_90 = 0.10 * i_peak, 0.90 * i_peak
            pre_idx = np.where((t <= t_peak) & (t >= stim_time))[0]
            t_10, t_90, rise_ms = np.nan, np.nan, np.nan
            if len(pre_idx) > 0 and i_peak > 1e-5:
                sub_t, sub_i = t[pre_idx], i_trace[pre_idx]
                c10 = np.where(sub_i >= i_10)[0]
                c90 = np.where(sub_i >= i_90)[0]
                if len(c10) > 0 and len(c90) > 0:
                    t_10, t_90 = float(sub_t[c10[0]]), float(sub_t[c90[0]])
                    rise_ms = t_90 - t_10

            decay_targ = i_peak / np.e
            post_idx = np.where(t >= t_peak)[0]
            t_dec, tau_ms = np.nan, np.nan
            if len(post_idx) > 0 and i_peak > 1e-5:
                sub_t_p, sub_i_p = t[post_idx], i_trace[post_idx]
                c_dec = np.where(sub_i_p <= decay_targ)[0]
                if len(c_dec) > 0:
                    t_dec = float(sub_t_p[c_dec[0]])
                    tau_ms = t_dec - t_peak
            return t_10, t_90, i_10, i_90, rise_ms, t_dec, decay_targ, tau_ms

        (
            _, _, _, _, local_rise_ms, _, _, local_tau_ms
        ) = _extract_current_kinetics(i_ampa_local, i_local_peak_nA, t_local_ipeak)

        (
            t_10_s, t_90_s, i_10_s, i_90_s, soma_rise_ms,
            t_dec_s, dec_targ_s, soma_tau_ms
        ) = _extract_current_kinetics(i_soma_vc, i_soma_peak_nA, t_soma_ipeak)

        dt_mcsomapeak_somaclampeak = t_soma_ipeak - t_mcsomapeak

        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "v_hold_mV": float(v_hold),
            "rs_mohm": float(rs_mohm),
            "i_hold_nA": float(i_hold_nA),
            "mc_soma_ap_amp_mV": float(mc_soma_ap_amp),
            "mc_seg_ap_amp_mV": float(mc_seg_ap_amp),
            "gc_gemm_escape_amp_mV": float(gc_gemm_escape_amp),
            "i_ampa_local_peak_nA": float(i_local_peak_nA),
            "i_soma_vc_peak_nA": float(i_soma_peak_nA),
            "soma_to_local_peak_ratio": float(peak_attenuation_ratio),
            "q_ampa_local_pC": float(q_local_pC),
            "q_soma_vc_pC": float(q_soma_pC),
            "soma_to_local_charge_ratio": float(charge_transfer_ratio),
            "i_ampa_local_rise_10_90_ms": float(local_rise_ms),
            "i_soma_vc_rise_10_90_ms": float(soma_rise_ms),
            "i_ampa_local_decay_tau_ms": float(local_tau_ms),
            "i_soma_vc_decay_tau_ms": float(soma_tau_ms),
            "dt_mcsomapeak_somaclampeak_ms": float(dt_mcsomapeak_somaclampeak),
        }

        eval_points = {
            "t": t,
            "stim_time": stim_time,
            "v_hold": v_hold,
            "rs_mohm": rs_mohm,
            "v_mc_soma": v_mc_soma,
            "v_mc_soma_base": v_mc_soma_base,
            "t_mcsomapeak": t_mcsomapeak,
            "v_mc_soma_peak": v_mc_soma_peak,
            "v_mc_seg": v_mc_seg,
            "v_mc_seg_base": v_mc_seg_base,
            "t_mcsegpeak": t_mcsegpeak,
            "v_mc_seg_peak": v_mc_seg_peak,
            "v_gc_gemm": v_gc_gemm,
            "v_gc_gemm_base": v_gc_gemm_base,
            "t_gcgemmpeak": float(t[idx_gc_gemm_peak]),
            "v_gc_gemm_peak": v_gc_gemm_peak,
            "i_ampa_local": i_ampa_local,
            "t_local_ipeak": t_local_ipeak,
            "i_local_peak_nA": i_local_peak_nA,
            "i_soma_vc": i_soma_vc,
            "t_soma_ipeak": t_soma_ipeak,
            "i_soma_peak_nA": i_soma_peak_nA,
            "t_10": t_10_s,
            "t_90": t_90_s,
            "i_10": i_10_s,
            "i_90": i_90_s,
            "t_decay": t_dec_s,
            "decay_target": dec_targ_s,
        }

        print("\n" + "=" * 68)
        print(
            f" SOMATIC VOLTAGE-CLAMP AMPA EPSC (V_hold={v_hold:.0f} mV, Rs={rs_mohm:.0f} MOhm) "
            f"[dend({self.mc_dend_pos:.2f}) -> gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 68)
        print("  [Local Synapse vs. Somatic Clamp Filtering]")
        print(
            f"    • Local Gemmule Peak (I_AMPA)  : {i_local_peak_nA * 1e3:.2f} pA ({i_local_peak_nA:.4f} nA)"
        )
        print(
            f"    • Somatic Clamp Peak (Schoppa) : {i_soma_peak_nA * 1e3:.2f} pA ({i_soma_peak_nA:.4f} nA)"
        )
        print(f"    • Somatic / Local Peak Ratio   : {peak_attenuation_ratio:.4f}")
        print(f"    • Local vs. Somatic Charge (Q) : {q_local_pC:.4f} pC -> {q_soma_pC:.4f} pC (ratio: {charge_transfer_ratio:.4f})")
        print("  [Kinetics & Space-Clamp Error]")
        print(f"    • Rise 10-90% (Local -> Soma)  : {local_rise_ms:.2f} ms -> {soma_rise_ms:.2f} ms")
        print(f"    • Decay Tau   (Local -> Soma)  : {local_tau_ms:.2f} ms -> {soma_tau_ms:.2f} ms")
        print(f"    • Gemmule Voltage Escape       : +{gc_gemm_escape_amp:.2f} mV (from {v_gc_gemm_base:.1f} mV)")
        print(f"    • Latency MC AP -> Soma EPSC   : {dt_mcsomapeak_somaclampeak:.2f} ms")
        print("=" * 68 + "\n")

        if export_csv:
            import pandas as pd

            df_rows = [
                {"Metric": "v_hold", "Value": round(v_hold, 2), "Unit": "mV"},
                {"Metric": "rs_mohm", "Value": round(rs_mohm, 2), "Unit": "MOhm"},
                {"Metric": "i_ampa_local_peak", "Value": round(i_local_peak_nA, 4), "Unit": "nA"},
                {"Metric": "i_soma_vc_peak", "Value": round(i_soma_peak_nA, 4), "Unit": "nA"},
                {"Metric": "soma_to_local_peak_ratio", "Value": round(peak_attenuation_ratio, 4), "Unit": "Fraction"},
                {"Metric": "q_ampa_local", "Value": round(q_local_pC, 4), "Unit": "pC"},
                {"Metric": "q_soma_vc", "Value": round(q_soma_pC, 4), "Unit": "pC"},
                {"Metric": "soma_to_local_charge_ratio", "Value": round(charge_transfer_ratio, 4), "Unit": "Fraction"},
                {"Metric": "i_ampa_local_rise_10_90", "Value": round(local_rise_ms, 3), "Unit": "ms"},
                {"Metric": "i_soma_vc_rise_10_90", "Value": round(soma_rise_ms, 3), "Unit": "ms"},
                {"Metric": "i_ampa_local_decay_tau", "Value": round(local_tau_ms, 3), "Unit": "ms"},
                {"Metric": "i_soma_vc_decay_tau", "Value": round(soma_tau_ms, 3), "Unit": "ms"},
                {"Metric": "gc_gemm_escape_amp", "Value": round(gc_gemm_escape_amp, 3), "Unit": "mV"},
                {"Metric": "dt_mcsomapeak_somaclampeak", "Value": round(dt_mcsomapeak_somaclampeak, 3), "Unit": "ms"},
            ]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGCAmpaCharacterizer] Somatic VC metrics exported to: {csv_path}")

        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            )
            self._plot_somatic_vc_verification(eval_points, metrics, plot_path)

        # Clean up clamp reference
        self.stimuli.clear()
        return metrics

    def _plot_somatic_vc_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """
        Generates a 5-panel verification plot comparing local gemmule AMPA current
        against the somatically recorded voltage-clamp EPSC (Schoppa et al. configuration).
        """
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 2.0
        t_zoom_max = max(p["t_soma_ipeak"] + 25.0, p["t_local_ipeak"] + 25.0)

        fig, axes = plt.subplots(5, 1, figsize=(11, 14), sharex=True)

        # -------------------------------------------------------------
        # 1. MC Soma AP
        # -------------------------------------------------------------
        ax = axes[0]
        ax.plot(t, p["v_mc_soma"], color="black", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mc_soma_base"], color="gray", ls=":", lw=1.2, label=f"Base: {p['v_mc_soma_base']:.1f} mV")
        ax.plot(p["t_mcsomapeak"], p["v_mc_soma_peak"], "ro", ms=7, zorder=5,
                label=f"Peak: {p['v_mc_soma_peak']:.1f} mV")
        ax.annotate(
            "", xy=(p["t_mcsomapeak"], p["v_mc_soma_peak"]),
            xytext=(p["t_mcsomapeak"], p["v_mc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.text(
            p["t_mcsomapeak"] + 0.5, (p["v_mc_soma_peak"] + p["v_mc_soma_base"]) / 2,
            f"  mc_soma_ap_amp = {m['mc_soma_ap_amp_mV']:.1f} mV",
            color="crimson", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="crimson"),
        )
        ax.axvline(p["t_mcsomapeak"], color="crimson", ls="--", alpha=0.5, lw=1.2)
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell AP", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 2. MC Presynaptic Lateral Dendrite Potential
        # -------------------------------------------------------------
        ax = axes[1]
        ax.plot(t, p["v_mc_seg"], color="firebrick", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_seg_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsegpeak"], p["v_mc_seg_peak"], "ro", ms=7, zorder=5,
                label=f"Peak: {p['v_mc_seg_peak']:.1f} mV")
        ax.annotate(
            "", xy=(p["t_mcsegpeak"], p["v_mc_seg_peak"]),
            xytext=(p["t_mcsegpeak"], p["v_mc_seg_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.text(
            p["t_mcsegpeak"] + 0.5, (p["v_mc_seg_peak"] + p["v_mc_seg_base"]) / 2,
            f"  mc_seg_ap_amp = {m['mc_seg_ap_amp_mV']:.1f} mV",
            color="firebrick", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="firebrick"),
        )
        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title(
            f"2. Mitral cell Lateral Dendrite potential (dend {self.mc_dend_pos:.1f})",
            fontsize=11, loc="left", fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 3. Local Gemmule AMPA Current (True Synaptic Current)
        # -------------------------------------------------------------
        ax = axes[2]
        ax.plot(t, p["i_ampa_local"] * 1e3, color="darkmagenta", lw=1.6, label="Local I_AMPA (gemmule)")
        mask_q = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q], 0, p["i_ampa_local"][mask_q] * 1e3,
            color="mediumpurple", alpha=0.2, label=f"Q_local = {m['q_ampa_local_pC']:.4f} pC",
        )
        ax.plot(p["t_local_ipeak"], p["i_local_peak_nA"] * 1e3, "mo", ms=7, zorder=5)
        ax.annotate(
            f"  Local Peak = {m['i_ampa_local_peak_nA'] * 1e3:.2f} pA "
            f"(Rise: {m['i_ampa_local_rise_10_90_ms']:.2f} ms, Tau: {m['i_ampa_local_decay_tau_ms']:.2f} ms)",
            xy=(p["t_local_ipeak"], p["i_local_peak_nA"] * 1e3),
            xytext=(p["t_local_ipeak"] + 1.5, p["i_local_peak_nA"] * 1e3 * 0.90),
            color="darkmagenta", fontweight="bold", fontsize=9,
            arrowprops=dict(arrowstyle="->", color="darkmagenta", lw=1.2),
        )
        ax.set_ylabel("Local I_AMPA (pA)", fontweight="bold")
        ax.set_title("3. Local AMPA synaptic current at GC gemmule", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 4. GC Gemmule Space-Clamp Voltage Escape
        # -------------------------------------------------------------
        ax = axes[3]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.6, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        ax.axhline(p["v_gc_gemm_base"], color="gray", ls=":", lw=1.2,
                   label=f"Base: {p['v_gc_gemm_base']:.1f} mV (Soma clamped at {p['v_hold']:.0f} mV)")
        ax.plot(p["t_gcgemmpeak"], p["v_gc_gemm_peak"], "o", color="darkorange", ms=7, zorder=5)
        ax.annotate(
            "", xy=(p["t_gcgemmpeak"], p["v_gc_gemm_peak"]),
            xytext=(p["t_gcgemmpeak"], p["v_gc_gemm_base"]),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.8),
        )
        ax.text(
            p["t_gcgemmpeak"] + 0.8, (p["v_gc_gemm_peak"] + p["v_gc_gemm_base"]) / 2,
            f"  Space-clamp escape = +{m['gc_gemm_escape_amp_mV']:.2f} mV",
            color="darkorange", fontweight="bold", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="darkorange"),
        )
        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("4. GC Gemmule head voltage escape during somatic clamp", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        # -------------------------------------------------------------
        # 5. Somatic Voltage-Clamp EPSC (Schoppa et al. Measurement)
        # -------------------------------------------------------------
        ax = axes[4]
        ax.plot(t, p["i_soma_vc"] * 1e3, color="navy", lw=1.8, label=f"Somatic VC EPSC (V_hold={p['v_hold']:.0f} mV)")
        ax.plot(t, p["i_ampa_local"] * 1e3, color="darkmagenta", lw=1.0, ls="--", alpha=0.45, label="Local I_AMPA (ref)")
        ax.fill_between(
            t[mask_q], 0, p["i_soma_vc"][mask_q] * 1e3,
            color="cornflowerblue", alpha=0.25,
            label=f"Q_soma = {m['q_soma_vc_pC']:.4f} pC (ratio: {m['soma_to_local_charge_ratio']:.2f})",
        )

        ax.plot(p["t_soma_ipeak"], p["i_soma_peak_nA"] * 1e3, "o", color="navy", ms=7, zorder=5)
        ax.annotate(
            f"  Somatic EPSC Peak = {m['i_soma_vc_peak_nA'] * 1e3:.2f} pA "
            f"(Soma/Local = {m['soma_to_local_peak_ratio']:.2f})",
            xy=(p["t_soma_ipeak"], p["i_soma_peak_nA"] * 1e3),
            xytext=(p["t_soma_ipeak"] + 2.0, p["i_soma_peak_nA"] * 1e3 * 0.92),
            color="navy", fontweight="bold", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="navy"),
            arrowprops=dict(arrowstyle="->", color="navy", lw=1.2),
        )

        if not np.isnan(p["t_10"]) and not np.isnan(p["t_90"]):
            ax.plot([p["t_10"], p["t_90"]], [p["i_10"] * 1e3, p["i_90"] * 1e3], "co", ms=6)
            ax.annotate(
                "", xy=(p["t_90"], p["i_90"] * 1e3), xytext=(p["t_10"], p["i_10"] * 1e3),
                arrowprops=dict(arrowstyle="<->", color="teal", lw=1.6),
            )
            ax.text(
                p["t_10"] - 0.5, (p["i_10"] + p["i_90"]) * 0.5e3,
                f"Rise 10-90%: {m['i_soma_vc_rise_10_90_ms']:.2f} ms  ",
                ha="right", color="teal", fontweight="bold", fontsize=8,
            )

        if not np.isnan(p["t_decay"]):
            ax.plot(p["t_decay"], p["decay_target"] * 1e3, "s", color="darkorange", ms=6, label="1/e Target")
            ax.annotate(
                "", xy=(p["t_decay"], p["decay_target"] * 1e3),
                xytext=(p["t_soma_ipeak"], p["decay_target"] * 1e3),
                arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.6),
            )
            ax.text(
                (p["t_soma_ipeak"] + p["t_decay"]) / 2,
                p["decay_target"] * 1e3 + (p["i_soma_peak_nA"] * 0.06e3),
                f"tau_decay: {m['i_soma_vc_decay_tau_ms']:.2f} ms",
                ha="center", color="darkorange", fontweight="bold", fontsize=8,
            )

        ax.set_ylabel("Somatic EPSC (pA)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title(
            f"5. Granule Cell Somatic Voltage-Clamp EPSC (Schoppa et al. configuration, Rs={p['rs_mohm']:.0f} MOhm)",
            fontsize=11, loc="left", fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        ax.set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Somatic VC AMPA EPSC validation | MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13, fontweight="bold", y=0.995,
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"[MCGCAmpaCharacterizer] Somatic VC verification plot saved to: {save_path}")



def execute_AMPA_evaluation():
    """
    LEGACY:
    gc_params = {
        "RM": 30e3, "Ra": 80, "cm": 2.0,
        "dend_gbar_nax": 20e-3, "dend_tau_cad": 120, "shaft_Ra": 800
    }
    """
    char = MCGCAmpaCharacterizer(
        save_dir=c.AMPA_TEST_DIR,
        neuron_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        syn_params=c.AMPA_PARAMS,
        mc_dend_pos=c.MC_DDT_POS,       # Synapse location along MC lateral dendrite
        gc_apic_pos=c.GC_DDT_POS,       # Dynamic gemmule placement along GC apical dendrite
        stim_target=c.AMPA_STIM_SEC,    # Current injection target ('soma' or 'dend')
        mc_params=c.MC_PARAMS,
        gc_params=c.GC_PARAMS,
        mc_vinit=c.MC_TARGET_VREST,
        gc_vinit=c.GC_TARGET_VREST,
    )

    # 3. Multi-pulse current clamp protocol (3 evoked spikes in MC)
    results = char.run(
        stim_times=[75*(i+1) for i in range(5)],
        stim_amps=c.AMPA_STIM_AMP,        # Injected current amplitude (nA)
        stim_dur=c.AMPA_STIM_DUR,         # Pulse duration (ms)
        sim_time=500,       # Total simulation duration (ms)
        filename="mc_gc_ampa_train.png",
    )

    metrics = char.measure_unitary_transmission(
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        stim_time=c.AMPA_STIM_DEL,
        stim_amp=c.AMPA_STIM_AMP,
        stim_dur=c.AMPA_STIM_DUR,
        sim_time=150.0,
    )

    graded_data = char.plot_graded_response(
        v_post=-60.0,  # Holding postsynaptic voltage
        v_pre_range=(-80.0, 30.0),  # Presynaptic voltage sweep range
        filename="ampa_graded_static.png"
    )

    char.run_mc_spatial_attenuation_sweep(
        mc_positions=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        stim_time=c.AMPA_STIM_DEL,
        stim_amp=c.AMPA_STIM_AMP,
        stim_dur=c.AMPA_STIM_DUR,
        sim_time=200.0,
        filename="ampa_mc_loc_sweep.html",
    )

    char.run_gc_spatial_attenuation_sweep(
        gc_positions=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        stim_time=c.AMPA_STIM_DEL,
        stim_amp=c.AMPA_STIM_AMP,
        stim_dur=c.AMPA_STIM_DUR,
        sim_time=200.0,
        filename="ampa_gc_loc_sweep.html",
    )

    vc_metrics = char.measure_somatic_vc_epsc(
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        v_hold=-75.0,  # Schoppa et al. somatic holding potential (-70 to -80 mV)
        rs_mohm=10.0,  # Schoppa et al. uncompensated series resistance (< 15 MOhm)
        stim_time=c.AMPA_STIM_DEL,
        stim_amp=c.AMPA_STIM_AMP,
        stim_dur=c.AMPA_STIM_DUR,
        sim_time=150.0,
    )

if __name__ == "__main__":
    execute_AMPA_evaluation()