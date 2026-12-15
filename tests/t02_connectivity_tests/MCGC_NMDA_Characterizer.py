import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from neuron import h

from tests.t02_connectivity_tests.BaseSynapseCharacterizer import BaseSynapseCharacterizer
from src.model.mod00_cells.MC_branched import Mitral
from src.model.mod00_cells.GC import Granule
from conn00_helpers import balance_and_initialize
import connectivity_test_config as c

logger = logging.getLogger(__name__)


class MCGCNmdaCharacterizer(BaseSynapseCharacterizer):
    """
    Validation and characterization suite for the Mitral -> Granule NMDA synapse
    (gradNMDA_cai_twostate / gradNMDA_cai / gradNMDA) on dynamic gemmule spines.
    """

    def __init__(
        self,
        save_dir: Union[str, Path],
        neuron_files_dir: Union[str, Path] = c.NRN_ENVI_PATH,
        envi_name: str = c.NRN_ENVI_NAME,
        syn_params: Optional[Dict[str, Any]] = c.NMDA_PARAMS,
        mc_dend_pos: float = c.MC_DDT_POS,
        gc_apic_pos: float = c.GC_DDT_POS,
        stim_target: str = c.NMDA_STIM_SEC,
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

        # Copy dictionary so per-protocol Mg2+ updates do not mutate global config
        self.syn_params = dict(syn_params) if syn_params is not None else {}

        self.mc_dend_pos = float(mc_dend_pos)
        self.gc_apic_pos = float(gc_apic_pos)
        self.stim_target = stim_target.lower()
        self.stim_dend_pos = float(stim_dend_pos)

        self.mc_params = mc_params or {}
        self.gc_params = gc_params or {}
        self.mc_vinit = float(mc_vinit)
        self.gc_vinit = float(gc_vinit)

        self.gemm_body = None
        self.mc_syn_seg = None
        self.mc_stim_seg = None

    # -------------------------------------------------------------------------
    # State Cleanup & Network Construction
    # -------------------------------------------------------------------------
    def _reset_nrn_state(self):
        """
        Destroys existing point processes, pointers, and recordings BEFORE rebuilding
        cells so no C++ reference points to a garbage-collected Section (prevents SIGSEGV).
        """
        self.stimuli.clear()
        self.synapses.clear()
        self.recordings.clear()
        self.gemm_body = None
        self.mc_syn_seg = None
        self.mc_stim_seg = None
        self.cell_a = None
        self.cell_b = None
        h.t = 0.0

    def _set_mg_concentration(self, mg_conc: float):
        """Applies external Mg2+ concentration across RANGE and GLOBAL scopes."""
        mg_val = float(mg_conc)
        self.syn_params["mg"] = mg_val

        if "NMDA" in self.synapses and hasattr(self.synapses["NMDA"], "mg"):
            self.synapses["NMDA"].mg = mg_val
        if hasattr(h, "mg_gradNMDA_cai_twostate"):
            h.mg_gradNMDA_cai_twostate = mg_val
        if hasattr(h, "mg_gradNMDA_cai"):
            h.mg_gradNMDA_cai = mg_val
        if hasattr(h, "mg_gradNMDA"):
            h.mg_gradNMDA = mg_val

    def _build_cells(self):
        """Instantiates MC and GC, allocating a dynamic gemmule on the GC apical tree."""
        self.cell_a = Mitral(gid=0, **self.mc_params)
        self.cell_b = Granule(gid=1, **self.gc_params)

        # Resolve MC lateral dendrite section (handles single dend or 3-branch dends)
        mc_dend_sec = (
            self.cell_a.dends[0]
            if hasattr(self.cell_a, "dends") and len(self.cell_a.dends) > 0
            else self.cell_a.dend
        )
        self.mc_syn_seg = mc_dend_sec(self.mc_dend_pos)

        # Resolve MC stimulation segment
        if self.stim_target == "soma":
            self.mc_stim_seg = self.cell_a.soma(0.5)
        elif self.stim_target in ("dend", "lateral_dend"):
            self.mc_stim_seg = mc_dend_sec(self.stim_dend_pos)
        else:
            raise ValueError(
                f"Unknown stim_target '{self.stim_target}'. Must be 'soma' or 'dend'."
            )

        # Dynamic spine allocation on GC (must precede leak balancing)
        self.gemm_body = self.cell_b.add_gemmule(location=self.gc_apic_pos)

    def _build_synapses(self):
        """Instantiates gradNMDA_cai_twostate (or fallback) on the gemmule head."""
        gc_gemm = self.gemm_body(0.5)

        if hasattr(h, "gradNMDA_cai_twostate"):
            s_nmda = h.gradNMDA_cai_twostate(gc_gemm)
            s_nmda.ca_ratio = self.syn_params.get("ca_ratio", 0.1)
            s_nmda.alpha_T = self.syn_params.get("alpha_T", 1.0)
            s_nmda.beta_T = self.syn_params.get("beta_T", 0.35)
        elif hasattr(h, "gradNMDA_cai"):
            logger.warning("gradNMDA_cai_twostate not found; falling back to gradNMDA_cai.")
            s_nmda = h.gradNMDA_cai(gc_gemm)
            s_nmda.ca_ratio = self.syn_params.get("ca_ratio", 0.1)
        else:
            logger.warning("gradNMDA_cai not found; falling back to gradNMDA.")
            s_nmda = h.gradNMDA(gc_gemm)

        # Wire presynaptic voltage pointer
        h.setpointer(self.mc_syn_seg._ref_v, "vpre", s_nmda)

        # Configure kinetics and parameters
        s_nmda.gmax = self.syn_params.get("gmax", 1e-3)
        s_nmda.thetasyn = self.syn_params.get("thetasyn", 0.0)
        s_nmda.sigma = self.syn_params.get("sigma", 2.0)
        s_nmda.alpha = self.syn_params.get("alpha", 0.12)
        s_nmda.beta = self.syn_params.get("beta", 0.00292)
        s_nmda.e = self.syn_params.get("e", 0.0)

        self.synapses = {"NMDA": s_nmda}
        self._set_mg_concentration(self.syn_params.get("mg", 1.0))

    def _setup_recordings(self):
        """Monitors voltages, synaptic currents, gating states, and calcium dynamics."""
        syn = self.synapses["NMDA"]
        gc_gemm = self.gemm_body(0.5)

        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            "v_mc_stim": h.Vector().record(self.mc_stim_seg._ref_v),
            "v_mc_syn": h.Vector().record(self.mc_syn_seg._ref_v),
            "v_gc_gemm": h.Vector().record(gc_gemm._ref_v),
            "v_gc_soma": h.Vector().record(self.cell_b.soma(0.5)._ref_v),
            "i_nmda": h.Vector().record(syn._ref_i),
            "s_open": h.Vector().record(syn._ref_s),
        }

        if hasattr(syn, "_ref_B"):
            self.recordings["b_mg"] = h.Vector().record(syn._ref_B)
        if hasattr(syn, "_ref_T"):
            self.recordings["T_cleft"] = h.Vector().record(syn._ref_T)
        if hasattr(syn, "_ref_ica"):
            self.recordings["ica_nmda"] = h.Vector().record(syn._ref_ica)
        if hasattr(gc_gemm, "_ref_cai"):
            self.recordings["cai_gemm"] = h.Vector().record(gc_gemm._ref_cai)

    def _init_simulation(self):
        """Balances leak currents and initializes MC and GC at their respective V_init."""
        balance_and_initialize({
            self.cell_a: self.mc_vinit,
            self.cell_b: self.gc_vinit,
        })

    # -------------------------------------------------------------------------
    # Shared Kinetics Extraction Helper
    # -------------------------------------------------------------------------
    @staticmethod
    def _extract_current_kinetics(
        t: np.ndarray,
        i_trace: np.ndarray,
        i_peak: float,
        t_peak: float,
        stim_time: float,
        threshold: float = 1e-6,
    ):
        """Computes 10-90% rise time and 1/e decay time constant for an inward current trace."""
        i_10 = 0.10 * i_peak
        i_90 = 0.90 * i_peak
        pre_idx = np.where((t <= t_peak) & (t >= stim_time))[0]

        t_10, t_90, rise_ms = np.nan, np.nan, np.nan
        if len(pre_idx) > 0 and i_peak > threshold:
            sub_t = t[pre_idx]
            sub_i = i_trace[pre_idx]
            c10 = np.where(sub_i >= i_10)[0]
            c90 = np.where(sub_i >= i_90)[0]
            if len(c10) > 0 and len(c90) > 0:
                t_10 = float(sub_t[c10[0]])
                t_90 = float(sub_t[c90[0]])
                rise_ms = t_90 - t_10

        decay_targ = i_peak / np.e
        post_idx = np.where(t >= t_peak)[0]
        t_dec, tau_ms = np.nan, np.nan
        if len(post_idx) > 0 and i_peak > threshold:
            sub_t_p = t[post_idx]
            sub_i_p = i_trace[post_idx]
            c_dec = np.where(sub_i_p <= decay_targ)[0]
            if len(c_dec) > 0:
                t_dec = float(sub_t_p[c_dec[0]])
                tau_ms = t_dec - t_peak

        return t_10, t_90, i_10, i_90, rise_ms, t_dec, decay_targ, tau_ms

    # -------------------------------------------------------------------------
    # Protocol 1: Unitary Current-Clamp Response
    # -------------------------------------------------------------------------
    def measure_unitary_transmission(
        self,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        mg_conc: float = 1.0,
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 450.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_nmda_unitary",
    ) -> Dict[str, Any]:
        """
        Quantitatively evaluates unitary NMDA synaptic transmission evoked by a single MC AP.
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)
        self.syn_params["mg"] = float(mg_conc)

        self._reset_nrn_state()
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # Place single current clamp on MC
        clamp = h.IClamp(self.mc_stim_seg)
        clamp.delay = stim_time
        clamp.dur = stim_dur
        clamp.amp = stim_amp
        self.stimuli.append(clamp)

        self._init_simulation()
        h.continuerun(sim_time)

        # Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_soma = np.array(self.recordings["v_mc_stim"])
        v_mc_seg = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_nmda = np.array(self.recordings["i_nmda"])
        s_open = np.array(self.recordings["s_open"])
        b_mg = (
            np.array(self.recordings["b_mg"])
            if "b_mg" in self.recordings
            else 1.0 / (1.0 + np.exp(-0.062 * v_gc_gemm) * (mg_conc / 3.57))
        )
        cai_gemm = (
            np.array(self.recordings["cai_gemm"])
            if "cai_gemm" in self.recordings
            else np.zeros_like(t)
        )

        # Baseline calculation (1 ms prior to stimulus onset)
        base_idx = max(0, min(int((stim_time - 1.0) / dt), len(t) - 1))
        v_mc_soma_base = float(v_mc_soma[base_idx])
        v_mc_seg_base = float(v_mc_seg[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        v_gc_soma_base = float(v_gc_soma[base_idx])
        cai_base = float(cai_gemm[base_idx])

        # Post-stimulus windowing for peak detection (t >= stim_time)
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

        # Stage Delays
        dt_mcsomapeak_mcsegpeak = t_mcsegpeak - t_mcsomapeak
        dt_mcsegpeak_gcgemmpeak = t_gcgemmpeak - t_mcsegpeak
        dt_gcgemmpeak_gcsomapeak = t_gcsomapeak - t_gcgemmpeak
        dt_mcsomapeak_gcsomapeak = t_gcsomapeak - t_mcsomapeak

        # Synaptic Current (I_NMDA) Kinetics & Charge
        i_inward = -i_nmda
        idx_i_peak = stim_indices[np.argmax(i_inward[stim_mask])]
        i_nmda_peak_nA = float(i_inward[idx_i_peak])
        t_i_peak = float(t[idx_i_peak])

        q_nmda_pC = float(np.sum(np.maximum(0.0, i_inward[stim_mask])) * dt)

        (
            t_10, t_90, i_10, i_90, rise_time_10_90,
            t_decay, decay_target, decay_tau
        ) = self._extract_current_kinetics(
            t, i_inward, i_nmda_peak_nA, t_i_peak, stim_time, threshold=1e-5
        )

        # Postsynaptic Calcium Kinetics & 1/e Decay
        idx_cai_peak = stim_indices[np.argmax(cai_gemm[stim_mask])]
        cai_peak = float(cai_gemm[idx_cai_peak])
        t_cai_peak = float(t[idx_cai_peak])
        delta_cai = cai_peak - cai_base

        cai_decay_target = cai_base + (delta_cai / np.e)
        post_cai_indices = np.where(t >= t_cai_peak)[0]
        t_cai_decay, cai_decay_tau = np.nan, np.nan
        if len(post_cai_indices) > 0 and delta_cai > 1e-7:
            sub_t_cai = t[post_cai_indices]
            sub_cai = cai_gemm[post_cai_indices]
            cross_cai = np.where(sub_cai <= cai_decay_target)[0]
            if len(cross_cai) > 0:
                t_cai_decay = float(sub_t_cai[cross_cai[0]])
                cai_decay_tau = t_cai_decay - t_cai_peak

        # Gating variables
        s_open_max = float(np.max(s_open[stim_mask]))
        b_mg_at_peak_v = float(b_mg[idx_gc_gemm_peak])

        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "mg_conc_mM": float(mg_conc),
            "mc_soma_ap_amp_mV": float(mc_soma_ap_amp),
            "mc_seg_ap_amp_mV": float(mc_seg_ap_amp),
            "f_release_max": float(f_release_max),
            "gc_gemm_epsp_amp_mV": float(gc_gemm_epsp_amp),
            "gc_soma_epsp_amp_mV": float(gc_soma_epsp_amp),
            "gemm_to_soma_transfer_ratio": float(transfer_ratio),
            "i_nmda_peak_nA": float(i_nmda_peak_nA),
            "q_nmda_pC": float(q_nmda_pC),
            "i_nmda_rise_10_90_ms": float(rise_time_10_90),
            "i_nmda_decay_tau_ms": float(decay_tau),
            "s_open_max": float(s_open_max),
            "b_mg_at_peak_epsp": float(b_mg_at_peak_v),
            "delta_cai_mM": float(delta_cai),
            "cai_decay_tau_ms": float(cai_decay_tau),
            "dt_mcsomapeak_mcsegpeak_ms": float(dt_mcsomapeak_mcsegpeak),
            "dt_mcsegpeak_gcgemmpeak_ms": float(dt_mcsegpeak_gcgemmpeak),
            "dt_gcgemmpeak_gcsomapeak_ms": float(dt_gcgemmpeak_gcsomapeak),
            "dt_mcsomapeak_gcsomapeak_ms": float(dt_mcsomapeak_gcsomapeak),
        }

        eval_points = {
            "t": t,
            "v_mc_soma": v_mc_soma,
            "v_mc_seg": v_mc_seg,
            "v_gc_gemm": v_gc_gemm,
            "v_gc_soma": v_gc_soma,
            "i_inward": i_inward,
            "s_open": s_open,
            "b_mg": b_mg,
            "cai_gemm": cai_gemm,
            "stim_time": stim_time,
            "v_mc_soma_base": v_mc_soma_base,
            "v_mc_seg_base": v_mc_seg_base,
            "v_gc_gemm_base": v_gc_gemm_base,
            "v_gc_soma_base": v_gc_soma_base,
            "cai_base": cai_base,
            "t_mcsomapeak": t_mcsomapeak,
            "v_mc_soma_peak": v_mc_soma_peak,
            "t_mcsegpeak": t_mcsegpeak,
            "v_mc_seg_peak": v_mc_seg_peak,
            "t_gcgemmpeak": t_gcgemmpeak,
            "v_gc_gemm_peak": v_gc_gemm_peak,
            "t_gcsomapeak": t_gcsomapeak,
            "v_gc_soma_peak": v_gc_soma_peak,
            "t_i_peak": t_i_peak,
            "i_nmda_peak_nA": i_nmda_peak_nA,
            "t_10": t_10,
            "t_90": t_90,
            "i_10": i_10,
            "i_90": i_90,
            "t_decay": t_decay,
            "decay_target": decay_target,
            "t_cai_peak": t_cai_peak,
            "cai_peak": cai_peak,
            "t_cai_decay": t_cai_decay,
            "cai_decay_target": cai_decay_target,
        }

        print("\n" + "=" * 70)
        print(
            f" UNITARY NMDA TRANSMISSION [Mg2+ = {mg_conc:.1f} mM | "
            f"MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 70)
        print("  [Amplitudes & Release]")
        print(f"    • MC Soma AP Amplitude         : {metrics['mc_soma_ap_amp_mV']:.2f} mV")
        print(f"    • MC Synapse Segment AP Amp    : {metrics['mc_seg_ap_amp_mV']:.2f} mV")
        print(f"    • gradNMDA Release Drive F     : {metrics['f_release_max']:.4f}")
        print(f"    • GC Gemmule EPSP Amplitude    : {metrics['gc_gemm_epsp_amp_mV']:.3f} mV")
        print(f"    • GC Soma EPSP Amplitude       : {metrics['gc_soma_epsp_amp_mV']:.4f} mV")
        print(f"    • Gemmule-to-Soma Transfer     : {metrics['gemm_to_soma_transfer_ratio']:.4f}")
        print("  [Synaptic Current, Gating & Calcium]")
        print(f"    • Peak Inward Current (I_NMDA) : {metrics['i_nmda_peak_nA']:.5f} nA")
        print(f"    • Total Charge Influx (Q_NMDA) : {metrics['q_nmda_pC']:.4f} pC")
        print(f"    • 10-90% Current Rise Time     : {metrics['i_nmda_rise_10_90_ms']:.2f} ms")
        print(f"    • Current Decay Tau (1/e)      : {metrics['i_nmda_decay_tau_ms']:.2f} ms")
        print(f"    • Peak Open Fraction (s_max)   : {metrics['s_open_max']:.4f}")
        print(f"    • Mg Unblock Factor B(V)       : {metrics['b_mg_at_peak_epsp']:.4f} (at peak EPSP)")
        print(f"    • Gemmule [Ca2+]i Elevation    : {metrics['delta_cai_mM'] * 1e3:.4f} uM")
        print(f"    • [Ca2+]i Decay Tau (1/e)      : {metrics['cai_decay_tau_ms']:.2f} ms")
        print("  [Stage Delays]")
        print(f"    • dt_mcsomapeak_mcsegpeak      : {metrics['dt_mcsomapeak_mcsegpeak_ms']:.2f} ms")
        print(f"    • dt_mcsegpeak_gcgemmpeak      : {metrics['dt_mcsegpeak_gcgemmpeak_ms']:.2f} ms")
        print(f"    • dt_gcgemmpeak_gcsomapeak     : {metrics['dt_gcgemmpeak_gcsomapeak_ms']:.2f} ms")
        print(f"    • dt_mcsomapeak_gcsomapeak     : {metrics['dt_mcsomapeak_gcsomapeak_ms']:.2f} ms")
        print("=" * 70 + "\n")

        if export_csv:
            df_rows = [
                {"Metric": "mc_soma_ap_amp", "Value": round(metrics["mc_soma_ap_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "mc_seg_ap_amp", "Value": round(metrics["mc_seg_ap_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "f_release_max", "Value": round(metrics["f_release_max"], 4), "Unit": "Fraction"},
                {"Metric": "gc_gemm_epsp_amp", "Value": round(metrics["gc_gemm_epsp_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "gc_soma_epsp_amp", "Value": round(metrics["gc_soma_epsp_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "gemm_to_soma_transfer_ratio", "Value": round(metrics["gemm_to_soma_transfer_ratio"], 4), "Unit": "Fraction"},
                {"Metric": "i_nmda_peak", "Value": round(metrics["i_nmda_peak_nA"], 5), "Unit": "nA"},
                {"Metric": "q_nmda", "Value": round(metrics["q_nmda_pC"], 4), "Unit": "pC"},
                {"Metric": "i_nmda_rise_10_90", "Value": round(metrics["i_nmda_rise_10_90_ms"], 3), "Unit": "ms"},
                {"Metric": "i_nmda_decay_tau", "Value": round(metrics["i_nmda_decay_tau_ms"], 3), "Unit": "ms"},
                {"Metric": "s_open_max", "Value": round(metrics["s_open_max"], 4), "Unit": "Fraction"},
                {"Metric": "b_mg_at_peak_epsp", "Value": round(metrics["b_mg_at_peak_epsp"], 4), "Unit": "Fraction"},
                {"Metric": "delta_cai", "Value": round(metrics["delta_cai_mM"] * 1e3, 4), "Unit": "uM"},
                {"Metric": "cai_decay_tau", "Value": round(metrics["cai_decay_tau_ms"], 3), "Unit": "ms"},
                {"Metric": "dt_mcsomapeak_mcsegpeak", "Value": round(metrics["dt_mcsomapeak_mcsegpeak_ms"], 3), "Unit": "ms"},
                {"Metric": "dt_mcsegpeak_gcgemmpeak", "Value": round(metrics["dt_mcsegpeak_gcgemmpeak_ms"], 3), "Unit": "ms"},
                {"Metric": "dt_gcgemmpeak_gcsomapeak", "Value": round(metrics["dt_gcgemmpeak_gcsomapeak_ms"], 3), "Unit": "ms"},
                {"Metric": "dt_mcsomapeak_gcsomapeak", "Value": round(metrics["dt_mcsomapeak_gcsomapeak_ms"], 3), "Unit": "ms"},
            ]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_mg{mg_conc:.1f}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGCNmdaCharacterizer] Unitary metrics exported to: {csv_path}")

        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_mg{mg_conc:.1f}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            )
            self._plot_unitary_verification(eval_points, metrics, plot_path)

        return metrics

    # -------------------------------------------------------------------------
    # Unitary Verification Plotter (7 Subplots)
    # -------------------------------------------------------------------------
    def _plot_unitary_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """
        Renders a 7-panel verification figure where all measurement metrics,
        baselines, amplitudes, and stage-by-stage latencies are presented in
        right-hand summary cards alongside their respective traces.
        """
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 2.0
        t_zoom_max = min(np.max(t), t_stim + 250.0)

        fig = plt.figure(figsize=(14, 18))
        gs = fig.add_gridspec(7, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.28)

        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(7)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(7)]

        for ax_t in axes_text:
            ax_t.axis("off")

        for i in range(6):
            axes_trace[i].sharex(axes_trace[6])

        def render_colored_card(ax_card, colored_lines: List[tuple], edge_color: str):
            card = FancyBboxPatch(
                (0.04, 0.05),
                0.92,
                0.90,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                transform=ax_card.transAxes,
                facecolor="#FAFAFC",
                edgecolor=edge_color,
                linewidth=1.3,
                zorder=1,
            )
            ax_card.add_patch(card)

            flat_lines = []
            for item in colored_lines:
                text, color, is_bold = item
                for line in text.split("\n"):
                    flat_lines.append((line, color, is_bold))

            n_lines = len(flat_lines)
            line_height = min(0.18, 0.80 / max(n_lines, 1))
            total_block_h = (n_lines - 1) * line_height
            y_start = 0.5 + (total_block_h / 2.0)

            for idx, (line_text, line_color, is_bold) in enumerate(flat_lines):
                y_pos = y_start - (idx * line_height)
                ax_card.text(
                    0.09,
                    y_pos,
                    line_text,
                    transform=ax_card.transAxes,
                    va="center",
                    ha="left",
                    color=line_color,
                    fontweight="bold" if is_bold else "normal",
                    fontsize=9.0,
                    family="monospace",
                    zorder=2,
                )

        # 1. MC Soma Potential & AP Amplitude
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_soma"], color="black", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mc_soma_base"], color="gray", ls=":", lw=1.2, label=f"Base: {p['v_mc_soma_base']:.1f} mV")
        ax.plot(p["t_mcsomapeak"], p["v_mc_soma_peak"], "ro", ms=6, zorder=5, label=f"Peak: {p['v_mc_soma_peak']:.1f} mV")
        ax.annotate(
            "",
            xy=(p["t_mcsomapeak"], p["v_mc_soma_peak"]),
            xytext=(p["t_mcsomapeak"], p["v_mc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.axvline(p["t_mcsomapeak"], color="crimson", ls="--", alpha=0.5, lw=1.2)
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell AP", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Base: {p['v_mc_soma_base']:.1f} mV", "gray", False),
                (f"Peak: {p['v_mc_soma_peak']:.1f} mV", "red", True),
                (f"mc_soma_ap_amp:\n  {m['mc_soma_ap_amp_mV']:.1f} mV", "crimson", True),
            ],
            edge_color="crimson",
        )

        # 2. MC Presynaptic Segment & dt_mcsomapeak_mcsegpeak
        ax = axes_trace[1]
        ax.plot(t, p["v_mc_seg"], color="firebrick", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_seg_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsegpeak"], p["v_mc_seg_peak"], "ro", ms=6, zorder=5, label=f"Peak: {p['v_mc_seg_peak']:.1f} mV")
        ax.annotate(
            "",
            xy=(p["t_mcsegpeak"], p["v_mc_seg_peak"]),
            xytext=(p["t_mcsegpeak"], p["v_mc_seg_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.axvline(p["t_mcsomapeak"], color="black", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_mcsegpeak"], color="firebrick", ls="--", alpha=0.5, lw=1.2)
        y_bar = p["v_mc_seg_base"] + 10.0
        ax.annotate(
            "",
            xy=(p["t_mcsegpeak"], y_bar),
            xytext=(p["t_mcsomapeak"], y_bar),
            arrowprops=dict(arrowstyle="<->", color="purple", lw=1.6),
        )
        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title(
            f"2. Mitral cell Lateral Dendrite potential (dend {self.mc_dend_pos:.1f})",
            fontsize=11,
            loc="left",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[1],
            [
                (f"mc_seg_ap_amp:\n  {m['mc_seg_ap_amp_mV']:.1f} mV", "firebrick", True),
                (f"dt_mcsoma_mcseg:\n  {m['dt_mcsomapeak_mcsegpeak_ms']:.2f} ms", "purple", True),
            ],
            edge_color="purple",
        )

        # 3. Inward Current (I_NMDA), Charge Q, Rise & Decay
        ax = axes_trace[2]
        ax.plot(t, p["i_inward"], color="darkmagenta", lw=1.6, label="Inward I_NMDA")
        mask_q = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q],
            0,
            p["i_inward"][mask_q],
            color="mediumpurple",
            alpha=0.2,
            label=f"Q = {m['q_nmda_pC']:.4f} pC",
        )
        ax.plot(p["t_i_peak"], p["i_nmda_peak_nA"], "mo", ms=6, zorder=5)

        if not np.isnan(p["t_10"]) and not np.isnan(p["t_90"]):
            ax.plot([p["t_10"], p["t_90"]], [p["i_10"], p["i_90"]], "co", ms=5)
            ax.annotate(
                "",
                xy=(p["t_90"], p["i_90"]),
                xytext=(p["t_10"], p["i_10"]),
                arrowprops=dict(arrowstyle="<->", color="teal", lw=1.6),
            )

        if not np.isnan(p["t_decay"]):
            ax.plot(p["t_decay"], p["decay_target"], "s", color="darkorange", ms=5, label="1/e Target")
            ax.annotate(
                "",
                xy=(p["t_decay"], p["decay_target"]),
                xytext=(p["t_i_peak"], p["decay_target"]),
                arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.6),
            )

        ax.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax.set_title("3. NMDA synaptic current", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[2],
            [
                (f"i_nmda_peak:\n  {m['i_nmda_peak_nA']:.5f} nA", "darkmagenta", True),
                (f"Q_syn:\n  {m['q_nmda_pC']:.4f} pC", "mediumpurple", True),
                (f"Rise 10-90%:\n  {m['i_nmda_rise_10_90_ms']:.2f} ms", "teal", True),
                (f"tau_decay:\n  {m['i_nmda_decay_tau_ms']:.1f} ms", "darkorange", True),
            ],
            edge_color="darkmagenta",
        )

        # 4. Gating Kinetics & Magnesium Block
        ax = axes_trace[3]
        ax.plot(t, p["s_open"], color="forestgreen", lw=1.6, label="Open State (s)")
        ax.plot(t, p["b_mg"], color="gray", ls="--", lw=1.6, label="Mg Unblock B(V)")
        ax.set_ylim(0.0, 1.1)
        ax.set_ylabel("Fraction (0-1)", fontweight="bold")
        ax.set_title("4. NMDA gating kinetics and Mg block", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[3],
            [
                (f"s_open_max:\n  {m['s_open_max']:.3f}", "forestgreen", True),
                (f"B(V) peak EPSP:\n  {m['b_mg_at_peak_epsp']:.3f}", "gray", True),
            ],
            edge_color="forestgreen",
        )

        # 5. Postsynaptic Calcium Dynamics
        ax = axes_trace[4]
        cai_uM = p["cai_gemm"] * 1e3
        cai_base_uM = p["cai_base"] * 1e3
        cai_peak_uM = p["cai_peak"] * 1e3

        ax.plot(t, cai_uM, color="darkorange", lw=1.6, label="Gemmule [Ca2+]i")
        ax.axhline(cai_base_uM, color="gray", ls=":", lw=1.2)
        ax.plot(p["t_cai_peak"], cai_peak_uM, "o", color="darkorange", ms=6, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_cai_peak"], cai_peak_uM),
            xytext=(p["t_cai_peak"], cai_base_uM),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.8),
        )

        if not np.isnan(p["t_cai_decay"]):
            cai_target_uM = p["cai_decay_target"] * 1e3
            ax.plot(p["t_cai_decay"], cai_target_uM, "s", color="saddlebrown", ms=5, label="1/e Target")
            ax.annotate(
                "",
                xy=(p["t_cai_decay"], cai_target_uM),
                xytext=(p["t_cai_peak"], cai_target_uM),
                arrowprops=dict(arrowstyle="<->", color="saddlebrown", lw=1.6),
            )

        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title("5. Gemmule calcium accumulation", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"delta_cai:\n  {m['delta_cai_mM'] * 1e3:.4f} uM", "darkorange", True),
                (f"tau_cai:\n  {m['cai_decay_tau_ms']:.1f} ms", "saddlebrown", True),
            ],
            edge_color="darkorange",
        )

        # 6. GC Gemmule Potential & dt_mcsegpeak_gcgemmpeak
        ax = axes_trace[5]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.6, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        ax.axhline(p["v_gc_gemm_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gcgemmpeak"], p["v_gc_gemm_peak"], "o", color="darkorange", ms=6, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_gcgemmpeak"], p["v_gc_gemm_peak"]),
            xytext=(p["t_gcgemmpeak"], p["v_gc_gemm_base"]),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.8),
        )
        ax.axvline(p["t_mcsegpeak"], color="firebrick", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcgemmpeak"], color="darkorange", ls="--", alpha=0.5, lw=1.2)
        y_bar_syn = p["v_gc_gemm_base"] + (m["gc_gemm_epsp_amp_mV"] * 0.3)
        ax.annotate(
            "",
            xy=(p["t_gcgemmpeak"], y_bar_syn),
            xytext=(p["t_mcsegpeak"], y_bar_syn),
            arrowprops=dict(arrowstyle="<->", color="blue", lw=1.6),
        )
        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("6. Postsynaptic GC Gemmule body potential", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[5],
            [
                (f"gc_gemm_epsp_amp:\n  {m['gc_gemm_epsp_amp_mV']:.3f} mV", "darkorange", True),
                (f"dt_mcseg_gcgemm:\n  {m['dt_mcsegpeak_gcgemmpeak_ms']:.2f} ms", "blue", True),
            ],
            edge_color="darkorange",
        )

        # 7. GC Soma Potential, EPSP, & Delays
        ax = axes_trace[6]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.6, label="GC Soma V")
        ax.axhline(p["v_gc_soma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gcsomapeak"], p["v_gc_soma_peak"], "o", color="navy", ms=6, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_gcsomapeak"], p["v_gc_soma_peak"]),
            xytext=(p["t_gcsomapeak"], p["v_gc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="navy", lw=1.8),
        )

        ax.axvline(p["t_gcgemmpeak"], color="darkorange", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcsomapeak"], color="navy", ls="--", alpha=0.5, lw=1.2)
        y_bar_gc = p["v_gc_soma_base"] + (m["gc_soma_epsp_amp_mV"] * 0.4)
        ax.annotate(
            "",
            xy=(p["t_gcsomapeak"], y_bar_gc),
            xytext=(p["t_gcgemmpeak"], y_bar_gc),
            arrowprops=dict(arrowstyle="<->", color="green", lw=1.6),
        )

        y_bar_total = p["v_gc_soma_base"] - (m["gc_soma_epsp_amp_mV"] * 0.4)
        ax.axvline(p["t_mcsomapeak"], color="black", ls="--", alpha=0.3, lw=1.0)
        ax.annotate(
            "",
            xy=(p["t_gcsomapeak"], y_bar_total),
            xytext=(p["t_mcsomapeak"], y_bar_total),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )

        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("7. Postsynaptic GC cell somata potential", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[6],
            [
                (f"gc_soma_epsp_amp:\n  {m['gc_soma_epsp_amp_mV']:.4f} mV", "navy", True),
                (f"transfer_ratio:\n  {m['gemm_to_soma_transfer_ratio']:.4f}", "navy", False),
                (f"dt_gcgemm_gcsoma:\n  {m['dt_gcgemmpeak_gcsomapeak_ms']:.2f} ms", "green", True),
                (f"dt_mcsoma_gcsoma:\n  {m['dt_mcsomapeak_gcsomapeak_ms']:.2f} ms", "crimson", True),
            ],
            edge_color="navy",
        )

        axes_trace[6].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"NMDA transmission validation | [Mg2+] = {m['mg_conc_mM']:.1f} mM | "
            f"MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCNmdaCharacterizer] Verification plot saved to: {save_path}")

    # -------------------------------------------------------------------------
    # Protocol 2: Voltage-Clamp I-V & Magnesium Block Sweep
    # -------------------------------------------------------------------------
    def run_iv_mg_sweep(
        self,
        v_holds: Optional[Sequence[float]] = None,
        mg_levels: Optional[Sequence[float]] = None,
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 250.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_nmda_iv_mg_sweep",
    ) -> Dict[str, Any]:
        """
        Runs a postsynaptic voltage-clamp sweep across holding potentials and Mg2+
        concentrations to extract the NMDA I-V relationship and Jahr-Stevens block curve.
        """
        if v_holds is None:
            v_holds = np.arange(-90.0, 50.0, 10.0)
        if mg_levels is None:
            mg_levels = [0.0, 1.0]

        v_holds = np.array(v_holds, dtype=float)
        mg_levels = np.array(mg_levels, dtype=float)

        sweep_data: Dict[float, Dict[str, Any]] = {}

        print("\n" + "=" * 70)
        print(
            f" NMDA I-V & MAGNESIUM BLOCK SWEEP [MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 70)

        self._reset_nrn_state()
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()
        self._init_simulation()

        # Presynaptic AP stimulus on MC
        mc_clamp = h.IClamp(self.mc_stim_seg)
        mc_clamp.delay = stim_time
        mc_clamp.dur = stim_dur
        mc_clamp.amp = stim_amp
        self.stimuli.append(mc_clamp)

        # Ideal SEClamp directly on GC gemmule head to map intrinsic receptor I-V
        gc_gemm = self.gemm_body(0.5)
        seclamp = h.SEClamp(gc_gemm)
        seclamp.dur1 = sim_time + 100.0
        seclamp.rs = 1e-4
        self.stimuli.append(seclamp)

        for mg_val in mg_levels:
            print(f"  --> Sweeping [Mg2+] = {mg_val:.1f} mM across {len(v_holds)} holding voltages...")
            self._set_mg_concentration(mg_val)

            i_peaks = []
            b_at_peaks = []
            trace_dict = {}
            t_common = None

            for v_h in v_holds:
                seclamp.amp1 = v_h
                h.t = 0.0

                for sec in self.cell_a.all:
                    for seg in sec:
                        seg.v = self.mc_vinit
                for sec in self.cell_b.all:
                    for seg in sec:
                        seg.v = v_h

                h.finitialize()
                h.fcurrent()

                h.tstop = sim_time
                h.continuerun(sim_time)

                t_arr = np.array(self.recordings["t"])
                i_nmda = np.array(self.recordings["i_nmda"])
                b_mg = (
                    np.array(self.recordings["b_mg"])
                    if "b_mg" in self.recordings
                    else np.full_like(t_arr, 1.0 / (1.0 + np.exp(-0.062 * v_h) * (mg_val / 3.57)))
                )

                if t_common is None:
                    t_common = t_arr

                dt = h.dt if hasattr(h, "dt") else 0.025
                base_idx = max(0, min(int((stim_time - 1.0) / dt), len(i_nmda) - 1))
                i_base = float(i_nmda[base_idx])

                stim_mask = t_arr >= stim_time
                stim_indices = np.where(stim_mask)[0]

                if len(stim_indices) == 0:
                    raise RuntimeError(
                        f"Simulation failed to advance past stim_time ({stim_time} ms)."
                    )

                deviations = i_nmda[stim_mask] - i_base
                idx_peak_rel = np.argmax(np.abs(deviations))
                idx_peak = stim_indices[idx_peak_rel]

                peak_i = float(i_nmda[idx_peak])
                peak_b = float(b_mg[idx_peak])

                i_peaks.append(peak_i)
                b_at_peaks.append(peak_b)
                trace_dict[float(v_h)] = i_nmda

            sweep_data[float(mg_val)] = {
                "v_holds": v_holds,
                "i_peaks": np.array(i_peaks),
                "b_peaks": np.array(b_at_peaks),
                "traces": trace_dict,
                "t": t_common,
            }

        # Quantitative Validation Metrics
        i_0mg = sweep_data[0.0]["i_peaks"]
        slope_0mg, intercept_0mg = np.polyfit(v_holds, i_0mg, 1)
        e_rev_measured = float(-intercept_0mg / slope_0mg) if slope_0mg != 0 else np.nan

        i_1mg = sweep_data.get(1.0, {}).get("i_peaks", None)
        v_peak_inward = np.nan
        residual_ratio_rest = np.nan
        r2_jahr_stevens = np.nan

        if i_1mg is not None:
            idx_max_inward = np.argmin(i_1mg)
            v_peak_inward = float(v_holds[idx_max_inward])

            i_1mg_rest = np.interp(-75.0, v_holds, i_1mg)
            i_0mg_rest = np.interp(-75.0, v_holds, i_0mg)
            residual_ratio_rest = (
                float(abs(i_1mg_rest / i_0mg_rest)) if abs(i_0mg_rest) > 1e-6 else 0.0
            )

            b_sim = sweep_data[1.0]["b_peaks"]
            b_theory = 1.0 / (1.0 + np.exp(-0.062 * v_holds) * (1.0 / 3.57))
            ss_res = np.sum((b_sim - b_theory) ** 2)
            ss_tot = np.sum((b_sim - np.mean(b_sim)) ** 2)
            r2_jahr_stevens = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 1.0

        metrics = {
            "e_rev_measured_mV": e_rev_measured,
            "v_peak_inward_1mg_mV": v_peak_inward,
            "residual_ratio_at_rest": residual_ratio_rest,
            "jahr_stevens_r2": r2_jahr_stevens,
        }

        print("  [Validation Summary]")
        print(f"    • Reversal Potential (E_rev)    : {metrics['e_rev_measured_mV']:.2f} mV (Target: 0.0 mV)")
        print(f"    • Peak Inward Voltage (1.0 mM)  : {metrics['v_peak_inward_1mg_mV']:.1f} mV (Target: ~ -30 mV)")
        print(f"    • Residual Capacity at -75 mV   : {metrics['residual_ratio_at_rest'] * 100:.2f} %")
        print(f"    • Jahr & Stevens Theory R^2     : {metrics['jahr_stevens_r2']:.4f}")
        print("=" * 70 + "\n")

        if export_csv:
            df_dict = {"v_hold_mV": v_holds}
            for mg_val in mg_levels:
                df_dict[f"i_peak_mg_{mg_val:.1f}mM_nA"] = sweep_data[mg_val]["i_peaks"]
                df_dict[f"b_mg_{mg_val:.1f}mM"] = sweep_data[mg_val]["b_peaks"]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(df_dict).to_csv(csv_path, index=False)
            print(f"[MCGCNmdaCharacterizer] I-V sweep metrics exported to: {csv_path}")

        if plot_verification:
            plot_path = self.save_dir / f"{filename_prefix}_verification.png"
            self._plot_iv_mg_verification(
                sweep_data, metrics, v_holds, mg_levels, stim_time, plot_path
            )

        return {"metrics": metrics, "sweep_data": sweep_data}

    # -------------------------------------------------------------------------
    # I-V & Magnesium Verification Plotter
    # -------------------------------------------------------------------------
    def _plot_iv_mg_verification(
        self,
        sweep_data: Dict[float, Any],
        m: Dict[str, Any],
        v_holds: np.ndarray,
        mg_levels: np.ndarray,
        stim_time: float,
        save_path: Path,
    ):
        """Renders a 4-subplot verification figure for the Mg2+ block and I-V sweep."""
        mg_top = 1.0 if 1.0 in sweep_data else mg_levels[-1]
        mg_mid = 0.0 if 0.0 in sweep_data else mg_levels[0]

        fig = plt.figure(figsize=(13, 13))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.1], hspace=0.32, wspace=0.22)

        ax_top = fig.add_subplot(gs[0, :])
        ax_mid = fig.add_subplot(gs[1, :], sharex=ax_top)
        ax_iv = fig.add_subplot(gs[2, 0])
        ax_b = fig.add_subplot(gs[2, 1])

        # 1. Top Subplot: Current Traces for Mg = 1.0 mM
        t_top = sweep_data[mg_top]["t"]
        traces_top = sweep_data[mg_top]["traces"]
        cmap = cm.get_cmap("coolwarm", len(v_holds))

        for i, v_h in enumerate(v_holds):
            color = cmap(i)
            lbl = f"{v_h:.0f} mV" if v_h in [-80, -40, -20, 0, 40] else None
            ax_top.plot(t_top, traces_top[v_h], color=color, lw=1.4, label=lbl)

        ax_top.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax_top.set_xlim(stim_time - 5.0, min(np.max(t_top), stim_time + 150.0))
        ax_top.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax_top.set_title(
            f"1. Synaptic NMDA current under Mg-block ([Mg2+] = {mg_top:.1f} mM)",
            fontsize=11,
            loc="left",
            fontweight="bold",
        )
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(loc="upper right", title="V_hold", fontsize=8, title_fontsize=8, ncol=2)

        # 2. Middle Subplot: Current Traces for Mg = 0.0 mM
        t_mid = sweep_data[mg_mid]["t"]
        traces_mid = sweep_data[mg_mid]["traces"]

        for i, v_h in enumerate(v_holds):
            color = cmap(i)
            lbl = f"{v_h:.0f} mV" if v_h in [-80, -40, -20, 0, 40] else None
            ax_mid.plot(t_mid, traces_mid[v_h], color=color, lw=1.4, label=lbl)

        ax_mid.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax_mid.set_xlabel("Time (ms)", fontweight="bold")
        ax_mid.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax_mid.set_title(
            f"2. Synaptic NMDA current without Mg-block ([Mg2+] = {mg_mid:.1f} mM)",
            fontsize=11,
            loc="left",
            fontweight="bold",
        )
        ax_mid.grid(True, alpha=0.3)
        ax_mid.legend(loc="upper right", title="V_hold", fontsize=8, title_fontsize=8, ncol=2)

        # 3. Bottom-Left: NMDA I-V Curve
        colors_mg = {0.0: "black", 0.1: "teal", 0.5: "mediumpurple", 1.0: "firebrick", 2.0: "navy"}

        for mg_val in mg_levels:
            col = colors_mg.get(mg_val, "darkmagenta")
            i_p = sweep_data[mg_val]["i_peaks"]
            lbl = f"[{mg_val:.1f} mM Mg2+]"
            ax_iv.plot(v_holds, i_p, "o-", color=col, lw=1.8, ms=5, label=lbl)

        ax_iv.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax_iv.axvline(0.0, color="gray", ls=":", lw=1.0)

        if mg_top in sweep_data:
            i_top = sweep_data[mg_top]["i_peaks"]
            idx_min = np.argmin(i_top)
            ax_iv.plot(v_holds[idx_min], i_top[idx_min], "ro", ms=8, zorder=5)
            ax_iv.annotate(
                f"Peak Inward\n({v_holds[idx_min]:.0f} mV)",
                xy=(v_holds[idx_min], i_top[idx_min]),
                xytext=(v_holds[idx_min] - 25, i_top[idx_min] * 1.3),
                arrowprops=dict(arrowstyle="->", color="firebrick", lw=1.2),
                color="firebrick",
                fontweight="bold",
                fontsize=8.5,
            )

        ax_iv.set_xlabel("Postsynaptic site potential (mV)", fontweight="bold")
        ax_iv.set_ylabel("Peak I_NMDA (nA)", fontweight="bold")
        ax_iv.set_title("3. NMDA I-V graph", fontsize=11, loc="left", fontweight="bold")
        ax_iv.grid(True, alpha=0.3)
        ax_iv.legend(loc="lower right", fontsize=8.5)

        # 4. Bottom-Right: Jahr & Stevens Unblock B(V) vs Theory
        v_smooth = np.linspace(v_holds[0], v_holds[-1], 200)

        for mg_val in mg_levels:
            col = colors_mg.get(mg_val, "darkmagenta")
            b_p = sweep_data[mg_val]["b_peaks"]
            ax_b.plot(v_holds, b_p, "o", color=col, ms=5, label=f"Sim ({mg_val:.1f} mM)")

            mg_factor = (mg_val / 3.57) if mg_val > 0 else 0.0
            b_theory = 1.0 / (1.0 + np.exp(-0.062 * v_smooth) * mg_factor)
            ax_b.plot(
                v_smooth, b_theory, "--", color=col, alpha=0.7, lw=1.5, label=f"Theory ({mg_val:.1f} mM)"
            )

        ax_b.set_ylim(-0.05, 1.1)
        ax_b.set_xlabel("Postsynaptic site potential (mV)", fontweight="bold")
        ax_b.set_ylabel("Unblock factor B(V_post)", fontweight="bold")
        ax_b.set_title("4. Mg-block factor v. theoretical block", fontsize=11, loc="left", fontweight="bold")
        ax_b.grid(True, alpha=0.3)
        ax_b.legend(loc="lower right", fontsize=8)

        for ax in [ax_top, ax_mid, ax_iv]:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_scientific(True)
            formatter.set_powerlimits((-1, 1))
            ax.yaxis.set_major_formatter(formatter)

        plt.suptitle(
            f"NMDA Mg-block sweep | MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCNmdaCharacterizer] I-V verification plot saved to: {save_path}")

    # -------------------------------------------------------------------------
    # Protocol 3: Somatic Voltage-Clamp EPSC Measurement (Schoppa et al. Style)
    # -------------------------------------------------------------------------
    def measure_somatic_vc_epsc(
        self,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        mg_conc: float = 0.0,
        v_hold: float = -75.0,
        rs_mohm: float = 10.0,
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 450.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_nmda_somatic_vc",
    ) -> Dict[str, Any]:
        """
        Measures the NMDA EPSC under somatic whole-cell voltage clamp on the GC
        (matching Schoppa et al., 1998: V_hold = -70 to -80 mV, Rs < 15 MOhm)
        and compares it against the true total local NMDA current (i + ica summed
        at every time step) at the gemmule head.
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)
        self.syn_params["mg"] = float(mg_conc)

        self._reset_nrn_state()
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # 1. Presynaptic MC current clamp to evoke a single AP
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

        # 3. Balance leaks at resting potentials, then clamp GC to v_hold and re-init
        self._init_simulation()
        for sec in self.cell_b.all:
            for seg in sec:
                seg.v = v_hold
        h.t = 0.0
        h.finitialize()
        h.fcurrent()

        h.continuerun(sim_time)

        # 4. Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_soma = np.array(self.recordings["v_mc_stim"])
        v_mc_seg = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        s_open = np.array(self.recordings["s_open"])
        b_mg = (
            np.array(self.recordings["b_mg"])
            if "b_mg" in self.recordings
            else 1.0 / (1.0 + np.exp(-0.062 * v_gc_gemm) * (mg_conc / 3.57))
        )

        # Sum nonspecific (i) and calcium (ica) NMDA currents at EVERY time step
        i_nmda_nonspec_raw = np.array(self.recordings["i_nmda"])
        ica_nmda_raw = (
            np.array(self.recordings["ica_nmda"])
            if "ica_nmda" in self.recordings
            else np.zeros_like(t)
        )
        i_nmda_total_raw = i_nmda_nonspec_raw + ica_nmda_raw

        # Convert to inward-positive convention for analysis
        i_local_nonspec = -i_nmda_nonspec_raw
        i_local_ca = -ica_nmda_raw
        i_local_total = -i_nmda_total_raw

        i_clamp_raw = np.array(i_clamp_vec)

        # 5. Baseline calculations (1 ms prior to stimulus onset)
        base_idx = max(0, min(int((stim_time - 1.0) / dt), len(t) - 1))
        v_mc_soma_base = float(v_mc_soma[base_idx])
        v_mc_seg_base = float(v_mc_seg[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        i_hold_nA = float(i_clamp_raw[base_idx])

        # Subtract steady-state holding current; invert so inward somatic EPSC is positive
        i_soma_vc = -(i_clamp_raw - i_hold_nA)

        # 6. Post-stimulus peak detection
        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        idx_mc_soma_peak = stim_indices[np.argmax(v_mc_soma[stim_mask])]
        idx_mc_seg_peak = stim_indices[np.argmax(v_mc_seg[stim_mask])]
        idx_gc_gemm_peak = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        idx_local_i_peak = stim_indices[np.argmax(i_local_total[stim_mask])]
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

        i_local_total_peak_nA = float(i_local_total[idx_local_i_peak])
        i_local_nonspec_at_peak_nA = float(i_local_nonspec[idx_local_i_peak])
        i_local_ca_at_peak_nA = float(i_local_ca[idx_local_i_peak])
        i_soma_peak_nA = float(i_soma_vc[idx_soma_i_peak])

        # Schoppa et al. (1998) specific metric: mean I_NMDA at 20-25 ms post-AP
        win_20_25 = (t >= (t_mcsegpeak + 20.0)) & (t <= (t_mcsegpeak + 25.0))
        i_local_20_25_nA = float(np.mean(i_local_total[win_20_25])) if np.any(win_20_25) else np.nan
        i_soma_20_25_nA = float(np.mean(i_soma_vc[win_20_25])) if np.any(win_20_25) else np.nan

        q_local_pC = float(np.sum(np.maximum(0.0, i_local_total[stim_mask])) * dt)
        q_soma_pC = float(np.sum(np.maximum(0.0, i_soma_vc[stim_mask])) * dt)

        peak_attenuation_ratio = (
            i_soma_peak_nA / i_local_total_peak_nA if i_local_total_peak_nA > 1e-6 else 0.0
        )
        charge_transfer_ratio = (
            q_soma_pC / q_local_pC if q_local_pC > 1e-6 else 0.0
        )

        (
            _, _, _, _, local_rise_ms, _, _, local_tau_ms
        ) = self._extract_current_kinetics(
            t, i_local_total, i_local_total_peak_nA, t_local_ipeak, stim_time
        )

        (
            t_10_s, t_90_s, i_10_s, i_90_s, soma_rise_ms,
            t_dec_s, dec_targ_s, soma_tau_ms
        ) = self._extract_current_kinetics(
            t, i_soma_vc, i_soma_peak_nA, t_soma_ipeak, stim_time
        )

        s_open_max = float(np.max(s_open[stim_mask]))
        b_mg_at_peak = float(b_mg[idx_local_i_peak])
        dt_mcsomapeak_somaclampeak = t_soma_ipeak - t_mcsomapeak

        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "mg_conc_mM": float(mg_conc),
            "v_hold_mV": float(v_hold),
            "rs_mohm": float(rs_mohm),
            "i_hold_nA": float(i_hold_nA),
            "mc_soma_ap_amp_mV": float(mc_soma_ap_amp),
            "mc_seg_ap_amp_mV": float(mc_seg_ap_amp),
            "gc_gemm_escape_amp_mV": float(gc_gemm_escape_amp),
            "i_nmda_local_total_peak_nA": float(i_local_total_peak_nA),
            "i_nmda_local_nonspec_peak_nA": float(i_local_nonspec_at_peak_nA),
            "i_nmda_local_ca_peak_nA": float(i_local_ca_at_peak_nA),
            "i_soma_vc_peak_nA": float(i_soma_peak_nA),
            "i_nmda_local_20_25ms_nA": float(i_local_20_25_nA),
            "i_soma_vc_20_25ms_nA": float(i_soma_20_25_nA),
            "soma_to_local_peak_ratio": float(peak_attenuation_ratio),
            "q_nmda_local_pC": float(q_local_pC),
            "q_soma_vc_pC": float(q_soma_pC),
            "soma_to_local_charge_ratio": float(charge_transfer_ratio),
            "i_nmda_local_rise_10_90_ms": float(local_rise_ms),
            "i_soma_vc_rise_10_90_ms": float(soma_rise_ms),
            "i_nmda_local_decay_tau_ms": float(local_tau_ms),
            "i_soma_vc_decay_tau_ms": float(soma_tau_ms),
            "s_open_max": float(s_open_max),
            "b_mg_at_peak": float(b_mg_at_peak),
            "dt_mcsomapeak_somaclampeak_ms": float(dt_mcsomapeak_somaclampeak),
        }

        eval_points = {
            "t": t,
            "stim_time": stim_time,
            "mg_conc": mg_conc,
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
            "i_local_total": i_local_total,
            "i_local_nonspec": i_local_nonspec,
            "i_local_ca": i_local_ca,
            "t_local_ipeak": t_local_ipeak,
            "i_local_total_peak_nA": i_local_total_peak_nA,
            "s_open": s_open,
            "b_mg": b_mg,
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

        print("\n" + "=" * 72)
        print(
            f" SOMATIC VOLTAGE-CLAMP NMDA EPSC [Mg2+={mg_conc:.1f} mM | V_hold={v_hold:.0f} mV | Rs={rs_mohm:.0f} MOhm]"
        )
        print(f" Pathway: MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})")
        print("=" * 72)
        print("  [Local Total Current (i + ica) vs. Somatic Clamp EPSC]")
        print(
            f"    • Local Gemmule Total Peak     : {i_local_total_peak_nA * 1e3:.3f} pA "
            f"(i: {i_local_nonspec_at_peak_nA * 1e3:.3f} pA + ica: {i_local_ca_at_peak_nA * 1e3:.3f} pA)"
        )
        print(
            f"    • Somatic Clamp Peak (Schoppa) : {i_soma_peak_nA * 1e3:.3f} pA ({i_soma_peak_nA:.5f} nA)"
        )
        print(
            f"    • Mean at 20-25 ms Post-AP     : Local {i_local_20_25_nA * 1e3:.3f} pA -> Soma {i_soma_20_25_nA * 1e3:.3f} pA"
        )
        print(f"    • Somatic / Local Peak Ratio   : {peak_attenuation_ratio:.4f}")
        print(f"    • Local vs. Somatic Charge (Q) : {q_local_pC:.4f} pC -> {q_soma_pC:.4f} pC (ratio: {charge_transfer_ratio:.4f})")
        print("  [Kinetics, Gating & Space-Clamp Error]")
        print(f"    • Rise 10-90% (Local -> Soma)  : {local_rise_ms:.2f} ms -> {soma_rise_ms:.2f} ms")
        print(f"    • Decay Tau   (Local -> Soma)  : {local_tau_ms:.1f} ms -> {soma_tau_ms:.1f} ms")
        print(f"    • Peak Open State (s_max)      : {s_open_max:.4f} | B(V) at peak: {b_mg_at_peak:.4f}")
        print(f"    • Gemmule Voltage Escape       : +{gc_gemm_escape_amp:.3f} mV (from {v_gc_gemm_base:.1f} mV)")
        print("=" * 72 + "\n")

        if export_csv:
            df_rows = [
                {"Metric": "mg_conc", "Value": round(mg_conc, 2), "Unit": "mM"},
                {"Metric": "v_hold", "Value": round(v_hold, 2), "Unit": "mV"},
                {"Metric": "rs_mohm", "Value": round(rs_mohm, 2), "Unit": "MOhm"},
                {"Metric": "i_nmda_local_total_peak", "Value": round(i_local_total_peak_nA, 5), "Unit": "nA"},
                {"Metric": "i_nmda_local_nonspec_peak", "Value": round(i_local_nonspec_at_peak_nA, 5), "Unit": "nA"},
                {"Metric": "i_nmda_local_ca_peak", "Value": round(i_local_ca_at_peak_nA, 5), "Unit": "nA"},
                {"Metric": "i_soma_vc_peak", "Value": round(i_soma_peak_nA, 5), "Unit": "nA"},
                {"Metric": "i_nmda_local_20_25ms", "Value": round(i_local_20_25_nA, 5), "Unit": "nA"},
                {"Metric": "i_soma_vc_20_25ms", "Value": round(i_soma_20_25_nA, 5), "Unit": "nA"},
                {"Metric": "soma_to_local_peak_ratio", "Value": round(peak_attenuation_ratio, 4), "Unit": "Fraction"},
                {"Metric": "q_nmda_local", "Value": round(q_local_pC, 4), "Unit": "pC"},
                {"Metric": "q_soma_vc", "Value": round(q_soma_pC, 4), "Unit": "pC"},
                {"Metric": "soma_to_local_charge_ratio", "Value": round(charge_transfer_ratio, 4), "Unit": "Fraction"},
                {"Metric": "i_nmda_local_rise_10_90", "Value": round(local_rise_ms, 3), "Unit": "ms"},
                {"Metric": "i_soma_vc_rise_10_90", "Value": round(soma_rise_ms, 3), "Unit": "ms"},
                {"Metric": "i_nmda_local_decay_tau", "Value": round(local_tau_ms, 3), "Unit": "ms"},
                {"Metric": "i_soma_vc_decay_tau", "Value": round(soma_tau_ms, 3), "Unit": "ms"},
                {"Metric": "s_open_max", "Value": round(s_open_max, 4), "Unit": "Fraction"},
                {"Metric": "b_mg_at_peak", "Value": round(b_mg_at_peak, 4), "Unit": "Fraction"},
                {"Metric": "gc_gemm_escape_amp", "Value": round(gc_gemm_escape_amp, 4), "Unit": "mV"},
            ]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_mg{mg_conc:.1f}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGCNmdaCharacterizer] Somatic VC metrics exported to: {csv_path}")

        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_mg{mg_conc:.1f}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            )
            self._plot_somatic_vc_verification(eval_points, metrics, plot_path)

        return metrics

    # -------------------------------------------------------------------------
    # Somatic VC Verification Plotter (6 Subplots + Right-Hand Summary Cards)
    # -------------------------------------------------------------------------
    def _plot_somatic_vc_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """
        Renders a 6-panel verification figure comparing total local NMDA current
        (i + ica) at the gemmule against the somatically recorded voltage-clamp EPSC.
        """
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 2.0
        t_zoom_max = min(np.max(t), t_stim + 250.0)

        fig = plt.figure(figsize=(14, 16))
        gs = fig.add_gridspec(6, 2, width_ratios=[3.5, 1.35], wspace=0.08, hspace=0.28)

        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(6)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(6)]

        for ax_t in axes_text:
            ax_t.axis("off")

        for i in range(5):
            axes_trace[i].sharex(axes_trace[5])

        def render_colored_card(ax_card, colored_lines: List[tuple], edge_color: str):
            card = FancyBboxPatch(
                (0.04, 0.05),
                0.92,
                0.90,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                transform=ax_card.transAxes,
                facecolor="#FAFAFC",
                edgecolor=edge_color,
                linewidth=1.3,
                zorder=1,
            )
            ax_card.add_patch(card)

            flat_lines = []
            for item in colored_lines:
                text, color, is_bold = item
                for line in text.split("\n"):
                    flat_lines.append((line, color, is_bold))

            n_lines = len(flat_lines)
            line_height = min(0.18, 0.80 / max(n_lines, 1))
            total_block_h = (n_lines - 1) * line_height
            y_start = 0.5 + (total_block_h / 2.0)

            for idx, (line_text, line_color, is_bold) in enumerate(flat_lines):
                y_pos = y_start - (idx * line_height)
                ax_card.text(
                    0.09,
                    y_pos,
                    line_text,
                    transform=ax_card.transAxes,
                    va="center",
                    ha="left",
                    color=line_color,
                    fontweight="bold" if is_bold else "normal",
                    fontsize=8.8,
                    family="monospace",
                    zorder=2,
                )

        # 1. MC Soma AP
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_soma"], color="black", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mc_soma_base"], color="gray", ls=":", lw=1.2, label=f"Base: {p['v_mc_soma_base']:.1f} mV")
        ax.plot(p["t_mcsomapeak"], p["v_mc_soma_peak"], "ro", ms=6, zorder=5, label=f"Peak: {p['v_mc_soma_peak']:.1f} mV")
        ax.annotate(
            "",
            xy=(p["t_mcsomapeak"], p["v_mc_soma_peak"]),
            xytext=(p["t_mcsomapeak"], p["v_mc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.axvline(p["t_mcsomapeak"], color="crimson", ls="--", alpha=0.5, lw=1.2)
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell AP", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Base: {p['v_mc_soma_base']:.1f} mV", "gray", False),
                (f"Peak: {p['v_mc_soma_peak']:.1f} mV", "red", True),
                (f"mc_soma_ap_amp:\n  {m['mc_soma_ap_amp_mV']:.1f} mV", "crimson", True),
            ],
            edge_color="crimson",
        )

        # 2. MC Lateral Dendrite Potential
        ax = axes_trace[1]
        ax.plot(t, p["v_mc_seg"], color="firebrick", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_seg_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsegpeak"], p["v_mc_seg_peak"], "ro", ms=6, zorder=5, label=f"Peak: {p['v_mc_seg_peak']:.1f} mV")
        ax.annotate(
            "",
            xy=(p["t_mcsegpeak"], p["v_mc_seg_peak"]),
            xytext=(p["t_mcsegpeak"], p["v_mc_seg_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title(
            f"2. Mitral cell Lateral Dendrite potential (dend {self.mc_dend_pos:.1f})",
            fontsize=11,
            loc="left",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[1],
            [
                (f"mc_seg_ap_amp:\n  {m['mc_seg_ap_amp_mV']:.1f} mV", "firebrick", True),
                (f"V_hold GC soma:\n  {m['v_hold_mV']:.1f} mV", "navy", False),
                (f"Rs pipette:\n  {m['rs_mohm']:.1f} MOhm", "gray", False),
            ],
            edge_color="firebrick",
        )

        # 3. Local Total NMDA Current (i + ica) at Gemmule
        ax = axes_trace[2]
        ax.plot(t, p["i_local_total"] * 1e3, color="darkmagenta", lw=1.7, label="Total Local I_NMDA (i + ica)")
        ax.plot(t, p["i_local_nonspec"] * 1e3, color="mediumpurple", lw=1.1, ls="--", label="Nonspecific (i)")
        ax.plot(t, p["i_local_ca"] * 1e3, color="darkorange", lw=1.2, ls=":", label="Calcium (ica)")

        mask_q = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q],
            0,
            p["i_local_total"][mask_q] * 1e3,
            color="mediumpurple",
            alpha=0.18,
            label=f"Q_local = {m['q_nmda_local_pC']:.4f} pC",
        )
        ax.plot(p["t_local_ipeak"], p["i_local_total_peak_nA"] * 1e3, "mo", ms=6, zorder=5)
        ax.set_ylabel("Local I_NMDA (pA)", fontweight="bold")
        ax.set_title("3. Local total NMDA current at GC gemmule (i + ica summed)", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, ncol=2)

        render_colored_card(
            axes_text[2],
            [
                (f"Total Peak:\n  {m['i_nmda_local_total_peak_nA'] * 1e3:.3f} pA", "darkmagenta", True),
                (f"i / ica split:\n  {m['i_nmda_local_nonspec_peak_nA'] * 1e3:.2f} / {m['i_nmda_local_ca_peak_nA'] * 1e3:.2f} pA", "dimgray", False),
                (f"20-25ms mean:\n  {m['i_nmda_local_20_25ms_nA'] * 1e3:.3f} pA", "teal", True),
                (f"tau_decay:\n  {m['i_nmda_local_decay_tau_ms']:.1f} ms", "darkorange", True),
            ],
            edge_color="darkmagenta",
        )

        # 4. NMDA Gating Kinetics & Mg Block
        ax = axes_trace[3]
        ax.plot(t, p["s_open"], color="forestgreen", lw=1.6, label="Open State (s)")
        ax.plot(t, p["b_mg"], color="gray", ls="--", lw=1.6, label="Mg Unblock B(V)")
        ax.set_ylim(0.0, 1.1)
        ax.set_ylabel("Fraction (0-1)", fontweight="bold")
        ax.set_title("4. NMDA gating kinetics and Mg block", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[3],
            [
                (f"s_open_max:\n  {m['s_open_max']:.4f}", "forestgreen", True),
                (f"B(V) at peak:\n  {m['b_mg_at_peak']:.4f}", "gray", True),
            ],
            edge_color="forestgreen",
        )

        # 5. GC Gemmule Space-Clamp Escape
        ax = axes_trace[4]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.6, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        ax.axhline(p["v_gc_gemm_base"], color="gray", ls=":", lw=1.2, label=f"Base: {p['v_gc_gemm_base']:.1f} mV")
        ax.plot(p["t_gcgemmpeak"], p["v_gc_gemm_peak"], "o", color="darkorange", ms=6, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_gcgemmpeak"], p["v_gc_gemm_peak"]),
            xytext=(p["t_gcgemmpeak"], p["v_gc_gemm_base"]),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.8),
        )
        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("5. GC Gemmule head voltage escape during somatic clamp", fontsize=11, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"Base V_gemm:\n  {p['v_gc_gemm_base']:.2f} mV", "gray", False),
                (f"Escape dV:\n  +{m['gc_gemm_escape_amp_mV']:.3f} mV", "darkorange", True),
            ],
            edge_color="darkorange",
        )

        # 6. Somatic Voltage-Clamp EPSC (Schoppa et al. Measurement)
        ax = axes_trace[5]
        ax.plot(t, p["i_soma_vc"] * 1e3, color="navy", lw=1.8, label=f"Somatic VC EPSC (V_hold={p['v_hold']:.0f} mV)")
        ax.plot(t, p["i_local_total"] * 1e3, color="darkmagenta", lw=1.1, ls="--", alpha=0.5, label="Local Total I_NMDA (ref)")
        ax.fill_between(
            t[mask_q],
            0,
            p["i_soma_vc"][mask_q] * 1e3,
            color="cornflowerblue",
            alpha=0.22,
            label=f"Q_soma = {m['q_soma_vc_pC']:.4f} pC",
        )
        ax.plot(p["t_soma_ipeak"], p["i_soma_peak_nA"] * 1e3, "o", color="navy", ms=6, zorder=5)

        if not np.isnan(p["t_10"]) and not np.isnan(p["t_90"]):
            ax.plot([p["t_10"], p["t_90"]], [p["i_10"] * 1e3, p["i_90"] * 1e3], "co", ms=5)
            ax.annotate(
                "",
                xy=(p["t_90"], p["i_90"] * 1e3),
                xytext=(p["t_10"], p["i_10"] * 1e3),
                arrowprops=dict(arrowstyle="<->", color="teal", lw=1.6),
            )

        if not np.isnan(p["t_decay"]):
            ax.plot(p["t_decay"], p["decay_target"] * 1e3, "s", color="darkorange", ms=5, label="1/e Target")
            ax.annotate(
                "",
                xy=(p["t_decay"], p["decay_target"] * 1e3),
                xytext=(p["t_soma_ipeak"], p["decay_target"] * 1e3),
                arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.6),
            )

        ax.set_ylabel("Somatic EPSC (pA)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title(
            f"6. Granule Cell Somatic Voltage-Clamp EPSC (Schoppa et al., Rs={p['rs_mohm']:.0f} MOhm)",
            fontsize=11,
            loc="left",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[5],
            [
                (f"Soma VC Peak:\n  {m['i_soma_vc_peak_nA'] * 1e3:.3f} pA", "navy", True),
                (f"20-25ms mean:\n  {m['i_soma_vc_20_25ms_nA'] * 1e3:.3f} pA", "teal", True),
                (f"Soma/Local Peak:\n  {m['soma_to_local_peak_ratio']:.4f}", "darkmagenta", True),
                (f"Rise / Tau:\n  {m['i_soma_vc_rise_10_90_ms']:.2f} / {m['i_soma_vc_decay_tau_ms']:.1f} ms", "darkorange", False),
            ],
            edge_color="navy",
        )

        axes_trace[5].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Somatic VC NMDA EPSC validation | [Mg2+] = {m['mg_conc_mM']:.1f} mM | "
            f"MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCNmdaCharacterizer] Somatic VC verification plot saved to: {save_path}")


def execute_NMDA_evaluation():
    save_dir = c.NMDA_TEST_DIR
    stim_time = c.NMDA_STIM_DEL
    stim_amp = c.NMDA_STIM_AMP
    stim_dur = c.NMDA_STIM_DUR

    char = MCGCNmdaCharacterizer(
        save_dir=save_dir,
        neuron_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        stim_target=c.NMDA_STIM_SEC,
        mc_params=c.MC_PARAMS,
        gc_params=c.GC_PARAMS,
        mc_vinit=c.MC_TARGET_VREST,
        gc_vinit=c.GC_TARGET_VREST,
        recompile=False,
    )

    print("\n>>> RUNNING PROTOCOL 1: Unblocked NMDA (0.0 mM Mg) <<<")
    metrics_0mg = char.measure_unitary_transmission(
        mg_conc=0.0,
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        sim_time=900.0,
        plot_verification=True,
        filename_prefix="mc_gc_nmda_unitary_mg00",
    )

    print("\n>>> RUNNING PROTOCOL 2: Partially-unblocked NMDA (0.1 mM Mg) <<<")
    metrics_01mg = char.measure_unitary_transmission(
        mg_conc=0.1,
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        sim_time=900.0,
        plot_verification=True,
        filename_prefix="mc_gc_nmda_unitary_mg01",
    )

    print("\n>>> RUNNING PROTOCOL 3: Physiological NMDA (1.0 mM Mg) <<<")
    metrics_1mg = char.measure_unitary_transmission(
        mg_conc=1.0,
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        sim_time=900.0,
        plot_verification=True,
        filename_prefix="mc_gc_nmda_unitary_mg10",
    )

    iv_results = char.run_iv_mg_sweep(
        v_holds=[-90, -80, -70, -60, -50, -40, -30, -20, -10, 0, 10, 20, 30, 40],
        mg_levels=[0.0, 1.0],
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        sim_time=300.0,
        export_csv=True,
        plot_verification=True,
        filename_prefix="mc_gc_nmda_iv_mg_sweep",
    )

    print("\n>>> RUNNING PROTOCOL 4: Somatic Voltage-Clamp NMDA EPSC (0.0 mM Mg, Schoppa Config) <<<")
    vc_metrics_0mg = char.measure_somatic_vc_epsc(
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        mg_conc=0.0,        # Unblocked bath matching Schoppa et al. Fig. 3
        v_hold=-75.0,       # Schoppa et al. holding potential (-70 to -80 mV)
        rs_mohm=10.0,       # Schoppa et al. uncompensated pipette Rs (< 15 MOhm)
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        sim_time=450.0,
        export_csv=True,
        plot_verification=True,
        filename_prefix="mc_gc_nmda_somatic_vc",
    )


if __name__ == "__main__":
    execute_NMDA_evaluation()