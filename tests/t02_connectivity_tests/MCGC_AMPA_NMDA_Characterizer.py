import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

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


class MCGCAmpaNmdaCharacterizer(BaseSynapseCharacterizer):
    """
    Validation characterizer for co-localized MC -> GC (AMPA + NMDA) synapses
    on dynamic GC gemmule spines.

    Supports:
      1. Unitary coupled transmission & pharmacological isolation (AMPA-only / NMDA-only)
      2. Repetitive presynaptic spike train summation & Mg2+ unblocking
      3. Multi-MC spatiotemporal convergence across distinct gemmules
      4. Hebbian backpropagating AP (bAP) NMDA unblocking
    """

    def __init__(
        self,
        save_dir: Union[str, Path],
        neuron_files_dir: Union[str, Path] = c.NRN_ENVI_PATH,
        envi_name: str = c.NRN_ENVI_NAME,
        ampa_params: Optional[Dict[str, Any]] = c.AMPA_PARAMS,
        nmda_params: Optional[Dict[str, Any]] = c.NMDA_PARAMS,
        mc_dend_pos: float = c.MC_DDT_POS,
        gc_apic_pos: float = c.GC_DDT_POS,
        stim_target: str = getattr(c, "AMPA_STIM_SEC", "soma"),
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

        # Clone dictionaries so protocol-level overrides never mutate global config
        default_ampa = {
            "gmax": 5e-3,
            "thetasyn": 0.0,
            "sigma": 2.0,
            "alpha": 1.0,
            "beta": 0.1818,
            "e": 0.0,
        }
        default_nmda = {
            "gmax": 9e-3,
            "thetasyn": 0.0,
            "sigma": 2.0,
            "alpha_T": 1.0,
            "beta_T": 0.35,
            "alpha": 0.12,
            "beta": 0.00292,
            "e": 0.0,
            "ca_ratio": 0.1,
            "mg": 1.0,
        }
        self.ampa_params = {**default_ampa, **(ampa_params or {})}
        self.nmda_params = {**default_nmda, **(nmda_params or {})}

        self.mc_dend_pos = float(mc_dend_pos)
        self.gc_apic_pos = float(gc_apic_pos)
        self.stim_target = stim_target.lower()
        self.stim_dend_pos = float(stim_dend_pos)

        self.mc_params = mc_params or {}
        self.gc_params = gc_params or {}
        self.mc_vinit = float(mc_vinit)
        self.gc_vinit = float(gc_vinit)

        # Morphology & synapse handles
        self.gemm_body = None
        self.mc_syn_seg = None
        self.mc_stim_seg = None

        # Multi-cell handles for spatiotemporal integration
        self.mc1 = None
        self.mc2 = None
        self.gc = None
        self.gemm_nmda = None
        self.gemm_ampa = None
        self.mc1_syn_seg = None
        self.mc1_stim_seg = None
        self.mc2_syn_seg = None
        self.mc2_stim_seg = None

    # -------------------------------------------------------------------------
    # State Cleanup & Network Assembly
    # -------------------------------------------------------------------------
    def _reset_nrn_state(self):
        """
        Clears all NEURON stimuli, synapses, pointers, and recordings BEFORE
        rebuilding cells so no C++ reference points to a garbage-collected Section.
        """
        self.stimuli.clear()
        self.synapses.clear()
        self.recordings.clear()

        self.gemm_body = None
        self.mc_syn_seg = None
        self.mc_stim_seg = None
        self.cell_a = None
        self.cell_b = None

        self.mc1 = None
        self.mc2 = None
        self.gc = None
        self.gemm_nmda = None
        self.gemm_ampa = None
        self.mc1_syn_seg = None
        self.mc1_stim_seg = None
        self.mc2_syn_seg = None
        self.mc2_stim_seg = None

        h.t = 0.0

    def _set_mg_concentration(self, mg_conc: float, s_nmda=None):
        """Applies external Mg2+ concentration across RANGE and GLOBAL scopes."""
        mg_val = float(mg_conc)
        if s_nmda is not None and hasattr(s_nmda, "mg"):
            s_nmda.mg = mg_val
        if "NMDA" in self.synapses and hasattr(self.synapses["NMDA"], "mg"):
            self.synapses["NMDA"].mg = mg_val
        if hasattr(h, "mg_gradNMDA_cai_twostate"):
            h.mg_gradNMDA_cai_twostate = mg_val
        if hasattr(h, "mg_gradNMDA_cai"):
            h.mg_gradNMDA_cai = mg_val
        if hasattr(h, "mg_gradNMDA"):
            h.mg_gradNMDA = mg_val

    def _instantiate_nmda_mechanism(self, target_seg, nmda_cfg: Dict[str, Any]):
        """Helper instantiating gradNMDA_cai_twostate (or fallback) on a gemmule segment."""
        if hasattr(h, "gradNMDA_cai_twostate"):
            s_nmda = h.gradNMDA_cai_twostate(target_seg)
            s_nmda.ca_ratio = nmda_cfg.get("ca_ratio", 0.1)
            s_nmda.alpha_T = nmda_cfg.get("alpha_T", 1.0)
            s_nmda.beta_T = nmda_cfg.get("beta_T", 0.35)
        elif hasattr(h, "gradNMDA_cai"):
            logger.warning("gradNMDA_cai_twostate not found; falling back to gradNMDA_cai.")
            s_nmda = h.gradNMDA_cai(target_seg)
            s_nmda.ca_ratio = nmda_cfg.get("ca_ratio", 0.1)
        else:
            logger.warning("gradNMDA_cai not found; falling back to gradNMDA.")
            s_nmda = h.gradNMDA(target_seg)

        s_nmda.gmax = nmda_cfg.get("gmax", 9e-3)
        s_nmda.thetasyn = nmda_cfg.get("thetasyn", 0.0)
        s_nmda.sigma = nmda_cfg.get("sigma", 2.0)
        s_nmda.alpha = nmda_cfg.get("alpha", 0.12)
        s_nmda.beta = nmda_cfg.get("beta", 0.00292)
        s_nmda.e = nmda_cfg.get("e", 0.0)
        self._set_mg_concentration(nmda_cfg.get("mg", 1.0), s_nmda)
        return s_nmda

    def _instantiate_ampa_mechanism(self, target_seg, ampa_cfg: Dict[str, Any]):
        """Helper instantiating gradAMPA on a gemmule segment."""
        s_ampa = h.gradAMPA(target_seg)
        s_ampa.gmax = ampa_cfg.get("gmax", 5e-3)
        s_ampa.thetasyn = ampa_cfg.get("thetasyn", 0.0)
        s_ampa.sigma = ampa_cfg.get("sigma", 2.0)
        s_ampa.alpha = ampa_cfg.get("alpha", 1.0)
        s_ampa.beta = ampa_cfg.get("beta", 0.1818)
        s_ampa.e = ampa_cfg.get("e", 0.0)
        return s_ampa

    def _build_cells(self):
        """Instantiates MC and GC, attaching a dynamic gemmule to the GC apical tree."""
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

        # Dynamic gemmule allocation on GC (must precede leak balancing)
        self.gemm_body = self.cell_b.add_gemmule(location=self.gc_apic_pos)

    def _build_synapses(
        self,
        ampa_override: Optional[Dict[str, Any]] = None,
        nmda_override: Optional[Dict[str, Any]] = None,
    ):
        """Co-localizes gradAMPA and gradNMDA_cai_twostate on the GC gemmule head."""
        gc_gemm = self.gemm_body(0.5)
        ampa_cfg = {**self.ampa_params, **(ampa_override or {})}
        nmda_cfg = {**self.nmda_params, **(nmda_override or {})}

        s_ampa = self._instantiate_ampa_mechanism(gc_gemm, ampa_cfg)
        h.setpointer(self.mc_syn_seg._ref_v, "vpre", s_ampa)

        s_nmda = self._instantiate_nmda_mechanism(gc_gemm, nmda_cfg)
        h.setpointer(self.mc_syn_seg._ref_v, "vpre", s_nmda)

        self.synapses = {
            "AMPA": s_ampa,
            "NMDA": s_nmda,
            "ampa_cfg": ampa_cfg,
            "nmda_cfg": nmda_cfg,
        }

    def _setup_recordings(self):
        """Monitors pre- and postsynaptic potentials, currents (i + ica), and Ca dynamics."""
        gc_gemm = self.gemm_body(0.5)
        s_nmda = self.synapses["NMDA"]

        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            "v_mc_stim": h.Vector().record(self.mc_stim_seg._ref_v),
            "v_mc_syn": h.Vector().record(self.mc_syn_seg._ref_v),
            "v_gc_gemm": h.Vector().record(gc_gemm._ref_v),
            "v_gc_soma": h.Vector().record(self.cell_b.soma(0.5)._ref_v),
            "i_ampa": h.Vector().record(self.synapses["AMPA"]._ref_i),
            "i_nmda": h.Vector().record(s_nmda._ref_i),
            "s_open": h.Vector().record(s_nmda._ref_s),
        }

        if hasattr(s_nmda, "_ref_B"):
            self.recordings["b_mg"] = h.Vector().record(s_nmda._ref_B)
        if hasattr(s_nmda, "_ref_ica"):
            self.recordings["ica_nmda"] = h.Vector().record(s_nmda._ref_ica)
        if hasattr(gc_gemm, "_ref_cai"):
            self.recordings["cai_gemm"] = h.Vector().record(gc_gemm._ref_cai)

    def _init_simulation(self):
        """Balances leak currents and initializes MC and GC at their respective V_init."""
        balance_and_initialize({
            self.cell_a: self.mc_vinit,
            self.cell_b: self.gc_vinit,
        })

    def _get_total_nmda_inward(self, t: np.ndarray) -> np.ndarray:
        """Returns inward-positive total NMDA current (nonspecific i + calcium ica)."""
        i_nonspec = np.array(self.recordings["i_nmda"])
        i_ca = (
            np.array(self.recordings["ica_nmda"])
            if "ica_nmda" in self.recordings
            else np.zeros_like(t)
        )
        return -(i_nonspec + i_ca)

    # -------------------------------------------------------------------------
    # Protocol 1: Coupled Unitary Transmission
    # -------------------------------------------------------------------------
    def measure_coupled_transmission(
        self,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        ampa_gmax: Optional[float] = None,
        nmda_gmax: Optional[float] = None,
        mg_conc: Optional[float] = None,
        stim_time: float = 50.0,
        stim_amp: float = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 320.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_coupled_ampa_nmda",
    ) -> Dict[str, Any]:
        """
        Executes a coupled single-AP evoked transmission experiment.
        Transient overrides (e.g., ampa_gmax=0.0 or nmda_gmax=0.0) isolate individual
        components without mutating baseline configuration dictionaries.
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)

        ampa_ov = {"gmax": float(ampa_gmax)} if ampa_gmax is not None else {}
        nmda_ov = {}
        if nmda_gmax is not None:
            nmda_ov["gmax"] = float(nmda_gmax)
        if mg_conc is not None:
            nmda_ov["mg"] = float(mg_conc)

        self._reset_nrn_state()
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses(ampa_override=ampa_ov, nmda_override=nmda_ov)
        self._setup_recordings()

        # Presynaptic IClamp stimulus
        clamp = h.IClamp(self.mc_stim_seg)
        clamp.delay = stim_time
        clamp.dur = stim_dur
        clamp.amp = stim_amp
        self.stimuli.append(clamp)

        self._init_simulation()
        h.continuerun(sim_time)

        # Extract recorded vectors
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa_inward = -np.array(self.recordings["i_ampa"])
        i_nmda_inward = self._get_total_nmda_inward(t)

        eff_mg = self.synapses["nmda_cfg"]["mg"]
        eff_ampa_gmax = self.synapses["ampa_cfg"]["gmax"]
        eff_nmda_gmax = self.synapses["nmda_cfg"]["gmax"]

        b_mg = (
            np.array(self.recordings["b_mg"])
            if "b_mg" in self.recordings
            else 1.0 / (1.0 + np.exp(-0.062 * v_gc_gemm) * (eff_mg / 3.57))
        )
        cai_gemm = (
            np.array(self.recordings["cai_gemm"])
            if "cai_gemm" in self.recordings
            else np.zeros_like(t)
        )

        # Baselines (1 ms before stimulus onset)
        base_idx = max(0, min(int((stim_time - 1.0) / dt), len(t) - 1))
        v_mc_syn_base = float(v_mc_syn[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        v_gc_soma_base = float(v_gc_soma[base_idx])
        cai_base = float(cai_gemm[base_idx])

        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        # 1. Presynaptic Lateral Dendrite AP Peak
        idx_mc_syn_peak = stim_indices[np.argmax(v_mc_syn[stim_mask])]
        v_mc_syn_peak = float(v_mc_syn[idx_mc_syn_peak])
        t_mcsegpeak = float(t[idx_mc_syn_peak])
        mc_seg_ap_amp = v_mc_syn_peak - v_mc_syn_base

        # 2. AMPA Kinetics & Charge
        i_ampa_peak_nA = float(np.max(i_ampa_inward[stim_mask]))
        t_ampa_peak = (
            float(t[stim_indices[np.argmax(i_ampa_inward[stim_mask])]])
            if i_ampa_peak_nA > 1e-5
            else np.nan
        )
        q_ampa_pC = float(np.sum(np.maximum(0.0, i_ampa_inward[stim_mask])) * dt)

        ampa_tau = np.nan
        if i_ampa_peak_nA > 1e-5:
            post_ampa = np.where(t >= t_ampa_peak)[0]
            cross_ampa = np.where(i_ampa_inward[post_ampa] <= (i_ampa_peak_nA / np.e))[0]
            if len(cross_ampa) > 0:
                ampa_tau = float(t[post_ampa[cross_ampa[0]]] - t_ampa_peak)

        # 3. NMDA Kinetics & Charge (i + ica summed)
        i_nmda_peak_nA = float(np.max(i_nmda_inward[stim_mask]))
        t_nmda_peak = (
            float(t[stim_indices[np.argmax(i_nmda_inward[stim_mask])]])
            if i_nmda_peak_nA > 1e-6
            else np.nan
        )
        q_nmda_pC = float(np.sum(np.maximum(0.0, i_nmda_inward[stim_mask])) * dt)

        nmda_tau = np.nan
        if i_nmda_peak_nA > 1e-6:
            post_nmda = np.where(t >= t_nmda_peak)[0]
            cross_nmda = np.where(i_nmda_inward[post_nmda] <= (i_nmda_peak_nA / np.e))[0]
            if len(cross_nmda) > 0:
                nmda_tau = float(t[post_nmda[cross_nmda[0]]] - t_nmda_peak)

        # 4. Postsynaptic Gemmule Calcium Dynamics
        idx_cai_peak = stim_indices[np.argmax(cai_gemm[stim_mask])]
        cai_peak = float(cai_gemm[idx_cai_peak])
        t_cai_peak = float(t[idx_cai_peak])
        delta_cai = cai_peak - cai_base

        cai_decay_target = cai_base + (delta_cai / np.e)
        post_cai = np.where(t >= t_cai_peak)[0]
        cai_tau = np.nan
        if len(post_cai) > 0 and delta_cai > 1e-7:
            cross_cai = np.where(cai_gemm[post_cai] <= cai_decay_target)[0]
            if len(cross_cai) > 0:
                cai_tau = float(t[post_cai[cross_cai[0]]] - t_cai_peak)

        # 5. Postsynaptic Potentials & EPSP Half-Duration (Schoppa t_1/2)
        idx_gc_gemm_peak = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        idx_gc_soma_peak = stim_indices[np.argmax(v_gc_soma[stim_mask])]

        v_gc_gemm_peak = float(v_gc_gemm[idx_gc_gemm_peak])
        v_gc_soma_peak = float(v_gc_soma[idx_gc_soma_peak])

        t_gcgemmpeak = float(t[idx_gc_gemm_peak])
        t_gcsomapeak = float(t[idx_gc_soma_peak])

        gc_gemm_epsp_amp = v_gc_gemm_peak - v_gc_gemm_base
        gc_soma_epsp_amp = v_gc_soma_peak - v_gc_soma_base
        transfer_ratio = (
            gc_soma_epsp_amp / gc_gemm_epsp_amp if gc_gemm_epsp_amp > 1e-4 else 0.0
        )

        # Somatic EPSP 50% decay time from peak (t_1/2 in Schoppa et al., 1998)
        gc_soma_epsp_t_half = np.nan
        if gc_soma_epsp_amp > 1e-4:
            half_targ_v = v_gc_soma_base + 0.5 * gc_soma_epsp_amp
            post_soma_pk = np.where(t >= t_gcsomapeak)[0]
            half_cross = np.where(v_gc_soma[post_soma_pk] <= half_targ_v)[0]
            if len(half_cross) > 0:
                gc_soma_epsp_t_half = float(t[post_soma_pk[half_cross[0]]] - t_gcsomapeak)

        b_at_peak_epsp = float(b_mg[idx_gc_gemm_peak])

        # Latencies
        dt_mcseg_gcgemm = t_gcgemmpeak - t_mcsegpeak
        dt_gcgemm_gcsoma = t_gcsomapeak - t_gcgemmpeak
        dt_mcseg_gcsoma = t_gcsomapeak - t_mcsegpeak

        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "ampa_gmax_uS": float(eff_ampa_gmax),
            "nmda_gmax_uS": float(eff_nmda_gmax),
            "mg_conc_mM": float(eff_mg),
            "mc_seg_ap_amp_mV": float(mc_seg_ap_amp),
            "i_ampa_peak_nA": float(i_ampa_peak_nA),
            "q_ampa_pC": float(q_ampa_pC),
            "i_ampa_decay_tau_ms": float(ampa_tau),
            "i_nmda_peak_nA": float(i_nmda_peak_nA),
            "q_nmda_pC": float(q_nmda_pC),
            "i_nmda_decay_tau_ms": float(nmda_tau),
            "b_mg_at_peak_epsp": float(b_at_peak_epsp),
            "delta_cai_mM": float(delta_cai),
            "cai_decay_tau_ms": float(cai_tau),
            "gc_gemm_epsp_amp_mV": float(gc_gemm_epsp_amp),
            "gc_soma_epsp_amp_mV": float(gc_soma_epsp_amp),
            "gc_soma_epsp_t_half_ms": float(gc_soma_epsp_t_half),
            "gemm_to_soma_transfer_ratio": float(transfer_ratio),
            "dt_mcsegpeak_gcgemmpeak_ms": float(dt_mcseg_gcgemm),
            "dt_gcgemmpeak_gcsomapeak_ms": float(dt_gcgemm_gcsoma),
            "dt_mcsegpeak_gcsomapeak_ms": float(dt_mcseg_gcsoma),
        }

        eval_points = {
            "t": t,
            "stim_time": stim_time,
            "v_mc_syn": v_mc_syn,
            "v_mc_syn_base": v_mc_syn_base,
            "v_mc_syn_peak": v_mc_syn_peak,
            "t_mcsegpeak": t_mcsegpeak,
            "i_ampa_inward": i_ampa_inward,
            "i_ampa_peak_nA": i_ampa_peak_nA,
            "t_ampa_peak": t_ampa_peak,
            "i_nmda_inward": i_nmda_inward,
            "i_nmda_peak_nA": i_nmda_peak_nA,
            "t_nmda_peak": t_nmda_peak,
            "cai_gemm": cai_gemm,
            "cai_base": cai_base,
            "cai_peak": cai_peak,
            "t_cai_peak": t_cai_peak,
            "cai_tau": cai_tau,
            "cai_decay_target": cai_decay_target,
            "v_gc_gemm": v_gc_gemm,
            "v_gc_gemm_base": v_gc_gemm_base,
            "v_gc_gemm_peak": v_gc_gemm_peak,
            "t_gcgemmpeak": t_gcgemmpeak,
            "v_gc_soma": v_gc_soma,
            "v_gc_soma_base": v_gc_soma_base,
            "v_gc_soma_peak": v_gc_soma_peak,
            "t_gcsomapeak": t_gcsomapeak,
        }

        # Terminal Display
        print("\n" + "=" * 70)
        print(
            f" COUPLED AMPA + NMDA TRANSMISSION [Mg2+={eff_mg:.1f} mM | "
            f"MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 70)
        print("  [Presynaptic Spike]")
        print(f"    • MC Lateral Dendrite AP Amp   : {metrics['mc_seg_ap_amp_mV']:.2f} mV")
        print("  [Synaptic Currents & Calcium]")
        print(
            f"    • Peak I_AMPA (gmax={eff_ampa_gmax:.4f} uS): {metrics['i_ampa_peak_nA']:.4f} nA (Q: {metrics['q_ampa_pC']:.4f} pC)"
        )
        print(
            f"    • Peak I_NMDA (gmax={eff_nmda_gmax:.4f} uS): {metrics['i_nmda_peak_nA']:.5f} nA (Q: {metrics['q_nmda_pC']:.4f} pC)"
        )
        print(f"    • Mg Unblock B(V) at Peak EPSP : {metrics['b_mg_at_peak_epsp']:.4f}")
        print(f"    • Gemmule [Ca2+]i Elevation    : {metrics['delta_cai_mM'] * 1e3:.4f} uM")
        print(f"    • Gemmule [Ca2+]i Decay Tau    : {metrics['cai_decay_tau_ms']:.1f} ms")
        print("  [Postsynaptic Potentials]")
        print(f"    • GC Gemmule EPSP Amplitude    : {metrics['gc_gemm_epsp_amp_mV']:.3f} mV")
        print(
            f"    • GC Soma EPSP Amp / t_1/2     : {metrics['gc_soma_epsp_amp_mV']:.4f} mV / {metrics['gc_soma_epsp_t_half_ms']:.1f} ms"
        )
        print(f"    • Gemmule-to-Soma Transfer     : {metrics['gemm_to_soma_transfer_ratio']:.4f}")
        print("  [Delays]")
        print(f"    • dt_mcseg_gcgemm              : {metrics['dt_mcsegpeak_gcgemmpeak_ms']:.2f} ms")
        print(f"    • dt_gcgemm_gcsoma             : {metrics['dt_gcgemmpeak_gcsomapeak_ms']:.2f} ms")
        print(f"    • dt_mcseg_gcsoma (Total)      : {metrics['dt_mcsegpeak_gcsomapeak_ms']:.2f} ms")
        print("=" * 70 + "\n")

        if export_csv:
            df_rows = [
                {"Metric": k, "Value": round(v, 5) if isinstance(v, float) else v}
                for k, v in metrics.items()
            ]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGCAmpaNmdaCharacterizer] Coupled metrics exported to: {csv_path}")

        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            )
            self._plot_coupled_verification(eval_points, metrics, plot_path)

        return metrics

    def _plot_coupled_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """Renders a 6-panel verification figure with right-hand summary cards."""
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 2.0
        t_zoom_max = min(np.max(t), t_stim + 250.0)

        fig = plt.figure(figsize=(14, 16.5))
        gs = fig.add_gridspec(6, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.36)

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
            line_height = min(0.20, 0.80 / max(n_lines, 1))
            y_start = 0.5 + ((n_lines - 1) * line_height / 2.0)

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

        # 1. MC Lateral Dendrite Potential
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_syn"], color="firebrick", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_syn_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsegpeak"], p["v_mc_syn_peak"], "ro", ms=6, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_mcsegpeak"], p["v_mc_syn_peak"]),
            xytext=(p["t_mcsegpeak"], p["v_mc_syn_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.axvline(p["t_mcsegpeak"], color="firebrick", ls="--", alpha=0.5, lw=1.2)
        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell lateral dendrite potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Base: {p['v_mc_syn_base']:.1f} mV", "gray", False),
                (f"Peak: {p['v_mc_syn_peak']:.1f} mV", "red", True),
                (f"mc_seg_ap_amp:\n  {m['mc_seg_ap_amp_mV']:.1f} mV", "crimson", True),
            ],
            edge_color="firebrick",
        )

        # 2. AMPA Synaptic Current
        ax = axes_trace[1]
        ax.plot(t, p["i_ampa_inward"], color="#1f77b4", lw=1.6, label="Inward I_AMPA")
        mask_q = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q], 0, p["i_ampa_inward"][mask_q], color="#1f77b4", alpha=0.2, label=f"Q = {m['q_ampa_pC']:.4f} pC"
        )
        if not np.isnan(p["t_ampa_peak"]) and p["i_ampa_peak_nA"] > 1e-5:
            ax.plot(p["t_ampa_peak"], p["i_ampa_peak_nA"], "o", color="#1f77b4", ms=6, zorder=5)

        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title("2. AMPA synaptic current", fontsize=11, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_ampa = ScalarFormatter(useMathText=True)
        formatter_ampa.set_scientific(True)
        formatter_ampa.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_ampa)

        render_colored_card(
            axes_text[1],
            [
                (f"gmax: {m['ampa_gmax_uS']:.4f} uS", "#1f77b4", True),
                (f"Peak I:\n  {m['i_ampa_peak_nA']:.4f} nA", "#1f77b4", True),
                (f"Charge Q:\n  {m['q_ampa_pC']:.4f} pC", "#1f77b4", False),
                (f"tau_decay:\n  {m['i_ampa_decay_tau_ms']:.2f} ms", "darkorange", False),
            ],
            edge_color="#1f77b4",
        )

        # 3. NMDA Synaptic Current (Total i + ica)
        ax = axes_trace[2]
        ax.plot(t, p["i_nmda_inward"], color="darkmagenta", lw=1.6, label="Inward I_NMDA (i+ica)")
        ax.fill_between(
            t[mask_q], 0, p["i_nmda_inward"][mask_q], color="mediumpurple", alpha=0.2, label=f"Q = {m['q_nmda_pC']:.4f} pC"
        )
        if not np.isnan(p["t_nmda_peak"]) and p["i_nmda_peak_nA"] > 1e-6:
            ax.plot(p["t_nmda_peak"], p["i_nmda_peak_nA"], "mo", ms=6, zorder=5)

        ax.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax.set_title("3. NMDA synaptic current (total i + ica)", fontsize=11, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_nmda = ScalarFormatter(useMathText=True)
        formatter_nmda.set_scientific(True)
        formatter_nmda.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_nmda)

        render_colored_card(
            axes_text[2],
            [
                (f"gmax: {m['nmda_gmax_uS']:.4f} uS", "darkmagenta", True),
                (f"Peak I:\n  {m['i_nmda_peak_nA']:.5f} nA", "darkmagenta", True),
                (f"Charge Q:\n  {m['q_nmda_pC']:.4f} pC", "mediumpurple", False),
                (f"B(V) unblock:\n  {m['b_mg_at_peak_epsp']:.3f}", "gray", False),
            ],
            edge_color="darkmagenta",
        )

        # 4. Gemmule Calcium Dynamics
        ax = axes_trace[3]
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

        if not np.isnan(p.get("cai_tau", np.nan)):
            cai_target_uM = p["cai_decay_target"] * 1e3
            ax.plot(p["t_cai_peak"] + p["cai_tau"], cai_target_uM, "s", color="saddlebrown", ms=5, label="1/e Target")

        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title("4. Postsynaptic gemmule calcium accumulation", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[3],
            [
                (f"Base [Ca]:\n  {cai_base_uM:.4f} uM", "gray", False),
                (f"delta_cai:\n  {m.get('delta_cai_mM', 0.0) * 1e3:.4f} uM", "darkorange", True),
                (f"tau_cai:\n  {m.get('cai_decay_tau_ms', np.nan):.1f} ms", "saddlebrown", False),
            ],
            edge_color="darkorange",
        )

        # 5. GC Gemmule Potential
        ax = axes_trace[4]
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
        ax.set_title("5. Postsynaptic GC Gemmule body potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"gc_gemm_epsp_amp:\n  {m['gc_gemm_epsp_amp_mV']:.3f} mV", "darkorange", True),
                (f"dt_mcseg_gcgemm:\n  {m['dt_mcsegpeak_gcgemmpeak_ms']:.2f} ms", "blue", True),
            ],
            edge_color="darkorange",
        )

        # 6. GC Soma Potential & Delays
        ax = axes_trace[5]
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
        ax.annotate(
            "",
            xy=(p["t_gcsomapeak"], y_bar_total),
            xytext=(p["t_mcsegpeak"], y_bar_total),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )

        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("6. Postsynaptic GC cell somata potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[5],
            [
                (f"gc_soma_epsp_amp:\n  {m['gc_soma_epsp_amp_mV']:.4f} mV", "navy", True),
                (f"EPSP t_1/2:\n  {m['gc_soma_epsp_t_half_ms']:.1f} ms", "teal", False),
                (f"transfer_ratio:\n  {m['gemm_to_soma_transfer_ratio']:.4f}", "navy", False),
                (f"dt_mcseg_soma:\n  {m['dt_mcsegpeak_gcsomapeak_ms']:.2f} ms", "crimson", True),
            ],
            edge_color="navy",
        )

        axes_trace[5].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Coupled AMPA + NMDA Transmission ([Mg2+]={m['mg_conc_mM']:.1f} mM) | "
            f"MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCAmpaNmdaCharacterizer] Verification plot saved to: {save_path}")

    # -------------------------------------------------------------------------
    # Protocol 2: Repetitive Spike Train Transmission
    # -------------------------------------------------------------------------
    def measure_spike_train_transmission(
        self,
        stim_times: Optional[Sequence[float]] = None,
        stim_amps: Union[float, Sequence[float]] = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 320.0,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        ampa_gmax: Optional[float] = None,
        nmda_gmax: Optional[float] = None,
        mg_conc: Optional[float] = None,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_spike_train_ampa_nmda",
    ) -> Dict[str, Any]:
        """Executes a repetitive presynaptic spike train transmission experiment."""
        if stim_times is None:
            stim_times = [50.0, 75.0, 100.0, 125.0, 150.0]
        stim_times = sorted(list(stim_times))
        n_spikes = len(stim_times)

        if isinstance(stim_amps, (int, float)):
            stim_amps = [float(stim_amps)] * n_spikes
        else:
            stim_amps = [float(a) for a in stim_amps]
            if len(stim_amps) != n_spikes:
                raise ValueError(f"stim_amps length ({len(stim_amps)}) must match stim_times ({n_spikes})")

        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)

        ampa_ov = {"gmax": float(ampa_gmax)} if ampa_gmax is not None else {}
        nmda_ov = {}
        if nmda_gmax is not None:
            nmda_ov["gmax"] = float(nmda_gmax)
        if mg_conc is not None:
            nmda_ov["mg"] = float(mg_conc)

        self._reset_nrn_state()
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses(ampa_override=ampa_ov, nmda_override=nmda_ov)
        self._setup_recordings()

        for t_stim, amp in zip(stim_times, stim_amps):
            clamp = h.IClamp(self.mc_stim_seg)
            clamp.delay = t_stim
            clamp.dur = stim_dur
            clamp.amp = amp
            self.stimuli.append(clamp)

        self._init_simulation()
        h.continuerun(sim_time)

        t = np.array(self.recordings["t"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa_inward = -np.array(self.recordings["i_ampa"])
        i_nmda_inward = self._get_total_nmda_inward(t)
        cai_gemm = (
            np.array(self.recordings["cai_gemm"])
            if "cai_gemm" in self.recordings
            else np.zeros_like(t)
        )

        nmda_peaks_nA = []
        t_nmda_peaks = []
        gc_gemm_peaks_mV = []
        t_gc_gemm_peaks = []
        gc_soma_peaks_mV = []
        t_gc_soma_peaks = []
        mc_syn_peaks_mV = []
        t_mc_syn_peaks = []

        for i in range(n_spikes):
            t_start = stim_times[i]
            t_end = stim_times[i + 1] if i + 1 < n_spikes else sim_time
            win_mask = (t >= t_start) & (t < t_end)
            win_indices = np.where(win_mask)[0]

            if len(win_indices) == 0:
                continue

            idx_mc = win_indices[np.argmax(v_mc_syn[win_mask])]
            mc_syn_peaks_mV.append(float(v_mc_syn[idx_mc]))
            t_mc_syn_peaks.append(float(t[idx_mc]))

            idx_nmda = win_indices[np.argmax(i_nmda_inward[win_mask])]
            nmda_peaks_nA.append(float(i_nmda_inward[idx_nmda]))
            t_nmda_peaks.append(float(t[idx_nmda]))

            idx_gemm = win_indices[np.argmax(v_gc_gemm[win_mask])]
            gc_gemm_peaks_mV.append(float(v_gc_gemm[idx_gemm]))
            t_gc_gemm_peaks.append(float(t[idx_gemm]))

            idx_soma = win_indices[np.argmax(v_gc_soma[win_mask])]
            gc_soma_peaks_mV.append(float(v_gc_soma[idx_soma]))
            t_gc_soma_peaks.append(float(t[idx_soma]))

        post_stim_mask = t >= stim_times[0]
        post_indices = np.where(post_stim_mask)[0]
        idx_cai_max = post_indices[np.argmax(cai_gemm[post_stim_mask])]
        cai_peak_post_train_mM = float(cai_gemm[idx_cai_max])
        t_cai_peak = float(t[idx_cai_max])

        nmda_first = nmda_peaks_nA[0] if len(nmda_peaks_nA) > 0 else 0.0
        nmda_last = nmda_peaks_nA[-1] if len(nmda_peaks_nA) > 0 else 0.0
        rel_change_nmda = (
            float((nmda_last - nmda_first) / nmda_first) if nmda_first > 1e-6 else np.nan
        )

        metrics = {
            "n_spikes": n_spikes,
            "stim_times": stim_times,
            "nmda_peaks_nA": nmda_peaks_nA,
            "nmda_rel_change_ratio": rel_change_nmda,
            "peak_cai_post_train_mM": cai_peak_post_train_mM,
            "peak_cai_post_train_uM": cai_peak_post_train_mM * 1e3,
            "gc_gemm_peaks_mV": gc_gemm_peaks_mV,
            "gc_soma_peaks_mV": gc_soma_peaks_mV,
        }

        eval_points = {
            "t": t,
            "stim_times": stim_times,
            "v_mc_syn": v_mc_syn,
            "t_mc_syn_peaks": t_mc_syn_peaks,
            "mc_syn_peaks_mV": mc_syn_peaks_mV,
            "i_ampa_inward": i_ampa_inward,
            "i_nmda_inward": i_nmda_inward,
            "t_nmda_peaks": t_nmda_peaks,
            "nmda_peaks_nA": nmda_peaks_nA,
            "cai_gemm": cai_gemm,
            "t_cai_peak": t_cai_peak,
            "cai_peak_post_train_mM": cai_peak_post_train_mM,
            "v_gc_gemm": v_gc_gemm,
            "t_gc_gemm_peaks": t_gc_gemm_peaks,
            "gc_gemm_peaks_mV": gc_gemm_peaks_mV,
            "v_gc_soma": v_gc_soma,
            "t_gc_soma_peaks": t_gc_soma_peaks,
            "gc_soma_peaks_mV": gc_soma_peaks_mV,
            "eff_ampa_gmax": self.synapses["ampa_cfg"]["gmax"],
        }

        print("\n" + "=" * 70)
        print(
            f" SPIKE TRAIN TRANSMISSION ({n_spikes} pulses) [MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 70)
        print("  [NMDA Current Peaks (Total i + ica)]")
        for idx, (tp, pk) in enumerate(zip(t_nmda_peaks, nmda_peaks_nA), 1):
            print(f"    • Spike {idx} (t={tp:.1f} ms) : {pk:.5f} nA")
        print(f"    • Relative NMDA Change (Last vs 1st) : {rel_change_nmda * 100:+.2f}%")
        print("  [Gemmule Postsynaptic Calcium]")
        print(
            f"    • Peak [Ca2+]i Post-Train            : {cai_peak_post_train_mM * 1e3:.4f} uM (at t={t_cai_peak:.1f} ms)"
        )
        print("  [Gemmule Membrane Potential Peaks]")
        for idx, (tp, pk) in enumerate(zip(t_gc_gemm_peaks, gc_gemm_peaks_mV), 1):
            print(f"    • Spike {idx} (t={tp:.1f} ms) : {pk:.2f} mV")
        print("  [Soma Membrane Potential Peaks]")
        for idx, (tp, pk) in enumerate(zip(t_gc_soma_peaks, gc_soma_peaks_mV), 1):
            print(f"    • Spike {idx} (t={tp:.1f} ms) : {pk:.2f} mV")
        print("=" * 70 + "\n")

        if export_csv:
            flat_rows = [
                {"Metric": "n_spikes", "Value": n_spikes},
                {"Metric": "nmda_rel_change_ratio", "Value": round(rel_change_nmda, 5)},
                {"Metric": "peak_cai_post_train_uM", "Value": round(cai_peak_post_train_mM * 1e3, 5)},
            ]
            for i, p_val in enumerate(nmda_peaks_nA, 1):
                flat_rows.append({"Metric": f"i_nmda_peak_spike_{i}_nA", "Value": round(p_val, 5)})
            for i, p_val in enumerate(gc_gemm_peaks_mV, 1):
                flat_rows.append({"Metric": f"v_gc_gemm_peak_spike_{i}_mV", "Value": round(p_val, 3)})
            for i, p_val in enumerate(gc_soma_peaks_mV, 1):
                flat_rows.append({"Metric": f"v_gc_soma_peak_spike_{i}_mV", "Value": round(p_val, 3)})

            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
            print(f"[MCGCAmpaNmdaCharacterizer] Spike train metrics exported to: {csv_path}")

        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            )
            self._plot_spike_train_verification(eval_points, metrics, plot_path)

        return metrics

    def _plot_spike_train_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """Renders a 6-panel verification figure for repetitive spike train transmission."""
        t = p["t"]
        t_stim_first = p["stim_times"][0]
        t_zoom_min = t_stim_first - 5.0
        t_zoom_max = min(np.max(t), p["stim_times"][-1] + 160.0)

        fig = plt.figure(figsize=(14, 17))
        gs = fig.add_gridspec(6, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.36)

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
            line_height = min(0.15, 0.82 / max(n_lines, 1))
            y_start = 0.5 + ((n_lines - 1) * line_height / 2.0)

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
                    fontsize=8.5,
                    family="monospace",
                    zorder=2,
                )

        # 1. MC Lateral Dendrite Potential
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_syn"], color="firebrick", lw=1.5, label=f"MC dend({self.mc_dend_pos:.1f})")
        for t_p, v_p in zip(p["t_mc_syn_peaks"], p["mc_syn_peaks_mV"]):
            ax.plot(t_p, v_p, "ro", ms=4.5, zorder=5)
        for ts in p["stim_times"]:
            ax.axvline(ts, color="gray", ls=":", alpha=0.6, lw=1.0)

        isi = (p["stim_times"][1] - p["stim_times"][0]) if len(p["stim_times"]) > 1 else 0.0
        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell lateral dendrite spike train", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Spike Train: {m['n_spikes']} APs", "firebrick", True),
                (f"Interval: {isi:.1f} ms", "gray", False),
            ],
            edge_color="firebrick",
        )

        # 2. AMPA Synaptic Current
        ax = axes_trace[1]
        ax.plot(t, p["i_ampa_inward"], color="#1f77b4", lw=1.5, label="Inward I_AMPA")
        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title("2. AMPA synaptic current", fontsize=11, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_ampa = ScalarFormatter(useMathText=True)
        formatter_ampa.set_scientific(True)
        formatter_ampa.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_ampa)

        render_colored_card(
            axes_text[1],
            [(f"gmax: {p['eff_ampa_gmax']:.4f} uS", "#1f77b4", True)],
            edge_color="#1f77b4",
        )

        # 3. NMDA Synaptic Current
        ax = axes_trace[2]
        ax.plot(t, p["i_nmda_inward"], color="darkmagenta", lw=1.5, label="Inward I_NMDA (i+ica)")
        for tp, pk in zip(p["t_nmda_peaks"], p["nmda_peaks_nA"]):
            ax.plot(tp, pk, "mo", ms=5, zorder=5)

        ax.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax.set_title("3. NMDA synaptic current (consecutive peaks)", fontsize=11, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_nmda = ScalarFormatter(useMathText=True)
        formatter_nmda.set_scientific(True)
        formatter_nmda.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_nmda)

        nmda_card_lines = []
        for idx, pk in enumerate(m["nmda_peaks_nA"], 1):
            nmda_card_lines.append((f"Peak {idx}: {pk:.5f} nA", "darkmagenta", False))
        rel_chg = m["nmda_rel_change_ratio"]
        nmda_card_lines.append((f"Rel dI (L-1):\n  {rel_chg * 100:+.1f}%", "purple", True))

        render_colored_card(axes_text[2], nmda_card_lines, edge_color="darkmagenta")

        # 4. Gemmule Calcium Dynamics
        ax = axes_trace[3]
        cai_uM = p["cai_gemm"] * 1e3
        cai_peak_uM = p["cai_peak_post_train_mM"] * 1e3
        ax.plot(t, cai_uM, color="darkorange", lw=1.6, label="Gemmule [Ca2+]i")
        ax.plot(p["t_cai_peak"], cai_peak_uM, "o", color="darkorange", ms=6, zorder=5)

        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title("4. Postsynaptic gemmule calcium accumulation", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[3],
            [
                (f"Peak [Ca2+]i:\n  {m['peak_cai_post_train_uM']:.4f} uM", "darkorange", True),
                (f"t_peak: {p['t_cai_peak']:.1f} ms", "darkorange", False),
            ],
            edge_color="darkorange",
        )

        # 5. GC Gemmule Potential
        ax = axes_trace[4]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.5, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        for tp, pk in zip(p["t_gc_gemm_peaks"], p["gc_gemm_peaks_mV"]):
            ax.plot(tp, pk, "o", color="darkorange", ms=5, zorder=5)

        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("5. Postsynaptic GC Gemmule body potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        gemm_card_lines = [(f"Peak {idx}: {pk:.2f} mV", "darkorange", False) for idx, pk in enumerate(m["gc_gemm_peaks_mV"], 1)]
        render_colored_card(axes_text[4], gemm_card_lines, edge_color="darkorange")

        # 6. GC Soma Potential
        ax = axes_trace[5]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.5, label="GC Soma V")
        for tp, pk in zip(p["t_gc_soma_peaks"], p["gc_soma_peaks_mV"]):
            ax.plot(tp, pk, "o", color="navy", ms=5, zorder=5)

        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("6. Postsynaptic GC cell somata potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        soma_card_lines = [(f"Peak {idx}: {pk:.2f} mV", "navy", False) for idx, pk in enumerate(m["gc_soma_peaks_mV"], 1)]
        render_colored_card(axes_text[5], soma_card_lines, edge_color="navy")

        axes_trace[5].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Coupled AMPA + NMDA Spike Train Transmission | MC dend({self.mc_dend_pos:.2f}) -> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCAmpaNmdaCharacterizer] Spike train verification plot saved to: {save_path}")

    # -------------------------------------------------------------------------
    # Protocol 3: Spatiotemporal Integration (2 MCs -> 2 Gemmules on 1 GC)
    # -------------------------------------------------------------------------
    def measure_spatiotemporal_integration(
        self,
        stim_time_mc1: float = 50.0,
        stim_time_mc2: float = 55.0,
        gc_apic_pos_nmda: float = 0.2,
        gc_apic_pos_ampa: float = 0.3,
        mc1_dend_pos: float = 0.2,
        mc2_dend_pos: float = 0.2,
        stim_amp: float = 1.2,
        stim_dur: float = 3.0,
        sim_time: float = 320.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_spatiotemporal_2mc",
    ) -> Dict[str, Any]:
        """
        Executes a spatial-temporal integration experiment using two complete Mitral cells
        converging onto two distinct gemmules on a single Granule cell.
        """
        self._reset_nrn_state()
        self._apply_global_physics()

        # 1. Build Cells (Two MCs, One GC)
        self.mc1 = Mitral(gid=0, **self.mc_params)
        self.mc2 = Mitral(gid=1, **self.mc_params)
        self.gc = Granule(gid=2, **self.gc_params)

        # 2. Add two distinct gemmules to the GC BEFORE leak balancing
        self.gemm_nmda = self.gc.add_gemmule(location=gc_apic_pos_nmda)
        self.gemm_ampa = self.gc.add_gemmule(location=gc_apic_pos_ampa)

        mc1_sec = self.mc1.dends[0] if hasattr(self.mc1, "dends") and len(self.mc1.dends) > 0 else self.mc1.dend
        self.mc1_syn_seg = mc1_sec(mc1_dend_pos)
        self.mc1_stim_seg = self.mc1.soma(0.5) if self.stim_target == "soma" else mc1_sec(self.stim_dend_pos)

        mc2_sec = self.mc2.dends[0] if hasattr(self.mc2, "dends") and len(self.mc2.dends) > 0 else self.mc2.dend
        self.mc2_syn_seg = mc2_sec(mc2_dend_pos)
        self.mc2_stim_seg = self.mc2.soma(0.5) if self.stim_target == "soma" else mc2_sec(self.stim_dend_pos)

        # 3. Build Synapses
        s_nmda = self._instantiate_nmda_mechanism(self.gemm_nmda(0.5), self.nmda_params)
        h.setpointer(self.mc1_syn_seg._ref_v, "vpre", s_nmda)

        s_ampa = self._instantiate_ampa_mechanism(self.gemm_ampa(0.5), self.ampa_params)
        h.setpointer(self.mc2_syn_seg._ref_v, "vpre", s_ampa)

        self.synapses = {"NMDA": s_nmda, "AMPA": s_ampa}

        # 4. Recordings
        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            "v_mc1_syn": h.Vector().record(self.mc1_syn_seg._ref_v),
            "v_mc2_syn": h.Vector().record(self.mc2_syn_seg._ref_v),
            "v_gc_gemm_nmda": h.Vector().record(self.gemm_nmda(0.5)._ref_v),
            "v_gc_gemm_ampa": h.Vector().record(self.gemm_ampa(0.5)._ref_v),
            "v_gc_soma": h.Vector().record(self.gc.soma(0.5)._ref_v),
            "i_ampa": h.Vector().record(s_ampa._ref_i),
            "i_nmda": h.Vector().record(s_nmda._ref_i),
        }
        if hasattr(s_nmda, "_ref_ica"):
            self.recordings["ica_nmda"] = h.Vector().record(s_nmda._ref_ica)
        if hasattr(self.gemm_nmda(0.5), "_ref_cai"):
            self.recordings["cai_gemm_nmda"] = h.Vector().record(self.gemm_nmda(0.5)._ref_cai)

        # 5. Dual Stimuli
        clamp_mc1 = h.IClamp(self.mc1_stim_seg)
        clamp_mc1.delay = stim_time_mc1
        clamp_mc1.dur = stim_dur
        clamp_mc1.amp = stim_amp
        self.stimuli.append(clamp_mc1)

        clamp_mc2 = h.IClamp(self.mc2_stim_seg)
        clamp_mc2.delay = stim_time_mc2
        clamp_mc2.dur = stim_dur
        clamp_mc2.amp = stim_amp
        self.stimuli.append(clamp_mc2)

        # 6. Balance leaks and initialize all three cells
        balance_and_initialize({
            self.mc1: self.mc_vinit,
            self.mc2: self.mc_vinit,
            self.gc: self.gc_vinit,
        })
        h.continuerun(sim_time)

        # 7. Extract Metrics
        t = np.array(self.recordings["t"])
        v_gc_gemm_nmda = np.array(self.recordings["v_gc_gemm_nmda"])
        v_gc_gemm_ampa = np.array(self.recordings["v_gc_gemm_ampa"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])

        i_nmda_inward = self._get_total_nmda_inward(t)
        i_ampa_inward = -np.array(self.recordings["i_ampa"])
        cai_nmda = np.array(self.recordings.get("cai_gemm_nmda", np.zeros_like(t)))

        first_stim = min(stim_time_mc1, stim_time_mc2)
        stim_mask = t >= first_stim

        peak_nmda_nA = float(np.max(i_nmda_inward[stim_mask]))
        peak_ampa_nA = float(np.max(i_ampa_inward[stim_mask]))
        peak_cai_uM = float(np.max(cai_nmda[stim_mask])) * 1e3

        metrics = {
            "dt_mc2_mc1_ms": float(stim_time_mc2 - stim_time_mc1),
            "peak_i_nmda_nA": peak_nmda_nA,
            "peak_i_ampa_nA": peak_ampa_nA,
            "peak_cai_nmda_site_uM": peak_cai_uM,
            "peak_v_gemm_nmda_mV": float(np.max(v_gc_gemm_nmda[stim_mask])),
            "peak_v_gemm_ampa_mV": float(np.max(v_gc_gemm_ampa[stim_mask])),
            "peak_v_soma_mV": float(np.max(v_gc_soma[stim_mask])),
        }

        print("\n" + "=" * 70)
        print(
            f" SPATIOTEMPORAL INTEGRATION [MC1_NMDA(GC={gc_apic_pos_nmda}) | MC2_AMPA(GC={gc_apic_pos_ampa})]"
        )
        print("=" * 70)
        print(f"    • MC1 (NMDA) Stim Time : {stim_time_mc1:.1f} ms")
        print(f"    • MC2 (AMPA) Stim Time : {stim_time_mc2:.1f} ms (Δt = {metrics['dt_mc2_mc1_ms']:+.1f} ms)")
        print(f"    • Peak I_AMPA ({gc_apic_pos_ampa})    : {metrics['peak_i_ampa_nA']:.4f} nA")
        print(f"    • Peak I_NMDA ({gc_apic_pos_nmda})    : {metrics['peak_i_nmda_nA']:.5f} nA")
        print(f"    • NMDA Gemmule [Ca]i   : {metrics['peak_cai_nmda_site_uM']:.4f} uM")
        print(f"    • V_peak NMDA Gemm     : {metrics['peak_v_gemm_nmda_mV']:.2f} mV")
        print(f"    • V_peak AMPA Gemm     : {metrics['peak_v_gemm_ampa_mV']:.2f} mV")
        print("=" * 70 + "\n")

        if export_csv:
            df_rows = [{"Metric": k, "Value": round(v, 5)} for k, v in metrics.items()]
            csv_path = self.save_dir / f"{filename_prefix}_dt{metrics['dt_mc2_mc1_ms']:.1f}.csv"
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)

        if plot_verification:
            plot_path = self.save_dir / f"{filename_prefix}_verification_dt{metrics['dt_mc2_mc1_ms']:.1f}.png"
            self._plot_spatiotemporal_verification(
                self.recordings, i_nmda_inward, metrics, stim_time_mc1, stim_time_mc2, plot_path
            )

        return metrics

    def _plot_spatiotemporal_verification(self, recs, i_nmda_inward, metrics, t_mc1, t_mc2, save_path):
        """Renders 6-panel figure showing dual MC drives, distinct currents, and GC voltage spread."""
        t = np.array(recs["t"])
        t_min = min(t_mc1, t_mc2) - 5.0
        t_max = max(t_mc1, t_mc2) + 150.0

        fig = plt.figure(figsize=(12, 16))
        gs = fig.add_gridspec(6, 1, hspace=0.35)
        axes = [fig.add_subplot(gs[i]) for i in range(6)]
        for ax in axes[:-1]:
            ax.sharex(axes[-1])

        axes[0].plot(t, recs["v_mc1_syn"], color="firebrick", lw=1.5, label="MC1 Dendrite (drives NMDA)")
        axes[0].plot(t, recs["v_mc2_syn"], color="#1f77b4", lw=1.5, ls="--", label="MC2 Dendrite (drives AMPA)")
        axes[0].axvline(t_mc1, color="firebrick", alpha=0.3, ls=":")
        axes[0].axvline(t_mc2, color="#1f77b4", alpha=0.3, ls=":")
        axes[0].set_title(
            f"1. Presynaptic Mitral Cell Spikes (Δt = {metrics['dt_mc2_mc1_ms']:+.1f} ms)",
            fontweight="bold",
            loc="left",
        )
        axes[0].set_ylabel("V (mV)", fontweight="bold")
        axes[0].legend(loc="upper right", fontsize=8)

        axes[1].plot(t, -np.array(recs["i_ampa"]), color="#1f77b4", lw=1.5)
        axes[1].set_title(
            f"2. AMPA Current at Gemmule 2 (Peak: {metrics['peak_i_ampa_nA']:.4f} nA)",
            fontweight="bold",
            loc="left",
        )
        axes[1].set_ylabel("I_AMPA (nA)", fontweight="bold")

        axes[2].plot(t, i_nmda_inward, color="darkmagenta", lw=1.5)
        axes[2].set_title(
            f"3. Total NMDA Current at Gemmule 1 (Peak: {metrics['peak_i_nmda_nA']:.5f} nA)",
            fontweight="bold",
            loc="left",
        )
        axes[2].set_ylabel("I_NMDA (nA)", fontweight="bold")

        axes[3].plot(t, np.array(recs.get("cai_gemm_nmda", np.zeros_like(t))) * 1e3, color="darkorange", lw=1.5)
        axes[3].set_title(
            f"4. Calcium Accumulation at Gemmule 1 (Peak: {metrics['peak_cai_nmda_site_uM']:.4f} uM)",
            fontweight="bold",
            loc="left",
        )
        axes[3].set_ylabel("[Ca2+]i (uM)", fontweight="bold")

        axes[4].plot(t, recs["v_gc_gemm_nmda"], color="darkmagenta", lw=1.5, label="NMDA Gemmule 1 V")
        axes[4].plot(t, recs["v_gc_gemm_ampa"], color="#1f77b4", lw=1.5, label="AMPA Gemmule 2 V")
        axes[4].set_title("5. Postsynaptic Gemmule Potentials (Voltage Spread)", fontweight="bold", loc="left")
        axes[4].set_ylabel("V_gemm (mV)", fontweight="bold")
        axes[4].legend(loc="upper right", fontsize=8)

        axes[5].plot(t, recs["v_gc_soma"], color="navy", lw=1.5)
        axes[5].set_title("6. GC Somatic EPSP", fontweight="bold", loc="left")
        axes[5].set_ylabel("V_soma (mV)", fontweight="bold")
        axes[5].set_xlabel("Time (ms)", fontweight="bold")

        axes[5].set_xlim(t_min, t_max)
        for ax in axes:
            ax.grid(True, alpha=0.3)

        plt.suptitle("Spatial-Temporal NMDA Unblock (Dual MC Convergence Test)", fontsize=14, fontweight="bold", y=0.92)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()

    # -------------------------------------------------------------------------
    # Protocol 4: Backpropagating AP (bAP) NMDA Unblocking
    # -------------------------------------------------------------------------
    def measure_bap_nmda_unblock(
        self,
        stim_time_mc: float = 50.0,
        stim_time_gc: float = 55.0,
        mc_dend_pos: float = 0.2,
        gc_apic_pos: float = 0.6,
        stim_amp_mc: float = 1.2,
        stim_amp_gc: float = 0.5,
        stim_dur: float = 3.0,
        nmda_gmax: Optional[float] = None,
        sim_time: float = 320.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_bap_unblock",
    ) -> Dict[str, Any]:
        """
        Executes a backpropagating AP (bAP) NMDA unblock experiment with AMPA disabled.
        """
        self.mc_dend_pos = float(mc_dend_pos)
        self.gc_apic_pos = float(gc_apic_pos)

        ampa_ov = {"gmax": 0.0}
        nmda_ov = {"gmax": float(nmda_gmax)} if nmda_gmax is not None else {}

        self._reset_nrn_state()
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses(ampa_override=ampa_ov, nmda_override=nmda_ov)
        self._setup_recordings()

        # 1. Presynaptic MC Stimulus
        clamp_mc = h.IClamp(self.mc_stim_seg)
        clamp_mc.delay = stim_time_mc
        clamp_mc.dur = stim_dur
        clamp_mc.amp = stim_amp_mc
        self.stimuli.append(clamp_mc)

        # 2. Postsynaptic GC Somatic Stimulus (Evokes bAP)
        clamp_gc = h.IClamp(self.cell_b.soma(0.5))
        clamp_gc.delay = stim_time_gc
        clamp_gc.dur = stim_dur
        clamp_gc.amp = stim_amp_gc
        self.stimuli.append(clamp_gc)

        self._init_simulation()
        h.continuerun(sim_time)

        t = np.array(self.recordings["t"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_nmda_inward = self._get_total_nmda_inward(t)
        eff_mg = self.synapses["nmda_cfg"]["mg"]
        b_mg = (
            np.array(self.recordings["b_mg"])
            if "b_mg" in self.recordings
            else 1.0 / (1.0 + np.exp(-0.062 * v_gc_gemm) * (eff_mg / 3.57))
        )
        cai_gemm = np.array(self.recordings.get("cai_gemm", np.zeros_like(t)))

        first_stim = min(stim_time_mc, stim_time_gc)
        stim_mask = t >= first_stim
        stim_indices = np.where(stim_mask)[0]

        idx_mc = stim_indices[np.argmax(v_mc_syn[stim_mask])]
        idx_soma = stim_indices[np.argmax(v_gc_soma[stim_mask])]
        idx_gemm = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        idx_nmda = stim_indices[np.argmax(i_nmda_inward[stim_mask])]
        idx_cai = stim_indices[np.argmax(cai_gemm[stim_mask])]

        peak_nmda_nA = float(i_nmda_inward[idx_nmda])
        b_unblock_max = float(np.max(b_mg[stim_mask]))

        metrics = {
            "dt_bap_mc_ms": float(stim_time_gc - stim_time_mc),
            "mc_syn_peak_mV": float(v_mc_syn[idx_mc]),
            "gc_soma_peak_mV": float(v_gc_soma[idx_soma]),
            "gc_gemm_bap_peak_mV": float(v_gc_gemm[idx_gemm]),
            "peak_i_nmda_nA": peak_nmda_nA,
            "b_mg_max_unblock": b_unblock_max,
            "peak_cai_uM": float(cai_gemm[idx_cai]) * 1e3,
        }

        eval_points = {
            "t": t,
            "v_mc_syn": v_mc_syn,
            "t_mc": float(t[idx_mc]),
            "v_gc_soma": v_gc_soma,
            "t_soma": float(t[idx_soma]),
            "v_gc_gemm": v_gc_gemm,
            "t_gemm": float(t[idx_gemm]),
            "i_nmda": i_nmda_inward,
            "t_nmda": float(t[idx_nmda]),
            "cai_gemm": cai_gemm * 1e3,
            "t_cai": float(t[idx_cai]),
        }

        print("\n" + "=" * 70)
        print(
            f" bAP NMDA UNBLOCK TEST [MC dend({self.mc_dend_pos}) | GC bAP dt={metrics['dt_bap_mc_ms']:+.1f}ms]"
        )
        print("=" * 70)
        print(f"    • MC Stim Time         : {stim_time_mc:.1f} ms")
        print(f"    • GC Soma Stim Time    : {stim_time_gc:.1f} ms")
        print(f"    • GC Soma bAP Peak     : {metrics['gc_soma_peak_mV']:.2f} mV")
        print(f"    • GC Gemmule bAP Peak  : {metrics['gc_gemm_bap_peak_mV']:.2f} mV (Invasion)")
        print(f"    • Peak I_NMDA Unblocked: {metrics['peak_i_nmda_nA']:.5f} nA")
        print(f"    • Mg2+ Unblock State B : {metrics['b_mg_max_unblock']:.4f}")
        print(f"    • Gemmule [Ca2+]i Peak : {metrics['peak_cai_uM']:.4f} uM")
        print("=" * 70 + "\n")

        if export_csv:
            df_rows = [{"Metric": k, "Value": round(v, 5)} for k, v in metrics.items()]
            csv_path = self.save_dir / f"{filename_prefix}_dt{metrics['dt_bap_mc_ms']:.1f}.csv"
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)

        if plot_verification:
            plot_path = self.save_dir / f"{filename_prefix}_dt{metrics['dt_bap_mc_ms']:.1f}.png"
            self._plot_bap_nmda_verification(eval_points, metrics, stim_time_mc, stim_time_gc, plot_path)

        return metrics

    def _plot_bap_nmda_verification(self, p, m, t_mc, t_gc, save_path):
        """Renders 5-panel figure showing bAP invasion and NMDA unblock dynamics."""
        t = p["t"]
        t_zoom_min = min(t_mc, t_gc) - 5.0
        t_zoom_max = max(t_mc, t_gc) + 150.0

        fig = plt.figure(figsize=(13, 14))
        gs = fig.add_gridspec(5, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.3)
        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(5)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(5)]

        for ax_t in axes_text:
            ax_t.axis("off")
        for i in range(4):
            axes_trace[i].sharex(axes_trace[4])

        def render_card(ax_card, text, color):
            card = FancyBboxPatch(
                (0.04, 0.2),
                0.92,
                0.6,
                boxstyle="round,pad=0.02",
                transform=ax_card.transAxes,
                facecolor="#FAFAFC",
                edgecolor=color,
                lw=1.3,
            )
            ax_card.add_patch(card)
            ax_card.text(
                0.09,
                0.5,
                text,
                transform=ax_card.transAxes,
                va="center",
                color=color,
                fontweight="bold",
                fontsize=9.0,
                family="monospace",
            )

        axes_trace[0].plot(t, p["v_mc_syn"], color="firebrick", lw=1.5)
        axes_trace[0].axvline(t_mc, color="firebrick", alpha=0.3, ls=":")
        axes_trace[0].plot(p["t_mc"], m["mc_syn_peak_mV"], "ro")
        axes_trace[0].set_ylabel("MC Syn V (mV)", fontweight="bold")
        axes_trace[0].set_title("1. Presynaptic Mitral Cell Dendrite Spike", fontweight="bold", loc="left", fontsize=11)
        render_card(axes_text[0], f"MC Stim: {t_mc:.1f} ms\nPeak: {m['mc_syn_peak_mV']:.1f} mV", "firebrick")

        axes_trace[1].plot(t, p["v_gc_soma"], color="navy", lw=1.5)
        axes_trace[1].axvline(t_gc, color="navy", alpha=0.3, ls=":")
        axes_trace[1].plot(p["t_soma"], m["gc_soma_peak_mV"], "bo")
        axes_trace[1].set_ylabel("GC Soma (mV)", fontweight="bold")
        axes_trace[1].set_title(
            "2. Postsynaptic Granule Cell Somatic Spike (bAP source)", fontweight="bold", loc="left", fontsize=11
        )
        render_card(axes_text[1], f"GC Stim: {t_gc:.1f} ms\nPeak: {m['gc_soma_peak_mV']:.1f} mV", "navy")

        axes_trace[2].plot(t, p["v_gc_gemm"], color="darkorange", lw=1.5)
        axes_trace[2].plot(p["t_gemm"], m["gc_gemm_bap_peak_mV"], "o", color="darkorange")
        axes_trace[2].set_ylabel("GC Gemm (mV)", fontweight="bold")
        axes_trace[2].set_title(
            f"3. bAP Invasion at Gemmule ({self.gc_apic_pos})", fontweight="bold", loc="left", fontsize=11
        )
        render_card(
            axes_text[2], f"Invasion Peak:\n{m['gc_gemm_bap_peak_mV']:.1f} mV\n(Depolarizes NMDA)", "darkorange"
        )

        axes_trace[3].plot(t, p["i_nmda"], color="darkmagenta", lw=1.5)
        axes_trace[3].plot(p["t_nmda"], m["peak_i_nmda_nA"], "mo")
        axes_trace[3].set_ylabel("I_NMDA (nA)", fontweight="bold")
        axes_trace[3].set_title("4. Resulting Total NMDA Synaptic Current (i + ica)", fontweight="bold", loc="left", fontsize=11)

        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-1, 1))
        axes_trace[3].yaxis.set_major_formatter(formatter)
        render_card(
            axes_text[3], f"Peak I: {m['peak_i_nmda_nA']:.5f} nA\nMax B(V): {m['b_mg_max_unblock']:.3f}", "darkmagenta"
        )

        axes_trace[4].plot(t, p["cai_gemm"], color="saddlebrown", lw=1.5)
        axes_trace[4].plot(p["t_cai"], m["peak_cai_uM"], "o", color="saddlebrown")
        axes_trace[4].set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        axes_trace[4].set_xlabel("Time (ms)", fontweight="bold")
        axes_trace[4].set_title("5. Gemmule Calcium Accumulation", fontweight="bold", loc="left", fontsize=11)
        render_card(axes_text[4], f"Peak [Ca2+]i:\n{m['peak_cai_uM']:.4f} uM", "saddlebrown")

        for ax in axes_trace:
            ax.grid(True, alpha=0.3)
        axes_trace[4].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Hebbian bAP NMDA Unblock (Δt = {m['dt_bap_mc_ms']:+.1f} ms)", fontsize=13, fontweight="bold", y=0.96
        )
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()


def execute_AMPA_NMDA_evaluation():
    save_dir = getattr(c, "AMPA_NMDA_TEST_DIR", Path("../../results/tests_results/synapse_tests/mc_gc_ampa_nmda"))
    stim_time = getattr(c, "AMPA_STIM_DEL", 50.0)
    stim_amp = getattr(c, "AMPA_STIM_AMP", 1.2)
    stim_dur = getattr(c, "AMPA_STIM_DUR", 3.0)

    char = MCGCAmpaNmdaCharacterizer(
        save_dir=save_dir,
        neuron_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        ampa_params=c.AMPA_PARAMS,
        nmda_params=c.NMDA_PARAMS,
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        stim_target=getattr(c, "AMPA_STIM_SEC", "soma"),
        mc_params=c.MC_PARAMS,
        gc_params=c.GC_PARAMS,
        mc_vinit=c.MC_TARGET_VREST,
        gc_vinit=c.GC_TARGET_VREST,
        recompile=False,
    )

    # -------------------------------------------------------------
    # Case 1: Coupled Transmission (AMPA + NMDA) at 1.0 mM Mg2+
    # -------------------------------------------------------------
    print("\n>>> RUNNING CASE 1: Coupled AMPA + NMDA Transmission (1.0 mM Mg) <<<")
    m_coupled = char.measure_coupled_transmission(
        mg_conc=1.0,
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        filename_prefix="coupled_ampa_nmda_mg10",
    )

    # -------------------------------------------------------------
    # Case 2: Isolated NMDA (AMPA gmax = 0, Schoppa NBQX/CNQX equivalent)
    # -------------------------------------------------------------
    print("\n>>> RUNNING CASE 2: Isolated NMDA (AMPA gmax = 0, 1.0 mM Mg) <<<")
    m_nmda_only = char.measure_coupled_transmission(
        ampa_gmax=0.0,
        mg_conc=1.0,
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        filename_prefix="isolated_nmda_no_ampa_mg10",
    )

    # -------------------------------------------------------------
    # Case 3: Isolated AMPA (NMDA gmax = 0, Schoppa DL-APV equivalent)
    # -------------------------------------------------------------
    print("\n>>> RUNNING CASE 3: Isolated AMPA (NMDA gmax = 0, 1.0 mM Mg) <<<")
    m_ampa_only = char.measure_coupled_transmission(
        nmda_gmax=0.0,
        mg_conc=1.0,
        stim_time=stim_time,
        stim_amp=stim_amp,
        stim_dur=stim_dur,
        filename_prefix="isolated_ampa_no_nmda_mg10",
    )

    # -------------------------------------------------------------
    # Summary of Synergy & De-blocking
    # -------------------------------------------------------------
    print("\n" + "=" * 66)
    print(" SYNAPSE COUPLING COMPARISON SUMMARY (1.0 mM Mg2+)")
    print("=" * 66)
    print(f"  • Gemmule EPSP (AMPA only)     : {m_ampa_only['gc_gemm_epsp_amp_mV']:.3f} mV")
    print(f"  • Gemmule EPSP (NMDA only)     : {m_nmda_only['gc_gemm_epsp_amp_mV']:.3f} mV")
    print(f"  • Gemmule EPSP (Coupled Both)  : {m_coupled['gc_gemm_epsp_amp_mV']:.3f} mV")
    print(
        f"  • NMDA Peak Current Unblocked  : {m_coupled['i_nmda_peak_nA']:.5f} nA "
        f"(vs {m_nmda_only['i_nmda_peak_nA']:.5f} nA alone)"
    )
    print(
        f"  • Mg Unblock B(V) at Peak EPSP : {m_coupled['b_mg_at_peak_epsp']:.3f} (Coupled) "
        f"vs {m_nmda_only['b_mg_at_peak_epsp']:.3f} (NMDA alone)"
    )
    print(
        f"  • Gemmule [Ca2+]i Peak         : {m_coupled['delta_cai_mM'] * 1e3:.4f} uM (Coupled) "
        f"vs {m_nmda_only['delta_cai_mM'] * 1e3:.4f} uM (NMDA alone)"
    )
    print("=" * 66 + "\n")

    print("\n>>> RUNNING SPIKE TRAIN TRANSMISSION PROTOCOL <<<")
    char.measure_spike_train_transmission(
        stim_times=[50*i for i in range(5)],
        stim_amps=stim_amp,
        stim_dur=stim_dur,
        sim_time=400.0,
        mg_conc=1.0,
        filename_prefix="mc_gc_train_coupled",
    )

    print("\n>>> RUNNING SPATIOTEMPORAL INTEGRATION (NMDA UNBLOCK) <<<")
    for dt in [-5.0, 0.0, 5.0]:
        char.measure_spatiotemporal_integration(
            stim_time_mc1=50.0,
            stim_time_mc2=50.0 + dt,
            gc_apic_pos_nmda=0.2,
            gc_apic_pos_ampa=0.0,
            stim_amp=stim_amp,
            stim_dur=stim_dur,
            filename_prefix=f"spatiotemporal_2mc_dt{dt:+.1f}",
        )

    print("\n>>> RUNNING bAP NMDA UNBLOCK SWEEP <<<")
    for dt in [-5.0, 0.0, 5.0]:
        char.measure_bap_nmda_unblock(
            stim_time_mc=50.0,
            stim_time_gc=50.0 + dt,
            gc_apic_pos=c.GC_DDT_POS,
            mc_dend_pos=c.MC_DDT_POS,
            stim_amp_mc=stim_amp,
            stim_dur=stim_dur,
            filename_prefix=f"bap_unblock_dt{dt:+.1f}",
        )


if __name__ == "__main__":
    execute_AMPA_NMDA_evaluation()