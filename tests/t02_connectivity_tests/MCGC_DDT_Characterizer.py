import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from neuron import h

from tests.t02_connectivity_tests.BaseSynapseCharacterizer import (
    BaseSynapseCharacterizer,
)
from src.model.mod00_cells.MC_branched import Mitral
from src.model.mod00_cells.GC import Granule
from conn00_helpers import balance_and_initialize
import connectivity_test_config as c

logger = logging.getLogger(__name__)


class MCGC_DDTCharacterizer(BaseSynapseCharacterizer):
    """
    Comprehensive Dendrodendritic Transmission (DDT) Characterizer for the complete
    reciprocal triad between a Mitral Cell (MC) lateral dendrite and a Granule Cell (GC) gemmule:
      - Forward Excitation (MC -> GC): Co-localized gradAMPA + gradNMDA_cai on GC gemmule
      - Feedback Inhibition (GC -> MC): gradGABA_Ca_V_kin (or gradGABA_Ca_kin) on MC dendrite
    """

    def __init__(
        self,
        save_dir: Union[str, Path] = c.DDT_TEST_DIR,
        neuron_files_dir: Union[str, Path] = c.NRN_ENVI_PATH,
        envi_name: str = c.NRN_ENVI_NAME,
        mc_dend_pos: float = c.MC_DDT_POS,
        gc_apic_pos: float = c.GC_DDT_POS,
        stim_target: str = c.DDT_STIM_SEC,
        stim_dend_pos: float = 0.0,
        mc_params: Optional[Dict[str, Any]] = c.MC_PARAMS,
        gc_params: Optional[Dict[str, Any]] = c.GC_PARAMS,
        ampa_params: Optional[Dict[str, Any]] = c.AMPA_PARAMS,
        nmda_params: Optional[Dict[str, Any]] = c.NMDA_PARAMS,
        gabaa_params: Optional[Dict[str, Any]] = c.GABA_PARAMS,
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

        # Spatial attachment positions
        self.mc_dend_pos = float(mc_dend_pos)
        self.gc_apic_pos = float(gc_apic_pos)
        self.stim_target = stim_target.lower()
        self.stim_dend_pos = float(stim_dend_pos)

        # Cell biophysical parameters
        self.mc_params = mc_params or {}
        self.gc_params = gc_params or {}
        self.mc_vinit = float(mc_vinit)
        self.gc_vinit = float(gc_vinit)

        # Copy synaptic parameter dicts from config so per-run overrides do not mutate c.*
        self.ampa_params = dict(ampa_params) if ampa_params is not None else {}
        self.nmda_params = dict(nmda_params) if nmda_params is not None else {}
        self.gabaa_params = dict(gabaa_params) if gabaa_params is not None else {}

        # Morphology & Segment references
        self.cell_a = None         # Mitral Cell
        self.cell_b = None         # Granule Cell
        self.gemm_body = None      # Dynamic GC gemmule head
        self.mc_syn_seg = None     # MC lateral dendrite segment forming the triad
        self.mc_stim_seg = None    # MC stimulation segment (soma or dendrite)

    # -------------------------------------------------------------------------
    # Network Assembly & Initialization
    # -------------------------------------------------------------------------
    def _build_cells(self):
        """Instantiates MC and GC, allocating a dynamic gemmule on the GC apical tree."""
        self.cell_a = Mitral(gid=0, **self.mc_params)
        self.cell_b = Granule(gid=1, **self.gc_params)

        # Resolve MC lateral dendrite synaptic contact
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

        # Dynamically attach gemmule to GC apical dendrite (must precede leak balancing)
        self.gemm_body = self.cell_b.add_gemmule(location=self.gc_apic_pos)

    def _build_synapses(self):
        """
        Builds the complete reciprocal dendrodendritic triad:
          1. Forward AMPA: MC dendrite -> GC gemmule
          2. Forward NMDA (Ca-permeable): MC dendrite -> GC gemmule
          3. Feedback GABA_A (Dual V & Ca gated): GC gemmule -> MC dendrite
        """
        self.synapses.clear()
        gc_gemm = self.gemm_body(0.5)

        # ---------------------------------------------------------------------
        # 1. Forward AMPA Synapse
        # ---------------------------------------------------------------------
        s_ampa = h.gradAMPA(gc_gemm)
        h.setpointer(self.mc_syn_seg._ref_v, "vpre", s_ampa)
        for param, val in self.ampa_params.items():
            if hasattr(s_ampa, param):
                setattr(s_ampa, param, val)
        self.synapses["AMPA"] = s_ampa

        # ---------------------------------------------------------------------
        # 2. Forward NMDA Synapse
        # ---------------------------------------------------------------------
        if hasattr(h, "gradNMDA_cai_twostate"):
            s_nmda = h.gradNMDA_cai_twostate(gc_gemm)
            s_nmda.ca_ratio = self.nmda_params.get("ca_ratio", 0.1)
        elif hasattr(h, "gradNMDA_cai"):
            s_nmda = h.gradNMDA_cai(gc_gemm)
            s_nmda.ca_ratio = self.nmda_params.get("ca_ratio", 0.1)
        else:
            s_nmda = h.gradNMDA(gc_gemm)

        h.setpointer(self.mc_syn_seg._ref_v, "vpre", s_nmda)
        for param, val in self.nmda_params.items():
            if param not in ("ca_ratio", "mg") and hasattr(s_nmda, param):
                setattr(s_nmda, param, val)

        # External Magnesium concentration handling
        mg_conc = self.nmda_params.get("mg", 1.0)
        if hasattr(s_nmda, "mg"):
            s_nmda.mg = mg_conc
        if hasattr(h, "mg_gradNMDA_cai_twostate"):
            h.mg_gradNMDA_cai_twostate = mg_conc
        if hasattr(h, "mg_gradNMDA_cai"):
            h.mg_gradNMDA_cai = mg_conc
        if hasattr(h, "mg_gradNMDA"):
            h.mg_gradNMDA = mg_conc
        self.synapses["NMDA"] = s_nmda

        # ---------------------------------------------------------------------
        # 3. Feedback GABA_A Synapse
        # ---------------------------------------------------------------------
        if hasattr(h, "gradGABA_Ca_V_kin"):
            s_gaba = h.gradGABA_Ca_V_kin(self.mc_syn_seg)
        else:
            s_gaba = h.gradGABA_Ca_kin(self.mc_syn_seg)

        # Presynaptic voltage drive from GC gemmule
        h.setpointer(gc_gemm._ref_v, "vpre", s_gaba)

        # Presynaptic calcium drive from GC gemmule internal calcium pool
        if hasattr(gc_gemm, "_ref_cai"):
            h.setpointer(gc_gemm._ref_cai, "capre", s_gaba)

        for param, val in self.gabaa_params.items():
            if hasattr(s_gaba, param):
                setattr(s_gaba, param, val)
        self.synapses["GABA"] = s_gaba

    def _setup_recordings(self):
        """
        Prepares comprehensive recordings for all triad components:
          - MC potentials (soma, lateral dendrite at contact)
          - GC potentials (gemmule head, soma)
          - Synaptic currents (I_AMPA, I_NMDA, I_GABA)
          - Intracellular Calcium in the gemmule head (cai)
          - Channel states (NMDA Mg-block B, GABA receptor state R, release factor P)
        """
        gc_gemm = self.gemm_body(0.5)

        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            # Voltages
            "v_mc_soma": h.Vector().record(self.cell_a.soma(0.5)._ref_v),
            "v_mc_syn": h.Vector().record(self.mc_syn_seg._ref_v),
            "v_gc_gemm": h.Vector().record(gc_gemm._ref_v),
            "v_gc_soma": h.Vector().record(self.cell_b.soma(0.5)._ref_v),
            # Synaptic Currents
            "i_ampa": h.Vector().record(self.synapses["AMPA"]._ref_i),
            "i_nmda": h.Vector().record(self.synapses["NMDA"]._ref_i),
            "i_gaba": h.Vector().record(self.synapses["GABA"]._ref_i),
        }

        # Intracellular Calcium
        if hasattr(gc_gemm, "_ref_cai"):
            self.recordings["cai_gemm"] = h.Vector().record(gc_gemm._ref_cai)

        # Gating & Unblocking States
        if hasattr(self.synapses["NMDA"], "_ref_B"):
            self.recordings["b_nmda"] = h.Vector().record(self.synapses["NMDA"]._ref_B)
        if hasattr(self.synapses["GABA"], "_ref_R"):
            self.recordings["r_gaba"] = h.Vector().record(self.synapses["GABA"]._ref_R)
        if hasattr(self.synapses["GABA"], "_ref_P_release"):
            self.recordings["p_release_gaba"] = h.Vector().record(
                self.synapses["GABA"]._ref_P_release
            )

    def _init_simulation(self):
        """Balances leak currents and initializes MC and GC at their respective V_init."""
        balance_and_initialize({
            self.cell_a: self.mc_vinit,
            self.cell_b: self.gc_vinit,
        })

    # -------------------------------------------------------------------------
    # Unitary Triad Transmission Protocol
    # -------------------------------------------------------------------------
    def measure_unitary_transmission(
        self,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        ampa_gmax: Optional[float] = None,
        nmda_gmax: Optional[float] = None,
        gaba_gmax: Optional[float] = None,
        mg_conc: Optional[float] = None,
        stim_time: float = c.DDT_STIM_DEL,
        stim_amp: float = c.DDT_STIM_AMP,
        stim_dur: float = c.DDT_STIM_DUR,
        sim_time: float = 320.0,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_ddt_unitary",
    ) -> Dict[str, Any]:
        """
        Executes unitary closed-loop transmission through the entire dendrodendritic triad:
          1. MC soma receives IClamp -> action potential propagates down lateral dendrite.
          2. Presynaptic depolarization drives AMPA & NMDA receptors on GC gemmule head.
          3. NMDA conducts Ca2+ into gemmule, driving [Ca2+]i elevation.
          4. Gemmule depolarization + [Ca2+]i trigger reciprocal GABA_A release back onto MC.
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)
        if ampa_gmax is not None:
            self.ampa_params["gmax"] = ampa_gmax
        if nmda_gmax is not None:
            self.nmda_params["gmax"] = nmda_gmax
        if gaba_gmax is not None:
            self.gabaa_params["gmax"] = gaba_gmax
        if mg_conc is not None:
            self.nmda_params["mg"] = mg_conc

        # Build network and instrumentation
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # Stimulate MC
        self.stimuli.clear()
        clamp = h.IClamp(self.mc_stim_seg)
        clamp.delay = stim_time
        clamp.dur = stim_dur
        clamp.amp = stim_amp
        self.stimuli.append(clamp)

        # Balance leak currents & initialize simulation
        self._init_simulation()
        h.continuerun(sim_time)

        # -------------------------------------------------------------
        # Data Extraction & Metric Processing
        # -------------------------------------------------------------
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_soma = np.array(self.recordings["v_mc_soma"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa = np.array(self.recordings["i_ampa"])
        i_nmda = np.array(self.recordings["i_nmda"])
        i_gaba = np.array(self.recordings["i_gaba"])

        b_nmda = (
            np.array(self.recordings["b_nmda"])
            if "b_nmda" in self.recordings
            else np.zeros_like(t)
        )
        cai_gemm = (
            np.array(self.recordings["cai_gemm"])
            if "cai_gemm" in self.recordings
            else np.zeros_like(t)
        )

        base_idx = max(0, min(int((stim_time - 1.0) / dt), len(t) - 1))
        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        # 1. MC Soma
        v_mc_soma_base = float(v_mc_soma[base_idx])
        idx_mc_soma_pk = stim_indices[np.argmax(v_mc_soma[stim_mask])]
        v_mc_soma_peak = float(v_mc_soma[idx_mc_soma_pk])
        t_mc_soma_pk = float(t[idx_mc_soma_pk])
        mc_soma_ap_amp = v_mc_soma_peak - v_mc_soma_base

        # 2. MC Lateral Dendrite Synapse Site
        v_mc_syn_base = float(v_mc_syn[base_idx])
        idx_mc_syn_pk = stim_indices[np.argmax(v_mc_syn[stim_mask])]
        v_mc_syn_peak = float(v_mc_syn[idx_mc_syn_pk])
        t_mc_syn_pk = float(t[idx_mc_syn_pk])
        mc_syn_ap_amp = v_mc_syn_peak - v_mc_syn_base

        # Measure feedback IPSP trough on MC lateral dendrite (post-AP repolarization)
        post_ap_mask = t >= (t_mc_syn_pk + 5.0)
        post_ap_indices = np.where(post_ap_mask)[0]
        if len(post_ap_indices) > 0:
            idx_mc_syn_ipsp = post_ap_indices[np.argmin(v_mc_syn[post_ap_mask])]
            v_mc_syn_ipsp_trough = float(v_mc_syn[idx_mc_syn_ipsp])
            t_mc_syn_ipsp = float(t[idx_mc_syn_ipsp])
            mc_syn_ipsp_amp = v_mc_syn_base - v_mc_syn_ipsp_trough
        else:
            v_mc_syn_ipsp_trough, t_mc_syn_ipsp, mc_syn_ipsp_amp = (
                v_mc_syn_base,
                np.nan,
                0.0,
            )

        # 3. Inward Synaptic Currents (AMPA & NMDA)
        i_ampa_inward = -i_ampa
        i_nmda_inward = -i_nmda

        i_ampa_peak_nA = float(np.max(i_ampa_inward[stim_mask]))
        idx_ampa_pk = stim_indices[np.argmax(i_ampa_inward[stim_mask])]
        t_ampa_peak = float(t[idx_ampa_pk]) if i_ampa_peak_nA > 1e-5 else np.nan
        q_ampa_pC = float(np.sum(np.maximum(0.0, i_ampa_inward[stim_mask])) * dt)

        i_nmda_peak_nA = float(np.max(i_nmda_inward[stim_mask]))
        idx_nmda_pk = stim_indices[np.argmax(i_nmda_inward[stim_mask])]
        t_nmda_peak = float(t[idx_nmda_pk]) if i_nmda_peak_nA > 1e-5 else np.nan
        q_nmda_pC = float(np.sum(np.maximum(0.0, i_nmda_inward[stim_mask])) * dt)

        # 4. NMDA Gating Magnesium Block B(V)
        b_nmda_peak = float(np.max(b_nmda[stim_mask]))
        idx_b_pk = stim_indices[np.argmax(b_nmda[stim_mask])]
        t_b_peak = float(t[idx_b_pk])
        b_nmda_base = float(b_nmda[base_idx])

        # 5. Outward GABA_A Feedback Current (NEURON outward is positive)
        i_gaba_outward = i_gaba
        i_gaba_peak_nA = float(np.max(i_gaba_outward[stim_mask]))
        idx_gaba_pk = stim_indices[np.argmax(i_gaba_outward[stim_mask])]
        t_gaba_peak = float(t[idx_gaba_pk]) if i_gaba_peak_nA > 1e-5 else np.nan
        q_gaba_pC = float(np.sum(np.maximum(0.0, i_gaba_outward[stim_mask])) * dt)

        # 6. Gemmule [Ca2+]i Dynamics
        cai_base_uM = float(cai_gemm[base_idx]) * 1e3
        idx_cai_pk = stim_indices[np.argmax(cai_gemm[stim_mask])]
        cai_peak_uM = float(cai_gemm[idx_cai_pk]) * 1e3
        t_cai_peak = float(t[idx_cai_pk])
        delta_cai_uM = cai_peak_uM - cai_base_uM

        # 7. Postsynaptic Potentials (GC Gemmule & Soma)
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        idx_gc_gemm_pk = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        v_gc_gemm_peak = float(v_gc_gemm[idx_gc_gemm_pk])
        t_gc_gemm_pk = float(t[idx_gc_gemm_pk])
        gc_gemm_epsp_amp = v_gc_gemm_peak - v_gc_gemm_base

        v_gc_soma_base = float(v_gc_soma[base_idx])
        idx_gc_soma_pk = stim_indices[np.argmax(v_gc_soma[stim_mask])]
        v_gc_soma_peak = float(v_gc_soma[idx_gc_soma_pk])
        t_gc_soma_pk = float(t[idx_gc_soma_pk])
        gc_soma_epsp_amp = v_gc_soma_peak - v_gc_soma_base

        transfer_ratio = (
            gc_soma_epsp_amp / gc_gemm_epsp_amp if gc_gemm_epsp_amp > 1e-4 else 0.0
        )

        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "ampa_gmax_uS": float(self.ampa_params["gmax"]),
            "nmda_gmax_uS": float(self.nmda_params["gmax"]),
            "gaba_gmax_uS": float(self.gabaa_params["gmax"]),
            "mg_conc_mM": float(self.nmda_params["mg"]),
            "mc_soma_ap_amp_mV": float(mc_soma_ap_amp),
            "mc_syn_ap_amp_mV": float(mc_syn_ap_amp),
            "mc_syn_ipsp_amp_mV": float(mc_syn_ipsp_amp),
            "i_ampa_peak_nA": float(i_ampa_peak_nA),
            "q_ampa_pC": float(q_ampa_pC),
            "i_nmda_peak_nA": float(i_nmda_peak_nA),
            "q_nmda_pC": float(q_nmda_pC),
            "b_nmda_peak": float(b_nmda_peak),
            "i_gaba_peak_nA": float(i_gaba_peak_nA),
            "q_gaba_pC": float(q_gaba_pC),
            "delta_cai_uM": float(delta_cai_uM),
            "gc_gemm_epsp_amp_mV": float(gc_gemm_epsp_amp),
            "gc_soma_epsp_amp_mV": float(gc_soma_epsp_amp),
            "transfer_ratio": float(transfer_ratio),
            "dt_mc_to_gemm_ms": float(t_gc_gemm_pk - t_mc_syn_pk),
            "dt_gemm_to_gaba_ms": float(t_gaba_peak - t_gc_gemm_pk),
        }

        eval_points = {
            "t": t,
            "stim_time": stim_time,
            "v_mc_soma": v_mc_soma,
            "v_mc_soma_base": v_mc_soma_base,
            "v_mc_soma_peak": v_mc_soma_peak,
            "t_mc_soma_pk": t_mc_soma_pk,
            "v_mc_syn": v_mc_syn,
            "v_mc_syn_base": v_mc_syn_base,
            "v_mc_syn_peak": v_mc_syn_peak,
            "t_mc_syn_pk": t_mc_syn_pk,
            "v_mc_syn_ipsp_trough": v_mc_syn_ipsp_trough,
            "t_mc_syn_ipsp": t_mc_syn_ipsp,
            "i_ampa_inward": i_ampa_inward,
            "i_ampa_peak_nA": i_ampa_peak_nA,
            "t_ampa_peak": t_ampa_peak,
            "i_nmda_inward": i_nmda_inward,
            "i_nmda_peak_nA": i_nmda_peak_nA,
            "t_nmda_peak": t_nmda_peak,
            "b_nmda": b_nmda,
            "b_nmda_base": b_nmda_base,
            "b_nmda_peak": b_nmda_peak,
            "t_b_peak": t_b_peak,
            "i_gaba_outward": i_gaba_outward,
            "i_gaba_peak_nA": i_gaba_peak_nA,
            "t_gaba_peak": t_gaba_peak,
            "cai_uM": cai_gemm * 1e3,
            "cai_base_uM": cai_base_uM,
            "cai_peak_uM": cai_peak_uM,
            "t_cai_peak": t_cai_peak,
            "v_gc_gemm": v_gc_gemm,
            "v_gc_gemm_base": v_gc_gemm_base,
            "v_gc_gemm_peak": v_gc_gemm_peak,
            "t_gc_gemm_pk": t_gc_gemm_pk,
            "v_gc_soma": v_gc_soma,
            "v_gc_soma_base": v_gc_soma_base,
            "v_gc_soma_peak": v_gc_soma_peak,
            "t_gc_soma_pk": t_gc_soma_pk,
        }

        # Terminal Printout
        print("\n" + "=" * 75)
        print(
            f" FULL DDT UNITARY TRIAD [MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 75)
        print("  [Excitation: MC -> GC]")
        print(f"    • MC Soma AP Amplitude         : {metrics['mc_soma_ap_amp_mV']:.2f} mV")
        print(f"    • MC Synapse AP Amplitude      : {metrics['mc_syn_ap_amp_mV']:.2f} mV")
        print(
            f"    • Peak I_AMPA                  : {metrics['i_ampa_peak_nA']:.4f} nA (Q: {metrics['q_ampa_pC']:.4f} pC)"
        )
        print(
            f"    • Peak I_NMDA                  : {metrics['i_nmda_peak_nA']:.5f} nA (Q: {metrics['q_nmda_pC']:.4f} pC)"
        )
        print(
            f"    • NMDA Mg Unblock B(V) Peak    : {metrics['b_nmda_peak']:.4f} (at [Mg2+] = {metrics['mg_conc_mM']:.2f} mM)"
        )
        print(f"    • Gemmule EPSP Amplitude       : {metrics['gc_gemm_epsp_amp_mV']:.3f} mV")
        print(f"    • Gemmule Δ[Ca2+]i             : {metrics['delta_cai_uM']:.4f} uM")
        print("  [Feedback Inhibition: GC -> MC]")
        print(
            f"    • Peak Feedback I_GABA         : {metrics['i_gaba_peak_nA']:.5f} nA (Q: {metrics['q_gaba_pC']:.4f} pC)"
        )
        print(f"    • MC Lateral Dendrite IPSP     : {metrics['mc_syn_ipsp_amp_mV']:.3f} mV")
        print("  [Spatiotemporal Transmission Delays]")
        print(f"    • Delay MC Spike -> GC Gemmule : {metrics['dt_mc_to_gemm_ms']:.2f} ms")
        print(f"    • Delay Gemmule -> GABA Peak   : {metrics['dt_gemm_to_gaba_ms']:.2f} ms")
        print("=" * 75 + "\n")

        # CSV Export
        if export_csv:
            df_rows = [
                {"Metric": k, "Value": round(v, 6) if isinstance(v, float) else v}
                for k, v in metrics.items()
            ]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}_mg{metrics['mg_conc_mM']:.1f}.csv"
            )
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGC_DDTCharacterizer] Triad metrics exported to: {csv_path}")

        # Verification Plot
        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}_mg{metrics['mg_conc_mM']:.1f}.png"
            )
            self._plot_unitary_ddt_verification(eval_points, metrics, plot_path)

        return metrics

    # -------------------------------------------------------------------------
    # Verification Plotter (9 Subplots)
    # -------------------------------------------------------------------------
    def _plot_unitary_ddt_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """
        Renders a 9-panel comprehensive DDT triad diagnostic figure:
          1. MC somata potential
          2. MC syn site potential
          3. AMPA current
          4. NMDA current
          5. Magnesium gating value of the NMDA (B(V))
          6. GABA_A current
          7. GC gemmule Ca concentration
          8. GC gemmule potential
          9. GC soma potential

        Traces on the left (ratio 3.5), formatted measurement cards on the right (ratio 1.3).
        """
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 2.0
        t_zoom_max = min(float(np.max(t)), t_stim + 250.0)

        fig = plt.figure(figsize=(14, 24.0))
        gs = fig.add_gridspec(9, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.36)

        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(9)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(9)]

        for ax_t in axes_text:
            ax_t.axis("off")

        for i in range(8):
            axes_trace[i].sharex(axes_trace[8])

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
            line_height = min(0.20, 0.82 / max(n_lines, 1))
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

        mask_q = (t >= t_stim) & (t <= t_zoom_max)

        # -------------------------------------------------------------
        # 1. MC Somata Potential
        # -------------------------------------------------------------
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_soma"], color="firebrick", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mc_soma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mc_soma_pk"], p["v_mc_soma_peak"], "ro", ms=5, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_mc_soma_pk"], p["v_mc_soma_peak"]),
            xytext=(p["t_mc_soma_pk"], p["v_mc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="firebrick", lw=1.6),
        )
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title(
            "1. Mitral cell somata potential",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Base: {p['v_mc_soma_base']:.1f} mV", "gray", False),
                (f"Peak: {p['v_mc_soma_peak']:.1f} mV", "red", True),
                (f"mc_soma_ap_amp:\n  {m['mc_soma_ap_amp_mV']:.1f} mV", "firebrick", True),
            ],
            edge_color="firebrick",
        )

        # -------------------------------------------------------------
        # 2. MC Syn Site Potential
        # -------------------------------------------------------------
        ax = axes_trace[1]
        ax.plot(t, p["v_mc_syn"], color="crimson", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_syn_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mc_syn_pk"], p["v_mc_syn_peak"], "ro", ms=5, zorder=5)
        if not np.isnan(p["t_mc_syn_ipsp"]):
            ax.plot(p["t_mc_syn_ipsp"], p["v_mc_syn_ipsp_trough"], "co", ms=5, zorder=5)

        ax.set_ylabel("MC Syn (mV)", fontweight="bold")
        ax.set_title(
            f"2. Mitral cell synapse site potential (dend {self.mc_dend_pos:.1f})",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[1],
            [
                (f"AP Amp:\n  {m['mc_syn_ap_amp_mV']:.1f} mV", "crimson", True),
                (f"IPSP Trough:\n  {p['v_mc_syn_ipsp_trough']:.2f} mV", "teal", False),
                (f"Feedback IPSP:\n  {m['mc_syn_ipsp_amp_mV']:.3f} mV", "teal", True),
            ],
            edge_color="crimson",
        )

        # -------------------------------------------------------------
        # 3. AMPA Synaptic Current
        # -------------------------------------------------------------
        ax = axes_trace[2]
        ax.plot(t, p["i_ampa_inward"], color="#1f77b4", lw=1.6, label="Inward I_AMPA")
        ax.fill_between(
            t[mask_q],
            0,
            p["i_ampa_inward"][mask_q],
            color="#1f77b4",
            alpha=0.2,
            label=f"Q = {m['q_ampa_pC']:.4f} pC",
        )
        if not np.isnan(p["t_ampa_peak"]) and p["i_ampa_peak_nA"] > 1e-5:
            ax.plot(p["t_ampa_peak"], p["i_ampa_peak_nA"], "o", color="#1f77b4", ms=5, zorder=5)

        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title(
            "3. AMPA synaptic current",
            fontsize=10.5,
            loc="left",
            x=0.08,
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_ampa = ScalarFormatter(useMathText=True)
        formatter_ampa.set_scientific(True)
        formatter_ampa.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_ampa)

        render_colored_card(
            axes_text[2],
            [
                (f"gmax: {m['ampa_gmax_uS']:.4f} uS", "#1f77b4", True),
                (f"Peak I:\n  {m['i_ampa_peak_nA']:.4f} nA", "#1f77b4", True),
                (f"Charge Q:\n  {m['q_ampa_pC']:.4f} pC", "#1f77b4", False),
            ],
            edge_color="#1f77b4",
        )

        # -------------------------------------------------------------
        # 4. NMDA Synaptic Current
        # -------------------------------------------------------------
        ax = axes_trace[3]
        ax.plot(t, p["i_nmda_inward"], color="darkmagenta", lw=1.6, label="Inward I_NMDA")
        ax.fill_between(
            t[mask_q],
            0,
            p["i_nmda_inward"][mask_q],
            color="mediumpurple",
            alpha=0.2,
            label=f"Q = {m['q_nmda_pC']:.4f} pC",
        )
        if not np.isnan(p["t_nmda_peak"]) and p["i_nmda_peak_nA"] > 1e-5:
            ax.plot(p["t_nmda_peak"], p["i_nmda_peak_nA"], "mo", ms=5, zorder=5)

        ax.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax.set_title(
            "4. NMDA synaptic current",
            fontsize=10.5,
            loc="left",
            x=0.08,
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_nmda = ScalarFormatter(useMathText=True)
        formatter_nmda.set_scientific(True)
        formatter_nmda.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_nmda)

        render_colored_card(
            axes_text[3],
            [
                (f"gmax: {m['nmda_gmax_uS']:.4f} uS", "darkmagenta", True),
                (f"Peak I:\n  {m['i_nmda_peak_nA']:.5f} nA", "darkmagenta", True),
                (f"Charge Q:\n  {m['q_nmda_pC']:.4f} pC", "mediumpurple", False),
            ],
            edge_color="darkmagenta",
        )

        # -------------------------------------------------------------
        # 5. Magnesium Gating Value B(V) of NMDA
        # -------------------------------------------------------------
        ax = axes_trace[4]
        ax.plot(t, p["b_nmda"], color="#2ca02c", lw=1.6, label="NMDA B(V)")
        ax.axhline(p["b_nmda_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_b_peak"], p["b_nmda_peak"], "go", ms=5, zorder=5)

        ax.set_ylabel("Mg Block B", fontweight="bold")
        ax.set_title(
            f"5. Magnesium gating value of the NMDA ([Mg2+] = {m['mg_conc_mM']:.1f} mM)",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"[Mg2+]o:\n  {m['mg_conc_mM']:.2f} mM", "#2ca02c", False),
                (f"Base B(V):\n  {p['b_nmda_base']:.4f}", "gray", False),
                (f"Peak Unblock:\n  {m['b_nmda_peak']:.4f}", "#2ca02c", True),
            ],
            edge_color="#2ca02c",
        )

        # -------------------------------------------------------------
        # 6. GABA_A Current (Outward)
        # -------------------------------------------------------------
        ax = axes_trace[5]
        ax.plot(t, p["i_gaba_outward"], color="teal", lw=1.6, label="Outward I_GABA")
        ax.fill_between(
            t[mask_q],
            0,
            p["i_gaba_outward"][mask_q],
            color="powderblue",
            alpha=0.3,
            label=f"Q = {m['q_gaba_pC']:.4f} pC",
        )
        if not np.isnan(p["t_gaba_peak"]) and p["i_gaba_peak_nA"] > 1e-5:
            ax.plot(p["t_gaba_peak"], p["i_gaba_peak_nA"], "co", ms=5, zorder=5)

        ax.set_ylabel("I_GABA (nA)", fontweight="bold")
        ax.set_title(
            "6. GABAA synaptic current",
            fontsize=10.5,
            loc="left",
            x=0.08,
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_gaba = ScalarFormatter(useMathText=True)
        formatter_gaba.set_scientific(True)
        formatter_gaba.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_gaba)

        render_colored_card(
            axes_text[5],
            [
                (f"gmax: {m['gaba_gmax_uS']:.4f} uS", "teal", True),
                (f"Peak I:\n  {m['i_gaba_peak_nA']:.5f} nA", "teal", True),
                (f"Charge Q:\n  {m['q_gaba_pC']:.4f} pC", "powderblue", False),
            ],
            edge_color="teal",
        )

        # -------------------------------------------------------------
        # 7. GC Gemmule Ca Concentration
        # -------------------------------------------------------------
        ax = axes_trace[6]
        ax.plot(t, p["cai_uM"], color="darkorange", lw=1.6, label="Gemmule [Ca2+]i")
        ax.axhline(p["cai_base_uM"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_cai_peak"], p["cai_peak_uM"], "o", color="darkorange", ms=5, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_cai_peak"], p["cai_peak_uM"]),
            xytext=(p["t_cai_peak"], p["cai_base_uM"]),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.6),
        )

        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title(
            "7. GC gemmule Ca concentration",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[6],
            [
                (f"Base [Ca]:\n  {p['cai_base_uM']:.4f} uM", "gray", False),
                (f"Peak [Ca]:\n  {p['cai_peak_uM']:.4f} uM", "darkorange", False),
                (f"delta_cai:\n  {m['delta_cai_uM']:.4f} uM", "darkorange", True),
            ],
            edge_color="darkorange",
        )

        # -------------------------------------------------------------
        # 8. GC Gemmule Potential
        # -------------------------------------------------------------
        ax = axes_trace[7]
        ax.plot(
            t,
            p["v_gc_gemm"],
            color="#e6550d",
            lw=1.6,
            label=f"GC Gemmule({self.gc_apic_pos:.1f})",
        )
        ax.axhline(p["v_gc_gemm_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gc_gemm_pk"], p["v_gc_gemm_peak"], "o", color="#e6550d", ms=5, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_gc_gemm_pk"], p["v_gc_gemm_peak"]),
            xytext=(p["t_gc_gemm_pk"], p["v_gc_gemm_base"]),
            arrowprops=dict(arrowstyle="<->", color="#e6550d", lw=1.6),
        )

        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title(
            f"8. GC gemmule potential (apic {self.gc_apic_pos:.1f})",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[7],
            [
                (f"Base: {p['v_gc_gemm_base']:.1f} mV", "gray", False),
                (f"Peak: {p['v_gc_gemm_peak']:.1f} mV", "#e6550d", False),
                (f"gc_gemm_epsp:\n  {m['gc_gemm_epsp_amp_mV']:.3f} mV", "#e6550d", True),
            ],
            edge_color="#e6550d",
        )

        # -------------------------------------------------------------
        # 9. GC Soma Potential & Forward Delay
        # -------------------------------------------------------------
        ax = axes_trace[8]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.6, label="GC Soma V")
        ax.axhline(p["v_gc_soma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gc_soma_pk"], p["v_gc_soma_peak"], "o", color="navy", ms=5, zorder=5)
        ax.annotate(
            "",
            xy=(p["t_gc_soma_pk"], p["v_gc_soma_peak"]),
            xytext=(p["t_gc_soma_pk"], p["v_gc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="navy", lw=1.6),
        )

        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("9. GC soma potential", fontsize=10.5, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[8],
            [
                (f"gc_soma_epsp:\n  {m['gc_soma_epsp_amp_mV']:.4f} mV", "navy", True),
                (f"transfer_ratio:\n  {m['transfer_ratio']:.4f}", "navy", False),
                (f"dt_mc_to_gemm:\n  {m['dt_mc_to_gemm_ms']:.2f} ms", "purple", True),
            ],
            edge_color="navy",
        )

        axes_trace[8].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Full Dendrodendritic Triad Unitary Transmission (DDT)\n"
            f"MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f}) | [Mg2+] = {m['mg_conc_mM']:.1f} mM",
            fontsize=13,
            fontweight="bold",
            y=0.996,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGC_DDTCharacterizer] DDT Unitary verification plot saved to: {save_path}")

# -------------------------------------------------------------------------
    # Multi-Pulse Spike Train Triad Transmission Protocol
    # -------------------------------------------------------------------------
    def measure_spike_train_transmission(
        self,
        stim_times: Optional[Sequence[float]] = None,
        stim_amps: Union[float, Sequence[float]] = c.DDT_STIM_AMP,
        stim_dur: float = c.DDT_STIM_DUR,
        sim_time: float = 320.0,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        ampa_gmax: Optional[float] = None,
        nmda_gmax: Optional[float] = None,
        gaba_gmax: Optional[float] = None,
        mg_conc: Optional[float] = None,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "mc_gc_ddt_train",
    ) -> Dict[str, Any]:
        """
        Evaluates closed-loop dendrodendritic triad (AMPA + NMDA + GABA_A) dynamics
        across a train of presynaptic MC action potentials (default: 5 spikes at 40 Hz).
        """
        if stim_times is None:
            stim_times = [50.0, 75.0, 100.0, 125.0, 150.0]
        stim_times_list = [float(ts) for ts in stim_times]
        n_spikes = len(stim_times_list)

        if isinstance(stim_amps, (int, float)):
            amps = [float(stim_amps)] * n_spikes
        else:
            if len(stim_amps) != n_spikes:
                raise ValueError("stim_amps sequence length must match stim_times length.")
            amps = [float(a) for a in stim_amps]

        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)
        if ampa_gmax is not None:
            self.ampa_params["gmax"] = ampa_gmax
        if nmda_gmax is not None:
            self.nmda_params["gmax"] = nmda_gmax
        if gaba_gmax is not None:
            self.gabaa_params["gmax"] = gaba_gmax
        if mg_conc is not None:
            self.nmda_params["mg"] = mg_conc

        # 1. Build network & instrumentation
        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # 2. Attach multi-pulse current clamp to MC
        self.stimuli.clear()
        for t_onset, amp in zip(stim_times_list, amps):
            clamp = h.IClamp(self.mc_stim_seg)
            clamp.delay = t_onset
            clamp.dur = stim_dur
            clamp.amp = amp
            self.stimuli.append(clamp)

        # 3. Balance leak currents & execute
        self._init_simulation()
        h.continuerun(sim_time)

        # 4. Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_mc_soma = np.array(self.recordings["v_mc_soma"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa_inward = -np.array(self.recordings["i_ampa"])
        i_nmda_inward = -np.array(self.recordings["i_nmda"])
        i_gaba_outward = np.array(self.recordings["i_gaba"])

        b_nmda = (
            np.array(self.recordings["b_nmda"])
            if "b_nmda" in self.recordings
            else np.zeros_like(t)
        )
        cai_gemm = (
            np.array(self.recordings["cai_gemm"])
            if "cai_gemm" in self.recordings
            else np.zeros_like(t)
        )

        first_stim = stim_times_list[0]
        base_idx = max(0, min(int((first_stim - 1.0) / dt), len(t) - 1))
        v_mc_soma_base = float(v_mc_soma[base_idx])
        v_mc_syn_base = float(v_mc_syn[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        v_gc_soma_base = float(v_gc_soma[base_idx])
        cai_base_mM = float(cai_gemm[base_idx])

        # 5. Pulse-by-pulse windowing
        mc_soma_peaks_mV, t_mc_soma_peaks = [], []
        mc_syn_peaks_mV, t_mc_syn_peaks = [], []
        ampa_peaks_nA, t_ampa_peaks = [], []
        nmda_peaks_nA, t_nmda_peaks = [], []
        b_nmda_peaks, t_b_peaks = [], []
        gaba_peaks_nA, t_gaba_peaks = [], []
        gc_gemm_peaks_mV, t_gc_gemm_peaks = [], []
        gc_soma_peaks_mV, t_gc_soma_peaks = [], []

        for idx, t_s in enumerate(stim_times_list):
            t_e = stim_times_list[idx + 1] if idx + 1 < n_spikes else min(float(np.max(t)), t_s + 40.0)
            w_mask = (t >= t_s) & (t < t_e)
            w_indices = np.where(w_mask)[0]
            if len(w_indices) == 0:
                continue

            i_pk = w_indices[np.argmax(v_mc_soma[w_mask])]
            mc_soma_peaks_mV.append(float(v_mc_soma[i_pk]))
            t_mc_soma_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(v_mc_syn[w_mask])]
            mc_syn_peaks_mV.append(float(v_mc_syn[i_pk]))
            t_mc_syn_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(i_ampa_inward[w_mask])]
            ampa_peaks_nA.append(float(i_ampa_inward[i_pk]))
            t_ampa_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(i_nmda_inward[w_mask])]
            nmda_peaks_nA.append(float(i_nmda_inward[i_pk]))
            t_nmda_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(b_nmda[w_mask])]
            b_nmda_peaks.append(float(b_nmda[i_pk]))
            t_b_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(i_gaba_outward[w_mask])]
            gaba_peaks_nA.append(float(i_gaba_outward[i_pk]))
            t_gaba_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(v_gc_gemm[w_mask])]
            gc_gemm_peaks_mV.append(float(v_gc_gemm[i_pk]))
            t_gc_gemm_peaks.append(float(t[i_pk]))

            i_pk = w_indices[np.argmax(v_gc_soma[w_mask])]
            gc_soma_peaks_mV.append(float(v_gc_soma[i_pk]))
            t_gc_soma_peaks.append(float(t[i_pk]))

        # Relative facilitation / depression ratios (Last vs. 1st pulse)
        nmda_rel_change_ratio = (
            (nmda_peaks_nA[-1] - nmda_peaks_nA[0]) / nmda_peaks_nA[0]
            if len(nmda_peaks_nA) > 1 and abs(nmda_peaks_nA[0]) > 1e-8
            else 0.0
        )
        gaba_rel_change_ratio = (
            (gaba_peaks_nA[-1] - gaba_peaks_nA[0]) / gaba_peaks_nA[0]
            if len(gaba_peaks_nA) > 1 and abs(gaba_peaks_nA[0]) > 1e-8
            else 0.0
        )

        # Post-train peak [Ca2+]i and post-train MC dendritic IPSP trough
        train_mask = t >= first_stim
        train_indices = np.where(train_mask)[0]
        idx_cai_pk = train_indices[np.argmax(cai_gemm[train_mask])]
        cai_peak_mM = float(cai_gemm[idx_cai_pk])
        t_cai_peak = float(t[idx_cai_pk])
        peak_cai_uM = cai_peak_mM * 1e3
        delta_cai_uM = (cai_peak_mM - cai_base_mM) * 1e3

        post_train_mask = t >= (t_mc_syn_peaks[-1] + 5.0)
        post_train_indices = np.where(post_train_mask)[0]
        if len(post_train_indices) > 0:
            idx_ipsp = post_train_indices[np.argmin(v_mc_syn[post_train_mask])]
            v_mc_syn_ipsp_trough = float(v_mc_syn[idx_ipsp])
            t_mc_syn_ipsp = float(t[idx_ipsp])
            mc_syn_post_train_ipsp_mV = v_mc_syn_base - v_mc_syn_ipsp_trough
        else:
            v_mc_syn_ipsp_trough, t_mc_syn_ipsp, mc_syn_post_train_ipsp_mV = (
                v_mc_syn_base,
                np.nan,
                0.0,
            )

        # Total charge integrals
        q_ampa_pC = float(np.sum(np.maximum(0.0, i_ampa_inward[train_mask])) * dt)
        q_nmda_pC = float(np.sum(np.maximum(0.0, i_nmda_inward[train_mask])) * dt)
        q_gaba_pC = float(np.sum(np.maximum(0.0, i_gaba_outward[train_mask])) * dt)

        isi_ms = (
            float(np.mean(np.diff(stim_times_list))) if n_spikes > 1 else 0.0
        )

        metrics = {
            "n_spikes": n_spikes,
            "isi_ms": isi_ms,
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "ampa_gmax_uS": float(self.ampa_params["gmax"]),
            "nmda_gmax_uS": float(self.nmda_params["gmax"]),
            "gaba_gmax_uS": float(self.gabaa_params["gmax"]),
            "mg_conc_mM": float(self.nmda_params["mg"]),
            "mc_soma_peaks_mV": mc_soma_peaks_mV,
            "mc_syn_peaks_mV": mc_syn_peaks_mV,
            "mc_syn_post_train_ipsp_mV": float(mc_syn_post_train_ipsp_mV),
            "ampa_peaks_nA": ampa_peaks_nA,
            "q_ampa_pC": q_ampa_pC,
            "nmda_peaks_nA": nmda_peaks_nA,
            "nmda_rel_change_ratio": float(nmda_rel_change_ratio),
            "q_nmda_pC": q_nmda_pC,
            "b_nmda_peaks": b_nmda_peaks,
            "gaba_peaks_nA": gaba_peaks_nA,
            "gaba_rel_change_ratio": float(gaba_rel_change_ratio),
            "q_gaba_pC": q_gaba_pC,
            "peak_cai_post_train_uM": float(peak_cai_uM),
            "delta_cai_post_train_uM": float(delta_cai_uM),
            "gc_gemm_peaks_mV": gc_gemm_peaks_mV,
            "gc_soma_peaks_mV": gc_soma_peaks_mV,
        }

        eval_points = {
            "t": t,
            "stim_times": stim_times_list,
            "v_mc_soma": v_mc_soma,
            "v_mc_soma_base": v_mc_soma_base,
            "t_mc_soma_peaks": t_mc_soma_peaks,
            "mc_soma_peaks_mV": mc_soma_peaks_mV,
            "v_mc_syn": v_mc_syn,
            "v_mc_syn_base": v_mc_syn_base,
            "t_mc_syn_peaks": t_mc_syn_peaks,
            "mc_syn_peaks_mV": mc_syn_peaks_mV,
            "v_mc_syn_ipsp_trough": v_mc_syn_ipsp_trough,
            "t_mc_syn_ipsp": t_mc_syn_ipsp,
            "i_ampa_inward": i_ampa_inward,
            "t_ampa_peaks": t_ampa_peaks,
            "ampa_peaks_nA": ampa_peaks_nA,
            "i_nmda_inward": i_nmda_inward,
            "t_nmda_peaks": t_nmda_peaks,
            "nmda_peaks_nA": nmda_peaks_nA,
            "b_nmda": b_nmda,
            "t_b_peaks": t_b_peaks,
            "b_nmda_peaks": b_nmda_peaks,
            "i_gaba_outward": i_gaba_outward,
            "t_gaba_peaks": t_gaba_peaks,
            "gaba_peaks_nA": gaba_peaks_nA,
            "cai_uM": cai_gemm * 1e3,
            "cai_base_uM": cai_base_mM * 1e3,
            "cai_peak_uM": peak_cai_uM,
            "t_cai_peak": t_cai_peak,
            "v_gc_gemm": v_gc_gemm,
            "v_gc_gemm_base": v_gc_gemm_base,
            "t_gc_gemm_peaks": t_gc_gemm_peaks,
            "gc_gemm_peaks_mV": gc_gemm_peaks_mV,
            "v_gc_soma": v_gc_soma,
            "v_gc_soma_base": v_gc_soma_base,
            "t_gc_soma_peaks": t_gc_soma_peaks,
            "gc_soma_peaks_mV": gc_soma_peaks_mV,
        }

        # Terminal summary
        print("\n" + "=" * 75)
        print(
            f" FULL DDT SPIKE TRAIN ({n_spikes} APs @ {isi_ms:.1f} ms ISI) "
            f"[MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f})]"
        )
        print("=" * 75)
        print(f"  • NMDA Peak 1 -> Last : {nmda_peaks_nA[0]:.5f} -> {nmda_peaks_nA[-1]:.5f} nA ({nmda_rel_change_ratio * 100:+.1f}%)")
        print(f"  • GABA Peak 1 -> Last : {gaba_peaks_nA[0]:.5f} -> {gaba_peaks_nA[-1]:.5f} nA ({gaba_rel_change_ratio * 100:+.1f}%)")
        print(f"  • Peak Gemmule [Ca2+]i: {peak_cai_uM:.4f} uM (Δ[Ca2+]i = {delta_cai_uM:.4f} uM)")
        print(f"  • Post-Train MC IPSP  : {mc_syn_post_train_ipsp_mV:.3f} mV")
        print("=" * 75 + "\n")

        # Optional CSV export
        if export_csv:
            rows = [
                {"Metric": "n_spikes", "Value": n_spikes},
                {"Metric": "isi_ms", "Value": round(isi_ms, 3)},
                {"Metric": "mg_conc_mM", "Value": round(metrics["mg_conc_mM"], 3)},
                {"Metric": "q_ampa_pC", "Value": round(q_ampa_pC, 6)},
                {"Metric": "q_nmda_pC", "Value": round(q_nmda_pC, 6)},
                {"Metric": "nmda_rel_change_ratio", "Value": round(nmda_rel_change_ratio, 6)},
                {"Metric": "q_gaba_pC", "Value": round(q_gaba_pC, 6)},
                {"Metric": "gaba_rel_change_ratio", "Value": round(gaba_rel_change_ratio, 6)},
                {"Metric": "peak_cai_post_train_uM", "Value": round(peak_cai_uM, 6)},
                {"Metric": "delta_cai_post_train_uM", "Value": round(delta_cai_uM, 6)},
                {"Metric": "mc_syn_post_train_ipsp_mV", "Value": round(mc_syn_post_train_ipsp_mV, 6)},
            ]
            for i in range(len(mc_syn_peaks_mV)):
                rows.extend([
                    {"Metric": f"pulse_{i + 1}_mc_soma_peak_mV", "Value": round(mc_soma_peaks_mV[i], 4)},
                    {"Metric": f"pulse_{i + 1}_mc_syn_peak_mV", "Value": round(mc_syn_peaks_mV[i], 4)},
                    {"Metric": f"pulse_{i + 1}_ampa_peak_nA", "Value": round(ampa_peaks_nA[i], 6)},
                    {"Metric": f"pulse_{i + 1}_nmda_peak_nA", "Value": round(nmda_peaks_nA[i], 6)},
                    {"Metric": f"pulse_{i + 1}_b_nmda_peak", "Value": round(b_nmda_peaks[i], 6)},
                    {"Metric": f"pulse_{i + 1}_gaba_peak_nA", "Value": round(gaba_peaks_nA[i], 6)},
                    {"Metric": f"pulse_{i + 1}_gc_gemm_peak_mV", "Value": round(gc_gemm_peaks_mV[i], 4)},
                    {"Metric": f"pulse_{i + 1}_gc_soma_peak_mV", "Value": round(gc_soma_peaks_mV[i], 4)},
                ])
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}_mg{metrics['mg_conc_mM']:.1f}.csv"
            )
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"[MCGC_DDTCharacterizer] Train metrics exported to: {csv_path}")

        # Optional 9-panel verification plot
        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}_mg{metrics['mg_conc_mM']:.1f}.png"
            )
            self._plot_spike_train_verification(eval_points, metrics, plot_path)

        return metrics

    # -------------------------------------------------------------------------
    # Spike Train Verification Plotter (9 Subplots)
    # -------------------------------------------------------------------------
    def _plot_spike_train_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """
        Renders a 9-panel DDT spike train diagnostic figure matching the unitary
        verification layout (traces on left, color-coded metric cards on right)[cite: 1, 4, 8].
        """
        t = p["t"]
        t_stim_first = p["stim_times"][0]
        t_zoom_min = t_stim_first - 5.0
        t_zoom_max = min(float(np.max(t)), p["stim_times"][-1] + 160.0)

        fig = plt.figure(figsize=(14, 24.0))
        gs = fig.add_gridspec(9, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.36)

        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(9)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(9)]

        for ax_t in axes_text:
            ax_t.axis("off")

        for i in range(8):
            axes_trace[i].sharex(axes_trace[8])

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
            line_height = min(0.16, 0.84 / max(n_lines, 1))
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
                    fontsize=8.2,
                    family="monospace",
                    zorder=2,
                )

        mask_q = (t >= t_stim_first) & (t <= t_zoom_max)

        # 1. MC Somata Potential
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_soma"], color="firebrick", lw=1.5, label="MC Soma V")
        for tp, vp in zip(p["t_mc_soma_peaks"], p["mc_soma_peaks_mV"]):
            ax.plot(tp, vp, "ro", ms=4.5, zorder=5)
        for ts in p["stim_times"]:
            ax.axvline(ts, color="gray", ls=":", alpha=0.5, lw=1.0)
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell somata spike train", fontsize=10.5, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Spike Train: {m['n_spikes']} APs", "firebrick", True),
                (f"ISI: {m['isi_ms']:.1f} ms", "gray", False),
                (f"Peak 1: {m['mc_soma_peaks_mV'][0]:.1f} mV", "firebrick", False),
                (f"Peak L: {m['mc_soma_peaks_mV'][-1]:.1f} mV", "firebrick", False),
            ],
            edge_color="firebrick",
        )

        # 2. MC Syn Site Potential
        ax = axes_trace[1]
        ax.plot(t, p["v_mc_syn"], color="crimson", lw=1.5, label=f"MC dend({self.mc_dend_pos:.1f})")
        for tp, vp in zip(p["t_mc_syn_peaks"], p["mc_syn_peaks_mV"]):
            ax.plot(tp, vp, "ro", ms=4.5, zorder=5)
        if not np.isnan(p["t_mc_syn_ipsp"]):
            ax.plot(p["t_mc_syn_ipsp"], p["v_mc_syn_ipsp_trough"], "co", ms=5, zorder=5)
        ax.set_ylabel("MC Syn (mV)", fontweight="bold")
        ax.set_title(
            f"2. Mitral cell synapse site potential (dend {self.mc_dend_pos:.1f})",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[1],
            [
                (f"AP Pk 1: {m['mc_syn_peaks_mV'][0]:.1f} mV", "crimson", True),
                (f"AP Pk L: {m['mc_syn_peaks_mV'][-1]:.1f} mV", "crimson", False),
                (f"Post IPSP:\n  {m['mc_syn_post_train_ipsp_mV']:.3f} mV", "teal", True),
            ],
            edge_color="crimson",
        )

        # 3. AMPA Synaptic Current
        ax = axes_trace[2]
        ax.plot(t, p["i_ampa_inward"], color="#1f77b4", lw=1.5, label="Inward I_AMPA")
        ax.fill_between(
            t[mask_q], 0, p["i_ampa_inward"][mask_q], color="#1f77b4", alpha=0.2, label=f"Q = {m['q_ampa_pC']:.4f} pC"
        )
        for tp, pk in zip(p["t_ampa_peaks"], p["ampa_peaks_nA"]):
            ax.plot(tp, pk, "o", color="#1f77b4", ms=4.5, zorder=5)
        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title("3. AMPA synaptic current", fontsize=10.5, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        fmt_ampa = ScalarFormatter(useMathText=True)
        fmt_ampa.set_scientific(True)
        fmt_ampa.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(fmt_ampa)

        render_colored_card(
            axes_text[2],
            [
                (f"gmax: {m['ampa_gmax_uS']:.4f} uS", "#1f77b4", True),
                (f"Peak 1: {m['ampa_peaks_nA'][0]:.4f} nA", "#1f77b4", False),
                (f"Peak L: {m['ampa_peaks_nA'][-1]:.4f} nA", "#1f77b4", False),
                (f"Q_tot: {m['q_ampa_pC']:.4f} pC", "#1f77b4", False),
            ],
            edge_color="#1f77b4",
        )

        # 4. NMDA Synaptic Current
        ax = axes_trace[3]
        ax.plot(t, p["i_nmda_inward"], color="darkmagenta", lw=1.5, label="Inward I_NMDA")
        ax.fill_between(
            t[mask_q], 0, p["i_nmda_inward"][mask_q], color="mediumpurple", alpha=0.2, label=f"Q = {m['q_nmda_pC']:.4f} pC"
        )
        for tp, pk in zip(p["t_nmda_peaks"], p["nmda_peaks_nA"]):
            ax.plot(tp, pk, "mo", ms=4.5, zorder=5)
        ax.set_ylabel("I_NMDA (nA)", fontweight="bold")
        ax.set_title("4. NMDA synaptic current (consecutive peaks)", fontsize=10.5, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        fmt_nmda = ScalarFormatter(useMathText=True)
        fmt_nmda.set_scientific(True)
        fmt_nmda.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(fmt_nmda)

        nmda_lines = [(f"Pk {i}: {pk:.5f} nA", "darkmagenta", False) for i, pk in enumerate(m["nmda_peaks_nA"], 1)]
        nmda_lines.append((f"Rel dI (L-1): {m['nmda_rel_change_ratio'] * 100:+.1f}%", "purple", True))
        render_colored_card(axes_text[3], nmda_lines, edge_color="darkmagenta")

        # 5. Magnesium Gating Value B(V) of NMDA
        ax = axes_trace[4]
        ax.plot(t, p["b_nmda"], color="#2ca02c", lw=1.5, label="NMDA B(V)")
        for tp, bp in zip(p["t_b_peaks"], p["b_nmda_peaks"]):
            ax.plot(tp, bp, "go", ms=4.5, zorder=5)
        ax.set_ylabel("Mg Block B", fontweight="bold")
        ax.set_title(
            f"5. Magnesium gating value of the NMDA ([Mg2+] = {m['mg_conc_mM']:.1f} mM)",
            fontsize=10.5,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"[Mg2+]o: {m['mg_conc_mM']:.2f} mM", "#2ca02c", False),
                (f"B Pk 1: {m['b_nmda_peaks'][0]:.4f}", "#2ca02c", False),
                (f"B Pk L: {m['b_nmda_peaks'][-1]:.4f}", "#2ca02c", True),
            ],
            edge_color="#2ca02c",
        )

        # 6. GABA_A Current (Outward)
        ax = axes_trace[5]
        ax.plot(t, p["i_gaba_outward"], color="teal", lw=1.5, label="Outward I_GABA")
        ax.fill_between(
            t[mask_q], 0, p["i_gaba_outward"][mask_q], color="powderblue", alpha=0.3, label=f"Q = {m['q_gaba_pC']:.4f} pC"
        )
        for tp, pk in zip(p["t_gaba_peaks"], p["gaba_peaks_nA"]):
            ax.plot(tp, pk, "co", ms=4.5, zorder=5)
        ax.set_ylabel("I_GABA (nA)", fontweight="bold")
        ax.set_title("6. GABAA synaptic current (consecutive peaks)", fontsize=10.5, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        fmt_gaba = ScalarFormatter(useMathText=True)
        fmt_gaba.set_scientific(True)
        fmt_gaba.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(fmt_gaba)

        gaba_lines = [(f"Pk {i}: {pk:.5f} nA", "teal", False) for i, pk in enumerate(m["gaba_peaks_nA"], 1)]
        gaba_lines.append((f"Rel dI (L-1): {m['gaba_rel_change_ratio'] * 100:+.1f}%", "teal", True))
        render_colored_card(axes_text[5], gaba_lines, edge_color="teal")

        # 7. GC Gemmule Ca Concentration
        ax = axes_trace[6]
        ax.plot(t, p["cai_uM"], color="darkorange", lw=1.6, label="Gemmule [Ca2+]i")
        ax.axhline(p["cai_base_uM"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_cai_peak"], p["cai_peak_uM"], "o", color="darkorange", ms=5.5, zorder=5)
        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title("7. GC gemmule Ca concentration", fontsize=10.5, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[6],
            [
                (f"Peak [Ca2+]i:\n  {m['peak_cai_post_train_uM']:.4f} uM", "darkorange", True),
                (f"delta_cai:\n  {m['delta_cai_post_train_uM']:.4f} uM", "darkorange", False),
                (f"t_peak: {p['t_cai_peak']:.1f} ms", "gray", False),
            ],
            edge_color="darkorange",
        )

        # 8. GC Gemmule Potential
        ax = axes_trace[7]
        ax.plot(t, p["v_gc_gemm"], color="#e6550d", lw=1.5, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        for tp, pk in zip(p["t_gc_gemm_peaks"], p["gc_gemm_peaks_mV"]):
            ax.plot(tp, pk, "o", color="#e6550d", ms=4.5, zorder=5)
        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title(f"8. GC gemmule potential (apic {self.gc_apic_pos:.1f})", fontsize=10.5, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        gemm_lines = [(f"Peak {i}: {pk:.2f} mV", "#e6550d", False) for i, pk in enumerate(m["gc_gemm_peaks_mV"], 1)]
        render_colored_card(axes_text[7], gemm_lines, edge_color="#e6550d")

        # 9. GC Soma Potential
        ax = axes_trace[8]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.5, label="GC Soma V")
        for tp, pk in zip(p["t_gc_soma_peaks"], p["gc_soma_peaks_mV"]):
            ax.plot(tp, pk, "o", color="navy", ms=4.5, zorder=5)
        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("9. GC soma potential", fontsize=10.5, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        soma_lines = [(f"Peak {i}: {pk:.2f} mV", "navy", False) for i, pk in enumerate(m["gc_soma_peaks_mV"], 1)]
        render_colored_card(axes_text[8], soma_lines, edge_color="navy")

        axes_trace[8].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Full Dendrodendritic Triad Spike Train (DDT)\n"
            f"MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f}) | [Mg2+] = {m['mg_conc_mM']:.1f} mM",
            fontsize=13,
            fontweight="bold",
            y=0.996,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGC_DDTCharacterizer] DDT Spike train verification plot saved to: {save_path}")

def execute_DDT_evaluation():
    char = MCGC_DDTCharacterizer(
        save_dir=c.DDT_TEST_DIR,
        neuron_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        stim_target=c.DDT_STIM_SEC,
        mc_params=c.MC_PARAMS,
        gc_params=c.GC_PARAMS,
        ampa_params=c.AMPA_PARAMS,
        nmda_params=c.NMDA_PARAMS,
        gabaa_params=c.GABA_PARAMS,
        mc_vinit=c.MC_TARGET_VREST,
        gc_vinit=c.GC_TARGET_VREST,
    )

    # Experiment A: Physiological Magnesium ([Mg2+] = 1.0 mM)
    print("\n>>> EXECUTING DDT UNITARY TRANSMISSION: PHYSIOLOGICAL [Mg2+] = 1.0 mM <<<")
    metrics_phys = char.measure_unitary_transmission(
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        mg_conc=1.0,
        stim_time=c.DDT_STIM_DEL,
        stim_amp=c.DDT_STIM_AMP,
        stim_dur=c.DDT_STIM_DUR,
        sim_time=320.0,
        export_csv=True,
        plot_verification=True,
        filename_prefix="mc_gc_ddt_unitary_phys_mg",
    )

    # Experiment B: Zero Magnesium ([Mg2+] = 0.0 mM - Enhanced NMDA & GABA)
    print("\n>>> EXECUTING DDT UNITARY TRANSMISSION: UNBLOCKED [Mg2+] = 0.0 mM <<<")
    metrics_no_mg = char.measure_unitary_transmission(
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        mg_conc=0.0,
        stim_time=c.DDT_STIM_DEL,
        stim_amp=c.DDT_STIM_AMP,
        stim_dur=c.DDT_STIM_DUR,
        sim_time=320.0,
        export_csv=True,
        plot_verification=True,
        filename_prefix="mc_gc_ddt_unitary_no_mg",
    )
    # Experiment C: 5-Spike Burst Train Protocol (40 Hz)
    print("\n>>> EXECUTING DDT SPIKE TRAIN TRANSMISSION (5 APs @ 40 Hz) <<<")
    train_metrics = char.measure_spike_train_transmission(
        stim_times=[(i+1)*40.0 for i in range(10)],
        stim_amps=c.DDT_STIM_AMP,
        stim_dur=c.DDT_STIM_DUR,
        sim_time=750.0,
        mg_conc=1.0,
        export_csv=True,
        plot_verification=True,
        filename_prefix="mc_gc_ddt_train_phys_mg",
    )
    print("\n>>> DDT UNITARY TRANSMISSION RUN COMPLETED SUCCESSFULLY <<<")


if __name__ == "__main__":
    execute_DDT_evaluation()