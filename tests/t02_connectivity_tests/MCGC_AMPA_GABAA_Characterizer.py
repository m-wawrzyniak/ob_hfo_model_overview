"""
Characterizer for coupled reciprocal AMPA + GABA_A dendrodendritic transmission
between a Mitral Cell lateral dendrite and a Granule Cell gemmule.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Sequence
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from neuron import h

from src.model.mod00_cells.GC import Granule
from src.model.mod00_cells.MC import Mitral
from tests.t02_connectivity_tests.BaseSynapseCharacterizer import (
    BaseSynapseCharacterizer,
)


class MCGCAmpaGabaCharacterizer(BaseSynapseCharacterizer):
    """
    Characterizer for the coupled reciprocal AMPA + GABA_A microcircuit.
    Excludes NMDA to isolate how AMPA-driven depolarization triggers
    intracellular Ca2+ influx and subsequent feedback GABA_A inhibition.
    """

    def __init__(
        self,
        save_dir: Union[str, Path],
        neuron_files_dir: Union[str, Path],
        envi_name: str = "validation_env",
        mc_params: Optional[Dict[str, Any]] = None,
        gc_params: Optional[Dict[str, Any]] = None,
        ampa_params: Optional[Dict[str, Any]] = None,
        gabaa_params: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(
            save_dir=save_dir,
            neuron_files_dir=neuron_files_dir,
            envi_name=envi_name,
            **kwargs,
        )
        self.mc_params = mc_params or {}
        self.gc_params = gc_params or {}

        # Default AMPA kinetics
        self.ampa_params = {
            "gmax": 2e-3,
            "thetasyn": 0.0,
            "sigma": 2.0,
            "alpha": 1.0,
            "beta": 0.1818,
            "e": 0.0,
        }
        if ampa_params:
            self.ampa_params.update(ampa_params)

        # Default GABA_A kinetics (Wang & Buzsaki + Ca2+ gate)
        self.gabaa_params = {
            "gmax": 0.0125,
            "ca_thresh": 0.0015,
            "ca_baseline": 0.0001,
            "thetasyn": -40.0,
            "sigma": 2.0,
            "alpha": 0.8,
            "beta": 0.0556,
            "e": -80.0,
        }
        if gabaa_params:
            self.gabaa_params.update(gabaa_params)

        self.mc_dend_pos = 0.5
        self.gc_apic_pos = 0.5

        self.cell_a = None
        self.cell_b = None
        self.gemm_body = None
        self.mc_stim_seg = None
        self.mc_vinit = self.mc_params.get("V_INIT", -65.0)
        self.gc_vinit = self.gc_params.get("V_INIT", -75.0)

    # -------------------------------------------------------------------------
    # Helper to resolve lateral dendrite section across MC variants
    # -------------------------------------------------------------------------
    def _get_mc_dend_sec(self):
        if hasattr(self.cell_a, "dends") and len(self.cell_a.dends) > 0:
            return self.cell_a.dends[0]
        if hasattr(self.cell_a, "dend"):
            return self.cell_a.dend
        raise AttributeError("Mitral model missing 'dend' or 'dends' section.")

    # -------------------------------------------------------------------------
    # Network Assembly
    # -------------------------------------------------------------------------
    def _build_cells(self):
        """Instantiates MC and GC and allocates dynamic GC gemmule."""
        self.cell_a = Mitral(gid=0, **self.mc_params)
        self.cell_b = Granule(gid=1, **self.gc_params)

        self.gemm_body = self.cell_b.add_gemmule(location=self.gc_apic_pos)
        self.mc_stim_seg = self.cell_a.soma(0.5)

    def _build_synapses(self):
        """Wires reciprocal AMPA and GABA_A synapses with complete pointers."""
        mc_dend_sec = self._get_mc_dend_sec()
        mc_dend = mc_dend_sec(self.mc_dend_pos)
        gc_gemm = self.gemm_body(0.5)

        self.synapses.clear()

        # 1. Forward Excitation: MC lateral dendrite -> GC gemmule (AMPA)
        s_ampa = h.gradAMPA(gc_gemm)
        h.setpointer(mc_dend._ref_v, "vpre", s_ampa)
        for param, val in self.ampa_params.items():
            if hasattr(s_ampa, param):
                setattr(s_ampa, param, val)
        self.synapses["AMPA"] = s_ampa

        # 2. Feedback Inhibition: GC gemmule -> MC lateral dendrite (GABA_A)
        s_gaba = h.gradGABA_Ca_V_kin(mc_dend)
        h.setpointer(gc_gemm._ref_v, "vpre", s_gaba)
        h.setpointer(gc_gemm._ref_cai, "capre", s_gaba)

        for param, val in self.gabaa_params.items():
            if hasattr(s_gaba, param):
                setattr(s_gaba, param, val)
        self.synapses["GABAA"] = s_gaba

    def _setup_recordings(self):
        """Prepares NEURON continuous state monitors."""
        mc_dend_sec = self._get_mc_dend_sec()
        mc_dend = mc_dend_sec(self.mc_dend_pos)
        gc_gemm = self.gemm_body(0.5)

        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            "v_mc_soma": h.Vector().record(self.cell_a.soma(0.5)._ref_v),
            "v_mc_syn": h.Vector().record(mc_dend._ref_v),
            "v_gc_gemm": h.Vector().record(gc_gemm._ref_v),
            "v_gc_soma": h.Vector().record(self.cell_b.soma(0.5)._ref_v),
            "i_ampa": h.Vector().record(self.synapses["AMPA"]._ref_i),
            "i_gaba": h.Vector().record(self.synapses["GABAA"]._ref_i),
        }

        # Safely record cai without throwing if the ion is undeclared
        try:
            self.recordings["cai_gemm"] = h.Vector().record(gc_gemm._ref_cai)
        except (AttributeError, NameError):
            self.recordings["cai_gemm"] = h.Vector()

    # -------------------------------------------------------------------------
    # Coupled Transmission Protocol
    # -------------------------------------------------------------------------
    def measure_coupled_transmission(
            self,
            mc_dend_pos: Optional[float] = None,
            gc_apic_pos: Optional[float] = None,
            ampa_gmax: Optional[float] = None,
            gabaa_gmax: Optional[float] = None,
            stim_time: float = 50.0,
            stim_amp: float = 1.2,
            stim_dur: float = 3.0,
            sim_time: float = 250.0,
            export_csv: bool = True,
            plot_verification: bool = True,
            filename_prefix: str = "mc_gc_coupled_ampa_gaba",
    ) -> Dict[str, Any]:
        """Executes a coupled single-AP evoked reciprocal transmission experiment."""
        if mc_dend_pos is not None:
            self.mc_dend_pos = mc_dend_pos
        if gc_apic_pos is not None:
            self.gc_apic_pos = gc_apic_pos
        if ampa_gmax is not None:
            self.ampa_params["gmax"] = ampa_gmax
        if gabaa_gmax is not None:
            self.gabaa_params["gmax"] = gabaa_gmax

        self.synapses.clear()
        self.stimuli.clear()
        self.recordings.clear()

        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        clamp = h.IClamp(self.mc_stim_seg)
        clamp.delay = stim_time
        clamp.dur = stim_dur
        clamp.amp = stim_amp
        self.stimuli.append(clamp)

        h.t = 0.0
        for sec in self.cell_a.all:
            for seg in sec:
                seg.v = self.mc_vinit
        for sec in self.cell_b.all:
            for seg in sec:
                seg.v = self.gc_vinit

        h.finitialize()
        h.continuerun(sim_time)

        t = np.array(self.recordings["t"])
        dt = h.dt if hasattr(h, "dt") else (t[1] - t[0])
        v_mc_soma = np.array(self.recordings["v_mc_soma"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa = np.array(self.recordings["i_ampa"])
        i_gaba = np.array(self.recordings["i_gaba"])

        raw_cai = np.array(self.recordings.get("cai_gemm", []))
        cai_gemm = raw_cai if len(raw_cai) == len(t) else np.zeros_like(t)

        # Baseline indexing (1 ms prior to stimulus onset)
        base_idx = max(0, min(int((stim_time - 1.0) / dt), len(t) - 1))
        v_mcsoma_base = float(v_mc_soma[base_idx])
        v_mcsyn_base = float(v_mc_syn[base_idx])
        v_gcgemm_base = float(v_gc_gemm[base_idx])
        v_gcsoma_base = float(v_gc_soma[base_idx])
        cai_base = float(cai_gemm[base_idx])

        # -------------------------------------------------------------
        # Quantitative Waveform Extraction
        # -------------------------------------------------------------
        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        # 1. Forward Pathway Depolarization Peaks
        idx_mcsoma_ap = stim_indices[np.argmax(v_mc_soma[stim_mask])]
        t_mcsoma_ap = float(t[idx_mcsoma_ap])
        v_mcsoma_ap = float(v_mc_soma[idx_mcsoma_ap])

        mask_mcseg = (t >= t_mcsoma_ap - 0.5) & (t <= t_mcsoma_ap + 12.0)
        cand_mcseg = np.where(mask_mcseg)[0]
        idx_mcseg_ap = cand_mcseg[np.argmax(v_mc_syn[mask_mcseg])] if len(cand_mcseg) > 0 else idx_mcsoma_ap
        t_mcseg_ap = float(t[idx_mcseg_ap])
        v_mcseg_ap = float(v_mc_syn[idx_mcseg_ap])

        mask_gcgemm = (t >= t_mcseg_ap) & (t <= t_mcseg_ap + 25.0)
        cand_gcgemm = np.where(mask_gcgemm)[0]
        idx_gcgemm_epsp = cand_gcgemm[np.argmax(v_gc_gemm[mask_gcgemm])] if len(cand_gcgemm) > 0 else idx_mcseg_ap
        t_gcgemm_epsp = float(t[idx_gcgemm_epsp])
        v_gcgemm_epsp = float(v_gc_gemm[idx_gcgemm_epsp])

        mask_gcsoma = (t >= t_gcgemm_epsp) & (t <= t_gcgemm_epsp + 40.0)
        cand_gcsoma = np.where(mask_gcsoma)[0]
        idx_gcsoma_epsp = cand_gcsoma[np.argmax(v_gc_soma[mask_gcsoma])] if len(
            cand_gcsoma) > 0 else idx_gcgemm_epsp
        t_gcsoma_epsp = float(t[idx_gcsoma_epsp])
        v_gcsoma_epsp = float(v_gc_soma[idx_gcsoma_epsp])

        # 2. Backward Pathway Hyperpolarization Troughs (Feedback IPSPs)
        mask_mcseg_ipsp = (t >= t_gcgemm_epsp) & (t <= t_gcgemm_epsp + 140.0)
        cand_mcseg_ipsp = np.where(mask_mcseg_ipsp)[0]
        idx_mcseg_ipsp = cand_mcseg_ipsp[np.argmin(v_mc_syn[mask_mcseg_ipsp])] if len(
            cand_mcseg_ipsp) > 0 else idx_mcseg_ap
        t_mcseg_ipsp = float(t[idx_mcseg_ipsp])
        v_mcseg_ipsp = float(v_mc_syn[idx_mcseg_ipsp])

        mask_mcsoma_ipsp = (t >= t_mcseg_ipsp - 5.0) & (t <= t_mcseg_ipsp + 100.0)
        cand_mcsoma_ipsp = np.where(mask_mcsoma_ipsp)[0]
        idx_mcsoma_ipsp = cand_mcsoma_ipsp[np.argmin(v_mc_soma[mask_mcsoma_ipsp])] if len(
            cand_mcsoma_ipsp) > 0 else idx_mcseg_ipsp
        t_mcsoma_ipsp = float(t[idx_mcsoma_ipsp])
        v_mcsoma_ipsp = float(v_mc_soma[idx_mcsoma_ipsp])

        # 3. Synaptic Currents & Transferred Charge Q (in pC)
        i_ampa_inward = -i_ampa
        idx_ampa = stim_indices[np.argmax(i_ampa_inward[stim_mask])]
        t_ampa_peak = float(t[idx_ampa])
        i_ampa_peak = float(i_ampa_inward[idx_ampa])
        q_ampa_pC = float(np.sum(np.maximum(0.0, i_ampa_inward[stim_mask])) * dt)

        idx_gaba = stim_indices[np.argmax(i_gaba[stim_mask])]
        t_gaba_peak = float(t[idx_gaba])
        i_gaba_peak = float(i_gaba[idx_gaba])
        q_gaba_pC = float(np.sum(np.maximum(0.0, i_gaba[stim_mask])) * dt)

        # Calcium
        if np.any(cai_gemm > 0):
            idx_cai = stim_indices[np.argmax(cai_gemm[stim_mask])]
            t_cai_peak = float(t[idx_cai])
            cai_peak = float(cai_gemm[idx_cai])
        else:
            t_cai_peak = t_ampa_peak
            cai_peak = cai_base

        metrics = {
            "mc_soma_ap_amp_mV": v_mcsoma_ap - v_mcsoma_base,
            "mc_seg_ap_amp_mV": v_mcseg_ap - v_mcsyn_base,
            "gc_gemm_epsp_amp_mV": v_gcgemm_epsp - v_gcgemm_base,
            "gc_soma_epsp_amp_mV": v_gcsoma_epsp - v_gcsoma_base,
            "mc_seg_ipsp_amp_mV": v_mcsyn_base - v_mcseg_ipsp,
            "mc_soma_ipsp_amp_mV": v_mcsoma_base - v_mcsoma_ipsp,
            "delta_cai_uM": (cai_peak - cai_base) * 1e3,
            "i_ampa_peak_nA": i_ampa_peak,
            "q_ampa_pC": q_ampa_pC,
            "i_gaba_peak_nA": i_gaba_peak,
            "q_gaba_pC": q_gaba_pC,
            # Forward Delays
            "dt_ampa_mcsoma_mcseg": t_mcseg_ap - t_mcsoma_ap,
            "dt_ampa_mcseg_gcgemm": t_gcgemm_epsp - t_mcseg_ap,
            "dt_ampa_gcgemm_gcsoma": t_gcsoma_epsp - t_gcgemm_epsp,
            # Backward Delays
            "dt_gabaa_gcgemm_mcseg": t_mcseg_ipsp - t_gcgemm_epsp,
            "dt_gabaa_mcseg_mcsoma": t_mcsoma_ipsp - t_mcseg_ipsp,
        }

        eval_points = {
            "t": t,
            "stim_time": stim_time,
            "v_mc_soma": v_mc_soma,
            "v_mcsoma_base": v_mcsoma_base,
            "v_mcsoma_ap": v_mcsoma_ap,
            "t_mcsoma_ap": t_mcsoma_ap,
            "v_mcsoma_ipsp": v_mcsoma_ipsp,
            "t_mcsoma_ipsp": t_mcsoma_ipsp,
            "v_mc_syn": v_mc_syn,
            "v_mcsyn_base": v_mcsyn_base,
            "v_mcseg_ap": v_mcseg_ap,
            "t_mcseg_ap": t_mcseg_ap,
            "v_mcseg_ipsp": v_mcseg_ipsp,
            "t_mcseg_ipsp": t_mcseg_ipsp,
            "i_ampa_inward": i_ampa_inward,
            "i_ampa_peak": i_ampa_peak,
            "t_ampa_peak": t_ampa_peak,
            "q_ampa": q_ampa_pC,
            "i_gaba": i_gaba,
            "i_gaba_peak": i_gaba_peak,
            "t_gaba_peak": t_gaba_peak,
            "q_gaba": q_gaba_pC,
            "v_gc_gemm": v_gc_gemm,
            "v_gcgemm_base": v_gcgemm_base,
            "v_gcgemm_epsp": v_gcgemm_epsp,
            "t_gcgemm_epsp": t_gcgemm_epsp,
            "cai_gemm": cai_gemm,
            "cai_base": cai_base,
            "cai_peak": cai_peak,
            "t_cai_peak": t_cai_peak,
            "v_gc_soma": v_gc_soma,
            "v_gcsoma_base": v_gcsoma_base,
            "v_gcsoma_epsp": v_gcsoma_epsp,
            "t_gcsoma_epsp": t_gcsoma_epsp,
        }

        if export_csv:
            df_rows = [
                {"Metric": k, "Value": round(v, 5) if isinstance(v, float) else v}
                for k, v in metrics.items()
            ]
            csv_path = self.save_dir / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)

        if plot_verification:
            plot_path = self.save_dir / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            self._plot_coupled_verification(eval_points, metrics, plot_path)

        return metrics

    # -------------------------------------------------------------------------
    # Verification Plotting Method
    # -------------------------------------------------------------------------
    def _plot_coupled_verification(
            self,
            p: Dict[str, Any],
            m: Dict[str, Any],
            save_path: Path,
    ):
        """Renders 7-panel verification figure with delay brackets, charge shading, and grids."""
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = max(0.0, t_stim - 5.0)
        # Clamped strictly to the simulation duration
        t_zoom_max = min(float(np.max(t)), t_stim + 220.0)

        fig = plt.figure(figsize=(14, 19.5))
        gs = fig.add_gridspec(7, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.36)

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
            flat_lines = [
                (line, color, is_bold)
                for text, color, is_bold in colored_lines
                for line in text.split("\n")
            ]
            n_lines = len(flat_lines)
            line_height = min(0.20, 0.80 / max(n_lines, 1))
            y_start = 0.5 + ((n_lines - 1) * line_height / 2.0)
            for idx, (line_text, line_color, is_bold) in enumerate(flat_lines):
                ax_card.text(
                    0.09,
                    y_start - (idx * line_height),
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

        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-1, 1))

        # -------------------------------------------------------------
        # 1. MC Soma Potential
        # -------------------------------------------------------------
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_soma"], color="black", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mcsoma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsoma_ap"], p["v_mcsoma_ap"], "ro", ms=6, zorder=5)
        ax.plot(p["t_mcsoma_ipsp"], p["v_mcsoma_ipsp"], "bo", ms=6, zorder=5)

        # Baseline-to-peak amplitude annotation
        ax.annotate(
            "", xy=(p["t_mcsoma_ap"], p["v_mcsoma_ap"]),
            xytext=(p["t_mcsoma_ap"], p["v_mcsoma_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.axvline(p["t_mcsoma_ap"], color="black", ls="--", alpha=0.4, lw=1.2)
        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell somata potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)

        render_colored_card(
            axes_text[0],
            [
                (f"Base: {p['v_mcsoma_base']:.1f} mV", "gray", False),
                (f"AP Amp: {m['mc_soma_ap_amp_mV']:.1f} mV", "crimson", True),
                (f"IPSP Amp: {m['mc_soma_ipsp_amp_mV']:.2f} mV", "blue", True),
            ],
            edge_color="black",
        )

        # -------------------------------------------------------------
        # 2. MC Lateral Dendrite Potential
        # -------------------------------------------------------------
        ax = axes_trace[1]
        ax.plot(t, p["v_mc_syn"], color="firebrick", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mcsyn_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcseg_ap"], p["v_mcseg_ap"], "ro", ms=6, zorder=5)
        ax.plot(p["t_mcseg_ipsp"], p["v_mcseg_ipsp"], "bo", ms=6, zorder=5)

        ax.axvline(p["t_mcsoma_ap"], color="black", ls="--", alpha=0.3, lw=1.2)
        ax.axvline(p["t_mcseg_ap"], color="firebrick", ls="--", alpha=0.5, lw=1.2)

        # Forward delay arrow: soma AP -> syn AP
        y_bar_fwd = p["v_mcsyn_base"] + (m["mc_seg_ap_amp_mV"] * 0.4)
        ax.annotate(
            "", xy=(p["t_mcseg_ap"], y_bar_fwd), xytext=(p["t_mcsoma_ap"], y_bar_fwd),
            arrowprops=dict(arrowstyle="<->", color="purple", lw=1.6),
        )

        # Backward delay arrow: syn IPSP -> soma IPSP
        ax.axvline(p["t_mcseg_ipsp"], color="blue", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_mcsoma_ipsp"], color="navy", ls="--", alpha=0.3, lw=1.2)
        y_bar_back = p["v_mcseg_ipsp"] - 0.5
        ax.annotate(
            "", xy=(p["t_mcsoma_ipsp"], y_bar_back), xytext=(p["t_mcseg_ipsp"], y_bar_back),
            arrowprops=dict(arrowstyle="<->", color="teal", lw=1.6),
        )

        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title("2. Mitral cell lateral dendrite potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)

        render_colored_card(
            axes_text[1],
            [
                (f"AP Amp: {m['mc_seg_ap_amp_mV']:.1f} mV", "firebrick", True),
                (f"IPSP Amp: {m['mc_seg_ipsp_amp_mV']:.2f} mV", "blue", True),
                (f"dt_mcsoma_mcseg:\n  {m['dt_ampa_mcsoma_mcseg']:.2f} ms", "purple", True),
                (f"dt_mcseg_mcsoma_ipsp:\n  {m['dt_gabaa_mcseg_mcsoma']:.2f} ms", "teal", True),
            ],
            edge_color="firebrick",
        )

        # -------------------------------------------------------------
        # 3. AMPA Synaptic Current
        # -------------------------------------------------------------
        ax = axes_trace[2]
        ax.plot(t, p["i_ampa_inward"], color="#1f77b4", lw=1.6, label="Inward I_AMPA")
        mask_q_ampa = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q_ampa], 0, p["i_ampa_inward"][mask_q_ampa],
            color="#1f77b4", alpha=0.25, label=f"Q = {m['q_ampa_pC']:.4f} pC"
        )
        ax.plot(p["t_ampa_peak"], p["i_ampa_peak"], "o", color="#1f77b4", ms=6, zorder=5)
        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title("3. Postsynaptic AMPA current (inward)", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[2],
            [
                (f"gmax: {self.ampa_params['gmax']:.4f} uS", "#1f77b4", True),
                (f"Peak I: {m['i_ampa_peak_nA']:.4f} nA", "#1f77b4", True),
                (f"Charge Q:\n  {m['q_ampa_pC']:.4f} pC", "#1f77b4", True),
            ],
            edge_color="#1f77b4",
        )

        # -------------------------------------------------------------
        # 4. GC Gemmule Potential
        # -------------------------------------------------------------
        ax = axes_trace[3]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.6, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        ax.axhline(p["v_gcgemm_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gcgemm_epsp"], p["v_gcgemm_epsp"], "o", color="darkorange", ms=6, zorder=5)

        ax.axvline(p["t_mcseg_ap"], color="firebrick", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcgemm_epsp"], color="darkorange", ls="--", alpha=0.5, lw=1.2)

        # Transmission delay: MC synapse -> GC gemmule
        y_bar_gemm = p["v_gcgemm_base"] + (m["gc_gemm_epsp_amp_mV"] * 0.4)
        ax.annotate(
            "", xy=(p["t_gcgemm_epsp"], y_bar_gemm), xytext=(p["t_mcseg_ap"], y_bar_gemm),
            arrowprops=dict(arrowstyle="<->", color="blue", lw=1.6),
        )
        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("4. Postsynaptic GC gemmule body potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)

        render_colored_card(
            axes_text[3],
            [
                (f"Base: {p['v_gcgemm_base']:.1f} mV", "gray", False),
                (f"EPSP Amp:\n  {m['gc_gemm_epsp_amp_mV']:.3f} mV", "darkorange", True),
                (f"dt_mcseg_gemm:\n  {m['dt_ampa_mcseg_gcgemm']:.2f} ms", "blue", True),
            ],
            edge_color="darkorange",
        )

        # -------------------------------------------------------------
        # 5. GABAA Synaptic Current
        # -------------------------------------------------------------
        ax = axes_trace[4]
        ax.plot(t, p["i_gaba"], color="teal", lw=1.6, label="Outward I_GABA")
        mask_q_gaba = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q_gaba], 0, p["i_gaba"][mask_q_gaba],
            color="teal", alpha=0.25, label=f"Q = {m['q_gaba_pC']:.4f} pC"
        )
        ax.plot(p["t_gaba_peak"], p["i_gaba_peak"], "o", color="teal", ms=6, zorder=5)

        # Feedback delay: Gemmule peak -> MC dendritic IPSP trough
        ax.axvline(p["t_gcgemm_epsp"], color="darkorange", ls="--", alpha=0.3, lw=1.2)
        ax.axvline(p["t_mcseg_ipsp"], color="blue", ls="--", alpha=0.4, lw=1.2)
        y_bar_gaba = p["i_gaba_peak"] * 0.4
        ax.annotate(
            "", xy=(p["t_mcseg_ipsp"], y_bar_gaba), xytext=(p["t_gcgemm_epsp"], y_bar_gaba),
            arrowprops=dict(arrowstyle="<->", color="purple", lw=1.6),
        )

        ax.set_ylabel("I_GABA (nA)", fontweight="bold")
        ax.set_title("5. Reciprocal GABAA synaptic current", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"gmax: {self.gabaa_params['gmax']:.4f} uS", "teal", True),
                (f"Peak I: {m['i_gaba_peak_nA']:.5f} nA", "teal", True),
                (f"Charge Q:\n  {m['q_gaba_pC']:.4f} pC", "teal", True),
                (f"dt_gemm_mcseg_ipsp:\n  {m['dt_gabaa_gcgemm_mcseg']:.2f} ms", "purple", True),
            ],
            edge_color="teal",
        )

        # -------------------------------------------------------------
        # 6. Gemmule Calcium Dynamics
        # -------------------------------------------------------------
        ax = axes_trace[5]
        cai_uM = p["cai_gemm"] * 1e3
        ax.plot(t, cai_uM, color="darkgoldenrod", lw=1.6, label="Gemmule [Ca2+]i")
        ax.axhline(p["cai_base"] * 1e3, color="gray", ls=":", lw=1.2)
        ax.plot(p["t_cai_peak"], p["cai_peak"] * 1e3, "o", color="darkgoldenrod", ms=6, zorder=5)
        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title("6. Postsynaptic gemmule calcium accumulation", fontsize=11, loc="left", fontweight="bold",
                     pad=8)
        ax.grid(True, alpha=0.3)

        render_colored_card(
            axes_text[5],
            [
                (f"Base: {p['cai_base'] * 1e3:.4f} uM", "gray", False),
                (f"Delta [Ca2+]i:\n  {m['delta_cai_uM']:.4f} uM", "darkgoldenrod", True),
            ],
            edge_color="darkgoldenrod",
        )

        # -------------------------------------------------------------
        # 7. GC Soma Potential & Somatic Transfer
        # -------------------------------------------------------------
        ax = axes_trace[6]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.6, label="GC Soma V")
        ax.axhline(p["v_gcsoma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_gcsoma_epsp"], p["v_gcsoma_epsp"], "o", color="navy", ms=6, zorder=5)

        ax.axvline(p["t_gcgemm_epsp"], color="darkorange", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcsoma_epsp"], color="navy", ls="--", alpha=0.5, lw=1.2)

        # Delay arrow: GC gemmule -> GC soma
        y_bar_gcsoma = p["v_gcsoma_base"] + (m["gc_soma_epsp_amp_mV"] * 0.4)
        ax.annotate(
            "", xy=(p["t_gcsoma_epsp"], y_bar_gcsoma), xytext=(p["t_gcgemm_epsp"], y_bar_gcsoma),
            arrowprops=dict(arrowstyle="<->", color="green", lw=1.6),
        )

        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("7. Postsynaptic GC cell somata potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)

        render_colored_card(
            axes_text[6],
            [
                (f"Base: {p['v_gcsoma_base']:.1f} mV", "gray", False),
                (f"EPSP Amp:\n  {m['gc_soma_epsp_amp_mV']:.4f} mV", "navy", True),
                (f"dt_gemm_soma:\n  {m['dt_ampa_gcgemm_gcsoma']:.2f} ms", "green", True),
            ],
            edge_color="navy",
        )

        # Enforce exact time window on shared x-axis
        axes_trace[6].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Coupled AMPA + GABAA Transmission | MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCAmpaGabaCharacterizer] Verification plot saved to: {save_path}")

    def measure_spike_train_transmission(
            self,
            stim_times: Optional[Sequence[float]] = None,
            stim_amps: Union[float, Sequence[float]] = 1.2,
            stim_dur: float = 3.0,
            sim_time: float = 320.0,
            mc_dend_pos: Optional[float] = None,
            gc_apic_pos: Optional[float] = None,
            ampa_gmax: Optional[float] = None,
            gabaa_gmax: Optional[float] = None,
            export_csv: bool = True,
            plot_verification: bool = True,
            filename_prefix: str = "mc_gc_spike_train_ampa_gaba",
    ) -> Dict[str, Any]:
        """
        Executes a repetitive presynaptic MC spike train transmission experiment
        measuring reciprocal GABA_A feedback inhibition.

        Default protocol:
            5 spikes, each 1.2 nA, starting at 50.0 ms in 25.0 ms intervals (40 Hz).

        Extracts strictly:
            - Presynaptic dendritic AP peaks per pulse
            - GABA_A peak current per pulse
            - Relative change in GABA_A current amplitude (1st vs last pulse)
            - Peak postsynaptic Ca2+ concentration after the spike train
            - Postsynaptic GC gemmule peak potential per pulse
            - Presynaptic MC lateral dendrite IPSP trough per pulse
            - Presynaptic MC soma IPSP trough per pulse
        """
        # 1. Resolve stimulus parameters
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

        # 2. Overrides
        if mc_dend_pos is not None:
            self.mc_dend_pos = mc_dend_pos
        if gc_apic_pos is not None:
            self.gc_apic_pos = gc_apic_pos
        if ampa_gmax is not None:
            self.ampa_params["gmax"] = ampa_gmax
        if gabaa_gmax is not None:
            self.gabaa_params["gmax"] = gabaa_gmax

        # 3. Setup cells, synapses, and recordings
        self.synapses.clear()
        self.stimuli.clear()
        self.recordings.clear()

        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # 4. Attach multiple IClamp pulses to MC
        for t_stim, amp in zip(stim_times, stim_amps):
            clamp = h.IClamp(self.mc_stim_seg)
            clamp.delay = t_stim
            clamp.dur = stim_dur
            clamp.amp = amp
            self.stimuli.append(clamp)

        # 5. Initialize & Simulate
        h.t = 0.0
        for sec in self.cell_a.all:
            for seg in sec:
                seg.v = self.mc_vinit
        for sec in self.cell_b.all:
            for seg in sec:
                seg.v = self.gc_vinit

        h.finitialize()
        h.continuerun(sim_time)

        # 6. Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt if hasattr(h, "dt") else (t[1] - t[0])
        v_mc_soma = np.array(self.recordings["v_mc_soma"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_gc_soma = np.array(self.recordings["v_gc_soma"])
        i_ampa = np.array(self.recordings["i_ampa"])
        i_gaba = np.array(self.recordings["i_gaba"])

        raw_cai = np.array(self.recordings.get("cai_gemm", []))
        cai_gemm = raw_cai if len(raw_cai) == len(t) else np.zeros_like(t)

        i_ampa_inward = -i_ampa
        # i_gaba is outward (positive in NEURON convention)

        # 7. Dissect per-spike intervals
        gaba_peaks_nA = []
        t_gaba_peaks = []
        gc_gemm_peaks_mV = []
        t_gc_gemm_peaks = []
        mc_syn_peaks_mV = []
        t_mc_syn_peaks = []
        mc_syn_troughs_mV = []
        t_mc_syn_troughs = []
        mc_soma_troughs_mV = []
        t_mc_soma_troughs = []

        for i in range(n_spikes):
            t_start = stim_times[i]
            t_end = stim_times[i + 1] if i + 1 < n_spikes else sim_time
            win_mask = (t >= t_start) & (t < t_end)
            win_indices = np.where(win_mask)[0]

            if len(win_indices) == 0:
                continue

            # Presynaptic MC dendrite AP peak
            idx_mc_ap = win_indices[np.argmax(v_mc_syn[win_mask])]
            mc_syn_peaks_mV.append(float(v_mc_syn[idx_mc_ap]))
            t_mc_syn_peaks.append(float(t[idx_mc_ap]))

            # Postsynaptic Gemmule potential peak
            idx_gemm = win_indices[np.argmax(v_gc_gemm[win_mask])]
            gc_gemm_peaks_mV.append(float(v_gc_gemm[idx_gemm]))
            t_gc_gemm_peaks.append(float(t[idx_gemm]))

            # GABAA outward current peak
            idx_gaba = win_indices[np.argmax(i_gaba[win_mask])]
            gaba_peaks_nA.append(float(i_gaba[idx_gaba]))
            t_gaba_peaks.append(float(t[idx_gaba]))

            # Feedback IPSP trough in MC dendrite
            post_ap_mask = (t >= t[idx_mc_ap]) & (t < t_end)
            post_ap_indices = np.where(post_ap_mask)[0]
            if len(post_ap_indices) > 0:
                idx_syn_ipsp = post_ap_indices[np.argmin(v_mc_syn[post_ap_mask])]
                idx_soma_ipsp = post_ap_indices[np.argmin(v_mc_soma[post_ap_mask])]
            else:
                idx_syn_ipsp = idx_mc_ap
                idx_soma_ipsp = idx_mc_ap

            mc_syn_troughs_mV.append(float(v_mc_syn[idx_syn_ipsp]))
            t_mc_syn_troughs.append(float(t[idx_syn_ipsp]))
            mc_soma_troughs_mV.append(float(v_mc_soma[idx_soma_ipsp]))
            t_mc_soma_troughs.append(float(t[idx_soma_ipsp]))

        # Peak Calcium after the full train
        post_stim_mask = t >= stim_times[0]
        post_indices = np.where(post_stim_mask)[0]
        if np.any(cai_gemm[post_stim_mask] > 0):
            idx_cai_max = post_indices[np.argmax(cai_gemm[post_stim_mask])]
            cai_peak_post_train_mM = float(cai_gemm[idx_cai_max])
            t_cai_peak = float(t[idx_cai_max])
        else:
            cai_peak_post_train_mM = 0.0
            t_cai_peak = stim_times[0]

        # Relative GABAA amplitude change: (Peak_last - Peak_first) / Peak_first
        gaba_first = gaba_peaks_nA[0] if len(gaba_peaks_nA) > 0 else 0.0
        gaba_last = gaba_peaks_nA[-1] if len(gaba_peaks_nA) > 0 else 0.0
        if gaba_first > 1e-6:
            rel_change_gaba = float((gaba_last - gaba_first) / gaba_first)
        else:
            rel_change_gaba = np.nan

        metrics = {
            "n_spikes": n_spikes,
            "stim_times": stim_times,
            "gaba_peaks_nA": gaba_peaks_nA,
            "gaba_rel_change_ratio": rel_change_gaba,
            "peak_cai_post_train_mM": cai_peak_post_train_mM,
            "peak_cai_post_train_uM": cai_peak_post_train_mM * 1e3,
            "gc_gemm_peaks_mV": gc_gemm_peaks_mV,
            "mc_syn_peaks_mV": mc_syn_peaks_mV,
            "mc_syn_troughs_mV": mc_syn_troughs_mV,
            "mc_soma_troughs_mV": mc_soma_troughs_mV,
        }

        eval_points = {
            "t": t,
            "stim_times": stim_times,
            "v_mc_soma": v_mc_soma,
            "v_mc_syn": v_mc_syn,
            "t_mc_syn_peaks": t_mc_syn_peaks,
            "mc_syn_peaks_mV": mc_syn_peaks_mV,
            "t_mc_syn_troughs": t_mc_syn_troughs,
            "mc_syn_troughs_mV": mc_syn_troughs_mV,
            "t_mc_soma_troughs": t_mc_soma_troughs,
            "mc_soma_troughs_mV": mc_soma_troughs_mV,
            "i_ampa_inward": i_ampa_inward,
            "i_gaba": i_gaba,
            "t_gaba_peaks": t_gaba_peaks,
            "gaba_peaks_nA": gaba_peaks_nA,
            "cai_gemm": cai_gemm,
            "t_cai_peak": t_cai_peak,
            "cai_peak_post_train_mM": cai_peak_post_train_mM,
            "v_gc_gemm": v_gc_gemm,
            "t_gc_gemm_peaks": t_gc_gemm_peaks,
            "gc_gemm_peaks_mV": gc_gemm_peaks_mV,
            "v_gc_soma": v_gc_soma,
        }

        # Terminal Summary
        sep = "=" * 70
        print("\n" + sep)
        print(
            f" SPIKE TRAIN RECIPROCAL TRANSMISSION ({n_spikes} pulses) [MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f})]")
        print(sep)
        print("  [GABA_A Current Peaks]")
        for idx, (tp, pk) in enumerate(zip(t_gaba_peaks, gaba_peaks_nA), 1):
            print(f"    • Spike {idx} (t={tp:.1f} ms) : {pk:.5f} nA")
        print(f"    • Relative GABA_A Change (Last vs 1st) : {rel_change_gaba * 100:+.2f}%")
        print("  [Gemmule Postsynaptic Calcium]")
        print(
            f"    • Peak [Ca2+]i Post-Train             : {cai_peak_post_train_mM * 1e3:.4f} uM (at t={t_cai_peak:.1f} ms)")
        print("  [MC Dendrite Feedback IPSP Troughs]")
        for idx, (tp, tr) in enumerate(zip(t_mc_syn_troughs, mc_syn_troughs_mV), 1):
            print(f"    • Spike {idx} Trough (t={tp:.1f} ms) : {tr:.2f} mV")
        print("  [Gemmule Membrane Potential Peaks]")
        for idx, (tp, pk) in enumerate(zip(t_gc_gemm_peaks, gc_gemm_peaks_mV), 1):
            print(f"    • Spike {idx} (t={tp:.1f} ms) : {pk:.2f} mV")
        print(sep + "\n")

        # CSV Export
        if export_csv:
            flat_rows = [
                {"Metric": "n_spikes", "Value": n_spikes},
                {"Metric": "gaba_rel_change_ratio", "Value": round(rel_change_gaba, 5)},
                {"Metric": "peak_cai_post_train_uM", "Value": round(cai_peak_post_train_mM * 1e3, 5)},
            ]
            for i, p in enumerate(gaba_peaks_nA, 1):
                flat_rows.append({"Metric": f"i_gaba_peak_spike_{i}_nA", "Value": round(p, 5)})
            for i, p in enumerate(mc_syn_troughs_mV, 1):
                flat_rows.append({"Metric": f"v_mc_syn_ipsp_trough_spike_{i}_mV", "Value": round(p, 3)})
            for i, p in enumerate(gc_gemm_peaks_mV, 1):
                flat_rows.append({"Metric": f"v_gc_gemm_peak_spike_{i}_mV", "Value": round(p, 3)})

            csv_path = self.save_dir / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
            print(f"[MCGCAmpaGabaCharacterizer] Spike train metrics exported to: {csv_path}")

        # Verification Plot
        if plot_verification:
            plot_path = self.save_dir / f"{filename_prefix}_verification_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.png"
            self._plot_spike_train_verification(eval_points, metrics, plot_path)

        return metrics

    def _plot_spike_train_verification(
            self,
            p: Dict[str, Any],
            m: Dict[str, Any],
            save_path: Path,
    ):
        """
        Renders a 6-panel verification figure for coupled reciprocal spike train transmission:
          1. MC lateral dendrite potential (evoked APs & feedback IPSP troughs)
          2. Postsynaptic AMPA inward current
          3. Reciprocal GABA_A outward current (consecutive peaks marked)
          4. Gemmule [Ca2+]i concentration (overall peak marked)
          5. Postsynaptic Gemmule body potential (peaks marked per spike)
          6. Postsynaptic GC soma potential
        """
        t = p["t"]
        t_stim_first = p["stim_times"][0]
        t_zoom_min = max(0.0, t_stim_first - 5.0)
        t_zoom_max = min(float(np.max(t)), p["stim_times"][-1] + 160.0)

        fig = plt.figure(figsize=(14, 17.5))
        gs = fig.add_gridspec(6, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.36)

        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(6)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(6)]

        for ax_t in axes_text:
            ax_t.axis("off")
        for i in range(5):
            axes_trace[i].sharex(axes_trace[5])

        def render_colored_card(ax_card, colored_lines: List[tuple], edge_color: str):
            card = FancyBboxPatch(
                (0.04, 0.05), 0.92, 0.90,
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
                    0.09, y_pos, line_text,
                    transform=ax_card.transAxes,
                    va="center", ha="left",
                    color=line_color,
                    fontweight="bold" if is_bold else "normal",
                    fontsize=8.5, family="monospace",
                    zorder=2,
                )

        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-1, 1))

        # -------------------------------------------------------------
        # 1. MC Lateral Dendrite Potential (APs and Feedback IPSPs)
        # -------------------------------------------------------------
        ax = axes_trace[0]
        ax.plot(t, p["v_mc_syn"], color="firebrick", lw=1.5, label=f"MC dend({self.mc_dend_pos:.1f})")
        for tp, vp in zip(p["t_mc_syn_peaks"], p["mc_syn_peaks_mV"]):
            ax.plot(tp, vp, "ro", ms=4.5, zorder=5)
        for tt, vt in zip(p["t_mc_syn_troughs"], p["mc_syn_troughs_mV"]):
            ax.plot(tt, vt, "bo", ms=4.5, zorder=5)

        for ts in p["stim_times"]:
            ax.axvline(ts, color="gray", ls=":", alpha=0.6, lw=1.0)

        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title("1. Mitral cell lateral dendrite spike train & feedback IPSP", fontsize=11, loc="left",
                     fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        card_lines_mc = [
            (f"Train: {m['n_spikes']} pulses", "firebrick", True),
            (f"Interval: 25.0 ms", "gray", False),
        ]
        for idx, tr in enumerate(m["mc_syn_troughs_mV"], 1):
            card_lines_mc.append((f"IPSP {idx}: {tr:.2f} mV", "blue", False))
        render_colored_card(axes_text[0], card_lines_mc, edge_color="firebrick")

        # -------------------------------------------------------------
        # 2. AMPA Synaptic Current
        # -------------------------------------------------------------
        ax = axes_trace[1]
        ax.plot(t, p["i_ampa_inward"], color="#1f77b4", lw=1.5, label="Inward I_AMPA")
        ax.set_ylabel("I_AMPA (nA)", fontweight="bold")
        ax.set_title("2. Postsynaptic AMPA current", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[1],
            [(f"gmax: {self.ampa_params['gmax']:.4f} uS", "#1f77b4", True)],
            edge_color="#1f77b4",
        )

        # -------------------------------------------------------------
        # 3. GABA_A Synaptic Current (Outward Feedback)
        # -------------------------------------------------------------
        ax = axes_trace[2]
        ax.plot(t, p["i_gaba"], color="teal", lw=1.5, label="Outward I_GABA")
        for idx, (tp, pk) in enumerate(zip(p["t_gaba_peaks"], p["gaba_peaks_nA"]), 1):
            ax.plot(tp, pk, "o", color="teal", ms=5, zorder=5)

        ax.set_ylabel("I_GABA (nA)", fontweight="bold")
        ax.set_title("3. Reciprocal GABAA current (consecutive peaks)", fontsize=11, loc="left", fontweight="bold",
                     pad=8)
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        gaba_card_lines = []
        for idx, pk in enumerate(m["gaba_peaks_nA"], 1):
            gaba_card_lines.append((f"Peak {idx}: {pk:.5f} nA", "teal", False))
        rel_chg = m["gaba_rel_change_ratio"]
        gaba_card_lines.append((f"Rel dI (L-1):\n  {rel_chg * 100:+.1f}%", "purple", True))
        render_colored_card(axes_text[2], gaba_card_lines, edge_color="teal")

        # -------------------------------------------------------------
        # 4. Gemmule Calcium Dynamics
        # -------------------------------------------------------------
        ax = axes_trace[3]
        cai_uM = p["cai_gemm"] * 1e3
        cai_peak_uM = p["cai_peak_post_train_mM"] * 1e3
        ax.plot(t, cai_uM, color="darkgoldenrod", lw=1.6, label="Gemmule [Ca2+]i")
        ax.plot(p["t_cai_peak"], cai_peak_uM, "o", color="darkgoldenrod", ms=6, zorder=5)

        ax.set_ylabel("[Ca2+]i (uM)", fontweight="bold")
        ax.set_title("4. Gemmule calcium accumulation", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[3],
            [
                (f"Peak [Ca2+]i:\n  {m['peak_cai_post_train_uM']:.4f} uM", "darkgoldenrod", True),
                (f"t_peak: {p['t_cai_peak']:.1f} ms", "darkgoldenrod", False),
            ],
            edge_color="darkgoldenrod",
        )

        # -------------------------------------------------------------
        # 5. GC Gemmule Potential
        # -------------------------------------------------------------
        ax = axes_trace[4]
        ax.plot(t, p["v_gc_gemm"], color="darkorange", lw=1.5, label=f"GC Gemmule({self.gc_apic_pos:.1f})")
        for tp, pk in zip(p["t_gc_gemm_peaks"], p["gc_gemm_peaks_mV"]):
            ax.plot(tp, pk, "o", color="darkorange", ms=5, zorder=5)

        ax.set_ylabel("GC Gemm (mV)", fontweight="bold")
        ax.set_title("5. Postsynaptic GC Gemmule body potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        gemm_card_lines = []
        for idx, pk in enumerate(m["gc_gemm_peaks_mV"], 1):
            gemm_card_lines.append((f"Peak {idx}: {pk:.2f} mV", "darkorange", False))
        render_colored_card(axes_text[4], gemm_card_lines, edge_color="darkorange")

        # -------------------------------------------------------------
        # 6. GC Soma Potential
        # -------------------------------------------------------------
        ax = axes_trace[5]
        ax.plot(t, p["v_gc_soma"], color="navy", lw=1.5, label="GC Soma V")
        ax.set_ylabel("GC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title("6. Postsynaptic GC somatic potential", fontsize=11, loc="left", fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[5],
            [(f"gabaa_gmax:\n  {self.gabaa_params['gmax']:.4f} uS", "navy", True)],
            edge_color="navy",
        )

        axes_trace[5].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"Coupled AMPA + GABAA Spike Train Transmission | MC dend({self.mc_dend_pos:.2f}) <-> GC gemm({self.gc_apic_pos:.2f})",
            fontsize=13, fontweight="bold", y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCAmpaGabaCharacterizer] Spike train verification plot saved to: {save_path}")


if __name__ == "__main__":
    mc_params = {
        "RM": 30e3,
        "Ra": 70,
        "cm": 1.2,
        "ScaleNP": 1.0,
        "ScaleKS": 1.0,
        "dend_L": 500,
        "dend_diam": 3.4,
        "dend_nseg": 17,
        "dend_gna_active": 30e-3,
    }

    gc_params = {
        "RM": 30e3,
        "Ra": 80,
        "cm": 2.0,
        "dend_gbar_nax": 20e-3,
        "dend_tau_cad": 120,
        "shaft_Ra": 800,
    }

    ampa_params = {
        "gmax": 2e-3,
        "thetasyn": 0.0,
        "sigma": 2.0,
    }

    gabaa_params = {
        "gmax": 0.0125*10,
        "e": -80.0,
        "alpha": 0.8,
        "beta": 0.0556,
        "thetasyn": -40.0,
        "sigma": 2.0,
        "ca_thresh": 0.0015,
        "ca_baseline": 0.0001,
    }

    char = MCGCAmpaGabaCharacterizer(
        save_dir="../../results/tests_results/synapse_tests/mc_gc_ampa_gaba",
        neuron_files_dir="../../src/nrn",
        envi_name="validation_env",
        mc_params=mc_params,
        gc_params=gc_params,
        ampa_params=ampa_params,
        gabaa_params=gabaa_params,
    )

    print("\n>>> RUNNING: Coupled Reciprocal Loop (AMPA + GABA_A) <<<")
    m_coupled = char.measure_coupled_transmission(
        mc_dend_pos=0.2,
        gc_apic_pos=0.6,
        ampa_gmax=ampa_params["gmax"],
        gabaa_gmax=gabaa_params["gmax"],
        stim_time=50.0,
        stim_amp=1.2,
        stim_dur=3.0,
        sim_time=250.0,
        export_csv=True,
        plot_verification=True,
        filename_prefix="coupled_ampa_gaba_loop",
    )

    print("\n>>> 2. RUNNING COUPLED SPIKE TRAIN TRANSMISSION <<<")
    train_times = [50.0, 100.0, 150.0, 200.0, 250.0]
    m_train = char.measure_spike_train_transmission(
        stim_times=train_times,
        stim_amps=1.2,
        stim_dur=3.0,
        sim_time=320.0,
        mc_dend_pos=0.3,
        gc_apic_pos=0.5,
        ampa_gmax=ampa_params["gmax"],
        gabaa_gmax=gabaa_params["gmax"],
        export_csv=True,
        plot_verification=True,
        filename_prefix="coupled_ampa_gaba_train_40Hz",
    )