import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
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


class MCGCGabaCharacterizer(BaseSynapseCharacterizer):
    """
    Validation characterizer for an isolated GC -> MC inhibitory GABA_A synapse
    mediated by gradGABA_Ca_V_kin (or gradGABA_Ca_kin).

    Presynaptic site : GC gemmule (vpre, capre)
    Postsynaptic site: MC lateral dendrite segment
    """

    def __init__(
        self,
        save_dir: Union[str, Path] = c.GABA_TEST_DIR,
        neuron_files_dir: Union[str, Path] = c.NRN_ENVI_PATH,
        envi_name: str = c.NRN_ENVI_NAME,
        syn_params: Optional[Dict[str, Any]] = c.GABA_PARAMS,
        mc_dend_pos: float = c.MC_DDT_POS,
        gc_apic_pos: float = c.GC_DDT_POS,
        stim_target: str = c.GABA_STIM_SEC,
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

        self.syn_params = dict(syn_params) if syn_params is not None else {}
        self.mc_dend_pos = float(mc_dend_pos)
        self.gc_apic_pos = float(gc_apic_pos)
        self.stim_target = stim_target.lower()

        self.mc_params = mc_params or {}
        self.gc_params = gc_params or {}
        self.mc_vinit = float(mc_vinit)
        self.gc_vinit = float(gc_vinit)

        # Internal target references
        self.mc_syn_seg = None
        self.gc_stim_seg = None
        self.gc_gemm_body = None

    # -------------------------------------------------------------------------
    # Network Assembly & Initialization
    # -------------------------------------------------------------------------
    def _build_cells(self):
        """Instantiates Mitral and Granule cells and attaches dynamic gemmule."""
        self.cell_a = Mitral(gid=0, **self.mc_params)
        self.cell_b = Granule(gid=1, **self.gc_params)

        # 1. Postsynaptic target: MC lateral dendrite segment
        mc_dend_sec = (
            self.cell_a.dends[0]
            if hasattr(self.cell_a, "dends") and len(self.cell_a.dends) > 0
            else self.cell_a.dend
        )
        self.mc_syn_seg = mc_dend_sec(self.mc_dend_pos)

        # 2. Presynaptic site: GC gemmule attached to GC apical dendrite
        self.gc_gemm_body = self.cell_b.add_gemmule(location=self.gc_apic_pos)

        # 3. GC stimulation site
        if self.stim_target in ("soma", "gc_soma"):
            self.gc_stim_seg = self.cell_b.soma(0.5)
        elif self.stim_target in ("gemm", "gc_gemm"):
            self.gc_stim_seg = self.gc_gemm_body(0.5)
        else:
            raise ValueError(
                f"Unknown stim_target '{self.stim_target}'. Must be 'gc_soma' or 'gc_gemm'."
            )

    def _build_synapses(self):
        """
        Builds gradGABA_Ca_V_kin on the MC lateral dendrite
        and wires pointers to presynaptic GC gemmule voltage and calcium.
        """
        gc_pre_seg = self.gc_gemm_body(0.5)

        s_gaba = h.gradGABA_Ca_V_kin(self.mc_syn_seg)
        h.setpointer(gc_pre_seg._ref_v, "vpre", s_gaba)

        # Connect calcium pointer if cai exists, else use dummy pointer
        if hasattr(gc_pre_seg, "_ref_cai"):
            h.setpointer(gc_pre_seg._ref_cai, "capre", s_gaba)
        else:
            h.setpointer(self.mc_syn_seg._ref_v, "capre", s_gaba)

        # Synaptic kinetics
        s_gaba.alpha = self.syn_params.get("alpha", 0.8)
        s_gaba.beta = self.syn_params.get("beta", 0.0556)
        s_gaba.thetasyn = self.syn_params.get("thetasyn", -40.0)
        s_gaba.sigma = self.syn_params.get("sigma", 2.0)
        s_gaba.e = self.syn_params.get("e", -80.0)

        # -------------------------------------------------------------
        # P_release Clamping vs Normal Calcium Dynamics Rule
        # -------------------------------------------------------------
        nominal_gmax = self.syn_params.get("gmax", 0.0125)
        p_fixed = self.syn_params.get("p_release_fixed", None)

        if p_fixed is not None:
            if not (0.0 <= p_fixed <= 1.0):
                raise ValueError("p_release_fixed must be between 0.0 and 1.0")

            if p_fixed == 0.0:
                # Force P_release = 0.0 by making ca_baseline unreachable
                s_gaba.ca_baseline = 1e9
                s_gaba.ca_thresh = 1e9
                s_gaba.gmax = nominal_gmax
            else:
                # Force P_release = 1.0 (ca_thresh breached unconditionally),
                # then scale gmax down to mathematically emulate fractional release.
                s_gaba.ca_baseline = -1e9
                s_gaba.ca_thresh = -1e9
                s_gaba.gmax = nominal_gmax * p_fixed
        else:
            # Normal dynamics: P_release calculated strictly from internal calcium
            s_gaba.ca_baseline = self.syn_params.get("ca_baseline", 0.0001)
            s_gaba.ca_thresh = self.syn_params.get("ca_thresh", 0.0015)
            s_gaba.gmax = nominal_gmax

        self.synapses = {"GABA": s_gaba}

    def _setup_recordings(self):
        """Attaches continuous Vector monitors."""
        gc_gemm = self.gc_gemm_body(0.5)
        self.recordings = {
            "t": h.Vector().record(h._ref_t),
            "v_gc_stim": h.Vector().record(self.gc_stim_seg._ref_v),
            "v_gc_gemm": h.Vector().record(gc_gemm._ref_v),
            "v_mc_syn": h.Vector().record(self.mc_syn_seg._ref_v),
            "v_mc_soma": h.Vector().record(self.cell_a.soma(0.5)._ref_v),
            "i_gaba": h.Vector().record(self.synapses["GABA"]._ref_i),
            "r_gaba": h.Vector().record(self.synapses["GABA"]._ref_R),
            "p_release": h.Vector().record(self.synapses["GABA"]._ref_P_release),
        }

    def _init_simulation(self):
        """Balances leak currents and initializes MC and GC at their respective V_init."""
        balance_and_initialize({
            self.cell_a: self.mc_vinit,
            self.cell_b: self.gc_vinit,
        })

    # -------------------------------------------------------------------------
    # Unitary Transmission Quantitative Characterization
    # -------------------------------------------------------------------------
    def measure_unitary_transmission(
        self,
        mc_dend_pos: Optional[float] = None,
        gc_apic_pos: Optional[float] = None,
        stim_time: float = c.GABA_STIM_DEL,
        stim_amp: float = c.GABA_STIM_AMP,
        stim_dur: float = c.GABA_STIM_DUR,
        sim_time: float = 160.0,
        p_release_fixed: Optional[float] = None,
        ca_thresh: Optional[float] = None,
        export_csv: bool = True,
        plot_verification: bool = True,
        filename_prefix: str = "gc_mc_gaba_unitary",
    ) -> Dict[str, Any]:
        """
        Quantitatively evaluates unitary GABA_A transmission evoked by a single GC AP.
        """
        if mc_dend_pos is not None:
            self.mc_dend_pos = float(mc_dend_pos)
        if gc_apic_pos is not None:
            self.gc_apic_pos = float(gc_apic_pos)

        if p_release_fixed is not None:
            self.syn_params["p_release_fixed"] = p_release_fixed
        elif ca_thresh is not None:
            self.syn_params["ca_thresh"] = ca_thresh
            self.syn_params.pop("p_release_fixed", None)

        self._apply_global_physics()
        self._build_cells()
        self._build_synapses()
        self._setup_recordings()

        # Stimulate Granule cell to evoke AP / depolarization
        self.stimuli.clear()
        clamp = h.IClamp(self.gc_stim_seg)
        clamp.delay = stim_time
        clamp.dur = stim_dur
        clamp.amp = stim_amp
        self.stimuli.append(clamp)

        self._init_simulation()
        h.continuerun(sim_time)

        # Extract recorded arrays
        t = np.array(self.recordings["t"])
        dt = h.dt
        v_gc_stim = np.array(self.recordings["v_gc_stim"])
        v_gc_gemm = np.array(self.recordings["v_gc_gemm"])
        v_mc_syn = np.array(self.recordings["v_mc_syn"])
        v_mc_soma = np.array(self.recordings["v_mc_soma"])
        i_gaba = np.array(self.recordings["i_gaba"])

        # Baseline calculations (1 ms prior to stimulus)
        base_idx = max(0, min(int((stim_time - 1.0) / dt), len(t) - 1))
        v_gc_stim_base = float(v_gc_stim[base_idx])
        v_gc_gemm_base = float(v_gc_gemm[base_idx])
        v_mc_syn_base = float(v_mc_syn[base_idx])
        v_mc_soma_base = float(v_mc_soma[base_idx])

        # Post-stimulus windowing
        stim_mask = t >= stim_time
        stim_indices = np.where(stim_mask)[0]

        # Presynaptic GC depolarization peaks
        idx_gc_stim_peak = stim_indices[np.argmax(v_gc_stim[stim_mask])]
        idx_gc_gemm_peak = stim_indices[np.argmax(v_gc_gemm[stim_mask])]
        v_gc_stim_peak = float(v_gc_stim[idx_gc_stim_peak])
        v_gc_gemm_peak = float(v_gc_gemm[idx_gc_gemm_peak])
        t_gcstimpeak = float(t[idx_gc_stim_peak])
        t_gcgemmpeak = float(t[idx_gc_gemm_peak])

        # Postsynaptic MC hyperpolarizing IPSP peaks (negative deflection / minimum)
        idx_mc_syn_peak = stim_indices[np.argmin(v_mc_syn[stim_mask])]
        idx_mc_soma_peak = stim_indices[np.argmin(v_mc_soma[stim_mask])]
        v_mc_syn_peak = float(v_mc_syn[idx_mc_syn_peak])
        v_mc_soma_peak = float(v_mc_soma[idx_mc_soma_peak])
        t_mcsynpeak = float(t[idx_mc_syn_peak])
        t_mcsomapeak = float(t[idx_mc_soma_peak])

        # Amplitudes
        gc_stim_ap_amp = v_gc_stim_peak - v_gc_stim_base
        gc_gemm_ap_amp = v_gc_gemm_peak - v_gc_gemm_base
        mc_syn_ipsp_amp = v_mc_syn_peak - v_mc_syn_base
        mc_soma_ipsp_amp = v_mc_soma_peak - v_mc_soma_base

        transfer_ratio = (
            abs(mc_soma_ipsp_amp) / abs(mc_syn_ipsp_amp)
            if abs(mc_syn_ipsp_amp) > 1e-4
            else 0.0
        )

        thetasyn = float(self.syn_params.get("thetasyn", -40.0))
        sigma = float(self.syn_params.get("sigma", 2.0))
        f_release_max = 1.0 / (1.0 + np.exp(-(v_gc_gemm_peak - thetasyn) / sigma))

        # Latencies
        dt_gcstimpeak_gcgemmpeak = t_gcgemmpeak - t_gcstimpeak
        dt_gcgemmpeak_mcsynpeak = t_mcsynpeak - t_gcgemmpeak
        dt_mcsynpeak_mcsomapeak = t_mcsomapeak - t_mcsynpeak
        dt_gcstimpeak_mcsomapeak = t_mcsomapeak - t_gcstimpeak

        # Synaptic Current (I_GABA: outward / positive in NEURON convention)
        idx_i_peak = stim_indices[np.argmax(i_gaba[stim_mask])]
        i_gaba_peak_nA = float(i_gaba[idx_i_peak])
        t_i_peak = float(t[idx_i_peak])

        # Charge transfer (Q = integral(I dt) in pC)
        q_gaba_pC = float(np.sum(np.maximum(0.0, i_gaba[stim_mask])) * dt)

        # 10% - 90% Rise Time
        i_10 = 0.10 * i_gaba_peak_nA
        i_90 = 0.90 * i_gaba_peak_nA
        pre_peak_indices = np.where((t <= t_i_peak) & (t >= stim_time))[0]

        t_10, t_90, rise_time_10_90 = np.nan, np.nan, np.nan
        if len(pre_peak_indices) > 0 and i_gaba_peak_nA > 1e-5:
            sub_t = t[pre_peak_indices]
            sub_i = i_gaba[pre_peak_indices]
            idx_10 = np.where(sub_i >= i_10)[0]
            idx_90 = np.where(sub_i >= i_90)[0]
            if len(idx_10) > 0 and len(idx_90) > 0:
                t_10 = float(sub_t[idx_10[0]])
                t_90 = float(sub_t[idx_90[0]])
                rise_time_10_90 = t_90 - t_10

        # Decay Time Constant (time from peak to 36.8% of peak)
        decay_target = i_gaba_peak_nA / np.e
        post_peak_indices = np.where(t >= t_i_peak)[0]
        t_decay, decay_tau = np.nan, np.nan
        if len(post_peak_indices) > 0 and i_gaba_peak_nA > 1e-5:
            sub_t_post = t[post_peak_indices]
            sub_i_post = i_gaba[post_peak_indices]
            decay_cross = np.where(sub_i_post <= decay_target)[0]
            if len(decay_cross) > 0:
                t_decay = float(sub_t_post[decay_cross[0]])
                decay_tau = t_decay - t_i_peak

        # Package Metrics
        metrics = {
            "mc_dend_pos": self.mc_dend_pos,
            "gc_apic_pos": self.gc_apic_pos,
            "gc_stim_ap_amp_mV": float(gc_stim_ap_amp),
            "gc_gemm_ap_amp_mV": float(gc_gemm_ap_amp),
            "f_release_max": float(f_release_max),
            "mc_syn_ipsp_amp_mV": float(mc_syn_ipsp_amp),
            "mc_soma_ipsp_amp_mV": float(mc_soma_ipsp_amp),
            "dend_to_soma_transfer_ratio": float(transfer_ratio),
            "i_gaba_peak_nA": float(i_gaba_peak_nA),
            "q_gaba_pC": float(q_gaba_pC),
            "i_gaba_rise_10_90_ms": float(rise_time_10_90),
            "i_gaba_decay_tau_ms": float(decay_tau),
            "dt_gcstimpeak_gcgemmpeak_ms": float(dt_gcstimpeak_gcgemmpeak),
            "dt_gcgemmpeak_mcsynpeak_ms": float(dt_gcgemmpeak_mcsynpeak),
            "dt_mcsynpeak_mcsomapeak_ms": float(dt_mcsynpeak_mcsomapeak),
            "dt_gcstimpeak_mcsomapeak_ms": float(dt_gcstimpeak_mcsomapeak),
        }

        eval_points = {
            "t": t,
            "v_gc_stim": v_gc_stim,
            "v_gc_gemm": v_gc_gemm,
            "v_mc_syn": v_mc_syn,
            "v_mc_soma": v_mc_soma,
            "i_gaba": i_gaba,
            "stim_time": stim_time,
            "v_gc_stim_base": v_gc_stim_base,
            "v_gc_gemm_base": v_gc_gemm_base,
            "v_mc_syn_base": v_mc_syn_base,
            "v_mc_soma_base": v_mc_soma_base,
            "t_gcstimpeak": t_gcstimpeak,
            "v_gc_stim_peak": v_gc_stim_peak,
            "t_gcgemmpeak": t_gcgemmpeak,
            "v_gc_gemm_peak": v_gc_gemm_peak,
            "t_mcsynpeak": t_mcsynpeak,
            "v_mc_syn_peak": v_mc_syn_peak,
            "t_mcsomapeak": t_mcsomapeak,
            "v_mc_soma_peak": v_mc_soma_peak,
            "t_i_peak": t_i_peak,
            "i_gaba_peak_nA": i_gaba_peak_nA,
            "t_10": t_10,
            "t_90": t_90,
            "i_10": i_10,
            "i_90": i_90,
            "t_decay": t_decay,
            "decay_target": decay_target,
        }

        # Terminal display
        print("\n" + "=" * 65)
        print(
            f" UNITARY GABA TRANSMISSION [GC gemm({self.gc_apic_pos:.2f}) -> MC dend({self.mc_dend_pos:.2f})]"
        )
        print("=" * 65)
        print("  [Presynaptic Activation & Release]")
        print(f"    • GC Stim AP Amplitude          : {metrics['gc_stim_ap_amp_mV']:.2f} mV")
        print(f"    • GC Gemmule AP Amplitude       : {metrics['gc_gemm_ap_amp_mV']:.2f} mV")
        print(f"    • gradGABA Release Drive F      : {metrics['f_release_max']:.4f}")
        print("  [Postsynaptic IPSPs & Propagation]")
        print(f"    • MC Dendrite IPSP Amplitude    : {metrics['mc_syn_ipsp_amp_mV']:.3f} mV")
        print(f"    • MC Soma IPSP Amplitude        : {metrics['mc_soma_ipsp_amp_mV']:.3f} mV")
        print(f"    • Dend-to-Soma Transfer Ratio   : {metrics['dend_to_soma_transfer_ratio']:.4f}")
        print("  [Synaptic Current & Kinetics]")
        print(f"    • Peak Outward Current (I_GABA) : {metrics['i_gaba_peak_nA']:.4f} nA")
        print(f"    • Total Charge Transferred (Q)  : {metrics['q_gaba_pC']:.4f} pC")
        print(f"    • 10-90% Rise Time              : {metrics['i_gaba_rise_10_90_ms']:.2f} ms")
        print(f"    • Decay Tau (1/e)               : {metrics['i_gaba_decay_tau_ms']:.2f} ms")
        print("  [Stage Delays]")
        print(f"    • dt_gcstimpeak_gcgemmpeak      : {metrics['dt_gcstimpeak_gcgemmpeak_ms']:.2f} ms")
        print(f"    • dt_gcgemmpeak_mcsynpeak       : {metrics['dt_gcgemmpeak_mcsynpeak_ms']:.2f} ms")
        print(f"    • dt_mcsynpeak_mcsomapeak       : {metrics['dt_mcsynpeak_mcsomapeak_ms']:.2f} ms")
        print(f"    • dt_gcstimpeak_mcsomapeak      : {metrics['dt_gcstimpeak_mcsomapeak_ms']:.2f} ms")
        print("=" * 65 + "\n")

        # Optional CSV export
        if export_csv:
            df_rows = [
                {"Metric": "gc_stim_ap_amp", "Value": round(metrics["gc_stim_ap_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "gc_gemm_ap_amp", "Value": round(metrics["gc_gemm_ap_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "f_release_max", "Value": round(metrics["f_release_max"], 4), "Unit": "Fraction"},
                {"Metric": "mc_syn_ipsp_amp", "Value": round(metrics["mc_syn_ipsp_amp_mV"], 3), "Unit": "mV"},
                {"Metric": "mc_soma_ipsp_amp", "Value": round(metrics["mc_soma_ipsp_amp_mV"], 3), "Unit": "mV"},
                {
                    "Metric": "dend_to_soma_transfer_ratio",
                    "Value": round(metrics["dend_to_soma_transfer_ratio"], 4),
                    "Unit": "Fraction",
                },
                {"Metric": "i_gaba_peak", "Value": round(metrics["i_gaba_peak_nA"], 4), "Unit": "nA"},
                {"Metric": "q_gaba", "Value": round(metrics["q_gaba_pC"], 4), "Unit": "pC"},
                {"Metric": "i_gaba_rise_10_90", "Value": round(metrics["i_gaba_rise_10_90_ms"], 3), "Unit": "ms"},
                {"Metric": "i_gaba_decay_tau", "Value": round(metrics["i_gaba_decay_tau_ms"], 3), "Unit": "ms"},
                {
                    "Metric": "dt_gcstimpeak_gcgemmpeak",
                    "Value": round(metrics["dt_gcstimpeak_gcgemmpeak_ms"], 3),
                    "Unit": "ms",
                },
                {
                    "Metric": "dt_gcgemmpeak_mcsynpeak",
                    "Value": round(metrics["dt_gcgemmpeak_mcsynpeak_ms"], 3),
                    "Unit": "ms",
                },
                {
                    "Metric": "dt_mcsynpeak_mcsomapeak",
                    "Value": round(metrics["dt_mcsynpeak_mcsomapeak_ms"], 3),
                    "Unit": "ms",
                },
                {
                    "Metric": "dt_gcstimpeak_mcsomapeak",
                    "Value": round(metrics["dt_gcstimpeak_mcsomapeak_ms"], 3),
                    "Unit": "ms",
                },
            ]
            csv_path = (
                self.save_dir
                / f"{filename_prefix}_dend{self.mc_dend_pos:.1f}_gemm{self.gc_apic_pos:.1f}.csv"
            )
            pd.DataFrame(df_rows).to_csv(csv_path, index=False)
            print(f"[MCGCGabaCharacterizer] Unitary metrics exported to: {csv_path}")

        # Verification figure
        if plot_verification:
            plot_path = (
                self.save_dir
                / f"{filename_prefix}_verification_gemm{self.gc_apic_pos:.1f}_dend{self.mc_dend_pos:.1f}.png"
            )
            self._plot_unitary_verification(eval_points, metrics, plot_path)

        return metrics

    def _plot_unitary_verification(
        self,
        p: Dict[str, Any],
        m: Dict[str, Any],
        save_path: Path,
    ):
        """
        Renders a 5-panel verification figure for unitary GABA_A transmission:
          1. Presynaptic GC stimulation site AP / depolarization
          2. Presynaptic GC gemmule head potential (v_pre)
          3. Outward GABA_A synaptic current (I_GABA)
          4. Postsynaptic MC lateral dendrite IPSP
          5. Postsynaptic MC soma IPSP and transfer

        Traces are on the LEFT (col 0, ratio 3.5), and metrics cards are on the RIGHT (col 1, ratio 1.3).
        """
        t = p["t"]
        t_stim = p["stim_time"]
        t_zoom_min = t_stim - 10.0
        t_zoom_max = t_stim + 100.0

        fig = plt.figure(figsize=(14, 14.0))
        gs = fig.add_gridspec(5, 2, width_ratios=[3.5, 1.3], wspace=0.08, hspace=0.34)

        axes_trace = [fig.add_subplot(gs[i, 0]) for i in range(5)]
        axes_text = [fig.add_subplot(gs[i, 1]) for i in range(5)]

        for ax_t in axes_text:
            ax_t.axis("off")

        for i in range(4):
            axes_trace[i].sharex(axes_trace[4])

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

        # 1. Presynaptic GC Stimulation Site Potential
        ax = axes_trace[0]
        ax.plot(t, p["v_gc_stim"], color="black", lw=1.6, label="GC Stim V")
        ax.axhline(
            p["v_gc_stim_base"],
            color="gray",
            ls=":",
            lw=1.2,
            label=f"Base: {p['v_gc_stim_base']:.1f} mV",
        )
        ax.plot(
            p["t_gcstimpeak"],
            p["v_gc_stim_peak"],
            "ro",
            ms=6,
            zorder=5,
            label=f"Peak: {p['v_gc_stim_peak']:.1f} mV",
        )

        ax.annotate(
            "",
            xy=(p["t_gcstimpeak"], p["v_gc_stim_peak"]),
            xytext=(p["t_gcstimpeak"], p["v_gc_stim_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )
        ax.axvline(p["t_gcstimpeak"], color="crimson", ls="--", alpha=0.5, lw=1.2)
        ax.set_ylabel("GC Stim (mV)", fontweight="bold")
        ax.set_title(
            "1. Granule cell AP / Depolarization",
            fontsize=11,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[0],
            [
                (f"Base: {p['v_gc_stim_base']:.1f} mV", "gray", False),
                (f"Peak: {p['v_gc_stim_peak']:.1f} mV", "red", True),
                (f"gc_stim_ap_amp:\n  {m['gc_stim_ap_amp_mV']:.1f} mV", "crimson", True),
            ],
            edge_color="crimson",
        )

        # 2. Presynaptic GC Gemmule Potential & dt_gcstimpeak_gcgemmpeak
        ax = axes_trace[1]
        ax.plot(
            t,
            p["v_gc_gemm"],
            color="darkorange",
            lw=1.6,
            label=f"GC Gemmule({self.gc_apic_pos:.1f})",
        )
        ax.axhline(p["v_gc_gemm_base"], color="gray", ls=":", lw=1.2)
        ax.plot(
            p["t_gcgemmpeak"],
            p["v_gc_gemm_peak"],
            "ro",
            ms=6,
            zorder=5,
            label=f"Peak: {p['v_gc_gemm_peak']:.1f} mV",
        )

        ax.annotate(
            "",
            xy=(p["t_gcgemmpeak"], p["v_gc_gemm_peak"]),
            xytext=(p["t_gcgemmpeak"], p["v_gc_gemm_base"]),
            arrowprops=dict(arrowstyle="<->", color="darkorange", lw=1.8),
        )

        ax.axvline(p["t_gcstimpeak"], color="black", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_gcgemmpeak"], color="darkorange", ls="--", alpha=0.5, lw=1.2)
        y_bar = p["v_gc_gemm_base"] + 10.0
        ax.annotate(
            "",
            xy=(p["t_gcgemmpeak"], y_bar),
            xytext=(p["t_gcstimpeak"], y_bar),
            arrowprops=dict(arrowstyle="<->", color="purple", lw=1.6),
        )
        ax.set_ylabel("GC Gemm V (mV)", fontweight="bold")
        ax.set_title(
            f"2. Granule cell gemmule head potential (v_pre, apic {self.gc_apic_pos:.1f})",
            fontsize=11,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[1],
            [
                (f"gc_gemm_ap_amp:\n  {m['gc_gemm_ap_amp_mV']:.1f} mV", "darkorange", True),
                (f"dt_gcstim_gemm:\n  {m['dt_gcstimpeak_gcgemmpeak_ms']:.2f} ms", "purple", True),
            ],
            edge_color="purple",
        )

        # 3. Outward Current (I_GABA), Charge Q, Rise & Decay
        ax = axes_trace[2]
        ax.plot(t, p["i_gaba"], color="teal", lw=1.6, label="Outward I_GABA")

        mask_q = (t >= t_stim) & (t <= t_zoom_max)
        ax.fill_between(
            t[mask_q],
            0,
            p["i_gaba"][mask_q],
            color="powderblue",
            alpha=0.4,
            label=f"Q = {m['q_gaba_pC']:.4f} pC",
        )

        ax.plot(p["t_i_peak"], p["i_gaba_peak_nA"], "mo", ms=6, zorder=5)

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

        ax.set_ylabel("I_GABA (nA)", fontweight="bold")
        ax.set_title("3. GABAA synaptic current", fontsize=11, loc="left", x=0.08, fontweight="bold", pad=8)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        formatter_gaba = ScalarFormatter(useMathText=True)
        formatter_gaba.set_scientific(True)
        formatter_gaba.set_powerlimits((-1, 1))
        ax.yaxis.set_major_formatter(formatter_gaba)

        render_colored_card(
            axes_text[2],
            [
                (f"i_gaba_peak:\n  {m['i_gaba_peak_nA']:.5f} nA", "teal", True),
                (f"Q_syn:\n  {m['q_gaba_pC']:.4f} pC", "powderblue", True),
                (f"Rise 10-90%:\n  {m['i_gaba_rise_10_90_ms']:.2f} ms", "teal", True),
                (f"tau_decay:\n  {m['i_gaba_decay_tau_ms']:.1f} ms", "darkorange", True),
            ],
            edge_color="teal",
        )

        # 4. MC Lateral Dendrite Potential & dt_gcgemmpeak_mcsynpeak
        ax = axes_trace[3]
        ax.plot(t, p["v_mc_syn"], color="crimson", lw=1.6, label=f"MC dend({self.mc_dend_pos:.1f})")
        ax.axhline(p["v_mc_syn_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsynpeak"], p["v_mc_syn_peak"], "o", color="crimson", ms=6, zorder=5)

        ax.annotate(
            "",
            xy=(p["t_mcsynpeak"], p["v_mc_syn_peak"]),
            xytext=(p["t_mcsynpeak"], p["v_mc_syn_base"]),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )

        ax.axvline(p["t_gcgemmpeak"], color="darkorange", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_mcsynpeak"], color="crimson", ls="--", alpha=0.5, lw=1.2)
        y_bar_syn = p["v_mc_syn_base"] + 0.3
        ax.annotate(
            "",
            xy=(p["t_mcsynpeak"], y_bar_syn),
            xytext=(p["t_gcgemmpeak"], y_bar_syn),
            arrowprops=dict(arrowstyle="<->", color="blue", lw=1.6),
        )

        ax.set_ylabel("MC Syn V (mV)", fontweight="bold")
        ax.set_title(
            f"4. Postsynaptic MC lateral dendrite IPSP (dend {self.mc_dend_pos:.1f})",
            fontsize=11,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[3],
            [
                (f"mc_syn_ipsp_amp:\n  {m['mc_syn_ipsp_amp_mV']:.3f} mV", "crimson", True),
                (f"dt_gemm_mcsyn:\n  {m['dt_gcgemmpeak_mcsynpeak_ms']:.2f} ms", "blue", True),
            ],
            edge_color="crimson",
        )

        # 5. MC Soma Potential, IPSP, & Delays
        ax = axes_trace[4]
        ax.plot(t, p["v_mc_soma"], color="navy", lw=1.6, label="MC Soma V")
        ax.axhline(p["v_mc_soma_base"], color="gray", ls=":", lw=1.2)
        ax.plot(p["t_mcsomapeak"], p["v_mc_soma_peak"], "o", color="navy", ms=6, zorder=5)

        ax.annotate(
            "",
            xy=(p["t_mcsomapeak"], p["v_mc_soma_peak"]),
            xytext=(p["t_mcsomapeak"], p["v_mc_soma_base"]),
            arrowprops=dict(arrowstyle="<->", color="navy", lw=1.8),
        )

        # dt_mcsynpeak_mcsomapeak
        ax.axvline(p["t_mcsynpeak"], color="crimson", ls="--", alpha=0.4, lw=1.2)
        ax.axvline(p["t_mcsomapeak"], color="navy", ls="--", alpha=0.5, lw=1.2)
        y_bar_mc = p["v_mc_soma_base"] + 0.3
        ax.annotate(
            "",
            xy=(p["t_mcsomapeak"], y_bar_mc),
            xytext=(p["t_mcsynpeak"], y_bar_mc),
            arrowprops=dict(arrowstyle="<->", color="green", lw=1.6),
        )

        # dt_gcstimpeak_mcsomapeak (Total transmission delay)
        y_bar_total = p["v_mc_soma_base"] - 0.4
        ax.axvline(p["t_gcstimpeak"], color="black", ls="--", alpha=0.3, lw=1.0)
        ax.annotate(
            "",
            xy=(p["t_mcsomapeak"], y_bar_total),
            xytext=(p["t_gcstimpeak"], y_bar_total),
            arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8),
        )

        ax.set_ylabel("MC Soma (mV)", fontweight="bold")
        ax.set_xlabel("Time (ms)", fontweight="bold")
        ax.set_title(
            "5. Postsynaptic Mitral cell somata potential",
            fontsize=11,
            loc="left",
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        render_colored_card(
            axes_text[4],
            [
                (f"mc_soma_ipsp_amp:\n  {m['mc_soma_ipsp_amp_mV']:.4f} mV", "navy", True),
                (f"transfer_ratio:\n  {m['dend_to_soma_transfer_ratio']:.4f}", "navy", False),
                (f"dt_syn_soma:\n  {m['dt_mcsynpeak_mcsomapeak_ms']:.2f} ms", "green", True),
                (f"dt_gcstim_mcsoma:\n  {m['dt_gcstimpeak_mcsomapeak_ms']:.2f} ms", "crimson", True),
            ],
            edge_color="navy",
        )

        axes_trace[4].set_xlim(t_zoom_min, t_zoom_max)

        plt.suptitle(
            f"GABAA transmission validation | GC gemm({self.gc_apic_pos:.2f}) -> MC dend({self.mc_dend_pos:.2f})",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )

        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[MCGCGabaCharacterizer] Verification plot saved to: {save_path}")

    def plot_graded_response(
        self,
        v_post: float = c.MC_TARGET_VREST,
        v_pre_range: tuple = (-80.0, 30.0),
        p_release_fixed: float = 1.0,
        n_points: int = 1000,
        filename: str = "gaba_graded_static.png",
        save_plot: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Calculates and plots the steady-state graded GABA_A activation curves:
          - Left Axis (Teal solid): Outward synaptic current I_syn (nA)
          - Right Axis (Forest Green dashed): Receptor gating variable R (0 to 1)
          - Vertical Dotted Line: Presynaptic activation threshold (thetasyn)
        """
        thetasyn = float(self.syn_params.get("thetasyn", -40.0))
        sigma = float(self.syn_params.get("sigma", 2.0))
        gmax = float(self.syn_params.get("gmax", 0.0125))
        alpha = float(self.syn_params.get("alpha", 0.8))
        beta = float(self.syn_params.get("beta", 0.0556))
        e_rev = float(self.syn_params.get("e", -80.0))

        v_pre = np.linspace(v_pre_range[0], v_pre_range[1], n_points)
        f_vpre = 1.0 / (1.0 + np.exp(-(v_pre - thetasyn) / sigma))
        r_inf = (alpha * f_vpre) / (alpha * f_vpre + beta)

        i_syn = gmax * r_inf * p_release_fixed * (v_post - e_rev)

        fig, ax1 = plt.subplots(figsize=(8.5, 5), dpi=200)

        color_i = "teal"
        ax1.plot(v_pre, i_syn, color=color_i, lw=2.0, label="I_syn (nA)")
        ax1.set_xlabel("V_pre (mV)", fontsize=11)
        ax1.set_ylabel("Outward I_syn (nA)", color=color_i, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color_i)
        ax1.grid(True, color="lightgray", linestyle="-", alpha=0.5)

        ax2 = ax1.twinx()
        color_r = "forestgreen"
        ax2.plot(v_pre, r_inf, color=color_r, lw=1.8, linestyle="--", label="Gating R")
        ax2.set_ylabel("Gating R", color=color_r, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=color_r)
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(False)

        ax1.axvline(thetasyn, color="black", linestyle=":", lw=1.5, label=f"theta = {thetasyn:.1f} mV")

        plt.title(
            f"Graded GABA_A synapse response: theta={thetasyn:g} mV, sigma={sigma:g} mV, "
            f"v_post={v_post:g} mV, P_rel={p_release_fixed:g}",
            fontsize=12,
            pad=10,
        )

        plt.tight_layout()

        if save_plot:
            out_path = self.save_dir / filename
            plt.savefig(out_path, dpi=200)
            plt.close()
            print(f"[MCGCGabaCharacterizer] Graded response curve saved to: {out_path}")

        return {
            "v_pre": v_pre,
            "r_inf": r_inf,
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
            "v_gc_stim": None,
            "positions": list(positions),
            "gc_gemm_traces": {},
            "mc_syn_traces": {},
            "mc_soma_traces": {},
        }

        prefix = "dend" if sweep_target == "MC" else "gemm"
        p_fixed = self.syn_params.get("p_release_fixed", "Dynamic Ca")
        print(
            f"[MCGCGabaCharacterizer] Running {sweep_target} sweep (P_rel={p_fixed}) over {len(positions)} positions..."
        )

        for idx, pos in enumerate(positions):
            if sweep_target == "MC":
                self.mc_dend_pos = float(pos)
            else:
                self.gc_apic_pos = float(pos)

            self._apply_global_physics()
            self._build_cells()
            self._build_synapses()
            self._setup_recordings()

            # Presynaptic injection into GC
            self.stimuli.clear()
            clamp = h.IClamp(self.gc_stim_seg)
            clamp.delay = stim_time
            clamp.dur = stim_dur
            clamp.amp = stim_amp
            self.stimuli.append(clamp)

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
                sweep_results["v_gc_stim"] = np.array(self.recordings["v_gc_stim"])

            sweep_results["gc_gemm_traces"][pos_label] = np.array(self.recordings["v_gc_gemm"])
            sweep_results["mc_syn_traces"][pos_label] = np.array(self.recordings["v_mc_syn"])
            sweep_results["mc_soma_traces"][pos_label] = np.array(self.recordings["v_mc_soma"])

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

        color_palette = pcolors.sample_colorscale("Viridis", np.linspace(0, 0.9, num_pos))

        if sweep_target == "MC":
            row3_title = f"Granule Cell Gemmule Potential (v_pre fixed at GC apic {self.gc_apic_pos:.1f})"
            row4_title = "Mitral Cell Dendrite IPSP across Lateral Dendrite Positions (v_post)"
            main_title = (
                f"GC-MC GABA_A Spatial Attenuation Sweep "
                f"(Sweep: MC Lateral Dendrite | Fixed GC Gemmule: {self.gc_apic_pos:.1f})"
            )
        else:
            row3_title = "Granule Cell Gemmule Potential across Apical Positions (v_pre)"
            row4_title = f"Mitral Cell Dendrite IPSP (v_post fixed at MC dend {self.mc_dend_pos:.1f})"
            main_title = (
                f"GC-MC GABA_A Spatial Attenuation Sweep "
                f"(Sweep: GC Gemmule Position | Fixed MC Dendrite: {self.mc_dend_pos:.1f})"
            )

        fig = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=[
                f"Injected Current Pulse into GC ({amp} nA, {dur} ms)",
                f"Granule Cell Soma Potential ({self.stim_target})",
                row3_title,
                row4_title,
                "Mitral Cell Somatic IPSP Response (v_mc_soma)",
            ],
        )

        added_groups = set()

        stim_group = "Stimulus & GC Soma"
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
                y=sweep_results["v_gc_stim"],
                mode="lines",
                name="GC Soma",
                legendgroup=stim_group,
                legendgrouptitle_text=stim_group if stim_group not in added_groups else None,
                line=dict(color="black", width=2.0),
                visible=True,
                showlegend=True,
            ),
            row=2,
            col=1,
        )

        for idx, pos in enumerate(positions):
            pos_label = f"{prefix}({pos:.1f})"
            legend_group = f"Distance_{pos_label}"
            cell_color = color_palette[idx]
            group_title = f"{sweep_target} {pos_label}"

            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=sweep_results["gc_gemm_traces"][pos_label],
                    mode="lines",
                    name="v_pre (GC gemm)",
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

            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=sweep_results["mc_syn_traces"][pos_label],
                    mode="lines",
                    name="v_post (MC dend)",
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

            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=sweep_results["mc_soma_traces"][pos_label],
                    mode="lines",
                    name="v_mc_soma",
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
            "Current (nA)",
            "Voltage (mV)",
            "Voltage (mV)",
            "Voltage (mV)",
            "Voltage (mV)",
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
        print(f"[MCGCGabaCharacterizer] Interactive sweep saved to: {out_file}")

    # -------------------------------------------------------------------------
    # Protocol: MC Lateral Dendrite Distance Sweep
    # -------------------------------------------------------------------------
    def run_mc_spatial_attenuation_sweep(
        self,
        mc_positions: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        stim_time: float = c.GABA_STIM_DEL,
        stim_amp: float = c.GABA_STIM_AMP,
        stim_dur: float = c.GABA_STIM_DUR,
        sim_time: float = 200.0,
        p_release_fixed: Optional[float] = None,
        filename: str = "gc_mc_gaba_mc_dend_sweep.html",
    ) -> Dict[str, Any]:
        """Sweeps MC lateral dendrite synapse positions with GC gemmule position held constant."""
        if p_release_fixed is not None:
            self.syn_params["p_release_fixed"] = p_release_fixed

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
    # Protocol: GC Gemmule Distance Sweep
    # -------------------------------------------------------------------------
    def run_gc_spatial_attenuation_sweep(
        self,
        gc_positions: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        stim_time: float = c.GABA_STIM_DEL,
        stim_amp: float = c.GABA_STIM_AMP,
        stim_dur: float = c.GABA_STIM_DUR,
        sim_time: float = 200.0,
        p_release_fixed: Optional[float] = None,
        filename: str = "gc_mc_gaba_gc_gemm_sweep.html",
    ) -> Dict[str, Any]:
        """Sweeps GC gemmule attachment positions with MC lateral dendrite synapse position held constant."""
        if p_release_fixed is not None:
            self.syn_params["p_release_fixed"] = p_release_fixed

        return self._execute_sweep_protocol(
            sweep_target="GC",
            positions=gc_positions,
            stim_time=stim_time,
            stim_amp=stim_amp,
            stim_dur=stim_dur,
            sim_time=sim_time,
            filename=filename,
        )

    def plot_calcium_release_curve(
        self,
        v_post: float = c.MC_TARGET_VREST,
        v_pre: float = 0.0,
        ca_range_mM: tuple = (0.0, 0.003),
        n_points: int = 1000,
        filename: str = "gaba_calcium_transfer.png",
        save_plot: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Calculates and plots the piecewise linear calcium-dependence curve:
          - Left Axis (Teal solid): Outward synaptic current I_syn (nA)
          - Right Axis (Gray dashed): Calcium release factor P_release (0 to 1)
          - Vertical Dotted Lines: ca_baseline and ca_thresh bounds
        """
        thetasyn = float(self.syn_params.get("thetasyn", -40.0))
        sigma = float(self.syn_params.get("sigma", 2.0))
        gmax = float(self.syn_params.get("gmax", 0.0125))
        alpha = float(self.syn_params.get("alpha", 0.8))
        beta = float(self.syn_params.get("beta", 0.0556))
        e_rev = float(self.syn_params.get("e", -80.0))
        ca_base = float(self.syn_params.get("ca_baseline", 0.0001))
        ca_thresh = float(self.syn_params.get("ca_thresh", 0.0015))

        f_vpre = 1.0 / (1.0 + np.exp(-(v_pre - thetasyn) / sigma))
        r_inf = (alpha * f_vpre) / (alpha * f_vpre + beta)

        ca_arr = np.linspace(ca_range_mM[0], ca_range_mM[1], n_points)
        p_rel = np.zeros_like(ca_arr)

        for i, ca in enumerate(ca_arr):
            if ca <= ca_base:
                p_rel[i] = 0.0
            elif ca >= ca_thresh:
                p_rel[i] = 1.0
            else:
                p_rel[i] = (ca - ca_base) / (ca_thresh - ca_base)

        i_syn = gmax * r_inf * p_rel * (v_post - e_rev)

        fig, ax1 = plt.subplots(figsize=(8.5, 5), dpi=200)

        color_i = "teal"
        ax1.plot(ca_arr * 1e3, i_syn, color=color_i, lw=2.0, label=f"I_syn (at V_pre={v_pre}mV)")
        ax1.set_xlabel("Presynaptic [Ca2+]i (µM)", fontsize=11)
        ax1.set_ylabel("Outward I_syn (nA)", color=color_i, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color_i)
        ax1.grid(True, color="lightgray", linestyle="-", alpha=0.5)

        ax2 = ax1.twinx()
        color_p = "dimgray"
        ax2.plot(ca_arr * 1e3, p_rel, color=color_p, lw=1.8, linestyle="--", label="P_release")
        ax2.set_ylabel("Release Factor P", color=color_p, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=color_p)
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(False)

        ax1.axvline(ca_base * 1e3, color="black", linestyle=":", lw=1.5, label=f"Baseline = {ca_base * 1e3:.2f} µM")
        ax1.axvline(
            ca_thresh * 1e3,
            color="firebrick",
            linestyle=":",
            lw=1.5,
            label=f"Saturation = {ca_thresh * 1e3:.2f} µM",
        )

        plt.title(
            f"Calcium-Dependent GABA Release: baseline={ca_base * 1e3:g} µM, thresh={ca_thresh * 1e3:g} µM",
            fontsize=12,
            pad=10,
        )

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower right", fontsize=9)

        plt.tight_layout()

        if save_plot:
            out_path = self.save_dir / filename
            plt.savefig(out_path, dpi=200)
            plt.close()
            print(f"[MCGCGabaCharacterizer] Calcium transfer curve saved to: {out_path}")

        return {
            "ca_mM": ca_arr,
            "p_release": p_rel,
            "i_syn": i_syn,
        }

    def run(
        self,
        stim_times: List[float],
        stim_amps: Union[float, List[float]] = c.GABA_STIM_AMP,
        stim_dur: float = c.GABA_STIM_DUR,
        sim_time: float = 350.0,
        p_release_fixed: Optional[float] = 1.0,
        filename: str = "gc_mc_gaba_train.png",
    ) -> Dict[str, np.ndarray]:
        """
        Runs multi-pulse GC stimulation simulation and generates a 5-panel static
        matplotlib diagnostic plot matching AMPA characterizer style.
        """
        if p_release_fixed is not None:
            self.syn_params["p_release_fixed"] = p_release_fixed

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
            clamp = h.IClamp(self.gc_stim_seg)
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
        """
        Generates a 5-panel static diagnostic figure showing:
          1. Injected current pulses into GC
          2. Presynaptic GC soma / stim site potential
          3. Presynaptic GC gemmule head potential
          4. Postsynaptic MC lateral dendrite IPSP potential
          5. Postsynaptic MC soma potential
        """
        t = data["t"]
        i_inj = np.zeros_like(t)
        for t_onset, amp in zip(stim_times, stim_amps):
            mask = (t >= t_onset) & (t <= (t_onset + stim_dur))
            i_inj[mask] += amp

        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

        axes[0].plot(t, i_inj, color="darkmagenta", lw=1.5)
        axes[0].set_ylabel("I_inj (nA)", fontweight="bold")
        p_rel_str = f"P_rel: {self.syn_params.get('p_release_fixed', 'Dynamic')}"
        axes[0].set_title(
            f"GC-MC GABA_A Synapse | Stim: GC {self.stim_target} | "
            f"Syn: GC gemm({self.gc_apic_pos}) -> MC dend({self.mc_dend_pos}) | {p_rel_str}",
            fontsize=11,
        )
        axes[0].grid(True, linestyle=":", alpha=0.6)

        axes[1].plot(t, data["v_gc_stim"], color="black", lw=1.5)
        axes[1].set_ylabel("GC Stim V (mV)", fontweight="bold")
        axes[1].grid(True, linestyle=":", alpha=0.6)

        axes[2].plot(t, data["v_gc_gemm"], color="darkorange", lw=1.5)
        axes[2].set_ylabel("GC Gemm V (mV)", fontweight="bold")
        axes[2].grid(True, linestyle=":", alpha=0.6)

        axes[3].plot(t, data["v_mc_syn"], color="crimson", lw=1.5)
        axes[3].set_ylabel("MC Syn V (mV)", fontweight="bold")
        axes[3].grid(True, linestyle=":", alpha=0.6)

        axes[4].plot(t, data["v_mc_soma"], color="navy", lw=1.5)
        axes[4].set_ylabel("MC Soma V (mV)", fontweight="bold")
        axes[4].set_xlabel("Time (ms)", fontweight="bold")
        axes[4].grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        plt.savefig(save_path, dpi=180)
        plt.close()
        print(f"[MCGCGabaCharacterizer] Static train plot exported to: {save_path}")


def execute_GABA_evaluation():
    char = MCGCGabaCharacterizer(
        save_dir=c.GABA_TEST_DIR,
        neuron_files_dir=c.NRN_ENVI_PATH,
        envi_name=c.NRN_ENVI_NAME,
        syn_params=c.GABA_PARAMS,
        mc_dend_pos=c.MC_DDT_POS,
        gc_apic_pos=c.GC_DDT_POS,
        stim_target=c.GABA_STIM_SEC,
        mc_params=c.MC_PARAMS,
        gc_params=c.GC_PARAMS,
        mc_vinit=c.MC_TARGET_VREST,
        gc_vinit=c.GC_TARGET_VREST,
    )

    p_levels = [1.0, 0.5, 0.1]
    results_summary = {}

    for p in p_levels:
        print(f"\n>>> Running GABA Unitary Transmission with P_release = {p:.1f} <<<")
        m = char.measure_unitary_transmission(
            stim_time=c.GABA_STIM_DEL,
            stim_amp=c.GABA_STIM_AMP,
            stim_dur=c.GABA_STIM_DUR,
            sim_time=160.0,
            p_release_fixed=p,
            export_csv=True,
            plot_verification=True,
            filename_prefix=f"gc_mc_gaba_unitary_P{int(p * 100)}",
        )
        results_summary[p] = m

    print("\n" + "=" * 65)
    print(" P_RELEASE SCALING COMPARISON")
    print("=" * 65)
    for p, res in results_summary.items():
        print(
            f"  P_release = {p:.1f} | Peak I_GABA: {res['i_gaba_peak_nA']:.5f} nA | "
            f"MC Dend IPSP: {res['mc_syn_ipsp_amp_mV']:.3f} mV | MC Soma IPSP: {res['mc_soma_ipsp_amp_mV']:.4f} mV"
        )
    print("=" * 65 + "\n")

    graded_data = char.plot_graded_response(
        v_post=c.MC_TARGET_VREST,
        v_pre_range=(-80.0, 30.0),
        p_release_fixed=1.0,
        filename="gaba_graded_static.png",
    )

    char.run_mc_spatial_attenuation_sweep(
        mc_positions=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        stim_time=c.GABA_STIM_DEL,
        stim_amp=c.GABA_STIM_AMP,
        stim_dur=c.GABA_STIM_DUR,
        sim_time=200.0,
        p_release_fixed=1.0,
        filename="gaba_mc_loc_sweep.html",
    )

    char.run_gc_spatial_attenuation_sweep(
        gc_positions=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        stim_time=c.GABA_STIM_DEL,
        stim_amp=c.GABA_STIM_AMP,
        stim_dur=c.GABA_STIM_DUR,
        sim_time=200.0,
        p_release_fixed=1.0,
        filename="gaba_gc_loc_sweep.html",
    )

    ca_data = char.plot_calcium_release_curve(
        v_post=c.MC_TARGET_VREST,
        v_pre=0.0,
        ca_range_mM=(0.0, 0.003),
        filename="gaba_calcium_transfer_static.png",
    )

    print("\n>>> RUNNING 5-SPIKE TRAIN PROTOCOL IN GC <<<")
    train_results = char.run(
        stim_times=[50.0, 100.0, 150.0, 200.0, 250.0],
        stim_amps=c.GABA_STIM_AMP,
        stim_dur=c.GABA_STIM_DUR,
        sim_time=350.0,
        p_release_fixed=1.0,
        filename="gc_mc_gaba_5spike_train.png",
    )


if __name__ == "__main__":
    execute_GABA_evaluation()