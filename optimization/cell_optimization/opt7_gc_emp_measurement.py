from pathlib import Path
import efel
from neuron import h
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import optimization_config as c
from opt0_setup_helpers import setup_neuron_environment
import opt2_empirical_measurement as emp
from src.model.mod00_cells.GC import Granule


def measure_gc_empirical_properties(
    param_dict: dict,
    v_rest: float = -71.2,
    visualize: bool = False,
    save_html: str = "granule_evaluation_interactive.html",
) -> dict:
    """Extracts electrophysiological properties for Granule cells matching GC_target_val."""
    efel.reset()
    efel.set_setting("DerivativeThreshold", 20.0)

    cell = Granule(gid=0, **param_dict)

    # Load protocol parameters from config with safe GC fallbacks
    stim_start = getattr(c, "GC_STIM_START", 300.0)
    stim_dur = getattr(c, "GC_STIM_DUR", 1000.0)
    stim_end = stim_start + stim_dur
    post_stim_dur = getattr(c, "GC_POST_STIM_DUR", 200.0)
    stim_curr = getattr(c, "GC_STIM_CURR", -0.005)  # -5 pA for ~600 MOhm Rin

    results = {}
    traces = {"fi_traces": []}

    try:
        # ---------------------------------------------------------------------
        # Protocol A: Passive Properties (-5 pA / -0.005 nA for 1000 ms)
        # ---------------------------------------------------------------------
        t_pass, v_pass = emp._run_clamp(
            cell,
            amp_nA=stim_curr,
            delay_ms=stim_start,
            dur_ms=stim_dur,
            v_rest=v_rest,
            post_stim_ms=post_stim_dur,
        )
        traces["t_pass"], traces["v_pass"] = t_pass, v_pass
        traces["stim_curr_pA"] = stim_curr * 1000.0

        trace_pass = {
            "T": t_pass,
            "V": v_pass,
            "stim_start": [stim_start],
            "stim_end": [stim_end],
            "stimulus_current": [stim_curr],
        }

        results["v_rest"] = emp._get_efel_feature(trace_pass, "voltage_base")
        results["r_in"] = emp._get_efel_feature(
            trace_pass, "ohmic_input_resistance"
        )
        results["tau_m"] = emp._get_efel_feature(trace_pass, "time_constant")

        if np.isnan(results["r_in"]) or results["r_in"] <= 0:
            raise RuntimeError("Passive resistance calculation failed.")

        results["c_m"] = (
            (results["tau_m"] / results["r_in"]) * 1000.0
            if results["r_in"] > 0
            else np.nan
        )

        # ---------------------------------------------------------------------
        # Protocol B: Rheobase Search & Isolated Single-AP Protocol
        # ---------------------------------------------------------------------
        rheobase_nA = None
        raw_del_rheo = None

        rheo_min = getattr(c, "GC_RHEO_MIN_CURR", 0.010)  # 10 pA
        rheo_max = getattr(c, "GC_RHEO_MAX_CURR", 0.125)  # 120 pA
        rheo_step = getattr(c, "GC_RHEO_STEP", 0.005)     # 5 pA steps

        for test_amp in np.arange(rheo_min, rheo_max, rheo_step):
            t_tmp, v_tmp = emp._run_clamp(
                cell,
                amp_nA=test_amp,
                delay_ms=stim_start,
                dur_ms=stim_dur,
                v_rest=v_rest,
                post_stim_ms=post_stim_dur,
            )

            # 1. FAIL-FAST: Reject cells that spontaneously fire before stimulus onset
            pre_stim_mask = t_tmp < stim_start
            if len(v_tmp[pre_stim_mask]) > 0 and np.max(v_tmp[pre_stim_mask]) > -10.0:
                raise RuntimeError("Pathological variant: Cell is spontaneously firing before stimulus.")

            trace_test = {
                "T": t_tmp,
                "V": v_tmp,
                "stim_start": [stim_start],
                "stim_end": [stim_end],
            }

            spikes = emp._get_efel_feature(trace_test, "Spikecount")

            if not np.isnan(spikes) and spikes > 0:
                efel_del = emp._get_efel_feature(trace_test, "time_to_first_spike")

                # 2. STRICT WINDOWING: Ensure delay is positive and within stimulus pulse
                if not np.isnan(efel_del) and 0 < efel_del <= stim_dur:
                    rheobase_nA = test_amp
                    raw_del_rheo = float(efel_del)
                    break
                else:
                    # Fallback: manually extract peak within the stimulus window
                    stim_mask = (t_tmp >= stim_start) & (t_tmp <= stim_end)
                    v_stim = v_tmp[stim_mask]
                    t_stim = t_tmp[stim_mask]

                    if len(v_stim) > 0 and np.max(v_stim) > -10.0:
                        peak_idx = np.argmax(v_stim)
                        rheobase_nA = test_amp
                        raw_del_rheo = float(t_stim[peak_idx] - stim_start)
                        break

        if rheobase_nA is None or raw_del_rheo is None:
            raise RuntimeError("Rheobase not detected or cell exhibits pathological firing.")

        results["i_rheobase"] = rheobase_nA * 1000.0
        results["del_theobase"] = raw_del_rheo
        results["del_rheobase"] = raw_del_rheo  # Alias for backward compatibility

        # ---------------------------------------------------------------------
        # AP MEASUREMENTS (Isolated Action Potential)
        # ---------------------------------------------------------------------
        post_rheo_stim = getattr(c, "GC_AP_POST_RHEO_STIM", 5.0)
        dur_isolated_ms = min(
            float(raw_del_rheo + post_rheo_stim),
            float(stim_dur)
        )

        t_act, v_act = emp._run_clamp(
            cell,
            amp_nA=rheobase_nA,
            delay_ms=stim_start,
            dur_ms=dur_isolated_ms,
            v_rest=v_rest,
            post_stim_ms=post_stim_dur,
        )

        traces["t_act"], traces["v_act"] = t_act, v_act
        traces["dur_isolated_ms"] = dur_isolated_ms

        trace_act = {
            "T": t_act,
            "V": v_act,
            "stim_start": [stim_start],
            "stim_end": [stim_start + dur_isolated_ms],
        }

        # Safely extract AP waveform features
        results["v_thresh"] = emp._get_efel_feature(trace_act, "AP_begin_voltage")
        results["v_ap"] = emp._get_efel_feature(trace_act, "maximum_voltage")
        results["gain_ap_rise"] = emp._get_efel_feature(trace_act, "AP_rise_rate")

        raw_fall = emp._get_efel_feature(trace_act, "AP_fall_rate")
        # Ensure fall rate carries the expected negative sign
        results["gain_ap_fall"] = -abs(raw_fall) if not np.isnan(raw_fall) else np.nan

        # Peak and Threshold Timings for Visualizer
        peak_times = efel.get_feature_values([trace_act], ["peak_time"])[0].get("peak_time") or []
        results["t_peak_ms"] = peak_times[0] if len(peak_times) > 0 else np.nan

        thresh_times = efel.get_feature_values([trace_act], ["AP_begin_time"])[0].get("AP_begin_time") or []
        results["t_thresh_ms"] = thresh_times[0] if len(thresh_times) > 0 else np.nan

        # ---------------------------------------------------------------------
        # Protocol C: F-I Curve
        # ---------------------------------------------------------------------
        fi_min = getattr(c, "GC_FI_MIN_CURR", 0.020)  # 20 pA
        fi_max = getattr(c, "GC_FI_MAX_CURR", 0.140)  # 120 pA
        fi_step = getattr(c, "GC_FI_STEP", 0.020)     # 20 pA

        fi_currents_nA = np.arange(fi_min, fi_max, fi_step)
        freqs = []

        for i_step_nA in fi_currents_nA:
            t_fi, v_fi = emp._run_clamp(
                cell,
                amp_nA=i_step_nA,
                delay_ms=stim_start,
                dur_ms=stim_dur,
                v_rest=v_rest,
                post_stim_ms=post_stim_dur,
            )
            traces["fi_traces"].append((i_step_nA, t_fi, v_fi))

            trace_fi = {
                "T": t_fi,
                "V": v_fi,
                "stim_start": [stim_start],
                "stim_end": [stim_end],
            }
            n_spikes = emp._get_efel_feature(trace_fi, "Spikecount")
            if not np.isnan(n_spikes) and n_spikes >= 2:
                freq = emp._get_efel_feature(trace_fi, "mean_frequency")
                freqs.append(freq if not np.isnan(freq) else 0.0)
            else:
                freqs.append(0.0)

        # --- CALCULATE F-I GAIN IN Hz/pA ---
        freqs_arr = np.array(freqs)
        fi_currents_pA = fi_currents_nA * 1000.0
        traces["fi_nA"] = fi_currents_nA
        traces["fi_pA"] = fi_currents_pA
        traces["fi_freqs"] = freqs_arr

        active_mask = freqs_arr > 0
        if np.sum(active_mask) >= 2:
            slope_hz_per_pa, _ = np.polyfit(
                fi_currents_pA[active_mask], freqs_arr[active_mask], 1
            )
            results["gain_fi"] = max(0.0, float(slope_hz_per_pa))
        else:
            results["gain_fi"] = 0.0

    except Exception as e:
        print(f"[Extraction Warning] Failed: {e}")
        for k in [
            "v_rest",
            "r_in",
            "tau_m",
            "c_m",
            "v_thresh",
            "v_ap",
            "gain_ap_rise",
            "gain_ap_fall",
            "i_rheobase",
            "del_theobase",
            "del_rheobase",
            "gain_fi",
            "t_peak_ms",
            "t_thresh_ms",
        ]:
            results.setdefault(k, np.nan)

    del cell

    if visualize:
        visualize_interactive_gc_extraction(
            traces,
            results,
            stim_start,
            stim_dur,
            save_html=save_html,
        )

    return results


def visualize_interactive_gc_extraction(
    traces: dict,
    results: dict,
    stim_start: float,
    stim_dur: float,
    save_html: str = "granule_evaluation_interactive.html",
):
    """Builds an interactive Plotly dashboard for GC metrics (without AHP)."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.08,
        subplot_titles=[
            f"<b>1. Passive Hyperpolarizing Step ({traces.get('stim_curr_pA', -5.0):.1f} pA, {stim_dur:.0f} ms)</b>",
            "<b>2. Rheobase Action Potential & Landmark Dynamics (No AHP)</b>",
            "<b>3. F-I Curve Depolarizing Steps</b>",
        ],
    )

    stim_end_pass = stim_start + stim_dur

    # -------------------------------------------------------------------------
    # Panel 1: Passive Step
    # -------------------------------------------------------------------------
    t_pass, v_pass = traces.get("t_pass"), traces.get("v_pass")
    if t_pass is not None and v_pass is not None:
        fig.add_trace(
            go.Scatter(
                x=t_pass,
                y=v_pass,
                mode="lines",
                name=f"Passive V_m ({traces.get('stim_curr_pA', -5.0):.1f} pA)",
                line=dict(color="#1f77b4", width=1.5),
            ),
            row=1,
            col=1,
        )

        v_rest = results.get("v_rest", np.nan)
        if not np.isnan(v_rest):
            fig.add_trace(
                go.Scatter(
                    x=[0, stim_start],
                    y=[v_rest, v_rest],
                    mode="lines",
                    name=f"V_baseline ({v_rest:.1f} mV)",
                    line=dict(color="gray", dash="dash"),
                ),
                row=1,
                col=1,
            )

        fig.add_vrect(
            x0=stim_start,
            x1=stim_end_pass,
            fillcolor="gray",
            opacity=0.1,
            line_width=0,
            row=1,
            col=1,
        )

        fig.add_annotation(
            xref="x1",
            yref="y1",
            x=stim_end_pass - (stim_dur * 0.1),
            y=np.min(v_pass) + 1.0,
            text=(
                f"<b>R_in:</b> {results.get('r_in', np.nan):.1f} MΩ<br>"
                f"<b>tau_m:</b> {results.get('tau_m', np.nan):.1f} ms<br>"
                f"<b>C_m:</b> {results.get('c_m', np.nan):.1f} pF"
            ),
            showarrow=False,
            bgcolor="rgba(255, 255, 255, 0.85)",
            bordercolor="#1f77b4",
            borderwidth=1,
            font=dict(size=11),
            row=1,
            col=1,
        )

    # -------------------------------------------------------------------------
    # Panel 2: Rheobase Action Potential (Without AHP markers)
    # -------------------------------------------------------------------------
    t_act, v_act = traces.get("t_act"), traces.get("v_act")
    dur_isolated_ms = traces.get("dur_isolated_ms", stim_dur)
    t_stim_off = stim_start + dur_isolated_ms

    if t_act is not None and v_act is not None:
        fig.add_trace(
            go.Scatter(
                x=t_act,
                y=v_act,
                mode="lines",
                name=f"Rheobase ({results.get('i_rheobase', 0):.1f} pA)",
                line=dict(color="#2ca02c", width=1.5),
            ),
            row=2,
            col=1,
        )

        fig.add_vrect(
            x0=stim_start,
            x1=t_stim_off,
            fillcolor="#2ca02c",
            opacity=0.12,
            line_width=0,
            row=2,
            col=1,
        )

        fig.add_vline(
            x=t_stim_off,
            line=dict(color="darkred", dash="dot", width=1.5),
            row=2,
            col=1,
        )
        fig.add_annotation(
            xref="x2",
            yref="y2",
            x=t_stim_off,
            y=np.max(v_act) - 5.0,
            text="<b>Stim Off (I=0)</b>",
            showarrow=True,
            arrowhead=2,
            arrowcolor="darkred",
            ax=50,
            ay=0,
            font=dict(color="darkred", size=10),
            row=2,
            col=1,
        )

        t_peak = results.get("t_peak_ms")
        v_ap = results.get("v_ap")
        if not np.isnan(t_peak) and not np.isnan(v_ap):
            fig.add_trace(
                go.Scatter(
                    x=[t_peak],
                    y=[v_ap],
                    mode="markers+text",
                    name="AP Peak (V_ap)",
                    marker=dict(color="red", size=9, symbol="circle"),
                    text=[f"Peak: {v_ap:.1f} mV"],
                    textposition="top center",
                ),
                row=2,
                col=1,
            )

        t_thresh = results.get("t_thresh_ms")
        v_thresh = results.get("v_thresh")
        if not np.isnan(t_thresh) and not np.isnan(v_thresh):
            fig.add_trace(
                go.Scatter(
                    x=[t_thresh],
                    y=[v_thresh],
                    mode="markers+text",
                    name="Threshold (V_thresh)",
                    marker=dict(color="darkorange", size=9, symbol="diamond"),
                    text=[f"Thresh: {v_thresh:.1f} mV"],
                    textposition="bottom right",
                ),
                row=2,
                col=1,
            )

        v_base = results.get("v_rest", -71.2)
        latency_val = results.get("del_theobase", results.get("del_rheobase", np.nan))
        if not np.isnan(t_thresh):
            fig.add_trace(
                go.Scatter(
                    x=[stim_start, t_thresh],
                    y=[v_base, v_base],
                    mode="lines",
                    name=f"Latency: {latency_val:.1f} ms",
                    line=dict(color="crimson", dash="dot", width=2),
                ),
                row=2,
                col=1,
            )

        fig.add_annotation(
            xref="x2",
            yref="y2",
            x=stim_start + 120,
            y=-20.0,
            text=(
                f"<b>Rheobase:</b> {results.get('i_rheobase', np.nan):.1f} pA<br>"
                f"<b>Latency:</b> {latency_val:.1f} ms<br>"
                f"<b>Rise Rate:</b> {results.get('gain_ap_rise', np.nan):.1f} mV/ms<br>"
                f"<b>Fall Rate:</b> {results.get('gain_ap_fall', np.nan):.1f} mV/ms"
            ),
            showarrow=False,
            bgcolor="rgba(255, 255, 255, 0.85)",
            bordercolor="#2ca02c",
            borderwidth=1,
            font=dict(size=11),
            row=2,
            col=1,
        )

    # -------------------------------------------------------------------------
    # Panel 3: F-I Steps
    # -------------------------------------------------------------------------
    fi_traces = traces.get("fi_traces", [])
    colors = [
        "#aec7e8",
        "#7b94c7",
        "#4b68a6",
        "#ffbb78",
        "#ff7f0e",
        "#d62728",
        "#8c564b",
    ]

    for idx, (amp_nA, t_fi, v_fi) in enumerate(fi_traces):
        amp_pA = amp_nA * 1000.0
        fig.add_trace(
            go.Scatter(
                x=t_fi,
                y=v_fi,
                mode="lines",
                name=f"+{amp_pA:.0f} pA",
                line=dict(
                    color=colors[idx % len(colors)],
                    width=1.0 if idx < len(fi_traces) - 1 else 1.5,
                ),
            ),
            row=3,
            col=1,
        )

    fig.add_vrect(
        x0=stim_start,
        x1=stim_end_pass,
        fillcolor="gray",
        opacity=0.1,
        line_width=0,
        row=3,
        col=1,
    )

    fig.add_annotation(
        xref="x3",
        yref="y3",
        x=stim_end_pass - (stim_dur * 0.15),
        y=0.0,
        text=f"<b>F-I Gain:</b> {results.get('gain_fi', np.nan):.3f} Hz/pA",
        showarrow=False,
        bgcolor="rgba(255, 255, 255, 0.85)",
        bordercolor="#ff7f0e",
        borderwidth=1,
        font=dict(size=11),
        row=3,
        col=1,
    )

    # -------------------------------------------------------------------------
    # Layout & Rendering
    # -------------------------------------------------------------------------
    fig.update_yaxes(title_text="Voltage (mV)", row=1, col=1)
    fig.update_yaxes(title_text="Voltage (mV)", row=2, col=1)
    fig.update_yaxes(title_text="Voltage (mV)", row=3, col=1)
    fig.update_xaxes(title_text="Time (ms)", row=3, col=1)

    fig.update_layout(
        height=1050,
        width=1180,
        title_text="<b>Granule Cell Electrophysiological Characterization</b>",
        hovermode="closest",
        legend=dict(orientation="v", x=1.02, y=1.0),
        template="plotly_white",
    )

    fig.write_html(save_html)
    print(f"[Plotly Visualization] Interactive report saved to: {save_html}")


if __name__ == "__main__":
    setup_neuron_environment(
        Path("/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/src/nrn")
    )

    default_gc_params = {
        "RM": 30e3,
        "Ra": 80.0,
        "cm": 2.0,
        "soma_nax": 50e-3,
        "soma_kdrmt": 20e-3,
        "soma_kamt": 20e-3,
        "soma_kM": 0.5e-3,
        "dend_Icat": 0.1e-3,
        "dend_Icapn": 0.2e-3,
        "dend_Ican": 1.0e-3,
        "dend_Ikca": 0.5e-3,
    }

    gc_test = {
        'RM': 49136.269050,
        'Ra': 54.740480,
        'cm': 4.799970,
        'soma_nax': 0.033840,
        'soma_kdrmt': 0.033470,
        'soma_kamt': 0.024960,
        'soma_kM': 9.600000e-04,
        # --- Adjusted dendritic Ca2+ & KCa balance ---
        'dend_Icat': 1.500000e-04,    # was 3.90e-4 (closer to 1.0e-4 template nominal)
        'dend_Icapn': 2.000000e-04,   # was 2.90e-4 (restored to 2.0e-4 template nominal)
        'dend_Ican': 8.000000e-04,    # was 3.06e-3 (cut ~3.8x; removes regenerative +10 mV plateau)
        'dend_Ikca': 1.200000e-03,    # was 3.90e-4 (boosted ~3x; restores Ca2+-driven AHP brake)
        # MANUAL CHANGES:
        "dend_tau_cad": 120,  # def=120
        "shaft_Ra": 800,      # def=800
        "dend_nax_scale": 0.40,  # def=0.40
    }

    results = measure_gc_empirical_properties(
        param_dict=gc_test,
        v_rest=-71.2,
        visualize=True,
        save_html="granule_characterization_interactive.html",
    )

    print("\n" + "=" * 45)
    print("         GRANULE CELL (GC) EXTRACTION        ")
    print("=" * 45)
    for feat, val in results.items():
        if isinstance(val, (int, float)):
            print(f"{feat:<22} : {val:8.2f}")
    print("=" * 45)