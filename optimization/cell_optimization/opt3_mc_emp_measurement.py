from pathlib import Path
import efel
from neuron import h
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import optimization_config as c
from opt0_setup_helpers import setup_neuron_environment
import opt2_empirical_measurement as emp
from src.model.mod00_cells.MC_branched import Mitral


def measure_mc_empirical_properties(
    param_dict: dict,
    v_rest: float,
    visualize: bool = False,
    save_html: str = "mitral_evaluation_interactive.html",
) -> dict:
    """Extracts electrophysiological properties matching Burton & Urban (2014)."""
    efel.reset()
    efel.set_setting("DerivativeThreshold", 20.0)

    cell = Mitral(gid=0, **param_dict)
    stim_end = c.MC_STIM_START + c.MC_STIM_DUR

    results = {}
    traces = {"fi_traces": []}
    try:
        # ---------------------------------------------------------------------
        # Protocol A: Passive Properties (-50 pA / -0.05 nA for 2000 ms)
        # ---------------------------------------------------------------------
        t_pass, v_pass = emp._run_clamp(
            cell,
            amp_nA=c.MC_STIM_CURR,
            delay_ms=c.MC_STIM_START,
            dur_ms=c.MC_STIM_DUR,
            v_rest=v_rest,
            post_stim_ms=c.MC_POST_STIM_DUR,
        )
        traces["t_pass"], traces["v_pass"] = t_pass, v_pass

        trace_pass = {
            "T": t_pass,
            "V": v_pass,
            "stim_start": [c.MC_STIM_START],
            "stim_end": [stim_end],
            "stimulus_current": [c.MC_STIM_CURR],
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
        # Protocol B: Rheobase Search & Isolated Single-AP/AHP Protocol
        # ---------------------------------------------------------------------
        # RHEOBASE SEARCH
        rheobase_nA = None
        raw_del_rheo = None

        for test_amp in np.arange(c.MC_RHEO_MIN_CURR, c.MC_RHEO_MAX_CURR, c.MC_RHEO_STEP):
            t_tmp, v_tmp = emp._run_clamp(
                cell,
                amp_nA=test_amp,
                delay_ms=c.MC_STIM_START,
                dur_ms=c.MC_STIM_DUR,
                v_rest=v_rest,
                post_stim_ms=c.MC_POST_STIM_DUR,
            )

            # 1. FAIL-FAST: Reject cells that spontaneously fire before stimulus onset
            pre_stim_mask = t_tmp < c.MC_STIM_START
            if len(v_tmp[pre_stim_mask]) > 0 and np.max(v_tmp[pre_stim_mask]) > -10.0:
                raise RuntimeError("Pathological variant: Cell is spontaneously firing before stimulus.")

            trace_test = {
                "T": t_tmp,
                "V": v_tmp,
                "stim_start": [c.MC_STIM_START],
                "stim_end": [c.MC_STIM_START + c.MC_STIM_DUR],
            }

            spikes = emp._get_efel_feature(trace_test, "Spikecount")

            if not np.isnan(spikes) and spikes > 0:
                efel_del = emp._get_efel_feature(trace_test, "time_to_first_spike")

                # 2. STRICT WINDOWING: Ensure delay is positive and within the stimulus pulse
                if not np.isnan(efel_del) and 0 < efel_del <= c.MC_STIM_DUR:
                    rheobase_nA = test_amp
                    raw_del_rheo = float(efel_del)
                    break
                else:
                    # Fallback: manually extract peak if eFEL grabs an artifact or off-response
                    stim_mask = (t_tmp >= c.MC_STIM_START) & (t_tmp <= c.MC_STIM_START + c.MC_STIM_DUR)
                    v_stim = v_tmp[stim_mask]
                    t_stim = t_tmp[stim_mask]

                    if len(v_stim) > 0 and np.max(v_stim) > -10.0:
                        peak_idx = np.argmax(v_stim)
                        rheobase_nA = test_amp
                        raw_del_rheo = float(t_stim[peak_idx] - c.MC_STIM_START)
                        break

        if rheobase_nA is None or raw_del_rheo is None:
            raise RuntimeError("Rheobase not detected or cell exhibits pathological firing.")

        results["i_rheobase"] = rheobase_nA * 1000.0
        results["del_rheobase"] = raw_del_rheo

        # ---------------------------------------------------------------------
        # AP MEASUREMENTS
        # ---------------------------------------------------------------------
        # 3. CLAMP DURATION: Prevent isolated duration from exceeding stimulus bounds
        dur_isolated_ms = min(
            float(raw_del_rheo + c.MC_AP_POST_RHEO_STIM),
            float(c.MC_STIM_DUR)
        )

        t_act, v_act = emp._run_clamp(
            cell,
            amp_nA=rheobase_nA,
            delay_ms=c.MC_STIM_START,
            dur_ms=dur_isolated_ms,
            v_rest=v_rest,
            post_stim_ms=c.MC_AHP_POST_STIM_DUR,
        )

        traces["t_act"], traces["v_act"] = t_act, v_act
        traces["dur_isolated_ms"] = dur_isolated_ms

        trace_act = {
            "T": t_act,
            "V": v_act,
            "stim_start": [c.MC_STIM_START],
            "stim_end": [c.MC_STIM_START + dur_isolated_ms],
        }

        # Safely extract AP features
        results["v_thresh"] = emp._get_efel_feature(trace_act, "AP_begin_voltage")
        results["v_ap"] = emp._get_efel_feature(trace_act, "maximum_voltage")
        results["gain_ap_rise"] = emp._get_efel_feature(trace_act, "AP_rise_rate")
        results["gain_ap_fall"] = emp._get_efel_feature(trace_act, "AP_fall_rate")

        raw_ahp = emp._get_efel_feature(trace_act, "AHP_depth")
        results["amp_ahp"] = -raw_ahp if not np.isnan(raw_ahp) else np.nan

        # Peak and Threshold Timings
        peak_times = efel.get_feature_values([trace_act], ["peak_time"])[0].get("peak_time") or []
        results["t_peak_ms"] = peak_times[0] if len(peak_times) > 0 else np.nan

        thresh_times = efel.get_feature_values([trace_act], ["AP_begin_time"])[0].get("AP_begin_time") or []
        results["t_thresh_ms"] = thresh_times[0] if len(thresh_times) > 0 else np.nan

        # Extract Unforced AHP
        ahp_data = emp._extract_ahp_duration_50(
            t=t_act,
            v=v_act,
            t_peak=results["t_peak_ms"],
            v_thresh=results["v_thresh"],
            v_base=v_rest,
        )
        results["t_ahp"] = ahp_data["t_ahp_50_ms"]
        results.update(
            {f"ahp_{k}": v for k, v in ahp_data.items() if k != "t_ahp_50_ms"}
        )

        # ---------------------------------------------------------------------
        # Protocol C: F-I Curve
        # ---------------------------------------------------------------------
        fi_currents_nA = np.arange(
            c.MC_FI_MIN_CURR, c.MC_FI_MAX_CURR, c.MC_FI_STEP
        )
        freqs = []

        for i_step_nA in fi_currents_nA:
            t_fi, v_fi = emp._run_clamp(
                cell,
                amp_nA=i_step_nA,
                delay_ms=c.MC_STIM_START,
                dur_ms=c.MC_STIM_DUR,
                v_rest=v_rest,
                post_stim_ms=c.MC_POST_STIM_DUR,
            )
            traces["fi_traces"].append((i_step_nA, t_fi, v_fi))

            trace_fi = {
                "T": t_fi,
                "V": v_fi,
                "stim_start": [c.MC_STIM_START],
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
        fi_currents_pA = fi_currents_nA * 1000.0  # Convert to pA for slope
        traces["fi_nA"] = fi_currents_nA
        traces["fi_pA"] = fi_currents_pA
        traces["fi_freqs"] = freqs_arr

        active_mask = freqs_arr > 0
        if np.sum(active_mask) >= 2:
            # Polyfit on pA array yields slope directly in Hz/pA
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
            "t_ahp",
            "amp_ahp",
            "i_rheobase",
            "del_rheobase",
            "gain_fi",
            "t_peak_ms",
            "t_thresh_ms",
        ]:
            results.setdefault(k, np.nan)

    del cell

    if visualize:
        visualize_interactive_extraction(
            traces,
            results,
            c.MC_STIM_START,
            c.MC_STIM_DUR,
            save_html=save_html,
        )

    return results


def visualize_interactive_extraction(
    traces: dict,
    results: dict,
    stim_start: float,
    stim_dur: float,
    save_html: str = "mitral_evaluation_interactive.html",
):
    """Builds an interactive Plotly dashboard overlaying extracted metrics and AP landmarks."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.08,
        subplot_titles=[
            "<b>1. Passive Hyperpolarizing Step (-50 pA, 2000 ms)</b>",
            "<b>2. Rheobase Action Potential & Unforced AHP Dynamics</b>",
            "<b>3. F-I Curve Depolarizing Steps (0 - 300 pA)</b>",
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
                name="Passive V_m (-50 pA)",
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
            x=stim_end_pass - 200,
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
    # Panel 2: Rheobase Action Potential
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

        t_ahp_start = results.get("ahp_t_start_ms")
        if t_ahp_start is not None and not np.isnan(t_ahp_start) and not np.isnan(v_thresh):
            fig.add_trace(
                go.Scatter(
                    x=[t_ahp_start],
                    y=[v_thresh],
                    mode="markers",
                    name="AHP Start (V_thresh cross)",
                    marker=dict(color="orange", size=7, symbol="x"),
                ),
                row=2,
                col=1,
            )

        t_trough = results.get("ahp_t_ahp_trough")
        v_trough = results.get("ahp_v_ahp_trough")
        if t_trough is not None and not np.isnan(t_trough) and not np.isnan(v_trough):
            fig.add_trace(
                go.Scatter(
                    x=[t_trough],
                    y=[v_trough],
                    mode="markers+text",
                    name="AHP Trough",
                    marker=dict(color="royalblue", size=9, symbol="triangle-down"),
                    text=[f"Trough: {v_trough:.1f} mV"],
                    textposition="bottom center",
                ),
                row=2,
                col=1,
            )

        t_50 = results.get("ahp_t_50_ms")
        v_50 = results.get("ahp_v_target_50")
        if t_50 is not None and not np.isnan(t_50) and not np.isnan(v_50):
            fig.add_trace(
                go.Scatter(
                    x=[t_50],
                    y=[v_50],
                    mode="markers+text",
                    name="AHP 50% Rec",
                    marker=dict(color="purple", size=9, symbol="triangle-up"),
                    text=[f"50% Rec: {v_50:.1f} mV"],
                    textposition="bottom right",
                ),
                row=2,
                col=1,
            )

        if t_ahp_start is not None and t_50 is not None and not np.isnan(t_ahp_start) and not np.isnan(t_50):
            t_ahp_val = results.get("t_ahp", 0)
            fig.add_trace(
                go.Scatter(
                    x=[t_ahp_start, t_50],
                    y=[v_50, v_50],
                    mode="lines",
                    name=f"T_AHP (50%): {t_ahp_val:.1f} ms",
                    line=dict(color="purple", dash="dash", width=2),
                ),
                row=2,
                col=1,
            )

        v_base = results.get("v_rest", -58.0)
        if not np.isnan(t_thresh):
            fig.add_trace(
                go.Scatter(
                    x=[stim_start, t_thresh],
                    y=[v_base, v_base],
                    mode="lines",
                    name=f"Latency: {results.get('del_rheobase', 0):.1f} ms",
                    line=dict(color="crimson", dash="dot", width=2),
                ),
                row=2,
                col=1,
            )

        fig.add_annotation(
            xref="x2",
            yref="y2",
            x=stim_start + 120,
            y=0.0,
            text=(
                f"<b>Rheobase:</b> {results.get('i_rheobase', np.nan):.1f} pA<br>"
                f"<b>Latency:</b> {results.get('del_rheobase', np.nan):.1f} ms<br>"
                f"<b>Rise Rate:</b> {results.get('gain_ap_rise', np.nan):.1f} mV/ms<br>"
                f"<b>Fall Rate:</b> {results.get('gain_ap_fall', np.nan):.1f} mV/ms<br>"
                f"<b>AHP Depth:</b> {results.get('amp_ahp', np.nan):.1f} mV<br>"
                f"<b>T_AHP (50%):</b> {results.get('t_ahp', np.nan):.1f} ms"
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
        x=stim_end_pass - 300,
        y=20.0,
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
        title_text="<b>Mitral Cell Electrophysiological Characterization (Burton & Urban 2014)</b>",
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

    best_mc_params = {
        'RM': 37278.680680,
        'Ra': 135.122160,
        'cm': 2.01*4,
        'sh_nafast': -6.503060,
        'soma_kamt': 0.017020,
        'tauM_IKs': 13.906860,
        'soma_ICa': 2.100000e-04,
        'soma_Ikca': 0.010000,
        'sha_kamt': 12.640270,
        'shi_kamt': 3.062260,
    }

    results = measure_mc_empirical_properties(
        param_dict=best_mc_params,
        v_rest=-58.44,
        visualize=True,
        save_html="mitral_characterization_interactive.html",
    )

    print("\n" + "=" * 45)
    print("      BURTON & URBAN (2014) MC EXTRACTION    ")
    print("=" * 45)
    for feat, val in results.items():
        if isinstance(val, (int, float)):
            print(f"{feat:<22} : {val:8.2f}")
    print("=" * 45)