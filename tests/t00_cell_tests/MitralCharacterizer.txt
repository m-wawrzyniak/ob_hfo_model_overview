import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
from neuron import h
import math

from tests.t00_cell_tests.BaseCellCharacterizer import BaseCellCharacterizer

from src.model.mod00_cells.MC_branched import Mitral
from optimization.cell_optimization.opt2_empirical_measurement import _balance_leak_currents

class MitralCharacterizer(BaseCellCharacterizer):
    """
    Type-specific characterization for Mitral cells.
    Extends the base suite with morphological-dependent analyses and a dedicated execution suite.
    """

    def measure_dendritic_attenuation(self,
                                      rest_v=-65.0,
                                      stim_amp=1.5, stim_dur=2.0,
                                      delay=50.0, wait_time=100.0):
        """
        Measures action potential attenuation along the lateral dendrite.
        Generates an interactive Plotly graph and calculates the mean AP amplitude drop per 100 um.
        """
        print(f"[{self.cell_type_name}] Measuring dendritic attenuation...")

        cell = self._create_cell()
        t_vec = h.Vector().record(h._ref_t)

        # 1. Setup Recordings (Soma + all segments of the lateral dendrite)
        soma_v = h.Vector().record(cell.soma(0.5)._ref_v)

        dend_records = []
        for seg in cell.dend:
            v_vec = h.Vector().record(seg._ref_v)
            dist = seg.x * cell.dend.L  # Physical distance from start of dend section
            dend_records.append({
                'x': seg.x,
                'dist': dist,
                'vec': v_vec
            })

        # 2. Stimulate the Soma
        iclamp = h.IClamp(cell.soma(0.5))
        iclamp.delay = delay
        iclamp.dur = stim_dur
        iclamp.amp = stim_amp

        # 3. Run Simulation
        _balance_leak_currents(cell, rest_v)
        h.continuerun(delay + wait_time)

        t_arr = np.array(t_vec)
        dt = h.dt
        base_idx = int((delay - 1) / dt)

        # 4. Extract Peaks and Amplitudes
        soma_v_arr = np.array(soma_v)
        soma_base = soma_v_arr[base_idx]
        soma_peak_idx = np.argmax(soma_v_arr)
        soma_peak_v = soma_v_arr[soma_peak_idx]
        soma_peak_t = t_arr[soma_peak_idx]
        soma_amp = soma_peak_v - soma_base

        distances = []
        amps = []

        for rec in dend_records:
            v_arr = np.array(rec['vec'])
            base = v_arr[base_idx]
            peak_idx = np.argmax(v_arr)

            rec['v_arr'] = v_arr
            rec['peak_v'] = v_arr[peak_idx]
            rec['peak_t'] = t_arr[peak_idx]
            rec['amp'] = rec['peak_v'] - base

            distances.append(rec['dist'])
            amps.append(rec['amp'])

        # 5. Calculate Mean Attenuation per 100 um (Linear Fit)
        distances = np.array(distances)
        amps = np.array(amps)

        if len(distances) > 1:
            slope, intercept = np.polyfit(distances, amps, 1)
            mv_drop_per_100um = -slope * 100
            pct_drop_per_100um = (mv_drop_per_100um / intercept) * 100 if intercept != 0 else 0
        else:
            mv_drop_per_100um, pct_drop_per_100um = np.nan, np.nan

        if not self.optimize_mode:
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=t_arr, y=soma_v_arr, mode='lines', name='Soma (0.0 µm)',
                legendgroup='soma', line=dict(color='black', width=2.5)
            ))

            fig.add_trace(go.Scatter(
                x=[soma_peak_t], y=[soma_peak_v], mode='markers', name='Soma Peak',
                legendgroup='soma', showlegend=False, marker=dict(color='black', size=10, symbol='x'),
                hovertemplate=f"Soma Peak<br>Time: %{{x:.2f}} ms<br>Peak: %{{y:.2f}} mV<br>Amp: {soma_amp:.2f} mV<extra></extra>"
            ))

            colors = pcolors.sample_colorscale('Viridis', np.linspace(0, 1, len(dend_records)))

            for i, rec in enumerate(dend_records):
                name = f"dend({rec['x']:.2f}) - {rec['dist']:.1f} µm"
                lg_group = f"dend_{i}"

                fig.add_trace(go.Scatter(
                    x=t_arr, y=rec['v_arr'], mode='lines', name=name,
                    legendgroup=lg_group, line=dict(color=colors[i], width=1.5)
                ))

                fig.add_trace(go.Scatter(
                    x=[rec['peak_t']], y=[rec['peak_v']], mode='markers', name=f"{name} Peak",
                    legendgroup=lg_group, showlegend=False, marker=dict(color=colors[i], size=8),
                    hovertemplate=f"Dist: {rec['dist']:.1f} µm<br>Time: %{{x:.2f}} ms<br>Peak: %{{y:.2f}} mV<br>Amp: {rec['amp']:.2f} mV<extra></extra>"
                ))

            title_str = (f"{self.cell_type_name} Lateral Dendrite Signal Attenuation<br>"
                         f"Mean Attenuation Rate: <b>{pct_drop_per_100um:.1f}%</b> AP amplitude decrease per 100 µm ({mv_drop_per_100um:.2f} mV/100µm)")

            fig.update_layout(
                title=title_str, xaxis_title="Time (ms)", yaxis_title="Membrane Potential (mV)",
                plot_bgcolor='white', hovermode='x unified',
                legend=dict(title="Recording Location", groupclick="toggleitem")
            )

            fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#f0f0f0', zeroline=False, range=[delay - 2, delay + 15])
            fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#f0f0f0', zeroline=True, zerolinecolor='black')

            out_path = self.save_dir / f"{self.cell_type_name}_Dendritic_Attenuation.html"
            fig.write_html(str(out_path), auto_open=False)

        print(f"[{self.cell_type_name}] Attenuation Rate: {pct_drop_per_100um:.1f}% per 100 µm")
        return {
            'mv_drop_per_100um': mv_drop_per_100um,
            'pct_drop_per_100um': pct_drop_per_100um
        }

    def measure_dendritic_ipsp_attenuation(
            self,
            dend_loc: float = 1.0,
            rest_v: float = -65.0,
            w_gc_mc: float = 0.6,
            gmax_uS: float = 2e-3,
            e_gaba: float = -80.0,
            stim_dur: float = 15.0,
            delay: float = 200.0,
            sim_time: float = 350.0,
    ):
        """Measures forward attenuation of a GC->MC GABAA IPSP along the lateral dendrite.

        Approximates saturated presynaptic calcium release (P_release = 1.0)
        from a Granule Cell gemmule onto the MC lateral dendrite.
        """
        # 1. Calculate saturated GABAA current amplitude
        # g_eff in uS, driving force in mV -> current in nA
        g_eff = w_gc_mc * gmax_uS
        driving_force = rest_v - e_gaba  # Typically ~ +15 mV
        i_peak_nA = g_eff * driving_force  # e.g., 0.0012 uS * 15 mV = 0.018 nA
        i_clamp_amp = (
            -i_peak_nA
        )  # Negative for hyperpolarizing outward current

        print(
            f"[{self.cell_type_name}] Simulating saturated GC GABAA input at dend({dend_loc:.2f}):"
        )
        print(
            f"  -> g_eff: {g_eff * 1e3:.2f} nS | Driving Force: {driving_force:.1f} mV | Injected Amp: {i_clamp_amp * 1e3:.2f} pA"
        )

        cell = self._create_cell()
        t_vec = h.Vector().record(h._ref_t)

        # 2. Setup Recordings (Soma + all segments of the lateral dendrite)
        soma_v = h.Vector().record(cell.soma(0.5)._ref_v)

        dend_records = []
        for seg in cell.dend:
            v_vec = h.Vector().record(seg._ref_v)
            dist = seg.x * cell.dend.L
            dend_records.append({"x": seg.x, "dist": dist, "vec": v_vec})

        # 3. Apply Current Injection at the designated dendritic location
        target_seg = cell.dend(dend_loc)
        stim_dist = dend_loc * cell.dend.L
        iclamp = h.IClamp(target_seg)
        iclamp.delay = delay
        iclamp.dur = stim_dur
        iclamp.amp = i_clamp_amp

        # 4. Simulate
        _balance_leak_currents(cell, rest_v)
        h.continuerun(sim_time)

        t_arr = np.array(t_vec)
        dt = h.dt
        base_idx = int((delay - 1) / dt)

        # 5. Extract Deflections (Negative deltas for IPSP)
        soma_v_arr = np.array(soma_v)
        soma_base = soma_v_arr[base_idx]
        soma_min_v = np.min(soma_v_arr)
        soma_dv = (
                soma_min_v - soma_base
        )  # Negative value (e.g. -0.2 mV at soma)

        # Find the segment closest to the injection site
        stim_seg_record = min(
            dend_records, key=lambda r: abs(r["x"] - dend_loc)
        )

        for rec in dend_records:
            v_arr = np.array(rec["vec"])
            base = v_arr[base_idx]
            min_v = np.min(v_arr)
            rec["v_arr"] = v_arr
            rec["min_v"] = min_v
            rec["dv"] = min_v - base
            rec["min_t"] = t_arr[np.argmin(v_arr)]

        dend_local_dv = stim_seg_record["dv"]

        # Forward Transfer Ratio (Soma deflection / Dendritic deflection)
        transfer_ratio = (
            (soma_dv / dend_local_dv) if dend_local_dv != 0 else np.nan
        )
        forward_attenuation_pct = (1.0 - transfer_ratio) * 100.0

        if not self.optimize_mode:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=t_arr,
                    y=soma_v_arr,
                    mode="lines",
                    name=f"Soma (0.0 µm) [ΔV={soma_dv:.3f} mV]",
                    line=dict(color="black", width=2.5),
                )
            )
            colors = pcolors.sample_colorscale(
                "Plasma", np.linspace(0, 1, len(dend_records))
            )
            for i, rec in enumerate(dend_records):
                is_stim_site = rec == stim_seg_record
                name = f"dend({rec['x']:.2f}) - {rec['dist']:.1f} µm [ΔV={rec['dv']:.2f} mV]"
                line_dict = (
                    dict(color="crimson", width=2.5, dash="dash")
                    if is_stim_site
                    else dict(color=colors[i], width=1.5)
                )

                fig.add_trace(
                    go.Scatter(
                        x=t_arr,
                        y=rec["v_arr"],
                        mode="lines",
                        name=name,
                        line=line_dict,
                    )
                )

            title_str = (
                f"{self.cell_type_name} GC→MC Saturated GABA IPSP Attenuation<br>"
                f"Input at {stim_dist:.1f} µm ({i_clamp_amp * 1e3:.1f} pA) | "
                f"Dend ΔV: <b>{dend_local_dv:.2f} mV</b> → Soma ΔV: <b>{soma_dv:.3f} mV</b> | "
                f"Forward Attenuation: <b>{forward_attenuation_pct:.1f}%</b> (Transfer: {transfer_ratio:.3f})"
            )

            fig.update_layout(
                title=title_str,
                xaxis_title="Time (ms)",
                yaxis_title="Membrane Potential (mV)",
                plot_bgcolor="white",
                hovermode="x unified",
                legend=dict(
                    title="Recording Location", orientation="v", x=1.02, y=1.0
                ),
            )

            fig.update_xaxes(
                showgrid=True,
                gridwidth=1,
                gridcolor="#f0f0f0",
                range=[delay - 5, delay + stim_dur + 50],
            )
            fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f0f0f0")

            out_path = (
                    self.save_dir
                    / f"{self.cell_type_name}_IPSP_Attenuation_loc_{dend_loc:.2f}.html"
            )
            fig.write_html(str(out_path), auto_open=False)

        print(
            f"[{self.cell_type_name}] Results: Local Dend ΔV = {dend_local_dv:.2f} mV | Soma ΔV = {soma_dv:.3f} mV"
        )
        print(
            f"[{self.cell_type_name}] Forward Attenuation = {forward_attenuation_pct:.1f}% (Transfer Ratio = {transfer_ratio:.3f})"
        )

        return {
            "dend_loc": dend_loc,
            "stim_dist_um": stim_dist,
            "i_inj_pA": i_clamp_amp * 1e3,
            "dv_dend_mV": dend_local_dv,
            "dv_soma_mV": soma_dv,
            "transfer_ratio": transfer_ratio,
            "forward_attenuation_pct": forward_attenuation_pct,
        }

    def run_validation_suite(self, rmp):
        """
        Executes the full suite of both type-invariable and Mitral-specific characterization methods.
        Replaces the standalone mitral_cell_validation() function.
        """
        print(f"--- Starting Validation Suite for {self.cell_type_name} ---")
        rin, tau = self.measure_input_resistance(rest_v=rmp, test_currents_nA=[-0.02, -0.01, -0.005, 0.005, 0.01])
        rheobase, thresh_v, spike_amp = self.measure_spike_threshold(rest_v=rmp, dvdt_thresh=15.0,
                                                                     rheobase_sim_time=800)

        if not self.optimize_mode:
            fi_df, fi_gain = self.generate_fi_curve(currents_nA=np.arange(0.0, 1.6, 0.1), dur_ms=750)

        ap_metrics = self.measure_action_potential(rest_v=rmp)
        train_metrics = self.measure_ap_train_properties(rest_v=rmp, rheobase_nA=rheobase)

        if not self.optimize_mode:
            attenuation_metrics = self.measure_dendritic_attenuation(rest_v=rmp, stim_amp=1.5, stim_dur=3)

            # Test a distal DDT synapse at dend(1.0) ~ 500 um:
            distal_ipsp = char.measure_dendritic_ipsp_attenuation(dend_loc=1.0, rest_v=rmp)

            # Compare with a proximal DDT synapse at dend(0.2) ~ 100 um:
            proximal_ipsp = char.measure_dendritic_ipsp_attenuation(
                dend_loc=0.2, rest_v=rmp
            )

        results = {
            "rmp": rmp,
            "rin": rin,
            "tau": tau,
            "rheobase": rheobase,
            "threshold_v": thresh_v,
            "spike_amp": spike_amp,
            "fwhm": ap_metrics['fwhm_ms'],
            "rise_slope": ap_metrics['rise_slope_mV_ms'],
            "fall_slope": ap_metrics['fall_slope_mV_ms'],
            "ahp_depth": ap_metrics['ahp_depth'],
            "ahp_period": ap_metrics['ahp_period_ms'],
            'rheobase_pA': train_metrics['rheobase_pA'],
            'rheobase_latency_ms': train_metrics['rheobase_latency_ms'],
            'peak_inst_rate_Hz': train_metrics['peak_inst_rate_Hz'],
            'fi_gain_50pA': train_metrics['fi_gain_50pA'],
            'dendritic_attenuation_pct_per_100um': attenuation_metrics['pct_drop_per_100um'] if not self.optimize_mode else 0
        }

        self.export_summary_csv(results)
        print(f"--- Completed Validation Suite for {self.cell_type_name} ---")
        return results

def get_d_lambda_nseg(diam, Ra, cm, L, freq=100.0, d_lambda=0.1) -> int:
    """
    Calculates the minimum odd nseg required by the d_lambda rule.
    """
    # AC length constant in um
    lambda_f = 1e5 * math.sqrt(diam / (4.0 * math.pi * freq * Ra * cm))

    # Calculate required segments and round up to the nearest odd integer
    raw_nseg = L / (d_lambda * lambda_f)
    nseg = int((raw_nseg + 0.9) / 2) * 2 + 1
    return max(1, nseg)

if __name__ == "__main__":
    from tests.test_parameter_sets import MC_optimized_parameters
    mc_custom_params = {
    'RM': 49452.070630,
    'Ra': 90,#147.260870,
    'cm': 4.022310,
    'soma_nafast': 0.068220,
    'soma_kfasttab': 0.036610,
    'soma_kamt': 0.019000,
    'soma_IKs': 0.021920,
    'soma_INaP': 2.000000e-04,
    'soma_ICa': 6.300000e-04,
    'soma_Ikca': 7.740000e-03,
    }
    """
    nseg = get_d_lambda_nseg(diam=mc_custom_params["dend_diam"],
                             Ra=mc_custom_params["Ra"],
                             cm=mc_custom_params["cm"],
                             L=mc_custom_params["dend_L"],
                             freq=200, d_lambda=0.1)
    print(f"dend nseg: {nseg}")
    """
    mc_custom_params["dend_nseg"] = 17#nseg

    char = MitralCharacterizer(
        cell_class=Mitral,
        save_dir="../../results/tests_results/cell_tests/optimized_mc_proposal_v1",
        neuron_files_dir="../../src/nrn",
        cell_params=mc_custom_params
    )
    char.run_validation_suite(rmp=-58.44)