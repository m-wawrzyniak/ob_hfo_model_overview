import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from neuron import h

from optimization.cell_optimization.opt2_empirical_measurement import _balance_leak_currents

class BaseCellCharacterizer:
    _loaded_dlls = set()
    _loaded_hocs = set()

    def __init__(
        self,
        cell_class,
        save_dir: str | Path,
        neuron_files_dir: str | Path,
        cell_params: dict = None,
        envi_name: str = "validation_env",
        mechanism_list: list = None,
        hoc_files_list: list = None,
        celsius: float = 35.0,
        dt: float = 0.025,
        recompile: bool = False,
        optimize_mode=False
    ):
        self.cell_class = cell_class
        self.cell_params = cell_params or {}
        self.cell_type_name = cell_class.__name__
        self.param_str = " | ".join([f"{k}: {v}" for k, v in self.cell_params.items()])
        self.optimize_mode = optimize_mode

        # 1. Directory Setup
        self.save_dir = Path(save_dir).resolve()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 2. NEURON Environment & Mechanism Setup
        self.neuron_files_dir = Path(neuron_files_dir).resolve()
        self.envi_name = envi_name
        self.mechanism_list = mechanism_list
        self.hoc_files_list = hoc_files_list
        self._setup_neuron_environment(recompile=recompile)

        # 3. Global Physics Setup
        self.celsius = celsius
        self.dt = dt
        self._apply_global_physics()

    def _setup_neuron_environment(self, recompile: bool = False):
        h.load_file("stdrun.hoc")
        base_mech_dir = self.neuron_files_dir / "base_mechanisms"
        base_temp_dir = self.neuron_files_dir / "base_templates"
        envi_dir = self.neuron_files_dir / "environments"/ self.envi_name
        dll_path = envi_dir / "x86_64" / "libnrnmech.so"

        if self.mechanism_list is None:
            self.mechanism_list = [
                "cadecay.mod", "cadecay2.mod", "Caint.mod", "Can.mod", "CaPN.mod",
                "CaT.mod", "hpg.mod", "izh_pv.mod", "kAmt.mod", "KCa.mod", "KDRmt.mod",
                "kfasttab.mod", "kM.mod", "KS.mod", "kslowtab.mod", "LCa.mod",
                "nafast.mod", "NaP.mod", "Naxn.mod", "Nicotin.mod", "nmdanet.mod",
                "OdorInput.mod", "SineInput.mod", "halfgap.mod",
                "GradeAMPA.mod", "gradGABA_Ca_V_dep.mod", "gradNMDA_cai.mod"
            ]
        if self.hoc_files_list is None:
            self.hoc_files_list = ["tabchannels.hoc"]

        if recompile or not dll_path.exists():
            print(f"[NEURON Env] Compiling mechanisms into '{envi_dir}'...")
            envi_dir.mkdir(parents=True, exist_ok=True)

            for mod_file in self.mechanism_list:
                src = base_mech_dir / mod_file
                dst = envi_dir / mod_file
                if not src.exists():
                    raise FileNotFoundError(f"Mechanism '{mod_file}' not found in {base_mech_dir}")
                shutil.copy(src, dst)
            subprocess.run(["nrnivmodl"], cwd=envi_dir, check=True)
            for mod_file in self.mechanism_list:
                (envi_dir / mod_file).unlink()

        if dll_path.exists():
            if str(dll_path) not in BaseCellCharacterizer._loaded_dlls:
                h.nrn_load_dll(str(dll_path))
                BaseCellCharacterizer._loaded_dlls.add(str(dll_path))
                print(f"[NEURON Env] Loaded mechanism library: {dll_path}")
        else:
            raise FileNotFoundError(f"Compiled library not found at {dll_path}")

        for hoc_file in self.hoc_files_list:
            if hoc_file not in BaseCellCharacterizer._loaded_hocs:
                hoc_path = base_temp_dir / hoc_file
                if hoc_path.exists():
                    h.load_file(str(hoc_path))
                    BaseCellCharacterizer._loaded_hocs.add(hoc_file)
                    print(f"[NEURON Env] Loaded auxiliary HOC file: {hoc_file}")
                else:
                    raise FileNotFoundError(f"HOC file '{hoc_file}' not found in {base_temp_dir}")

    def _apply_global_physics(self):
        h.celsius = self.celsius
        h.dt = self.dt
        h.steps_per_ms = 1.0 / self.dt

    def _create_cell(self):
        self._apply_global_physics()
        return self.cell_class(gid=0, **self.cell_params)

    def _setup_recording(self, cell):
        t_vec = h.Vector().record(h._ref_t)
        v_vec = h.Vector().record(cell.soma(0.5)._ref_v)
        return t_vec, v_vec

    def measure_resting_potential(
            self,
            v_init: float = -65.0,
            min_time_ms: float = 75.0,
            step_ms: float = 25.0,
            max_time_ms: float = 1000.0,
            dv_thresh_mV: float = 0.05,
    ):
        """Measures somatic resting membrane potential using adaptive convergence.
        Advances simulation in chunks of `step_ms` until the membrane potential
        drifts by less than `dv_thresh_mV` across the window, or until `max_time_ms`
        is reached.
        """
        cell = self._create_cell()
        t_vec, v_vec = self._setup_recording(cell)

        _balance_leak_currents(cell, v_init)
        # Burn-In
        current_time = min_time_ms
        h.continuerun(current_time)
        # Step sim
        while current_time < max_time_ms:
            v_start = cell.soma(0.5).v
            current_time += step_ms
            h.continuerun(current_time)
            v_end = cell.soma(0.5).v
            if abs(v_end - v_start) < dv_thresh_mV:
                break
        t_arr = np.array(t_vec)
        v_arr = np.array(v_vec)
        rmp = float(v_arr[-1])

        if not self.optimize_mode:
            status = "converged" if current_time < max_time_ms else "timed out"
            print(f"[{self.cell_type_name}] RMP {status} at t={current_time:.1f} ms: {rmp:.2f} mV")

            plt.figure(figsize=(6, 4))
            plt.plot(t_arr, v_arr, color='black', label="Somatic Vm")
            plt.axhline(rmp, color='red', linestyle='--', alpha=0.7, label=f'RMP = {rmp:.2f} mV')
            plt.axvline(current_time, color='gray', linestyle=':', label=f'Stop ({current_time:.0f} ms)')

            title = f"{self.cell_type_name} Resting Membrane Potential"
            if self.param_str:
                title += f"\n{self.param_str}"
            plt.title(title, fontsize=10)

            plt.xlabel("Time (ms)")
            plt.ylabel("Membrane Potential (mV)")
            plt.legend(loc="best")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            plt.savefig(self.save_dir / f"{self.cell_type_name}_RMP.png", dpi=150)
            plt.close()
        else:
            print(f"[{self.cell_type_name}] RMP: {rmp:.2f} mV (at t={current_time:.0f} ms)")

        return rmp

    def measure_input_resistance(
            self,
            rest_v=-65.0,
            test_currents_nA=(-0.002, -0.001, 0.001),
            min_baseline_ms=40.0,
            max_baseline_ms=300.0,
            min_pulse_ms=60.0,
            max_pulse_ms=600.0,
            step_ms=20.0,
            dv_thresh_mV=0.005,  # 0.005 mV over 20 ms = 0.25 mV/s (true steady state)
    ):
        r_in_values = []
        tau_values = []

        if not self.optimize_mode:
            fig, axes = plt.subplots(
                len(test_currents_nA),
                1,
                figsize=(7, 3 * len(test_currents_nA)),
                sharex=True,
            )
            if len(test_currents_nA) == 1:
                axes = [axes]
            if self.param_str:
                fig.suptitle(
                    f"{self.cell_type_name} Input Resistance\n{self.param_str}",
                    fontsize=10,
                )

        for idx, i_test in enumerate(test_currents_nA):
            cell = self._create_cell()
            t_vec, v_vec = self._setup_recording(cell)

            # Permanent clamp whose amplitude is dynamically driven
            iclamp = h.IClamp(cell.soma(0.5))
            iclamp.delay = 0.0
            iclamp.dur = 1e9
            iclamp.amp = 0.0

            # Reset clock and initialize
            h.t = 0.0
            _balance_leak_currents(cell, rest_v)

            # ---------------------------------------------------------
            # PHASE 1: Dynamic Baseline Settling
            # ---------------------------------------------------------
            t_curr = min_baseline_ms
            h.continuerun(t_curr)
            stable_steps = 0
            required_stable_steps = 3  # Must remain flat for 60 ms straight

            while t_curr < max_baseline_ms:
                v_prev = cell.soma(0.5).v
                t_curr += step_ms
                h.continuerun(t_curr)
                v_now = cell.soma(0.5).v

                if abs(v_now - v_prev) < dv_thresh_mV:
                    stable_steps += 1
                    if stable_steps >= required_stable_steps:
                        break
                else:
                    stable_steps = 0  # Reset if it wobbles

            t_pulse_start = t_curr
            baseline_v = float(cell.soma(0.5).v)

            # ---------------------------------------------------------
            # PHASE 2: Dynamic Current Pulse Settling
            # ---------------------------------------------------------
            iclamp.amp = i_test

            t_curr += min_pulse_ms
            h.continuerun(t_curr)
            stable_steps = 0

            while (t_curr - t_pulse_start) < max_pulse_ms:
                v_prev = cell.soma(0.5).v
                t_curr += step_ms
                h.continuerun(t_curr)
                v_now = cell.soma(0.5).v

                if abs(v_now - v_prev) < dv_thresh_mV:
                    stable_steps += 1
                    if stable_steps >= required_stable_steps:
                        break
                else:
                    stable_steps = 0

            t_pulse_end = t_curr
            steady_v = float(cell.soma(0.5).v)

            # ---------------------------------------------------------
            # PHASE 3: Brief Recovery (Off-Transient)
            # ---------------------------------------------------------
            iclamp.amp = 0.0
            t_curr += 40.0
            h.continuerun(t_curr)

            # ---------------------------------------------------------
            # METRICS EXTRACTION
            # ---------------------------------------------------------
            t_arr = np.array(t_vec)
            v_arr = np.array(v_vec)

            delta_v = steady_v - baseline_v
            r_in_mohm = delta_v / i_test
            r_in_values.append(r_in_mohm)

            # Tau calculation (time to reach 63.2% of steady-state delta)
            target_v = baseline_v + 0.632 * delta_v

            # Window strictly to the active injection period
            pulse_mask = (t_arr >= t_pulse_start) & (t_arr <= t_pulse_end)
            t_pulse = t_arr[pulse_mask]
            v_pulse = v_arr[pulse_mask]

            if delta_v < 0:
                crossings = np.where(v_pulse <= target_v)[0]
            else:
                crossings = np.where(v_pulse >= target_v)[0]

            if len(crossings) > 0:
                tau = float(t_pulse[crossings[0]] - t_pulse_start)
                tau_values.append(tau)
            else:
                tau = np.nan

            # ---------------------------------------------------------
            # VISUALIZATION (Plot matches actual dynamic boundaries)
            # ---------------------------------------------------------
            if not self.optimize_mode:
                ax = axes[idx]
                ax.plot(t_arr, v_arr, color='black', lw=1.2)
                ax.plot(t_pulse_start, baseline_v, marker='o', color='blue')
                ax.plot(t_pulse_end, steady_v, marker='o', color='red')

                ax.axvspan(
                    t_pulse_start,
                    t_pulse_end,
                    color='gray',
                    alpha=0.1,
                    label='Active Injection',
                )

                ax.annotate(
                    f'dV = {delta_v:.2f} mV\nRin = {r_in_mohm:.1f} MΩ\nTau ='
                    f' {tau:.1f} ms\nPulse Dur = {t_pulse_end - t_pulse_start:.0f} ms',
                    xy=(t_pulse_end, steady_v),
                    xytext=(t_pulse_end + 15, steady_v),
                    arrowprops=dict(arrowstyle='->', color='gray'),
                )

                ax.set_title(f'Test Current: {i_test} nA')
                ax.set_ylabel('Voltage (mV)')
                ax.grid(True, alpha=0.3)

        if not self.optimize_mode:
            axes[-1].set_xlabel('Time (ms)')
            plt.tight_layout()
            plt.savefig(
                self.save_dir / f'{self.cell_type_name}_Input_Resistance.png',
                dpi=150,
            )
            plt.close()

        avg_rin = float(np.mean(r_in_values))
        avg_tau = (
            float(np.nanmean(tau_values)) if len(tau_values) > 0 else np.nan
        )

        print(
            f'[{self.cell_type_name}] Rin: {avg_rin:.2f} MΩ | Tau:'
            f' {avg_tau:.2f} ms'
        )

        return avg_rin, avg_tau

    def generate_fi_curve(self,
                          rest_v=-65.0,
                          currents_nA=np.arange(0.0, 1.0, 0.1),
                          dur_ms=500):
        frequencies = []

        for amp in currents_nA:
            # Setup cell, IClamp it.
            cell = self._create_cell()
            iclamp = h.IClamp(cell.soma(0.5))
            iclamp.delay, iclamp.dur, iclamp.amp = 50, dur_ms, amp
            # Run simulation
            _balance_leak_currents(cell, rest_v)
            h.continuerun(dur_ms + 100)
            # Calculate no. spikes and firing rate
            spikes = np.array(cell.spiketimes)
            stim_spikes = spikes[(spikes >= iclamp.delay) & (spikes <= (iclamp.delay + iclamp.dur))]
            frequencies.append(len(stim_spikes) / (dur_ms / 1000.0))

        df = pd.DataFrame({'Current_nA': currents_nA, 'Frequency_Hz': frequencies})

        # Fit FI-gain
        active_df = df[df['Frequency_Hz'] > 0]
        fi_gain = 0.0
        if len(active_df) > 1:
            slope, _ = np.polyfit(active_df['Current_nA'], active_df['Frequency_Hz'], 1)
            fi_gain = slope

        # Plot
        if not self.optimize_mode:
            plt.figure(figsize=(6, 4))
            plt.plot(df['Current_nA'], df['Frequency_Hz'], marker='o', color='black')

            title = f"{self.cell_type_name} f-I Curve (Gain: {fi_gain:.1f} Hz/nA)"
            if self.param_str:
                title += f"\n{self.param_str}"
            plt.title(title, fontsize=10)

            plt.xlabel("Injected Current (nA)")
            plt.ylabel("Frequency (Hz)")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.save_dir / f"{self.cell_type_name}_FI_Curve.png", dpi=150)
            plt.close()

        return df, fi_gain

    def measure_action_potential(self, rest_v=-65.0,
                                 stim_amp=1.5, stim_dur=2.0, delay=50.0,
                                 prepulse_amp=0.0, wait_time=200.0):
        cell = self._create_cell()
        t_vec, v_vec = self._setup_recording(cell)
        sim_dur = delay + wait_time
        # AP current injection
        iclamp = h.IClamp(cell.soma(0.5))
        iclamp.delay = delay
        iclamp.dur = stim_dur
        iclamp.amp = stim_amp
        # Prepulse injection
        if prepulse_amp != 0.0:
            prepulse_iclamp = h.IClamp(cell.soma(0.5))
            prepulse_iclamp.delay = 0.0
            prepulse_iclamp.dur = sim_dur
            prepulse_iclamp.amp = prepulse_amp
        # Run simulation
        _balance_leak_currents(cell,rest_v)
        h.continuerun(sim_dur)
        t_arr = np.array(t_vec)
        v_arr = np.array(v_vec)
        dt = h.dt
        # Peak potential
        peak_idx = np.argmax(v_arr)
        peak_v = v_arr[peak_idx]
        peak_t = t_arr[peak_idx]
        # Baseline potential
        base_idx = int((delay - 1) / dt)
        base_v = v_arr[base_idx]
        # FWHM - Crossing half maximum amplitude
        half_max_v = (peak_v + base_v) / 2.0
        up_crossings = np.where((v_arr[:-1] <= half_max_v) & (v_arr[1:] > half_max_v))[0]
        down_crossings = np.where((v_arr[:-1] >= half_max_v) & (v_arr[1:] < half_max_v))[0]
        fwhm, t_up, t_down = np.nan, np.nan, np.nan
        if len(up_crossings) > 0 and len(down_crossings) > 0:
            up_idx = up_crossings[up_crossings < peak_idx][-1]
            down_idx = down_crossings[down_crossings > peak_idx][0]
            t_up = t_arr[up_idx] + dt * (half_max_v - v_arr[up_idx]) / (v_arr[up_idx + 1] - v_arr[up_idx])
            t_down = t_arr[down_idx] + dt * (half_max_v - v_arr[down_idx]) / (v_arr[down_idx + 1] - v_arr[down_idx])
            fwhm = t_down - t_up

        # Potential change over time
        dvdt = np.diff(v_arr) / dt
        window_start = int(delay / dt)
        window_end = int((delay + 10) / dt)
        # AP rise and fall slope
        rise_slope = np.max(dvdt[window_start:peak_idx])
        fall_slope = np.min(dvdt[peak_idx:window_end])
        # Searching for AHP
        ahp_search_end = min(peak_idx + int(150 / dt), len(v_arr))
        ahp_idx = peak_idx + np.argmin(v_arr[peak_idx:ahp_search_end])
        # AHP amplitude and time
        ahp_v = v_arr[ahp_idx]
        ahp_t = t_arr[ahp_idx]
        ahp_time_from_peak = ahp_t - peak_t
        ahp_depth = base_v - ahp_v
        # AHP recovery time
        target_recovery_v = ahp_v + 0.95 * (base_v - ahp_v)
        t_ahp_start, t_ahp_end, ahp_period = np.nan, np.nan, np.nan
        down_to_base = np.where((v_arr[peak_idx:-1] >= base_v) & (v_arr[peak_idx + 1:] < base_v))[0]
        if len(down_to_base) > 0:
            start_idx = peak_idx + down_to_base[0]
            t_ahp_start = t_arr[start_idx] + dt * (base_v - v_arr[start_idx]) / (
                v_arr[start_idx + 1] - v_arr[start_idx]
            )
        up_to_recovery = np.where((v_arr[ahp_idx:-1] <= target_recovery_v) & (v_arr[ahp_idx + 1:] > target_recovery_v))[0]
        if len(up_to_recovery) > 0:
            end_idx = ahp_idx + up_to_recovery[0]
            t_ahp_end = t_arr[end_idx] + dt * (target_recovery_v - v_arr[end_idx]) / (
                v_arr[end_idx + 1] - v_arr[end_idx]
            )
        # AHP period
        if not np.isnan(t_ahp_start) and not np.isnan(t_ahp_end):
            ahp_period = t_ahp_end - t_ahp_start
        # Plot
        if not self.optimize_mode:
            plt.figure(figsize=(7, 5))
            plt.plot(t_arr, v_arr, color='black', linewidth=1.5)
            plt.plot(peak_t, peak_v, 'ro', label=f'Peak: {peak_v:.1f} mV')
            plt.plot(ahp_t, ahp_v, 'bo', label=f'AHP Min: {ahp_v:.1f} mV')
            if not np.isnan(fwhm):
                plt.plot([t_up, t_down], [half_max_v, half_max_v], color='orange', lw=2.5, label=f'FWHM: {fwhm:.2f} ms')
            if not np.isnan(ahp_period):
                plt.plot(t_ahp_start, base_v, 'go')
                plt.plot(t_ahp_end, target_recovery_v, 'go')
                plt.plot(
                    [t_ahp_start, t_ahp_end], [target_recovery_v, target_recovery_v],
                    color='green', linestyle='--', lw=1.5, label=f'AHP Period: {ahp_period:.1f} ms'
                )
            text_str = (
                f"Rise Slope: {rise_slope:.1f} mV/ms\n"
                f"Fall Slope: {fall_slope:.1f} mV/ms\n"
                f"AHP Time: {ahp_time_from_peak:.1f} ms\n"
                f"AHP Depth: {ahp_depth:.1f} mV\n"
                f"AHP Period: {ahp_period:.1f} ms"
            )
            if prepulse_amp != 0.0:
                text_str += f"\nPrepulse Bias: {prepulse_amp:.3f} nA"
            plt.text(
                0.55, 0.35, text_str, transform=plt.gca().transAxes,
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.5')
            )
            title = f"{self.cell_type_name} Single Action Potential"
            if self.param_str:
                title += f"\n{self.param_str}"
            plt.title(title, fontsize=10)
            plt.xlabel("Time (ms)")
            plt.ylabel("Membrane Potential (mV)")
            plt.xlim(delay - 2, delay + 100)
            ax = plt.gca()
            ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.save_dir / f"{self.cell_type_name}_Action_Potential.png", dpi=150)
            plt.close()

        print(f"[{self.cell_type_name}] AP Metrics | FWHM: {fwhm:.2f} ms | AHP Depth: {ahp_depth:.1f} mV | AHP Period: {ahp_period:.1f} ms")

        return {
            'peak_v': peak_v,
            'fwhm_ms': fwhm,
            'rise_slope_mV_ms': rise_slope,
            'fall_slope_mV_ms': fall_slope,
            'ahp_v': ahp_v,
            'ahp_depth': ahp_depth,
            'ahp_time_ms': ahp_time_from_peak,
            'ahp_period_ms': ahp_period
        }

    def measure_spike_threshold(self,
                                rest_v=-65.0,
                                dvdt_thresh=15.0, rheobase_sim_time=1000):

        ## PART 1: Searching for rheobase

        # Binary search setup for rheobase
        low_curr, high_curr = 0.0, 1.0
        rheobase = np.nan
        search_history = []
        # 12 steps in total
        for i in range(12):
            cell = self._create_cell()
            t_vec, v_vec = self._setup_recording(cell)
            iclamp = h.IClamp(cell.soma(0.5))
            # Middle of the current value
            mid = (low_curr + high_curr) / 2
            iclamp.delay, iclamp.dur, iclamp.amp = 50, rheobase_sim_time - 50, mid
            # Running sim
            _balance_leak_currents(cell, rest_v)
            h.continuerun(rheobase_sim_time)
            # Recording and looking for spike
            t_arr_iter = np.array(t_vec)
            v_arr_iter = np.array(v_vec)
            spiked = len(cell.spiketimes) > 0
            search_history.append({
                'iter': i + 1,
                'amp': mid,
                'spiked': spiked,
                't': t_arr_iter,
                'v': v_arr_iter
            })
            # Binary step choice
            if spiked:
                high_curr = mid
            else:
                low_curr = mid
        rheobase = high_curr

        #  Plotting
        if not self.optimize_mode:
            fig, axes = plt.subplots(3, 4, figsize=(12, 8), sharex=True, sharey=True)
            if self.param_str:
                fig.suptitle(f"{self.cell_type_name} Rheobase Binary Search\n{self.param_str}", fontsize=10)

            axes = axes.flatten()
            for idx, record in enumerate(search_history):
                ax = axes[idx]
                color = 'red' if record['spiked'] else 'black'

                ax.plot(record['t'], record['v'], color=color, lw=1.2)
                ax.axvspan(50, rheobase_sim_time, color='gray', alpha=0.1)
                ax.set_title(f"Iter {record['iter']}: {record['amp']:.4f} nA", fontsize=9)
                ax.grid(True, alpha=0.3)

                if idx >= 8:
                    ax.set_xlabel("Time (ms)")
                if idx % 4 == 0:
                    ax.set_ylabel("Voltage (mV)")

            plt.tight_layout()
            plt.savefig(self.save_dir / f"{self.cell_type_name}_Rheobase_Search.png", dpi=150)
            plt.close()

        ## PART 2: Measuring threshold potential using found rheobase
        # Setup
        cell = self._create_cell()
        t_vec, v_vec = self._setup_recording(cell)
        iclamp = h.IClamp(cell.soma(0.5))
        iclamp.delay, iclamp.dur, iclamp.amp = 50, rheobase_sim_time - 50, rheobase
        # Simulation
        _balance_leak_currents(cell, rest_v)
        h.continuerun(rheobase_sim_time)
        # Recording
        t_arr = np.array(t_vec)
        v_arr = np.array(v_vec)
        dt = h.dt
        dvdt = np.diff(v_arr) / dt
        # If spiked, capture important metrics
        if len(cell.spiketimes) > 0:
            peak_idx = np.argmax(v_arr)
            peak_v = v_arr[peak_idx]
            peak_t = t_arr[peak_idx]
            max_slope_idx = np.argmax(dvdt[:peak_idx])
            thresh_idx = max_slope_idx
            while thresh_idx > 0 and dvdt[thresh_idx] > dvdt_thresh:
                thresh_idx -= 1

            thresh_v = v_arr[thresh_idx]
            thresh_t = t_arr[thresh_idx]
            spike_amp = peak_v - thresh_v
        else:
            thresh_v, peak_v, spike_amp, thresh_t, peak_t = (np.nan,) * 5

        # Plot
        if not self.optimize_mode:
            plt.figure(figsize=(6, 4))
            plt.plot(t_arr, v_arr, color='black')
            if not np.isnan(thresh_v):
                plt.plot(thresh_t, thresh_v, 'bo', label=f'Threshold: {thresh_v:.2f} mV')
                plt.plot(peak_t, peak_v, 'ro', label=f'Amplitude: {spike_amp:.2f} mV')

            title = f"{self.cell_type_name} Spike Threshold (Rheobase: {rheobase:.2f} nA)"
            if self.param_str:
                title += f"\n{self.param_str}"
            plt.title(title, fontsize=10)

            plt.xlabel("Time (ms)")
            plt.ylabel("Voltage (mV)")

            if not np.isnan(peak_t):
                plt.xlim(max(0, peak_t - 20), peak_t + 50)
            else:
                plt.xlim(0, 800)

            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(self.save_dir / f"{self.cell_type_name}_Spike_Threshold.png", dpi=150)
            plt.close()

        print(f"[{self.cell_type_name}] Threshold: {thresh_v:.2f} mV | Amp: {spike_amp:.2f} mV")
        return rheobase, thresh_v, spike_amp

    def measure_ap_train_properties(self,
                                    rest_v=-65.0, rheobase_nA=1.2,
                                    stim_time=800):
        ## PART 1: Measure rheobase latency
        # Setup
        cell = self._create_cell()
        t_vec_rheo, v_vec_rheo = self._setup_recording(cell)
        iclamp = h.IClamp(cell.soma(0.5))
        iclamp.delay, iclamp.dur, iclamp.amp = 50, stim_time, rheobase_nA
        # Simulation
        _balance_leak_currents(cell, rest_v)
        h.continuerun(stim_time)
        # Recording
        t_arr_rheo = np.array(t_vec_rheo)
        v_arr_rheo = np.array(v_vec_rheo)
        spikes_rheo = np.array(cell.spiketimes)
        # Measuring rheobase AP latency
        rheobase_latency = (spikes_rheo[0] - iclamp.delay) if len(spikes_rheo) > 0 else np.nan
        first_spike_t = spikes_rheo[0] if len(spikes_rheo) > 0 else np.nan

        ## PART 2: F-I curve
        # Variable setup
        currents_nA = np.arange(0.0, 1.5, 0.05)
        frequencies = []
        inst_rates = []
        peak_amp = 0.0
        max_freq = 0.0
        collapse_idx = len(currents_nA)
        best_t, best_v, best_spikes = None, None, []
        # Go over each current step
        for i, amp in enumerate(currents_nA):
            # Perform current injection while capturing firing rate
            cell = self._create_cell()
            t_vec_loop, v_vec_loop = self._setup_recording(cell)
            iclamp = h.IClamp(cell.soma(0.5))
            iclamp.delay, iclamp.dur, iclamp.amp = 50, stim_time, amp

            _balance_leak_currents(cell, rest_v)
            h.continuerun(stim_time)

            s_times = np.array(cell.spiketimes)
            s_times = s_times[(s_times >= iclamp.delay) & (s_times <= iclamp.delay + iclamp.dur)]
            freq = len(s_times) / (iclamp.dur / 1000.0)
            frequencies.append(freq)

            # Calculate instantaneous firing rate
            if len(s_times) > 1:
                isis = np.diff(s_times)
                inst_rates.append(1000.0 / np.min(isis))
            else:
                inst_rates.append(0.0)

            # Detecting AP collapse for too large injected current
            if freq < max_freq * 0.5 and max_freq > 0:
                if collapse_idx == len(currents_nA):
                    collapse_idx = i
            # Record measures just before AP collapse
            if freq > max_freq and collapse_idx == len(currents_nA):
                max_freq = freq
                peak_amp = amp
                best_t = np.array(t_vec_loop)
                best_v = np.array(v_vec_loop)
                best_spikes = s_times
        frequencies = np.array(frequencies)
        inst_rates = np.array(inst_rates)
        # Calculating metrics only based on F-I range with no collapse
        valid_indices = np.arange(collapse_idx)
        active_idx = valid_indices[frequencies[valid_indices] > 0]
        peak_inst_rate = np.max(inst_rates[active_idx]) if len(active_idx) > 0 else 0.0
        # F-I gain over 50pA (legacy from Burton & Urban)
        fi_gain_50pA = 0.0
        slope, intercept = 0.0, 0.0
        if len(active_idx) > 1:
            slope, intercept = np.polyfit(currents_nA[active_idx], frequencies[active_idx], 1)
            fi_gain_50pA = slope * 0.05

        # PART 3: Plot
        if not self.optimize_mode:
            fig, axes = plt.subplots(3, 1, figsize=(8, 10))
            if getattr(self, 'param_str', None):
                fig.suptitle(f"{self.cell_type_name} AP Train Properties\n{self.param_str}", fontsize=10)

            ax = axes[0]
            ax.plot(t_arr_rheo, v_arr_rheo, 'k-')
            ax.axvspan(50, 50 + stim_time, color='gray', alpha=0.1, label='Stimulus Window')
            if not np.isnan(first_spike_t):
                ax.plot([50, first_spike_t], [rest_v, rest_v], 'r--', lw=2, label=f'Latency: {rheobase_latency:.1f} ms')
                ax.plot(first_spike_t, rest_v, 'ro')
            ax.set_title(f"Rheobase Trace ({rheobase_nA * 1000:.1f} pA)")
            ax.set_ylabel("Voltage (mV)")
            ax.legend(loc="upper right")
            ax.grid(True, alpha=0.3)

            ax = axes[1]
            if best_t is not None:
                ax.plot(best_t, best_v, 'k-')
                ax.axvspan(50, 50 + stim_time, color='gray', alpha=0.1)
                ax.plot(best_spikes, [0] * len(best_spikes), 'rx', ms=8, label='Spikes')
                ax.set_title(f"Peak Firing Before Collapse (Amp: {peak_amp * 1000:.1f} pA | Freq: {max_freq:.1f} Hz)")
            else:
                ax.set_title("Cell did not fire")
            ax.set_ylabel("Voltage (mV)")
            ax.legend(loc="upper right")
            ax.grid(True, alpha=0.3)

            ax = axes[2]
            # Plot invalid/collapsed points as translucent, and valid points as solid
            ax.plot(currents_nA * 1000, frequencies, 'ko-', label='Raw Data', alpha=0.3)
            ax.plot(currents_nA[valid_indices] * 1000, frequencies[valid_indices], 'ko', label='Pre-Collapse Data')
            if len(active_idx) > 1:
                fit_x = currents_nA[active_idx] * 1000
                fit_y = slope * currents_nA[active_idx] + intercept
                ax.plot(fit_x, fit_y, 'r--', label=f'Linear Fit (Gain: {fi_gain_50pA:.1f} Hz/50pA)')
            ax.set_title(f"F-I Curve (Peak Inst. Rate: {peak_inst_rate:.1f} Hz)")
            ax.set_xlabel("Injected Current (pA)")
            ax.set_ylabel("Frequency (Hz)")
            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(self.save_dir / f"{self.cell_type_name}_AP_Train.png", dpi=150)
            plt.close()

        return {
            'rheobase_pA': rheobase_nA * 1000,
            'rheobase_latency_ms': rheobase_latency,
            'peak_inst_rate_Hz': peak_inst_rate,
            'fi_gain_50pA': fi_gain_50pA,
            'collapse_current_pA': currents_nA[collapse_idx] * 1000 if collapse_idx < len(currents_nA) else np.nan
        }

    def export_summary_csv(self, results: dict):
        # TODO: Not verified
        metrics_order = [
            {"Property": "Resting Potential", "Key": "rmp", "Unit": "mV"},
            {"Property": "Input Resistance", "Key": "rin", "Unit": "MΩ"},
            {"Property": "Membrane Time Constant", "Key": "tau", "Unit": "ms"},
            {"Property": "Spike Threshold", "Key": "threshold_v", "Unit": "mV"},
            {"Property": "Spike Amplitude", "Key": "spike_amp", "Unit": "mV"},
            {"Property": "Spike Half-Width (FWHM)", "Key": "fwhm", "Unit": "ms"},
            {"Property": "Rise Slope", "Key": "rise_slope", "Unit": "mV/ms"},
            {"Property": "Fall Slope", "Key": "fall_slope", "Unit": "mV/ms"},
            {"Property": "AHP Depth", "Key": "ahp_depth", "Unit": "mV"},
            {"Property": "AHP Period", "Key": "ahp_period", "Unit": "ms"},
            {"Property": "Rheobase Current", "Key": "rheobase_pA", "Unit": "pA"},
            {"Property": "Rheobase AP Latency", "Key": "rheobase_latency_ms", "Unit": "ms"},
            {"Property": "Peak inst. Firing Rate", "Key": "peak_inst_rate_Hz", "Unit": "Hz"},
            {"Property": "FI Gain", "Key": "fi_gain_50pA", "Unit": "Hz/50pA"},
            {"Property": "CV_ISI at 20Hz", "Key": "cv_isi_20Hz", "Unit": "Nan"},
        ]

        rows = []
        for item in metrics_order:
            val = results.get(item["Key"], np.nan)

            if isinstance(val, (int, float)) and not np.isnan(val):
                formatted_val = round(val, 3)
            else:
                formatted_val = "NaN"

            rows.append({
                "Property": item["Property"],
                "Value": formatted_val,
                "Unit": item["Unit"]
            })

        df = pd.DataFrame(rows)
        out_path = self.save_dir / f"{self.cell_type_name}_Summary.csv"
        df.to_csv(out_path, index=False)
        print(f"[{self.cell_type_name}] Data exported to {out_path}")

    def generate_parameter_report(self, save_to_file: bool = True) -> str:
        #TODO: Not verified
        """
        Generates a comprehensive, formatted text report of all parameters for the cell,
        including user overrides, cell-level attributes, geometry, passive properties,
        ion reversal potentials, and active mechanism conductances/kinetics.
        """
        cell = self._create_cell()
        lines = []

        # -------------------------------------------------------------
        # Helper formatters & Type Checkers
        # -------------------------------------------------------------
        def is_neuron_obj(obj):
            """Checks if an object or nested container contains NEURON Sections or HocObjects."""
            if obj is None:
                return False
            tname = type(obj).__name__
            tmod = getattr(type(obj), "__module__", "") or ""
            if tname in ("Section", "HocObject") or "hoc" in tmod or "nrn" in tmod:
                return True
            if isinstance(obj, (list, tuple, set)):
                return any(is_neuron_obj(item) for item in obj)
            if isinstance(obj, dict):
                return any(is_neuron_obj(k) or is_neuron_obj(v) for k, v in obj.items())
            return False

        def is_section(obj):
            """Checks if an object is a NEURON Section."""
            return type(obj).__name__ == "Section"

        def format_val(val):
            if isinstance(val, (int, np.integer)):
                return f"{val}"
            elif isinstance(val, (float, np.floating)):
                if abs(val) < 1e-3 and val != 0.0:
                    return f"{val:.3e}"
                elif abs(val) >= 1e4:
                    return f"{val:.2e}"
                else:
                    return f"{val:.4f}".rstrip("0").rstrip(".")
            elif isinstance(val, dict):
                # Format dictionaries without crashing
                formatted_items = [f"{k}: {format_val(v)}" for k, v in val.items()]
                return "{" + ", ".join(formatted_items) + "}"
            elif isinstance(val, (list, tuple, np.ndarray)):
                # Safely check for homogeneous elements without calling set() on unhashable types
                try:
                    unique_vals = set(val)
                    if len(unique_vals) == 1:
                        return format_val(val[0])
                except TypeError:
                    pass
                return "[" + ", ".join(format_val(v) for v in val) + "]"
            return str(val)

        # Retrieve all cell sections robustly
        sections = []
        if hasattr(cell, "all") and cell.all:
            sections = list(cell.all)
        elif hasattr(cell, "soma") and hasattr(cell.soma, "wholetree"):
            sections = list(cell.soma.wholetree())
        else:
            for val in cell.__dict__.values():
                if is_section(val) and val not in sections:
                    sections.append(val)
                elif isinstance(val, (list, tuple)):
                    for item in val:
                        if is_section(item) and item not in sections:
                            sections.append(item)

        # -------------------------------------------------------------
        # 1. Header & Global Simulation Settings
        # -------------------------------------------------------------
        lines.append("=" * 80)
        lines.append(f"CELL PARAMETER REPORT: {self.cell_type_name.upper()}")
        lines.append("=" * 80)
        lines.append(f"Global Physics / Environment:")
        lines.append(f"  • Temperature (celsius) : {self.celsius} °C")
        lines.append(f"  • Time Step (dt)         : {self.dt} ms ({1.0 / self.dt:.0f} steps/ms)")
        lines.append(f"  • Environment Name       : {self.envi_name}")
        lines.append("")

        # -------------------------------------------------------------
        # 2. User Overrides / Cell Parameters Dictionary
        # -------------------------------------------------------------
        lines.append("-" * 80)
        lines.append("1. USER-SUPPLIED OVERRIDES (cell_params)")
        lines.append("-" * 80)
        if self.cell_params:
            for k, v in sorted(self.cell_params.items()):
                lines.append(f"  • {k:<25} = {format_val(v)}")
        else:
            lines.append("  (None provided - relying entirely on cell class defaults)")
        lines.append("")

        # -------------------------------------------------------------
        # 3. Top-Level Cell Instance Attributes
        # -------------------------------------------------------------
        lines.append("-" * 80)
        lines.append("2. TOP-LEVEL CELL INSTANCE ATTRIBUTES")
        lines.append("-" * 80)
        instance_vars = {}
        for k, v in cell.__dict__.items():
            if k.startswith("_") or is_neuron_obj(v):
                continue
            if k in ("attached_gemmules", "gemmshafts", "gemmbodies"):
                continue
            if isinstance(v, (int, float, str, bool, np.number, np.ndarray, list, tuple, dict)):
                instance_vars[k] = v

        if instance_vars:
            for k, v in sorted(instance_vars.items()):
                lines.append(f"  • {k:<25} = {format_val(v)}")
        else:
            lines.append("  (No direct primitive scalar attributes found)")
        lines.append("")

        # -------------------------------------------------------------
        # 4. Detailed Compartment Morphology & Biophysics
        # -------------------------------------------------------------
        lines.append("-" * 80)
        lines.append(f"3. COMPARTMENTS & BIOPHYSICAL PROPERTIES ({len(sections)} sections)")
        lines.append("-" * 80)

        for sec in sections:
            sec_clean_name = sec.name().split(".")[-1]
            psec = sec.psection()

            lines.append(f"\n[ Section: {sec_clean_name} ]")
            lines.append(f"  Geometry:")
            lines.append(f"    • Length (L)       : {sec.L} µm")
            lines.append(f"    • Diameter (diam)  : {sec.diam} µm")
            lines.append(f"    • Segments (nseg)  : {sec.nseg}")

            area_um2 = np.pi * sec.diam * sec.L
            lines.append(f"    • Area             : {area_um2:.1f} µm²")

            lines.append(f"  Passive / Cable:")
            lines.append(f"    • Ra (axial res.)  : {sec.Ra} ohm*cm")
            lines.append(f"    • cm (capacitance) : {sec.cm} µF/cm²")

            # Ion equilibrium potentials & concentrations
            ions = psec.get("ions", {})
            if ions:
                lines.append(f"  Ionic Properties:")
                for ion, ion_params in ions.items():
                    props = [f"{prop}={format_val(vals)}" for prop, vals in ion_params.items()]
                    lines.append(f"    • {ion:<8} : {', '.join(props)}")

            # Density mechanisms & channel conductances
            mechs = psec.get("density_mechs", {})
            if mechs:
                lines.append(f"  Mechanisms Inserted:")
                for mech_name, params in mechs.items():
                    param_strs = [f"{p}={format_val(v)}" for p, v in params.items()]
                    lines.append(f"    • {mech_name:<12} : {', '.join(param_strs)}")

        lines.append("\n" + "=" * 80)
        report_text = "\n".join(lines)

        # -------------------------------------------------------------
        # 5. Output / File Export
        # -------------------------------------------------------------
        if save_to_file:
            out_file = self.save_dir / f"{self.cell_type_name}_Parameters_Report.txt"
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(report_text)
            print(f"[{self.cell_type_name}] Parameter report exported to: {out_file}")

        return report_text