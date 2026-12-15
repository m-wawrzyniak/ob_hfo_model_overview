import sys
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from neuron import h

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Adjust if placed in a different subfolder
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.pipe00_parameters.Parameters import Parameters
from src.pipeline.pipe01_setup.SimEnvi import SimEnvi
from src.model.mod00_cells.MC_branched import Mitral
from src.model.mod01_populations.BasePopulation import balance_and_initialize
from src.model.mod03_externals.RespirationInput import RespirationInput
from src.model.mod03_externals.BackgroundPopulation import BackgroundPopulation


class _SingleCellPopShim:
    """Minimal duck-typed population wrapper for a single cell."""

    def __init__(self, cell, name: str = "MC", enabled: bool = True):
        self.name = name
        self.enabled = enabled
        self.nx = 1
        self.ny = 1
        self.flat_cells = [cell]
        self.grid = [[cell]]

    def __len__(self):
        return 1

    def __iter__(self):
        return iter(self.flat_cells)

    def __getitem__(self, idx):
        return self.grid[idx]


def _find_background_expsyn(cell, bckgnd_obj) -> object | None:
    """Finds the ExpSyn created by BackgroundPopulation on the cell for current recording."""
    for attr in ("syns", "synapses"):
        container = getattr(bckgnd_obj, attr, None)
        if container:
            first = container[0]
            return first[0] if isinstance(first, (list, tuple)) else first

    for sec in cell.all:
        for pp in sec.point_processes():
            if pp.hname().startswith("ExpSyn"):
                return pp
    return None


def run_single_mc_drive_test(
    custom_params: dict | None = None,
    enable_respiration: bool = True,
    enable_background: bool = True,
    amp_scale: float = 1.0,
    phase: float = 0.0,
    freq: float | None = None,
    min_range: tuple[float, float] | None = None,
    amp_range: tuple[float, float] | None = None,
    scenario_label: str = "Single MC Drive",
    save_html: str | Path | None = "single_mc_resp_and_bckgnd_test.html",
) -> dict:
    """
    Simulates a single Mitral cell receiving the exact model RespirationInput
    and/or BackgroundPopulation synaptic drive, initialized with balance_and_initialize.
    """
    # 1. Load main model Parameters & NEURON environment
    prm = Parameters(**(custom_params or {}))

    envi = SimEnvi(
        neuron_files_dir=PROJECT_ROOT / "src" / "nrn",
        envi_name="OB_envi",
        celsius=prm.celsius,
        dt=prm.dt,
    )
    envi.prepare_environment(recompile=False)

    # 2. Instantiate single Mitral cell with exact model parameters
    cell = Mitral(gid=0, **prm.MC_PARAMS)
    mc_pop_shim = _SingleCellPopShim(cell, name="MC", enabled=True)

    # 3. Attach exact model RespirationInput (optional)
    resp = None
    stim = None
    i_resp_vec = None
    if enable_respiration:
        resp = RespirationInput(
            target_pop=mc_pop_shim,
            prm=prm,
            cells=[cell],
            column_id=0,
            freq=freq,
            phase=phase,
            amp_scale=amp_scale,
            min_range=min_range,
            amp_range=amp_range,
            target_sec="tuft",
            target_loc=0.0,
        )
        stim = resp.get_cell_stim(cell)
        i_resp_vec = h.Vector().record(stim._ref_i)

    # 4. Attach exact model BackgroundPopulation (optional)
    bckgnd = None
    i_bckgnd_vec = None
    if enable_background:
        bckgnd = BackgroundPopulation(mc_pop_shim, prm)
        bckgnd_syn = _find_background_expsyn(cell, bckgnd)
        if bckgnd_syn is not None:
            i_bckgnd_vec = h.Vector().record(bckgnd_syn._ref_i)

    # 5. Record time, somatic/tuft voltage, and somatic spike times
    t_vec = h.Vector().record(h._ref_t)
    v_soma_vec = h.Vector().record(cell.soma(0.5)._ref_v)
    v_tuft_vec = h.Vector().record(cell.tuft(0.0)._ref_v)

    spike_times = h.Vector()
    nc = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
    nc.threshold = -10.0
    nc.record(spike_times)

    # 6. Balance leak currents at MC_TARGET_VREST and run NEURON
    balance_and_initialize({cell: prm.MC_TARGET_VREST})
    h.continuerun(prm.SIM_TIME)

    t_arr = np.array(t_vec)
    v_soma = np.array(v_soma_vec)
    v_tuft = np.array(v_tuft_vec)
    spikes = np.array(spike_times)

    i_resp_pA = np.array(i_resp_vec) * 1000.0 if i_resp_vec is not None else np.zeros_like(t_arr)
    i_bckgnd_pA = -np.array(i_bckgnd_vec) * 1000.0 if i_bckgnd_vec is not None else np.zeros_like(t_arr)

    # 7. Firing & current diagnostics
    onset = float(prm.STIM_MC_ONSET)
    pre_spikes = spikes[spikes < onset]
    post_spikes = spikes[spikes >= onset]

    pre_dur_s = max(1e-6, onset / 1000.0)
    post_dur_s = max(1e-6, (prm.SIM_TIME - onset) / 1000.0)
    pre_rate_hz = len(pre_spikes) / pre_dur_s
    post_rate_hz = len(post_spikes) / post_dur_s
    peak_inst_hz = (1000.0 / np.min(np.diff(spikes))) if len(spikes) >= 2 else 0.0

    print("\n" + "=" * 60)
    print(f"  SINGLE MC DRIVE: {scenario_label}")
    print("=" * 60)
    print(f"Target V_rest        : {prm.MC_TARGET_VREST:.2f} mV")
    print(f"Respiration Enabled  : {enable_respiration} (amp_scale={amp_scale:.2f})")
    if enable_respiration:
        print(f"  -> I_resp Range    : {i_resp_pA.min():.2f} pA -> {i_resp_pA.max():.2f} pA ({resp.freq:.2f} Hz)")
    print(f"Background Enabled   : {enable_background} (Wb_MC={prm.Wb_MC}, isi={prm.bckgnd_isi_mc} ms)")
    if enable_background and i_bckgnd_vec is not None:
        print(f"  -> I_bckgnd Mean/Pk: {i_bckgnd_pA.mean():.2f} pA / {i_bckgnd_pA.max():.2f} pA")
    print(f"Pre-Onset Rate (<{onset:.0f} ms) : {pre_rate_hz:.2f} Hz ({len(pre_spikes)} spikes)")
    print(f"Post-Onset Rate      : {post_rate_hz:.2f} Hz ({len(post_spikes)} spikes)")
    print(f"Peak Instant. Rate   : {peak_inst_hz:.2f} Hz")
    print(f"Soma V_m Min / Max   : {v_soma.min():.2f} mV / {v_soma.max():.2f} mV")
    print("=" * 60)

    # 8. Optional individual 3-panel Plotly figure
    if save_html is not None:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.24, 0.24, 0.52],
            subplot_titles=[
                f"<b>Tuft Respiratory Drive (min={i_resp_pA.min():.1f} pA, max={i_resp_pA.max():.1f} pA)</b>",
                f"<b>Inward Background Synaptic Current (mean={i_bckgnd_pA.mean():.1f} pA, max={i_bckgnd_pA.max():.1f} pA)</b>",
                f"<b>Mitral V_m (Pre: {pre_rate_hz:.1f} Hz | Post: {post_rate_hz:.1f} Hz | Peak Inst: {peak_inst_hz:.1f} Hz)</b>",
            ],
        )

        fig.add_trace(
            go.Scatter(x=t_arr, y=i_resp_pA, mode="lines", name="I_resp (pA)", line=dict(color="#d97706", width=2.0)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=t_arr, y=i_bckgnd_pA, mode="lines", name="I_bckgnd inward (pA)", line=dict(color="#16a34a", width=1.4)),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(x=t_arr, y=v_tuft, mode="lines", name="V_tuft (mV)", line=dict(color="#60a5fa", width=1.2, dash="dot"), opacity=0.8),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=t_arr, y=v_soma, mode="lines", name="V_soma (mV)", line=dict(color="#111827", width=1.6)),
            row=3, col=1,
        )

        if len(spikes) > 0:
            fig.add_trace(
                go.Scatter(
                    x=spikes,
                    y=np.full_like(spikes, 25.0),
                    mode="markers",
                    name=f"Spikes ({len(spikes)})",
                    marker=dict(color="#dc2626", size=7, symbol="triangle-down"),
                ),
                row=3, col=1,
            )

        fig.update_yaxes(title_text="I_resp (pA)", row=1, col=1)
        fig.update_yaxes(title_text="I_bckgnd (pA)", row=2, col=1)
        fig.update_yaxes(title_text="Voltage (mV)", row=3, col=1)
        fig.update_xaxes(title_text="Time (ms)", row=3, col=1)

        fig.update_layout(
            height=820,
            title_text=f"<b>Single Mitral Cell — {scenario_label}</b>",
            template="plotly_white",
            hovermode="x unified",
        )

        out_path = Path(save_html).resolve()
        fig.write_html(str(out_path), auto_open=False)
        print(f"Saved interactive trace to: {out_path}")

    # Explicitly clear NEURON references before any subsequent scenario run
    del nc, stim, resp, bckgnd, cell

    return {
        "label": scenario_label,
        "t": t_arr,
        "v_soma": v_soma,
        "v_tuft": v_tuft,
        "i_resp_pA": i_resp_pA,
        "i_bckgnd_pA": i_bckgnd_pA,
        "spikes": spikes,
        "pre_rate_hz": pre_rate_hz,
        "post_rate_hz": post_rate_hz,
        "peak_inst_hz": peak_inst_hz,
    }


def run_mc_respiration_scenarios(
    custom_params: dict | None = None,
    amp_scale: float = 1.0,
    phase: float = 0.0,
    freq: float | None = None,
    output_dir: str | Path = ".",
    save_individual_html: bool = True,
) -> dict[str, dict]:
    """
    Runs three single-MC simulations (each with exact RespirationInput + BackgroundPopulation):
      1. 'min':     STIM_MIN_MC_L and STIM_AMP_MC_L (weakest possible cell in population)
      2. 'average': midpoint of [STIM_MIN_MC_L, STIM_MIN_MC_U] and [STIM_AMP_MC_L, STIM_AMP_MC_U]
      3. 'max':     STIM_MIN_MC_U and STIM_AMP_MC_U (strongest possible cell in population)
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prm = Parameters(**(custom_params or {}))
    min_L, min_U = float(prm.STIM_MIN_MC_L), float(prm.STIM_MIN_MC_U)
    amp_L, amp_U = float(prm.STIM_AMP_MC_L), float(prm.STIM_AMP_MC_U)

    min_avg = 0.5 * (min_L + min_U)
    amp_avg = 0.5 * (amp_L + amp_U)

    scenarios = [
        ("min", "1. MIN Drive (L, L)", (min_L, min_L), (amp_L, amp_L), "#2563eb"),
        ("average", "2. AVERAGE Drive (Mid, Mid)", (min_avg, min_avg), (amp_avg, amp_avg), "#16a34a"),
        ("max", "3. MAX Drive (U, U)", (min_U, min_U), (amp_U, amp_U), "#dc2626"),
    ]

    results: dict[str, dict] = {}
    for key, label, m_range, a_range, _ in scenarios:
        html_path = (out_dir / f"single_mc_{key}_drive.html") if save_individual_html else None
        results[key] = run_single_mc_drive_test(
            custom_params=custom_params,
            enable_respiration=True,
            enable_background=True,
            amp_scale=amp_scale,
            phase=phase,
            freq=freq,
            min_range=m_range,
            amp_range=a_range,
            scenario_label=label,
            save_html=html_path,
        )

    # Print side-by-side summary table
    print("\n" + "=" * 78)
    print(f"{'Scenario':<28} | {'I_resp (pA)':<15} | {'Pre (Hz)':>8} | {'Post (Hz)':>9} | {'Peak Inst':>9}")
    print("-" * 78)
    for key, label, _, _, _ in scenarios:
        r = results[key]
        i_str = f"{r['i_resp_pA'].min():.1f} -> {r['i_resp_pA'].max():.1f}"
        print(
            f"{label:<28} | {i_str:<15} | {r['pre_rate_hz']:>8.2f} | "
            f"{r['post_rate_hz']:>9.2f} | {r['peak_inst_hz']:>8.1f} Hz"
        )
    print("=" * 78)

    # Build combined 4-row comparison dashboard (I_resp overlay + 3 V_soma traces)
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=[0.22, 0.26, 0.26, 0.26],
        subplot_titles=[
            "<b>Tuft Respiratory Drive Comparison (pA)</b>",
            f"<b>1. MIN Drive — V_soma (Post: {results['min']['post_rate_hz']:.1f} Hz | Peak Inst: {results['min']['peak_inst_hz']:.1f} Hz)</b>",
            f"<b>2. AVERAGE Drive — V_soma (Post: {results['average']['post_rate_hz']:.1f} Hz | Peak Inst: {results['average']['peak_inst_hz']:.1f} Hz)</b>",
            f"<b>3. MAX Drive — V_soma (Post: {results['max']['post_rate_hz']:.1f} Hz | Peak Inst: {results['max']['peak_inst_hz']:.1f} Hz)</b>",
        ],
    )

    for row_idx, (key, label, _, _, color) in enumerate(scenarios, start=2):
        r = results[key]
        # Top panel: overlay all 3 respiratory current traces
        fig.add_trace(
            go.Scatter(
                x=r["t"],
                y=r["i_resp_pA"],
                mode="lines",
                name=f"{label} I_resp",
                legendgroup=key,
                line=dict(color=color, width=2.0),
            ),
            row=1,
            col=1,
        )
        # Dedicated voltage row per scenario
        fig.add_trace(
            go.Scatter(
                x=r["t"],
                y=r["v_soma"],
                mode="lines",
                name=f"{label} V_soma",
                legendgroup=key,
                line=dict(color=color, width=1.4),
            ),
            row=row_idx,
            col=1,
        )
        if len(r["spikes"]) > 0:
            fig.add_trace(
                go.Scatter(
                    x=r["spikes"],
                    y=np.full_like(r["spikes"], 25.0),
                    mode="markers",
                    name=f"{label} Spikes ({len(r['spikes'])})",
                    legendgroup=key,
                    showlegend=False,
                    marker=dict(color="#111827", size=6, symbol="triangle-down"),
                ),
                row=row_idx,
                col=1,
            )

    fig.update_yaxes(title_text="I_resp (pA)", row=1, col=1)
    for r_i in (2, 3, 4):
        fig.update_yaxes(title_text="V_soma (mV)", range=[-80, 35], row=r_i, col=1)
    fig.update_xaxes(title_text="Time (ms)", row=4, col=1)

    fig.update_layout(
        height=1050,
        title_text="<b>Single Mitral Cell — Min vs. Average vs. Max Respiratory Drive (+ Background)</b>",
        template="plotly_white",
        hovermode="x unified",
    )

    summary_path = out_dir / "single_mc_min_avg_max_comparison.html"
    fig.write_html(str(summary_path), auto_open=False)
    print(f"Saved combined comparison dashboard to: {summary_path}")
    return results


if __name__ == "__main__":
    external_params = {
        "SIM_TIME": 3000.0,     #ms
        "STIM_MIN_MC_L": 2.5e-3,  #nA
        "STIM_MIN_MC_U": 7.5e-3,  #nA
        "STIM_AMP_MC_L": 100e-3,   #nA
        "STIM_AMP_MC_U": 150e-3,   #nA
        "WSTIM_MC": 1.0,       #unitless
        "Wb_MC": 0.6e-3,        #uS
        "STIM_FREQ": 3.0        #Hz
    }

    high_input_variant = {
        # Resting: 8.0Hz; Min. transient: 30.8Hz, Max.transient: 50.9Hz
        "SIM_TIME": 3000.0,     #ms
        "STIM_MIN_MC_L": 0.0,  #nA
        "STIM_MIN_MC_U": 0.0,  #nA
        "STIM_AMP_MC_L": 190e-3,   #nA
        "STIM_AMP_MC_U": 490e-3,   #nA
        "WSTIM_MC": 1.0,       #unitless
        "Wb_MC": 0.8e-3,        #uS
        "STIM_FREQ": 3.0        #Hz
    }

    medium_input_variant = {
        # Resting: 4.0Hz; Min. transient: 20.9Hz, Max.transient: 33.7Hz
        "SIM_TIME": 3000.0,  # ms
        "STIM_MIN_MC_L": 0.0,  # nA
        "STIM_MIN_MC_U": 0.0,  # nA
        "STIM_AMP_MC_L": 100e-3,  # nA
        "STIM_AMP_MC_U": 250e-3,  # nA
        "WSTIM_MC": 1.0,  # unitless
        "Wb_MC": 0.4e-3,  # uS
        "STIM_FREQ": 3.0  # Hz
    }

    low_input_variant = {
        # Resting: 1.0Hz; Min. transient: 10.0Hz; Max. transient: 15.2Hz
        "SIM_TIME": 3000.0,     #ms
        "STIM_MIN_MC_L": 0,  #nA
        "STIM_MIN_MC_U": 0,  #nA
        "STIM_AMP_MC_L": 45e-3,   #nA
        "STIM_AMP_MC_U": 90e-3,   #nA
        "WSTIM_MC": 1.0,       #unitless
        "Wb_MC": 0.1e-3,        #uS
        "STIM_FREQ": 3.0        #Hz
    }

    if 1:
        run_single_mc_drive_test(
            custom_params=medium_input_variant,
            enable_respiration=False,
            enable_background=True,
            save_html="single_mc_background_only.html",
        )

    if 1:
        run_mc_respiration_scenarios(
            custom_params=medium_input_variant,
            amp_scale=1.0,
            output_dir=".",
            save_individual_html=True,
        )