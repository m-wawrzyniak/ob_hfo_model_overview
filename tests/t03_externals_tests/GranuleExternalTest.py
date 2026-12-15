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
from src.model.mod00_cells.GC import Granule
from src.model.mod01_populations.BasePopulation import balance_and_initialize
from src.model.mod03_externals.BackgroundPopulation import BackgroundPopulation


class _SingleCellPopShim:
    """Minimal duck-typed population wrapper for a single cell."""

    def __init__(self, cell, name: str = "GC_I", enabled: bool = True):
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


def run_single_gc_background_test(
    custom_params: dict | None = None,
    attach_gemmule: bool = True,
    gemmule_loc: float = 0.6,
    scenario_label: str | None = None,
    save_html: str | Path | None = "single_gc_background_test.html",
) -> dict:
    """
    Simulates a single Granule cell receiving exact model BackgroundPopulation
    synaptic drive, initialized with balance_and_initialize at GC_TARGET_VREST.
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

    # 2. Instantiate single Granule cell (+ optional gemmule to monitor dendritic Ca/latching)
    cell = Granule(gid=0, **prm.GC_PARAMS)
    gemm_body = cell.add_gemmule(location=gemmule_loc) if attach_gemmule else None
    gc_pop_shim = _SingleCellPopShim(cell, name="GC_I", enabled=True)

    # 3. Attach exact model BackgroundPopulation
    bckgnd = BackgroundPopulation(gc_pop_shim, prm)
    bckgnd_syn = _find_background_expsyn(cell, bckgnd)
    i_bckgnd_vec = h.Vector().record(bckgnd_syn._ref_i) if bckgnd_syn is not None else None

    # 4. Record time, somatic/dendritic/gemmule voltages, [Ca2+]i, and somatic spikes
    t_vec = h.Vector().record(h._ref_t)
    v_soma_vec = h.Vector().record(cell.soma(0.5)._ref_v)
    v_dend_vec = h.Vector().record(cell.dend(gemmule_loc)._ref_v)
    v_gemm_vec = h.Vector().record(gemm_body(0.5)._ref_v) if gemm_body is not None else None
    cai_gemm_vec = (
        h.Vector().record(gemm_body(0.5)._ref_cai)
        if (gemm_body is not None and hasattr(gemm_body(0.5), "_ref_cai"))
        else None
    )

    spike_times = h.Vector()
    nc = h.NetCon(cell.soma(0.5)._ref_v, None, sec=cell.soma)
    nc.threshold = -10.0
    nc.record(spike_times)

    # 5. Balance leak currents at GC_TARGET_VREST and run NEURON
    balance_and_initialize({cell: prm.GC_TARGET_VREST})
    h.continuerun(prm.SIM_TIME)

    t_arr = np.array(t_vec)
    v_soma = np.array(v_soma_vec)
    v_dend = np.array(v_dend_vec)
    v_gemm = np.array(v_gemm_vec) if v_gemm_vec is not None else v_dend
    cai_uM = np.array(cai_gemm_vec) * 1000.0 if cai_gemm_vec is not None else np.zeros_like(t_arr)  # mM -> uM
    spikes = np.array(spike_times)

    # ExpSyn convention: negative = inward -> flip sign so inward > 0 pA
    i_bckgnd_pA = -np.array(i_bckgnd_vec) * 1000.0 if i_bckgnd_vec is not None else np.zeros_like(t_arr)

    # 6. Diagnostics
    sim_dur_s = max(1e-6, prm.SIM_TIME / 1000.0)
    mean_rate_hz = len(spikes) / sim_dur_s
    peak_inst_hz = (1000.0 / np.min(np.diff(spikes))) if len(spikes) >= 2 else 0.0
    mean_depol_mV = float(v_soma.mean() - prm.GC_TARGET_VREST)
    label = scenario_label or f"Wb_GC = {prm.Wb_GC:.2e} uS"

    print("\n" + "=" * 60)
    print(f"  SINGLE GRANULE CELL BACKGROUND TEST: {label}")
    print("=" * 60)
    print(f"Target V_rest        : {prm.GC_TARGET_VREST:.2f} mV")
    print(f"Background Params    : Wb_GC={prm.Wb_GC:.2e} uS | isi={prm.bckgnd_isi_gc} ms | tau={prm.bckgnd_tau_gc} ms")
    if i_bckgnd_vec is not None:
        print(f"Inward I_bckgnd      : mean = {i_bckgnd_pA.mean():.2f} pA | peak = {i_bckgnd_pA.max():.2f} pA")
    print(f"Soma V_m Mean / Shift: {v_soma.mean():.2f} mV ({mean_depol_mV:+.2f} mV from rest)")
    print(f"Soma V_m Min / Max   : {v_soma.min():.2f} mV / {v_soma.max():.2f} mV")
    print(f"Final V_soma (end)   : {v_soma[-1]:.2f} mV")
    if cai_gemm_vec is not None:
        print(f"Gemmule [Ca2+]i      : mean = {cai_uM.mean():.3f} uM | max = {cai_uM.max():.3f} uM")
    print(f"Spontaneous Firing   : {mean_rate_hz:.2f} Hz ({len(spikes)} spikes | peak inst: {peak_inst_hz:.1f} Hz)")
    print("=" * 60)

    # 7. Interactive 3-panel Plotly diagnostic figure
    if save_html is not None:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.25, 0.50, 0.25],
            subplot_titles=[
                f"<b>Inward Background Synaptic Current (mean={i_bckgnd_pA.mean():.1f} pA, max={i_bckgnd_pA.max():.1f} pA)</b>",
                f"<b>Granule Membrane Potential (Mean: {v_soma.mean():.1f} mV [{mean_depol_mV:+.1f} mV] | Rate: {mean_rate_hz:.1f} Hz)</b>",
                f"<b>Gemmule Intracellular [Ca2+]i (max={cai_uM.max():.3f} uM)</b>",
            ],
        )

        fig.add_trace(
            go.Scatter(
                x=t_arr,
                y=i_bckgnd_pA,
                mode="lines",
                name="I_bckgnd inward (pA)",
                line=dict(color="#16a34a", width=1.4),
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=t_arr,
                y=v_gemm,
                mode="lines",
                name=f"V_gemm({gemmule_loc}) (mV)",
                line=dict(color="#60a5fa", width=1.2, dash="dot"),
                opacity=0.85,
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=t_arr,
                y=v_soma,
                mode="lines",
                name="V_soma (mV)",
                line=dict(color="#111827", width=1.6),
            ),
            row=2,
            col=1,
        )

        fig.add_hline(
            y=prm.GC_TARGET_VREST,
            line_dash="dash",
            line_color="#94a3b8",
            annotation_text=f"V_rest ({prm.GC_TARGET_VREST:.1f} mV)",
            row=2,
            col=1,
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
                row=2,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=t_arr,
                y=cai_uM,
                mode="lines",
                name="[Ca2+]i (uM)",
                line=dict(color="#9333ea", width=1.5),
            ),
            row=3,
            col=1,
        )

        fig.update_yaxes(title_text="I_bckgnd (pA)", row=1, col=1)
        fig.update_yaxes(title_text="Voltage (mV)", row=2, col=1)
        fig.update_yaxes(title_text="[Ca2+]i (uM)", row=3, col=1)
        fig.update_xaxes(title_text="Time (ms)", row=3, col=1)

        fig.update_layout(
            height=820,
            title_text=f"<b>Single Granule Cell — Exact Model Background Drive ({label})</b>",
            template="plotly_white",
            hovermode="x unified",
        )

        out_path = Path(save_html).resolve()
        fig.write_html(str(out_path), auto_open=False)
        print(f"Saved interactive trace to: {out_path}")

    # Explicitly clear NEURON references before any subsequent sweep run
    del nc, bckgnd, cell

    return {
        "label": label,
        "wb_gc": float(prm.Wb_GC),
        "t": t_arr,
        "v_soma": v_soma,
        "v_dend": v_dend,
        "v_gemm": v_gemm,
        "cai_uM": cai_uM,
        "i_bckgnd_pA": i_bckgnd_pA,
        "spikes": spikes,
        "mean_v_soma": float(v_soma.mean()),
        "mean_depol_mV": mean_depol_mV,
        "final_v_soma": float(v_soma[-1]),
        "mean_rate_hz": mean_rate_hz,
    }


def run_gc_background_sweep(
    wb_gc_values: list[float],
    base_custom_params: dict | None = None,
    output_dir: str | Path = ".",
    save_individual_html: bool = False,
) -> list[dict]:
    """Sweeps Wb_GC across multiple values and saves a side-by-side comparison plot."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for wb in wb_gc_values:
        params = dict(base_custom_params or {})
        params["Wb_GC"] = wb
        label = f"Wb_GC={wb:.2e} uS"
        html_path = (out_dir / f"single_gc_wb_{wb:.2e}.html") if save_individual_html else None
        results.append(
            run_single_gc_background_test(
                custom_params=params,
                scenario_label=label,
                save_html=html_path,
            )
        )

    print("\n" + "=" * 84)
    print(f"{'Wb_GC (uS)':<16} | {'Mean I (pA)':>11} | {'Mean V (mV)':>11} | {'Shift (mV)':>10} | {'End V (mV)':>10} | {'Rate (Hz)':>9}")
    print("-" * 84)
    for r in results:
        print(
            f"{r['wb_gc']:<16.2e} | {r['i_bckgnd_pA'].mean():>11.2f} | "
            f"{r['mean_v_soma']:>11.2f} | {r['mean_depol_mV']:>+10.2f} | "
            f"{r['final_v_soma']:>10.2f} | {r['mean_rate_hz']:>9.2f}"
        )
    print("=" * 84)

    fig = go.Figure()
    for r in results:
        fig.add_trace(
            go.Scatter(
                x=r["t"],
                y=r["v_soma"],
                mode="lines",
                name=f"{r['label']} (mean={r['mean_v_soma']:.1f} mV, {r['mean_rate_hz']:.1f} Hz)",
                line=dict(width=1.4),
            )
        )

    fig.update_layout(
        height=520,
        title_text="<b>Single Granule Cell — Wb_GC Background Drive Sweep</b>",
        xaxis_title="Time (ms)",
        yaxis_title="Soma Voltage (mV)",
        template="plotly_white",
        hovermode="x unified",
    )

    comp_path = out_dir / "single_gc_wb_sweep_comparison.html"
    fig.write_html(str(comp_path), auto_open=False)
    print(f"Saved Wb_GC sweep comparison to: {comp_path}")
    return results


if __name__ == "__main__":
    my_custom_params = {
        "SIM_TIME": 3000.0,
        "Wb_GC": 2.5e-4,
        "bckgnd_tau_gc": 5.0,
        "bckgnd_isi_gc": 60.0
    }

    # 1. Single GC test with current model Parameters
    run_single_gc_background_test(
        custom_params=my_custom_params,
        attach_gemmule=True,
        save_html="single_gc_background_default.html",
    )

    if 0:
        run_gc_background_sweep(
            wb_gc_values=[0.0, 0.4e-4, 0.7e-4, 1.4e-4],
            base_custom_params={"SIM_TIME": 1500.0},
            output_dir=".",
            save_individual_html=False,
        )