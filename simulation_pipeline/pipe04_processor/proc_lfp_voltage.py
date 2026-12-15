import logging
import numpy as np
from pynwb.base import TimeSeries

from src.pipeline.pipe04_processor.proc_lfp_handler import bandpass_and_store_slfp

logger = logging.getLogger(__name__)


def _collect_voltage_mean(
    proc_module,
    packed_candidates: tuple[str, ...],
    packed_prefix: str | None,
    legacy_prefixes: tuple[str, ...],
) -> tuple[np.ndarray | None, int, float, float]:
    """
    Extracts the sample-wise mean across matching intracellular voltage traces,
    supporting both packed 2D TimeSeries (shape: (n_samples, n_items)) written by
    NWBExporter and legacy 1D per-cell TimeSeries.
    Returns (mean_1d_or_None, n_traces, rate, start_time).
    """
    interfaces = proc_module.data_interfaces
    running_sum: np.ndarray | None = None
    total_count = 0
    rate = 0.0
    start_time = 0.0

    # 1. Check packed 2D matrix TimeSeries (e.g. 'V_soma_MC', 'V_soma_TC', 'V_mc_syn')
    seen_packed: set[str] = set()
    packed_names = list(packed_candidates)
    if packed_prefix is not None:
        packed_names.extend(
            name
            for name, obj in interfaces.items()
            if isinstance(obj, TimeSeries)
            and name.startswith(packed_prefix)
            and obj.data.ndim == 2
        )

    for name in packed_names:
        if name in seen_packed or name not in interfaces:
            continue
        obj = interfaces[name]
        if not isinstance(obj, TimeSeries) or obj.data.ndim != 2:
            continue
        seen_packed.add(name)

        mat = np.asarray(obj.data[:], dtype=np.float64)
        if mat.size == 0 or mat.shape[1] == 0:
            continue

        col_sum = np.sum(mat, axis=1)
        running_sum = col_sum if running_sum is None else (running_sum + col_sum)
        total_count += int(mat.shape[1])
        if rate == 0.0:
            rate = float(obj.rate) if getattr(obj, "rate", None) else 0.0
            start_time = float(getattr(obj, "starting_time", 0.0))

    if running_sum is not None and total_count > 0:
        return running_sum / float(total_count), total_count, rate, start_time

    # 2. Fallback: legacy 1D per-cell TimeSeries (e.g. 'V_soma_MC_0_0', 'V_mc_syn_...')
    legacy_traces: list[np.ndarray] = []
    for name, obj in interfaces.items():
        if not isinstance(obj, TimeSeries) or obj.data.ndim != 1:
            continue
        if any(name.startswith(pref) for pref in legacy_prefixes):
            arr = np.asarray(obj.data[:], dtype=np.float64)
            if arr.size > 0:
                legacy_traces.append(arr)
                if rate == 0.0:
                    rate = float(obj.rate) if getattr(obj, "rate", None) else 0.0
                    start_time = float(getattr(obj, "starting_time", 0.0))

    if legacy_traces:
        mean_1d = np.mean(np.vstack(legacy_traces), axis=0)
        return mean_1d, len(legacy_traces), rate, start_time

    return None, 0, 0.0, 0.0


def compute_somatic_slfp(proc_module, params, default_fs: float) -> bool:
    """Computes sLFP by averaging principal somatic membrane potentials (MC/TC)."""
    logger.info("[Processor] Computing sLFP from principal somatic traces in NWB...")

    mean_trace, n_cells, rate, start_time = _collect_voltage_mean(
        proc_module,
        packed_candidates=("V_soma_MC", "V_soma_TC"),
        packed_prefix=None,
        legacy_prefixes=("V_soma_MC_", "V_soma_TC_"),
    )

    if mean_trace is None:
        mean_trace, n_cells, rate, start_time = _collect_voltage_mean(
            proc_module,
            packed_candidates=(),
            packed_prefix="V_soma_",
            legacy_prefixes=("V_soma_",),
        )

    if mean_trace is None:
        logger.error("[Processor] No somatic traces available in NWB to construct sLFP.")
        return False

    logger.info(f"[Processor] Averaged {n_cells} somatic voltage traces for sLFP.")
    return bandpass_and_store_slfp(
        proc_module=proc_module,
        params=params,
        traces=mean_trace,
        default_fs=default_fs,
        raw_name="sLFP_raw",
        filt_name="sLFP_filtered",
        raw_desc="Raw population-averaged somatic local field potential",
        filt_desc_prefix="Bandpass-filtered somatic synthetic LFP",
        start_time=start_time,
        rate=rate if rate > 0.0 else default_fs,
    )


def compute_mc_syn_slfp(proc_module, params, default_fs: float) -> bool:
    """
    Computes dendritic/synaptic-site sLFP by averaging membrane potentials
    recorded at presynaptic MC lateral dendrite synapse sites (V_mc_syn).
    """
    logger.info("[Processor] Computing dendritic sLFP from MC synapse-site traces (V_mc_syn)...")

    mean_trace, n_sites, rate, start_time = _collect_voltage_mean(
        proc_module,
        packed_candidates=("V_mc_syn",),
        packed_prefix=None,
        legacy_prefixes=("V_mc_syn_",),
    )

    if mean_trace is None:
        logger.warning(
            "[Processor] No 'V_mc_syn' traces found in NWB ecephys. "
            "Skipping MC synapse-site sLFP."
        )
        return False

    logger.info(f"[Processor] Averaging {n_sites} MC lateral dendrite synapse traces.")
    return bandpass_and_store_slfp(
        proc_module=proc_module,
        params=params,
        traces=mean_trace,
        default_fs=default_fs,
        raw_name="sLFP_mc_syn_raw",
        filt_name="sLFP_mc_syn_filtered",
        raw_desc="Raw MC lateral-dendrite synapse-site averaged local field potential",
        filt_desc_prefix="Bandpass-filtered MC synapse-site synthetic LFP",
        start_time=start_time,
        rate=rate if rate > 0.0 else default_fs,
    )