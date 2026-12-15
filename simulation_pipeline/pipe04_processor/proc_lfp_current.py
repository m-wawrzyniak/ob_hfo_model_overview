import logging
import numpy as np

from src.pipeline.pipe04_processor.proc_lfp_handler import filter_and_store_lfp, resolve_target_lfp_channels
from src.pipeline.pipe04_processor.proc_spectral_analysis import compute_spectral_analysis, compute_wavelet_analysis

logger = logging.getLogger(__name__)


def process_currentbased_lfps(
    proc_module,
    params,
    default_fs: float,
    t_start: float,
    t_stop: float,
    bands: dict[str, tuple[float, float]],
    cycle_anchor_ms: float,
    cycle_period_ms: float,
    stim_freq: float,
    progress_logger: logging.Logger | None = None,
) -> list[str]:
    """
    Filters and runs spectral/wavelet analysis only on the extracellular LFP
    TimeSeries selected by (LFP_TARGET_LOCATIONS x LFP_TARGET_POPULATIONS x LFP_TARGET_COMPONENTS).
    """
    log = progress_logger or logger
    raw_lfp_names = resolve_target_lfp_channels(proc_module, params, progress_logger=log)

    if not raw_lfp_names:
        log.info("\t\t No matching non-zero extracellular 'LFP_*' TimeSeries to process.")
        return []

    total_ch = len(raw_lfp_names)
    processed_channels: list[str] = []

    for idx, raw_name in enumerate(raw_lfp_names, start=1):
        log.info(f"\t\t [{idx}/{total_ch}] {raw_name}")
        ts = proc_module[raw_name]
        raw_data = np.asarray(ts.data[:], dtype=np.float64)
        rate = float(ts.rate) if getattr(ts, "rate", None) else float(default_fs)
        start_time = float(getattr(ts, "starting_time", 0.0))
        unit = getattr(ts, "unit", "uV") or "uV"

        filt_name = f"{raw_name}_filtered"
        psd_name = f"pwr_spectrum_{raw_name}"
        bands_name = f"pwr_bandwidths_{raw_name}"
        wavelet_name = f"wavelet_power_{raw_name}"

        filter_and_store_lfp(
            proc_module=proc_module,
            params=params,
            raw_signal=raw_data,
            filt_name=filt_name,
            filt_desc_prefix=f"Bandpass-filtered extracellular {raw_name}",
            default_fs=default_fs,
            unit=unit,
            rate=rate,
            start_time=start_time,
        )
        compute_spectral_analysis(
            proc_module=proc_module,
            t_start=t_start,
            t_stop=t_stop,
            bands=bands,
            lfp_name=filt_name,
            psd_name=psd_name,
            bands_name=bands_name,
        )
        compute_wavelet_analysis(
            proc_module=proc_module,
            t_start=t_start,
            t_stop=t_stop,
            cycle_anchor_ms=cycle_anchor_ms,
            cycle_period_ms=cycle_period_ms,
            stim_freq=stim_freq,
            lfp_name=filt_name,
            wavelet_name=wavelet_name,
        )
        processed_channels.append(raw_name)

    return processed_channels