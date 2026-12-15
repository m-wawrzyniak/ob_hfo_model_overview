import logging
import numpy as np
from pynwb.base import TimeSeries
from scipy import signal

logger = logging.getLogger(__name__)

KNOWN_LFP_COMPONENTS: tuple[str, ...] = (
    "total",
    "ampa",
    "nmda",
    "gaba",
    "ik",
    "ina",
    "ica",
    "pas_cap",
)

KNOWN_LFP_POPULATIONS: tuple[str, ...] = (
    "MC",
    "TC",
    "PV",
    "GC",
    "GC_I",
    "GC_II",
    "GC_III",
)

_SOS_FILTER_CACHE: dict[tuple[float, float, float], np.ndarray] = {}


def _get_bandpass_sos(fs: float, hp: float, lp: float) -> np.ndarray:
    """Caches 4th-order Butterworth bandpass SOS coefficients."""
    key = (round(fs, 6), round(hp, 6), round(lp, 6))
    sos = _SOS_FILTER_CACHE.get(key)
    if sos is None:
        sos = signal.butter(4, [hp, lp], btype="bandpass", fs=fs, output="sos")
        _SOS_FILTER_CACHE[key] = sos
    return sos


def _infer_location_from_ts_name(ts_name: str) -> str:
    """Extracts electrode label from 'LFP_<loc>[_<pop>][_<comp>]'."""
    stem = ts_name.removeprefix("LFP_").removesuffix("_filtered")
    parts = stem.split("_")
    if len(parts) > 1 and parts[-1] in KNOWN_LFP_COMPONENTS:
        parts = parts[:-1]
    if len(parts) > 1 and parts[-1] in KNOWN_LFP_POPULATIONS:
        parts = parts[:-1]
    return "_".join(parts) if parts else stem


def extract_lfp_component_name(ts_name: str) -> str:
    """
    Extracts the mechanistic component folder name from an LFP TimeSeries key
    (e.g., 'LFP_ch00_MC_ampa' -> 'ampa', 'LFP_ch00_total' -> 'total',
    'LFP_MCL' -> 'total').
    """
    base = ts_name.removesuffix("_filtered")
    parts = base.split("_")
    if len(parts) >= 2 and parts[-1] in KNOWN_LFP_COMPONENTS:
        return parts[-1]
    return "total"


def resolve_target_lfp_channels(
    proc_module,
    params,
    progress_logger: logging.Logger | None = None,
) -> list[str]:
    """
    Resolves (Location x Population x Component) parameter selectors into
    validated, non-zero raw LFP TimeSeries names present in NWB `ecephys`
    (compatible with both PyNWB ProcessingModule and h5py proxies).
    """
    log = progress_logger or logger
    if proc_module is None:
        return []

    def _is_series(obj) -> bool:
        return hasattr(obj, "data") and obj.data is not None

    available_ts = sorted(
        name
        for name, obj in proc_module.data_interfaces.items()
        if _is_series(obj)
        and name.startswith("LFP_")
        and not name.endswith("_filtered")
    )

    if not available_ts:
        log.info("\t\t NWB 'ecephys' contains 0 raw 'LFP_*' TimeSeries.")
        return []

    # 1. Ordered list of probe channel labels from `lfp_electrodes` (or fallback inference)
    if "lfp_electrodes" in proc_module.data_interfaces:
        raw_chs = proc_module["lfp_electrodes"]["channel"][:]
        all_channels = [
            ch.decode("utf-8") if isinstance(ch, bytes) else str(ch)
            for ch in raw_chs
        ]
    else:
        seen_locs: list[str] = []
        for ts_name in available_ts:
            loc = _infer_location_from_ts_name(ts_name)
            if loc not in seen_locs:
                seen_locs.append(loc)
        all_channels = seen_locs

    # 2. Resolve Locations ("all", 0-based integer indices, or exact channel names)
    loc_sel = getattr(params, "LFP_TARGET_LOCATIONS", "all")
    if loc_sel == "all" or loc_sel is None:
        target_locs = list(all_channels)
    else:
        target_locs = []
        for item in loc_sel:
            if isinstance(item, int):
                if -len(all_channels) <= item < len(all_channels):
                    target_locs.append(all_channels[item])
            elif str(item) in all_channels:
                target_locs.append(str(item))

    # 3. Resolve Populations ("network" -> network-wide sum, plus "MC", "TC", "GC", etc.)
    pop_sel = getattr(params, "LFP_TARGET_POPULATIONS", "all")
    if pop_sel == "all" or pop_sel is None:
        target_pops = ("network",) + KNOWN_LFP_POPULATIONS
    else:
        target_pops = tuple(pop_sel)

    # 4. Resolve Components
    comp_sel = getattr(params, "LFP_TARGET_COMPONENTS", "all")
    if comp_sel == "all" or comp_sel is None:
        target_comps = KNOWN_LFP_COMPONENTS
    else:
        target_comps = tuple(comp_sel)

    skip_zeros = bool(getattr(params, "LFP_SKIP_ZERO_TRACES", True))

    # 5. Match against existing TimeSeries in `ecephys`
    matched: list[str] = []
    skipped_zeros: list[str] = []
    for loc in target_locs:
        for pop in target_pops:
            for comp in target_comps:
                candidates = (
                    [f"LFP_{loc}_{comp}", f"LFP_{loc}"]
                    if pop == "network"
                    else [f"LFP_{loc}_{pop}_{comp}"]
                )
                for ts_name in candidates:
                    obj = proc_module.data_interfaces.get(ts_name)
                    if not _is_series(obj) or len(obj.data) == 0:
                        continue
                    if skip_zeros and np.max(np.abs(obj.data[:])) < 1e-12:
                        if ts_name not in skipped_zeros:
                            skipped_zeros.append(ts_name)
                        continue
                    if ts_name not in matched:
                        matched.append(ts_name)
                    break

    log.info(
        f"\t\t Probe sites in NWB: {all_channels} | "
        f"Filter -> locs={target_locs}, pops={list(target_pops)}, comps={list(target_comps)}"
    )
    if skipped_zeros:
        log.info(f"\t\t Skipped {len(skipped_zeros)} all-zero traces: {skipped_zeros}")
    if not matched:
        log.warning(
            f"\t\t 0 channels matched filter. Sample available series in NWB: {available_ts[:8]}"
        )

    return matched


def filter_and_store_lfp(
    proc_module,
    params,
    raw_signal: np.ndarray,
    filt_name: str,
    filt_desc_prefix: str,
    default_fs: float,
    unit: str = "mV",
    rate: float | None = None,
    start_time: float = 0.0,
    raw_name: str | None = None,
    raw_desc: str = "",
) -> bool:
    """Applies zero-phase Butterworth bandpass filtering and writes/updates TimeSeries in NWB."""
    fs = float(rate) if rate is not None else float(default_fs)
    hp = float(getattr(params, "hp_freq", 10.0))
    lp = min(float(getattr(params, "lp_freq", 250.0)), (fs / 2.0) - 1.0)

    sos = _get_bandpass_sos(fs, hp, lp)
    lfp_filt = signal.sosfiltfilt(sos, raw_signal)

    if raw_name is not None:
        if raw_name in proc_module.data_interfaces:
            proc_module[raw_name].data[:] = raw_signal
        else:
            proc_module.add(
                TimeSeries(
                    name=raw_name,
                    data=raw_signal,
                    unit=unit,
                    starting_time=start_time,
                    rate=fs,
                    description=raw_desc,
                )
            )

    if filt_name in proc_module.data_interfaces:
        proc_module[filt_name].data[:] = lfp_filt
    else:
        proc_module.add(
            TimeSeries(
                name=filt_name,
                data=lfp_filt,
                unit=unit,
                starting_time=start_time,
                rate=fs,
                description=f"{filt_desc_prefix} ({hp}-{lp} Hz)",
            )
        )

    return True


def bandpass_and_store_slfp(
    proc_module,
    params,
    traces: np.ndarray | list[np.ndarray],
    default_fs: float,
    raw_name: str,
    filt_name: str,
    raw_desc: str,
    filt_desc_prefix: str,
    start_time: float = 0.0,
    rate: float | None = None,
) -> bool:
    """
    Averages voltage traces (accepting either a pre-averaged 1D signal, a 2D
    (n_samples, n_cells) matrix, or a list of 1D arrays), applies zero-phase
    Butterworth bandpass filtering, and writes to NWB.
    """
    if isinstance(traces, np.ndarray):
        if traces.ndim == 1:
            slfp_raw = np.asarray(traces, dtype=np.float64)
        elif traces.ndim == 2:
            slfp_raw = np.mean(traces, axis=1, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported trace array dimensionality: {traces.ndim}")
    else:
        slfp_raw = np.mean(np.asarray(traces, dtype=np.float64), axis=0)

    eff_rate = float(rate) if rate is not None else float(default_fs)
    return filter_and_store_lfp(
        proc_module=proc_module,
        params=params,
        raw_signal=slfp_raw,
        filt_name=filt_name,
        filt_desc_prefix=filt_desc_prefix,
        default_fs=default_fs,
        unit="mV",
        rate=eff_rate,
        start_time=start_time,
        raw_name=raw_name,
        raw_desc=raw_desc,
    )