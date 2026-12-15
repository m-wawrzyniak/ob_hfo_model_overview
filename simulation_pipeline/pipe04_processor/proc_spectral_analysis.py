import logging
from hdmf.common import DynamicTable
import numpy as np
from scipy import signal
from scipy.fft import fft, ifft

logger = logging.getLogger(__name__)

# Cache (freqs, wavelet_fft_bank, half_lengths) keyed by (n_samples, dt_s, f_min, f_max, n_freqs, w)
_MORLET_BANK_CACHE: dict[
    tuple[int, float, float, float, int, float],
    tuple[np.ndarray, np.ndarray, np.ndarray],
] = {}


def _get_morlet_fft_bank(
    n_samples: int,
    dt_s: float,
    f_range: tuple[float, float],
    n_freqs: int,
    w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precomputes and caches the 2D complex FFT bank (n_freqs x n_samples) of adaptive
    Morlet wavelets so multi-channel wavelet transforms execute via a single batched ifft.
    """
    key = (n_samples, round(dt_s, 10), float(f_range[0]), float(f_range[1]), int(n_freqs), float(w))
    cached = _MORLET_BANK_CACHE.get(key)
    if cached is not None:
        return cached

    freqs = np.linspace(f_range[0], f_range[1], n_freqs)
    wavelet_fft_bank = np.empty((len(freqs), n_samples), dtype=np.complex128)
    half_lengths = np.empty(len(freqs), dtype=np.int64)

    for i, f in enumerate(freqs):
        sigma_t = w / (2.0 * np.pi * f)
        t_wavelet = np.arange(-3.0 * sigma_t, 3.0 * sigma_t, dt_s)
        half_lengths[i] = len(t_wavelet) // 2

        wavelet = np.exp(2j * np.pi * f * t_wavelet) * np.exp(
            -(t_wavelet ** 2) / (2.0 * sigma_t ** 2)
        )
        norm_factor = np.sqrt(0.5 * np.sum(np.abs(wavelet) ** 2))
        if norm_factor > 0.0:
            wavelet /= norm_factor

        wavelet_fft_bank[i, :] = fft(wavelet, n_samples)

    result = (freqs, wavelet_fft_bank, half_lengths)
    _MORLET_BANK_CACHE[key] = result
    return result


def compute_spectral_analysis(
    proc_module,
    t_start: float,
    t_stop: float,
    bands: dict[str, tuple[float, float]],
    lfp_name: str = "sLFP_filtered",
    psd_name: str = "pwr_spectrum",
    bands_name: str = "pwr_bandwidths",
) -> None:
    """Computes Welch's PSD and bandwidth AUCs for a given LFP TimeSeries, storing them as NWB DynamicTables."""
    if lfp_name not in proc_module.data_interfaces:
        logger.warning(f"[Processor] '{lfp_name}' missing. Skipping spectral analysis for '{psd_name}'.")
        return

    lfp_ts = proc_module[lfp_name]
    lfp_data = np.asarray(lfp_ts.data[:], dtype=np.float64)
    rate = float(lfp_ts.rate)
    dt_ms = 1000.0 / rate
    start_ms = float(getattr(lfp_ts, "starting_time", 0.0)) * 1000.0

    time_arr = start_ms + np.arange(len(lfp_data), dtype=np.float64) * dt_ms
    mask = (time_arr >= t_start) & (time_arr <= t_stop)
    active_lfp = lfp_data[mask]

    if len(active_lfp) < int(rate * 0.1):
        active_lfp = lfp_data

    nperseg = min(len(active_lfp), int(rate * 0.5))
    freqs, psd = signal.welch(
        active_lfp,
        fs=rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )

    # 1. Update or Create Welch PSD Table
    if psd_name in proc_module.data_interfaces:
        proc_module[psd_name]["frequency_hz"].data[:] = freqs
        proc_module[psd_name]["power_density"].data[:] = psd
    else:
        psd_table = DynamicTable(
            name=psd_name,
            description=f"Welch Power Spectral Density of {lfp_name}",
            id=list(range(len(freqs))),
        )
        psd_table.add_column(name="frequency_hz", description="Frequency in Hz", data=freqs)
        psd_table.add_column(name="power_density", description="Power spectral density (a.u.)", data=psd)
        proc_module.add(psd_table)

    # 2. Integrate area-under-the-curve per canonical band
    band_names, f_lows, f_highs, abs_powers, frac_powers = [], [], [], [], []
    band_powers_dict: dict[str, float] = {}

    for b_name, (f_low, f_high) in bands.items():
        b_idx = np.where((freqs >= f_low) & (freqs <= f_high))[0]
        val = float(np.trapezoid(psd[b_idx], freqs[b_idx])) if len(b_idx) > 1 else 0.0
        band_powers_dict[b_name] = val

    tot_pwr = band_powers_dict.get(
        "Total", sum(v for k, v in band_powers_dict.items() if k != "Total")
    )
    safe_tot = tot_pwr if tot_pwr > 0.0 else 1.0

    for b_name, (f_low, f_high) in bands.items():
        a_pwr = band_powers_dict[b_name]
        f_pwr = a_pwr / safe_tot if b_name != "Total" else 1.0

        band_names.append(b_name)
        f_lows.append(float(f_low))
        f_highs.append(float(f_high))
        abs_powers.append(a_pwr)
        frac_powers.append(f_pwr)

    if bands_name in proc_module.data_interfaces:
        proc_module[bands_name]["freq_min_hz"].data[:] = f_lows
        proc_module[bands_name]["freq_max_hz"].data[:] = f_highs
        proc_module[bands_name]["absolute_power"].data[:] = abs_powers
        proc_module[bands_name]["fractional_power"].data[:] = frac_powers
    else:
        bands_table = DynamicTable(
            name=bands_name,
            description=f"Absolute and fractional power integration across frequency bands ({lfp_name})",
            id=list(range(len(band_names))),
        )
        bands_table.add_column(name="band", description="Band name", data=band_names)
        bands_table.add_column(name="freq_min_hz", description="Lower frequency cutoff", data=f_lows)
        bands_table.add_column(name="freq_max_hz", description="Upper frequency cutoff", data=f_highs)
        bands_table.add_column(name="absolute_power", description="Integrated area under curve", data=abs_powers)
        bands_table.add_column(name="fractional_power", description="Fraction of total power", data=frac_powers)
        proc_module.add(bands_table)


def upsert_wavelet_table(
    proc_module,
    table_name: str,
    description: str,
    freqs: np.ndarray,
    power_matrix: np.ndarray,
    time_ms: np.ndarray,
    n_cycles: int | None = None,
) -> None:
    """Creates or updates a Morlet wavelet DynamicTable in NWB ecephys."""
    time_repeated = [time_ms] * len(freqs)

    if table_name in proc_module.data_interfaces:
        table = proc_module[table_name]
        table["frequency_hz"].data[:] = freqs
        table["power_matrix"].data[:] = power_matrix
        table["time_ms"].data[:] = time_repeated
        if n_cycles is not None and "n_cycles" in table.colnames:
            table["n_cycles"].data[:] = np.full(len(freqs), n_cycles, dtype=np.int32)
    else:
        wavelet_table = DynamicTable(
            name=table_name,
            description=description,
            id=list(range(len(freqs))),
        )
        wavelet_table.add_column(
            name="frequency_hz",
            description="Analysis frequencies (Hz)",
            data=freqs,
        )
        wavelet_table.add_column(
            name="power_matrix",
            description="Power per frequency across time (n_freqs x n_time)",
            data=power_matrix,
        )
        wavelet_table.add_column(
            name="time_ms",
            description="Time axis (ms)",
            data=time_repeated,
        )
        if n_cycles is not None:
            wavelet_table.add_column(
                name="n_cycles",
                description="Number of complete respiration cycles averaged",
                data=np.full(len(freqs), n_cycles, dtype=np.int32),
            )
        proc_module.add(wavelet_table)


def compute_cycle_averaged_wavelet(
    freqs: np.ndarray,
    power_matrix: np.ndarray,
    time_ms: np.ndarray,
    t_start: float,
    t_stop: float,
    cycle_anchor_ms: float,
    cycle_period_ms: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Slices the continuous Morlet wavelet power matrix into complete respiration
    cycles anchored to STIM_MC_ONSET with period 1000 / STIM_FREQ ms, and averages
    each cycle timepoint across all valid cycles within [t_start, t_stop].
    """
    if cycle_period_ms <= 0.0 or len(time_ms) < 2:
        return np.empty((len(freqs), 0), dtype=np.float32), np.empty(0, dtype=np.float64), 0

    dt_ms = float(time_ms[1] - time_ms[0])
    samples_per_cycle = int(np.floor(cycle_period_ms / dt_ms))
    if samples_per_cycle < 2:
        return np.empty((len(freqs), 0), dtype=np.float32), np.empty(0, dtype=np.float64), 0

    window_start = max(t_start, cycle_anchor_ms)
    window_stop = min(t_stop, float(time_ms[-1]) + dt_ms)

    if window_stop - window_start < cycle_period_ms:
        return np.empty((len(freqs), 0), dtype=np.float32), np.empty(0, dtype=np.float64), 0

    k_first = int(np.ceil((window_start - cycle_anchor_ms) / cycle_period_ms - 1e-9))
    k_last = int(np.floor((window_stop - cycle_anchor_ms) / cycle_period_ms + 1e-9))

    cycle_slices = []
    for k in range(k_first, k_last):
        c_start_ms = cycle_anchor_ms + k * cycle_period_ms
        start_idx = int(np.searchsorted(time_ms, c_start_ms - 1e-6, side="left"))
        end_idx = start_idx + samples_per_cycle

        if start_idx >= 0 and end_idx <= power_matrix.shape[1]:
            cycle_slices.append(power_matrix[:, start_idx:end_idx])

    if not cycle_slices:
        return np.empty((len(freqs), 0), dtype=np.float32), np.empty(0, dtype=np.float64), 0

    avg_power = np.mean(np.stack(cycle_slices, axis=0), axis=0).astype(np.float32)
    cycle_time_ms = np.arange(samples_per_cycle, dtype=np.float64) * dt_ms
    return avg_power, cycle_time_ms, len(cycle_slices)


def compute_wavelet_analysis(
    proc_module,
    t_start: float,
    t_stop: float,
    cycle_anchor_ms: float,
    cycle_period_ms: float,
    stim_freq: float,
    lfp_name: str = "sLFP_filtered",
    wavelet_name: str = "wavelet_power",
    f_range: tuple[float, float] = (10.0, 250.0),
    n_freqs: int = 90,
    w: float = 21.0,
) -> None:
    """
    Computes the adaptive Morlet wavelet time-frequency matrix using a cached FFT
    filter bank and batched ifft, averages it across respiration cycles anchored
    to STIM_MC_ONSET, and stores both matrices in NWB ecephys as DynamicTables.
    """
    if lfp_name not in proc_module.data_interfaces:
        logger.warning(f"[Processor] '{lfp_name}' missing. Skipping wavelet calculation for '{wavelet_name}'.")
        return

    lfp_ts = proc_module[lfp_name]
    lfp_data = np.asarray(lfp_ts.data[:], dtype=np.float64)
    fs = float(lfp_ts.rate)
    dt = 1.0 / fs
    start_ms = float(getattr(lfp_ts, "starting_time", 0.0)) * 1000.0
    time_arr = start_ms + np.arange(len(lfp_data), dtype=np.float64) * (dt * 1000.0)

    # 1. Downsample signal in time (~500 Hz grid) to keep NWB file size compact
    ds_factor = max(1, int(fs / 500.0))
    sig = lfp_data[::ds_factor]
    time_ms = time_arr[::ds_factor]
    dt_s = dt * ds_factor

    sig = sig - np.mean(sig)
    n_samples = len(sig)
    sig_fft = fft(sig)

    # 2. Batched FFT-based Morlet convolution using cached wavelet bank
    freqs, wavelet_fft_bank, half_lengths = _get_morlet_fft_bank(
        n_samples=n_samples,
        dt_s=dt_s,
        f_range=f_range,
        n_freqs=n_freqs,
        w=w,
    )
    conv_mat = ifft(sig_fft[None, :] * wavelet_fft_bank, axis=1)
    power_matrix = np.empty((len(freqs), n_samples), dtype=np.float32)

    for i, shift in enumerate(half_lengths):
        shifted = np.roll(conv_mat[i], -int(shift))
        power_matrix[i, :] = (shifted.real * shifted.real + shifted.imag * shifted.imag).astype(
            np.float32
        )

    # 3. Store full time-series wavelet table in NWB
    upsert_wavelet_table(
        proc_module=proc_module,
        table_name=wavelet_name,
        description=f"Adaptive Morlet Wavelet time-frequency power matrix ({lfp_name})",
        freqs=freqs,
        power_matrix=power_matrix,
        time_ms=time_ms,
    )

    # 4. Compute & store respiration-cycle-averaged wavelet table in NWB
    cycle_avg_power, cycle_time_ms, n_cycles = compute_cycle_averaged_wavelet(
        freqs=freqs,
        power_matrix=power_matrix,
        time_ms=time_ms,
        t_start=t_start,
        t_stop=t_stop,
        cycle_anchor_ms=cycle_anchor_ms,
        cycle_period_ms=cycle_period_ms,
    )
    if n_cycles > 0:
        cycle_table_name = f"{wavelet_name}_cycle_avg"
        logger.info(
            f"[Processor] Averaged {n_cycles} respiration cycles "
            f"(anchor={cycle_anchor_ms:.1f} ms, T={cycle_period_ms:.1f} ms) "
            f"into '{cycle_table_name}'."
        )
        upsert_wavelet_table(
            proc_module=proc_module,
            table_name=cycle_table_name,
            description=(
                f"Respiration-cycle-averaged Morlet Wavelet power ({lfp_name}, "
                f"{n_cycles} cycles anchored at STIM_MC_ONSET={cycle_anchor_ms:.1f} ms, "
                f"STIM_FREQ={stim_freq:.2f} Hz)"
            ),
            freqs=freqs,
            power_matrix=cycle_avg_power,
            time_ms=cycle_time_ms,
            n_cycles=n_cycles,
        )
    else:
        logger.warning(
            f"[Processor] No complete respiration cycles found in "
            f"[{t_start}, {t_stop}] ms for '{wavelet_name}'."
        )