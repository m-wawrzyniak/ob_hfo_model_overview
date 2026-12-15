"""
vivo04_processor.py

Post-conversion signal processor for in vivo NWB files.
Applies optional mains notch + bandpass filtering, Welch PSD + canonical band AUC
integration, and Morlet wavelet spectrograms across all `LFP_*` TimeSeries in
`processing["ecephys"]`, writing derived tables back into the NWB container.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from pynwb import NWBHDF5IO
from pynwb.base import TimeSeries
from scipy import signal
from hdmf.common import DynamicTable
from scipy.fft import fft, ifft

from src.pipeline.pipe04_processor.proc_lfp_handler import filter_and_store_lfp
from src.pipeline.pipe04_processor.proc_spectral_analysis import (
    compute_spectral_analysis,
)

import paths

logger = logging.getLogger(__name__)


class InVivoProcessor:
    """
    Processes in vivo LFP TimeSeries (`LFP_*`) stored in `nwbfile.processing["ecephys"]`
    and appends filtered traces, Welch PSDs, band AUCs, and Morlet wavelet tables
    directly back into the NWB file.
    """

    def __init__(
        self,
        nwb_path: str | Path,
        t_range_s: tuple[float, float] | None = None,
        hp_freq: float = 2.0,
        lp_freq: float = 250.0,
        notch_freq: float | None = 50.0,
        notch_harmonics: bool = True,
        notch_q: float = 30.0,
        target_channels: list[str] | None = None,
        compute_wavelet: bool = True,
        resp_freq_hz: float = 0.0,
        cycle_anchor_s: float = 0.0,
        bands: dict[str, tuple[float, float]] | None = None,
        hdfview_compatible: bool = True,
        custom_logger: logging.Logger | None = None,
    ):
        """
        Parameters
        ----------
        nwb_path : str | Path
            Path to the converted (and probe-mapped) `.nwb` file.
        t_range_s : tuple[float, float] | None, default None
            Analysis window `(t_start_s, t_end_s)` in seconds for PSD & wavelets.
            If None, analyzes the full recording duration.
        hp_freq : float, default 2.0
            High-pass cutoff (Hz) for zero-phase Butterworth bandpass filtering.
        lp_freq : float, default 250.0
            Low-pass cutoff (Hz) for zero-phase Butterworth bandpass filtering.
        notch_freq : float | None, default 50.0
            Fundamental mains frequency (Hz) to remove before bandpass filtering
            (set None to disable).
        notch_harmonics : bool, default True
            If True and `notch_freq` is set, also notches 100 Hz, 150 Hz, 200 Hz
            up to `lp_freq`.
        notch_q : float, default 30.0
            Quality factor for IIR notch filter(s).
        target_channels : list[str] | None, default None
            Optional subset of channel names to process (e.g. `["LFP_AMP-A1-001"]`).
            If None, processes all raw `LFP_*` TimeSeries in `ecephys`.
        compute_wavelet : bool, default True
            Whether to compute and store Morlet wavelet matrices. Note: for long
            recordings (>120 s) across 64 channels, restrict `t_range_s` or set
            False to keep NWB file size manageable.
        resp_freq_hz : float, default 0.0
            Respiration frequency (Hz) if cycle-averaged wavelets are desired
            (`0.0` skips cycle-averaging).
        cycle_anchor_s : float, default 0.0
            Reference timestamp (seconds) anchoring respiration cycle phase 0.
        bands : dict[str, tuple[float, float]] | None, default None
            Canonical frequency bands (defaults to OB Theta/Beta/LowGamma/HighGamma/HFO/Total).
        hdfview_compatible : bool, default True
            Opens HDF5 with `libver=("earliest", "v108")` for HDFView 2.11 support.
        """
        self.nwb_path = Path(nwb_path)
        self.logger = custom_logger or logger

        self.t_range_s = t_range_s
        self.hp_freq = float(hp_freq)
        self.lp_freq = float(lp_freq)
        self.notch_freq = float(notch_freq) if (notch_freq is not None and notch_freq > 0) else None
        self.notch_harmonics = bool(notch_harmonics)
        self.notch_q = float(notch_q)
        self.target_channels = set(target_channels) if target_channels is not None else None
        self.compute_wavelet = bool(compute_wavelet)
        self.hdfview_compatible = bool(hdfview_compatible)

        # Respiration cycle parameters (converted to ms for shared spectral_analysis helpers)
        self.stim_freq = float(resp_freq_hz)
        self.cycle_anchor_ms = float(cycle_anchor_s) * 1000.0
        self.cycle_period_ms = (1000.0 / self.stim_freq) if self.stim_freq > 0 else 0.0

        self.bands = bands or {
            "Theta": (3.5, 8.5),
            "Beta": (12.0, 25.0),
            "LowGamma": (25.0, 70.0),
            "HighGamma": (70.0, 100.0),
            "HFO": (130.0, 180.0),
            "Total": (2.0, 230.0),
        }

        # Lightweight namespace matching the attributes read by `filter_and_store_lfp`
        self._filter_params = SimpleNamespace(
            hp_freq=self.hp_freq,
            lp_freq=self.lp_freq,
        )

    def _apply_notch_filters(self, sig: np.ndarray, fs: float) -> np.ndarray:
        """Applies zero-phase IIR notch filter(s) at `notch_freq` and optional harmonics."""
        if self.notch_freq is None:
            return sig

        nyq = 0.5 * fs
        max_harm = int(self.lp_freq // self.notch_freq) if self.notch_harmonics else 1
        out = sig
        for h_idx in range(1, max(1, max_harm) + 1):
            f0 = h_idx * self.notch_freq
            if f0 >= nyq - 1.0:
                break
            b, a = signal.iirnotch(w0=f0, Q=self.notch_q, fs=fs)
            out = signal.filtfilt(b, a, out)
        return out

    def _discover_raw_lfp_channels(self, proc_module) -> list[str]:
        """Finds all raw `LFP_*` TimeSeries in `ecephys`, preserving electrode table order."""
        available = {
            name
            for name, obj in proc_module.data_interfaces.items()
            if isinstance(obj, TimeSeries)
            and name.startswith("LFP_")
            and not name.endswith("_filtered")
            and len(obj.data) > 0
        }

        if self.target_channels is not None:
            available = {
                ch for ch in available
                if ch in self.target_channels or ch.removeprefix("LFP_") in self.target_channels
            }

        # Order according to `lfp_electrodes` if present
        ordered: list[str] = []
        if "lfp_electrodes" in proc_module.data_interfaces:
            df_elec = proc_module["lfp_electrodes"].to_dataframe()
            col = "channel" if "channel" in df_elec.columns else "timeseries_name"
            if col in df_elec.columns:
                for ch in df_elec[col].astype(str):
                    if ch in available and ch not in ordered:
                        ordered.append(ch)

        for ch in sorted(available):
            if ch not in ordered:
                ordered.append(ch)

        return ordered

    def _compute_invivo_wavelet(
            self,
            proc_module,
            lfp_name: str,
            wavelet_name: str,
            t_start_ms: float,
            t_stop_ms: float,
            f_range: tuple[float, float] = (10.0, 250.0),
            n_freqs: int = 90,
            w: float = 21.0,
    ) -> None:
        """
        Computes the adaptive Morlet wavelet spectrogram strictly within
        [t_start_ms, t_stop_ms] without assuming respiration cycles.
        """
        if lfp_name not in proc_module.data_interfaces:
            return

        lfp_ts = proc_module[lfp_name]
        fs = float(lfp_ts.rate)
        start_ms = float(getattr(lfp_ts, "starting_time", 0.0)) * 1000.0
        n_total = len(lfp_ts.data)

        # Slice the target window BEFORE FFT convolution to avoid full-recording RAM spikes
        idx0 = max(0, int(np.floor(((t_start_ms - start_ms) / 1000.0) * fs)))
        idx1 = min(n_total, int(np.ceil(((t_stop_ms - start_ms) / 1000.0) * fs)))
        sig_full = np.asarray(lfp_ts.data[idx0:idx1], dtype=np.float64)
        if sig_full.size < 10:
            return

        # Downsample time axis to ~500 Hz (~2 ms step) for compact NWB storage
        ds_factor = max(1, int(fs / 500.0))
        sig = sig_full[::ds_factor]
        sig = sig - np.mean(sig)
        dt_s = ds_factor / fs
        time_ms = start_ms + (idx0 + np.arange(len(sig)) * ds_factor) * (1000.0 / fs)

        n_samples = len(sig)
        sig_fft = fft(sig)
        freqs = np.linspace(f_range[0], f_range[1], n_freqs)
        power_matrix = np.zeros((len(freqs), n_samples), dtype=np.float32)

        for i, f in enumerate(freqs):
            sigma_t = w / (2.0 * np.pi * f)
            t_wavelet = np.arange(-3.0 * sigma_t, 3.0 * sigma_t, dt_s)
            wavelet = np.exp(2j * np.pi * f * t_wavelet) * np.exp(-(t_wavelet ** 2) / (2.0 * sigma_t ** 2))
            norm_factor = np.sqrt(0.5 * np.sum(np.abs(wavelet) ** 2))
            if norm_factor > 0:
                wavelet /= norm_factor

            conv_res = ifft(sig_fft * fft(wavelet, n_samples))
            conv_res = np.roll(conv_res, -len(t_wavelet) // 2)
            power_matrix[i, :] = (np.abs(conv_res) ** 2).astype(np.float32)

        time_repeated = [time_ms] * len(freqs)
        wavelet_table = DynamicTable(
            name=wavelet_name,
            description=f"Adaptive Morlet Wavelet time-frequency power matrix ({lfp_name})",
            id=list(range(len(freqs))),
        )
        wavelet_table.add_column(name="frequency_hz", description="Analysis frequencies (Hz)", data=freqs)
        wavelet_table.add_column(name="power_matrix", description="Power (n_freqs x n_time)", data=power_matrix)
        wavelet_table.add_column(name="time_ms", description="Time axis (ms)", data=time_repeated)
        proc_module.add(wavelet_table)

    def main_process(self) -> list[str]:
        """
        Executes conditioning, spectral decomposition, and optional wavelet analysis
        on in vivo LFP channels and flushes all derived objects into `self.nwb_path`.
        """
        if not self.nwb_path.exists():
            raise FileNotFoundError(f"Cannot process: NWB file not found at {self.nwb_path}")

        self.logger.info(f"=== Starting In Vivo NWB Processing: {self.nwb_path.name} ===")

        h5_kwargs = {"mode": "a"}
        if self.hdfview_compatible:
            h5_kwargs["libver"] = ("earliest", "v108")

        processed: list[str] = []
        with h5py.File(str(self.nwb_path), **h5_kwargs) as h5f:
            # Remove any previously written wavelet tables so window shape changes never collide
            if self.compute_wavelet and "processing" in h5f and "ecephys" in h5f["processing"]:
                ecephys_grp = h5f["processing"]["ecephys"]
                for key in list(ecephys_grp.keys()):
                    if key.startswith("wavelet_power_"):
                        del ecephys_grp[key]

            with NWBHDF5IO(file=h5f, mode="a") as io:
                nwbfile = io.read()
                if "ecephys" not in nwbfile.processing:
                    raise KeyError("'ecephys' processing module not found in NWB file.")
                proc_module = nwbfile.processing["ecephys"]

                raw_channels = self._discover_raw_lfp_channels(proc_module)
                if not raw_channels:
                    self.logger.warning("[InVivoProcessor] No target 'LFP_*' TimeSeries found in ecephys.")
                    return []

                n_total = len(raw_channels)
                self.logger.info(
                    f"\t Found {n_total} LFP channel(s) | Bandpass: {self.hp_freq}-{self.lp_freq} Hz "
                    f"| Notch: {self.notch_freq or 'OFF'} Hz"
                )

                for idx, raw_name in enumerate(raw_channels, start=1):
                    ts = proc_module[raw_name]
                    raw_data = np.asarray(ts.data[:], dtype=np.float64)
                    fs = float(ts.rate)
                    start_time_s = float(getattr(ts, "starting_time", 0.0))
                    unit = getattr(ts, "unit", "uV") or "uV"
                    dur_s = len(raw_data) / fs

                    # Resolve analysis window in ms
                    if self.t_range_s is not None:
                        t_start_ms = max(0.0, float(self.t_range_s[0]) * 1000.0)
                        t_stop_ms = min(dur_s * 1000.0, float(self.t_range_s[1]) * 1000.0)
                    else:
                        t_start_ms = 0.0
                        t_stop_ms = dur_s * 1000.0

                    self.logger.info(
                        f"\t [{idx}/{n_total}] Processing '{raw_name}' "
                        f"(fs={fs:.0f} Hz, window={t_start_ms / 1000.0:.1f}–{t_stop_ms / 1000.0:.1f} s)..."
                    )

                    # 1. Optional mains notch + zero-phase Butterworth bandpass filter
                    conditioned = self._apply_notch_filters(raw_data, fs=fs)
                    filt_name = f"{raw_name}_filtered"
                    filter_and_store_lfp(
                        proc_module=proc_module,
                        params=self._filter_params,
                        raw_signal=conditioned,
                        filt_name=filt_name,
                        filt_desc_prefix=f"Conditioned LFP ({raw_name})",
                        default_fs=fs,
                        unit=unit,
                        rate=fs,
                        start_time=start_time_s,
                    )

                    # 2. Welch PSD & canonical band power integrations
                    psd_name = f"pwr_spectrum_{raw_name}"
                    bands_name = f"pwr_bandwidths_{raw_name}"
                    compute_spectral_analysis(
                        proc_module=proc_module,
                        t_start=t_start_ms,
                        t_stop=t_stop_ms,
                        bands=self.bands,
                        lfp_name=filt_name,
                        psd_name=psd_name,
                        bands_name=bands_name,
                    )

                    # 3. Windowed Morlet wavelet spectrogram (no respiration cycle assumption)
                    if self.compute_wavelet:
                        wavelet_name = f"wavelet_power_{raw_name}"
                        self._compute_invivo_wavelet(
                            proc_module=proc_module,
                            lfp_name=filt_name,
                            wavelet_name=wavelet_name,
                            t_start_ms=t_start_ms,
                            t_stop_ms=t_stop_ms,
                        )

                    processed.append(raw_name)

                self.logger.info("\t Flushing derived metrics to NWB...")
                io.write(nwbfile)

        self.logger.info(f"=== In Vivo Processing Complete: {len(processed)} channels written to {self.nwb_path} ===")
        return processed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    processor = InVivoProcessor(
        nwb_path=paths.sample_nwb,
        t_range_s=(60.0, 720.0), #(100.0, 160.0),  # e.g., 60 s post-ketamine window (or None for entire file)
        hp_freq=10.0,
        lp_freq=250.0,
        notch_freq=None,#50.0,
        compute_wavelet=True,
    )
    processor.main_process()