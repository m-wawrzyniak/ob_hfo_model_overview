"""
01_rhd_converter.py

Anti-alias filters and downsamples Intan Technologies (.rhd) recordings, then
converts them into Neurodata Without Borders (.nwb) files compatible with the
project's `ecephys` processing module and HDFView 2.11 (`v108`).
"""

from __future__ import annotations

import datetime
import json
import logging
import re
import time
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
from hdmf.common import DynamicTable
from pynwb import NWBFile, NWBHDF5IO
from pynwb.base import TimeSeries
from scipy import signal

from intanutil.data import (
    calculate_data_size,
    check_end_of_file,
    data_to_result,
    parse_data,
    read_all_data_blocks,
)
from intanutil.filter import apply_notch_filter
from intanutil.header import header_to_result, read_header

from paths import sample_rhd, sample_nwb

logger = logging.getLogger(__name__)


def read_data(filename: str | Path) -> dict:
    """Reads an Intan Technologies RHD2000 data file into a dictionary."""
    tic = time.time()
    filepath = str(filename)

    with open(filepath, "rb") as fid:
        header = read_header(fid)
        data_present, filesize, num_blocks, num_samples = calculate_data_size(
            header, filepath, fid
        )
        if data_present:
            data = read_all_data_blocks(header, num_samples, num_blocks, fid)
            check_end_of_file(filesize, fid)

    result = {}
    header_to_result(header, result)

    if data_present:
        parse_data(header, data)
        apply_notch_filter(header, data)
        data_to_result(header, data, result)

    logger.info(f"Loaded RHD file in {time.time() - tic:.1f} s")
    return result


def _sanitize_nwb_name(raw_name: str) -> str:
    """Replaces characters disallowed in HDF5/NWB object names."""
    return re.sub(r"[^0-9A-Za-z_.-]", "_", raw_name.strip())


def preprocess_signal(
    data: np.ndarray,
    fs_in: float,
    fs_out: float = 2000.0,
    lowpass_freq: float | None = None,
    filter_order: int = 4,
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, float]:
    """
    Applies a zero-phase anti-alias low-pass filter and polyphase decimation to
    1D `(n_samples,)` or 2D `(n_channels, n_samples)` continuous signals.

    Only anti-aliasing required to prevent spectral folding during downsampling
    is applied (no functional notch or high-pass filtering).
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(dtype), float(fs_out)

    squeeze_1d = arr.ndim == 1
    if squeeze_1d:
        arr = arr[np.newaxis, :]

    fs_in = float(fs_in)
    fs_out = float(fs_out)
    if fs_out <= 0 or fs_out > fs_in:
        raise ValueError(f"fs_out ({fs_out} Hz) must be in (0, fs_in={fs_in} Hz].")

    if np.isclose(fs_in, fs_out):
        out = arr.astype(dtype, copy=False)
        return (out[0] if squeeze_1d else out), fs_in

    # 1. Zero-phase anti-alias low-pass filter strictly below target Nyquist
    nyq_in = 0.5 * fs_in
    cutoff_hz = (0.45 * fs_out) if lowpass_freq is None else float(lowpass_freq)
    safe_lp = min(cutoff_hz, nyq_in - 1.0, 0.49 * fs_out)
    if safe_lp <= 0:
        raise ValueError(f"Invalid anti-alias cutoff ({safe_lp} Hz) for fs_out={fs_out} Hz.")

    sos_lp = signal.butter(filter_order, safe_lp, btype="lowpass", fs=fs_in, output="sos")
    arr = signal.sosfiltfilt(sos_lp, arr, axis=-1)

    # 2. Rational polyphase resampling
    ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    arr = signal.resample_poly(arr, up=up, down=down, axis=-1)
    actual_fs_out = fs_in * (up / down)

    out = arr.astype(dtype, copy=False)
    if squeeze_1d:
        out = out[0]
    return out, float(actual_fs_out)


def _extract_digital_edges(
    dig_data: np.ndarray,
    dig_channels: list[dict],
    fs_dig: float,
    start_time_s: float = 0.0,
) -> list[dict]:
    """Extracts rising (0->1) and falling (1->0) edge timestamps at native sample rate."""
    events: list[dict] = []
    if dig_data is None or np.asarray(dig_data).size == 0:
        return events

    mat = np.asarray(dig_data, dtype=np.int8)
    for idx, ch_info in enumerate(dig_channels):
        trace = mat[idx]
        diffs = np.diff(trace, prepend=trace[0])
        edge_indices = np.flatnonzero(diffs != 0)
        if edge_indices.size == 0:
            continue

        ch_name = ch_info.get("custom_channel_name") or ch_info.get("native_channel_name") or f"DIN-{idx:03d}"
        for sample_idx in edge_indices:
            edge_type = "rising" if diffs[sample_idx] > 0 else "falling"
            events.append(
                {
                    "channel": ch_name,
                    "timestamp_s": float(start_time_s + sample_idx / fs_dig),
                    "edge": edge_type,
                    "state": int(trace[sample_idx]),
                }
            )

    events.sort(key=lambda e: e["timestamp_s"])
    return events


def _parse_session_datetime_from_filename(rhd_path: Path) -> datetime.datetime:
    """Parses YYYYMMDD-HHMMSS from Intan filenames like E4SmartboxRecording_20240704-121351.rhd."""
    match = re.search(r"(\d{8})-(\d{6})", rhd_path.stem)
    if match:
        dt = datetime.datetime.strptime(f"{match.group(1)}{match.group(2)}", "%Y%m%d%H%M%S")
        return dt.replace(tzinfo=datetime.timezone.utc)
    return datetime.datetime.now(datetime.timezone.utc)


def convert_rhd_to_nwb(
    input_rhd: str | Path,
    output_nwb: str | Path,
    target_fs: float = 2000.0,
    lowpass_freq: float | None = None,
    filter_order: int = 4,
    include_adc: bool = True,
    skip_flat_adc: bool = True,
    include_dig_events: bool = True,
    lfp_prefix: str = "LFP_",
    hdfview_compatible: bool = True,
    read_data_fn=read_data,
) -> Path:
    """
    Loads an Intan .rhd recording, anti-alias filters and downsamples continuous
    channels via `preprocess_signal`, extracts digital TTL edges at native rate,
    and writes the NWB dataset to `output_nwb`.
    """
    in_path = Path(input_rhd)
    out_path = Path(output_nwb)
    if not in_path.exists():
        raise FileNotFoundError(f"Input RHD file not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"[RHD->NWB] Reading RHD file: {in_path}")
    rhd = read_data_fn(str(in_path))

    freq_params = rhd.get("frequency_parameters", {})
    fs_amp = float(freq_params.get("amplifier_sample_rate", 30000.0))
    aa_cutoff = (0.45 * float(target_fs)) if lowpass_freq is None else float(lowpass_freq)

    notes_payload = {
        "source_rhd": str(in_path),
        "original_amplifier_fs_hz": fs_amp,
        "target_fs_hz": float(target_fs),
        "anti_alias_lowpass_hz": aa_cutoff,
        "intan_notes": rhd.get("notes", {}),
        "frequency_parameters": {
            k: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
            for k, v in freq_params.items()
        },
    }

    nwbfile = NWBFile(
        session_description=f"In vivo Intan RHD recording: {in_path.stem}",
        identifier=in_path.stem,
        session_start_time=_parse_session_datetime_from_filename(in_path),
        notes=json.dumps(notes_payload, default=str),
    )

    ecephys_module = nwbfile.create_processing_module(
        name="ecephys",
        description="Downsampled in vivo LFP, analog ADC, and digital event recordings",
    )

    # 1. Anti-alias filter & downsample Amplifier channels
    amp_channels = rhd.get("amplifier_channels", [])
    amp_data = rhd.get("amplifier_data")
    t_amp = rhd.get("t_amplifier")
    amp_start_s = float(t_amp[0]) if isinstance(t_amp, np.ndarray) and t_amp.size > 0 else 0.0

    if amp_data is not None and len(amp_channels) > 0:
        logger.info(
            f"[RHD->NWB] Downsampling {len(amp_channels)} amplifier channels "
            f"({fs_amp:.0f} Hz -> {target_fs:.0f} Hz, anti-alias LP={aa_cutoff:.1f} Hz)..."
        )
        amp_ds, actual_fs = preprocess_signal(
            data=amp_data,
            fs_in=fs_amp,
            fs_out=target_fs,
            lowpass_freq=lowpass_freq,
            filter_order=filter_order,
            dtype=np.float32,
        )

        elec_table = DynamicTable(
            name="lfp_electrodes",
            description="Metadata for downsampled Intan amplifier channels",
            id=list(range(len(amp_channels))),
        )
        ts_names, custom_names, native_names, ports, streams, impedances = [], [], [], [], [], []

        for idx, ch in enumerate(amp_channels):
            custom = ch.get("custom_channel_name") or f"AMP-{idx:03d}"
            native = ch.get("native_channel_name") or custom
            port = str(ch.get("port_name", ch.get("port_prefix", "")))
            stream = int(ch.get("board_stream", -1))
            imp = float(ch.get("electrode_impedance_magnitude", np.nan))

            ts_name = _sanitize_nwb_name(f"{lfp_prefix}{custom}")
            ts_names.append(ts_name)
            custom_names.append(custom)
            native_names.append(native)
            ports.append(port)
            streams.append(stream)
            impedances.append(imp)

            ecephys_module.add(
                TimeSeries(
                    name=ts_name,
                    data=amp_ds[idx],
                    unit="uV",
                    starting_time=amp_start_s,
                    rate=actual_fs,
                    description=f"Anti-alias downsampled LFP from {custom} (native={native}, port={port})",
                )
            )

        elec_table.add_column(name="timeseries_name", description="Name in ecephys module", data=ts_names)
        elec_table.add_column(name="custom_name", description="Intan custom channel name", data=custom_names)
        elec_table.add_column(name="native_name", description="Intan native channel name", data=native_names)
        elec_table.add_column(name="port", description="Intan headstage port", data=ports)
        elec_table.add_column(name="board_stream", description="Acquisition board stream", data=streams)
        elec_table.add_column(name="impedance_ohm", description="Measured impedance (Ohms)", data=impedances)
        ecephys_module.add(elec_table)

        del amp_ds
    rhd.pop("amplifier_data", None)

    # 2. Anti-alias filter & downsample Board ADC channels
    adc_channels = rhd.get("board_adc_channels", [])
    adc_data = rhd.get("board_adc_data")
    if include_adc and adc_data is not None and len(adc_channels) > 0:
        fs_adc = float(freq_params.get("board_adc_sample_rate", fs_amp))
        t_adc = rhd.get("t_board_adc")
        adc_start_s = float(t_adc[0]) if isinstance(t_adc, np.ndarray) and t_adc.size > 0 else amp_start_s

        adc_mat = np.asarray(adc_data)
        active_indices = [
            i for i in range(len(adc_channels))
            if not skip_flat_adc or float(np.ptp(adc_mat[i])) >= 1e-4
        ]
        if active_indices:
            logger.info(f"[RHD->NWB] Downsampling {len(active_indices)}/{len(adc_channels)} active ADC channels...")
            adc_ds, actual_adc_fs = preprocess_signal(
                data=adc_mat[active_indices],
                fs_in=fs_adc,
                fs_out=target_fs,
                lowpass_freq=lowpass_freq,
                filter_order=filter_order,
                dtype=np.float32,
            )
            for out_row, ch_idx in enumerate(active_indices):
                ch = adc_channels[ch_idx]
                custom = ch.get("custom_channel_name") or f"ADC-{ch_idx:03d}"
                native = ch.get("native_channel_name") or custom
                ecephys_module.add(
                    TimeSeries(
                        name=_sanitize_nwb_name(custom),
                        data=adc_ds[out_row],
                        unit="V",
                        starting_time=adc_start_s,
                        rate=actual_adc_fs,
                        description=f"Anti-alias downsampled board ADC signal {custom} (native={native})",
                    )
                )

    # 3. Extract native-rate Digital Input (DIN) edges
    dig_channels = rhd.get("board_dig_in_channels", [])
    dig_data = rhd.get("board_dig_in_data")
    if include_dig_events and dig_data is not None and len(dig_channels) > 0:
        fs_dig = float(freq_params.get("board_dig_in_sample_rate", fs_amp))
        t_dig = rhd.get("t_dig")
        dig_start_s = float(t_dig[0]) if isinstance(t_dig, np.ndarray) and t_dig.size > 0 else amp_start_s

        events = _extract_digital_edges(dig_data, dig_channels, fs_dig=fs_dig, start_time_s=dig_start_s)
        logger.info(f"[RHD->NWB] Extracted {len(events)} digital input transitions at {fs_dig:.0f} Hz.")
        if events:
            dig_table = DynamicTable(
                name="digital_events",
                description="Rising/falling digital TTL edge timestamps extracted at full native sample rate",
                id=list(range(len(events))),
            )
            dig_table.add_column(name="channel", description="DIN channel name", data=[e["channel"] for e in events])
            dig_table.add_column(name="timestamp_s", description="Event time (seconds)", data=[e["timestamp_s"] for e in events])
            dig_table.add_column(name="edge", description="rising or falling", data=[e["edge"] for e in events])
            dig_table.add_column(name="state", description="New logic state (0 or 1)", data=[e["state"] for e in events])
            ecephys_module.add(dig_table)

    # 4. Write NWB file
    logger.info(f"[RHD->NWB] Writing NWB file to {out_path}...")
    if hdfview_compatible:
        with h5py.File(str(out_path), "w", libver=("earliest", "v108")) as h5f:
            with NWBHDF5IO(file=h5f, mode="w") as io:
                io.write(nwbfile)
    else:
        with NWBHDF5IO(str(out_path), mode="w") as io:
            io.write(nwbfile)

    logger.info(f"[RHD->NWB] Conversion complete: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    """
    sample_rhd = Path(
        "/mnt/nfs/neuroinflab_NAS414-F11A/home/mwawrzyniak/invivo_hfo_data/"
        "RAT443/RAT_443_KET4/E4SmartboxRecording_20240704-121351.rhd"
    )
    sample_nwb = Path("/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/invivo_handling/invivo_data/RAT443_KET4_E.nwb")
    """

    convert_rhd_to_nwb(
        input_rhd=sample_rhd,
        output_nwb=sample_nwb,
        target_fs=2000.0,
    )