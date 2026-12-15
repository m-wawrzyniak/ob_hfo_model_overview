import paths
import rhd_reader

import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from intanutil.header import read_header, header_to_result
from intanutil.data import calculate_data_size
from invivo_handling import rhd_reader


def inspect_rhd(
    rhd_source: str | Path | dict,
    read_data_fn=None,
    header_only: bool = False,
    max_channels_shown: int | None = None,
) -> dict:
    """
    Inspects the structure, sampling parameters, data array shapes, and channel
    metadata of an Intan Technologies .rhd recording.

    Parameters
    ----------
    rhd_source : str | Path | dict
        Path to the .rhd file, or the dict already returned by `read_data()`.
    read_data_fn : callable, optional
        Reference to `read_data` from your Intan loader module (required if
        `rhd_source` is a file path and `header_only=False`).
    header_only : bool, default False
        If True and `rhd_source` is a path, reads only the header and block
        counts without loading full waveform arrays into RAM.
    max_channels_shown : int | None, default None
        Limit printed channel rows per signal group (None prints all channels).

    Returns
    -------
    dict
        Structured summary of keys, shapes, sampling rates, and channel tables.
    """
    # 1. Load dict or header
    if isinstance(rhd_source, dict):
        res = rhd_source
        source_label = "<in-memory RHD dict>"
        num_samples_info = {}
    else:
        path = Path(rhd_source)
        source_label = str(path)
        if header_only:
            with open(path, "rb") as fid:
                header = read_header(fid)
                data_present, filesize, num_blocks, num_samples = calculate_data_size(
                    header, str(path), fid
                )
            res = {}
            header_to_result(header, res)
            num_samples_info = {
                "data_present": data_present,
                "filesize_mb": filesize / (1024**2),
                "num_blocks": num_blocks,
                "num_samples_per_type": num_samples,
            }
        else:
            if read_data_fn is None:
                raise ValueError("Pass `read_data_fn=read_data` or set `header_only=True`.")
            res = read_data_fn(str(path))
            num_samples_info = {}

    freq_params = res.get("frequency_parameters", {})
    fs_amp = freq_params.get("amplifier_sample_rate", res.get("sample_rate"))

    print("=" * 80)
    print(f"INTAN RHD STRUCTURE REPORT: {source_label}")
    print("=" * 80)

    # 2. Acquisition & Filtering Overview
    print("\n[1] ACQUISITION & FILTER PARAMETERS")
    if fs_amp is not None:
        print(f"  Amplifier sample rate : {fs_amp:,.1f} Hz")
    for k in (
        "aux_input_sample_rate",
        "supply_voltage_sample_rate",
        "board_adc_sample_rate",
        "board_dig_in_sample_rate",
        "actual_lower_bandwidth",
        "actual_upper_bandwidth",
        "dsp_cutoff_frequency",
        "notch_filter_frequency",
    ):
        if k in freq_params:
            print(f"  {k:<28}: {freq_params[k]}")
    if "notch_filter_frequency" in res and "notch_filter_frequency" not in freq_params:
        print(f"  notch_filter_frequency      : {res['notch_filter_frequency']} Hz")
    if num_samples_info:
        print(f"  File size                   : {num_samples_info['filesize_mb']:.2f} MB")
        print(f"  Data blocks                 : {num_samples_info['num_blocks']}")

    # 3. Top-level Dictionary Keys, Types, Shapes & Duration
    print("\n[2] TOP-LEVEL DICTIONARY STRUCTURE")
    print(f"  {'Key':<28} {'Type':<14} {'Shape / Len':<20} {'Dtype / Info'}")
    print("  " + "-" * 76)

    for key, val in res.items():
        t_name = type(val).__name__
        if isinstance(val, np.ndarray):
            shape_str = str(val.shape)
            info_str = f"{val.dtype}"
            # Estimate duration if time vector or amplifier matrix
            if key.startswith("t_") and val.size > 1:
                dur_s = float(val[-1] - val[0])
                info_str += f" | span: {dur_s:.3f} s"
            elif key == "amplifier_data" and fs_amp:
                dur_s = val.shape[-1] / float(fs_amp)
                info_str += f" | dur: {dur_s:.3f} s"
        elif isinstance(val, list):
            shape_str = f"len={len(val)}"
            elem_type = type(val[0]).__name__ if val else "empty"
            info_str = f"list[{elem_type}]"
        elif isinstance(val, dict):
            shape_str = f"keys={len(val)}"
            info_str = ", ".join(list(val.keys())[:4]) + ("..." if len(val) > 4 else "")
        else:
            shape_str = "-"
            info_str = repr(val)

        print(f"  {key:<28} {t_name:<14} {shape_str:<20} {info_str}")

    # 4. Channel Breakdown by Signal Group
    channel_groups = [
        ("Amplifier (Neural/LFP)", "amplifier_channels", "amplifier_data", "t_amplifier"),
        ("Aux Input (Accel/Sensors)", "aux_input_channels", "aux_input_data", "t_aux_input"),
        ("Supply Voltage", "supply_voltage_channels", "supply_voltage_data", "t_supply_voltage"),
        ("Board Analog In (ADC)", "board_adc_channels", "board_adc_data", "t_board_adc"),
        ("Board Digital In", "board_dig_in_channels", "board_dig_in_data", "t_dig"),
        ("Board Digital Out", "board_dig_out_channels", "board_dig_out_data", "t_dig"),
    ]

    print("\n[3] CHANNEL DETAILS")
    summary_channels = {}

    for label, ch_key, data_key, time_key in channel_groups:
        ch_list = res.get(ch_key, [])
        if not ch_list:
            continue

        arr = res.get(data_key)
        t_arr = res.get(time_key)
        arr_info = f"shape={arr.shape}, dtype={arr.dtype}" if isinstance(arr, np.ndarray) else "header-only"
        if isinstance(t_arr, np.ndarray) and t_arr.size > 1:
            fs_est = 1.0 / float(np.median(np.diff(t_arr)))
            arr_info += f", fs={fs_est:,.1f} Hz, dur={t_arr[-1] - t_arr[0]:.2f} s"

        print(f"\n  >> {label} (`{ch_key}` -> `{data_key}`: {arr_info})")
        print(f"     {'Idx':<5} {'Custom Name':<22} {'Native Name':<18} {'Port / Stream':<18} {'Impedance (kΩ)'}")
        print("     " + "-" * 73)

        shown = ch_list if max_channels_shown is None else ch_list[:max_channels_shown]
        group_rows = []
        for idx, ch in enumerate(shown):
            custom = ch.get("custom_channel_name", "-")
            native = ch.get("native_channel_name", "-")
            port = ch.get("port_name", ch.get("port_prefix", "-"))
            stream = ch.get("board_stream", "-")
            imp_ohms = ch.get("electrode_impedance_magnitude")
            imp_str = f"{imp_ohms / 1e3:.1f}" if isinstance(imp_ohms, (int, float)) and imp_ohms > 0 else "-"

            print(f"     {idx:<5} {custom:<22} {native:<18} {f'{port} (s:{stream})':<18} {imp_str}")
            group_rows.append(
                {
                    "index": idx,
                    "custom_name": custom,
                    "native_name": native,
                    "port": port,
                    "stream": stream,
                    "impedance_ohm": imp_ohms,
                }
            )

        if max_channels_shown is not None and len(ch_list) > max_channels_shown:
            print(f"     ... ({len(ch_list) - max_channels_shown} more channels omitted)")

        summary_channels[ch_key] = group_rows

    print("\n" + "=" * 80)
    return {
        "sample_rate_hz": fs_amp,
        "frequency_parameters": freq_params,
        "shapes": {k: v.shape for k, v in res.items() if isinstance(v, np.ndarray)},
        "channels": summary_channels,
    }

def plot_rhd_channel(
    rhd_source: str | Path | dict,
    channel: str | int,
    t_range: tuple[float, float] = (0.0, 0.5),
    signal_group: str = "auto",
    read_data_fn=None,
    downsample_factor: int = 1,
    ax: plt.Axes | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes, np.ndarray, np.ndarray]:
    """
    Plots a single channel from an Intan .rhd recording (amplifier, ADC, DIN,
    DOUT, aux, or supply voltage) within `t_range` (in seconds).

    Parameters
    ----------
    rhd_source : str | Path | dict
        Path to the .rhd file or the dictionary returned by `read_data()`.
    channel : str | int
        Channel custom/native name (e.g., 'AMP-A1-001', 'ADC-001', 'DIN-001')
        or integer index within `signal_group`.
    t_range : tuple[float, float], default (0.0, 0.5)
        Start and end time in seconds `(t_start, t_end)`.
    signal_group : str, default "auto"
        One of {'auto', 'amplifier', 'board_adc', 'board_dig_in',
        'board_dig_out', 'aux_input', 'supply_voltage'}.
        When 'auto' and `channel` is a string, searches all channel lists.
    read_data_fn : callable, optional
        Reference to `read_data` (required if `rhd_source` is a file path).
    downsample_factor : int, default 1
        Optional stride for faster rendering over longer windows.
    ax : matplotlib.axes.Axes, optional
        Existing Axes to draw onto.
    show : bool, default True
        Whether to call `plt.show()`.

    Returns
    -------
    tuple[Figure, Axes, np.ndarray, np.ndarray]
        `(fig, ax, t_window_s, signal_window)`
    """
    if isinstance(rhd_source, dict):
        res = rhd_source
    else:
        if read_data_fn is None:
            raise ValueError("Pass `read_data_fn=read_data` when `rhd_source` is a file path.")
        res = read_data_fn(str(rhd_source))

    group_specs = {
        "amplifier": ("amplifier_channels", "amplifier_data", "t_amplifier", "Amplitude (µV)", "line"),
        "board_adc": ("board_adc_channels", "board_adc_data", "t_board_adc", "Voltage (V)", "line"),
        "board_dig_in": ("board_dig_in_channels", "board_dig_in_data", "t_dig", "Logic State", "step"),
        "board_dig_out": ("board_dig_out_channels", "board_dig_out_data", "t_dig", "Logic State", "step"),
        "aux_input": ("aux_input_channels", "aux_input_data", "t_aux_input", "Voltage (V)", "line"),
        "supply_voltage": ("supply_voltage_channels", "supply_voltage_data", "t_supply_voltage", "Voltage (V)", "line"),
    }

    resolved_group = None
    ch_idx = None
    ch_meta = None

    # Resolve channel index and signal group
    if isinstance(channel, int):
        if signal_group == "auto":
            signal_group = "amplifier"
        if signal_group not in group_specs:
            raise ValueError(f"Unknown signal_group '{signal_group}'.")
        ch_key, _, _, _, _ = group_specs[signal_group]
        ch_list = res.get(ch_key, [])
        if not (0 <= channel < len(ch_list)):
            raise IndexError(f"Channel index {channel} out of range for '{signal_group}' (len={len(ch_list)}).")
        resolved_group = signal_group
        ch_idx = channel
        ch_meta = ch_list[ch_idx]
    else:
        search_groups = list(group_specs.keys()) if signal_group == "auto" else [signal_group]
        target = channel.strip()
        for grp in search_groups:
            ch_key, _, _, _, _ = group_specs[grp]
            for idx, info in enumerate(res.get(ch_key, [])):
                if target in (info.get("custom_channel_name"), info.get("native_channel_name")):
                    resolved_group = grp
                    ch_idx = idx
                    ch_meta = info
                    break
            if resolved_group is not None:
                break
        if resolved_group is None:
            raise KeyError(f"Channel '{channel}' not found in RHD recording.")

    _, data_key, time_key, ylabel, plot_kind = group_specs[resolved_group]
    data_mat = np.asarray(res[data_key])
    t_vec = np.asarray(res[time_key])

    # Slice requested time window [t_start, t_end]
    t0, t1 = float(t_range[0]), float(t_range[1])
    mask = (t_vec >= t0) & (t_vec <= t1)
    if not np.any(mask):
        raise ValueError(f"No samples found in t_range=({t0}, {t1}) s (recording span: {t_vec[0]:.3f}–{t_vec[-1]:.3f} s).")

    step = max(1, int(downsample_factor))
    t_win = t_vec[mask][::step]
    y_win = data_mat[ch_idx, mask][::step]

    # Plot
    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 4))
    else:
        fig = ax.figure

    custom_name = ch_meta.get("custom_channel_name", str(channel))
    native_name = ch_meta.get("native_channel_name", "")
    name_label = f"{custom_name} ({native_name})" if native_name and native_name != custom_name else custom_name

    if plot_kind == "step":
        ax.step(t_win, y_win.astype(int), where="post", color="crimson", linewidth=1.2)
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.15, 1.15)
    else:
        color = "steelblue" if resolved_group == "board_adc" else "black"
        ax.plot(t_win, y_win, color=color, linewidth=0.8)

    ax.set_xlim(t0, t1)
    ax.set_xlabel("Time (s)", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    ax.set_title(f"{name_label} [{resolved_group}] | {t0:.3f}–{t1:.3f} s", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    if show:
        plt.show()

    return fig, ax, t_win, y_win


if __name__ == "__main__":
    meta = inspect_rhd(paths.sample_signal, header_only=True)
    rhd_data = rhd_reader.read_data(paths.sample_signal)
    #plot_rhd_channel(rhd_data, channel="AMP-A1-001", t_range=(2.0, 2.5))
    #plot_rhd_channel(rhd_data, channel="ADC-001", t_range=(2.0, 2.5))
    #plot_rhd_channel(rhd_data, channel="DIN-001", t_range=(2.0, 2.5))

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for ax, ch in zip(axes, ["AMP-A1-001", "ADC-001", "DIN-001"]):
        plot_rhd_channel(rhd_data, channel=ch, t_range=(2.0, 2.5), ax=ax, show=False)
    plt.show()