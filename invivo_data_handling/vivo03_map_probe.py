"""
03_map_probe_geometry.py

Maps the 8x8 NeuroNexus A8x8-10mm-200-200-177 channel index matrix onto 3D
column coordinates (x_um, y_um, z_um) via `NeuroNexus88Probe` (subclassing
`BaseLFPProbe`) and writes the resolved electrode coordinates into an `.nwb` file.
"""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
from hdmf.common import DynamicTable
from pynwb import NWBHDF5IO

import paths

logger = logging.getLogger(__name__)

# Rows = shanks (left -> right, 200 um pitch)
# Cols = sites along each shank (deepest -> superficial, 200 um pitch)
CHANNEL_MAP: list[list[int]] = [
    [48, 55, 49, 54, 50, 53, 51, 52],
    [56, 63, 57, 62, 58, 61, 59, 60],
    [33, 40, 32, 41, 35, 39, 37, 36],
    [43, 34, 45, 38, 44, 42, 47, 46],
    [29, 20, 25, 18, 21, 19, 17, 16],
    [23, 30, 22, 31, 24, 28, 27, 26],
    [0,  7,  1,  6,  2,  5,  3,  4],
    [8,  15, 9,  14, 10, 13, 11, 12],
]


class BaseLFPProbe(ABC):
    """
    Abstract interface mapping virtual recording sites from probe-local geometry
    into the 3D coordinate frame of an OBColumn (in um).
    """

    def __init__(self, channel_prefix: str = "ch"):
        self.channel_prefix = channel_prefix

    @abstractmethod
    def get_electrodes(
        self, grid_x: float, grid_y: float
    ) -> dict[str, tuple[float, float, float]]:
        """
        Resolves channel labels to column-space (x, y, z) coordinates in um,
        where z = 0 um corresponds to the Mitral Cell Layer (MCL).
        """

    @abstractmethod
    def get_metadata(self, grid_x: float, grid_y: float) -> dict:
        """Returns serializable probe geometry metadata for NWB/analysis."""


class NeuroNexus88Probe(BaseLFPProbe):
    """
    Maps a 2D channel-index matrix `channel_map_2d` of shape `(n_shanks, n_sites_per_shank)`
    into 3D coordinates `(x_um, y_um, z_um)`.

    Default hardware geometry matches NeuroNexus A8x8-10mm-200-200-177:
      - 8 shanks separated by `dx_pitch_um = 200.0` um (1400 um total width)
      - 8 sites per shank separated by `dz_pitch_um = 200.0` um (1400 um center-to-center span)

    Row `s` (`0..n_shanks-1`) corresponds to shank index from left to right.
    Column `c` (`0..n_sites-1`) corresponds to site index from deepest (bottom)
    to most superficial (top).
    """

    def __init__(
        self,
        channel_map_2d: Sequence[Sequence[int]] = CHANNEL_MAP,
        dx_pitch_um: float = 200.0,
        dz_pitch_um: float = 200.0,
        bottom_left_xyz_um: tuple[float | None, float | None, float] = (None, None, -400.0),
        dy_pitch_um: float = 0.0,
        tilt_deg: tuple[float, float] = (0.0, 0.0),
        channel_labels: Sequence[str] | None = None,
        channel_prefix: str = "LFP_ch",
        probe_model: str = "NeuroNexus_A8x8-10mm-200-200-177",
    ):
        super().__init__(channel_prefix=channel_prefix)
        self.channel_map = np.asarray(channel_map_2d, dtype=int)
        if self.channel_map.ndim != 2:
            raise ValueError(
                f"channel_map_2d must be 2D (n_shanks, n_sites), got shape {self.channel_map.shape}."
            )

        self.n_shanks, self.n_sites = self.channel_map.shape
        self.dx_pitch_um = float(dx_pitch_um)
        self.dy_pitch_um = float(dy_pitch_um)
        self.dz_pitch_um = float(dz_pitch_um)
        self.bottom_left_xyz_um = (
            float(bottom_left_xyz_um[0]) if bottom_left_xyz_um[0] is not None else None,
            float(bottom_left_xyz_um[1]) if bottom_left_xyz_um[1] is not None else None,
            float(bottom_left_xyz_um[2]),
        )
        self.tilt_deg = (float(tilt_deg[0]), float(tilt_deg[1]))
        self.channel_labels = list(channel_labels) if channel_labels is not None else None
        self.probe_model = str(probe_model)

    def _resolve_origin(self, grid_x: float, grid_y: float) -> tuple[float, float, float]:
        """Centers the probe array in (X, Y) if bottom-left X/Y are None."""
        x0, y0, z0 = self.bottom_left_xyz_um
        span_x = (self.n_shanks - 1) * self.dx_pitch_um
        span_y = (self.n_shanks - 1) * self.dy_pitch_um
        if x0 is None:
            x0 = 0.5 * (float(grid_x) - span_x)
        if y0 is None:
            y0 = 0.5 * (float(grid_y) - span_y)
        return x0, y0, z0

    def _label_for_channel_idx(self, ch_idx: int) -> str:
        if self.channel_labels is not None:
            if not (0 <= ch_idx < len(self.channel_labels)):
                raise IndexError(
                    f"Channel index {ch_idx} in channel_map_2d exceeds channel_labels (len={len(self.channel_labels)})."
                )
            return self.channel_labels[ch_idx]
        pad = max(2, len(str(int(self.channel_map.max()))))
        return f"{self.channel_prefix}{ch_idx:0{pad}d}"

    def get_site_records(self, grid_x: float = 1000.0, grid_y: float = 1000.0) -> list[dict]:
        """Returns detailed per-channel records sorted by amplifier channel index."""
        x0, y0, z0 = self._resolve_origin(grid_x, grid_y)
        tan_x = math.tan(math.radians(self.tilt_deg[0]))
        tan_y = math.tan(math.radians(self.tilt_deg[1]))

        records: list[dict] = []
        for s_idx in range(self.n_shanks):
            for c_idx in range(self.n_sites):
                ch_idx = int(self.channel_map[s_idx, c_idx])
                dz = c_idx * self.dz_pitch_um
                xe = x0 + s_idx * self.dx_pitch_um + dz * tan_x
                ye = y0 + s_idx * self.dy_pitch_um + dz * tan_y
                ze = z0 + dz
                records.append(
                    {
                        "channel_idx": ch_idx,
                        "channel": self._label_for_channel_idx(ch_idx),
                        "shank_idx": s_idx,
                        "site_idx": c_idx,
                        "x_um": float(xe),
                        "y_um": float(ye),
                        "z_um": float(ze),
                    }
                )

        records.sort(key=lambda r: r["channel_idx"])
        return records

    def get_electrodes(
        self, grid_x: float = 1000.0, grid_y: float = 1000.0
    ) -> dict[str, tuple[float, float, float]]:
        return {
            rec["channel"]: (rec["x_um"], rec["y_um"], rec["z_um"])
            for rec in self.get_site_records(grid_x=grid_x, grid_y=grid_y)
        }

    def get_metadata(self, grid_x: float = 1000.0, grid_y: float = 1000.0) -> dict:
        x0, y0, z0 = self._resolve_origin(grid_x, grid_y)
        return {
            "probe_type": "NeuroNexus88Probe",
            "probe_model": self.probe_model,
            "n_shanks": self.n_shanks,
            "n_sites_per_shank": self.n_sites,
            "total_sites": int(self.channel_map.size),
            "dx_pitch_um": self.dx_pitch_um,
            "dy_pitch_um": self.dy_pitch_um,
            "dz_pitch_um": self.dz_pitch_um,
            "bottom_left_xyz_um": (x0, y0, z0),
            "tilt_deg": self.tilt_deg,
            "channel_map_2d": self.channel_map.tolist(),
            "electrodes": self.get_electrodes(grid_x, grid_y),
        }


def _default_intan_64_labels(lfp_prefix: str = "LFP_") -> list[str]:
    """Default channel names matching `01_rhd_converter.py` for 64-ch Smartbox recordings."""
    a1 = [f"{lfp_prefix}AMP-A1-{i:03d}" for i in range(1, 33)]
    a1ddr = [f"{lfp_prefix}AMP-A1DDR-{i:03d}" for i in range(1, 33)]
    return a1 + a1ddr


def apply_probe_mapping_to_nwb(
    nwb_path: str | Path,
    dx_pitch_um: float = 200.0,
    dz_pitch_um: float = 200.0,
    bottom_left_xyz_um: tuple[float, float, float] = (0.0, 500.0, -400.0),
    channel_map_2d: Sequence[Sequence[int]] = CHANNEL_MAP,
    dy_pitch_um: float = 0.0,
    tilt_deg: tuple[float, float] = (0.0, 0.0),
    lfp_prefix: str = "LFP_",
    probe_model: str = "NeuroNexus_A8x8-10mm-200-200-177",
) -> NeuroNexus88Probe:
    """
    Attaches 3D coordinates `(x_um, y_um, z_um)`, `shank_idx`, and `site_idx` to
    every channel in `nwb_path` inside `processing["ecephys"]["lfp_electrodes"]`
    and stores the serializable probe geometry in `nwbfile.scratch["probe_geometry"]`.
    """
    nwb_path = Path(nwb_path)
    if not nwb_path.exists():
        raise FileNotFoundError(f"NWB file not found: {nwb_path}")

    existing_meta: dict[str, dict] = {}
    ordered_labels: list[str] = []

    with h5py.File(str(nwb_path), mode="a", libver=("earliest", "v108")) as h5f:
        # 1. Read existing table columns & delete old HDF5 groups BEFORE PyNWB builds its cache
        if "processing" in h5f and "ecephys" in h5f["processing"]:
            ecephys_grp = h5f["processing"]["ecephys"]
            if "lfp_electrodes" in ecephys_grp:
                old_grp = ecephys_grp["lfp_electrodes"]
                name_key = "timeseries_name" if "timeseries_name" in old_grp else "channel"
                if name_key in old_grp:
                    raw_names = old_grp[name_key][:]
                    ordered_labels = [
                        n.decode("utf-8") if isinstance(n, bytes) else str(n)
                        for n in raw_names
                    ]
                    for col in ("custom_name", "native_name", "port", "board_stream", "impedance_ohm"):
                        if col in old_grp:
                            vals = old_grp[col][:]
                            for idx, ch_label in enumerate(ordered_labels):
                                v = vals[idx]
                                if isinstance(v, bytes):
                                    v = v.decode("utf-8")
                                elif isinstance(v, np.generic):
                                    v = v.item()
                                existing_meta.setdefault(ch_label, {})[col] = v
                del ecephys_grp["lfp_electrodes"]

        if "scratch" in h5f and "probe_geometry" in h5f["scratch"]:
            del h5f["scratch"]["probe_geometry"]

        # 2. Open with PyNWB and write the updated table + scratch metadata cleanly
        with NWBHDF5IO(file=h5f, mode="a") as io:
            nwbfile = io.read()
            if "ecephys" not in nwbfile.processing:
                raise KeyError("'ecephys' processing module not found in NWB file.")
            ecephys = nwbfile.processing["ecephys"]

            if not ordered_labels:
                ordered_labels = [
                    k for k in ecephys.data_interfaces.keys() if k.startswith(f"{lfp_prefix}AMP-")
                ] or _default_intan_64_labels(lfp_prefix=lfp_prefix)

            probe = NeuroNexus88Probe(
                channel_map_2d=channel_map_2d,
                dx_pitch_um=dx_pitch_um,
                dz_pitch_um=dz_pitch_um,
                bottom_left_xyz_um=bottom_left_xyz_um,
                dy_pitch_um=dy_pitch_um,
                tilt_deg=tilt_deg,
                channel_labels=ordered_labels,
                channel_prefix=lfp_prefix,
                probe_model=probe_model,
            )

            records = probe.get_site_records()
            new_table = DynamicTable(
                name="lfp_electrodes",
                description=f"3D coordinates and shank/site mapping ({probe_model}) for LFP channels",
                id=list(range(len(records))),
            )

            new_table.add_column(name="channel", description="TimeSeries name in ecephys", data=[r["channel"] for r in records])
            new_table.add_column(name="channel_idx", description="0-based RHD amplifier index", data=[r["channel_idx"] for r in records])
            new_table.add_column(name="shank_idx", description="Shank index (0 = leftmost)", data=[r["shank_idx"] for r in records])
            new_table.add_column(name="site_idx", description="Site index along shank (0 = deepest)", data=[r["site_idx"] for r in records])
            new_table.add_column(name="x_um", description="Column X coordinate (um)", data=[r["x_um"] for r in records])
            new_table.add_column(name="y_um", description="Column Y coordinate (um)", data=[r["y_um"] for r in records])
            new_table.add_column(name="z_um", description="Laminar Z depth relative to MCL (um)", data=[r["z_um"] for r in records])

            for extra_col, default_val in (
                ("custom_name", ""),
                ("native_name", ""),
                ("port", ""),
                ("board_stream", -1),
                ("impedance_ohm", np.nan),
            ):
                if any(extra_col in m for m in existing_meta.values()):
                    new_table.add_column(
                        name=extra_col,
                        description=f"Preserved Intan {extra_col}",
                        data=[existing_meta.get(r["channel"], {}).get(extra_col, default_val) for r in records],
                    )

            ecephys.add(new_table)

            nwbfile.add_scratch(
                data=json.dumps(probe.get_metadata(), default=str),
                name="probe_geometry",
                description="Serializable 2D channel map and resolved 3D probe coordinates (um)",
            )

            io.write(nwbfile)

    logger.info(
        f"[ProbeMap] Wrote {len(records)} 3D electrode coordinates ({probe.n_shanks}x{probe.n_sites}) to {nwb_path}"
    )
    return probe


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # NeuroNexus A8x8-10mm-200-200-177: 200 um shank separation, 200 um vertical site pitch
    probe = apply_probe_mapping_to_nwb(
        nwb_path=paths.sample_nwb,
        dx_pitch_um=200.0,
        dz_pitch_um=200.0,
        bottom_left_xyz_um=(0.0, 500.0, -400.0),
        channel_map_2d=CHANNEL_MAP,
    )