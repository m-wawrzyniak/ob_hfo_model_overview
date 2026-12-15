from abc import ABC, abstractmethod
import math
from typing import Sequence
import numpy as np


# NeuroNexus A8x8-10mm-200-200-177 hardware channel map:
# Rows = shanks (left -> right, 200 um pitch)
# Cols = sites along each shank (deepest -> superficial, 200 um pitch)
NEURONEXUS_8X8_CHANNEL_MAP: list[list[int]] = [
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


class RealisticLFPProbe(BaseLFPProbe):
    """
    Models an in vivo linear or multi-shank laminar silicon probe.

    Supports:
      - Arbitrary channel count & inter-electrode pitch (dz)
      - Single-shank or multi-shank arrays via `shank_offsets_xy`
      - Depth anchoring by 'bottom', 'center', or 'top' contact
      - Optional insertion tilt angles (tilt_x_deg, tilt_y_deg)
      - Direct explicit site overrides via `RealisticLFPProbe.from_explicit_sites(...)`
    """

    def __init__(
        self,
        n_channels: int = 16,
        pitch_um: float = 25.0,
        z_anchor_um: float = -150.0,
        anchor_mode: str = "bottom",
        shank_offsets_xy: Sequence[tuple[float, float]] = ((0.0, 0.0),),
        insert_xy: tuple[float, float] | None = None,
        tilt_deg: tuple[float, float] = (0.0, 0.0),
        channel_prefix: str = "ch",
        explicit_sites: dict[str, tuple[float, float, float]] | None = None,
    ):
        super().__init__(channel_prefix=channel_prefix)
        if anchor_mode not in ("bottom", "center", "top"):
            raise ValueError(
                f"anchor_mode must be 'bottom', 'center', or 'top', got '{anchor_mode}'."
            )

        self.n_channels = int(n_channels)
        self.pitch_um = float(pitch_um)
        self.z_anchor_um = float(z_anchor_um)
        self.anchor_mode = anchor_mode
        self.shank_offsets_xy = tuple((float(dx), float(dy)) for dx, dy in shank_offsets_xy)
        self.insert_xy = (
            (float(insert_xy[0]), float(insert_xy[1])) if insert_xy is not None else None
        )
        self.tilt_deg = (float(tilt_deg[0]), float(tilt_deg[1]))
        self._explicit_sites = (
            {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in explicit_sites.items()}
            if explicit_sites is not None
            else None
        )

    @classmethod
    def from_explicit_sites(
        cls,
        sites_um: dict[str, tuple[float, float, float]],
        channel_prefix: str = "ch",
    ) -> "RealisticLFPProbe":
        """Constructs a probe directly from reconstructed 3D site coordinates (in um)."""
        return cls(
            n_channels=len(sites_um),
            channel_prefix=channel_prefix,
            explicit_sites=sites_um,
        )

    def _compute_z_positions(self) -> list[float]:
        span = (self.n_channels - 1) * self.pitch_um
        if self.anchor_mode == "bottom":
            z0 = self.z_anchor_um
        elif self.anchor_mode == "center":
            z0 = self.z_anchor_um - 0.5 * span
        else:  # "top"
            z0 = self.z_anchor_um - span
        return [z0 + idx * self.pitch_um for idx in range(self.n_channels)]

    def get_electrodes(
        self, grid_x: float, grid_y: float
    ) -> dict[str, tuple[float, float, float]]:
        if self._explicit_sites is not None:
            return dict(self._explicit_sites)

        x0, y0 = (
            self.insert_xy
            if self.insert_xy is not None
            else (0.5 * float(grid_x), 0.5 * float(grid_y))
        )
        z_positions = self._compute_z_positions()
        z_ref = z_positions[0] if z_positions else 0.0

        tan_x = math.tan(math.radians(self.tilt_deg[0]))
        tan_y = math.tan(math.radians(self.tilt_deg[1]))

        multi_shank = len(self.shank_offsets_xy) > 1
        pad_width = max(2, len(str(self.n_channels - 1)))
        electrodes: dict[str, tuple[float, float, float]] = {}

        for s_idx, (sx, sy) in enumerate(self.shank_offsets_xy):
            for c_idx, z in enumerate(z_positions):
                dz_from_tip = z - z_ref
                xe = x0 + sx + dz_from_tip * tan_x
                ye = y0 + sy + dz_from_tip * tan_y
                if multi_shank:
                    label = f"{self.channel_prefix}_s{s_idx}_{c_idx:0{pad_width}d}"
                else:
                    label = f"{self.channel_prefix}{c_idx:0{pad_width}d}"
                electrodes[label] = (xe, ye, z)

        return electrodes

    def get_metadata(self, grid_x: float, grid_y: float) -> dict:
        electrodes = self.get_electrodes(grid_x, grid_y)
        return {
            "probe_type": "RealisticLFPProbe",
            "n_shanks": len(self.shank_offsets_xy),
            "n_channels_per_shank": self.n_channels,
            "total_sites": len(electrodes),
            "pitch_um": self.pitch_um,
            "z_anchor_um": self.z_anchor_um,
            "anchor_mode": self.anchor_mode,
            "tilt_deg": self.tilt_deg,
            "electrodes": electrodes,
        }


class NeuroNexus88Probe(BaseLFPProbe):
    """
    Maps a 2D channel-index matrix `channel_map_2d` of shape `(n_shanks, n_sites_per_shank)`
    into 3D coordinates `(x_um, y_um, z_um)` in the OB sheet coordinate frame.

    Default hardware geometry matches the in vivo NeuroNexus A8x8-10mm-200-200-177 probe:
      - 8 shanks separated by `dx_pitch_um = 200.0` um (1400 um total width)
      - 8 sites per shank separated by `dz_pitch_um = 200.0` um (1400 um center-to-center span)

    Row `s` (`0..n_shanks-1`) corresponds to shank index from left to right.
    Column `c` (`0..n_sites-1`) corresponds to site index from deepest (bottom)
    to most superficial (top).
    """

    def __init__(
        self,
        channel_map_2d: Sequence[Sequence[int]] = NEURONEXUS_8X8_CHANNEL_MAP,
        dx_pitch_um: float = 200.0,
        dz_pitch_um: float = 200.0,
        bottom_left_xyz_um: tuple[float | None, float | None, float] = (None, None, -400.0),
        dy_pitch_um: float = 0.0,
        tilt_deg: tuple[float, float] = (0.0, 0.0),
        channel_labels: Sequence[str] | None = None,
        channel_prefix: str = "ch",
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

    @classmethod
    def with_intan_labels(
        cls,
        dx_pitch_um: float = 200.0,
        dz_pitch_um: float = 200.0,
        bottom_left_xyz_um: tuple[float | None, float | None, float] = (None, None, -400.0),
        **kwargs,
    ) -> "NeuroNexus88Probe":
        """Creates the 8x8 probe using exact Intan amplifier labels (`AMP-A1-001`..`AMP-A1DDR-032`)."""
        labels = [f"AMP-A1-{i:03d}" for i in range(1, 33)] + [
            f"AMP-A1DDR-{i:03d}" for i in range(1, 33)
        ]
        return cls(
            dx_pitch_um=dx_pitch_um,
            dz_pitch_um=dz_pitch_um,
            bottom_left_xyz_um=bottom_left_xyz_um,
            channel_labels=labels,
            **kwargs,
        )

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

    def get_site_records(self, grid_x: float, grid_y: float) -> list[dict]:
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
        self, grid_x: float, grid_y: float
    ) -> dict[str, tuple[float, float, float]]:
        return {
            rec["channel"]: (rec["x_um"], rec["y_um"], rec["z_um"])
            for rec in self.get_site_records(grid_x=grid_x, grid_y=grid_y)
        }

    def get_metadata(self, grid_x: float, grid_y: float) -> dict:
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


class UniformGridLFPProbe(BaseLFPProbe):
    """
    Generates a full 3D volumetric lattice (nx x ny x nz) spanning the toroidal
    (X, Y) column domain and a specified laminar Z range (in um).
    """

    def __init__(
        self,
        nx: int = 4,
        ny: int = 4,
        nz: int = 8,
        z_bounds_um: tuple[float, float] = (-150.0, 400.0),
        periodic_xy: bool = True,
        channel_prefix: str = "grid",
    ):
        super().__init__(channel_prefix=channel_prefix)
        if nx < 1 or ny < 1 or nz < 1:
            raise ValueError("Grid dimensions (nx, ny, nz) must all be >= 1.")
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.z_bounds_um = (float(z_bounds_um[0]), float(z_bounds_um[1]))
        self.periodic_xy = bool(periodic_xy)

    @staticmethod
    def _axis_coords(length: float, count: int, periodic: bool) -> list[float]:
        if count == 1:
            return [0.5 * length]
        if periodic:
            step = length / count
            return [(i + 0.5) * step for i in range(count)]
        step = length / (count - 1)
        return [i * step for i in range(count)]

    def get_electrodes(
        self, grid_x: float, grid_y: float
    ) -> dict[str, tuple[float, float, float]]:
        xs = self._axis_coords(float(grid_x), self.nx, self.periodic_xy)
        ys = self._axis_coords(float(grid_y), self.ny, self.periodic_xy)

        z_min, z_max = self.z_bounds_um
        if self.nz == 1:
            zs = [0.5 * (z_min + z_max)]
        else:
            dz = (z_max - z_min) / (self.nz - 1)
            zs = [z_min + k * dz for k in range(self.nz)]

        electrodes: dict[str, tuple[float, float, float]] = {}
        for ix, x in enumerate(xs):
            for iy, y in enumerate(ys):
                for iz, z in enumerate(zs):
                    label = f"{self.channel_prefix}_{ix}_{iy}_{iz}"
                    electrodes[label] = (x, y, z)

        return electrodes

    def get_metadata(self, grid_x: float, grid_y: float) -> dict:
        electrodes = self.get_electrodes(grid_x, grid_y)
        return {
            "probe_type": "UniformGridLFPProbe",
            "shape": (self.nx, self.ny, self.nz),
            "total_sites": len(electrodes),
            "z_bounds_um": self.z_bounds_um,
            "periodic_xy": self.periodic_xy,
            "electrodes": electrodes,
        }