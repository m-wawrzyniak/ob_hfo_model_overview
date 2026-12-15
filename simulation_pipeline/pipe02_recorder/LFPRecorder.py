import logging
import math
import numpy as np
from neuron import h

from src.pipeline.pipe02_recorder.LFPProbe import (
    BaseLFPProbe,
    RealisticLFPProbe,
)

logger = logging.getLogger(__name__)

SUPPORTED_COMPONENTS = (
    "total",
    "ampa",
    "nmda",
    "gaba",
    "ik",
    "ina",
    "ica",
    "pas_cap",
)


class LFPMonitor:
    """
    Computes extracellular Local Field Potentials (LFP) online during a NEURON
    simulation via the Point-Source Approximation (PSA), supporting:
      - Arbitrary probe topologies (`BaseLFPProbe`: Realistic or 3D Uniform Grid)
      - Mechanistic decomposition across synaptic & ionic sources
      - Per-population decomposition (e.g., `LFP_ch00_MC_total`, `LFP_ch00_GC_ampa`)
      - Return-current dipole compensation (Method 2) with toggle to direct
        uncompensated projection (Method 1)
      - Full 3D segment coordinates & topological parent-segment tree extraction
    """

    def __init__(
        self,
        column,
        prm,
        probe: BaseLFPProbe | None = None,
        electrodes: dict[str, tuple[float, float, float]] | None = None,
        populations: tuple[str, ...] = ("MC", "TC", "GC"),
        components: tuple[str, ...] = (
            "total",
            "ampa",
            "nmda",
            "gaba",
            "ik",
            "ina",
            "ica",
        ),
        decompose_by_population: bool = True,
        group_pop_subtypes: bool = True,
        include_network_sum: bool = True,
        compensate_return: bool = True,
        return_weighting: str = "area",
        sigma_S_per_m: float = 0.3,
        r_min_um: float = 15.0,
        emit_total_alias: bool = False,
    ):
        invalid = set(components) - set(SUPPORTED_COMPONENTS)
        if invalid:
            raise ValueError(
                f"Unsupported LFP components {invalid}. Valid options: {SUPPORTED_COMPONENTS}"
            )
        if return_weighting not in ("area", "return_current"):
            raise ValueError(
                f"return_weighting must be 'area' or 'return_current', got '{return_weighting}'."
            )
        if not include_network_sum and not decompose_by_population:
            raise ValueError(
                "At least one of `include_network_sum` or `decompose_by_population` must be True."
            )

        self.column = column
        self.prm = prm
        self.record_dt = float(prm.record_dt)
        self.sigma = float(sigma_S_per_m)
        self.r_min = float(r_min_um)
        self.populations = tuple(populations)
        self.components = tuple(components)
        self.decompose_by_population = bool(decompose_by_population)
        self.group_pop_subtypes = bool(group_pop_subtypes)
        self.include_network_sum = bool(include_network_sum)
        self.compensate_return = bool(compensate_return)
        self.return_weighting = return_weighting
        self.emit_total_alias = bool(emit_total_alias)

        self.grid_x, self.grid_y = self._resolve_grid_dimensions()

        # Resolve probe -> electrode dictionary {name: (x, y, z)}
        if probe is not None:
            self.probe = probe
        elif electrodes is not None:
            self.probe = RealisticLFPProbe.from_explicit_sites(electrodes)
        else:
            cx, cy = 0.5 * self.grid_x, 0.5 * self.grid_y
            self.probe = RealisticLFPProbe.from_explicit_sites(
                {"MCL": (cx, cy, 0.0), "EPL": (cx, cy, 150.0)}
            )

        self.electrodes = self.probe.get_electrodes(self.grid_x, self.grid_y)
        self._elec_names: tuple[str, ...] = tuple(self.electrodes.keys())
        elec_coords = np.asarray(
            [self.electrodes[name] for name in self._elec_names], dtype=np.float64
        )
        self._elec_x = elec_coords[:, 0]  # (n_elec,)
        self._elec_y = elec_coords[:, 1]  # (n_elec,)
        self._elec_z = elec_coords[:, 2]  # (n_elec,)

        # Compiled per-(pop_group, component) extraction plans (populated in setup())
        self._active_pop_groups: tuple[str, ...] = ()
        self._comp_plans: dict[tuple[str, str], dict] = {}
        self._return_pas_cap_segs: tuple = ()
        self._return_pas_cap_scales: np.ndarray = np.empty(0, dtype=np.float64)
        self._return_pas_only_segs: tuple = ()
        self._return_pas_only_scales: np.ndarray = np.empty(0, dtype=np.float64)
        self._return_cap_only_segs: tuple = ()
        self._return_cap_only_scales: np.ndarray = np.empty(0, dtype=np.float64)
        self._return_total_count: int = 0
        self._cell_return_slices: list[tuple[int, int, np.ndarray]] = []
        self._cell_mean_w: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._segment_morphology: list[dict] = []

        # Fast vector buffers populated in _sample() and unpacked into 1D arrays in extract()
        self._grp_vec_buffers: dict[tuple[str, str], list[np.ndarray]] = {}
        self._net_vec_buffers: dict[str, list[np.ndarray]] = {}
        self._t_trace: list[float] = []

        self._cvode = h.CVode()
        self._fih = None

    def _resolve_grid_dimensions(self) -> tuple[float, float]:
        """Resolves toroidal (X, Y) extent in um from column/prm or population coords."""
        for obj in (self.column, self.prm):
            gx = getattr(obj, "grid_size_x", getattr(obj, "GRID_SIZE_X", None))
            gy = getattr(obj, "grid_size_y", getattr(obj, "GRID_SIZE_Y", None))
            if gx is not None and gy is not None:
                return float(gx), float(gy)

        for pop in self.column.populations.values():
            if getattr(pop, "enabled", True) and getattr(pop, "coords", None):
                xs = sorted({float(c[0]) for c in pop.coords.values()})
                ys = sorted({float(c[1]) for c in pop.coords.values()})
                dx = (xs[1] - xs[0]) if len(xs) > 1 else 0.0
                dy = (ys[1] - ys[0]) if len(ys) > 1 else 0.0
                return (xs[-1] - xs[0] + dx), (ys[-1] - ys[0] + dy)

        return 1000.0, 1000.0

    def _resolve_pop_group(self, pop_name: str) -> str | None:
        """
        Matches `pop_name` against `self.populations` and returns the group label
        used in output trace names (e.g., 'GC_I' -> 'GC' if group_pop_subtypes=True).
        """
        for prefix in self.populations:
            if pop_name == prefix or pop_name.startswith(f"{prefix}_"):
                return prefix if self.group_pop_subtypes else pop_name
        return None

    def _compute_cell_site_weights(
        self, seg_xyz: np.ndarray, prefactor: float
    ) -> np.ndarray:
        """
        Vectorized transfer resistances (uV / nA) from `seg_xyz` (shape: (n_seg, 3))
        to all probe sites (shape: (n_seg, n_elec)).
        """
        dx = seg_xyz[:, 0:1] - self._elec_x[None, :]
        dy = seg_xyz[:, 1:2] - self._elec_y[None, :]
        dz = seg_xyz[:, 2:3] - self._elec_z[None, :]

        if self.grid_x > 0.0:
            dx -= self.grid_x * np.rint(dx / self.grid_x)
        if self.grid_y > 0.0:
            dy -= self.grid_y * np.rint(dy / self.grid_y)

        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        np.maximum(dist, self.r_min, out=dist)
        return prefactor / dist

    def _trace_key(self, elec_name: str, comp: str, pop_group: str | None = None) -> str:
        if pop_group is not None:
            return f"LFP_{elec_name}_{pop_group}_{comp}"
        if len(self.components) == 1 and comp == "total":
            return f"LFP_{elec_name}"
        return f"LFP_{elec_name}_{comp}"

    def setup(self):
        """
        Enables NEURON fast_imem, collects all segments and synaptic point processes
        grouped by population and component, records 3D segment coordinates and
        parent-segment topology, precomputes static and dipole-compensated transfer
        matrices, and registers online sampling events.
        Call AFTER OBColumn.build_column() and BEFORE h.finitialize().
        """
        self._cvode.use_fast_imem(1)

        # Prefactor converting I (nA) / r (um) -> Phi (uV)
        prefactor = 1000.0 / (4.0 * math.pi * self.sigma)
        n_elec = len(self._elec_names)
        record_morphology = bool(getattr(self.prm, "RECORD_LFP_MORPHOLOGY", True))

        # Discover active population groups in deterministic order
        discovered_groups: list[str] = []
        for pop_name, pop in self.column.populations.items():
            if not pop.enabled:
                continue
            grp = self._resolve_pop_group(pop_name)
            if grp is not None and grp not in discovered_groups:
                discovered_groups.append(grp)
        self._active_pop_groups = tuple(discovered_groups)

        # Per-(pop_group, component) accumulators
        raw_builders: dict[tuple[str, str], dict] = {
            (grp, comp): {
                "sources": [],
                "modes": [],
                "scales": [],
                "raw_weights": [],
                "comp_weights": [],
                "cell_slices": [],
            }
            for grp in self._active_pop_groups
            for comp in self.components
        }

        # Cell-level return-current geometry (used for Method 2 dynamic weighting)
        cell_mean_w_list: list[np.ndarray] = []
        ret_pas_cap_segs: list[object] = []
        ret_pas_cap_scales: list[float] = []
        ret_pas_only_segs: list[object] = []
        ret_pas_only_scales: list[float] = []
        ret_cap_only_segs: list[object] = []
        ret_cap_only_scales: list[float] = []
        self._cell_return_slices = []

        # 3D segment morphology & parent connectivity accumulators
        self._segment_morphology.clear()
        seg_lookup_to_id: dict[tuple[object, float], int] = {}
        next_seg_id = 0
        cell_counter = 0

        comp_set = set(self.components)
        want_total = "total" in comp_set
        want_ion = tuple(c for c in ("ik", "ina", "ica") if c in comp_set)
        want_pas_cap = "pas_cap" in comp_set
        want_syn = any(c in comp_set for c in ("ampa", "nmda", "gaba"))
        want_ampa = "ampa" in comp_set
        want_nmda = "nmda" in comp_set
        want_gaba = "gaba" in comp_set
        need_return_streams = (
            self.compensate_return
            and self.return_weighting == "return_current"
            and any(c != "total" for c in self.components)
        )

        # Cache per-Section mechanism presence so we inspect each Section once, not per Segment
        sec_caps_cache: dict[object, tuple[bool, bool, bool, bool, bool]] = {}

        for pop_name, pop in self.column.populations.items():
            if not pop.enabled:
                continue
            grp = self._resolve_pop_group(pop_name)
            if grp is None:
                continue

            z_soma = -self.prm.MC_GC_Z_DIST if pop_name.startswith("GC") else 0.0
            pop_str = str(pop_name)
            grp_str = str(grp)

            for i in range(pop.nx):
                for j in range(pop.ny):
                    cell = pop[i][j]
                    if not hasattr(cell, "get_segment_coords"):
                        continue

                    x_soma, y_soma = pop.coords[(i, j)]
                    seg_coords = cell.get_segment_coords(
                        x_soma=x_soma, y_soma=y_soma, z_soma=z_soma
                    )
                    if not seg_coords:
                        continue

                    n_cell_segs = len(seg_coords)

                    # 0. Optional 3D segment morphology & parent-segment tree extraction
                    if record_morphology:
                        cell_seg_ids = list(range(next_seg_id, next_seg_id + n_cell_segs))
                        next_seg_id += n_cell_segs
                        for sid, (seg, _) in zip(cell_seg_ids, seg_coords):
                            seg_lookup_to_id[(seg.sec, round(float(seg.x), 6))] = sid

                        cell_gid = int(getattr(cell, "gid", -1))
                        cell_name_prefix = getattr(cell, "cell_name", None)
                        split_token = f"_{cell_name_prefix}[" if cell_name_prefix else None

                        for local_idx, (seg, (xk, yk, zk)) in enumerate(seg_coords):
                            sec = seg.sec
                            if local_idx > 0 and seg_coords[local_idx - 1][0].sec == sec:
                                parent_sid = cell_seg_ids[local_idx - 1]
                            else:
                                p_seg = sec.parentseg()
                                if p_seg is not None:
                                    parent_sid = seg_lookup_to_id.get(
                                        (p_seg.sec, round(float(p_seg.x), 6)), -1
                                    )
                                else:
                                    parent_sid = -1

                            full_sec_name = sec.name()
                            sec_short = (
                                full_sec_name.split(split_token, 1)[0]
                                if (split_token and split_token in full_sec_name)
                                else full_sec_name
                            )

                            self._segment_morphology.append(
                                {
                                    "seg_id": cell_seg_ids[local_idx],
                                    "parent_seg_id": parent_sid,
                                    "cell_gid": cell_gid,
                                    "population": pop_str,
                                    "pop_group": grp_str,
                                    "grid_i": int(i),
                                    "grid_j": int(j),
                                    "section": sec_short,
                                    "seg_x": float(seg.x),
                                    "x_um": float(xk),
                                    "y_um": float(yk),
                                    "z_um": float(zk),
                                    "diam_um": float(seg.diam),
                                    "length_um": float(sec.L) / float(sec.nseg),
                                }
                            )

                    # 1. Vectorized transfer resistances (n_cell_segs, n_elec) for all cell segments
                    seg_xyz = np.asarray(
                        [xyz for _, xyz in seg_coords], dtype=np.float64
                    )
                    cell_w_mat = self._compute_cell_site_weights(seg_xyz, prefactor)
                    cell_areas = np.fromiter(
                        (float(seg.area()) for seg, _ in seg_coords),
                        dtype=np.float64,
                        count=n_cell_segs,
                    )
                    area_scales = cell_areas * 1e-2  # mA/cm^2 * um^2 -> nA

                    total_area = float(np.sum(cell_areas))
                    alpha_area = (
                        cell_areas / total_area
                        if total_area > 0.0
                        else np.full(n_cell_segs, 1.0 / n_cell_segs, dtype=np.float64)
                    )
                    w_bar_cell = alpha_area @ cell_w_mat
                    cell_mean_w_list.append(w_bar_cell)

                    if need_return_streams:
                        ret_start = len(ret_pas_cap_segs)
                        for idx_s, (seg, _) in enumerate(seg_coords):
                            ret_pas_cap_segs.append(seg)
                            ret_pas_cap_scales.append(float(area_scales[idx_s]))
                        ret_end = len(ret_pas_cap_segs)
                        self._cell_return_slices.append((ret_start, ret_end, cell_w_mat))

                    comp_starts = {
                        comp: len(raw_builders[(grp, comp)]["sources"])
                        for comp in self.components
                    }

                    # 2. Register segment & point-process current sources
                    for local_idx, (seg, _) in enumerate(seg_coords):
                        sec = seg.sec
                        caps = sec_caps_cache.get(sec)
                        if caps is None:
                            caps = (
                                hasattr(sec, "ik"),
                                hasattr(sec, "ina"),
                                hasattr(sec, "ica"),
                                hasattr(sec, "i_pas"),
                                hasattr(sec, "i_cap"),
                            )
                            sec_caps_cache[sec] = caps
                        has_ik, has_ina, has_ica, has_ipas, has_icap = caps

                        w_vec = cell_w_mat[local_idx]
                        w_comp_vec = w_vec - w_bar_cell
                        area_scale = float(area_scales[local_idx])

                        if want_total:
                            b = raw_builders[(grp, "total")]
                            b["sources"].append(seg)
                            b["modes"].append("total")
                            b["scales"].append(1.0)
                            b["raw_weights"].append(w_vec)
                            b["comp_weights"].append(w_vec)

                        if want_ion:
                            if has_ik and "ik" in comp_set:
                                b = raw_builders[(grp, "ik")]
                                b["sources"].append(seg)
                                b["modes"].append("scaled_ik")
                                b["scales"].append(area_scale)
                                b["raw_weights"].append(w_vec)
                                b["comp_weights"].append(w_comp_vec)
                            if has_ina and "ina" in comp_set:
                                b = raw_builders[(grp, "ina")]
                                b["sources"].append(seg)
                                b["modes"].append("scaled_ina")
                                b["scales"].append(area_scale)
                                b["raw_weights"].append(w_vec)
                                b["comp_weights"].append(w_comp_vec)
                            if has_ica and "ica" in comp_set:
                                b = raw_builders[(grp, "ica")]
                                b["sources"].append(seg)
                                b["modes"].append("scaled_ica")
                                b["scales"].append(area_scale)
                                b["raw_weights"].append(w_vec)
                                b["comp_weights"].append(w_comp_vec)

                        if want_pas_cap and (has_ipas or has_icap):
                            b = raw_builders[(grp, "pas_cap")]
                            b["sources"].append(seg)
                            if has_ipas and has_icap:
                                b["modes"].append("pas_cap")
                            elif has_ipas:
                                b["modes"].append("scaled_ipas")
                            else:
                                b["modes"].append("scaled_icap")
                            b["scales"].append(area_scale)
                            b["raw_weights"].append(w_vec)
                            b["comp_weights"].append(w_comp_vec)

                        if want_syn:
                            for pp in seg.point_processes():
                                hname = pp.hname()
                                if want_ampa and hname.startswith("gradAMPA"):
                                    b = raw_builders[(grp, "ampa")]
                                    b["sources"].append(pp)
                                    b["modes"].append("syn_i")
                                    b["scales"].append(1.0)
                                    b["raw_weights"].append(w_vec)
                                    b["comp_weights"].append(w_comp_vec)
                                elif want_nmda and hname.startswith("gradNMDA"):
                                    b = raw_builders[(grp, "nmda")]
                                    b["sources"].append(pp)
                                    b["modes"].append(
                                        "syn_nmda_ca" if hasattr(pp, "ica") else "syn_i"
                                    )
                                    b["scales"].append(1.0)
                                    b["raw_weights"].append(w_vec)
                                    b["comp_weights"].append(w_comp_vec)
                                elif want_gaba and hname.startswith("gradGABA"):
                                    b = raw_builders[(grp, "gaba")]
                                    b["sources"].append(pp)
                                    b["modes"].append("syn_i")
                                    b["scales"].append(1.0)
                                    b["raw_weights"].append(w_vec)
                                    b["comp_weights"].append(w_comp_vec)

                    for comp in self.components:
                        c_start = comp_starts[comp]
                        c_end = len(raw_builders[(grp, comp)]["sources"])
                        if c_end > c_start:
                            raw_builders[(grp, comp)]["cell_slices"].append(
                                (cell_counter, c_start, c_end)
                            )

                    cell_counter += 1

        # 3. Initialize vector buffers
        self._t_trace.clear()
        self._grp_vec_buffers = {
            (grp, comp): []
            for grp in self._active_pop_groups
            for comp in self.components
        }
        self._net_vec_buffers = {comp: [] for comp in self.components}

        # 4. Finalize compact NumPy weight matrices & homogeneous source buckets for fast _sample()
        self._return_pas_cap_segs = tuple(ret_pas_cap_segs)
        self._return_pas_cap_scales = np.asarray(ret_pas_cap_scales, dtype=np.float64)
        self._return_total_count = len(self._return_pas_cap_segs)
        self._cell_mean_w = (
            np.vstack(cell_mean_w_list)
            if cell_mean_w_list
            else np.zeros((0, n_elec), dtype=np.float64)
        )

        self._comp_plans.clear()
        for key, b in raw_builders.items():
            n_src = len(b["sources"])
            if n_src > 0:
                W_raw = np.vstack(b["raw_weights"]).T    # (n_elec, n_src)
                W_comp = np.vstack(b["comp_weights"]).T  # (n_elec, n_src)
            else:
                W_raw = np.zeros((n_elec, 0), dtype=np.float64)
                W_comp = np.zeros((n_elec, 0), dtype=np.float64)

            modes = b["modes"]
            unique_modes = set(modes)
            fast_mode = next(iter(unique_modes)) if len(unique_modes) == 1 else "mixed"

            self._comp_plans[key] = {
                "n_src": n_src,
                "fast_mode": fast_mode,
                "sources": tuple(b["sources"]),
                "scales": tuple(b["scales"]),
                "items": tuple(zip(b["sources"], modes, b["scales"])),
                "W_raw": np.ascontiguousarray(W_raw),
                "W_comp": np.ascontiguousarray(W_comp),
                "cell_slices": tuple(b["cell_slices"]),
            }

        mode_label = (
            f"Method 2 (Dipole-Compensated, weighting='{self.return_weighting}')"
            if self.compensate_return
            else "Method 1 (Direct Uncompensated Projection)"
        )
        logger.info(
            f"[LFPMonitor] Initialized {len(self._segment_morphology)} segments across "
            f"{cell_counter} cells, pop_groups={self._active_pop_groups}, "
            f"{n_elec} probe sites ({self.probe.__class__.__name__}), "
            f"components={self.components}, decompose_by_population={self.decompose_by_population}, "
            f"mode={mode_label}"
        )

        self._fih = h.FInitializeHandler(1, self._on_finitialize)

    def _on_finitialize(self):
        """Resets buffers on (re-)initialization, evaluates t = 0 currents, and schedules sampling."""
        self._t_trace.clear()
        for buf in self._grp_vec_buffers.values():
            buf.clear()
        for buf in self._net_vec_buffers.values():
            buf.clear()

        h.fcurrent()
        self._sample()
        self._cvode.event(self.record_dt, self._on_step)

    def _on_step(self):
        """Callback triggered every record_dt ms during h.continuerun()."""
        self._sample()
        next_t = h.t + self.record_dt
        if next_t <= self.prm.SIM_TIME + 1e-9:
            self._cvode.event(next_t, self._on_step)

    def _compute_dynamic_cell_return_weights(self) -> np.ndarray:
        """
        Computes instantaneous return-weighted mean transfer vectors w_bar_{e, m}(t)
        weighted by |I_pas,k(t) + I_cap,k(t)| for each cell m.
        """
        n_cells = len(self._cell_return_slices)
        n_elec = len(self._elec_names)
        if n_cells == 0:
            return np.zeros((0, n_elec), dtype=np.float64)

        ret_currents = np.fromiter(
            (
                (
                    (float(seg.i_pas) if hasattr(seg, "i_pas") else 0.0)
                    + (float(seg.i_cap) if hasattr(seg, "i_cap") else 0.0)
                )
                * scale
                for seg, scale in zip(
                    self._return_pas_cap_segs, self._return_pas_cap_scales
                )
            ),
            dtype=np.float64,
            count=self._return_total_count,
        )

        dyn_w_bar = np.empty((n_cells, n_elec), dtype=np.float64)
        for c_idx, (s_start, s_end, cell_w_mat) in enumerate(self._cell_return_slices):
            mag = np.abs(ret_currents[s_start:s_end])
            mag_sum = float(np.sum(mag))
            if mag_sum > 1e-12:
                dyn_w_bar[c_idx] = (mag / mag_sum) @ cell_w_mat
            else:
                dyn_w_bar[c_idx] = self._cell_mean_w[c_idx]

        return dyn_w_bar

    @staticmethod
    def _read_mixed_current(src_obj, mode: str, scale: float) -> float:
        if mode == "syn_nmda_ca":
            return src_obj.i + src_obj.ica
        if mode == "syn_i":
            return src_obj.i
        if mode == "pas_cap":
            return (src_obj.i_pas + src_obj.i_cap) * scale
        if mode == "scaled_ipas":
            return src_obj.i_pas * scale
        if mode == "scaled_icap":
            return src_obj.i_cap * scale
        return 0.0

    def _evaluate_plan(
        self, plan: dict, comp: str, dyn_w_bar: np.ndarray | None
    ) -> np.ndarray:
        """Evaluates Phi_e(t) (shape: (n_elec,)) for a single (pop_group, component) plan."""
        n_src = plan["n_src"]
        if n_src == 0:
            return np.zeros(len(self._elec_names), dtype=np.float64)

        fast_mode = plan["fast_mode"]
        srcs = plan["sources"]

        if fast_mode == "total":
            currents = np.fromiter(
                (s.i_membrane_ for s in srcs), dtype=np.float64, count=n_src
            )
        elif fast_mode == "syn_i":
            currents = np.fromiter(
                (pp.i for pp in srcs), dtype=np.float64, count=n_src
            )
        elif fast_mode == "scaled_ik":
            currents = np.fromiter(
                (s.ik * sc for s, sc in zip(srcs, plan["scales"])),
                dtype=np.float64,
                count=n_src,
            )
        elif fast_mode == "scaled_ina":
            currents = np.fromiter(
                (s.ina * sc for s, sc in zip(srcs, plan["scales"])),
                dtype=np.float64,
                count=n_src,
            )
        elif fast_mode == "scaled_ica":
            currents = np.fromiter(
                (s.ica * sc for s, sc in zip(srcs, plan["scales"])),
                dtype=np.float64,
                count=n_src,
            )
        elif fast_mode == "pas_cap":
            currents = np.fromiter(
                ((s.i_pas + s.i_cap) * sc for s, sc in zip(srcs, plan["scales"])),
                dtype=np.float64,
                count=n_src,
            )
        else:
            currents = np.fromiter(
                (
                    self._read_mixed_current(src, mode, scale)
                    for src, mode, scale in plan["items"]
                ),
                dtype=np.float64,
                count=n_src,
            )

        if not self.compensate_return or comp == "total":
            return plan["W_raw"] @ currents
        if self.return_weighting == "area":
            return plan["W_comp"] @ currents

        phi_uV = plan["W_raw"] @ currents
        for cell_idx, c_start, c_end in plan["cell_slices"]:
            i_net = float(np.sum(currents[c_start:c_end]))
            phi_uV -= i_net * dyn_w_bar[cell_idx]
        return phi_uV

    def _sample(self):
        """Evaluates Phi_e(t) across all probe sites, population groups, and components."""
        self._t_trace.append(float(h.t))

        use_dynamic_return = (
            self.compensate_return
            and self.return_weighting == "return_current"
            and any(c != "total" for c in self.components)
        )
        dyn_w_bar = (
            self._compute_dynamic_cell_return_weights() if use_dynamic_return else None
        )

        n_elec = len(self._elec_names)
        for comp in self.components:
            phi_net = np.zeros(n_elec, dtype=np.float64) if self.include_network_sum else None

            for grp in self._active_pop_groups:
                phi_grp = self._evaluate_plan(
                    self._comp_plans[(grp, comp)], comp, dyn_w_bar
                )
                if self.include_network_sum:
                    phi_net += phi_grp
                if self.decompose_by_population:
                    self._grp_vec_buffers[(grp, comp)].append(phi_grp)

            if self.include_network_sum:
                self._net_vec_buffers[comp].append(phi_net)

    def extract(self) -> dict[str, object]:
        """Returns recorded time, extracellular LFP arrays (in uV), probe metadata, and 3D segment tree."""
        n_samples = len(self._t_trace)
        n_elec = len(self._elec_names)

        out: dict[str, object] = {
            "LFP_time": np.asarray(self._t_trace, dtype=np.float64),
            "LFP_probe_meta": self.probe.get_metadata(self.grid_x, self.grid_y),
            "LFP_segment_morphology": list(self._segment_morphology),
        }

        for comp in self.components:
            if self.decompose_by_population:
                for grp in self._active_pop_groups:
                    buf = self._grp_vec_buffers[(grp, comp)]
                    mat = (
                        np.vstack(buf)
                        if buf
                        else np.zeros((n_samples, n_elec), dtype=np.float64)
                    )
                    for idx, elec_name in enumerate(self._elec_names):
                        out[self._trace_key(elec_name, comp, pop_group=grp)] = mat[:, idx].copy()

            if self.include_network_sum:
                buf = self._net_vec_buffers[comp]
                mat = (
                    np.vstack(buf)
                    if buf
                    else np.zeros((n_samples, n_elec), dtype=np.float64)
                )
                for idx, elec_name in enumerate(self._elec_names):
                    col_copy = mat[:, idx].copy()
                    out[self._trace_key(elec_name, comp, pop_group=None)] = col_copy
                    if (
                        comp == "total"
                        and self.emit_total_alias
                        and len(self.components) > 1
                    ):
                        out[f"LFP_{elec_name}"] = col_copy.copy()

        return out