import logging
import time
from neuron import h
import numpy as np

from src.pipeline.pipe02_recorder.LFPProbe import (
    NeuroNexus88Probe,
    RealisticLFPProbe,
    UniformGridLFPProbe,
)
from src.pipeline.pipe02_recorder.LFPRecorder import LFPMonitor

logger = logging.getLogger(__name__)


class Recorder:
    """
    Observer class that hooks into an assembled Column network.
    Attaches NEURON Vector recordings to cells, compartments, synapses, and external
    respiratory inputs, and extracts traces into in-memory NumPy dictionaries.
    Enforces strict fail-fast parameter access (no silent defaults).
    """

    def __init__(self, column, prm):
        self.column = column
        self.prm = prm
        self.record_dt = float(prm.record_dt)
        sim_time = float(prm.SIM_TIME)
        if sim_time <= 0.0 or self.record_dt <= 0.0:
            raise ValueError(
                f"SIM_TIME ({sim_time}) and record_dt ({self.record_dt}) must be positive."
            )
        self._expected_samples = int(sim_time / self.record_dt) + 16

        # Strict recording toggles (must be defined on prm)
        self.record_soma_cai = bool(prm.RECORD_SOMA_CAI)
        self.record_gemmule_traces = bool(prm.RECORD_GEMMULE_TRACES)
        self.record_synaptic_traces = bool(prm.RECORD_SYNAPTIC_TRACES)
        self.record_mc_syn_v = bool(prm.RECORD_MC_SYN_V)
        self.max_recorded_triads = (
            int(prm.MAX_RECORDED_TRIADS) if prm.MAX_RECORDED_TRIADS is not None else None
        )

        # Containers holding h.Vector objects in memory
        self.time_vec = None
        self.v_soma_vecs = {}        # {pop_name: {(i, j): h.Vector}}
        self.v_gemm_vecs = {}        # {pop_name: {(i, j, gemm_idx): h.Vector}}
        self.cai_soma_vecs = {}      # {pop_name: {(i, j): h.Vector}}
        self.cai_gemm_vecs = {}      # {pop_name: {(i, j, gemm_idx): h.Vector}}
        self.mc_syn_v_vecs = {}      # {gemm_key: h.Vector}
        self.syn_current_vecs = {}   # {syn_type: {gemm_key: h.Vector}}
        self.gaba_r_vecs = {}        # {gemm_key: h.Vector}
        self.resp_current_vecs = {}  # {pop_name: {(i, j): h.Vector}}
        self.lfp_monitor = None

    def _new_rec_vec(self, ref_ptr):
        """Creates a pre-sized h.Vector bound to `ref_ptr` at `self.record_dt`."""
        vec = h.Vector(self._expected_samples)
        vec.record(ref_ptr, self.record_dt)
        return vec

    @staticmethod
    def _vec_to_numpy_and_free(vec, free_buffer: bool = True) -> np.ndarray:
        """Copies a NEURON h.Vector C-buffer into NumPy and optionally frees C++ memory."""
        arr = np.array(vec.as_numpy(), dtype=np.float64, copy=True)
        if free_buffer:
            vec.resize(0)
        return arr

    def setup_recordings(self):
        """Attaches all required NEURON vectors across the column network."""
        t0 = time.perf_counter()
        logger.info("[Recorder] Initializing NEURON vector recordings...")

        # 1. Master Simulation Time Vector
        self.time_vec = self._new_rec_vec(h._ref_t)

        # 2. Population Compartment Recordings (Soma & Gemmules)
        self.v_soma_vecs = {}
        self.cai_soma_vecs = {}
        self.v_gemm_vecs = {}
        self.cai_gemm_vecs = {}

        for pop_name, pop in self.column.populations.items():
            if not pop.enabled:
                continue

            v_soma_pop = {}
            cai_soma_pop = {}
            v_gemm_pop = {}
            cai_gemm_pop = {}

            self.v_soma_vecs[pop_name] = v_soma_pop
            self.cai_soma_vecs[pop_name] = cai_soma_pop
            self.v_gemm_vecs[pop_name] = v_gemm_pop
            self.cai_gemm_vecs[pop_name] = cai_gemm_pop

            checked_soma_cai = False
            has_soma_cai = False
            checked_gemm_cai = False
            has_gemm_cai = False

            for i in range(pop.nx):
                for j in range(pop.ny):
                    cell = pop[i][j]
                    ij = (i, j)

                    if hasattr(cell, "soma"):
                        soma_seg = cell.soma(0.5)
                        v_soma_pop[ij] = self._new_rec_vec(soma_seg._ref_v)

                        if self.record_soma_cai:
                            if not checked_soma_cai:
                                has_soma_cai = hasattr(soma_seg, "_ref_cai")
                                checked_soma_cai = True
                            if has_soma_cai:
                                cai_soma_pop[ij] = self._new_rec_vec(soma_seg._ref_cai)

                    if self.record_gemmule_traces and hasattr(cell, "gemmbodies"):
                        for gemm_idx, gemm in enumerate(cell.gemmbodies):
                            gemm_seg = gemm(0.5)
                            g_idx_key = (i, j, gemm_idx)
                            v_gemm_pop[g_idx_key] = self._new_rec_vec(gemm_seg._ref_v)

                            if not checked_gemm_cai:
                                has_gemm_cai = hasattr(gemm_seg, "_ref_cai")
                                checked_gemm_cai = True
                            if has_gemm_cai:
                                cai_gemm_pop[g_idx_key] = self._new_rec_vec(gemm_seg._ref_cai)

        # 3. Synaptic Currents, Receptor States & Presynaptic MC Dendrite Synapse Sites
        ampa_vecs = {}
        nmda_vecs = {}
        gaba_vecs = {}
        self.syn_current_vecs = {"AMPA": ampa_vecs, "NMDA": nmda_vecs, "GABA": gaba_vecs}
        self.mc_syn_v_vecs = {}
        self.gaba_r_vecs = {}

        checked_gaba_r = False
        has_gaba_r = False
        triad_count = 0

        for conn in self.column.connectivities:
            if not hasattr(conn, "synaptic_triads"):
                continue

            for gemm_key, triad in conn.synaptic_triads.items():
                record_this_triad = self.record_synaptic_traces and (
                    self.max_recorded_triads is None
                    or triad_count < self.max_recorded_triads
                )

                if record_this_triad:
                    if "AMPA" in triad:
                        ampa_vecs[gemm_key] = self._new_rec_vec(triad["AMPA"]._ref_i)
                    if "NMDA" in triad:
                        nmda_vecs[gemm_key] = self._new_rec_vec(triad["NMDA"]._ref_i)
                    if "GABA" in triad:
                        gaba_syn = triad["GABA"]
                        gaba_vecs[gemm_key] = self._new_rec_vec(gaba_syn._ref_i)
                        if not checked_gaba_r:
                            has_gaba_r = hasattr(gaba_syn, "_ref_R")
                            checked_gaba_r = True
                        if has_gaba_r:
                            self.gaba_r_vecs[gemm_key] = self._new_rec_vec(gaba_syn._ref_R)

                if self.record_mc_syn_v:
                    mc_seg = (
                        triad["mc_seg"]
                        if "mc_seg" in triad
                        else triad["GABA"].get_segment()
                    )
                    self.mc_syn_v_vecs[gemm_key] = self._new_rec_vec(mc_seg._ref_v)

                triad_count += 1

        # 4. Per-Column Respiratory Sensory Current Recordings (IClamp._ref_i)
        self.resp_current_vecs = {}
        resp_sources = []
        seen_ids = set()

        def _collect_resp_objs(container):
            if container is None:
                return
            items = (
                container.values()
                if isinstance(container, dict)
                else (container if isinstance(container, (list, tuple, set)) else [container])
            )
            for obj in items:
                if obj is None or id(obj) in seen_ids:
                    continue
                if obj.__class__.__name__ == "RespirationInput":
                    seen_ids.add(id(obj))
                    resp_sources.append(obj)

        for attr_val in vars(self.column).values():
            _collect_resp_objs(attr_val)

        for resp in resp_sources:
            pop = resp.target_pop
            if not pop.enabled:
                continue

            pop_recs = self.resp_current_vecs.setdefault(pop.name, {})
            cell_to_idx = pop.cell_to_idx

            if hasattr(resp, "cell_to_stim") and resp.cell_to_stim:
                for cell, stim in resp.cell_to_stim.items():
                    ij = cell_to_idx[cell]
                    pop_recs[ij] = self._new_rec_vec(stim._ref_i)
            elif hasattr(resp, "stims") and resp.stims:
                stims = resp.stims
                if isinstance(stims, dict):
                    for k, stim in stims.items():
                        ij = k if isinstance(k, tuple) else cell_to_idx[k]
                        pop_recs[ij] = self._new_rec_vec(stim._ref_i)
                elif isinstance(stims[0], (list, tuple)):
                    for i in range(pop.nx):
                        for j in range(pop.ny):
                            if stims[i][j] is not None:
                                pop_recs[(i, j)] = self._new_rec_vec(stims[i][j]._ref_i)
                else:
                    for cell, stim in zip(resp.cells, stims):
                        if stim is not None:
                            pop_recs[cell_to_idx[cell]] = self._new_rec_vec(stim._ref_i)
            elif hasattr(resp, "iclamps") and resp.iclamps:
                for cell, stim in zip(resp.cells, resp.iclamps):
                    if stim is not None:
                        pop_recs[cell_to_idx[cell]] = self._new_rec_vec(stim._ref_i)
            else:
                raise AttributeError(
                    f"RespirationInput for '{pop.name}' has no supported stimulus container "
                    "(expected 'cell_to_stim', 'stims', or 'iclamps')."
                )

        # 5. Extracellular 3D Transmembrane-Current LFP Monitor (strict parameter lookup)
        probe_type = self.prm.LFP_PROBE_TYPE
        if probe_type == "uniform_grid":
            lfp_probe = UniformGridLFPProbe(
                nx=self.prm.LFP_GRID_NX,
                ny=self.prm.LFP_GRID_NY,
                nz=self.prm.LFP_GRID_NZ,
                z_bounds_um=self.prm.LFP_Z_BOUNDS_UM,
            )
        elif probe_type == "neuronexus_8x8":
            lfp_probe = NeuroNexus88Probe(
                dx_pitch_um=self.prm.LFP_DX_PITCH_UM,
                dz_pitch_um=self.prm.LFP_DZ_PITCH_UM,
                bottom_left_xyz_um=self.prm.LFP_BOTTOM_LEFT_XYZ_UM,
                tilt_deg=self.prm.LFP_TILT_DEG,
            )
        elif probe_type == "realistic":
            lfp_probe = RealisticLFPProbe(
                n_channels=self.prm.LFP_N_CHANNELS,
                pitch_um=self.prm.LFP_PITCH_UM,
                z_anchor_um=self.prm.LFP_Z_ANCHOR_UM,
                anchor_mode=self.prm.LFP_ANCHOR_MODE,
                shank_offsets_xy=self.prm.LFP_SHANK_OFFSETS_XY,
                tilt_deg=self.prm.LFP_TILT_DEG,
            )
        else:
            raise ValueError(
                f"Unknown LFP_PROBE_TYPE '{probe_type}'. "
                "Expected one of: 'realistic', 'neuronexus_8x8', 'uniform_grid'."
            )

        self.lfp_monitor = LFPMonitor(
            column=self.column,
            prm=self.prm,
            probe=lfp_probe,
            populations=self.prm.LFP_POPULATIONS,
            components=self.prm.LFP_COMPONENTS,
            decompose_by_population=self.prm.LFP_DECOMPOSE_POP,
            group_pop_subtypes=self.prm.LFP_GROUP_SUBPOP,
            include_network_sum=self.prm.LFP_NET_SUM,
            compensate_return=self.prm.LFP_COMP_RETURN,
            return_weighting=self.prm.LFP_RETURN_WEIGHTING,
        )
        self.lfp_monitor.setup()

        n_resp_vecs = sum(len(recs) for recs in self.resp_current_vecs.values())
        elapsed_s = time.perf_counter() - t0
        logger.info(
            f"[Recorder] Bound {len(self.mc_syn_v_vecs)} triad site vectors and "
            f"{n_resp_vecs} respiratory input vectors across {len(self.v_soma_vecs)} "
            f"active populations in {elapsed_s:.2f} s."
        )

    def extract(self) -> dict:
        """
        Converts all NEURON Vector objects into clean NumPy arrays and structured dicts,
        releasing C++ vector buffers immediately after copying to minimize peak RAM.
        """
        t0 = time.perf_counter()
        logger.info("[Recorder] Extracting recorded data into in-memory structures...")

        vec_to_np = self._vec_to_numpy_and_free

        def _vec_dict_to_np(vec_map: dict) -> dict:
            return {k: vec_to_np(vec, free_buffer=True) for k, vec in vec_map.items()}

        if self.time_vec is None:
            raise RuntimeError("Recorder.extract() called before Recorder.setup_recordings().")
        time_arr = vec_to_np(self.time_vec, free_buffer=True)

        # 1. Cell Metadata (GID -> population, column_id, grid (i, j), physical (x, y)) & Spikes
        cells_meta = []
        gid_to_grid_label = {}
        spikes_data = []

        for pop_name, pop in self.column.populations.items():
            if not pop.enabled:
                continue

            if hasattr(pop, "cell_to_column") and pop.cell_to_column is not None:
                cell_to_col = pop.cell_to_column
            elif hasattr(pop, "column_to_cells") and pop.column_to_cells is not None:
                cell_to_col = {
                    c: cid for cid, clist in pop.column_to_cells.items() for c in clist
                }
            else:
                cell_to_col = {}

            cell_to_idx = pop.cell_to_idx
            coords_map = pop.coords

            for cell in pop:
                i, j = cell_to_idx[cell]
                x, y = coords_map[(i, j)]
                gid = int(cell.gid)
                grid_label = f"{pop_name}_{i}_{j}"
                col_id = int(cell_to_col[cell]) if cell in cell_to_col else -1

                gid_to_grid_label[f"{pop_name}_{gid}"] = grid_label
                gid_to_grid_label[gid] = grid_label

                cells_meta.append({
                    "gid": gid,
                    "population": pop_name,
                    "column_id": col_id,
                    "grid_i": int(i),
                    "grid_j": int(j),
                    "grid_label": grid_label,
                    "pos_x": float(x),
                    "pos_y": float(y),
                })

                s_times = vec_to_np(cell.spiketimes, free_buffer=False)
                if s_times.size > 0:
                    spikes_data.extend(
                        {
                            "gid": gid,
                            "population": pop_name,
                            "spike_time": float(t),
                        }
                        for t in s_times
                    )

        # 2. Somatic Voltages & Calcium
        soma_v = {pop: _vec_dict_to_np(cells) for pop, cells in self.v_soma_vecs.items()}
        soma_cai = {pop: _vec_dict_to_np(cells) for pop, cells in self.cai_soma_vecs.items()}

        # 3. Gemmule Voltages & Calcium
        gemm_v = {pop: _vec_dict_to_np(cells) for pop, cells in self.v_gemm_vecs.items()}
        gemm_cai = {pop: _vec_dict_to_np(cells) for pop, cells in self.cai_gemm_vecs.items()}

        # 4. Presynaptic MC Lateral Dendrite Voltages at Synapse Sites
        mc_syn_v = _vec_dict_to_np(self.mc_syn_v_vecs)

        # 5. Synaptic Currents & Receptor States
        syn_currents = {
            syn_type: _vec_dict_to_np(recs)
            for syn_type, recs in self.syn_current_vecs.items()
        }
        gaba_r = _vec_dict_to_np(self.gaba_r_vecs)

        # 6. Respiratory Sensory Input Currents
        resp_currents = {
            pop: _vec_dict_to_np(cells)
            for pop, cells in self.resp_current_vecs.items()
        }

        # 7. Connectome Metadata (with resolved MC_i_j -> GC_k_l grid labels)
        connections_data = []
        for conn in self.column.connectivities:
            for entry in conn.connectome_log:
                record = dict(entry)
                record["pre_grid"] = gid_to_grid_label[record["pre"]]
                record["post_grid"] = gid_to_grid_label[record["post"]]
                connections_data.append(record)

        extracted_data = {
            "time": time_arr,
            "cells_meta": cells_meta,
            "spikes": spikes_data,
            "soma_v": soma_v,
            "soma_cai": soma_cai,
            "gemm_v": gemm_v,
            "gemm_cai": gemm_cai,
            "mc_syn_v": mc_syn_v,
            "syn_currents": syn_currents,
            "gaba_r": gaba_r,
            "resp_currents": resp_currents,
            "connections": connections_data,
        }

        if self.lfp_monitor is None:
            raise RuntimeError("LFPMonitor was not initialized in Recorder.setup_recordings().")
        extracted_data.update(self.lfp_monitor.extract())

        elapsed_s = time.perf_counter() - t0
        logger.info(f"[Recorder] Extraction completed in {elapsed_s:.2f} s.")
        return extracted_data