import datetime
import logging
import time
from pathlib import Path
from hdmf.common import DynamicTable, VectorData
import numpy as np
from pynwb import NWBFile, NWBHDF5IO
from pynwb.base import TimeSeries

logger = logging.getLogger(__name__)


class NWBExporter:
    """
    Serializes simulation outputs, cell grid/column metadata, stimulus traces,
    3D segment morphology, and connectome tables into the Neurodata Without
    Borders (NWB) standard format using columnar bulk table construction and
    optional 2D matrix packing for multi-column scalability.
    """

    def __init__(self, sim_config, prm):
        self.config = sim_config
        self.prm = prm
        self.pack_matrices = bool(getattr(prm, "PACK_INTRACELLULAR_MATRICES", True))

    @staticmethod
    def _build_dynamic_table(
        name: str,
        description: str,
        col_specs: list[tuple[str, str, list | np.ndarray]],
    ) -> DynamicTable:
        """Builds an HDMF DynamicTable in one pass from pre-built column arrays."""
        n_rows = len(col_specs[0][2]) if col_specs else 0
        columns = [
            VectorData(name=col_name, description=col_desc, data=col_data)
            for col_name, col_desc, col_data in col_specs
        ]
        return DynamicTable(
            name=name,
            description=description,
            id=list(range(n_rows)),
            columns=columns,
        )

    @staticmethod
    def _add_packed_group(
            container,
            series_name: str,
            labels: list[str],
            traces: list[np.ndarray],
            unit: str,
            start_time: float,
            rate: float,
            description: str,
            is_stimulus: bool = False,
    ) -> None:
        """
        Stacks a list of 1D traces (each of shape (n_samples,)) into a single 2D
        TimeSeries of shape (n_samples, n_items) alongside a `<series_name>_labels`
        DynamicTable lookup dataset.
        """
        if not traces:
            return

        mat = np.column_stack(traces)
        ts = TimeSeries(
            name=series_name,
            data=mat,
            unit=unit,
            starting_time=start_time,
            rate=rate,
            description=f"{description} [columns={len(labels)}]",
        )
        label_table = DynamicTable(
            name=f"{series_name}_labels",
            description=f"Column labels for 2D TimeSeries '{series_name}'",
            id=list(range(len(labels))),
            columns=[
                VectorData(
                    name="label",
                    description="Trace identifier corresponding to each matrix column",
                    data=labels,
                )
            ],
        )

        if is_stimulus:
            container.add_stimulus(ts)
            if "ecephys" in container.processing:
                container.processing["ecephys"].add(label_table)
        else:
            container.add(ts)
            container.add(label_table)

    def export(self, extracted_data: dict, filename: str = "simulation.nwb") -> Path:
        t0 = time.perf_counter()
        output_path = self.config.data_dir / filename
        logger.info(
            f"[NWBExporter] Writing NWB dataset to {output_path} "
            f"(pack_matrices={self.pack_matrices})..."
        )

        # 1. Initialize NWB File Container
        nwbfile = NWBFile(
            session_description=f"Olfactory Bulb Column Simulation: {self.config.sim_name}",
            identifier=self.config.sim_name,
            session_start_time=datetime.datetime.now(datetime.timezone.utc),
            notes=f"Simulation duration: {self.prm.SIM_TIME} ms, dt: {self.prm.dt} ms",
        )

        # 2. Add All Cells & Spiking Activity to NWB Units Table
        nwbfile.add_unit_column(name="population", description="Biological population of the cell")
        nwbfile.add_unit_column(
            name="column_id", description="Hexagonal glomerular column ID (-1 if unassigned)"
        )
        nwbfile.add_unit_column(name="grid_i", description="2D grid row index")
        nwbfile.add_unit_column(name="grid_j", description="2D grid column index")
        nwbfile.add_unit_column(
            name="grid_label", description="Formatted grid identifier (e.g. MC_0_1)"
        )
        nwbfile.add_unit_column(name="x_um", description="Soma X coordinate on sheet (um)")
        nwbfile.add_unit_column(name="y_um", description="Soma Y coordinate on sheet (um)")

        spikes = extracted_data.get("spikes", [])
        cell_spikes: dict[int, list[float]] = {}
        for spk in spikes:
            cell_spikes.setdefault(spk["gid"], []).append(spk["spike_time"] / 1000.0)

        cells_meta = extracted_data.get("cells_meta", [])
        if cells_meta:
            for meta in cells_meta:
                gid = meta["gid"]
                nwbfile.add_unit(
                    id=gid,
                    spike_times=np.asarray(cell_spikes.get(gid, ()), dtype=np.float64),
                    population=meta["population"],
                    column_id=int(meta.get("column_id", -1)),
                    grid_i=int(meta["grid_i"]),
                    grid_j=int(meta["grid_j"]),
                    grid_label=str(meta["grid_label"]),
                    x_um=float(meta.get("pos_x", np.nan)),
                    y_um=float(meta.get("pos_y", np.nan)),
                )
        else:
            cell_pop_map = {spk["gid"]: spk["population"] for spk in spikes}
            for gid, spike_times in cell_spikes.items():
                nwbfile.add_unit(
                    id=gid,
                    spike_times=np.asarray(spike_times, dtype=np.float64),
                    population=cell_pop_map[gid],
                    column_id=-1,
                    grid_i=-1,
                    grid_j=-1,
                    grid_label=f"{cell_pop_map[gid]}_{gid}",
                    x_um=np.nan,
                    y_um=np.nan,
                )

        # 3. Continuous Electrophysiology Processing Module
        time_arr = extracted_data["time"]
        time_s = time_arr / 1000.0
        rate = (
            1.0 / float(time_s[1] - time_s[0])
            if len(time_s) > 1
            else 1000.0 / float(self.prm.record_dt)
        )
        start_time = float(time_s[0]) if len(time_s) > 0 else 0.0

        ecephys_module = nwbfile.create_processing_module(
            name="ecephys",
            description="Intracellular voltages, calcium, synaptic, and LFP recordings",
        )

        # A. Somatic Voltages
        for pop_name, cells in extracted_data.get("soma_v", {}).items():
            if not cells:
                continue
            if self.pack_matrices:
                labels = []
                traces = []
                for idx, trace in cells.items():
                    if len(trace) > 0:
                        i, j = idx if isinstance(idx, (tuple, list)) else (idx, 0)
                        labels.append(f"V_soma_{pop_name}_{i}_{j}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name=f"V_soma_{pop_name}",
                    labels=labels,
                    traces=traces,
                    unit="mV",
                    start_time=start_time,
                    rate=rate,
                    description=f"Packed somatic membrane potentials for {pop_name}",
                )
            else:
                for idx, trace in cells.items():
                    i, j = idx if isinstance(idx, (tuple, list)) else (idx, 0)
                    ecephys_module.add(
                        TimeSeries(
                            name=f"V_soma_{pop_name}_{i}_{j}",
                            data=trace,
                            unit="mV",
                            starting_time=start_time,
                            rate=rate,
                            description=f"Somatic membrane potential for {pop_name} at ({i}, {j})",
                        )
                    )

        # B. Somatic Calcium
        for pop_name, cells in extracted_data.get("soma_cai", {}).items():
            if not cells:
                continue
            if self.pack_matrices:
                labels = []
                traces = []
                for idx, trace in cells.items():
                    if len(trace) > 0:
                        i, j = idx if isinstance(idx, (tuple, list)) else (idx, 0)
                        labels.append(f"Cai_soma_{pop_name}_{i}_{j}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name=f"Cai_soma_{pop_name}",
                    labels=labels,
                    traces=traces,
                    unit="mM",
                    start_time=start_time,
                    rate=rate,
                    description=f"Packed somatic [Ca2+]i for {pop_name}",
                )
            else:
                for idx, trace in cells.items():
                    i, j = idx if isinstance(idx, (tuple, list)) else (idx, 0)
                    if len(trace) > 0:
                        ecephys_module.add(
                            TimeSeries(
                                name=f"Cai_soma_{pop_name}_{i}_{j}",
                                data=trace,
                                unit="mM",
                                starting_time=start_time,
                                rate=rate,
                                description=f"Somatic [Ca2+]i for {pop_name} at ({i}, {j})",
                            )
                        )

        # C. Gemmule Voltages (unified key: V_gemm_{pop_name}_gemmules_{i}_{j}_{gemm_idx})
        for pop_name, cells in extracted_data.get("gemm_v", {}).items():
            if not cells:
                continue
            if self.pack_matrices:
                labels = []
                traces = []
                for idx, trace in cells.items():
                    if len(trace) > 0:
                        i, j, gemm_idx = idx
                        labels.append(f"V_gemm_{pop_name}_gemmules_{i}_{j}_{gemm_idx}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name=f"V_gemm_{pop_name}",
                    labels=labels,
                    traces=traces,
                    unit="mV",
                    start_time=start_time,
                    rate=rate,
                    description=f"Packed gemmule membrane potentials for {pop_name}",
                )
            else:
                for idx, trace in cells.items():
                    i, j, gemm_idx = idx
                    gemm_key = f"{pop_name}_gemmules_{i}_{j}_{gemm_idx}"
                    ecephys_module.add(
                        TimeSeries(
                            name=f"V_gemm_{gemm_key}",
                            data=trace,
                            unit="mV",
                            starting_time=start_time,
                            rate=rate,
                            description=f"Gemmule membrane potential at {gemm_key}",
                        )
                    )

        # D. Gemmule Calcium (unified key: Cai_gemm_{pop_name}_gemmules_{i}_{j}_{gemm_idx})
        for pop_name, cells in extracted_data.get("gemm_cai", {}).items():
            if not cells:
                continue
            if self.pack_matrices:
                labels = []
                traces = []
                for idx, trace in cells.items():
                    if len(trace) > 0:
                        i, j, gemm_idx = idx
                        labels.append(f"Cai_gemm_{pop_name}_gemmules_{i}_{j}_{gemm_idx}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name=f"Cai_gemm_{pop_name}",
                    labels=labels,
                    traces=traces,
                    unit="mM",
                    start_time=start_time,
                    rate=rate,
                    description=f"Packed gemmule [Ca2+]i for {pop_name}",
                )
            else:
                for idx, trace in cells.items():
                    if len(trace) > 0:
                        i, j, gemm_idx = idx
                        gemm_key = f"{pop_name}_gemmules_{i}_{j}_{gemm_idx}"
                        ecephys_module.add(
                            TimeSeries(
                                name=f"Cai_gemm_{gemm_key}",
                                data=trace,
                                unit="mM",
                                starting_time=start_time,
                                rate=rate,
                                description=f"Gemmule [Ca2+]i at {gemm_key}",
                            )
                        )

        # E. Synaptic Currents (AMPA, NMDA, GABA)
        for syn_type, triads in extracted_data.get("syn_currents", {}).items():
            if not triads:
                continue
            if self.pack_matrices:
                labels = []
                traces = []
                for gemm_key, trace in triads.items():
                    if len(trace) > 0:
                        labels.append(f"I_{syn_type}_{gemm_key}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name=f"I_{syn_type}",
                    labels=labels,
                    traces=traces,
                    unit="nA",
                    start_time=start_time,
                    rate=rate,
                    description=f"Packed {syn_type} synaptic currents across triads",
                )
            else:
                for gemm_key, trace in triads.items():
                    ecephys_module.add(
                        TimeSeries(
                            name=f"I_{syn_type}_{gemm_key}",
                            data=trace,
                            unit="nA",
                            starting_time=start_time,
                            rate=rate,
                            description=f"Continuous {syn_type} synaptic current at {gemm_key}",
                        )
                    )

        # F. GABA Receptor State R
        gaba_r_map = extracted_data.get("gaba_r", {})
        if gaba_r_map:
            if self.pack_matrices:
                labels = []
                traces = []
                for gemm_key, trace in gaba_r_map.items():
                    if len(trace) > 0:
                        labels.append(f"GABA_R_{gemm_key}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name="GABA_R",
                    labels=labels,
                    traces=traces,
                    unit="1",
                    start_time=start_time,
                    rate=rate,
                    description="Packed GABAA receptor open fraction (R) across triads",
                )
            else:
                for gemm_key, trace in gaba_r_map.items():
                    if len(trace) > 0:
                        ecephys_module.add(
                            TimeSeries(
                                name=f"GABA_R_{gemm_key}",
                                data=trace,
                                unit="1",
                                starting_time=start_time,
                                rate=rate,
                                description=f"GABAA receptor open fraction (R) at {gemm_key}",
                            )
                        )

        # G. Presynaptic MC Lateral Dendrite Voltage at Synapse Site
        mc_syn_map = extracted_data.get("mc_syn_v", {})
        if mc_syn_map:
            if self.pack_matrices:
                labels = []
                traces = []
                for gemm_key, trace in mc_syn_map.items():
                    if len(trace) > 0:
                        labels.append(f"V_mc_syn_{gemm_key}")
                        traces.append(trace)
                self._add_packed_group(
                    ecephys_module,
                    series_name="V_mc_syn",
                    labels=labels,
                    traces=traces,
                    unit="mV",
                    start_time=start_time,
                    rate=rate,
                    description="Packed MC lateral dendrite potentials at synapse sites",
                )
            else:
                for gemm_key, trace in mc_syn_map.items():
                    if len(trace) > 0:
                        ecephys_module.add(
                            TimeSeries(
                                name=f"V_mc_syn_{gemm_key}",
                                data=trace,
                                unit="mV",
                                starting_time=start_time,
                                rate=rate,
                                description=f"MC lateral dendrite membrane potential at synapse site {gemm_key}",
                            )
                        )

        # H. Extracellular Local Field Potentials (3D Transmembrane-Current PSA)
        lfp_time_ms = extracted_data.get("LFP_time")
        dt_lfp_ms = (
            float(lfp_time_ms[1] - lfp_time_ms[0])
            if (lfp_time_ms is not None and len(lfp_time_ms) > 1)
            else 0.0
        )
        if dt_lfp_ms > 0.0:
            lfp_rate = 1000.0 / dt_lfp_ms
            lfp_start = float(lfp_time_ms[0]) / 1000.0
        else:
            lfp_rate = rate
            lfp_start = start_time

        probe_meta = extracted_data.get("LFP_probe_meta")
        if isinstance(probe_meta, dict) and probe_meta.get("electrodes"):
            elec_items = list(probe_meta["electrodes"].items())
            elec_table = self._build_dynamic_table(
                name="lfp_electrodes",
                description=f"Virtual LFP probe site coordinates ({probe_meta.get('probe_type', 'LFPProbe')})",
                col_specs=[
                    ("channel", "Channel label", [str(k) for k, _ in elec_items]),
                    (
                        "x_um",
                        "X coordinate in column (um)",
                        np.asarray([float(v[0]) for _, v in elec_items], dtype=np.float64),
                    ),
                    (
                        "y_um",
                        "Y coordinate in column (um)",
                        np.asarray([float(v[1]) for _, v in elec_items], dtype=np.float64),
                    ),
                    (
                        "z_um",
                        "Z depth relative to MCL (um)",
                        np.asarray([float(v[2]) for _, v in elec_items], dtype=np.float64),
                    ),
                ],
            )
            ecephys_module.add(elec_table)

        seg_morph = extracted_data.get("LFP_segment_morphology", [])
        if seg_morph:
            seg_table = self._build_dynamic_table(
                name="lfp_segments",
                description="3D coordinates and parent-segment connectivity of all NEURON compartments used in LFP forward modeling",
                col_specs=[
                    (
                        "seg_id",
                        "Unique segment index",
                        np.asarray([int(r["seg_id"]) for r in seg_morph], dtype=np.int64),
                    ),
                    (
                        "parent_seg_id",
                        "Topological parent segment index (-1 for soma root)",
                        np.asarray([int(r["parent_seg_id"]) for r in seg_morph], dtype=np.int64),
                    ),
                    (
                        "cell_gid",
                        "Parent cell global ID",
                        np.asarray([int(r["cell_gid"]) for r in seg_morph], dtype=np.int64),
                    ),
                    (
                        "population",
                        "Population name (e.g., MC, GC_I)",
                        [str(r["population"]) for r in seg_morph],
                    ),
                    (
                        "pop_group",
                        "Grouped population label",
                        [str(r["pop_group"]) for r in seg_morph],
                    ),
                    (
                        "grid_i",
                        "2D grid row index",
                        np.asarray([int(r["grid_i"]) for r in seg_morph], dtype=np.int64),
                    ),
                    (
                        "grid_j",
                        "2D grid column index",
                        np.asarray([int(r["grid_j"]) for r in seg_morph], dtype=np.int64),
                    ),
                    (
                        "section",
                        "Section name (soma, prim, tuft, dend_0..2, gemmshaft, gemmbody)",
                        [str(r["section"]) for r in seg_morph],
                    ),
                    (
                        "seg_x",
                        "Normalized position along section [0, 1]",
                        np.asarray([float(r["seg_x"]) for r in seg_morph], dtype=np.float64),
                    ),
                    (
                        "x_um",
                        "Segment midpoint X coordinate (um)",
                        np.asarray([float(r["x_um"]) for r in seg_morph], dtype=np.float64),
                    ),
                    (
                        "y_um",
                        "Segment midpoint Y coordinate (um)",
                        np.asarray([float(r["y_um"]) for r in seg_morph], dtype=np.float64),
                    ),
                    (
                        "z_um",
                        "Segment midpoint Z coordinate (um)",
                        np.asarray([float(r["z_um"]) for r in seg_morph], dtype=np.float64),
                    ),
                    (
                        "diam_um",
                        "Segment diameter (um)",
                        np.asarray([float(r["diam_um"]) for r in seg_morph], dtype=np.float64),
                    ),
                    (
                        "length_um",
                        "Segment length (um)",
                        np.asarray([float(r["length_um"]) for r in seg_morph], dtype=np.float64),
                    ),
                ],
            )
            ecephys_module.add(seg_table)

        for key, trace in extracted_data.items():
            if (
                key.startswith("LFP_")
                and key not in ("LFP_time", "LFP_probe_meta", "LFP_segment_morphology")
                and isinstance(trace, (np.ndarray, list, tuple))
                and len(trace) > 0
            ):
                elec_label = key[len("LFP_"):]
                ecephys_module.add(
                    TimeSeries(
                        name=key,
                        data=np.asarray(trace, dtype=np.float64),
                        unit="uV",
                        starting_time=lfp_start,
                        rate=lfp_rate,
                        description=f"Extracellular LFP at virtual electrode {elec_label} (3D transmembrane currents)",
                    )
                )

        # 4. Respiratory Sensory Input Currents (/stimulus/presentation)
        for pop_name, cells in extracted_data.get("resp_currents", {}).items():
            if not cells:
                continue
            if self.pack_matrices:
                labels = []
                traces = []
                for idx, trace in cells.items():
                    if len(trace) > 0:
                        i, j = idx if isinstance(idx, (tuple, list)) else (idx, 0)
                        labels.append(f"I_resp_{pop_name}_{i}_{j}")
                        traces.append(np.asarray(trace, dtype=np.float64))
                self._add_packed_group(
                    nwbfile,
                    series_name=f"I_resp_{pop_name}",
                    labels=labels,
                    traces=traces,
                    unit="nA",
                    start_time=start_time,
                    rate=rate,
                    description=f"Packed tuft respiratory IClamp currents for {pop_name}",
                    is_stimulus=True,
                )
            else:
                for idx, trace in cells.items():
                    i, j = idx if isinstance(idx, (tuple, list)) else (idx, 0)
                    if len(trace) > 0:
                        nwbfile.add_stimulus(
                            TimeSeries(
                                name=f"I_resp_{pop_name}_{i}_{j}",
                                data=np.asarray(trace, dtype=np.float64),
                                unit="nA",
                                starting_time=start_time,
                                rate=rate,
                                description=f"Tuft respiratory IClamp current for {pop_name} at ({i}, {j})",
                            )
                        )

        # 5. Connectome Processing Module (DynamicTable mapping MC_i_j -> GC_k_l gemmules)
        connections = extracted_data.get("connections", [])
        if connections:
            connectome_module = nwbfile.create_processing_module(
                name="connectome",
                description="Synaptic connectivity and dendrodendritic triad map",
            )
            conn_table = self._build_dynamic_table(
                name="connections",
                description="Synaptic connections with grid coordinates and gemmule keys",
                col_specs=[
                    ("pre_id", "Presynaptic cell GID label", [str(c["pre"]) for c in connections]),
                    ("post_id", "Postsynaptic cell GID label", [str(c["post"]) for c in connections]),
                    ("pre_grid", "Presynaptic grid label (e.g. MC_0_1)", [str(c["pre_grid"]) for c in connections]),
                    ("post_grid", "Postsynaptic grid label (e.g. GC_I_0_3)", [str(c["post_grid"]) for c in connections]),
                    ("pathway", "Synaptic pathway type", [str(c.get("pathway", "")) for c in connections]),
                    ("branch", "Presynaptic dendritic branch", [str(c.get("branch", "")) for c in connections]),
                    (
                        "gemm_idx",
                        "Gemmule index on postsynaptic GC",
                        np.asarray([int(c.get("gemm_idx", -1)) for c in connections], dtype=np.int64),
                    ),
                    (
                        "gemm_key",
                        "Unique gemmule key matching ecephys traces",
                        [str(c.get("gemm_key", "")) for c in connections],
                    ),
                    (
                        "dist",
                        "Toroidal distance (um)",
                        np.asarray([float(c.get("dist", np.nan)) for c in connections], dtype=np.float64),
                    ),
                ],
            )
            connectome_module.add(conn_table)

        # 6. Write to disk
        with NWBHDF5IO(str(output_path), "w") as io:
            io.write(nwbfile)

        elapsed_s = time.perf_counter() - t0
        logger.info(f"[NWBExporter] Successfully written in {elapsed_s:.2f} s: {output_path}")
        return output_path