import logging
from hdmf.common import DynamicTable
import numpy as np

logger = logging.getLogger(__name__)


def compute_firing_rates(nwbfile, proc_module, t_start: float, t_stop: float) -> None:
    """
    Calculates per-population firing rates directly from nwbfile.units ragged arrays
    (avoiding slow DataFrame unpacking) and stores/updates them as an NWB DynamicTable.
    """
    units = getattr(nwbfile, "units", None)
    if units is None or len(units) == 0:
        logger.warning("[Processor] nwbfile.units table is empty. Skipping firing rates.")
        return

    n_units = len(units)
    duration_s = max(0.001, (t_stop - t_start) / 1000.0)
    t_start_s = t_start / 1000.0
    t_stop_s = t_stop / 1000.0

    if "population" in units.colnames:
        raw_pops = units["population"][:]
        unit_pops = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in raw_pops
        ]
    else:
        unit_pops = ["Unknown"] * n_units

    # Vectorized ragged VectorIndex spike counting
    spike_col = units["spike_times"]
    if hasattr(spike_col, "target") and hasattr(spike_col, "data"):
        end_indices = np.asarray(spike_col.data[:], dtype=np.int64)
        all_spikes = np.asarray(spike_col.target.data[:], dtype=np.float64)
        if all_spikes.size == 0:
            counts_per_unit = np.zeros(n_units, dtype=np.int64)
        else:
            in_win = (all_spikes >= t_start_s) & (all_spikes <= t_stop_s)
            cum_valid = np.concatenate(([0], np.cumsum(in_win, dtype=np.int64)))
            counts_per_unit = np.diff(np.concatenate(([0], cum_valid[end_indices])))
    else:
        counts_per_unit = np.asarray(
            [
                int(np.sum((np.asarray(spike_col[i]) >= t_start_s) & (np.asarray(spike_col[i]) <= t_stop_s)))
                for i in range(n_units)
            ],
            dtype=np.int64,
        )

    # Preserve population discovery order
    pop_cells: dict[str, int] = {}
    pop_spikes: dict[str, int] = {}
    for pop, spk_cnt in zip(unit_pops, counts_per_unit.tolist()):
        pop_cells[pop] = pop_cells.get(pop, 0) + 1
        pop_spikes[pop] = pop_spikes.get(pop, 0) + spk_cnt

    pops = list(pop_cells.keys())
    n_cells = [pop_cells[p] for p in pops]
    total_spks = [pop_spikes[p] for p in pops]
    mean_rates = [
        pop_spikes[p] / (pop_cells[p] * duration_s) if pop_cells[p] > 0 else 0.0
        for p in pops
    ]

    if "firing_rates" in proc_module.data_interfaces:
        tbl = proc_module["firing_rates"]
        if len(tbl) == len(pops):
            tbl["population"].data[:] = pops
            tbl["cell_count"].data[:] = n_cells
            tbl["total_spikes"].data[:] = total_spks
            tbl["mean_rate_hz"].data[:] = mean_rates
            return
        del proc_module.data_interfaces["firing_rates"]

    rates_table = DynamicTable(
        name="firing_rates",
        description="Per-population mean firing frequencies across the analysis window",
        id=list(range(len(pops))),
    )
    rates_table.add_column(name="population", description="Cell population name", data=pops)
    rates_table.add_column(name="cell_count", description="Number of cells in population", data=n_cells)
    rates_table.add_column(name="total_spikes", description="Spikes recorded in window", data=total_spks)
    rates_table.add_column(name="mean_rate_hz", description="Average firing rate (Hz)", data=mean_rates)
    proc_module.add(rates_table)