import logging
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

logger = logging.getLogger(__name__)


class NWBReader:
    """Convenience wrapper for lazy querying of simulation NWB datasets."""

    def __init__(self, nwb_path: str | Path):
        self.nwb_path = Path(nwb_path)
        self._io = None
        self.nwb = None

    def __enter__(self):
        if not self.nwb_path.exists():
            raise FileNotFoundError(f"NWB file does not exist: {self.nwb_path}")
        self._io = NWBHDF5IO(str(self.nwb_path), mode="r")
        self.nwb = self._io.read()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._io:
            self._io.close()

    @property
    def ecephys(self):
        if self.nwb and "ecephys" in self.nwb.processing:
            return self.nwb.processing["ecephys"]
        return None

    def get_spikes_df(self) -> pd.DataFrame:
        """Loads discrete spike times from the NWB Units table."""
        if not self.nwb or not self.nwb.units:
            return pd.DataFrame(columns=["gid", "population", "spike_time"])

        df_units = self.nwb.units.to_dataframe()
        records = []
        for gid, row in df_units.iterrows():
            pop = row.get("population", "Unknown")
            for t in row.get("spike_times", []):
                records.append({
                    "Cell_ID": f"{pop}_{gid}",
                    "gid": gid,
                    "Population": pop,
                    "SpikeTime_ms": float(t * 1000.0)  # Convert seconds to ms
                })
        return pd.DataFrame(records)

    def get_time_series(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Fetches (time_ms, data) for any continuous TimeSeries in ecephys."""
        if not self.ecephys or name not in self.ecephys.data_interfaces:
            return np.array([]), np.array([])

        ts = self.ecephys[name]
        data = ts.data[:]
        if hasattr(ts, "rate") and ts.rate:
            dt_s = 1.0 / ts.rate
            t_s = np.arange(len(data)) * dt_s + getattr(ts, "starting_time", 0.0)
            time_ms = t_s * 1000.0
        elif hasattr(ts, "timestamps") and ts.timestamps:
            time_ms = np.array(ts.timestamps[:]) * 1000.0
        else:
            time_ms = np.arange(len(data))
        return time_ms, data

    def get_all_soma_voltages(self, pop_name: str) -> dict[str, np.ndarray]:
        """Fetches all somatic voltage traces belonging to a specific population."""
        if not self.ecephys:
            return {}
        prefix = f"V_soma_{pop_name}_"
        return {
            name: ts.data[:]
            for name, ts in self.ecephys.data_interfaces.items()
            if name.startswith(prefix)
        }

    def get_gemmule_voltages(self, pop_name: str) -> dict[str, np.ndarray]:
        """Fetches dynamic gemmule voltages."""
        if not self.ecephys:
            return {}
        prefix = f"V_gemm_{pop_name}_"
        return {
            name: ts.data[:]
            for name, ts in self.ecephys.data_interfaces.items()
            if name.startswith(prefix)
        }

    def get_table_as_df(self, table_name: str) -> pd.DataFrame:
        """Reads a DynamicTable from ecephys or analysis as a pandas DataFrame."""
        if self.ecephys and table_name in self.ecephys.data_interfaces:
            return self.ecephys[table_name].to_dataframe()
        if self.nwb and table_name in self.nwb.analysis:
            return self.nwb.analysis[table_name].to_dataframe()
        return pd.DataFrame()

    @staticmethod
    def fast_read_table(nwb_path: str | Path, table_path: str) -> pd.DataFrame:
        """
        Reads an NWB DynamicTable directly from HDF5 via h5py (e.g.
        'processing/ecephys/lfp_segments' or 'processing/ecephys/pwr_spectrum')
        without triggering PyNWB's full object-tree deserialization.
        """
        nwb_path = Path(nwb_path)
        if not nwb_path.exists():
            return pd.DataFrame()

        with h5py.File(nwb_path, "r") as f:
            if table_path not in f:
                return pd.DataFrame()
            grp = f[table_path]

            col_names = grp.attrs.get("colnames", None)
            if col_names is None:
                col_names = [
                    k for k, v in grp.items()
                    if isinstance(v, h5py.Dataset) and k != "id" and not k.endswith("_index")
                ]
            else:
                col_names = [
                    c.decode("utf-8") if isinstance(c, bytes) else str(c)
                    for c in col_names
                ]

            data = {}
            for col in col_names:
                if col not in grp or f"{col}_index" in grp:
                    continue  # Skip ragged VectorIndex columns unless explicitly requested
                arr = grp[col][:]
                if arr.dtype.kind in ("S", "O"):
                    arr = np.array([
                        x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in arr
                    ])
                data[col] = arr

        return pd.DataFrame(data)

    @staticmethod
    def fast_read_timeseries(
            nwb_path: str | Path, ts_path: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Reads (time_ms, data) directly from an HDF5 TimeSeries group
        (e.g. 'processing/ecephys/LFP_ch00_total').
        """
        nwb_path = Path(nwb_path)
        if not nwb_path.exists():
            return np.array([]), np.array([])

        with h5py.File(nwb_path, "r") as f:
            if ts_path not in f:
                return np.array([]), np.array([])
            grp = f[ts_path]
            data = grp["data"][:]

            if "starting_time" in grp:
                st_ds = grp["starting_time"]
                start_s = float(st_ds[()])
                rate = float(st_ds.attrs.get("rate", 0.0))
                if rate > 0.0:
                    t_ms = (np.arange(len(data), dtype=np.float64) / rate + start_s) * 1000.0
                    return t_ms, data
            if "timestamps" in grp:
                return grp["timestamps"][:] * 1000.0, data

        return np.arange(len(data), dtype=np.float64), data

    @staticmethod
    def fast_list_ecephys_keys(nwb_path: str | Path) -> list[str]:
        """Lists all object names under /processing/ecephys without PyNWB overhead."""
        nwb_path = Path(nwb_path)
        if not nwb_path.exists():
            return []
        with h5py.File(nwb_path, "r") as f:
            if "processing/ecephys" not in f:
                return []
            return list(f["processing/ecephys"].keys())

    @staticmethod
    def fast_read_spikes(nwb_path: str | Path) -> pd.DataFrame:
        """
        Unpacks ragged /units/spike_times + spike_times_index directly via h5py
        into a DataFrame with columns ['Cell_ID', 'gid', 'Population', 'SpikeTime_ms'].
        """
        nwb_path = Path(nwb_path)
        if not nwb_path.exists():
            return pd.DataFrame(columns=["Cell_ID", "gid", "Population", "SpikeTime_ms"])

        with h5py.File(nwb_path, "r") as f:
            if "units" not in f or "spike_times" not in f["units"]:
                return pd.DataFrame(columns=["Cell_ID", "gid", "Population", "SpikeTime_ms"])

            u = f["units"]
            all_spikes_ms = u["spike_times"][:] * 1000.0
            idx = u["spike_times_index"][:]
            n_units = len(idx)

            gids = u["id"][:] if "id" in u else np.arange(n_units)
            if "population" in u:
                raw_pop = u["population"][:]
                pops = [
                    p.decode("utf-8") if isinstance(p, bytes) else str(p)
                    for p in raw_pop
                ]
            else:
                pops = ["Unknown"] * n_units

        counts = np.diff(np.concatenate(([0], idx)))
        non_empty = counts > 0
        if not np.any(non_empty):
            return pd.DataFrame(columns=["Cell_ID", "gid", "Population", "SpikeTime_ms"])

        unit_gids = np.repeat(gids[non_empty], counts[non_empty])
        unit_pops = np.repeat(np.array(pops, dtype=object)[non_empty], counts[non_empty])
        cell_ids = np.array([f"{p}_{g}" for p, g in zip(unit_pops, unit_gids)], dtype=object)

        return pd.DataFrame({
            "Cell_ID": cell_ids,
            "gid": unit_gids,
            "Population": unit_pops,
            "SpikeTime_ms": all_spikes_ms,
        })