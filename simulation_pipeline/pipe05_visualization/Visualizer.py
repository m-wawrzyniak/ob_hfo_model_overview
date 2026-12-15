import logging
from pathlib import Path
import time
import h5py

from src.pipeline.pipe04_processor.proc_lfp_handler import (
    extract_lfp_component_name,
    resolve_target_lfp_channels,
)
from src.pipeline.pipe05_visualization.vis_lfp import plot_lfp_channel_suite
from src.pipeline.pipe05_visualization.vis_spiking import plot_spiking_summary
from src.pipeline.pipe05_visualization.vis_detailed import (
    plot_detailed_v,
    plot_detailed_dds,
)
from src.pipeline.pipe05_visualization.vis_lfp_decomposition import (
    _H5EcephysProxy,
    plot_lfp_decomposition_explorer,
)
from src.pipeline.pipe05_visualization.vis_model_topology import plot_model_topology_3d
from src.pipeline.pipe05_visualization.vis_intercolumnar_input import (
    plot_column_respiration_rasters,
)

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Visualizer generating all standard and interactive neurocomputational figures
    directly from simulation.nwb via h5py.
    """

    def __init__(
        self,
        config,
        prm,
        nwb_filename: str = "simulation.nwb",
        custom_logger: logging.Logger | None = None,
    ):
        self.config = config
        self.params = prm
        self.vis_dir = Path(config.vis_dir)
        self.data_dir = Path(config.data_dir)
        self.nwb_path = self.data_dir / nwb_filename

        if custom_logger is not None:
            self.logger = custom_logger
        else:
            sim_name = getattr(config, "sim_name", None)
            runner_logger = logging.getLogger(f"Runner_{sim_name}") if sim_name else None
            self.logger = (
                logging.getLogger(f"Runner_{sim_name}.Visualizer")
                if (runner_logger is not None and runner_logger.hasHandlers())
                else logger
            )

        self.vis_dir.mkdir(parents=True, exist_ok=True)

        self.has_mc = getattr(self.params, "ENABLE_MC", True)
        self.has_tc = getattr(self.params, "ENABLE_TC", False)
        self.has_pv = getattr(self.params, "ENABLE_PV", False)
        self.has_gc_i = getattr(self.params, "ENABLE_GC_I", True)
        self.has_gc_ii = getattr(self.params, "ENABLE_GC_II", False)
        self.has_gc_iii = getattr(self.params, "ENABLE_GC_III", False)

        pop_flags = [
            ("MC", self.has_mc),
            ("TC", self.has_tc),
            ("PV", self.has_pv),
            ("GC_I", self.has_gc_i),
            ("GC_II", self.has_gc_ii),
            ("GC_III", self.has_gc_iii),
        ]
        self.active_pops = [name for name, enabled in pop_flags if enabled]

    def _discover_extracellular_lfp_channels(self) -> list[str]:
        """Resolves target extracellular LFP TimeSeries matching parameter selectors via h5py."""
        if not self.nwb_path.exists():
            return []
        with h5py.File(self.nwb_path, "r") as f:
            if "processing" not in f or "ecephys" not in f["processing"]:
                return []
            proxy = _H5EcephysProxy(f["processing"]["ecephys"])
            return resolve_target_lfp_channels(
                proxy, self.params, progress_logger=self.logger
            )

    def main_visualize(self) -> None:
        t_total = time.perf_counter()
        self.logger.info("=== Starting Visualization Generation from NWB ===")

        try:
            t_range = (self.params.vis_start_t, self.params.vis_stop_t)

            # 1. LFP & Spectral Domain
            t0 = time.perf_counter()
            self.logger.info("\t [Stage 1/3] LFP & spectral figures...")
            if self.has_mc or self.has_tc:
                # A. Average MC somata sLFP
                self.logger.info("\t\t Rendering somatic sLFP suite...")
                plot_lfp_channel_suite(
                    self.nwb_path,
                    self.vis_dir,
                    self.config,
                    self.params,
                    raw_name="sLFP_raw",
                    filt_name="sLFP_filtered",
                    psd_table="pwr_spectrum",
                    bw_table="pwr_bandwidths",
                    wavelet_table="wavelet_power",
                    cycle_wavelet_table="wavelet_power_cycle_avg",
                    signal_file="sLFP_avMC_signal.png",
                    psd_file="sLFP_avMC_spct.png",
                    wavelet_file="sLFP_avMC_wvlt.png",
                    cycle_wavelet_file="sLFP_avMC_wvlt_cycle.png",
                    sliding_psd_file="sLFP_avMC_spct_anim.html",
                    signal_title="Average MC potential - sLFP",
                    spectral_suffix="",
                    unit="mV",
                )

                # B. Average MC synapse-site sLFP
                self.logger.info("\t\t Rendering MC synapse-site sLFP suite...")
                plot_lfp_channel_suite(
                    self.nwb_path,
                    self.vis_dir,
                    self.config,
                    self.params,
                    raw_name="sLFP_mc_syn_raw",
                    filt_name="sLFP_mc_syn_filtered",
                    psd_table="pwr_spectrum_mc_syn",
                    bw_table="pwr_bandwidths_mc_syn",
                    wavelet_table="wavelet_power_mc_syn",
                    cycle_wavelet_table="wavelet_power_mc_syn_cycle_avg",
                    signal_file="sLFP_MCsyn_signal.png",
                    psd_file="sLFP_MCsyn_spct.png",
                    wavelet_file="sLFP_MCsyn_wvlt.png",
                    cycle_wavelet_file="sLFP_MCsyn_wvlt_cycle.png",
                    sliding_psd_file="sLFP_MCsyn_spct_anim.html",
                    signal_title="MC Synapse potential - sLFP",
                    spectral_suffix="MC Synapse Sites",
                    unit="mV",
                )

                # C. Current-based extracellular LFPs -> visualizations/signal_components/<component>/
                lfp_channels = self._discover_extracellular_lfp_channels()
                components_root = self.vis_dir / "signal_components"
                components_root.mkdir(exist_ok=True)
                if not lfp_channels:
                    self.logger.info("\t\t No matching non-zero extracellular LFP channels to plot.")
                else:
                    total_ch = len(lfp_channels)
                    for idx, lfp_channel in enumerate(lfp_channels, start=1):
                        elec_label = lfp_channel.removeprefix("LFP_")
                        comp_name = extract_lfp_component_name(lfp_channel)
                        self.logger.info(
                            f"\t\t [{idx}/{total_ch}] {lfp_channel} -> signal_components/{comp_name}/"
                        )
                        comp_vis_dir = components_root / comp_name
                        comp_vis_dir.mkdir(parents=True, exist_ok=True)

                        plot_lfp_channel_suite(
                            self.nwb_path,
                            comp_vis_dir,
                            self.config,
                            self.params,
                            raw_name=lfp_channel,
                            filt_name=f"{lfp_channel}_filtered",
                            psd_table=f"pwr_spectrum_{lfp_channel}",
                            bw_table=f"pwr_bandwidths_{lfp_channel}",
                            wavelet_table=f"wavelet_power_{lfp_channel}",
                            cycle_wavelet_table=f"wavelet_power_{lfp_channel}_cycle_avg",
                            signal_file=f"{lfp_channel}_signal.png",
                            psd_file=f"{lfp_channel}_spct.png",
                            wavelet_file=f"{lfp_channel}_wvlt.png",
                            cycle_wavelet_file=f"{lfp_channel}_wvlt_cycle.png",
                            sliding_psd_file=f"{lfp_channel}_spct_anim.html",
                            signal_title=f"Extracellular LFP ({elec_label})",
                            spectral_suffix=f"Extracellular LFP ({elec_label})",
                            unit="uV",
                        )

                # D. Interactive LFP Decomposition Explorer
                self.logger.info("\t\t Rendering interactive LFP decomposition explorer...")
                plot_lfp_decomposition_explorer(
                    nwb_path=self.nwb_path,
                    vis_dir=components_root,
                    config=self.config,
                    params=self.params,
                    x_limit=(0, 250),
                )
            else:
                self.logger.info("\t\t Skipping LFP visualizations (requires MC or TC).")
            self.logger.info(f"\t\t Stage 1 finished in {time.perf_counter() - t0:.2f} s.")

            # 2. Spiking & Intercolumnar Respiration Plots
            t0 = time.perf_counter()
            self.logger.info("\t [Stage 2/3] Spiking raster, firing-rate & column respiration plots...")
            plot_spiking_summary(self.nwb_path, self.vis_dir, self.active_pops, xlim=t_range)
            plot_column_respiration_rasters(
                nwb_path=self.nwb_path,
                vis_dir=self.vis_dir,
                params=self.params,
                xlim=(0.0, self.params.SIM_TIME),
            )
            self.logger.info(f"\t\t Stage 2 finished in {time.perf_counter() - t0:.2f} s.")

            # 3. Detailed Interactive Voltage, Triad & 3D Topology Explorers
            t0 = time.perf_counter()
            self.logger.info("\t [Stage 3/3] Detailed voltage, synaptic triad & 3D topology explorers...")
            plot_detailed_v(self.nwb_path, self.vis_dir, self.config, self.params, self.active_pops)
            plot_detailed_dds(self.nwb_path, self.vis_dir, self.config, self.params, self.active_pops)
            plot_model_topology_3d(self.nwb_path, self.vis_dir, self.config, self.params)
            self.logger.info(f"\t\t Stage 3 finished in {time.perf_counter() - t0:.2f} s.")

            self.logger.info(
                f"=== Visualizations Complete in {time.perf_counter() - t_total:.2f} s ==="
            )
        except Exception as e:
            self.logger.error(f"Visualization generation failed: {str(e)}")
            raise