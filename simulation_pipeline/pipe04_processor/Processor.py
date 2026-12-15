import logging
from pathlib import Path
import time
from pynwb import NWBHDF5IO

from src.pipeline.pipe04_processor.proc_lfp_current import process_currentbased_lfps
from src.pipeline.pipe04_processor.proc_lfp_voltage import compute_mc_syn_slfp, compute_somatic_slfp
from src.pipeline.pipe04_processor.proc_spectral_analysis import (
    compute_spectral_analysis,
    compute_wavelet_analysis,
)
from src.pipeline.pipe04_processor.proc_spiking_analysis import compute_firing_rates

logger = logging.getLogger(__name__)


class Processor:
    """
    Post-simulation processor that reads raw traces from simulation.nwb,
    orchestrates somatic sLFP, MC lateral-dendrite synapse-site sLFP, and
    3D transmembrane-current extracellular LFP analyses, along with firing rates,
    appending all derived data directly back into the same NWB file.
    """

    def __init__(
        self,
        config,
        params,
        nwb_filename: str = "simulation.nwb",
        custom_logger: logging.Logger | None = None,
    ):
        self.config = config
        self.params = params
        self.nwb_path = Path(config.data_dir) / nwb_filename

        # Inherit Runner_<sim_name> console + file handlers when available
        if custom_logger is not None:
            self.logger = custom_logger
        else:
            runner_logger = logging.getLogger(f"Runner_{config.sim_name}")
            self.logger = (
                logging.getLogger(f"Runner_{config.sim_name}.Processor")
                if runner_logger.hasHandlers()
                else logger
            )

        self.record_dt = getattr(params, "record_dt", 0.2)
        self.fs = 1000.0 / self.record_dt  # Sampling rate (Hz)

        self.t_start = getattr(params, "vis_start_t", 100.0)
        self.t_stop = getattr(params, "vis_stop_t", getattr(params, "SIM_TIME", 2500.0))

        # Respiration cycle parameters anchored to STIM_MC_ONSET
        self.stim_freq = float(getattr(params, "STIM_FREQ", 3.5))
        self.cycle_anchor_ms = float(getattr(params, "STIM_MC_ONSET", 140.0))
        self.cycle_period_ms = 1000.0 / self.stim_freq if self.stim_freq > 0 else 0.0

        # Standard canonical bands
        self.bands = {
            "Theta": getattr(params, "theta_band", (3.5, 8.5)),
            "Beta": getattr(params, "beta_band", (12.0, 25.0)),
            "LowGamma": getattr(params, "lowgamma_band", (25.0, 70.0)),
            "HighGamma": getattr(params, "highgamma_band", (70.0, 100.0)),
            "HFO": getattr(params, "hfo_band", (130.0, 180.0)),
            "Total": getattr(params, "total_band", (2.0, 230.0)),
        }

    def main_process(self) -> None:
        """
        Executes signal processing and saves all derived metrics directly
        into the existing NWB file in append mode.
        """
        t_start_total = time.perf_counter()
        self.logger.info(f"=== Starting NWB Processing for {self.config.sim_name} ===")
        if not self.nwb_path.exists():
            raise FileNotFoundError(f"Cannot process: NWB dataset not found at {self.nwb_path}")

        total_stages = 4
        with NWBHDF5IO(str(self.nwb_path), mode="a") as io:
            t0 = time.perf_counter()
            nwbfile = io.read()
            self.logger.info(f"\t Opened NWB dataset in {time.perf_counter() - t0:.2f} s.")

            if "ecephys" in nwbfile.processing:
                proc_module = nwbfile.processing["ecephys"]
            else:
                proc_module = nwbfile.create_processing_module(
                    name="ecephys", description="Extracted and processed electrophysiology data"
                )

            # 1A. Somatic sLFP + Spectral/Wavelet
            t0 = time.perf_counter()
            self.logger.info(f"\t [Stage 1/{total_stages}] Somatic sLFP & spectral/wavelet...")
            compute_somatic_slfp(proc_module, self.params, self.fs)
            self._run_spectral_and_wavelet(
                proc_module,
                lfp_name="sLFP_filtered",
                psd_name="pwr_spectrum",
                bands_name="pwr_bandwidths",
                wavelet_name="wavelet_power",
            )
            self.logger.info(f"\t\t Stage 1 finished in {time.perf_counter() - t0:.2f} s.")

            # 1B. MC Lateral-Dendrite Synapse-Site sLFP + Spectral/Wavelet
            t0 = time.perf_counter()
            self.logger.info(f"\t [Stage 2/{total_stages}] MC synapse-site sLFP & spectral/wavelet...")
            if compute_mc_syn_slfp(proc_module, self.params, self.fs):
                self._run_spectral_and_wavelet(
                    proc_module,
                    lfp_name="sLFP_mc_syn_filtered",
                    psd_name="pwr_spectrum_mc_syn",
                    bands_name="pwr_bandwidths_mc_syn",
                    wavelet_name="wavelet_power_mc_syn",
                )
            self.logger.info(f"\t\t Stage 2 finished in {time.perf_counter() - t0:.2f} s.")

            # 1C. 3D Transmembrane-Current Extracellular LFPs
            t0 = time.perf_counter()
            self.logger.info(f"\t [Stage 3/{total_stages}] Current-based extracellular LFPs...")
            process_currentbased_lfps(
                proc_module=proc_module,
                params=self.params,
                default_fs=self.fs,
                t_start=self.t_start,
                t_stop=self.t_stop,
                bands=self.bands,
                cycle_anchor_ms=self.cycle_anchor_ms,
                cycle_period_ms=self.cycle_period_ms,
                stim_freq=self.stim_freq,
                progress_logger=self.logger,
            )
            self.logger.info(f"\t\t Stage 3 finished in {time.perf_counter() - t0:.2f} s.")

            # 2. Population Firing Rates
            t0 = time.perf_counter()
            self.logger.info(f"\t [Stage 4/{total_stages}] Population firing rates...")
            compute_firing_rates(nwbfile, proc_module, self.t_start, self.t_stop)
            self.logger.info(f"\t\t Stage 4 finished in {time.perf_counter() - t0:.2f} s.")

            t0 = time.perf_counter()
            self.logger.info("\t Flushing derived metrics to NWB...")
            io.write(nwbfile)
            self.logger.info(f"\t Flushed NWB in {time.perf_counter() - t0:.2f} s.")

        self.logger.info(
            f"=== NWB Processing Complete in {time.perf_counter() - t_start_total:.2f} s: "
            f"All derived metrics written to {self.nwb_path} ==="
        )

    def _run_spectral_and_wavelet(
        self,
        proc_module,
        lfp_name: str,
        psd_name: str,
        bands_name: str,
        wavelet_name: str,
    ) -> None:
        compute_spectral_analysis(
            proc_module=proc_module,
            t_start=self.t_start,
            t_stop=self.t_stop,
            bands=self.bands,
            lfp_name=lfp_name,
            psd_name=psd_name,
            bands_name=bands_name,
        )
        compute_wavelet_analysis(
            proc_module=proc_module,
            t_start=self.t_start,
            t_stop=self.t_stop,
            cycle_anchor_ms=self.cycle_anchor_ms,
            cycle_period_ms=self.cycle_period_ms,
            stim_freq=self.stim_freq,
            lfp_name=lfp_name,
            wavelet_name=wavelet_name,
        )