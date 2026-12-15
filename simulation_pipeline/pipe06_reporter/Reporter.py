import json
import logging
from pathlib import Path
from fpdf import FPDF

logger = logging.getLogger(__name__)


class PDFReport(FPDF):
    """Custom FPDF class providing standardized running headers and footers."""

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(128)
            self.cell(0, 8, "Olfactory Bulb Simulation Report", border=False, align="R")
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


class Reporter:
    """
    Automated PDF report generator for individual simulation runs.
    Compiles simulation parameters, derived analysis metrics, and generated figures.
    """

    def __init__(self, config, prm):
        self.config = config
        self.params = prm

        self.sim_name = getattr(config, "sim_name", "Simulation")
        self.sim_root = getattr(config, "sim_root", Path(config.data_dir).parent)
        self.vis_dir = Path(config.vis_dir)
        self.reports_dir = getattr(config, "reports_dir", self.sim_root / "reports")
        self.metadata_dir = getattr(config, "metadata_dir", self.sim_root / "metadata")

        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _sanitize(self, text: str) -> str:
        """Sanitizes text strings to prevent FPDF Latin-1 encoding crashes."""
        return str(text).encode("latin-1", "replace").decode("latin-1")

    def _format_value(self, val) -> str:
        """Formats numbers cleanly in scientific notation or rounded floats."""
        if isinstance(val, bool):
            return str(val)
        if isinstance(val, int):
            return str(val)
        if isinstance(val, float):
            if abs(val) >= 1e4 or (0 < abs(val) < 1e-3):
                return f"{val:.3e}"
            return f"{val:.4f}"
        return str(val)

    def _get_parameter_dictionary(self) -> dict:
        """
        Retrieves active simulation parameters either from the saved
        JSON snapshot or directly by inspecting the Parameters mixin instance.
        """
        snapshot_file = self.metadata_dir / "params_snapshot.json"
        if snapshot_file.exists():
            try:
                with open(snapshot_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load params_snapshot.json: {e}")

        # Fallback: dynamic extraction from modular mixin attributes
        params_dict = {}
        excluded = {"update", "save_snapshot"}
        for key in dir(self.params):
            if not key.startswith("_") and key not in excluded:
                val = getattr(self.params, key)
                if isinstance(val, (int, float, str, list, bool, tuple)):
                    params_dict[key] = val
        return params_dict

    def generate_report(self, filename: str = None) -> Path:
        """Compiles and renders the complete simulation PDF document."""
        logger.info(f"[Reporter] Compiling PDF report for '{self.sim_name}'...")

        pdf = PDFReport()
        pdf.set_auto_page_break(auto=True, margin=15)

        # -------------------------------------------------------------
        # 1. Cover & Table of Contents Page
        # -------------------------------------------------------------
        pdf.add_page()
        pdf.ln(10)
        pdf.set_font("Helvetica", "B", 22)
        pdf.cell(0, 15, self._sanitize(f"Simulation Report: {self.sim_name}"), ln=True, align="C")
        pdf.ln(10)

        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "Table of Contents", ln=True)
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 8, "1. Simulation Parameters", ln=True)
        pdf.cell(0, 8, "2. Summary Analytics", ln=True)
        pdf.cell(0, 8, "3. Visualizations & Diagnostic Traces", ln=True)
        pdf.ln(15)

        # -------------------------------------------------------------
        # 2. Parameters Section
        # -------------------------------------------------------------
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "1. Simulation Parameters", ln=True)
        pdf.ln(3)

        pdf.set_font("Courier", "", 9)
        param_dict = self._get_parameter_dictionary()

        if param_dict:
            for k in sorted(param_dict.keys()):
                formatted_val = self._format_value(param_dict[k])
                line = f"{k:<30}: {formatted_val}"
                pdf.cell(0, 5, self._sanitize(line), ln=True)
        else:
            pdf.set_font("Helvetica", "I", 10)
            pdf.cell(0, 8, "No parameter definitions found.", ln=True)

        # -------------------------------------------------------------
        # 3. Summary Analytics Section (from NWB or Metadata)
        # -------------------------------------------------------------
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "2. Summary Analytics", ln=True)
        pdf.ln(4)

        # Check for NWB data metrics
        nwb_path = Path(self.config.data_dir) / "simulation.nwb"
        has_metrics = False

        if nwb_path.exists():
            try:
                from src.pipeline.pipe03_NWBhandler.NWBReader import NWBReader

                with NWBReader(nwb_path) as reader:
                    df_bands = reader.get_table_as_df("pwr_bandwidths")
                    df_rates = reader.get_table_as_df("firing_rates")

                # Bandwidth Power Table
                if not df_bands.empty:
                    has_metrics = True
                    pdf.set_font("Helvetica", "B", 12)
                    pdf.cell(0, 8, "Frequency Bandwidth Integration:", ln=True)
                    pdf.ln(2)

                    pdf.set_font("Courier", "B", 9)
                    header = f"{'Band':<12} {'Range (Hz)':<15} {'Abs Power':<15} {'Frac Power':<12}"
                    pdf.cell(0, 5, header, ln=True)
                    pdf.set_font("Courier", "", 9)

                    for _, row in df_bands.iterrows():
                        b_name = str(row["band"])
                        f_range = f"{row['freq_min_hz']:.1f}-{row['freq_max_hz']:.1f}"
                        abs_p = f"{row['absolute_power']:.3e}"
                        frac_p = f"{row['fractional_power']:.3f}"
                        line = f"{b_name:<12} {f_range:<15} {abs_p:<15} {frac_p:<12}"
                        pdf.cell(0, 5, line, ln=True)

                    pdf.ln(6)

                # Mean Firing Rates Table
                if not df_rates.empty:
                    has_metrics = True
                    pdf.set_font("Helvetica", "B", 12)
                    pdf.cell(0, 8, "Population Spiking Activity:", ln=True)
                    pdf.ln(2)

                    pdf.set_font("Courier", "B", 9)
                    header = f"{'Population':<15} {'Cells':<10} {'Spikes':<12} {'Mean Rate (Hz)':<15}"
                    pdf.cell(0, 5, header, ln=True)
                    pdf.set_font("Courier", "", 9)

                    for _, row in df_rates.iterrows():
                        pop = str(row["population"])
                        cells = str(row["cell_count"])
                        spks = str(row["total_spikes"])
                        rate = f"{row['mean_rate_hz']:.2f}"
                        line = f"{pop:<15} {cells:<10} {spks:<12} {rate:<15}"
                        pdf.cell(0, 5, line, ln=True)

                    pdf.ln(6)

            except Exception as e:
                logger.warning(f"Could not extract summary tables from NWB: {e}")

        if not has_metrics:
            pdf.set_font("Helvetica", "I", 10)
            pdf.cell(0, 8, "No processed summary tables found.", ln=True)

        # -------------------------------------------------------------
        # 4. Visualizations Section
        # -------------------------------------------------------------
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "3. Visualizations", ln=True)
        pdf.ln(4)

        if self.vis_dir.exists():
            png_files = sorted(self.vis_dir.glob("*.png"))

            if not png_files:
                pdf.set_font("Helvetica", "I", 10)
                pdf.cell(0, 8, "No PNG plots found in visualization directory.", ln=True)
            else:
                for plot_path in png_files:
                    # Page-break protection before placing the next figure
                    if pdf.get_y() > 180:
                        pdf.add_page()

                    pdf.set_font("Helvetica", "B", 11)
                    title_name = plot_path.stem.replace("_", " ").title()
                    pdf.cell(0, 7, self._sanitize(title_name), ln=True)

                    pdf.set_font("Helvetica", "I", 8)
                    pdf.set_text_color(100)
                    pdf.cell(0, 5, self._sanitize(plot_path.name), ln=True)
                    pdf.set_text_color(0)

                    # Standard A4 printable image width
                    pdf.image(str(plot_path), w=180)
                    pdf.ln(10)
        else:
            pdf.set_font("Helvetica", "I", 10)
            pdf.cell(0, 8, "Visualization directory does not exist.", ln=True)

        # -------------------------------------------------------------
        # 5. Output File
        # -------------------------------------------------------------
        if filename is None:
            filename = f"report_{self.sim_name}.pdf"

        output_path = self.reports_dir / filename
        pdf.output(str(output_path))
        logger.info(f"[Reporter] PDF Report written successfully to: {output_path}")
        return output_path