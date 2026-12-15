import json
import logging
from pathlib import Path
from fpdf import FPDF
import pandas as pd

logger = logging.getLogger(__name__)


class PDFBatchReport(FPDF):
    """Custom FPDF layout providing headers and footers for the batch report."""

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(128)
            self.cell(0, 8, "Batch Simulation Aggregate Report", border=False, align="R")
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


class BatchReporter:
    """
    Automated aggregate PDF report generator for multi-simulation batch runs.
    Compiles:
      1. Batch overview, static baseline parameters, and varied parameter bounds
      2. Aggregate summary tables (e.g. from batch_summary.csv or pwr_peaks.csv)
      3. Aggregated figures (e.g., 3D scatter plots, static slices)
      4. Individual simulation entries with varied parameters and diagnostic plots
    """

    def __init__(self, config, nominal_params: dict, param_bounds: dict, batch_name: str | None = None):
        self.config = config
        self.batch_name = batch_name or getattr(config, "batch_name", "Batch")
        self.nominal_params = nominal_params or {}
        self.param_bounds = param_bounds or {}

        # Resolve directory handles
        self.agg_results = Path(self.config.agg_results)
        self.ind_results = Path(self.config.ind_results)
        self.status_file = Path(self.config.status_file)
        self.agg_vis_dir = getattr(self.config, "agg_vis_dir", self.agg_results / "visualizations")
        self.agg_reports_dir = getattr(self.config, "agg_reports_dir", self.agg_results / "reports")
        self.agg_data_dir = getattr(self.config, "agg_data_dir", self.agg_results / "data")

        self.agg_reports_dir.mkdir(parents=True, exist_ok=True)
        self.pdf = PDFBatchReport()
        self.pdf.set_auto_page_break(auto=True, margin=15)

    def _sanitize(self, text: str) -> str:
        """Sanitizes text strings to prevent Latin-1 encoding errors in FPDF."""
        return str(text).encode("latin-1", "replace").decode("latin-1")

    def _format_value(self, val) -> str:
        """Formats numbers in clean scientific notation or rounded floats."""
        if isinstance(val, bool):
            return str(val)
        if isinstance(val, int):
            return str(val)
        if isinstance(val, float):
            if abs(val) >= 1e4 or (0 < abs(val) < 1e-3):
                return f"{val:.3e}"
            return f"{val:.4f}"
        return str(val)

    def _add_title_and_parameters(self):
        """Builds cover page, table of contents, and parameter boundaries."""
        self.pdf.add_page()
        self.pdf.ln(10)
        self.pdf.set_font("Helvetica", "B", 22)
        self.pdf.cell(0, 15, self._sanitize(f"Batch Simulation Report: {self.batch_name}"), ln=True, align="C")
        self.pdf.ln(8)

        # 1. Varied Parameters Summary
        self.pdf.set_font("Helvetica", "B", 14)
        self.pdf.cell(0, 10, "1. Varied Parameter Dimensions (Grid Space):", ln=True)
        self.pdf.set_font("Courier", "", 9)

        if self.param_bounds:
            for k, v in sorted(self.param_bounds.items()):
                line = f"{k:<30}: {v}"
                self.pdf.cell(0, 5, self._sanitize(line), ln=True)
        else:
            self.pdf.set_font("Helvetica", "I", 10)
            self.pdf.cell(0, 6, "No parameters were varied in this batch execution.", ln=True)

        self.pdf.ln(8)

        # 2. Static Parameters
        self.pdf.set_font("Helvetica", "B", 14)
        self.pdf.cell(0, 10, "2. Static Parameters (Nominal Values):", ln=True)
        self.pdf.set_font("Courier", "", 9)

        static_params = {k: v for k, v in self.nominal_params.items() if k not in self.param_bounds}
        if static_params:
            for k in sorted(static_params.keys()):
                val = static_params[k]
                if isinstance(val, dict):
                    self.pdf.cell(0, 5, self._sanitize(f"{k}:"), ln=True)
                    for sub_k, sub_v in sorted(val.items()):
                        line = f"  {sub_k:<28}: {self._format_value(sub_v)}"
                        self.pdf.cell(0, 5, self._sanitize(line), ln=True)
                else:
                    line = f"{k:<30}: {self._format_value(val)}"
                    self.pdf.cell(0, 5, self._sanitize(line), ln=True)

    def _add_aggregate_metrics_section(self):
        """Reads aggregated batch summary tables and displays top findings."""
        summary_csv = self.agg_data_dir / "pwr_peaks.csv"
        if not summary_csv.exists():
            summary_csv = self.agg_data_dir / "batch_summary.csv"

        if not summary_csv.exists():
            return

        df = pd.read_csv(summary_csv)
        if df.empty:
            return

        self.pdf.add_page()
        self.pdf.set_font("Helvetica", "B", 16)
        self.pdf.cell(0, 10, "3. Aggregated Batch Metrics", ln=True)
        self.pdf.ln(4)

        # Display condensed metrics table preview
        self.pdf.set_font("Helvetica", "B", 11)
        self.pdf.cell(0, 8, "Aggregated Results Table Preview (First 25 Runs):", ln=True)
        self.pdf.set_font("Courier", "B", 8)

        # Select relevant columns for printable width
        param_cols = [c for c in df.columns if c.startswith("param_")]
        key_metrics = [c for c in ["peak_freq_hz", "peak_freq", "abs_pwr_LowGamma", "abs_pwr_HFO", "abs_pwr_Total"] if c in df.columns]
        display_cols = ["sim_name"] + param_cols[:2] + key_metrics[:3]
        display_df = df[[c for c in display_cols if c in df.columns]].head(25)

        header_str = " ".join([f"{c[:14]:<15}" for c in display_df.columns])
        self.pdf.cell(0, 5, self._sanitize(header_str), ln=True)
        self.pdf.set_font("Courier", "", 8)

        for _, row in display_df.iterrows():
            row_items = []
            for col in display_df.columns:
                val = row[col]
                row_items.append(f"{self._format_value(val)[:14]:<15}")
            line = " ".join(row_items)
            self.pdf.cell(0, 5, self._sanitize(line), ln=True)

        self.pdf.ln(8)

    def _add_aggregate_visualizations_section(self):
        """Embeds all PNG plots found in agg_results/visualizations."""
        if not self.agg_vis_dir.exists():
            return

        png_files = sorted(list(self.agg_vis_dir.glob("*.png")))
        if not png_files:
            return

        self.pdf.add_page()
        self.pdf.set_font("Helvetica", "B", 16)
        self.pdf.cell(0, 10, "4. Aggregated Parameter Visualizations", ln=True)
        self.pdf.ln(4)

        for png_path in png_files:
            if self.pdf.get_y() > 180:
                self.pdf.add_page()

            self.pdf.set_font("Helvetica", "B", 11)
            title_name = png_path.stem.replace("_", " ").title()
            self.pdf.cell(0, 7, self._sanitize(title_name), ln=True)

            self.pdf.set_font("Helvetica", "I", 8)
            self.pdf.set_text_color(100)
            self.pdf.cell(0, 5, self._sanitize(png_path.name), ln=True)
            self.pdf.set_text_color(0)

            self.pdf.image(str(png_path), w=180)
            self.pdf.ln(10)

    def _add_simulation_entries(self, batch_status: dict):
        """Adds dedicated breakdown pages for each individual simulation."""
        completed_sims = [s for s, meta in batch_status.items() if meta.get("status") == "complete"]

        for sim_name in sorted(completed_sims):
            sim_meta = batch_status[sim_name]
            self.pdf.add_page()

            self.pdf.set_font("Helvetica", "B", 14)
            self.pdf.cell(0, 10, self._sanitize(f"Simulation: {sim_name}"), ln=True)

            self.pdf.set_font("Helvetica", "B", 11)
            self.pdf.cell(0, 7, "Parameter Overrides for this run:", ln=True)
            self.pdf.set_font("Courier", "", 9)

            sim_params = sim_meta.get("params", {})
            for key in sorted(self.param_bounds.keys()):
                if key in sim_params:
                    formatted_val = self._format_value(sim_params[key])
                    self.pdf.cell(0, 5, self._sanitize(f"  {key:<28}: {formatted_val}"), ln=True)

            self.pdf.ln(4)

            # Insert simulation visualizations
            sim_vis_dir = self.ind_results / sim_name / "visualizations"
            if sim_vis_dir.exists():
                png_files = sorted(list(sim_vis_dir.glob("*.png")))
                if png_files:
                    for plot_path in png_files:
                        if self.pdf.get_y() > 180:
                            self.pdf.add_page()

                        self.pdf.set_font("Helvetica", "I", 8)
                        self.pdf.set_text_color(100)
                        self.pdf.cell(0, 5, self._sanitize(plot_path.name), ln=True)
                        self.pdf.set_text_color(0)

                        self.pdf.image(str(plot_path), w=180)
                        self.pdf.ln(6)
                else:
                    self.pdf.set_font("Helvetica", "I", 9)
                    self.pdf.cell(0, 6, "No individual PNG plots found.", ln=True)

    def generate_report(self, filename: str | None = None) -> Path | None:
        """Compiles and renders the complete batch summary PDF report."""
        logger.info(f"[BatchReporter] Generating Batch PDF Report for {self.batch_name}...")

        if not self.status_file.exists():
            logger.error(f"[BatchReporter] Cannot generate report: {self.status_file} not found.")
            return None

        try:
            with open(self.status_file, "r") as f:
                batch_status = json.load(f)

            # 1. Title & Parameters Setup
            self._add_title_and_parameters()

            # 2. Aggregated Data Metrics Table Preview
            self._add_aggregate_metrics_section()

            # 3. Aggregated Visualizations
            self._add_aggregate_visualizations_section()

            # 4. Individual Simulation Breakdowns
            self._add_simulation_entries(batch_status)

            # Output File Target
            out_filename = filename or f"BatchReport_{self.batch_name}.pdf"
            output_path = self.agg_reports_dir / out_filename
            self.pdf.output(str(output_path))

            logger.info(f"[BatchReporter] Successfully saved Batch PDF Report to: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"[BatchReporter] Failed to compile Batch PDF Report: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return None