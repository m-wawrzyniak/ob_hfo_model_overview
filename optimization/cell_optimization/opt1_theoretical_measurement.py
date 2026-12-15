import math
from typing import Any, Dict
from pathlib import Path

from opt0_setup_helpers import setup_neuron_environment
import optimization_config as opt_config

from src.model.mod00_cells.MC_branched import Mitral
from src.model.mod00_cells.GC import Granule


def measure_theoretical_properties(cell) -> Dict[str, Any]:
    """Analytically calculates passive cable properties (tau_m, C_total, and somatic R_in)

    for an instantiated Mitral or Granule cell without running an ODE simulation.

    Args:
        cell: An instantiated cell object (Mitral or Granule)

    Returns:
        Dict containing:
            - tau_m_ms: Passive membrane time constant (ms)
            - total_capacity_pF: Total cell membrane capacitance (pF)
            - input_resistance_mohm: Somatic passive input resistance (MOhm)
            - total_area_um2: Total anatomical surface area (um^2)
    """
    rm = float(cell.RM)  # ohm * cm^2
    ra = float(cell.Ra)  # ohm * cm
    cm = float(cell.cm)  # uF / cm^2

    # =========================================================================
    # 1. MEMBRANE TIME CONSTANT (tau_m = RM * cm)
    # =========================================================================
    # RM (ohm * cm^2) * cm (1e-6 F / cm^2) = 1e-6 s = 1e-3 ms
    tau_m_ms = rm * cm * 1e-3

    # =========================================================================
    # 2. TOTAL SURFACE AREA & CAPACITANCE
    # =========================================================================
    # NEURON sections use cylinder surface area A = pi * diam * L
    total_area_um2 = sum(math.pi * float(sec.diam) * float(sec.L) for sec in cell.all)
    # Area_cm^2 = Area_um^2 * 1e-8. Capacitance_pF = (cm * 1e-6 * Area_cm^2) * 1e12 = cm * Area_um2 * 1e-2
    total_capacity_pF = cm * total_area_um2 * 1e-2

    # =========================================================================
    # 3. HELPER FUNCTIONS FOR CABLE ADMITTANCE
    # =========================================================================
    def get_cable_props(diam: float, length: float, spec_ra: float = ra):
        """Returns space constant (um), electrotonic length X, and characteristic R_inf (MOhm)."""
        lam = 50.0 * math.sqrt((diam * rm) / spec_ra)
        x = length / lam
        # R_inf = (2 / pi) * sqrt(Ra * RM) / (diam^(3/2)) in MOhms
        r_inf = (2.0 / (math.pi * (diam**1.5))) * math.sqrt(spec_ra * rm)
        return lam, x, r_inf

    def transfer_admittance(y_load_uS: float, r_inf: float, x: float) -> float:
        """Propagates terminal load admittance Y_L through a cable segment of length X.

        Y_in = (1 / R_inf) * (Y_L * R_inf + tanh(X)) / (1 + Y_L * R_inf * tanh(X))
        """
        tanh_x = math.tanh(x)
        numerator = y_load_uS * r_inf + tanh_x
        denominator = 1.0 + (y_load_uS * r_inf * tanh_x)
        return (1.0 / r_inf) * (numerator / denominator)

    # Somatic leak membrane conductance in uS:
    # G = (Area_um2 * 1e-8 cm^2 / RM) * 1e6 uS = Area_um2 * 1e-2 / RM
    soma_area_um2 = math.pi * float(cell.soma.diam) * float(cell.soma.L)
    g_soma_uS = (soma_area_um2 * 1e-2) / rm

    # =========================================================================
    # 4. ADMITTANCE ROUTING BY CELL ARCHITECTURE
    # =========================================================================
    cell_name = getattr(cell, "cell_name", cell.__class__.__name__)

    if "Mitral" in cell_name:
        # A. Lateral Dendrites (identical branches with sealed distal tips)
        dend_sec = cell.dends[0] if hasattr(cell, "dends") else cell.dend
        _, x_lat, r_inf_lat = get_cable_props(float(dend_sec.diam), float(dend_sec.L))
        y_single_lat = math.tanh(x_lat) / r_inf_lat
        num_lats = getattr(cell, "num_lateral_dends", len(getattr(cell, "dends", [1])))
        y_total_lat = num_lats * y_single_lat

        # B. Primary Trunk + Glomerular Tuft
        _, x_tuft, r_inf_tuft = get_cable_props(float(cell.tuft.diam), float(cell.tuft.L))
        y_tuft = math.tanh(x_tuft) / r_inf_tuft

        _, x_prim, r_inf_prim = get_cable_props(float(cell.prim.diam), float(cell.prim.L))
        y_prim = transfer_admittance(y_tuft, r_inf_prim, x_prim)

        # Somatic sum
        g_total_uS = g_soma_uS + y_total_lat + y_prim

    elif "Granule" in cell_name:
        # A. Basal Dendrite (sealed distal tip)
        _, x_basal, r_inf_basal = get_cable_props(float(cell.basal_dend.diam), float(cell.basal_dend.L))
        y_basal = math.tanh(x_basal) / r_inf_basal

        # B. Gemmules Admittance
        # Each gemmule: sealed body attached to thin neck shaft (Ra = shaft_Ra)
        num_gemm = len(getattr(cell, "gemmshafts", []))
        y_all_gemmules = 0.0

        if num_gemm > 0:
            sample_shaft = cell.gemmshafts[0]
            sample_body = cell.gemmbodies[0]
            shaft_ra = float(getattr(cell, "shaft_Ra", getattr(sample_shaft, "Ra", 800.0)))

            # Gemmule Body (sealed end)
            _, x_gbody, r_inf_gbody = get_cable_props(float(sample_body.diam), float(sample_body.L), spec_ra=ra)
            y_gbody = math.tanh(x_gbody) / r_inf_gbody

            # Gemmule Neck/Shaft loaded by Body
            _, x_gshaft, r_inf_gshaft = get_cable_props(float(sample_shaft.diam), float(sample_shaft.L), spec_ra=shaft_ra)
            y_single_gemm = transfer_admittance(y_gbody, r_inf_gshaft, x_gshaft)
            y_all_gemmules = num_gemm * y_single_gemm

        # C. Apical Dendrite
        # Model gemmules as distributed/terminal loads on the apical cylinder
        _, x_dend, r_inf_dend = get_cable_props(float(cell.dend.diam), float(cell.dend.L), spec_ra=ra)
        # Load at distal end + gemmule shunt admittance
        y_dend_load = y_all_gemmules
        y_apical = transfer_admittance(y_dend_load, r_inf_dend, x_dend)

        # Somatic sum
        g_total_uS = g_soma_uS + y_basal + y_apical

    else:
        raise ValueError(f"Unsupported cell instance type: '{cell_name}'. Expected 'Mitral' or 'Granule'.")

    # R_in = 1 / G_in (uS^-1 -> MOhm)
    input_resistance_mohm = 1.0 / g_total_uS

    return {
        "tau_m_ms": tau_m_ms,
        "total_capacity_pF": total_capacity_pF,
        "input_resistance_mohm": input_resistance_mohm,
        "total_area_um2": total_area_um2,
    }


if __name__ == "__main__":
    setup_neuron_environment(
        neuron_files_dir=Path(opt_config.NRN_ENVI_PATH),
        envi_name=opt_config.NRN_ENVI_NAME
    )

    # 1. Evaluate Mitral Cell Instance
    mc = Mitral(gid=0)
    mc_props = measure_theoretical_properties(mc)
    print("=== MITRAL CELL ===")
    print(f"tau_m: {mc_props['tau_m_ms']:.2f} ms")
    print(f"C_total: {mc_props['total_capacity_pF']:.2f} pF")
    print(f"R_in: {mc_props['input_resistance_mohm']:.2f} MΩ")

    # 2. Evaluate Granule Cell Instance (Empty vs With Gemmules)
    gc = Granule(gid=1)
    gc_props_baseline = measure_theoretical_properties(gc)
    print("\n=== GRANULE CELL (0 Gemmules) ===")
    print(f"tau_m: {gc_props_baseline['tau_m_ms']:.2f} ms")
    print(f"C_total: {gc_props_baseline['total_capacity_pF']:.2f} pF")
    print(f"R_in: {gc_props_baseline['input_resistance_mohm']:.2f} MΩ")

    # Add 20 dynamic gemmules
    for _ in range(20):
        gc.add_gemmule(location=0.5)

    gc_props_gemm = measure_theoretical_properties(gc)
    print("\n=== GRANULE CELL (20 Gemmules) ===")
    print(f"tau_m: {gc_props_gemm['tau_m_ms']:.2f} ms")
    print(f"C_total: {gc_props_gemm['total_capacity_pF']:.2f} pF")
    print(f"R_in: {gc_props_gemm['input_resistance_mohm']:.2f} MΩ")