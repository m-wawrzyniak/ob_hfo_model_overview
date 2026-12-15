from typing import Dict
from neuron import h

def balance_and_initialize(cell_vrest_map: Dict[object, float]) -> None:
    """
    Analytically balances e_pas for multiple cells at distinct target resting
    potentials and initializes NEURON without cross-cell voltage overwrites.
    """
    h.t = 0.0

    # 1. Assign target V_rest locally to every segment of each cell
    for cell, v_rest in cell_vrest_map.items():
        for sec in cell.all:
            for seg in sec:
                seg.v = v_rest

    # 2. Compute channel gating states at local seg.v and evaluate ionic currents
    h.finitialize()
    h.fcurrent()

    # 3. Shift e_pas per segment to cancel active transmembrane currents
    for cell, v_rest in cell_vrest_map.items():
        for sec in cell.all:
            for seg in sec:
                e_pas_new = v_rest
                if h.ismembrane("na_ion", sec=sec):
                    e_pas_new += seg.ina / seg.g_pas
                if h.ismembrane("k_ion", sec=sec):
                    e_pas_new += seg.ik / seg.g_pas
                if h.ismembrane("ca_ion", sec=sec):
                    e_pas_new += seg.ica / seg.g_pas
                if h.ismembrane("hd", sec=sec):  # Include if GC uses Ih
                    e_pas_new += seg.i_hd / seg.g_pas
                seg.e_pas = e_pas_new

    # 4. Re-initialize to lock in the zero-net-current steady state
    h.finitialize()
    h.fcurrent()