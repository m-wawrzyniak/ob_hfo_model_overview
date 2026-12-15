import efel
from neuron import h
import numpy as np


def _balance_leak_currents(cell, v_rest: float):
    """Analytically adjusts e_pas so the net active transmembrane current is zero at v_rest."""
    h.finitialize(v_rest)
    for sec in cell.all:
        for seg in sec:
            e_pas_new = v_rest
            if h.ismembrane("na_ion", sec=sec):
                e_pas_new += seg.ina / seg.g_pas
            if h.ismembrane("k_ion", sec=sec):
                e_pas_new += seg.ik / seg.g_pas
            if h.ismembrane("ca_ion", sec=sec):
                e_pas_new += seg.ica / seg.g_pas
            seg.e_pas = e_pas_new
    h.finitialize(v_rest)

def _run_clamp(cell, amp_nA: float, delay_ms: float, dur_ms: float, v_rest: float,post_stim_ms: float):
    """Executes a single current-clamp protocol and returns (time, voltage)."""
    t_vec = h.Vector().record(h._ref_t)
    v_vec = h.Vector().record(cell.soma(0.5)._ref_v)

    iclamp = h.IClamp(cell.soma(0.5))
    iclamp.delay = delay_ms
    iclamp.dur = dur_ms
    iclamp.amp = amp_nA

    h.t = 0.0
    _balance_leak_currents(cell, v_rest)
    h.continuerun(delay_ms + dur_ms + post_stim_ms)

    return np.array(t_vec), np.array(v_vec)

def _get_efel_feature(trace, feature_name):
    """Safely extracts a single eFEL feature, returning np.nan on failure."""
    vals = efel.get_feature_values([trace], [feature_name])[0].get(feature_name)
    return vals[0] if (vals is not None and len(vals) > 0) else np.nan

def _extract_ahp_duration_50(
    t: np.ndarray,
    v: np.ndarray,
    t_peak: float,
    v_thresh: float,
    v_base: float = -58.44,
) -> dict:
    """Calculates T_AHP 50% recovery for an isolated (stimulus-off) spike.

    AHP starts when the falling phase crosses v_thresh downwards, reaches the
    AHP trough, and recovers 50% back towards the resting baseline (v_base).
    """
    if np.isnan(t_peak) or np.isnan(v_thresh):
        return {
            "t_ahp_50_ms": np.nan,
            "t_start_ms": np.nan,
            "t_50_ms": np.nan,
            "v_ahp_trough": np.nan,
            "t_ahp_trough": np.nan,
            "v_target_50": np.nan,
        }

    dt = t[1] - t[0]
    peak_idx = int(np.argmin(np.abs(t - t_peak)))

    # 1. Locate AHP trough (search up to 250 ms post-spike)
    search_window = min(peak_idx + int(250.0 / dt), len(v))
    trough_offset = int(np.argmin(v[peak_idx:search_window]))
    ahp_min_idx = peak_idx + trough_offset
    ahp_min_v = float(v[ahp_min_idx])
    t_trough = float(t[ahp_min_idx])

    # 2. Find AHP start: repolarization crossing v_thresh downwards
    down_cross = np.where(v[peak_idx:ahp_min_idx] <= v_thresh)[0]
    if len(down_cross) == 0:
        # Fallback to AP peak if threshold crossing wasn't captured in window
        t_start = float(t[peak_idx])
    else:
        t_start = float(t[peak_idx + down_cross[0]])

    # 3. Target voltage: 50% recovery from trough back towards RESTING BASELINE
    # (Since current is shut off, the membrane settles at v_base, not v_thresh)
    v_target_50 = ahp_min_v + 0.50 * (v_base - ahp_min_v)

    # 4. Find 50% recovery crossing after the trough
    post_trough = v[ahp_min_idx:]
    up_cross = np.where(post_trough >= v_target_50)[0]
    if len(up_cross) == 0:
        return {
            "t_ahp_50_ms": np.nan,
            "t_start_ms": t_start,
            "t_50_ms": np.nan,
            "v_ahp_trough": ahp_min_v,
            "t_ahp_trough": t_trough,
            "v_target_50": v_target_50,
        }

    t_end = float(t[ahp_min_idx + up_cross[0]])
    t_ahp_50 = float(t_end - t_start)

    return {
        "t_ahp_50_ms": t_ahp_50,
        "t_start_ms": t_start,
        "t_50_ms": t_end,
        "v_target_50": v_target_50,
        "v_ahp_trough": ahp_min_v,
        "t_ahp_trough": t_trough,
    }
