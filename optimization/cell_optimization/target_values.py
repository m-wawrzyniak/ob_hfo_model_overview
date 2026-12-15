### Format: name : (mean, std, unit, feature_class)
### feature classes: 1 - priority, 2 - important, 3 - non-negligible, 0 - insignificant/not used

MC_target_val = {
    "c_m": (236.40, 94.60, 'pF', 0),
    "v_rest": (-58.44, 5.21, 'mV', 0),
    "r_in": (130.19, 78.79, 'MOhm', 1),
    "tau_m": (24.38, 10.85, 'ms', 1),
    "gain_fi": (0.196, 0.076, 'Hz/pA', 2),
    "v_thresh": (-42.2, 3.0, 'mV', 2),
    "v_ap": (17.76, 5.4, 'mV', 2),
    "i_rheobase": (111.4, 55.70, 'pA', 0),#2),
    "t_ahp": (58.2, 77.5, 'ms', 2),
    "del_rheobase": (510.0, 486.0, 'ms', 0),#3),
    "amp_ahp": (14.8, 3.2, 'mV', 3),
    "gain_ap_rise": (237.90, 48.4, 'mV/ms', 3),
    "gain_ap_fall": (-72.20, 20.4, 'mV/ms', 3),
}

GC_target_val = {
    "c_m": (46.1, 11.7, 'pF', 0),
    "v_rest": (-71.2, 8.5, 'mV', 0),
    "r_in": (603.2, 363.4, 'MOhm', 1),
    "tau_m": (44.5, 14.5, 'ms', 1),
    "gain_fi": (0.86, 0.33, "Hz/pA", 2),
    "v_thresh": (-28.9, 7.8, 'mV', 2),
    "v_ap": (-16.5, 20.5, 'mV', 2),
    "i_rheobase": (37.1, 21.2, "pA", 0),
    "del_theobase": (511.6, 529.6, "ms", 0),
    "gain_ap_rise": (167.8, 64.8, "mV/ms", 3),
    "gain_ap_fall": (-60.3, 13.9, "mV/ms", 3)
}