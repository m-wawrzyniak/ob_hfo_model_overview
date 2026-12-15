import matplotlib.axes as maxes

POP_COLOR_MAP: dict[str, str] = {
    "MC": "black",
    "TC": "darkorange",
    "PV": "green",
    "GC_I": "blue",
    "GC_II": "dodgerblue",
    "GC_III": "darkblue",
}

POP_TITLE_MAP: dict[str, str] = {
    "MC": "Mitral Cell",
    "TC": "Tufted Cell",
    "PV": "PV Interneuron",
    "GC_I": "Granule Cell I",
    "GC_II": "Granule Cell II",
    "GC_III": "Granule Cell III",
}

PSD_BAND_COLORS: dict[str, str] = {
    "Theta": "cyan",
    "Beta": "limegreen",
    "LowGamma": "yellow",
    "LG": "yellow",
    "HighGamma": "darkorange",
    "HG": "darkorange",
    "HFO": "crimson",
}


def get_canonical_bands(params) -> dict[str, tuple[tuple[float, float], str]]:
    """Returns canonical frequency bands and colors from simulation parameters."""
    return {
        "Theta": (getattr(params, "theta_band", (3.5, 8.5)), "cyan"),
        "Beta": (getattr(params, "beta_band", (12, 25)), "limegreen"),
        "LG": (getattr(params, "lowgamma_band", (25, 70)), "yellow"),
        "HG": (getattr(params, "highgamma_band", (70, 100)), "darkorange"),
        "HFO": (getattr(params, "hfo_band", (130, 180)), "crimson"),
    }


def draw_wavelet_band_brackets(
    ax: maxes.Axes,
    t_start: float,
    t_end: float,
    f_range: tuple[float, float],
    params,
) -> None:
    """Draws dual-edge frequency band brackets along the left and right axes."""
    bands = get_canonical_bands(params)
    x_span = t_end - t_start
    b_width = x_span * 0.02
    x_r_start, x_r_end = t_end - b_width, t_end
    x_l_start, x_l_end = t_start, t_start + b_width

    for name, ((low, high), color) in bands.items():
        if high <= f_range[0] or low >= f_range[1]:
            continue
        p_low, p_high = max(low, f_range[0]), min(high, f_range[1])
        mid = (p_low + p_high) / 2.0

        # Right bracket
        ax.plot([x_r_start, x_r_end], [p_high, p_high], color=color, lw=1.5, alpha=0.8)
        ax.plot([x_r_start, x_r_end], [p_low, p_low], color=color, lw=1.5, alpha=0.8)
        ax.plot([x_r_end, x_r_end], [p_low, p_high], color=color, lw=2.5, alpha=0.8)

        # Left bracket + label
        ax.plot([x_l_start, x_l_end], [p_high, p_high], color=color, lw=1.5, alpha=0.8)
        ax.plot([x_l_start, x_l_end], [p_low, p_low], color=color, lw=1.5, alpha=0.8)
        ax.plot([x_l_start, x_l_start], [p_low, p_high], color=color, lw=2.5, alpha=0.8)
        ax.text(
            x_l_end + (x_span * 0.01),
            mid,
            name,
            color=color,
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="center",
        )