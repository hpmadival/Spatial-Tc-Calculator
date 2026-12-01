"""
Empirical time of concentration formulas (all converted to SI units).

Each formula returns Tc in HOURS. Each entry also carries a plain-English note and
a simple validity check, so the app can warn when a formula is being used outside
the kind of catchment it was developed for.

Inputs (from the longest flow path of the catchment or subbasin):
    L    longest flow path length (m)
    H    elevation drop along that path (m)
    S    average slope of that path = H / L (m/m)
    A    area (km2)
    Hm   mean catchment elevation minus outlet elevation (m)
    Y    mean land slope of the catchment (m/m)
"""

import math

import numpy as np

MIN_SLOPE = 0.0005  # small floor so flat paths do not give infinite Tc


def _s(x):
    return max(x, MIN_SLOPE)


def kirpich(p, opt):
    L, S = p["length_m"], _s(p["slope"])
    return 0.0195 * L ** 0.77 * S ** -0.385 / 60.0


def irc_cwc(p, opt):
    Lkm, H = p["length_m"] / 1000.0, max(p["drop_m"], 0.1)
    return (0.87 * Lkm ** 3 / H) ** 0.385


def kerby_kirpich(p, opt):
    N = opt["kerby_n"]
    lov, hov = p["overland_len_m"], p["overland_drop_m"]
    lch, hch = p["channel_len_m"], p["channel_drop_m"]
    t = 0.0
    if lov > 0:
        t += 1.44 * (lov * N) ** 0.467 * _s(hov / lov) ** -0.235
    if lch > 0:
        t += 0.0195 * lch ** 0.77 * _s(hch / lch) ** -0.385
    return t / 60.0


def bransby_williams(p, opt):
    Lkm, A, S = p["length_m"] / 1000.0, max(p["area_km2"], 1e-6), _s(p["slope"])
    return 14.6 * Lkm * A ** -0.1 * S ** -0.2 / 60.0


def giandotti(p, opt):
    Lkm, A = p["length_m"] / 1000.0, p["area_km2"]
    Hm = max(p["mean_elev"] - p["outlet_elev"], 1.0)
    return (4.0 * math.sqrt(A) + 1.5 * Lkm) / (0.8 * math.sqrt(Hm))


def scs_lag(p, opt):
    CN = opt["cn"]
    Lft = p["length_m"] * 3.28084
    Ypct = max(p["mean_slope"] * 100.0, 0.1)
    lag = Lft ** 0.8 * (1000.0 / CN - 9.0) ** 0.7 / (1900.0 * Ypct ** 0.5)
    return lag / 0.6


def faa(p, opt):
    C = opt["runoff_c"]
    L = p["length_m"]
    Spct = _s(p["slope"]) * 100.0
    return 3.26 * (1.1 - C) * L ** 0.5 / Spct ** (1.0 / 3.0) / 60.0


def velocity_map(p, opt):
    return p["tc_velocity_h"]


# name, function, short note, validity check (returns a warning string or "")
METHODS = [
    ("Velocity method (this map)", velocity_map,
     "Adds up cell-by-cell travel times on the DEM (NRCS overland velocity + Manning channel velocity). Uses the slowest path, not only the longest.",
     lambda p: ""),
    ("Kirpich (1940)", kirpich,
     "Classic formula from small, steep farm catchments in Tennessee. Uses path length and average slope.",
     lambda p: "Developed for very small catchments (under about 0.5 km2) with slopes of 3 to 10 percent."
     if (p["area_km2"] > 0.5 or not 0.03 <= p["slope"] <= 0.10) else ""),
    ("IRC SP-13 / CWC (India)", irc_cwc,
     "Form used in Indian practice (IRC SP-13) for small bridges and culverts: Tc = (0.87 L cubed / H) to the power 0.385. It is Kirpich written in km and m.",
     lambda p: "Meant for small catchments draining to culverts and small bridges."
     if p["area_km2"] > 25 else ""),
    ("Kerby-Kirpich", kerby_kirpich,
     "Two parts: Kerby for the first stretch of overland flow (up to 365 m), then Kirpich for the channel. Used by Texas DOT.",
     lambda p: "Tested on catchments of about 0.65 to 390 km2."
     if not 0.65 <= p["area_km2"] <= 390 else ""),
    ("Bransby Williams", bransby_williams,
     "Uses length, area and slope. Common in Australian and Indian rural catchment practice.",
     lambda p: ""),
    ("Giandotti (1934)", giandotti,
     "Uses area, length and mean height above the outlet. Developed on Italian rivers, suits medium to large catchments.",
     lambda p: "Developed for large catchments of about 170 to 70,000 km2."
     if not 170 <= p["area_km2"] <= 70000 else ""),
    ("SCS / NRCS lag", scs_lag,
     "NRCS lag equation using length, curve number and mean land slope; Tc = lag / 0.6.",
     lambda p: "Originally developed for agricultural catchments under about 8 km2."
     if p["area_km2"] > 8 else ""),
    ("FAA (1970)", faa,
     "Federal Aviation Administration formula for overland flow on airfields and small urban areas; uses the runoff coefficient C.",
     lambda p: "Meant for overland flow on small urban areas, not whole river catchments."
     if p["area_km2"] > 1 else ""),
]


def all_methods(p, opt):
    """Return list of dicts: method, tc hours, note, warning."""
    out = []
    for name, f, note, check in METHODS:
        try:
            v = float(f(p, opt))
        except (ValueError, ZeroDivisionError, OverflowError):
            v = float("nan")
        out.append(dict(method=name, tc_h=v, note=note, warning=check(p)))
    return out


def clark_r(tc_h, ratio):
    """Clark storage coefficient R (hours) from a chosen ratio r = R / (Tc + R).
    r = 0.5 gives R = Tc. This is only a starting value; calibrate R against
    observed flood hydrographs when you have them."""
    ratio = min(max(ratio, 0.05), 0.95)
    return tc_h * ratio / (1.0 - ratio)


# ---------------------------------------------------------------------------
# Rainfall intensity (IDF) and the Rational Method
# ---------------------------------------------------------------------------
def idf_formula(T_years, t_h, K, a, b, n):
    """Intensity (mm/h) from the general IDF form i = K T^a / (t + b)^n, t in hours."""
    return K * T_years ** a / (t_h + b) ** n


def idf_table(table, T_years, t_h):
    """Intensity (mm/h) from a table: first column duration (h), other columns are
    return periods (years) holding intensity (mm/h). Log-log interpolation in
    duration; durations outside the table are held at the end value.
    Returns (intensity, note)."""
    dur = table.iloc[:, 0].astype(float).values
    col = None
    for c in table.columns[1:]:
        try:
            if abs(float(str(c).split()[0]) - T_years) < 1e-9:
                col = c
        except ValueError:
            pass
    if col is None:
        return float("nan"), f"No column for {T_years}-year return period in the table."
    i = table[col].astype(float).values
    order = np.argsort(dur)
    dur, i = dur[order], i[order]
    note = ""
    if t_h < dur[0] or t_h > dur[-1]:
        note = "Duration is outside the table, so the nearest table value was used."
    v = np.exp(np.interp(math.log(t_h), np.log(dur), np.log(i)))
    return float(v), note


def rational_q(C, i_mm_h, area_km2):
    """Peak flow (m3/s) = 0.278 C i A, with i in mm/h and A in km2."""
    return 0.278 * C * i_mm_h * area_km2
