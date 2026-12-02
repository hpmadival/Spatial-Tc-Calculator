"""
Empirical time of concentration formulas, used only as a cross-check of the map.

Each formula returns Tc in HOURS and carries a plain-English note and a validity
check, so the app can warn when a formula is used outside the kind of catchment
it was developed for. Only formulas that need nothing beyond the DEM are kept
(no curve number, runoff coefficient or retardance factor), so the comparison
adds no new assumptions.

Inputs (from the longest flow path of the catchment or subbasin):
    length_m    longest flow path length (m)
    drop_m      elevation drop along that path (m)
    slope       drop / length (m/m)
    area_km2    area (km2)
    mean_elev, outlet_elev   mean catchment elevation and outlet elevation (m)
"""

import math

MIN_SLOPE = 0.0005  # same numerical floor as the map


def _s(x):
    return max(x, MIN_SLOPE)


def kirpich(p):
    # Kirpich (1940), SI form: Tc (min) = 0.0195 L^0.77 S^-0.385, L in m
    return 0.0195 * p["length_m"] ** 0.77 * _s(p["slope"]) ** -0.385 / 60.0


def irc_cwc(p):
    # IRC SP-13 (2004): Tc (h) = (0.87 L^3 / H)^0.385, L in km, H in m
    Lkm, H = p["length_m"] / 1000.0, max(p["drop_m"], 0.1)
    return (0.87 * Lkm ** 3 / H) ** 0.385


def bransby_williams(p):
    # Tc (min) = 58 L / (A^0.1 S^0.2), L in km, A in km2, S in m/km
    # (written here with S in m/m: 58 x 1000^-0.2 = 14.6)
    Lkm, A, S = p["length_m"] / 1000.0, max(p["area_km2"], 1e-6), _s(p["slope"])
    return 14.6 * Lkm * A ** -0.1 * S ** -0.2 / 60.0


def giandotti(p):
    # Giandotti (1934): Tc (h) = (4 sqrt(A) + 1.5 L) / (0.8 sqrt(Hm)), A km2, L km, Hm m
    Lkm, A = p["length_m"] / 1000.0, p["area_km2"]
    Hm = max(p["mean_elev"] - p["outlet_elev"], 1.0)
    return (4.0 * math.sqrt(A) + 1.5 * Lkm) / (0.8 * math.sqrt(Hm))


def velocity_map(p):
    return p["tc_velocity_h"]


# name, function, short note, validity check (returns a warning string or "")
METHODS = [
    ("Velocity method (this map)", velocity_map,
     "NRCS velocity method (NEH 630 Ch. 15) applied to every DEM cell: sheet, shallow concentrated and channel "
     "flow. Tc is the largest travel time, along the slowest path.",
     lambda p: ""),
    ("Kirpich (1940)", kirpich,
     "Fitted on small, steep farm catchments in Tennessee. Uses only path length and average slope.",
     lambda p: "Developed for very small catchments (under about 0.5 km2) with slopes of 3 to 10 percent."
     if (p["area_km2"] > 0.5 or not 0.03 <= p["slope"] <= 0.10) else ""),
    ("IRC SP-13 (India)", irc_cwc,
     "Form used in Indian practice for small bridges and culverts: Tc = (0.87 L cubed / H) to the power 0.385. "
     "It is Kirpich written in km and m.",
     lambda p: "Used with the Rational Method for small catchments; for catchments above about 25 km2 Indian "
     "practice uses a synthetic unit hydrograph instead." if p["area_km2"] > 25 else ""),
    ("Bransby Williams", bransby_williams,
     "Uses path length, area and slope. Common in Australian rural practice.",
     lambda p: "No tested range is published with the formula; treat it as a rough comparison only."),
    ("Giandotti (1934)", giandotti,
     "Uses area, path length and mean height above the outlet. Developed on Italian rivers.",
     lambda p: "Developed for large catchments of about 170 to 70,000 km2."
     if not 170 <= p["area_km2"] <= 70000 else ""),
]


def all_methods(p):
    """List of dicts: method, tc_h, note, warning."""
    out = []
    for name, f, note, check in METHODS:
        try:
            v = float(f(p))
        except (ValueError, ZeroDivisionError, OverflowError):
            v = float("nan")
        out.append(dict(method=name, tc_h=v, note=note, warning=check(p)))
    return out
