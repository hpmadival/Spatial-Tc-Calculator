"""
Land cover for the velocity method.

Sources
-------
* Overland (shallow concentrated) flow speed V = k * sqrt(S):
  USDA-NRCS (2010) National Engineering Handbook Part 630, Chapter 15, Table 15-3.
  k is given there in ft/s; here converted to m/s (x 0.3048).
* Sheet flow (first 100 ft of a flow path), Manning's kinematic solution:
  Tt = 0.007 (n L)^0.8 / (P2^0.5 S^0.4)   (NEH 630 Ch. 15 eq. 15-8; TR-55, 1986)
  n values for sheet flow from TR-55 (1986) Table 3-1.
* Land cover map: ESA WorldCover 10 m 2021 v200 (Zanaga et al., 2022), free on AWS.

Matching land cover classes to the NRCS flow types is a judgement (the NRCS table
is written for US land uses). For WorldCover a suggested match is offered; for the
user's own map every class must be matched by the user. The table is always shown
and editable, and is written to the results.
"""

import math

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject

FT = 0.3048

# NEH 630 Ch. 15 Table 15-3 (k in ft/s) and TR-55 Table 3-1 sheet-flow n
NRCS_TYPES = {
    "Forest with heavy ground litter and hay meadows": dict(k=2.516 * FT, n_sheet=0.80),
    "Minimum tillage, contour or strip cropped, and woodlands": dict(k=5.032 * FT, n_sheet=0.40),
    "Short-grass pasture": dict(k=6.962 * FT, n_sheet=0.15),
    "Cultivated straight row crops": dict(k=8.762 * FT, n_sheet=0.06),
    "Nearly bare and untilled; alluvial fans": dict(k=9.965 * FT, n_sheet=0.05),
    "Grassed waterways": dict(k=16.135 * FT, n_sheet=0.24),
    "Pavement and small upland gullies": dict(k=20.328 * FT, n_sheet=0.011),
    "Water (treated as channel flow)": dict(k=float("nan"), n_sheet=float("nan")),
}

NOT_SET = "Not set yet (choose one)"
ORDER = [t for t in NRCS_TYPES if not t.startswith("Water")]  # slowest to fastest


def shift_type(t, step):
    """The NRCS type 'step' places faster (+) or slower (-) in Table 15-3 (for the
    sensitivity check). Water stays water."""
    if t not in ORDER:
        return t
    return ORDER[min(max(ORDER.index(t) + step, 0), len(ORDER) - 1)]


# ESA WorldCover classes: code -> (name, official colour, suggested NRCS type)
WORLDCOVER = {
    10: ("Tree cover", "#006400", "Forest with heavy ground litter and hay meadows"),
    20: ("Shrubland", "#ffbb22", "Minimum tillage, contour or strip cropped, and woodlands"),
    30: ("Grassland", "#ffff4c", "Short-grass pasture"),
    40: ("Cropland", "#f096ff", "Cultivated straight row crops"),
    50: ("Built-up", "#fa0000", "Pavement and small upland gullies"),
    60: ("Bare or sparse vegetation", "#b4b4b4", "Nearly bare and untilled; alluvial fans"),
    70: ("Snow and ice", "#f0f0f0", "Nearly bare and untilled; alluvial fans"),
    80: ("Permanent water bodies", "#0064c8", "Water (treated as channel flow)"),
    90: ("Herbaceous wetland", "#0096a0", "Forest with heavy ground litter and hay meadows"),
    95: ("Mangroves", "#00cf75", "Forest with heavy ground litter and hay meadows"),
    100: ("Moss and lichen", "#fae6a0", "Short-grass pasture"),
}

WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{t}_Map.tif")
GDAL_ENV = dict(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1")


def worldcover_tiles(w, s, e, n):
    """3 x 3 degree tiles, named by their lower-left corner (e.g. N12E075)."""
    out = []
    for la in range(int(math.floor(s / 3) * 3), int(math.floor((n - 1e-9) / 3) * 3) + 1, 3):
        for lo in range(int(math.floor(w / 3) * 3), int(math.floor((e - 1e-9) / 3) * 3) + 1, 3):
            out.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return out


def fetch_worldcover(bounds_ll, res_m):
    """Read ESA WorldCover for a lat/lon box at roughly res_m cell size."""
    lat0 = 0.5 * (bounds_ll[1] + bounds_ll[3])
    dlat = max(res_m, 10.0) / 111320.0
    dlon = dlat / max(math.cos(math.radians(lat0)), 0.2)
    with rasterio.Env(**GDAL_ENV):
        srcs = []
        for t in worldcover_tiles(*bounds_ll):
            try:
                srcs.append(rasterio.open("/vsicurl/" + WC_URL.format(t=t)))
            except Exception:
                pass
        if not srcs:
            raise RuntimeError("ESA WorldCover could not be read for this area (server not reachable?).")
        arr, tr = merge(srcs, bounds=bounds_ll, res=(dlon, dlat), nodata=0)
        crs = srcs[0].crs
        for s in srcs:
            s.close()
    return arr[0], tr, crs


def to_grid(arr, tr, crs, dst_shape, dst_tr, dst_crs, nodata=0):
    """Put a class map onto the DEM grid (most common class in each cell)."""
    out = np.zeros(dst_shape, dtype=np.int32)
    reproject(arr.astype(np.int32), out, src_transform=tr, src_crs=crs, src_nodata=nodata,
              dst_transform=dst_tr, dst_crs=dst_crs, dst_nodata=0, resampling=Resampling.mode)
    return out


def default_table(codes, names=None):
    """Editable table: land cover code -> NRCS flow type -> k and sheet n."""
    rows = []
    for c in codes:
        if c in WORLDCOVER and names is None:
            nm, col, t = WORLDCOVER[c]
        else:
            nm = (names or {}).get(c, f"Class {c}")
            t = NOT_SET
        rows.append({"Code": int(c), "Land cover": nm, "NRCS flow type": t})
    return pd.DataFrame(rows)


def cell_parameters(lc, table, fallback_type):
    """Per-cell k (m/s), sheet-flow n and a water mask from a class grid and table."""
    k = np.full(lc.shape, NRCS_TYPES[fallback_type]["k"], dtype=float)
    n = np.full(lc.shape, NRCS_TYPES[fallback_type]["n_sheet"], dtype=float)
    water = np.zeros(lc.shape, dtype=bool)
    for _, r in table.iterrows():
        t = r["NRCS flow type"]
        if t not in NRCS_TYPES:
            continue
        m = lc == int(r["Code"])
        if t.startswith("Water"):
            water |= m
        else:
            k[m] = NRCS_TYPES[t]["k"]
            n[m] = NRCS_TYPES[t]["n_sheet"]
    return k, n, water


def shares(lc, inside, table):
    """Share of the catchment in each land cover class."""
    vals, cnt = np.unique(lc[inside], return_counts=True)
    tot = cnt.sum()
    names = dict(zip(table["Code"], table["Land cover"]))
    types = dict(zip(table["Code"], table["NRCS flow type"]))
    rows = []
    for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1]):
        t = types.get(int(v), "")
        rows.append({"Code": int(v), "Land cover": names.get(int(v), "No data" if v == 0 else f"Class {v}"),
                     "Share of catchment (percent)": round(100 * c / tot, 2),
                     "NRCS flow type": t,
                     "k (m/s)": round(NRCS_TYPES[t]["k"], 3) if t in NRCS_TYPES and not t.startswith("Water") else None})
    return pd.DataFrame(rows)
