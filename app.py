"""
Spatial Time of Concentration Calculator (step-by-step version)
===============================================================
Eight steps, done in order:
 1 Location  2 Terrain and streams  3 Flow speeds  4 Travel time and Tc
 5 Subbasins and HEC-HMS  6 Flood response  7 What if  8 Downloads

Run locally:   streamlit run app.py
"""

import io
import os
import zipfile
from datetime import datetime

import folium
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
import rasterio.transform
import rasterio.warp
import streamlit as st
from branca.colormap import StepColormap
from rasterio import features
from folium.plugins import Draw, Fullscreen, Geocoder, MousePosition
from shapely.geometry import shape
from streamlit_folium import st_folium

import importlib
import json

import geo_io
import tc_core
import tc_formulas

# If the server still holds an older copy of these files in memory (this happens after
# replacing files on Streamlit Cloud without rebooting), load the new copies.
NEEDED = {tc_core: ["terrain", "travel", "clark_uh", "scenario_k"],
          geo_io: ["terrain_layers", "isochrone_lines", "smooth_in_mask"],
          tc_formulas: ["idf_formula", "rational_q"]}
for _mod, _names in NEEDED.items():
    if not all(hasattr(_mod, n) for n in _names):
        importlib.reload(_mod)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DEM = os.path.join(APP_DIR, "sample_data", "sample_dem.tif")

# ---------------------------------------------------------------------------
# Colours and line styles (one place, used by web maps and PNG maps alike)
# ---------------------------------------------------------------------------
TT_ANCHORS = ["#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494", "#081d58"]
VEL_ANCHORS = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"]
DIV_ANCHORS = ["#2166ac", "#67a9cf", "#d1e5f0", "#efefef", "#fddbc7", "#ef8a62", "#b2182b"]
STREAM = "#0b62c4"
PATH = "#c2185b"
SUBLINE = "#2b2b2b"
ISOLINE = "#333333"
CHANGED = "#d6604d"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
SERIES_1_LIGHT = "#84b9f3"
TEXT = "#191919"
TEXT_2 = "#666666"

LBL = ("font:600 11px/1.1 sans-serif;color:#191919;white-space:nowrap;"
       "text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff,0 0 3px #fff;")
PILL = ("font:600 10.5px/16px sans-serif;color:#191919;background:rgba(255,255,255,0.92);border:1px solid #888;"
        "border-radius:8px;padding:0 5px;white-space:nowrap;display:inline-block;")
BADGE = ("font:700 11px/18px sans-serif;color:#191919;background:#fff;border:1.5px solid #2b2b2b;border-radius:10px;"
         "min-width:18px;text-align:center;padding:0 4px;display:inline-block;white-space:nowrap;")
SHORT = ["Location", "Terrain", "Flow speeds", "Travel time", "Subbasins", "Flood response", "What if?", "Downloads"]

STEPS = ["Location", "Terrain and streams", "Flow speeds", "Travel time and Tc",
         "Subbasins and HEC-HMS", "Flood response", "What if?", "Downloads"]

st.set_page_config(page_title="Spatial Tc Calculator", page_icon="⏱️", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 3.2rem; max-width: 1500px;}
    div[data-testid="stMetricValue"] {font-size: 1.45rem;}
    .step-lead {opacity: 0.8; font-size: 1.02rem; margin: -0.4rem 0 0.6rem 0;}
    .hint {opacity: 0.75; font-size: 0.92rem;}
    .maplabel {font: 600 11px/1.1 sans-serif; color: #191919; white-space: nowrap;
               text-shadow: 0 0 3px #fff, 0 0 3px #fff, 0 0 3px #fff;}
    .sublabel {font: 700 11px/18px sans-serif; color: #191919; background: #fff; border: 1.5px solid #2b2b2b;
               border-radius: 10px; min-width: 18px; text-align: center; padding: 0 4px; display: inline-block;}
    div.stButton > button {white-space: nowrap;}
    </style>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state
ss.setdefault("step", 1)
ss.setdefault("maxstep", 1)


# ---------------------------------------------------------------------------
# Small helpers: settings that persist while moving between steps
# ---------------------------------------------------------------------------
def P(name, default=None):
    return ss.setdefault("p_" + name, default)


def _keep(name, v):
    ss["p_" + name] = v
    return v


def _seed(name, default, options=None):
    """Give a widget its remembered value before it is drawn. (Setting the widget's
    own key is the reliable way to change what it shows, e.g. after a map click.)"""
    key = "w_" + name
    if key not in ss:
        ss[key] = P(name, default)
    if options is not None and ss[key] not in options:
        ss[key] = options[0]
    return key


def num(label, name, lo, hi, default, step, fmt=None, help=None, container=st):
    v = container.number_input(label, lo, hi, step=step, format=fmt, help=help, key=_seed(name, default))
    return _keep(name, v)


def sel(label, name, options, default, help=None, container=st, radio=False, horizontal=False):
    key = _seed(name, default, options)
    if radio:
        v = container.radio(label, options, help=help, key=key, horizontal=horizontal)
    else:
        v = container.selectbox(label, options, help=help, key=key)
    return _keep(name, v)


def sld(label, name, lo, hi, default, step, help=None, container=st):
    v = container.slider(label, lo, hi, step=step, help=help, key=_seed(name, default))
    return _keep(name, v)


def go_to(step):
    ss.step = step
    ss.maxstep = max(ss.maxstep, step)


def explain(text):
    with st.expander("Explain this step", expanded=False):
        st.markdown(text)


# defaults for everything (so later steps work even if a widget was never shown)
DEFAULTS = dict(
    mode="Place an outlet point", lat=14.2800, lon=74.7900, snap=300, dem_mode="Download Copernicus 30 m automatically",
    half_km=20, resolution="Automatic", subbasin_km2=0.0,
    land="Short grass pasture", channel_km2=0.5, channel_n=0.035, depth_a=0.2, depth_b=0.3, n_bands=10,
    cn=70, runoff_c=0.3, kerby_n=0.4, tc_pick="Velocity method (this map)", r_ratio=0.5,
    uh_d=1.0, idf_mode="IDF formula", idf_unit="cm/h", idf_K=6.0, idf_a=0.15, idf_b=0.5, idf_n=0.95,
    rat_C=0.3, rat_tc="Velocity method (this map)", design_T=25,
    sc_pct=30, sc_target="Paved area or small upland gullies", sc_pattern="Near streams first",
)
for k_, v_ in DEFAULTS.items():
    P(k_, v_)
if "pending_click" in ss:
    ss["p_lat"], ss["p_lon"] = ss.pop("pending_click")
    ss["w_lat"], ss["w_lon"] = ss["p_lat"], ss["p_lon"]
if "pending_mode" in ss:
    ss["p_mode"] = ss["w_mode"] = ss.pop("pending_mode")


# ---------------------------------------------------------------------------
# Header and step bar
# ---------------------------------------------------------------------------
def dark_mode():
    try:
        return (st.context.theme.type or "light") == "dark"
    except Exception:
        return False


missing = [f"{m.__name__}.{n}" for m, ns in NEEDED.items() for n in ns if not hasattr(m, n)]
if missing:
    st.error("This app folder mixes old and new files (missing: " + ", ".join(missing) + "). "
             "Replace **all** files from the new version (app.py, tc_core.py, geo_io.py, tc_formulas.py, "
             "help.md, requirements.txt, .streamlit/config.toml), then reboot the app "
             "(Streamlit Cloud: Manage app → ⋮ → Reboot app).")
    st.stop()

head_l, head_r = st.columns([3, 1])
head_l.markdown("## ⏱️ Spatial Time of Concentration Calculator")
THEMES = {"☀️ Light": "Light", "🌙 Dark": "Dark", "💻 System": "System"}
if "theme_choice" not in ss:
    ss.theme_choice = "🌙 Dark" if dark_mode() else "☀️ Light"
    ss.theme_applied = ss.theme_choice
choice = head_r.segmented_control("Theme", list(THEMES), key="theme_choice", width="stretch",
                                  label_visibility="collapsed",
                                  help="Light, dark, or follow your computer's setting (System).")
if choice and choice != ss.get("theme_applied"):
    ss.theme_applied = choice
    # Streamlit has no command to change the theme, so this presses its own theme
    # button (in the ⋮ menu) for the visitor, then closes the menu again.
    st.html(f"""<script>
    (async () => {{
      const wait = ms => new Promise(r => setTimeout(r, ms));
      const doc = document;
      const menuBtn = doc.querySelector('[data-testid="stMainMenu"] button') || doc.querySelector('[data-testid="stMainMenu"]');
      if (!menuBtn) return;
      const item = () => doc.querySelector('[data-testid="stMainMenuItem-theme-{THEMES[choice]}"]');
      const isOpen = () => !!doc.querySelector('[data-testid^="stMainMenuItem"]');
      if (!isOpen()) menuBtn.click();
      for (let i = 0; i < 40 && !item(); i++) await wait(25);
      if (item()) item().click();
      await wait(60);
      for (let i = 0; i < 5 && isOpen(); i++) {{
        const el = doc.querySelector('[data-testid^="stMainMenuItem"]') || doc.body;
        el.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Escape', code: 'Escape', keyCode: 27, bubbles: true}}));
        await wait(60);
        if (isOpen()) {{ menuBtn.click(); await wait(80); }}
      }}
    }})();
    </script>""", unsafe_allow_javascript=True)

cols = st.columns(len(STEPS))
for i, name in enumerate(SHORT, start=1):
    done = i < ss.step and i <= ss.maxstep
    label = f"{'✓' if done else i}  {name}"
    if cols[i - 1].button(label, key=f"nav{i}", disabled=i > ss.maxstep,
                          type="primary" if i == ss.step else "secondary", width="stretch"):
        ss.step = i
        st.rerun()
st.progress(ss.step / len(STEPS))


def nav_buttons(next_label=None, next_ok=True, on_next=None):
    st.divider()
    c1, _, c3 = st.columns([1, 3, 1.4])
    if ss.step > 1 and c1.button("← Back", width="stretch"):
        ss.step -= 1
        st.rerun()
    if next_label and c3.button(next_label, type="primary", disabled=not next_ok, width="stretch"):
        if on_next is None or on_next():
            go_to(ss.step + 1)
            st.rerun()


# ---------------------------------------------------------------------------
# Computations shared by several steps
# ---------------------------------------------------------------------------
def speed_params():
    return dict(overland_k=tc_core.LAND_COVER_K[P("land")], channel_km2=float(P("channel_km2")),
                channel_n=float(P("channel_n")), depth_a=float(P("depth_a")), depth_b=float(P("depth_b")),
                n_bands=int(P("n_bands")))


def get_R():
    """Travel-time results for the current settings (cached until a setting changes)."""
    key = tuple(sorted(speed_params().items()))
    if ss.get("R_key") != key or "R" not in ss:
        R = tc_core.travel(ss.T, **speed_params())
        shp = ss.T["shape"]
        th = R["travel_h"].reshape(shp)
        ins = ss.T["inside"].reshape(shp)
        tmax = R["basin"]["tc_velocity_h"]
        iso = geo_io.isochrone_lines(th, ins, ss.tr, ss.crs, R["band_w"], tmax, ss.T["dx"])
        tt_img, _ = geo_io.to_wgs84_image(geo_io.smooth_in_mask(th, ins), ss.tr, ss.crs)
        v_img, _ = geo_io.to_wgs84_image(R["vel"].reshape(shp), ss.tr, ss.crs)
        ss.R, ss.R_key = R, key
        ss.R_extra = dict(iso=iso, iso_labels=geo_io.label_points(iso, "Travel time (h)"), tt_img=tt_img, v_img=v_img)
        ss.pop("click_info", None)
    return ss.R


def form_opts():
    return dict(cn=float(P("cn")), runoff_c=float(P("runoff_c")), kerby_n=float(P("kerby_n")))


def methods_for(item):
    return tc_formulas.all_methods(item, form_opts())


METHOD_NAMES = [m[0] for m in tc_formulas.METHODS]


def pick_tc(methods, which):
    if which == "Average of all methods":
        return float(np.nanmean([m["tc_h"] for m in methods]))
    return next(m["tc_h"] for m in methods if m["method"] == which)


def basin_table(R):
    bm = methods_for(R["basin"])
    return pd.DataFrame({
        "Method": [m["method"] for m in bm],
        "Tc (hours)": [round(m["tc_h"], 2) for m in bm],
        "Tc (minutes)": [round(m["tc_h"] * 60, 0) for m in bm],
        "Range check": [m["warning"] if m["warning"] else "Within tested range" for m in bm],
        "About this method": [m["note"] for m in bm],
    })


def subbasin_table(R):
    rows = []
    for s in R["subbasins"]:
        ms = methods_for(s)
        row = {
            "Subbasin": s["id"], "Area (km2)": round(s["area_km2"], 2),
            "Longest flow path (km)": round(s["length_m"] / 1000, 2), "Elevation drop (m)": round(s["drop_m"], 1),
            "Path slope (m/m)": round(s["slope"], 4), "Mean land slope (percent)": round(s["mean_slope"] * 100, 1),
        }
        for m in ms:
            row[f"{m['method']} (h)"] = round(m["tc_h"], 2)
        row["Drains to"] = "Basin outlet" if s["drains_to"] == 0 else f"Subbasin {s['drains_to']}"
        rows.append(row)
    return pd.DataFrame(rows)


def hec_table(R):
    rows = []
    for s in R["subbasins"]:
        tc = pick_tc(methods_for(s), P("tc_pick"))
        rows.append({
            "Subbasin": s["id"], "Area (km2)": round(s["area_km2"], 3), "Tc (h)": round(tc, 3),
            "SCS unit hydrograph lag (min)": round(0.6 * tc * 60, 1),
            "Clark time of concentration (h)": round(tc, 3),
            "Clark storage coefficient R (h)": round(tc_formulas.clark_r(tc, float(P("r_ratio"))), 3),
            "Drains to": "Basin outlet" if s["drains_to"] == 0 else f"Subbasin {s['drains_to']}",
        })
    return pd.DataFrame(rows)


def time_area_table(R):
    ta = R["time_area"]
    tot = ss.T["area_km2"]
    df = pd.DataFrame({
        "Time (h)": np.round(ta["time_h"], 3),
        "Time (percent of Tc)": np.round(ta["time_h"] / max(R["basin"]["tc_velocity_h"], 1e-9) * 100, 1),
        "Cumulative area (km2)": np.round(ta["cum_km2"], 3),
        "Cumulative area (percent)": np.round(ta["cum_km2"] / tot * 100, 2),
    })
    df["Incremental area (km2)"] = np.round(np.diff(np.concatenate([[0], ta["cum_km2"]])), 3)
    return df


def clark_R_default(R):
    return tc_formulas.clark_r(R["basin"]["tc_velocity_h"], float(P("r_ratio")))


def trim(t, q, frac=0.01):
    keep = np.flatnonzero(q >= frac * q.max())
    j = min(q.size, keep[-1] + 2) if keep.size else q.size
    return t[:j], q[:j]


def get_uh(R, R_h=None):
    R_h = clark_R_default(R) if R_h is None else R_h
    return tc_core.clark_uh(R["travel_h"][ss.T["inside"]], ss.T["cell_km2"], R_h, float(P("uh_d")))


def intensity(T_years, t_h):
    """Rainfall intensity in mm/h from the chosen IDF input, plus a note."""
    if P("idf_mode") == "IDF table" and ss.get("idf_table") is not None:
        return tc_formulas.idf_table(ss.idf_table, T_years, t_h)
    i = tc_formulas.idf_formula(T_years, t_h, float(P("idf_K")), float(P("idf_a")), float(P("idf_b")), float(P("idf_n")))
    return (i * 10.0 if P("idf_unit") == "cm/h" else i), ""


RETURN_PERIODS = [2, 5, 10, 25, 50, 100]


def rational_table(R):
    tc = pick_tc(methods_for(R["basin"]), P("rat_tc"))
    rows = []
    for Ty in RETURN_PERIODS:
        i, note = intensity(Ty, tc)
        rows.append({"Return period (years)": Ty, "Storm duration = Tc (h)": round(tc, 3),
                     "Rainfall intensity (mm/h)": round(i, 2) if np.isfinite(i) else None,
                     "Peak flow (m3/s)": round(tc_formulas.rational_q(float(P("rat_C")), i, ss.T["area_km2"]), 2) if np.isfinite(i) else None,
                     "Note": note})
    return pd.DataFrame(rows)


def design_flood(R, uh):
    D = float(P("uh_d"))
    i, note = intensity(int(P("design_T")), D)
    pe_cm = float(P("rat_C")) * i * D / 10.0 if np.isfinite(i) else float("nan")
    return dict(time_h=uh["time_h"], q=uh["q"] * pe_cm, pe_cm=pe_cm, i=i, note=note)


def run_scenario(R):
    base = tc_core.LAND_COVER_K[P("land")]
    k, changed = tc_core.scenario_k(ss.T, R, base, tc_core.LAND_COVER_K[P("sc_target")], float(P("sc_pct")), P("sc_pattern"))
    p = speed_params()
    p["overland_k"] = k
    R2 = tc_core.travel(ss.T, **p)
    return R2, changed


# ---------------------------------------------------------------------------
# Map building blocks
# ---------------------------------------------------------------------------
BASES = ["Light map", "Dark map", "Street map", "Satellite"]


def base_choice(container=st):
    """Background map picker shown above every map (remembered between steps)."""
    if "p_base" not in ss:
        ss.p_base = "Dark map" if dark_mode() else "Light map"
    if "w_base" not in ss:
        ss.w_base = ss.p_base
    v = container.radio("Background map", BASES, horizontal=True, key="w_base", label_visibility="collapsed")
    ss.p_base = v
    return v


def add_base(m):
    base = ss.get("p_base", "Light map")
    if base == "Light map":
        folium.TileLayer("Esri.WorldGrayCanvas", name="Light map").add_to(m)
    elif base == "Dark map":
        folium.TileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ", name="Dark map", max_zoom=16).add_to(m)
    elif base == "Satellite":
        folium.TileLayer("Esri.WorldImagery", name="Satellite").add_to(m)
    else:
        folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)
    Fullscreen(position="topleft").add_to(m)
    MousePosition(position="bottomleft", separator=" N,  ", num_digits=4, prefix="",
                  lat_formatter="function(n){return L.Util.formatNum(n,4)}",
                  lng_formatter="function(n){return L.Util.formatNum(n,4) + ' E'}").add_to(m)


def base_map(hillshade=True):
    b = ss.img_bounds
    base_choice()
    m = folium.Map(location=[(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2], zoom_start=11,
                   control_scale=True, tiles=None, zoom_snap=0.25, zoom_delta=0.5)
    add_base(m)
    if hillshade:
        folium.raster_layers.ImageOverlay(ss.hs_rgba, bounds=b, name="Hillshade", zindex=1).add_to(m)
    m.fit_bounds(ss.basin_bounds, padding=(12, 12))
    return m


def cased(m, gdf, name, colour, weight_fn, dash=None, tooltip=None, show=True):
    """A line layer drawn twice: a white halo underneath and the colour on top,
    so it stays readable over any background."""
    fg = folium.FeatureGroup(name=name, show=show)
    g = gdf.to_crs(4326)
    folium.GeoJson(g, style_function=lambda f: dict(color="#ffffff", weight=weight_fn(f) + 2.5, opacity=0.9),
                   interactive=False).add_to(fg)
    folium.GeoJson(g, style_function=lambda f: dict(color=colour, weight=weight_fn(f), opacity=1, dashArray=dash),
                   tooltip=tooltip).add_to(fg)
    fg.add_to(m)


def add_streams(m, TL):
    if len(TL["streams"]):
        cased(m, TL["streams"], "Streams", STREAM, lambda f: 0.8 + 0.9 * f["properties"]["Stream order"],
              tooltip=folium.GeoJsonTooltip(["Stream order"]))


def add_subbasins(m, TL, extra=None, fill=False):
    subs = TL["subbasins"].to_crs(4326)
    fields, aliases = ["Subbasin", "Area (km2)"], ["Subbasin", "Area (km²)"]
    if extra is not None:
        subs = subs.merge(extra, on="Subbasin", how="left")
        fields += [c for c in extra.columns if c != "Subbasin"]
        aliases += [c for c in extra.columns if c != "Subbasin"]
    folium.GeoJson(subs, name="Subbasins",
                   style_function=lambda f: dict(color=SUBLINE, weight=2, fillOpacity=0.0),
                   highlight_function=lambda f: dict(weight=3.5, fillColor="#ffffff", fillOpacity=0.2),
                   tooltip=folium.GeoJsonTooltip(fields, aliases=aliases)).add_to(m)
    fg = folium.FeatureGroup(name="Subbasin numbers")
    for _, r in TL["subbasin_labels"].to_crs(4326).iterrows():
        folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
            html=f'<span style="{BADGE}">{int(r["Subbasin"])}</span>', icon_size=(24, 18), icon_anchor=(12, 9))).add_to(fg)
    fg.add_to(m)


def add_paths(m, TL, only_basin=False):
    fp = TL["flow_paths"]
    if only_basin:
        fp = fp[fp["Name"] == "Whole basin"]
    main = fp[fp["Name"] == "Whole basin"]
    others = fp[fp["Name"] != "Whole basin"]
    if len(others):
        cased(m, others, "Longest flow paths (subbasins)", PATH, lambda f: 1.6, dash="6,5",
              tooltip=folium.GeoJsonTooltip(["Name", "Length (km)"]), show=False)
    if len(main):
        cased(m, main, "Longest flow path (basin)", PATH, lambda f: 3.2,
              tooltip=folium.GeoJsonTooltip(["Name", "Length (km)"]))


def add_outlets(m, TL):
    fg = folium.FeatureGroup(name="Outlets")
    for _, r in TL["outlets"].to_crs(4326).iterrows():
        if r["Main"]:
            folium.CircleMarker([r.geometry.y, r.geometry.x], radius=8, color="#ffffff", weight=3, fill=True,
                                fill_color=TEXT, fill_opacity=1, tooltip="Basin outlet").add_to(fg)
            folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
                html=f'<span style="{LBL}">Outlet</span>', icon_size=(50, 14), icon_anchor=(-10, 7))).add_to(fg)
        else:
            folium.CircleMarker([r.geometry.y, r.geometry.x], radius=4, color="#ffffff", weight=2, fill=True,
                                fill_color=SUBLINE, fill_opacity=1, tooltip=r["Name"]).add_to(fg)
    fg.add_to(m)


def add_image(m, rgba, name, show=True):
    folium.raster_layers.ImageOverlay(rgba, bounds=ss.img_bounds, name=name, zindex=2, show=show).add_to(m)


def vel_edges(R):
    """Class breaks for flow speed: friendly round numbers chosen to fit the
    range of this catchment (1st to 99th percentile), so differences show up."""
    v = R["vel"][np.isfinite(R["vel"])]
    lo, hi = np.quantile(v, [0.01, 0.99])
    cands = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0]
    inner = [c for c in cands if lo < c < hi]
    while len(inner) > 8:
        inner = inner[::2]
    lo_r = float(f"{lo:.1g}") if lo > 0 else 0.0
    lo_r = min(lo_r, inner[0] * 0.9) if inner else lo_r
    hi_r = float(f"{hi:.2g}")
    hi_r = max(hi_r, inner[-1] * 1.1) if inner else max(hi_r, lo_r + 0.1)
    return [round(x, 3) for x in [lo_r] + inner + [hi_r]]


def tt_edges(R):
    bw = R["band_w"]
    tmax = R["basin"]["tc_velocity_h"]
    n = int(np.ceil(tmax / bw - 1e-9))
    return [round(i * bw, 6) for i in range(n + 1)]


def add_isolines(m, extra):
    if len(extra["iso"]):
        fg = folium.FeatureGroup(name="Isochrones")
        g = extra["iso"].to_crs(4326)
        folium.GeoJson(g, style_function=lambda f: dict(color="#ffffff", weight=3.2, opacity=0.85),
                       interactive=False).add_to(fg)
        folium.GeoJson(g, style_function=lambda f: dict(color=ISOLINE, weight=1.3, opacity=1),
                       tooltip=folium.GeoJsonTooltip(["Travel time (h)"], aliases=["Isochrone (hours)"])).add_to(fg)
        for _, r in extra["iso_labels"].to_crs(4326).iterrows():
            folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
                html=f'<span style="{PILL}">{fmt_h(r["Travel time (h)"])}</span>', icon_size=(50, 14),
                icon_anchor=(25, 7))).add_to(fg)
        fg.add_to(m)


def fmt_h(h):
    if h < 1:
        return f"{h * 60:.0f} min"
    return f"{h:g} h"


def show_map(m, key, height=600, click=False, extra_fg=None):
    folium.LayerControl(collapsed=True).add_to(m)
    return st_folium(m, height=height, use_container_width=True, key=key,
                     returned_objects=["last_clicked"] if click else [],
                     feature_group_to_add=extra_fg)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def style_fig(fig, title, xt, yt, height=360, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=44, b=40),
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(title=xt, zeroline=False),
        yaxis=dict(title=yt, zeroline=False),
        showlegend=legend, legend=dict(orientation="h", y=-0.22), hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# STEP 1: Location
# ---------------------------------------------------------------------------
def load_dem():
    notes = []
    mode = P("mode")
    if mode == "Try the sample DEM":
        with rasterio.open(SAMPLE_DEM) as ds:
            z = ds.read(1).astype("float32")
            z = np.where(z == ds.nodata, np.nan, z)
            return z, np.isfinite(z), ds.transform, ds.crs.to_string(), ds.crs.to_epsg(), None, notes
    boundary = None
    if mode == "Draw or upload a catchment boundary":
        if ss.get("boundary_bytes") is None:
            raise RuntimeError("Please upload a catchment boundary first.")
        boundary = geo_io.read_boundary(ss.boundary_name, ss.boundary_bytes)
        c = boundary.geometry.iloc[0].centroid
        epsg = geo_io.utm_epsg(c.x, c.y)
        b = boundary.to_crs(epsg).total_bounds
        bounds_utm = (b[0] - 1000, b[1] - 1000, b[2] + 1000, b[3] + 1000)
    else:
        epsg = geo_io.utm_epsg(P("lon"), P("lat"))
        bounds_utm = geo_io.bounds_around(P("lon"), P("lat"), P("half_km"), epsg)
    if P("dem_mode").startswith("Upload"):
        if ss.get("dem_bytes") is None:
            raise RuntimeError("Please upload a DEM GeoTIFF, or switch to the automatic download.")
        arr, tr0, crs0, nod = geo_io.read_dem_bytes(ss.dem_bytes)
        if boundary is None:
            h, w = arr.shape
            bounds_utm = rasterio.warp.transform_bounds(crs0, f"EPSG:{epsg}", *rasterio.transform.array_bounds(h, w, tr0))
    else:
        arr, tr0, crs0 = geo_io.fetch_copernicus(geo_io.utm_to_ll_bounds(bounds_utm, epsg))
        nod = -9999.0
    res_m, coarse = geo_io.choose_resolution(bounds_utm, P("resolution"))
    if coarse:
        notes.append(f"The area is large, so it is processed at {res_m:.0f} m cells to keep the app fast.")
    z, tr, crs = geo_io.to_utm(arr, tr0, crs0, nod, epsg, bounds_utm, res_m)
    valid = np.isfinite(z)
    outlet_rc = None
    if boundary is not None:
        poly = boundary.to_crs(epsg).geometry.iloc[0]
        valid &= features.rasterize([(poly, 1)], out_shape=z.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
    else:
        outlet_rc = geo_io.lonlat_to_rc(P("lon"), P("lat"), tr, epsg)
        if not (0 <= outlet_rc[0] < z.shape[0] and 0 <= outlet_rc[1] < z.shape[1]):
            raise RuntimeError("The outlet is outside the DEM.")
    return z, valid, tr, crs, epsg, outlet_rc, notes


def build_terrain(outlet_rc, snap):
    prog = st.progress(0.0, text="Processing the terrain")
    T = tc_core.terrain(ss.z, ss.valid, float(ss.tr.a), outlet_rc=outlet_rc, snap_m=float(snap),
                        subbasin_km2=float(P("subbasin_km2")) or None,
                        progress=lambda msg, f: prog.progress(min(f, 1.0), text=msg))
    prog.empty()
    if T["area_km2"] < 50 * T["cell_km2"]:
        raise RuntimeError("The traced catchment is tiny. The outlet is probably not on a stream: "
                           "click closer to the river or increase the snap distance.")
    ss.T = T
    ss.TL = geo_io.terrain_layers(T, ss.tr, ss.crs)
    b = ss.TL["basin"].to_crs(4326).total_bounds
    ss.basin_bounds = [[b[1], b[0]], [b[3], b[2]]]
    hs = geo_io.hillshade(ss.z, ss.valid, float(ss.tr.a))
    hs_img, ss.img_bounds = geo_io.to_wgs84_image(hs, ss.tr, ss.crs)
    ss.hs_rgba = geo_io.grey_image(hs_img)
    for k in ("R", "R_key", "R_extra", "click_info", "sens", "pt_click"):
        ss.pop(k, None)
    ss.maxstep = 2


def pick_map(mode):
    """Map for choosing the catchment, with the same tools as IMD Data Puller:
    📍 place the outlet, ⬠ or ▭ draw a boundary, 🔍 search a place."""
    ss.setdefault("map_version", 0)
    base_choice()
    st.markdown("<div class='hint'>Use the tools on the map's left edge: 📍 place the outlet on the river, "
                "or ⬠ / ▭ draw your catchment's outline. Search a place with 🔍 (top right). "
                "The dashed square is the area of DEM that will be downloaded.</div>", unsafe_allow_html=True)
    lat, lon = float(P("lat")), float(P("lon"))
    m = folium.Map(location=[lat, lon], zoom_start=11, tiles=None, control_scale=True)
    add_base(m)
    boundary = None
    if mode == "Draw or upload a catchment boundary" and ss.get("boundary_bytes"):
        try:
            boundary = geo_io.read_boundary(ss.boundary_name, ss.boundary_bytes)
            folium.GeoJson(boundary, name="Catchment boundary", tooltip="Your catchment boundary",
                           style_function=lambda f: dict(color="#eb6834", weight=2.4, fillOpacity=0.06)).add_to(m)
            b = boundary.total_bounds
            m.fit_bounds([[b[1], b[0]], [b[3], b[2]]], padding=(20, 20))
        except Exception as e:
            st.error(f"Could not read the boundary: {e}")
    if mode == "Place an outlet point":
        folium.CircleMarker([lat, lon], radius=8, color="#ffffff", weight=3, fill=True, fill_color="#eb6834",
                            fill_opacity=1, tooltip=f"Outlet: {lat:.5f} N, {lon:.5f} E").add_to(m)
        if P("dem_mode").startswith("Download"):
            epsg = geo_io.utm_epsg(lon, lat)
            b = geo_io.utm_to_ll_bounds(geo_io.bounds_around(lon, lat, P("half_km"), epsg), epsg, 0)
            folium.Rectangle([[b[1], b[0]], [b[3], b[2]]], color="#8a8f98", weight=1.5, fill=False,
                             dash_array="6,4", tooltip="DEM search area").add_to(m)
    Draw(position="topleft",
         draw_options={"marker": True, "rectangle": True, "polygon": {"allowIntersection": False},
                       "polyline": False, "circle": False, "circlemarker": False},
         edit_options={"edit": False, "remove": False}).add_to(m)
    Geocoder(position="topright", collapsed=True, add_marker=False).add_to(m)
    out = st_folium(m, key=f"pick_{ss.map_version}", height=560, use_container_width=True,
                    returned_objects=["last_active_drawing"])
    drawing = (out or {}).get("last_active_drawing")
    if drawing and drawing.get("geometry"):
        sig = json.dumps(drawing["geometry"], sort_keys=True)
        if sig != ss.get("seen_drawing"):
            ss.seen_drawing = sig
            geom = shape(drawing["geometry"])
            if geom.geom_type == "Point":
                ss["pending_click"] = (round(geom.y, 5), round(geom.x, 5))
                ss["pending_mode"] = "Place an outlet point"
            else:
                fc = {"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": {"name": "Drawn catchment"}, "geometry": drawing["geometry"]}]}
                ss.boundary_bytes = json.dumps(fc).encode()
                ss.boundary_name = "Drawn on the map.geojson"
                ss["pending_mode"] = "Draw or upload a catchment boundary"
            ss.map_version += 1
            st.rerun()


def step1():
    st.subheader("Step 1. Choose your catchment")
    st.markdown('<p class="step-lead">Tell the app where the catchment is and which elevation data (DEM) to use.</p>',
                unsafe_allow_html=True)
    explain("The app needs two things: **where** the catchment is (an outlet point or a boundary) and **the ground "
            "surface** (a digital elevation model, DEM). Everything later is worked out from these two.\n\n"
            "- **Outlet point:** the app traces every cell whose water flows to that point.\n"
            "- **Boundary:** the app uses your polygon as it is and finds the lowest, biggest-flow point inside it.\n"
            "- **Copernicus 30 m** is a free global DEM. It is a surface model, so trees and buildings are included.")
    left, right = st.columns([1, 1.8], gap="large")
    with left:
        mode = sel("How do you want to define the catchment?", "mode",
                   ["Place an outlet point", "Draw or upload a catchment boundary", "Try the sample DEM"],
                   DEFAULTS["mode"], radio=True)
        if mode == "Place an outlet point":
            c1, c2 = st.columns(2)
            num("Outlet latitude", "lat", -90.0, 90.0, DEFAULTS["lat"], 0.001, "%.5f", container=c1)
            num("Outlet longitude", "lon", -180.0, 180.0, DEFAULTS["lon"], 0.001, "%.5f", container=c2)
            sld("Snap outlet to the biggest stream within (m)", "snap", 0, 1000, DEFAULTS["snap"], 50,
                help="A placed point is rarely exactly on the DEM stream, so the outlet moves to the cell with the "
                     "largest upstream area within this distance.")
        elif mode == "Draw or upload a catchment boundary":
            st.caption("Draw the outline on the map with ⬠ or ▭, or upload a file:")
            f = st.file_uploader("Catchment boundary (zipped shapefile, GeoJSON, GeoPackage or KML)",
                                 type=["zip", "geojson", "json", "gpkg", "kml"])
            if f is not None and ss.get("boundary_upload_id") != f.file_id:
                ss.boundary_upload_id = f.file_id
                ss.boundary_bytes, ss.boundary_name = f.getvalue(), f.name
            if ss.get("boundary_name"):
                st.caption(f"Using: {ss.boundary_name}")
        else:
            st.info("Made-up test terrain for trying the app. It does not match the base map underneath.")
        if mode != "Try the sample DEM":
            dm = sel("Elevation data (DEM)", "dem_mode",
                     ["Download Copernicus 30 m automatically", "Upload my own DEM (GeoTIFF)"], DEFAULTS["dem_mode"], radio=True)
            if dm.startswith("Upload"):
                f = st.file_uploader("DEM GeoTIFF", type=["tif", "tiff"])
                if f is not None:
                    ss.dem_bytes = f.getvalue()
            elif mode == "Place an outlet point":
                sld("Search area around the outlet (km each way)", "half_km", 5, 80, DEFAULTS["half_km"], 5,
                    help="The DEM is downloaded for a square around the outlet. If the catchment touches the edge, make this bigger.")
            sel("Processing resolution", "resolution", ["Automatic", "30", "60", "90"], DEFAULTS["resolution"],
                help="Automatic uses 30 m cells when the area is small enough and coarser cells for big areas.")
    with right:
        if mode == "Try the sample DEM":
            st.markdown("#### What you will get")
            st.markdown("1. Catchment, streams and subbasins\n2. A flow speed for every cell\n"
                        "3. Travel time to the outlet from every point, with isochrones\n"
                        "4. Tc from 8 methods, for the basin and each subbasin\n"
                        "5. HEC-HMS parameters\n6. Time–area curve, unit hydrograph and design peak flow\n"
                        "7. What-if land use changes and a sensitivity check\n8. Excel, GeoTIFF, shapefiles and maps")
        else:
            pick_map(mode)

    def do_next():
        try:
            with st.spinner("Getting the DEM and tracing the catchment..."):
                z, valid, tr, crs, epsg, outlet_rc, notes = load_dem()
                ss.z, ss.valid, ss.tr, ss.crs, ss.epsg, ss.notes = z, valid, tr, crs, epsg, notes
                ss.outlet_rc0 = outlet_rc
                build_terrain(outlet_rc, P("snap") if P("mode") == "Place an outlet point" else 0)
            return True
        except Exception as e:
            st.error(f"Could not build the terrain: {e}")
            return False

    nav_buttons("Build terrain  →", on_next=do_next)


# ---------------------------------------------------------------------------
# STEP 2: Terrain and streams
# ---------------------------------------------------------------------------
def step2():
    T, TL = ss.T, ss.TL
    st.subheader("Step 2. Check the catchment, streams and subbasins")
    st.markdown('<p class="step-lead">Make sure the traced catchment looks right before moving on. '
                'Change the subbasin size if you want more or fewer subbasins.</p>', unsafe_allow_html=True)
    explain("1. **Pits are filled** so water can always flow downhill.\n"
            "2. Each cell sends its water to its **steepest neighbour** (D8 method).\n"
            "3. The app counts how much area drains through each cell. Cells with a lot of upstream area form the "
            "**streams**. Line thickness shows the **stream order** (Strahler): two order-1 streams meet to make an "
            "order-2 stream, and so on.\n"
            "4. The catchment is split into **subbasins** at stream junctions. They are numbered from upstream to downstream.\n"
            "5. The **longest flow path** (magenta) is the longest route water can take to the outlet.")
    for n_ in ss.get("notes", []):
        st.warning(n_)
    if T["edge_touch"] and P("mode") == "Place an outlet point":
        st.warning("The catchment touches the edge of the DEM, so part of it may be cut off. "
                   "Go back to step 1 and make the search area bigger.")
    z_in = T["z"][T["inside"]]
    c = st.columns(6)
    c[0].metric("Catchment area", f"{T['area_km2']:,.1f} km²")
    c[1].metric("Highest point", f"{z_in.max():,.0f} m")
    c[2].metric("Outlet elevation", f"{T['z'][T['outlet']]:,.0f} m")
    c[3].metric("Mean land slope", f"{T['s_terrain'][T['inside']].mean() * 100:.1f} %")
    c[4].metric("Highest stream order", f"{int(T['sorder'].max())}")
    c[5].metric("Subbasins", f"{len(T['subbasins'])}")

    left, right = st.columns([1, 2.6], gap="large")
    with left:
        st.markdown("**Subbasins**")
        cur = float(P("subbasin_km2")) or float(T["subbasin_km2"])
        v = st.number_input("Split at streams draining at least (km²)", 0.01, 1e6, value=round(cur, 2), step=1.0,
                            help="Bigger value = fewer, larger subbasins.", key="w_sbk")
        if st.button("Update subbasins", width="stretch"):
            ss["p_subbasin_km2"] = float(v)
            with st.spinner("Re-splitting the catchment..."):
                nx_ = T["shape"][1]
                build_terrain((T["outlet"] // nx_, T["outlet"] % nx_), 0)
            st.rerun()
        st.caption(f"Cell size: {T['dx']:.0f} m.  Streams are drawn where the upstream area is at least "
                   f"{T['show_km2']:.2f} km².")
        sizes = pd.DataFrame({"Subbasin": [s["id"] for s in T["subbasins"]],
                              "Area (km2)": [round(s["area_km2"], 2) for s in T["subbasins"]],
                              "Drains to": ["Basin outlet" if s["drains_to"] == 0 else f"Subbasin {s['drains_to']}"
                                            for s in T["subbasins"]]})
        st.dataframe(sizes, hide_index=True, width="stretch", height=300)
    with right:
        m = base_map()
        folium.GeoJson(TL["basin"].to_crs(4326), name="Catchment",
                       style_function=lambda f: dict(color=TEXT, weight=2.5, fillColor="#ffffff", fillOpacity=0.12)).add_to(m)
        add_subbasins(m, TL)
        add_streams(m, TL)
        add_paths(m, TL, only_basin=True)
        add_outlets(m, TL)
        show_map(m, "map2")
        st.caption("Grey relief = hillshade. Blue lines = streams (thicker = higher order). Black outlines and "
                   "numbers = subbasins. Magenta = longest flow path.")
    nav_buttons("Go to flow speeds  →")


# ---------------------------------------------------------------------------
# STEP 3: Flow speeds
# ---------------------------------------------------------------------------
def step3():
    st.subheader("Step 3. Give every cell a flow speed")
    st.markdown('<p class="step-lead">Set how fast water moves over the land and in the channels. '
                'The map updates as you change the settings.</p>', unsafe_allow_html=True)
    explain("Water moves slowly as a thin sheet over the land and much faster once it is in a channel.\n\n"
            "- **Overland cells:** NRCS velocity relation **V = k × √S**. The value k depends on the land cover: "
            "about 0.76 m/s for forest with thick leaf litter, up to 6.1 m/s for paved areas.\n"
            "- **Channel cells** (more upstream area than the channel threshold): **Manning's equation**, "
            "V = (1/n) R^(2/3) S^(1/2). The hydraulic radius R grows with upstream area, so big rivers flow faster "
            "than small streams. This roughly represents a bankfull flood.\n"
            "- Channel slope is measured over about 1 km, so small flat spots in the DEM do not slow the water unrealistically.")
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        land = sel("Main land cover (for overland flow)", "land", list(tc_core.LAND_COVER_K.keys()), DEFAULTS["land"])
        st.caption(f"k = {tc_core.LAND_COVER_K[land]} m/s")
        num("Channel starts at upstream area of (km²)", "channel_km2", 0.05, 50.0, DEFAULTS["channel_km2"], 0.05,
            help="Cells with less upstream area than this are treated as overland flow.")
        num("Manning's n for channels", "channel_n", 0.015, 0.15, DEFAULTS["channel_n"], 0.005, "%.3f",
            help="Typical: 0.03 clean natural stream, 0.035 to 0.05 stream with stones or weeds, 0.06 to 0.1 very weedy or bouldery.")
        num("Channel hydraulic radius at 1 km² (m)", "depth_a", 0.05, 2.0, DEFAULTS["depth_a"], 0.05,
            help="R = this value × (upstream area in km²) to the power below.")
        num("Growth power of hydraulic radius with area", "depth_b", 0.1, 0.6, DEFAULTS["depth_b"], 0.05)
    R = get_R()
    with right:
        c = st.columns(3)
        c[0].metric("Mean overland speed", f"{R['v_overland_mean']:.2f} m/s")
        c[1].metric("Mean channel speed", f"{R['v_channel_mean']:.2f} m/s")
        c[2].metric("Share of catchment that is channel", f"{R['channel_share'] * 100:.1f} %")
        m = base_map()
        ve = vel_edges(R)
        cols_ = geo_io.ramp(VEL_ANCHORS, len(ve) - 1)
        add_image(m, geo_io.stepped_rgba(ss.R_extra["v_img"], ve, cols_, 0.8), "Flow speed")
        add_subbasins(m, ss.TL)
        add_outlets(m, ss.TL)
        StepColormap(cols_, index=ve, vmin=ve[0], vmax=ve[-1],
                     caption="Flow speed (m/s)").add_to(m)
        show_map(m, "map3")
        st.caption("Yellow = slow, dark red = fast. Channels show up as the fast red lines.")
    nav_buttons("Go to travel time  →")


# ---------------------------------------------------------------------------
# STEP 4: Travel time and Tc
# ---------------------------------------------------------------------------
def step4():
    R = get_R()
    T = ss.T
    b = R["basin"]
    st.subheader("Step 4. Travel time to the outlet and time of concentration")
    st.markdown('<p class="step-lead">Each colour band is the area that reaches the outlet within that time. '
                '<b>Click anywhere</b> in the catchment to see its travel time and the path its water takes.</p>',
                unsafe_allow_html=True)
    explain("- Time to cross one cell = step length ÷ speed. Adding these times along the flow path to the outlet "
            "gives the **travel time** of every cell.\n"
            "- **Tc (velocity method)** = the largest travel time in the catchment.\n"
            "- **Isochrones** are lines of equal travel time, like contour lines but for time.\n"
            "- The **formulas** use only the longest flow path (length, drop, slope) and sometimes area. They "
            "disagree a lot because each was fitted on a different kind of catchment. Prefer formulas whose tested "
            "range matches your catchment, and use the velocity method as a physical cross-check.")
    bt = basin_table(R)
    fv = bt["Tc (hours)"].iloc[1:]
    c = st.columns(5)
    c[0].metric("Tc, velocity method", f"{b['tc_velocity_h']:.2f} h")
    c[1].metric("Tc range of formulas", f"{fv.min():.2f} – {fv.max():.2f} h")
    c[2].metric("Longest flow path", f"{b['length_m'] / 1000:.2f} km")
    c[3].metric("Path slope", f"{b['slope'] * 100:.2f} %")
    c[4].metric("Isochrone interval", fmt_h(R["band_w"]))

    edges = tt_edges(R)
    cols_ = geo_io.ramp(TT_ANCHORS, len(edges) - 1)
    m = base_map()
    add_image(m, geo_io.stepped_rgba(ss.R_extra["tt_img"], edges, cols_, 0.78), "Travel time to outlet")
    add_isolines(m, ss.R_extra)
    add_streams(m, ss.TL)
    add_subbasins(m, ss.TL)
    add_paths(m, ss.TL)
    add_outlets(m, ss.TL)
    StepColormap(cols_, index=edges, vmin=0, vmax=edges[-1], caption="Travel time to basin outlet (hours)").add_to(m)
    fg = folium.FeatureGroup(name="Clicked point")
    info = ss.get("click_info")
    if info:
        line = geo_io.path_line(info["path"], T["shape"], ss.tr)
        if line is not None:
            g = gpd.GeoSeries([line], crs=ss.crs).to_crs(4326).iloc[0]
            folium.PolyLine([(y, x) for x, y in g.coords], color="#ffffff", weight=6, opacity=0.9).add_to(fg)
            folium.PolyLine([(y, x) for x, y in g.coords], color="#ff6f00", weight=3.2, opacity=1).add_to(fg)
        folium.CircleMarker(info["latlon"], radius=7, color="#ffffff", weight=3, fill=True, fill_color="#ff6f00",
                            fill_opacity=1).add_to(fg)
    out = show_map(m, "map4", height=620, click=True, extra_fg=fg)
    if out and out.get("last_clicked"):
        la, lo = out["last_clicked"]["lat"], out["last_clicked"]["lng"]
        if ss.get("pt_click") != (la, lo):
            ss.pt_click = (la, lo)
            r_, c_ = geo_io.lonlat_to_rc(lo, la, ss.tr, ss.epsg)
            ny, nx = T["shape"]
            idx = r_ * nx + c_ if (0 <= r_ < ny and 0 <= c_ < nx) else -1
            pi = tc_core.point_info(T, R, idx)
            if pi:
                pi["latlon"] = [la, lo]
            ss.click_info = pi
            st.rerun()
    if ss.get("pt_click") and not info:
        st.info("That point is outside the catchment. Click inside it.")
    elif info:
        c = st.columns(5)
        c[0].metric("Clicked point: travel time", fmt_h(round(info["travel_h"], 2)) if info["travel_h"] >= 1 else f"{info['travel_h'] * 60:.0f} min")
        c[1].metric("Flow distance to outlet", f"{info['dist_km']:.2f} km")
        c[2].metric("Elevation", f"{info['elev']:.0f} m")
        c[3].metric("Height above outlet", f"{info['drop']:.0f} m")
        c[4].metric("In subbasin", f"{info['subbasin']}")
    st.caption("Colour bands = travel time (yellow = reaches the outlet soon, dark blue = takes longest). "
               "Grey lines with labels = isochrones. Blue = streams. Magenta = longest flow path. Orange = path from the clicked point.")

    st.markdown("#### Tc of the whole basin by method")
    with st.expander("Inputs used by some formulas (curve number, runoff coefficient, Kerby N)"):
        c = st.columns(3)
        num("Curve number (SCS lag)", "cn", 30, 98, DEFAULTS["cn"], 1, container=c[0])
        num("Runoff coefficient C (FAA)", "runoff_c", 0.05, 0.95, DEFAULTS["runoff_c"], 0.05, container=c[1])
        num("Kerby retardance N", "kerby_n", 0.02, 0.8, DEFAULTS["kerby_n"], 0.02, container=c[2],
            help="0.02 smooth pavement, 0.1 poor grass, 0.4 average grass, 0.6 deciduous forest, 0.8 dense forest.")
        bt = basin_table(R)
    order = bt.sort_values("Tc (hours)")
    ok = order["Range check"] == "Within tested range"
    fig = go.Figure()
    fig.add_bar(y=order["Method"][ok], x=order["Tc (hours)"][ok], orientation="h", name="Within the formula's tested range",
                marker=dict(color=SERIES_1, cornerradius=4), hovertemplate="%{y}: %{x:.2f} h<extra></extra>")
    fig.add_bar(y=order["Method"][~ok], x=order["Tc (hours)"][~ok], orientation="h", name="Outside the formula's tested range",
                marker=dict(color=SERIES_1_LIGHT, cornerradius=4), hovertemplate="%{y}: %{x:.2f} h<extra></extra>")
    style_fig(fig, "", "Tc (hours)", "", height=360)
    fig.update_layout(barmode="overlay", bargap=0.35, hovermode="closest",
                      yaxis=dict(categoryorder="array", categoryarray=list(order["Method"])))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(bt, hide_index=True, width="stretch")
    nav_buttons("Go to subbasins  →")


# ---------------------------------------------------------------------------
# STEP 5: Subbasins and HEC-HMS
# ---------------------------------------------------------------------------
def step5():
    R = get_R()
    st.subheader("Step 5. Subbasins and HEC-HMS parameters")
    st.markdown('<p class="step-lead">Tc of every subbasin, measured to its own outlet, and ready-to-use '
                'transform parameters for HEC-HMS.</p>', unsafe_allow_html=True)
    explain("- Each subbasin's Tc is measured from its farthest point to **its own outlet**, not to the basin outlet.\n"
            "- **SCS unit hydrograph lag** = 0.6 × Tc (NRCS).\n"
            "- **Clark storage coefficient R** shows how much the catchment stores and delays water. Here it comes "
            "from the ratio R / (Tc + R): 0.5 means R = Tc. This is only a starting value; calibrate R against "
            "observed floods when you have them.")
    c1, c2 = st.columns([2, 1])
    sel("Tc method to use for HEC-HMS", "tc_pick", METHOD_NAMES + ["Average of all methods"], DEFAULTS["tc_pick"], container=c1)
    num("Clark ratio R / (Tc + R)", "r_ratio", 0.1, 0.9, DEFAULTS["r_ratio"], 0.05, container=c2)
    hdf = hec_table(R)
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        vals = hdf["Tc (h)"].values
        edges = list(np.linspace(0, max(vals.max(), 1e-6), 7))
        cols_ = geo_io.ramp(TT_ANCHORS[1:], 6)
        m = base_map()
        subs = ss.TL["subbasins"].to_crs(4326).merge(hdf[["Subbasin", "Tc (h)"]], on="Subbasin")
        def colour(v):
            i = min(int(np.searchsorted(edges[1:-1], v, side="right")), 5)
            return cols_[i]
        folium.GeoJson(subs, name="Subbasin Tc",
                       style_function=lambda f: dict(color=SUBLINE, weight=2, fillColor=colour(f["properties"]["Tc (h)"]), fillOpacity=0.75),
                       highlight_function=lambda f: dict(weight=3.5),
                       tooltip=folium.GeoJsonTooltip(["Subbasin", "Area (km2)", "Tc (h)"], aliases=["Subbasin", "Area (km²)", "Tc (hours)"])).add_to(m)
        fg = folium.FeatureGroup(name="Subbasin numbers")
        tcs = dict(zip(hdf["Subbasin"], hdf["Tc (h)"]))
        for _, r in ss.TL["subbasin_labels"].to_crs(4326).iterrows():
            folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
                html=f'<span style="{BADGE}">{int(r["Subbasin"])}: {tcs.get(int(r["Subbasin"]), 0):.2f} h</span>',
                icon_size=(80, 18), icon_anchor=(40, 9))).add_to(fg)
        fg.add_to(m)
        add_streams(m, ss.TL)
        add_outlets(m, ss.TL)
        StepColormap(cols_, index=[round(e, 3) for e in edges], vmin=0, vmax=edges[-1], caption="Subbasin Tc (hours)").add_to(m)
        show_map(m, "map5", height=560)
    with right:
        fig = go.Figure()
        fig.add_bar(x=[f"{i}" for i in hdf["Subbasin"]], y=hdf["Tc (h)"], marker=dict(color=SERIES_1, cornerradius=4),
                    hovertemplate="Subbasin %{x}: %{y:.2f} h<extra></extra>")
        style_fig(fig, f"Subbasin Tc ({P('tc_pick')})", "Subbasin", "Tc (hours)", height=300, legend=False)
        fig.update_layout(bargap=0.35, hovermode="closest")
        st.plotly_chart(fig, width="stretch")
        st.markdown("**HEC-HMS transform parameters**")
        st.dataframe(hdf, hide_index=True, width="stretch")
    st.markdown("#### All methods for every subbasin")
    st.dataframe(subbasin_table(R), hide_index=True, width="stretch")
    nav_buttons("Go to flood response  →")


# ---------------------------------------------------------------------------
# STEP 6: Flood response
# ---------------------------------------------------------------------------
def step6():
    R = get_R()
    T = ss.T
    st.subheader("Step 6. From travel time to flood flow")
    st.markdown('<p class="step-lead">Three parts in order: (A) how fast the area starts contributing, '
                '(B) the unit hydrograph, and (C) the design peak flow from rainfall.</p>', unsafe_allow_html=True)

    st.markdown("### A. Time–area curve")
    explain("The time–area curve shows what share of the catchment is sending water to the outlet t hours after "
            "rain starts. It comes straight from the travel-time map. A curve that rises fast early means a "
            "flashy catchment. In HEC-HMS you can enter it as a user-specified time–area curve for the Clark method.")
    tdf = time_area_table(R)
    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=tdf["Time (h)"], y=tdf["Cumulative area (percent)"], mode="lines", line=dict(color=SERIES_1, width=2),
                    hovertemplate="%{x:.2f} h: %{y:.1f} percent<extra></extra>")
    style_fig(fig, "Cumulative contributing area", "Time since rain started (hours)", "Area (percent)", 320, legend=False)
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    fig.add_bar(x=tdf["Time (h)"], y=tdf["Incremental area (km2)"], marker=dict(color=SERIES_1),
                hovertemplate="%{x:.2f} h: %{y:.2f} km²<extra></extra>")
    style_fig(fig, "Area arriving in each time step (time–area histogram)", "Time since rain started (hours)", "Area (km²)", 320, legend=False)
    fig.update_layout(bargap=0.05)
    c2.plotly_chart(fig, width="stretch")

    st.markdown("### B. Clark unit hydrograph")
    explain("The **unit hydrograph** is the flood at the outlet from **1 cm of excess rain** falling evenly over the "
            "catchment for D hours.\n\n1. The time–area histogram says how much area reaches the outlet in each "
            "time step.\n2. That water is passed through an imaginary **reservoir with storage R**, which spreads "
            "and delays the flood (Clark method).\n3. The result is averaged over D hours.\n\n"
            "Check: the volume under the unit hydrograph must equal 1 cm over the catchment.")
    c = st.columns(3)
    num("Unit hydrograph duration D (h)", "uh_d", 0.1, 24.0, DEFAULTS["uh_d"], 0.25, container=c[0])
    R_def = clark_R_default(R)
    R_h = c[1].number_input("Clark storage coefficient R (h)", 0.05, 500.0, value=round(R_def, 2), step=0.1,
                            help=f"Default from step 5: Tc × ratio / (1 − ratio) = {R_def:.2f} h", key=f"w_Rh_{round(R_def, 3)}")
    ss.Rh = R_h
    uh = get_uh(R, R_h)
    c[2].metric("Volume check", f"{uh['volume_cm']:.3f} cm", help="Should be 1.000 cm")
    c = st.columns(3)
    c[0].metric("Peak of unit hydrograph", f"{uh['peak']:.1f} m³/s per cm")
    c[1].metric("Time to peak", f"{uh['tp']:.2f} h")
    c[2].metric("Tc used (velocity map)", f"{uh['tc']:.2f} h")
    fig = go.Figure()
    tt_, qq_ = trim(uh["time_h"], uh["q"])
    fig.add_scatter(x=tt_, y=qq_, mode="lines", line=dict(color=SERIES_1, width=2), name=f"{P('uh_d'):g}-hour unit hydrograph",
                    hovertemplate="%{x:.2f} h: %{y:.2f} m³/s<extra></extra>")
    style_fig(fig, f"{P('uh_d'):g}-hour Clark unit hydrograph (1 cm excess rain)", "Time (hours)", "Discharge (m³/s)", 340, legend=False)
    st.plotly_chart(fig, width="stretch")

    st.markdown("### C. Design rainfall and peak flow")
    explain("- **Rational Method:** Q = 0.278 × C × i × A, with i in mm/h, A in km², Q in m³/s. The storm lasts as "
            "long as Tc, because that is when the whole catchment contributes. It is meant for **small catchments**; "
            "for larger ones use the design flood hydrograph below.\n"
            "- **Design flood hydrograph:** excess rain = C × i × D for a D-hour storm, multiplied by the unit "
            "hydrograph. This is a simple single-block storm with no baseflow.\n"
            "- **IDF formula:** i = K Tᵃ / (t + b)ⁿ with t in hours. The default numbers are **example values only**; "
            "replace them with the IDF constants for your area.")
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        mode = sel("Rainfall input", "idf_mode", ["IDF formula", "IDF table"], DEFAULTS["idf_mode"], radio=True, horizontal=True)
        if mode == "IDF formula":
            c = st.columns(2)
            num("K", "idf_K", 0.01, 1000.0, DEFAULTS["idf_K"], 0.1, container=c[0])
            num("a (power of T)", "idf_a", 0.0, 2.0, DEFAULTS["idf_a"], 0.01, container=c[1])
            num("b (hours)", "idf_b", 0.0, 10.0, DEFAULTS["idf_b"], 0.05, container=c[0])
            num("n (power of duration)", "idf_n", 0.1, 2.0, DEFAULTS["idf_n"], 0.01, container=c[1])
            sel("Formula gives intensity in", "idf_unit", ["cm/h", "mm/h"], DEFAULTS["idf_unit"], radio=True, horizontal=True)
        else:
            tmpl = pd.DataFrame({"Duration (h)": [0.25, 0.5, 1, 2, 3, 6, 12, 24],
                                 **{str(t): [""] * 8 for t in RETURN_PERIODS}})
            st.download_button("Download a blank table (CSV)", tmpl.to_csv(index=False).encode(), "IDF table template.csv",
                               width="stretch")
            f = st.file_uploader("Upload your IDF table (CSV or Excel)", type=["csv", "xlsx"],
                                 help="First column: duration in hours. Other columns: return period in years "
                                      "(2, 5, 10, 25, 50, 100) holding intensity in mm/h.")
            if f is not None:
                try:
                    ss.idf_table = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
                except Exception as e:
                    st.error(f"Could not read the table: {e}")
            if ss.get("idf_table") is not None:
                st.dataframe(ss.idf_table, hide_index=True, height=200)
            else:
                st.warning("No table uploaded yet, so the IDF formula is used for now.")
        num("Runoff coefficient C", "rat_C", 0.05, 0.95, DEFAULTS["rat_C"], 0.05,
            help="Typical: 0.1 to 0.2 forest, 0.2 to 0.4 grass and farmland, 0.5 to 0.7 mixed urban, 0.7 to 0.95 paved.")
        sel("Tc used as storm duration (Rational Method)", "rat_tc", METHOD_NAMES + ["Average of all methods"], DEFAULTS["rat_tc"])
    with right:
        if T["area_km2"] > 25:
            st.warning(f"This catchment is {T['area_km2']:.0f} km². The Rational Method is meant for small catchments, "
                       "so treat these peaks as rough. The design flood hydrograph below is more suitable.")
        rdf = rational_table(R)
        st.markdown("**Rational Method peak flow**")
        st.dataframe(rdf.drop(columns=["Note"]) if (rdf["Note"] == "").all() else rdf, hide_index=True, width="stretch")
        sel("Return period for the design flood hydrograph (years)", "design_T", RETURN_PERIODS, DEFAULTS["design_T"], radio=True, horizontal=True)
        dfh = design_flood(R, uh)
        if np.isfinite(dfh["pe_cm"]):
            fig = go.Figure()
            tt_, qq_ = trim(dfh["time_h"], dfh["q"])
            fig.add_scatter(x=tt_, y=qq_, mode="lines", line=dict(color=SERIES_2, width=2),
                            hovertemplate="%{x:.2f} h: %{y:.1f} m³/s<extra></extra>")
            style_fig(fig, f"{P('design_T')}-year design flood, {P('uh_d'):g}-hour storm "
                           f"(excess rain {dfh['pe_cm']:.2f} cm)", "Time (hours)", "Discharge (m³/s)", 320, legend=False)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Peak {dfh['q'].max():.1f} m³/s at {dfh['time_h'][int(np.argmax(dfh['q']))]:.2f} h. "
                       f"Rainfall intensity for {P('uh_d'):g} h: {dfh['i']:.1f} mm/h. {dfh['note']}")
        else:
            st.warning(dfh["note"] or "Could not work out the design rainfall.")
    nav_buttons("Go to what if  →")


# ---------------------------------------------------------------------------
# STEP 7: What if? and sensitivity
# ---------------------------------------------------------------------------
def sensitivity(R):
    base = R["basin"]["tc_velocity_h"]
    p0 = speed_params()
    tests = [
        ("Overland speed k", "overland_k", 0.5, 2.0, "half / double"),
        ("Manning's n", "channel_n", 0.75, 1.25, "−25 % / +25 %"),
        ("Channel hydraulic radius", "depth_a", 0.5, 2.0, "half / double"),
        ("Channel threshold area", "channel_km2", 0.5, 2.0, "half / double"),
    ]
    rows = []
    for label, key, lo, hi, txt in tests:
        out = []
        for f in (lo, hi):
            p = dict(p0)
            p[key] = p0[key] * f
            out.append(tc_core.travel(ss.T, **p)["basin"]["tc_velocity_h"])
        rows.append(dict(Setting=label, Change=txt, low=out[0], high=out[1]))
    # DEM resolution: twice as coarse
    zc, vc = tc_core.coarsen(ss.z, ss.valid, 2)
    nx_ = ss.T["shape"][1]
    o = ss.T["outlet"]
    T2 = tc_core.terrain(zc, vc, ss.T["dx"] * 2, outlet_rc=((o // nx_) // 2, (o % nx_) // 2), snap_m=ss.T["dx"] * 4,
                         subbasin_km2=ss.T["subbasin_km2"])
    t2 = tc_core.travel(T2, **p0)["basin"]["tc_velocity_h"]
    rows.append(dict(Setting="DEM cell size", Change=f"{ss.T['dx']:.0f} m → {ss.T['dx'] * 2:.0f} m", low=t2, high=t2))
    df = pd.DataFrame(rows)
    df["Tc low (h)"] = df["low"].round(3)
    df["Tc high (h)"] = df["high"].round(3)
    df["Change low (percent)"] = ((df["low"] / base - 1) * 100).round(1)
    df["Change high (percent)"] = ((df["high"] / base - 1) * 100).round(1)
    return df.drop(columns=["low", "high"]), base


def step7():
    R = get_R()
    T = ss.T
    st.subheader("Step 7. What if the land use changes? How sure are we?")
    st.markdown('<p class="step-lead">(A) Change part of the catchment to another land cover and see how Tc and '
                'the flood change. (B) See which setting the answer depends on most.</p>', unsafe_allow_html=True)
    st.markdown("### A. Land use scenario")
    explain("Pick how much of the catchment changes, what it changes to, and where the change happens first. "
            "Only the **overland** speed changes; channels keep their settings.\n\n"
            "- **Near streams first:** towns and farms usually grow along rivers.\n"
            "- **Near the outlet first:** a town at the bottom of the catchment.\n"
            "- **Scattered:** changes spread randomly.\n\n"
            "Changing forest to paved surfaces makes water arrive faster, so Tc drops and the flood peak rises.")
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        st.caption(f"Current land cover (step 3): **{P('land')}**")
        sld("Percent of the catchment that changes", "sc_pct", 0, 100, DEFAULTS["sc_pct"], 5)
        sel("Changes to", "sc_target", list(tc_core.LAND_COVER_K.keys()), DEFAULTS["sc_target"])
        sel("Where the change happens first", "sc_pattern", ["Near streams first", "Near the outlet first", "Scattered"],
            DEFAULTS["sc_pattern"], radio=True)
    R2, changed = run_scenario(R)
    uh1 = get_uh(R, ss.get("Rh"))
    ratio = R2["basin"]["tc_velocity_h"] / max(R["basin"]["tc_velocity_h"], 1e-9)
    uh2 = get_uh(R2, (ss.get("Rh") or clark_R_default(R)) * ratio)
    with left:
        t1, t2 = R["basin"]["tc_velocity_h"], R2["basin"]["tc_velocity_h"]
        st.metric("Tc, velocity method", f"{t2:.2f} h", f"{(t2 / t1 - 1) * 100:+.1f} % (was {t1:.2f} h)", delta_color="inverse")
        st.metric("Unit hydrograph peak", f"{uh2['peak']:.1f} m³/s", f"{(uh2['peak'] / uh1['peak'] - 1) * 100:+.1f} % (was {uh1['peak']:.1f})")
        st.caption("Clark R is scaled in proportion to the change in Tc.")
    with right:
        d = (R2["travel_h"] - R["travel_h"]).reshape(T["shape"])
        dimg, _ = geo_io.to_wgs84_image(d, ss.tr, ss.crs)
        lim = float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 1.0
        lim = max(lim, 1e-3)
        dedges = list(np.linspace(-lim, lim, 8))
        dcols = DIV_ANCHORS
        cimg, _ = geo_io.to_wgs84_image(np.where(changed.reshape(T["shape"]), 1.0, np.nan), ss.tr, ss.crs)
        m = base_map()
        add_image(m, geo_io.stepped_rgba(dimg, dedges, dcols, 0.8), "Change in travel time")
        add_image(m, geo_io.stepped_rgba(cimg, [0, 0.5, 2], [CHANGED, CHANGED], 0.55), "Changed area", show=False)
        add_subbasins(m, ss.TL)
        add_streams(m, ss.TL)
        add_outlets(m, ss.TL)
        StepColormap(dcols, index=[round(e, 3) for e in dedges], vmin=-lim, vmax=lim,
                     caption="Change in travel time (hours): blue = faster, red = slower").add_to(m)
        show_map(m, "map7", height=480)
        st.caption("Switch on 'Changed area' in the layer box to see which cells were changed.")
    c1, c2 = st.columns(2)
    ta1, ta2 = R["time_area"], R2["time_area"]
    fig = go.Figure()
    fig.add_scatter(x=ta1["time_h"], y=ta1["cum_km2"] / T["area_km2"] * 100, mode="lines", name="Now",
                    line=dict(color=SERIES_1, width=2))
    fig.add_scatter(x=ta2["time_h"], y=ta2["cum_km2"] / T["area_km2"] * 100, mode="lines", name="Scenario",
                    line=dict(color=SERIES_2, width=2))
    style_fig(fig, "Time–area curve", "Time since rain started (hours)", "Contributing area (percent)", 320)
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    a_, b_ = trim(uh1["time_h"], uh1["q"])
    fig.add_scatter(x=a_, y=b_, mode="lines", name="Now", line=dict(color=SERIES_1, width=2))
    a_, b_ = trim(uh2["time_h"], uh2["q"])
    fig.add_scatter(x=a_, y=b_, mode="lines", name="Scenario", line=dict(color=SERIES_2, width=2))
    style_fig(fig, f"{P('uh_d'):g}-hour unit hydrograph", "Time (hours)", "Discharge (m³/s per cm)", 320)
    c2.plotly_chart(fig, width="stretch")
    ss.scenario_summary = pd.DataFrame({
        "Item": ["Percent changed", "Changed to", "Pattern", "Tc now (h)", "Tc scenario (h)",
                 "Unit hydrograph peak now (m3/s per cm)", "Unit hydrograph peak scenario (m3/s per cm)"],
        "Value": [P("sc_pct"), P("sc_target"), P("sc_pattern"), round(t1, 3), round(t2, 3),
                  round(uh1["peak"], 2), round(uh2["peak"], 2)]})

    st.markdown("### B. Sensitivity check")
    explain("The velocity-method Tc depends on settings that are partly guesses. Here each setting is changed on "
            "its own (for example halved and doubled) while the others stay the same. **Longer bars = Tc depends "
            "more on that setting**, so that is the one worth measuring or calibrating carefully.")
    if st.button("Run sensitivity check", type="primary"):
        with st.spinner("Running the model several times..."):
            ss.sens = sensitivity(R)
    if ss.get("sens") is not None:
        df, base = ss.sens
        dem = df["Setting"] == "DEM cell size"
        nd = df[~dem]
        fig = go.Figure()
        fig.add_bar(y=df["Setting"][dem], x=df["Change low (percent)"][dem], orientation="h", name="Coarser DEM",
                    marker=dict(color="#8c8c8c", cornerradius=4), hovertemplate="%{y}: %{x:+.1f} percent<extra></extra>")
        fig.add_bar(y=nd["Setting"], x=nd["Change low (percent)"], orientation="h", name="Lower value",
                    marker=dict(color=SERIES_1, cornerradius=4), hovertemplate="%{y}: %{x:+.1f} percent<extra></extra>")
        fig.add_bar(y=nd["Setting"], x=nd["Change high (percent)"], orientation="h", name="Higher value",
                    marker=dict(color=SERIES_2, cornerradius=4), hovertemplate="%{y}: %{x:+.1f} percent<extra></extra>")
        style_fig(fig, f"Change in Tc from {base:.2f} h when one setting changes", "Change in Tc (percent)", "", 340)
        fig.update_layout(barmode="overlay", bargap=0.35, hovermode="closest")
        fig.add_vline(x=0, line_color="#8c8c8c", line_width=1)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df, hide_index=True, width="stretch")
    nav_buttons("Go to downloads  →")


# ---------------------------------------------------------------------------
# STEP 8: Downloads
# ---------------------------------------------------------------------------
def png_map(kind, R):
    T = ss.T
    tr = ss.tr
    ny, nx = T["shape"]
    ext = [tr.c / 1000, (tr.c + nx * tr.a) / 1000, (tr.f + ny * tr.e) / 1000, tr.f / 1000]
    ins = T["inside"].reshape(ny, nx)
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=200)
    hs = geo_io.hillshade(ss.z, ss.valid, T["dx"])
    ax.imshow(np.where(np.isfinite(hs), hs, np.nan), extent=ext, cmap="Greys_r", vmin=-0.3, vmax=1.2, interpolation="nearest")
    from matplotlib.colors import BoundaryNorm, ListedColormap
    if kind == "travel":
        edges = tt_edges(R)
        cols_ = geo_io.ramp(TT_ANCHORS, len(edges) - 1)
        arr = np.where(ins, R["travel_h"].reshape(ny, nx), np.nan)
        label = "Travel time to outlet (hours)"
        title = f"Travel time to the outlet. Area {T['area_km2']:.1f} km², Tc {R['basin']['tc_velocity_h']:.2f} h"
    else:
        edges = vel_edges(R)
        cols_ = geo_io.ramp(VEL_ANCHORS, len(edges) - 1)
        arr = np.where(ins, R["vel"].reshape(ny, nx), np.nan)
        label = "Flow speed (m/s)"
        title = "Flow speed of every cell"
    cmap = ListedColormap(cols_)
    norm = BoundaryNorm(edges, cmap.N)
    im = ax.imshow(arr, extent=ext, cmap=cmap, norm=norm, alpha=0.8, interpolation="nearest")
    km = lambda g: g.set_geometry(g.geometry.scale(0.001, 0.001, origin=(0, 0)))
    if kind == "travel":
        for _, r in ss.R_extra["iso"].iterrows():
            x, y = r.geometry.xy
            ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=ISOLINE, lw=0.6)
        for _, r in ss.R_extra["iso_labels"].iterrows():
            ax.text(r.geometry.x / 1000, r.geometry.y / 1000, fmt_h(r["Travel time (h)"]), fontsize=6, ha="center",
                    va="center", color=TEXT, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    st_ = ss.TL["streams"]
    for _, r in st_.iterrows():
        x, y = r.geometry.xy
        w = 0.3 + 0.35 * r["Stream order"]
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color="white", lw=w + 0.8, solid_capstyle="round")
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=STREAM, lw=w, solid_capstyle="round")
    km(ss.TL["subbasins"].copy()).boundary.plot(ax=ax, color=SUBLINE, linewidth=0.9)
    fp = ss.TL["flow_paths"]
    main = fp[fp["Name"] == "Whole basin"]
    if len(main):
        g = main.geometry.iloc[0]
        x, y = g.xy
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color="white", lw=2.6)
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=PATH, lw=1.5)
    o = ss.TL["outlets"]
    for _, r in o.iterrows():
        ax.plot(r.geometry.x / 1000, r.geometry.y / 1000, "o", ms=7 if r["Main"] else 3.5, mfc=TEXT if r["Main"] else SUBLINE,
                mec="white", mew=1.2, zorder=6)
    for _, r in ss.TL["subbasin_labels"].iterrows():
        ax.text(r.geometry.x / 1000, r.geometry.y / 1000, str(int(r["Subbasin"])), fontsize=7, ha="center", va="center",
                color=TEXT, fontweight="bold", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=SUBLINE, lw=0.8), zorder=7)
    b = ss.TL["basin"].total_bounds / 1000
    pad = 0.05 * max(b[2] - b[0], b[3] - b[1])
    ax.set_xlim(b[0] - pad, b[2] + pad)
    ax.set_ylim(b[1] - pad, b[3] + pad)
    ax.set_xlabel(f"Easting (km), UTM EPSG {ss.epsg}")
    ax.set_ylabel("Northing (km)")
    ax.set_title(title, fontsize=10)
    for s_ in ax.spines.values():
        s_.set_color("#999999")
    cb = fig.colorbar(im, ax=ax, shrink=0.75, ticks=edges)
    cb.set_label(label)
    ax.set_aspect("equal")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def step8():
    R = get_R()
    T = ss.T
    st.subheader("Step 8. Download your results")
    st.markdown('<p class="step-lead">Everything from steps 2 to 7, with the settings you chose.</p>', unsafe_allow_html=True)
    with st.spinner("Preparing files..."):
        uh = get_uh(R, ss.get("Rh"))
        dfh = design_flood(R, uh)
        R2, changed = run_scenario(R)
        settings = {
            "Catchment input": P("mode"), "DEM": "Sample DEM (synthetic)" if P("mode") == "Try the sample DEM" else P("dem_mode"),
            "Cell size (m)": T["dx"], "Outlet latitude": P("lat") if P("mode") == "Place an outlet point" else "",
            "Outlet longitude": P("lon") if P("mode") == "Place an outlet point" else "",
            "Subbasin threshold (km2)": round(T["subbasin_km2"], 3), "Land cover": P("land"),
            "Overland k (m/s)": tc_core.LAND_COVER_K[P("land")], "Channel threshold (km2)": P("channel_km2"),
            "Manning n": P("channel_n"), "Hydraulic radius at 1 km2 (m)": P("depth_a"), "Hydraulic radius growth power": P("depth_b"),
            "Curve number": P("cn"), "Runoff coefficient C (FAA)": P("runoff_c"), "Kerby N": P("kerby_n"),
            "Tc method for HEC-HMS": P("tc_pick"), "Clark ratio": P("r_ratio"), "Clark R used (h)": round(ss.get("Rh") or clark_R_default(R), 3),
            "Unit hydrograph duration (h)": P("uh_d"), "Rainfall input": P("idf_mode"),
            "IDF K, a, b, n": f"{P('idf_K')}, {P('idf_a')}, {P('idf_b')}, {P('idf_n')} ({P('idf_unit')})",
            "Runoff coefficient C (Rational)": P("rat_C"), "Design return period (years)": P("design_T"),
            "Run on": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            basin_table(R).to_excel(xw, sheet_name="Whole basin methods", index=False)
            subbasin_table(R).to_excel(xw, sheet_name="Subbasins", index=False)
            hec_table(R).to_excel(xw, sheet_name="HEC-HMS parameters", index=False)
            time_area_table(R).to_excel(xw, sheet_name="Time-area curve", index=False)
            pd.DataFrame({"Time (h)": np.round(uh["time_h"], 4), "Unit hydrograph (m3/s per cm)": np.round(uh["q"], 4),
                          "Design flood (m3/s)": np.round(dfh["q"], 3)}).to_excel(xw, sheet_name="Unit hydrograph", index=False)
            rational_table(R).to_excel(xw, sheet_name="Rational Method", index=False)
            if ss.get("scenario_summary") is not None:
                ss.scenario_summary.to_excel(xw, sheet_name="Land use scenario", index=False)
            if ss.get("sens") is not None:
                ss.sens[0].to_excel(xw, sheet_name="Sensitivity", index=False)
            pd.DataFrame({"Setting": list(settings), "Value": [str(v) for v in settings.values()]}).to_excel(
                xw, sheet_name="Settings used", index=False)
            for ws in xw.book.worksheets:
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
                ws.freeze_panes = "A2"
        shp = T["shape"]
        ins = T["inside"].reshape(shp)
        layers = dict(ss.TL)
        layers.pop("subbasin_labels", None)
        layers["isochrone_lines"] = ss.R_extra["iso"]
        layers["isochrone_bands"] = geo_io.isochrone_bands(R["travel_h"].reshape(shp), ins, ss.tr, ss.crs, R["band_w"], T["dx"])
        hdf = hec_table(R)
        layers["subbasins"] = layers["subbasins"].merge(hdf[["Subbasin", "Tc (h)", "Clark storage coefficient R (h)", "Drains to"]],
                                                        on="Subbasin", how="left")
        files = {
            "Spatial Tc results.xlsx": buf.getvalue(),
            "Travel time to outlet (hours).tif": geo_io.geotiff_bytes(np.where(ins, R["travel_h"].reshape(shp), np.nan), ss.tr, ss.crs),
            "Flow speed (m per s).tif": geo_io.geotiff_bytes(np.where(ins, R["vel"].reshape(shp), np.nan), ss.tr, ss.crs),
            "DEM used (m).tif": geo_io.geotiff_bytes(np.where(ss.valid, ss.z, np.nan), ss.tr, ss.crs),
            "Map layers (GeoJSON).zip": geo_io.zip_layers(layers, "geojson"),
            "Map layers (shapefiles).zip": geo_io.zip_layers(layers, "shp"),
            "Travel time map.png": png_map("travel", R),
            "Flow speed map.png": png_map("speed", R),
        }
        allbuf = io.BytesIO()
        with zipfile.ZipFile(allbuf, "w", zipfile.ZIP_DEFLATED) as z:
            for k, v in files.items():
                z.writestr(k, v)
    st.download_button("Download everything (zip)", allbuf.getvalue(), "Spatial Tc results.zip", type="primary", width="stretch")
    st.markdown("Or download single files:")
    cols_ = st.columns(4)
    for i, (k, v) in enumerate(files.items()):
        cols_[i % 4].download_button(k, v, k, width="stretch")
    if ss.get("sens") is None:
        st.caption("Tip: run the sensitivity check in step 7 to include it in the Excel file.")
    c1, c2 = st.columns(2)
    c1.image(files["Travel time map.png"], caption="Travel time map (PNG)")
    c2.image(files["Flow speed map.png"], caption="Flow speed map (PNG)")
    st.caption("GeoTIFFs and shapefiles use the local UTM zone. GeoJSON layers are in latitude and longitude (EPSG 4326).")
    with st.expander("How the whole method works"):
        st.markdown(open(os.path.join(APP_DIR, "help.md"), encoding="utf-8").read())
    nav_buttons(None)
    if st.button("Start again with a new catchment"):
        for k in list(ss.keys()):
            if not k.startswith("p_"):
                del ss[k]
        st.rerun()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if ss.step > 1 and "T" not in ss:
    ss.step, ss.maxstep = 1, 1
PAGES = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7, 8: step8}
try:
    PAGES[ss.step]()
except Exception as e:  # keep the app usable and show what went wrong
    st.error(f"Something went wrong in this step: {e}")
    st.exception(e)
