"""
Spatial Time of Concentration Calculator (static, literature-based version)
==========================================================================
Three steps:
 1 Catchment   (your boundary + DEM)
 2 Land cover and flow settings
 3 Results     (travel time map, Tc, isochrones, checks, downloads)

Method: USDA-NRCS (2010) National Engineering Handbook Part 630, Chapter 15
(velocity method: sheet, shallow concentrated and channel flow), applied to every
DEM cell. See help.md for the full method and references.

Run locally:   streamlit run app.py
"""

import importlib
import io
import os
import zipfile
from datetime import datetime

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import rasterio
import rasterio.transform
import rasterio.warp
import streamlit as st
from branca.colormap import StepColormap
from folium.plugins import Fullscreen, MousePosition
from rasterio import features
from streamlit_folium import st_folium

import figures
import geo_io
import landcover
import tc_core
import tc_formulas

# If the server still holds older copies of these files in memory (after replacing
# files on Streamlit Cloud without rebooting), load the new copies.
NEEDED = {tc_core: ["terrain", "travel", "point_info"],
          geo_io: ["terrain_layers", "isochrone_lines", "read_boundary"],
          tc_formulas: ["all_methods"],
          landcover: ["shift_type", "NOT_SET"]}
for _mod, _names in NEEDED.items():
    if not all(hasattr(_mod, n) for n in _names):
        importlib.reload(_mod)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DEM = os.path.join(APP_DIR, "sample_data", "sample_dem.tif")
SAMPLE_LC = os.path.join(APP_DIR, "sample_data", "sample_landcover.tif")

# Colours (sequential, one direction: light = short time / slow, dark = long time / fast)
TT_ANCHORS = ["#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494", "#081d58"]
VEL_ANCHORS = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#bd0026", "#800026"]
STREAM = "#0b62c4"
PATH = "#c2185b"
SUBLINE = "#2b2b2b"
ISOLINE = "#333333"
BOUNDARY = "#eb6834"
SERIES_1 = "#257de0"
SERIES_1_LIGHT = "#9cc5f2"
TEXT = "#191919"
PILL = ("font:600 10.5px/16px sans-serif;color:#191919;background:rgba(255,255,255,0.92);border:1px solid #888;"
        "border-radius:8px;padding:0 5px;white-space:nowrap;display:inline-block;")
BADGE = ("font:700 11px/18px sans-serif;color:#191919;background:#fff;border:1.5px solid #2b2b2b;border-radius:10px;"
         "min-width:18px;text-align:center;padding:0 4px;display:inline-block;white-space:nowrap;")
LBL = ("font:600 11px/1.1 sans-serif;color:#191919;white-space:nowrap;"
       "text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff,0 0 3px #fff;")

STEPS = ["Catchment", "Land cover and flow settings", "Results"]
SRC_UPLOAD = "Upload my catchment boundary (recommended)"
SRC_SAMPLE = "Try the sample catchment"
DEM_UPLOAD = "Upload my own DEM (recommended)"
DEM_COP = "Download Copernicus GLO-30 (fallback)"
LC_UPLOAD = "Upload my own land cover map (recommended)"
LC_WC = "ESA WorldCover 2021 (fallback, downloaded automatically)"
LC_ONE = "One flow type for the whole catchment"
BASES = ["Light map", "Dark map", "Satellite", "Street map"]

CAUTION = ("**This tool gives its best results with your own data.** Upload a catchment boundary, a prepared DEM and "
           "a supervised land cover map wherever you can. The global datasets (Copernicus DEM, ESA WorldCover, about "
           "77 percent accurate) are only a fallback, and the results are only as good as the inputs.")

st.set_page_config(page_title="Spatial Tc Calculator", page_icon="⏱️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1500px;}
div[data-testid="stMetricValue"] {font-size: 1.4rem;}
.step-lead {opacity: 0.8; font-size: 1.02rem; margin: -0.4rem 0 0.6rem 0;}
.hint {opacity: 0.75; font-size: 0.92rem;}
div.stButton > button {white-space: nowrap;}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("step", 1)
ss.setdefault("maxstep", 1)


# ---------------------------------------------------------------------------
# Settings that persist while moving between steps
# ---------------------------------------------------------------------------
def P(name, default=None):
    return ss.setdefault("p_" + name, default)


def _keep(name, v):
    ss["p_" + name] = v
    return v


def _seed(name, default, options=None):
    key = "w_" + name
    if key not in ss:
        ss[key] = P(name, default)
    if options is not None and ss[key] not in options:
        ss[key] = options[0]
    return key


def num(label, name, lo, hi, default, step, fmt=None, help=None, container=st, placeholder=None):
    v = container.number_input(label, lo, hi, step=step, format=fmt, help=help, key=_seed(name, default),
                               placeholder=placeholder)
    return _keep(name, v)


def sel(label, name, options, default, help=None, container=st, radio=False, horizontal=False, fmt=str):
    key = _seed(name, default, options)
    if radio:
        v = container.radio(label, options, help=help, key=key, horizontal=horizontal, format_func=fmt)
    else:
        v = container.selectbox(label, options, help=help, key=key, format_func=fmt)
    return _keep(name, v)


DEFAULTS = dict(
    src=SRC_UPLOAD, dem_mode=DEM_UPLOAD, own_outlet=False, lat=None, lon=None, snap=300,
    resolution="Automatic", subbasin_km2=0.0,
    lc_source=LC_UPLOAD, single_type="Short-grass pasture",
    p2_mm=None, channel_km2=0.5, channel_n=0.040, depth_out=None, depth_exp=0.30, min_slope=0.0005, iso_step="Automatic", view="Travel time",
)
for k_, v_ in DEFAULTS.items():
    P(k_, v_)


def dark_mode():
    try:
        return (st.context.theme.type or "light") == "dark"
    except Exception:
        return False


missing = [f"{m.__name__}.{n}" for m, ns in NEEDED.items() for n in ns if not hasattr(m, n)]
if missing:
    st.error("This app folder mixes old and new files (missing: " + ", ".join(missing) + "). Replace all files "
             "from the new version, then reboot the app (Streamlit Cloud: Manage app → ⋮ → Reboot app).")
    st.stop()


# ---------------------------------------------------------------------------
# Header and step bar
# ---------------------------------------------------------------------------
head_l, head_r = st.columns([3, 1])
head_l.markdown("## ⏱️ Spatial Time of Concentration Calculator")
THEMES = {"☀️ Light": "Light", "🌙 Dark": "Dark", "💻 System": "System"}
if "theme_choice" not in ss:
    ss.theme_choice = "🌙 Dark" if dark_mode() else "☀️ Light"
    ss.theme_applied = ss.theme_choice
choice = head_r.segmented_control("Theme", list(THEMES), key="theme_choice", width="stretch",
                                  label_visibility="collapsed")
if choice and choice != ss.get("theme_applied"):
    ss.theme_applied = choice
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
st.markdown('<p class="step-lead">Travel time from every point of your catchment to its outlet, using the NRCS '
            'velocity method (NEH 630, Chapter 15). Static: no rainfall-dependent speeds.</p>', unsafe_allow_html=True)

cols = st.columns(len(STEPS))
for i, name in enumerate(STEPS, start=1):
    done = i < ss.step and i <= ss.maxstep
    if cols[i - 1].button(f"{'✓' if done else i}  {name}", key=f"nav{i}", disabled=i > ss.maxstep,
                          type="primary" if i == ss.step else "secondary", width="stretch"):
        ss.step = i
        st.rerun()
st.progress(ss.step / len(STEPS))


def go_to(step):
    ss.step = step
    ss.maxstep = max(ss.maxstep, step)


def nav_buttons(next_label=None, next_ok=True):
    st.divider()
    c1, _, c3 = st.columns([1, 3, 1.4])
    if ss.step > 1 and c1.button("← Back", width="stretch"):
        ss.step -= 1
        st.rerun()
    if next_label and c3.button(next_label, type="primary", disabled=not next_ok, width="stretch"):
        go_to(ss.step + 1)
        st.rerun()


def explain(text, title="Explain this step"):
    with st.expander(title, expanded=False):
        st.markdown(text)


# ---------------------------------------------------------------------------
# Map helpers
# ---------------------------------------------------------------------------
def base_choice():
    if "w_base" not in ss:
        ss.w_base = "Dark map" if dark_mode() else "Light map"
    return st.radio("Background map", BASES, horizontal=True, key="w_base", label_visibility="collapsed")


def add_base(m):
    base = ss.get("w_base", "Light map")
    if base == "Light map":
        folium.TileLayer("Esri.WorldGrayCanvas", name="Light map").add_to(m)
    elif base == "Dark map":
        folium.TileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri", name="Dark map", max_zoom=16).add_to(m)
    elif base == "Satellite":
        folium.TileLayer("Esri.WorldImagery", name="Satellite").add_to(m)
    else:
        folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)
    Fullscreen(position="topleft").add_to(m)
    MousePosition(position="bottomleft", separator=" N,  ", num_digits=4, prefix="",
                  lat_formatter="function(n){return L.Util.formatNum(n,4)}",
                  lng_formatter="function(n){return L.Util.formatNum(n,4) + ' E'}").add_to(m)


def base_map(key_suffix=""):
    b = ss.img_bounds
    m = folium.Map(location=[(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2], zoom_start=11,
                   control_scale=True, tiles=None, zoom_snap=0.25, zoom_delta=0.5)
    add_base(m)
    folium.raster_layers.ImageOverlay(ss.hs_rgba, bounds=b, name="Hillshade", zindex=1).add_to(m)
    m.fit_bounds(ss.basin_bounds, padding=(12, 12))
    return m


def cased(m, gdf, name, colour, weight_fn, dash=None, tooltip=None, show=True):
    fg = folium.FeatureGroup(name=name, show=show)
    g = gdf.to_crs(4326)
    folium.GeoJson(g, style_function=lambda f: dict(color="#ffffff", weight=weight_fn(f) + 2.5, opacity=0.9),
                   interactive=False).add_to(fg)
    folium.GeoJson(g, style_function=lambda f: dict(color=colour, weight=weight_fn(f), opacity=1, dashArray=dash),
                   tooltip=tooltip).add_to(fg)
    fg.add_to(m)


def add_excluded(m):
    ex = ss.T["excluded"]
    if not ex.any():
        return
    shp = ss.T["shape"]
    img, _ = geo_io.to_wgs84_image(np.where(ex.reshape(shp), 1.0, np.nan), ss.tr, ss.crs)
    rgba = np.zeros(img.shape + (4,), dtype="uint8")
    rgba[np.isfinite(img)] = (120, 120, 120, 170)
    add_image(m, rgba, "Drains elsewhere (left out)")


def add_boundary(m):
    folium.GeoJson(ss.boundary_ll, name="Your boundary", interactive=False,
                   style_function=lambda f: dict(color=BOUNDARY, weight=2.4, fillOpacity=0.0, dashArray="7,5")).add_to(m)


def add_streams(m, show=True):
    if len(ss.TL["streams"]):
        cased(m, ss.TL["streams"], "Streams", STREAM, lambda f: 0.8 + 0.9 * f["properties"]["Stream order"],
              tooltip=folium.GeoJsonTooltip(["Stream order"]), show=show)


def add_subbasins(m, extra=None, show=False):
    subs = ss.TL["subbasins"].to_crs(4326)
    fields, aliases = ["Subbasin", "Area (km2)"], ["Subbasin", "Area (km²)"]
    if extra is not None:
        subs = subs.merge(extra, on="Subbasin", how="left")
        fields += [c for c in extra.columns if c != "Subbasin"]
        aliases += [c for c in extra.columns if c != "Subbasin"]
    fg = folium.FeatureGroup(name="Subbasins", show=show)
    folium.GeoJson(subs, style_function=lambda f: dict(color=SUBLINE, weight=2, fillOpacity=0.0),
                   highlight_function=lambda f: dict(weight=3.5, fillColor="#ffffff", fillOpacity=0.2),
                   tooltip=folium.GeoJsonTooltip(fields, aliases=aliases)).add_to(fg)
    for _, r in ss.TL["subbasin_labels"].to_crs(4326).iterrows():
        folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
            html=f'<span style="{BADGE}">{int(r["Subbasin"])}</span>', icon_size=(24, 18), icon_anchor=(12, 9))).add_to(fg)
    fg.add_to(m)


def add_outlet(m):
    o = ss.TL["outlets"]
    r = o[o["Main"]].to_crs(4326).iloc[0]
    fg = folium.FeatureGroup(name="Outlet")
    folium.CircleMarker([r.geometry.y, r.geometry.x], radius=8, color="#ffffff", weight=3, fill=True,
                        fill_color=TEXT, fill_opacity=1, tooltip="Basin outlet").add_to(fg)
    folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
        html=f'<span style="{LBL}">Outlet</span>', icon_size=(50, 14), icon_anchor=(-10, 7))).add_to(fg)
    fg.add_to(m)


def add_line(m, path, name, colour, w=3.0, show=True):
    line = geo_io.path_line(path, ss.T["shape"], ss.tr)
    if line is None:
        return
    g = gpd.GeoSeries([line], crs=ss.crs).to_crs(4326).iloc[0]
    fg = folium.FeatureGroup(name=name, show=show)
    pts = [(y, x) for x, y in g.coords]
    folium.PolyLine(pts, color="#ffffff", weight=w + 2.5, opacity=0.9).add_to(fg)
    folium.PolyLine(pts, color=colour, weight=w, opacity=1, tooltip=name).add_to(fg)
    fg.add_to(m)


def add_image(m, rgba, name, show=True):
    folium.raster_layers.ImageOverlay(rgba, bounds=ss.img_bounds, name=name, zindex=2, show=show).add_to(m)


def legend_box(items):
    rows = "".join(f'<div style="display:flex;align-items:center;gap:7px;margin:2px 0">{sym}<span>{t}</span></div>'
                   for t, sym in items)
    return folium.Element(
        f'<div style="position:fixed;bottom:30px;right:10px;z-index:9999;background:rgba(255,255,255,0.93);'
        f'padding:6px 9px;border:1px solid #999;border-radius:6px;font:12px sans-serif;color:#191919">{rows}</div>')


DOT = lambda fill, ring="#ffffff", size=12: (f'<span style="width:{size}px;height:{size}px;border-radius:50%;'
                                             f'background:{fill};border:2.5px solid {ring};display:inline-block"></span>')
LINE = lambda col, dash=False, w=3: (f'<span style="width:22px;height:0;border-top:{w}px {"dashed" if dash else "solid"} '
                                     f'{col};display:inline-block"></span>')
BOX = lambda col: (f'<span style="width:14px;height:14px;background:{col};border:1px solid #888;'
                   f'display:inline-block"></span>')


def show_map(m, key, height=600):
    folium.LayerControl(collapsed=False, position="topright").add_to(m)
    st_folium(m, height=height, use_container_width=True, key=key, returned_objects=[])


def fmt_h(h):
    return f"{h * 60:.0f} min" if h < 1 else f"{h:g} h"


def vel_edges(R):
    v = R["vel"][np.isfinite(R["vel"])]
    lo, hi = np.quantile(v, [0.01, 0.99])
    cands = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]
    inner = [c for c in cands if lo < c < hi]
    while len(inner) > 8:
        inner = inner[::2]
    lo_r = float(f"{lo:.1g}") if lo > 0 else 0.0
    lo_r = min(lo_r, inner[0] * 0.9) if inner else lo_r
    hi_r = float(f"{np.nanmax(v):.2g}")
    hi_r = max(hi_r, inner[-1] * 1.1) if inner else max(hi_r, lo_r + 0.1)
    return [round(x, 3) for x in [lo_r] + inner + [hi_r]]


def tt_edges(R, bw=None):
    bw = bw or iso_step(R)
    n = int(np.ceil(R["basin"]["tc_velocity_h"] / bw - 1e-9))
    return [round(i * bw, 6) for i in range(n + 1)]


def style_fig(fig, title, xt, yt, height=360, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=44, b=40), title=dict(text=title, font=dict(size=15)),
                      xaxis=dict(title=xt, zeroline=False), yaxis=dict(title=yt, zeroline=False),
                      showlegend=legend, legend=dict(orientation="h", y=-0.22))
    return fig


# ---------------------------------------------------------------------------
# STEP 1: Catchment (boundary + DEM)
# ---------------------------------------------------------------------------
def boundary_gdf():
    if P("src") == SRC_SAMPLE:
        return None
    if ss.get("boundary_bytes") is None:
        return None
    return geo_io.read_boundary(ss.boundary_name, ss.boundary_bytes)


def load_inputs(say):
    """DEM on a UTM grid, masked to the boundary. Returns z, valid, tr, crs, epsg, outlet_rc, notes, checks."""
    notes, checks = [], {}
    if P("src") == SRC_SAMPLE:
        with rasterio.open(SAMPLE_DEM) as ds:
            z = ds.read(1).astype("float32")
            z = np.where(z == ds.nodata, np.nan, z)
            tr, crs, epsg = ds.transform, ds.crs.to_string(), ds.crs.to_epsg()
        data = np.isfinite(z)
        # the sample comes without a boundary: use the natural catchment of its main outlet
        zf = tc_core.fill_depressions(np.nan_to_num(z).astype(float), data)
        d, _ = tc_core.d8_flow(zf, data, float(tr.a))
        a = tc_core.accumulation(d, data.ravel())
        o = int(np.argmax(a))
        d[o] = -1
        mask = tc_core.upstream_mask(d, o, d.size).reshape(z.shape)
        checks.update(dem_source="Sample DEM (synthetic)", nodata_share=0.0)
        return z, mask & data, tr, crs, epsg, None, notes, checks

    boundary = boundary_gdf()
    if boundary is None:
        raise RuntimeError("Please upload your catchment boundary first.")
    c = boundary.geometry.iloc[0].centroid
    epsg = geo_io.utm_epsg(c.x, c.y)
    poly = boundary.to_crs(epsg).geometry.iloc[0]
    b = poly.bounds
    bounds_utm = (b[0] - 1000, b[1] - 1000, b[2] + 1000, b[3] + 1000)
    res_m, coarse = geo_io.choose_resolution(bounds_utm, P("resolution"))
    if P("dem_mode") == DEM_UPLOAD:
        if ss.get("dem_bytes") is None:
            raise RuntimeError("Please upload your DEM (GeoTIFF), or switch to the Copernicus download.")
        arr, tr0, crs0, nod = geo_io.read_dem_bytes(ss.dem_bytes)
        native = abs(rasterio.warp.calculate_default_transform(
            crs0, f"EPSG:{epsg}", arr.shape[1], arr.shape[0],
            *rasterio.transform.array_bounds(arr.shape[0], arr.shape[1], tr0))[0].a)
        if P("resolution") == "Automatic":
            res_m = max(res_m, round(native, 1))
        checks["dem_source"] = "Your DEM"
    else:
        say(f"Downloading Copernicus GLO-30 for {(b[2] - b[0]) / 1000:.0f} × {(b[3] - b[1]) / 1000:.0f} km...")
        arr, tr0, crs0 = geo_io.fetch_copernicus(geo_io.utm_to_ll_bounds(bounds_utm, epsg), res_m)
        nod = -9999.0
        checks["dem_source"] = "Copernicus GLO-30 (a surface model)"
    if coarse:
        notes.append(f"The catchment is large, so it is processed at {res_m:.0f} m cells to stay within the "
                     "server's memory. The sensitivity check in step 3 shows how much the cell size matters.")
    say(f"Putting the DEM on a {res_m:.0f} m grid in UTM zone EPSG {epsg}...")
    z, tr, crs = geo_io.to_utm(arr, tr0, crs0, nod, epsg, bounds_utm, res_m)
    mask = features.rasterize([(poly, 1)], out_shape=z.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
    data = np.isfinite(z)
    checks["nodata_share"] = float((mask & ~data).sum() / max(mask.sum(), 1))
    outlet_rc = None
    if P("own_outlet"):
        if P("lat") is None or P("lon") is None:
            raise RuntimeError("Enter the outlet latitude and longitude, or untick 'I want to give the outlet myself'.")
        outlet_rc = geo_io.lonlat_to_rc(float(P("lon")), float(P("lat")), tr, epsg)
        if not (0 <= outlet_rc[0] < z.shape[0] and 0 <= outlet_rc[1] < z.shape[1]):
            raise RuntimeError("The outlet you entered is outside the area of your boundary.")
    return z, mask & data, tr, crs, epsg, outlet_rc, notes, checks


def build(say, prog):
    z, valid, tr, crs, epsg, outlet_rc, notes, checks = load_inputs(say)
    if valid.sum() < 100:
        raise RuntimeError("The boundary covers fewer than 100 DEM cells. Check the boundary and DEM.")
    ss.z, ss.valid, ss.tr, ss.crs, ss.epsg = z, valid, tr, crs, epsg
    T = tc_core.terrain(z, valid, float(tr.a), outlet_rc=outlet_rc, snap_m=float(P("snap")),
                        subbasin_km2=float(P("subbasin_km2")) or None,
                        progress=lambda msg, f: prog.progress(min(f, 1.0), text=msg))
    ss.T = T
    ss.TL = geo_io.terrain_layers(T, tr, crs)
    ss.boundary_ll = ss.TL["basin"].to_crs(4326) if P("src") == SRC_SAMPLE else boundary_gdf()
    b = ss.TL["basin"].to_crs(4326).total_bounds
    ss.basin_bounds = [[b[1], b[0]], [b[3], b[2]]]
    hs = geo_io.hillshade(z, valid, float(tr.a))
    hs_img, ss.img_bounds = geo_io.to_wgs84_image(hs, tr, crs)
    ss.hs_rgba = geo_io.grey_image(hs_img)
    ins_img, _ = geo_io.to_wgs84_image(np.where(T["inside"].reshape(z.shape), 1.0, np.nan), tr, crs)
    ss.hs_rgba[..., 3] = np.where(np.isfinite(ins_img), ss.hs_rgba[..., 3], (ss.hs_rgba[..., 3] * 0.35).astype("uint8"))
    ins = T["inside"]
    checks.update(
        cell_m=float(tr.a), area_km2=T["area_km2"], natural_share=T["natural_share"],
        raised_share=float((T["fill_m"][ins] > 1.0).mean()), max_fill=float(T["fill_m"][ins].max()),
        outlet_moved_m=T["outlet_moved_m"],
    )
    ss.checks, ss.notes = checks, notes
    ss.built_for = input_sig()
    for k in ("R", "R_key", "R_extra", "sens", "lc_grid", "lc_table", "lc_for"):
        ss.pop(k, None)
    ss.maxstep = 1


def preview_map(boundary):
    base_choice()
    if boundary is not None:
        c = boundary.geometry.iloc[0].centroid
        m = folium.Map(location=[c.y, c.x], zoom_start=10, tiles=None, control_scale=True)
    else:
        m = folium.Map(location=[14.3, 74.8], zoom_start=8, tiles=None, control_scale=True)
    add_base(m)
    legend = []
    if boundary is not None:
        folium.GeoJson(boundary, name="Your boundary", tooltip="Your catchment boundary",
                       style_function=lambda f: dict(color=BOUNDARY, weight=2.6, fillOpacity=0.06)).add_to(m)
        bb = boundary.total_bounds
        m.fit_bounds([[bb[1], bb[0]], [bb[3], bb[2]]], padding=(20, 20))
        legend.append(("Your boundary", LINE(BOUNDARY)))
    if ss.get("dem_fp_ll") is not None and P("dem_mode") == DEM_UPLOAD:
        w, s_, e, n = ss.dem_fp_ll
        folium.Rectangle([[s_, w], [n, e]], color="#2a78d6", weight=2, fill=False, dash_array="8,5",
                         tooltip="Your DEM covers this area").add_to(m)
        legend.append(("Your DEM", LINE("#2a78d6", True, 2)))
        if boundary is not None:
            bb = boundary.total_bounds
            if bb[0] < w or bb[1] < s_ or bb[2] > e or bb[3] > n:
                st.error("Part of your boundary lies outside your DEM (blue dashed box). Upload a DEM that covers "
                         "the whole catchment.")
    if P("own_outlet") and P("lat") is not None and P("lon") is not None:
        folium.CircleMarker([P("lat"), P("lon")], radius=7, color="#ffffff", weight=3, fill=True, fill_color=TEXT,
                            fill_opacity=1, tooltip="Your outlet").add_to(m)
        legend.append(("Your outlet", DOT(TEXT)))
    if legend:
        m.get_root().html.add_child(legend_box(legend))
    st_folium(m, key="pick", height=520, use_container_width=True, returned_objects=[])


def checks_panel():
    c = ss.checks
    T = ss.T
    st.markdown("#### Input checks")
    k = st.columns(4)
    k[0].metric("Catchment area", f"{T['area_km2']:,.2f} km²")
    k[1].metric("DEM cell size", f"{c['cell_m']:.0f} m")
    k[2].metric("Boundary draining to the outlet", f"{c['natural_share'] * 100:.1f} %",
                help="Share of your boundary that the DEM drains to the outlet. The rest drains out of the boundary "
                     "somewhere else; it is left out and shown in grey on the map.")
    k[3].metric("Pits deeper than 1 m", f"{c['raised_share'] * 100:.1f} %",
                help="Share of the catchment that pit filling raised by more than 1 m (real hollows, reservoirs, "
                     "or DEM errors such as bridges and tree tops).")
    ns = c["natural_share"]
    if ns >= 0.95:
        st.success("Your boundary and the DEM agree well: almost all of the boundary drains to the outlet.")
        if ns < 0.999:
            st.caption(f"The small remainder ({(1 - ns) * 100:.1f} percent, grey on the map) drains out of the boundary "
                       "elsewhere, usually slivers along the edge, and is left out.")
    elif ns >= 0.85:
        st.warning(f"About {100 - ns * 100:.0f} percent of your boundary drains elsewhere on this DEM and is left out "
                   "(grey on the map). Check the edges of the boundary against the streams on the map.")
    else:
        st.error(f"About {100 - ns * 100:.0f} percent of your boundary drains elsewhere on this DEM and is left out "
                 "(grey on the map). The boundary and the DEM do not agree. Check that the boundary is for this outlet "
                 "(or give the outlet yourself) and that the DEM is correct.")
    if c.get("nodata_share", 0) > 0.001:
        st.warning(f"{c['nodata_share'] * 100:.1f} percent of the boundary has no DEM data and is left out.")
    if c["dem_source"].startswith("Copernicus"):
        st.info("Copernicus GLO-30 is a surface model: it includes tree and building heights, which can distort "
                "slopes in forests and towns. A bare-earth DEM of your own is better.")
    if c.get("outlet_moved_m", 0) > 0:
        st.caption(f"Your outlet was moved {c['outlet_moved_m']:.0f} m to the cell with the largest upstream area.")
    for n in ss.get("notes", []):
        st.info(n)


def step1():
    st.subheader("Step 1. Your catchment")
    st.info(CAUTION)
    explain(
        "- **Why a boundary?** Your own boundary (from a survey, a published basin map, or careful delineation) is the "
        "safest definition of the catchment. The app does not delineate the catchment for you.\n"
        "- **How the outlet is found.** The outlet is the cell inside your boundary with the largest upstream area, "
        "which is where the main stream leaves the boundary. You can also give it yourself.\n"
        "- **How water is routed.** The DEM is clipped to your boundary, pits are filled with a Priority-Flood (Barnes "
        "et al., 2014), and each cell drains to its steepest neighbour (D8). Water goes where the DEM sends it.\n"
        "- **The check.** Parts of your boundary that the DEM drains out somewhere other than the outlet are *not* "
        "forced to the outlet (that would send water across artificially flattened ground and distort Tc). They are "
        "left out and shown in grey on the map. If that share is large, the boundary and the DEM disagree.")
    left, right = st.columns([1, 1.6])
    with left:
        src = sel("Catchment", "src", [SRC_UPLOAD, SRC_SAMPLE], SRC_UPLOAD, radio=True)
        if src == SRC_UPLOAD:
            up = st.file_uploader("Catchment boundary (zipped shapefile, GeoJSON, KML or GeoPackage)",
                                  type=["zip", "geojson", "json", "kml", "gpkg"], key="up_boundary")
            if up is not None and ss.get("boundary_id") != up.file_id:
                ss.boundary_bytes, ss.boundary_name, ss.boundary_id = up.getvalue(), up.name, up.file_id
            dem_mode = sel("DEM", "dem_mode", [DEM_UPLOAD, DEM_COP], DEM_UPLOAD, radio=True)
            if dem_mode == DEM_UPLOAD:
                d = st.file_uploader("DEM (GeoTIFF, any projection, elevations in metres)", type=["tif", "tiff"],
                                     key="up_dem")
                if d is not None and ss.get("dem_upload_id") != d.file_id:
                    ss.dem_bytes, ss.dem_upload_id = d.getvalue(), d.file_id
                    try:
                        a, t, c, _ = geo_io.read_dem_bytes(ss.dem_bytes)
                        ss.dem_fp_ll = rasterio.warp.transform_bounds(
                            c, "EPSG:4326", *rasterio.transform.array_bounds(a.shape[0], a.shape[1], t))
                    except Exception as e:
                        st.error(f"Could not read the DEM: {e}")
            else:
                st.caption("Copernicus GLO-30 (ESA, free on AWS): 30 m, heights above EGM2008. It is a surface "
                           "model, so it includes trees and buildings.")
            own = st.checkbox("I want to give the outlet myself", key=_seed("own_outlet", False))
            _keep("own_outlet", own)
            if own:
                c1, c2 = st.columns(2)
                num("Outlet latitude", "lat", -90.0, 90.0, None, 0.0001, "%.5f", container=c1, placeholder="e.g. 14.28")
                num("Outlet longitude", "lon", -180.0, 180.0, None, 0.0001, "%.5f", container=c2, placeholder="e.g. 74.79")
                num("Search radius for the main stream (m)", "snap", 0, 2000, 300, 50,
                    help="The outlet is moved to the cell with the largest upstream area within this distance.")
            with st.expander("Advanced"):
                sel("DEM cell size", "resolution", ["Automatic", "30", "60", "90", "120", "150", "250", "500"], "Automatic",
                    help="Automatic uses your DEM's own cell size (or 30 m) and only goes coarser for very large catchments.")
                num("Subbasin size (km², 0 = automatic, about one fifteenth of the catchment)", "subbasin_km2",
                    0.0, 1e6, 0.0, 1.0)
        else:
            st.caption("A synthetic DEM with a made-up land cover map, to see how the app works. Its boundary is the "
                       "DEM's own catchment.")
        ready = src == SRC_SAMPLE or (ss.get("boundary_bytes") is not None and
                                      (P("dem_mode") == DEM_COP or ss.get("dem_bytes") is not None))
        go = st.button("Build the terrain", type="primary", disabled=not ready, width="stretch")
    with right:
        boundary = None
        if src == SRC_UPLOAD and ss.get("boundary_bytes"):
            try:
                boundary = boundary_gdf()
            except Exception as e:
                st.error(f"Could not read the boundary: {e}")
        if "T" in ss and not go and ss.get("built_for") == input_sig():
            show_terrain_map()
        else:
            preview_map(boundary)
    if go:
        msg = st.empty()
        prog = st.progress(0.0, text="Starting")
        try:
            build(lambda t: msg.info(t), prog)
            msg.empty()
            prog.empty()
            st.rerun()
        except Exception as e:
            prog.empty()
            msg.error(f"Could not build the terrain: {e}")
            return
    if "T" in ss and ss.get("built_for") == input_sig():
        checks_panel()
        nav_buttons("Next: land cover and flow settings  →")
    elif "T" in ss:
        st.info("Your inputs changed since the terrain was built. Press **Build the terrain** again.")
        ss.maxstep = 1


def input_sig():
    return (P("src"), ss.get("boundary_id"), P("dem_mode"), ss.get("dem_upload_id"), P("own_outlet"), P("lat"),
            P("lon"), P("snap"), P("resolution"), P("subbasin_km2"))


def show_terrain_map():
    base_choice()
    m = base_map()
    add_excluded(m)
    add_boundary(m)
    add_streams(m)
    add_subbasins(m, show=False)
    add_line(m, ss.T["basin"]["path"], "Longest flow path", PATH)
    add_outlet(m)
    m.get_root().html.add_child(legend_box([("Your boundary", LINE(BOUNDARY, True)), ("Streams", LINE(STREAM)),
                                            ("Longest flow path", LINE(PATH)), ("Outlet", DOT(TEXT)),
                                            ("Drains elsewhere (left out)", BOX("#787878"))]))
    show_map(m, "terrain", 520)


# ---------------------------------------------------------------------------
# STEP 2: Land cover and flow settings
# ---------------------------------------------------------------------------
TYPE_OPTIONS = list(landcover.NRCS_TYPES)


def load_landcover():
    """Land cover on the DEM grid for the chosen source (once)."""
    src = P("lc_source")
    if src == LC_ONE:
        return None
    key = (src, ss.get("lc_upload_id"), id(ss.T))
    if ss.get("lc_for") == key:
        return ss.lc_grid
    shp = ss.T["shape"]
    if src == LC_WC:
        if P("src") == SRC_SAMPLE:
            with rasterio.open(SAMPLE_LC) as ds:
                grid = ds.read(1).astype(np.int32)
        else:
            with st.spinner("Downloading ESA WorldCover for the catchment..."):
                b = rasterio.transform.array_bounds(shp[0], shp[1], ss.tr)
                arr, tr0, crs0 = landcover.fetch_worldcover(geo_io.utm_to_ll_bounds(b, ss.epsg), min(ss.T["dx"], 30))
                grid = landcover.to_grid(arr, tr0, crs0, shp, ss.tr, ss.crs)
        codes = [int(c) for c in np.unique(grid[ss.T["inside"].reshape(shp)]) if c in landcover.WORLDCOVER]
        table = landcover.default_table(codes)
    else:
        if ss.get("lc_bytes") is None:
            return None
        from rasterio.io import MemoryFile
        with MemoryFile(ss.lc_bytes) as mf, mf.open() as ds:
            arr, tr0, crs0, nod = ds.read(1), ds.transform, ds.crs, ds.nodata
        grid = landcover.to_grid(arr, tr0, crs0, shp, ss.tr, ss.crs, nodata=nod if nod is not None else 0)
        codes = [int(c) for c in np.unique(grid[ss.T["inside"].reshape(shp)]) if c != 0]
        table = landcover.default_table(codes, names={c: f"Class {c}" for c in codes})
    ss.lc_grid, ss.lc_table, ss.lc_for = grid.ravel(), table, key
    return ss.lc_grid


def lc_params(shift=0):
    """Per-cell k, sheet n and water mask. shift moves every class one NRCS type
    faster (+1) or slower (-1), for the sensitivity check."""
    if P("lc_source") == LC_ONE or ss.get("lc_grid") is None:
        t = landcover.shift_type(P("single_type"), shift)
        nt = landcover.NRCS_TYPES[t]
        if t.startswith("Water"):
            return 1.0, 0.15, np.ones(ss.T["inside"].size, bool)
        return nt["k"], nt["n_sheet"], None
    table = ss.lc_table.copy()
    table["NRCS flow type"] = [landcover.shift_type(t, shift) for t in table["NRCS flow type"]]
    k, n, water = landcover.cell_parameters(ss.lc_grid, table, "Short-grass pasture")
    return k, n, water


def lc_rgba(grid, table):
    pal = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666",
           "#1f78b4", "#b2df8a", "#fb9a99", "#cab2d6"]
    from matplotlib.colors import to_rgb
    rgba = np.zeros(grid.shape + (4,), dtype="uint8")
    legend = []
    for i, r in table.reset_index(drop=True).iterrows():
        c = int(r["Code"])
        col = landcover.WORLDCOVER[c][1] if (c in landcover.WORLDCOVER and P("lc_source") == LC_WC) else pal[i % len(pal)]
        msk = grid == c
        rgba[msk, :3] = (np.array(to_rgb(col)) * 255).astype("uint8")
        rgba[msk, 3] = 210
        legend.append((r["Land cover"], col))
    return rgba, legend


# ---------------------------------------------------------------------------
# Guides: how to get each value (questions + small calculators)
# ---------------------------------------------------------------------------
P2_SOURCES = ["Not recorded", "Frequency analysis of a rain gauge station", "Frequency analysis of IMD gridded data",
              "Published report or isopluvial map", "Other"]
DEPTH_SOURCES = ["Not recorded", "Surveyed cross-section at the outlet", "Gauging station cross-section",
                 "Bridge or structure drawings", "Field measurement of bankfull indicators", "Published regional curve",
                 "Other"]
EXP_SOURCES = ["Literature default (0.30)", "Fitted from my own two (or more) sites", "Published regional curve",
               "Other"]
N_SOURCES = ["Chow (1959) table, chosen from the channel description", "Field visit with photo guide (Barnes, 1967)",
             "Calibrated from measured flows", "Other"]

# Chow (1959), Table 5-6, natural streams: description -> (minimum, normal, maximum)
CHOW_N = {
    "Minor stream on a plain: clean, straight, full, no riffles or deep pools": (0.025, 0.030, 0.033),
    "Minor stream on a plain: as above, but more stones and weeds": (0.030, 0.035, 0.040),
    "Minor stream on a plain: clean, winding, some pools and shoals": (0.033, 0.040, 0.045),
    "Minor stream on a plain: winding, some weeds and stones": (0.035, 0.045, 0.050),
    "Minor stream on a plain: winding, more stones, weeds": (0.045, 0.050, 0.060),
    "Minor stream on a plain: sluggish, weedy, deep pools": (0.050, 0.070, 0.080),
    "Minor stream on a plain: very weedy, deep pools, or heavy timber and brush": (0.075, 0.100, 0.150),
    "Mountain stream (no vegetation in channel, steep banks): gravel, cobbles, few boulders": (0.030, 0.040, 0.050),
    "Mountain stream (no vegetation in channel, steep banks): cobbles with large boulders": (0.040, 0.050, 0.070),
}


def gumbel_p2(values, hershfield=True):
    """2-year rainfall from annual maximum daily rainfall by Gumbel's distribution,
    method of moments. Frequency factor K_T = -(sqrt(6)/pi) (0.5772 + ln ln(T/(T-1)))
    (Chow, Maidment and Mays, 1988); for T = 2, K = -0.164. Fixed-day (08:30 to
    08:30) totals are converted to a true 24-hour maximum with Hershfield's (1961)
    factor 1.13."""
    x = np.asarray(values, float)
    K = -(np.sqrt(6) / np.pi) * (0.5772 + np.log(np.log(2.0)))
    p = x.mean() + K * x.std(ddof=1)
    return p * (1.13 if hershfield else 1.0), K


def _set(name, v):
    ss["p_" + name] = v
    ss["w_" + name] = v


def rainfall_guide():
    with st.expander("How do I get P2? (questions and a calculator)"):
        st.markdown(
            "**Answer these questions first:**\n"
            "1. *Is there a rain gauge in or near the catchment with a long record of daily data?* "
            "If yes, use it: a gauge measures rainfall at a point, which is what P2 means. The longer the record, "
            "the better; with fewer than about 20 years the estimate is very uncertain.\n"
            "2. *If not, can you use IMD gridded rainfall (0.25°, 1901 onwards; Pai et al., 2014)?* "
            "You can get it with the IMD Data Puller app or the imdlib Python package. Note: a grid value is the "
            "average over a cell of about 25 km, so it is usually **lower** than a gauge value. Use the grid cell "
            "that covers most of the catchment.\n"
            "3. *Are your daily totals for a fixed day (for example 08:30 to 08:30, as IMD's are)?* Then the true "
            "largest 24-hour rainfall is a bit higher. Hershfield (1961) found it is about 1.13 times the fixed-day "
            "value.\n"
            "4. *Is there a published value?* A frequency analysis for your area in a report or paper can be used. "
            "Write down the source.\n\n"
            "**How to work it out:** for each year, take the largest daily rainfall (the *annual maximum series*). "
            "Fit a Gumbel distribution, the standard method in Indian practice, and read the 2-year value. The "
            "calculator below does this.")
        st.markdown("**Calculator:** paste one annual maximum daily rainfall (mm) per year, one per line or "
                    "separated by commas.")
        txt = st.text_area("Annual maximum daily rainfall (mm)", key="am_text", height=120,
                           placeholder="112\n96.5\n140\n...")
        hers = st.checkbox("My daily totals are for a fixed day (multiply by 1.13, Hershfield 1961)", value=True,
                           key="am_hers")
        vals = []
        for tok in txt.replace(",", "\n").replace(";", "\n").split():
            try:
                vals.append(float(tok))
            except ValueError:
                pass
        if len(vals) >= 2:
            p2, K = gumbel_p2(vals, hers)
            c = st.columns(4)
            c[0].metric("Years", len(vals))
            c[1].metric("Mean (mm)", f"{np.mean(vals):.1f}")
            c[2].metric("Standard deviation (mm)", f"{np.std(vals, ddof=1):.1f}")
            c[3].metric("P2 (mm)", f"{p2:.1f}")
            st.caption(f"P2 = (mean + K × standard deviation){' × 1.13' if hers else ''}, with Gumbel frequency "
                       f"factor K = {K:.3f} for a 2-year return period (Chow, Maidment and Mays, 1988).")
            if len(vals) < 20:
                st.warning("Fewer than 20 years: the estimate is uncertain. Use a longer record if you can.")
            st.button("Use this value", key="use_p2", on_click=lambda: (_set("p2_mm", round(float(p2), 1)),
                      _set("p2_source", "Frequency analysis of a rain gauge station"
                           if P("p2_source") == "Not recorded" else P("p2_source"))))


def depth_guide():
    with st.expander("How do I get the bankfull depth? (questions)"):
        st.markdown(
            "**Bankfull** is the water level at which the river just fills its channel, before spilling onto the "
            "floodplain. It happens on average every 1 to 2 years (Dunne and Leopold, 1978). The **mean depth** is "
            "the cross-section area at bankfull divided by the bankfull top width.\n\n"
            "**Answer these questions, in this order:**\n"
            "1. *Is there a gauging station (for example CWC or the state water resources department) at or near the "
            "outlet?* Ask for the surveyed cross-section. Find the bankfull level (where the bank meets the "
            "floodplain), then depth = area below that level ÷ top width.\n"
            "2. *Is there a bridge, weir or culvert at the outlet?* Its design drawings usually show the river "
            "cross-section.\n"
            "3. *Can you visit the outlet?* Find the bankfull level from field signs: the top of point bars, a "
            "change from bare bank to permanent vegetation, a break in bank slope, or stain lines. Measure the depth "
            "at several points across the channel and average them (Harrelson et al., 1994).\n"
            "4. *Is there a published regional curve (bankfull depth against drainage area) for your region?* Read "
            "the depth at your outlet's drainage area.\n\n"
            "If none of these is possible, the tool cannot give you a value: channel depth differs too much from river "
            "to river. The sensitivity check in step 3 shows how much Tc changes for half and 1.5 times your depth.")
        st.caption(f"Your outlet's drainage area is {ss.T['area_km2']:,.1f} km².")


def exponent_guide():
    with st.expander("How do I get b? (questions and a calculator)"):
        st.markdown(
            "**Answer this question:** *Do you have the bankfull depth at a second site upstream* (another cross-section, "
            "gauge or field measurement) *with a known drainage area?*\n"
            "- **Yes:** the calculator below fits b from your two sites: b = ln(d1 / d2) ÷ ln(A1 / A2). More sites "
            "give a better fit (a straight line on a log–log plot).\n"
            "- **No, but there is a published regional curve for your region:** use its exponent.\n"
            "- **No:** keep the literature value 0.30. Published regional curves give about 0.3 to 0.42 "
            "(Dunne and Leopold, 1978), and the sensitivity check tests 0.30 and 0.42.")
        if P("depth_out") is None:
            st.caption("Enter the outlet depth above first.")
            return
        c = st.columns(2)
        d2 = c[0].number_input("Bankfull depth at the second site (m)", 0.01, 50.0, value=None, key="b_d2")
        a2 = c[1].number_input("Drainage area of the second site (km²)", 0.01, 1e6, value=None, key="b_a2")
        if d2 and a2:
            A1, d1 = ss.T["area_km2"], float(P("depth_out"))
            if abs(np.log(A1 / a2)) < 0.1:
                st.warning("The two sites have almost the same drainage area, so b cannot be fitted from them.")
            else:
                b = float(np.log(d1 / d2) / np.log(A1 / a2))
                st.metric("Fitted b", f"{b:.3f}")
                if not 0.1 <= b <= 0.6:
                    st.warning("This b is outside 0.1 to 0.6. Check the two depths and areas.")
                else:
                    st.button("Use this value", key="use_b", on_click=lambda: (
                        _set("depth_exp", round(b, 3)), _set("exp_source", "Fitted from my own two (or more) sites")))


def manning_guide():
    with st.expander("How do I choose Manning's n? (questions)"):
        st.markdown(
            "**Answer these questions about the main channel:**\n"
            "1. *Is it a mountain stream?* (steep, with no vegetation in the channel and steep banks)\n"
            "2. *What is the bed made of?* (sand, gravel, cobbles, boulders)\n"
            "3. *Is the channel straight or winding? Are there pools, weeds, stones, or fallen trees?*\n\n"
            "Then pick the description below that matches best; it fills in Chow's (1959) normal value. To check "
            "your choice, compare the river with the photographs of measured channels in Barnes (1967), *Roughness "
            "characteristics of natural channels*, USGS Water-Supply Paper 1849, which is free online. Most "
            "catchments have different channels in different parts. Use the description for the main river, and let "
            "the sensitivity check show the effect of the range.")
        pick = st.selectbox("Description of the main channel (Chow, 1959)", ["Choose a description"] + list(CHOW_N),
                            key="n_pick")
        if pick in CHOW_N:
            lo, nor, hi = CHOW_N[pick]
            st.caption(f"Minimum {lo:.3f}, normal {nor:.3f}, maximum {hi:.3f}.")
            st.button(f"Use the normal value {nor:.3f}", key="use_n", on_click=lambda: (
                _set("channel_n", nor), _set("n_source", "Chow (1959) table, chosen from the channel description")))


def start_guide():
    with st.expander("How do I choose where channels start? (questions)"):
        st.markdown(
            "NEH 630 (Chapter 15) says channel flow begins where channels can be seen: on aerial photographs, on "
            "surveyed cross-sections, or as blue lines on topographic maps. In India, the Survey of India "
            "1:50,000 toposheets show these streams.\n\n"
            "**Answer these questions:**\n"
            "1. *On a satellite image or toposheet, where do the smallest streams in your catchment start?*\n"
            "2. *Roughly how big is the area draining to those starting points?* That area is the value to enter.\n\n"
            "**How to check:** after computing the results, switch the map background to Satellite. If the blue "
            "streams start too far uphill (on slopes with no visible channel), increase this value. If they start "
            "too far downhill, decrease it. The sensitivity check tests a quarter and 4 times your value.\n\n"
            "**Minimum slope** is not a property of the river: it only stops a perfectly flat cell from giving an "
            "infinite time. Keep the default unless the results warn that many cells use it.")



def settings_ok():
    """List of things still missing before results can be computed."""
    miss = []
    if P("p2_mm") is None:
        miss.append("the 2-year 24-hour rainfall")
    if P("depth_out") is None:
        miss.append("the bankfull depth at the outlet")
    if P("lc_source") != LC_ONE:
        if ss.get("lc_table") is None:
            miss.append("a land cover map")
        elif (ss.lc_table["NRCS flow type"] == landcover.NOT_SET).any():
            miss.append("an NRCS flow type for every land cover class")
    return miss


def step2():
    st.subheader("Step 2. Land cover and flow settings")
    st.info(CAUTION)
    if P("src") == SRC_SAMPLE:
        for name, v in (("p2_mm", 100.0), ("depth_out", 1.5)):
            if P(name) is None:
                ss["p_" + name] = v
                ss["w_" + name] = v
        if P("lc_source") == LC_UPLOAD:
            ss["p_lc_source"] = ss["w_lc_source"] = LC_WC
        st.caption("Sample catchment: example values are filled in for the rainfall and the outlet depth.")

    st.markdown("#### 1. Land cover → overland flow speed")
    explain(
        "Overland water is sheet flow for the first 100 ft (30.5 m) of every flow path, then **shallow concentrated "
        "flow** with speed **V = k √S** until it reaches a channel (NRCS NEH 630 Chapter 15, Table 15-3). The "
        "coefficient k depends on the surface. You match each land cover class to one of the NRCS surface types.\n\n"
        "| NRCS flow type (Table 15-3) | k (m/s) | Sheet flow n (TR-55 Table 3-1) |\n|---|---|---|\n" +
        "\n".join(f"| {t} | {v['k']:.3f} | {v['n_sheet']} |" for t, v in landcover.NRCS_TYPES.items()
                  if not t.startswith("Water")) +
        "\n\nThe NRCS types were written for US land uses, so matching your classes to them is a judgement. That is "
        "why the table is editable, and why the sensitivity check in step 3 moves every class one type slower and "
        "one type faster.", "What do the NRCS flow types mean?")
    c1, c2 = st.columns([1, 1.6])
    with c1:
        src = sel("Land cover source", "lc_source", [LC_UPLOAD, LC_WC, LC_ONE], LC_UPLOAD, radio=True)
        if src == LC_UPLOAD:
            up = st.file_uploader("Your land cover map (GeoTIFF of class codes)", type=["tif", "tiff"], key="up_lc")
            if up is not None and ss.get("lc_upload_id") != up.file_id:
                ss.lc_bytes, ss.lc_upload_id = up.getvalue(), up.file_id
                ss.pop("lc_for", None)
        elif src == LC_WC:
            st.caption("ESA WorldCover 10 m 2021 v200 (Zanaga et al., 2022). Overall accuracy about 77 percent. "
                       "The most common class in each DEM cell is used.")
        else:
            sel("NRCS flow type for the whole catchment", "single_type",
                [t for t in TYPE_OPTIONS if not t.startswith("Water")], "Short-grass pasture")
    grid = None
    try:
        grid = load_landcover()
    except Exception as e:
        st.error(f"Could not load the land cover: {e}")
    if grid is not None:
        with c1:
            st.markdown("Match each class to an NRCS flow type (edit the last two columns):")
            ed = st.data_editor(
                ss.lc_table, hide_index=True, width="stretch", key=f"lc_editor_{ss.lc_for[0][:3]}_{ss.lc_for[1]}",
                disabled=["Code"],
                column_config={"NRCS flow type": st.column_config.SelectboxColumn(
                    "NRCS flow type", options=[landcover.NOT_SET] + TYPE_OPTIONS, required=True, width="large")})
            if not ed.equals(ss.lc_table):
                ss.lc_table = ed.reset_index(drop=True)
                ss.pop("R_key", None)
                st.rerun()
            sh = landcover.shares(grid, ss.T["inside"], ss.lc_table)
            st.dataframe(sh, hide_index=True, width="stretch")
            wshare = sh.loc[sh["NRCS flow type"].astype(str).str.startswith("Water"), "Share of catchment (percent)"].sum()
            if wshare > 2:
                st.warning(f"Water bodies cover {wshare:.1f} percent of the catchment. They are treated as river "
                           "channels; storage in lakes and reservoirs, which slows water down, is not represented.")
        with c2:
            base_choice()
            rgba, leg = lc_rgba(grid.reshape(ss.T["shape"]), ss.lc_table)
            img, _ = geo_io.to_wgs84_image(np.where(ss.T["inside"].reshape(ss.T["shape"]),
                                                    np.arange(grid.size).reshape(ss.T["shape"]), np.nan),
                                           ss.tr, ss.crs)
            ok = np.isfinite(img)
            flat = rgba.reshape(-1, 4)
            idx = np.where(ok, img, 0).astype(np.int64)
            img_rgba = flat[idx]
            img_rgba[~ok] = 0
            m = base_map()
            add_image(m, img_rgba, "Land cover")
            add_boundary(m)
            add_streams(m, show=False)
            m.get_root().html.add_child(legend_box([(t, BOX(c)) for t, c in leg[:12]]))
            show_map(m, "lcmap", 460)
    elif src == LC_UPLOAD:
        st.caption("Upload your land cover map to continue (any projection; class codes as whole numbers).")

    st.markdown("#### 2. Rainfall for sheet flow")
    st.markdown("Sheet flow (NEH 630 Ch. 15, eq. 15-8; TR-55, 1986) needs the **2-year, 24-hour rainfall P2**: the "
                "24-hour rainfall depth that is reached or exceeded, on average, once every 2 years at your site. There "
                "is no general value. It must come from rainfall records for your catchment.")
    rainfall_guide()
    c = st.columns([1, 1])
    num("2-year 24-hour rainfall P2 (mm) — required", "p2_mm", 1.0, 2000.0, None, 5.0, placeholder="Enter a value",
        container=c[0])
    sel("Where does this value come from?", "p2_source", P2_SOURCES, P2_SOURCES[0], container=c[1])

    st.markdown("#### 3. Channels")
    st.markdown("In channels the speed comes from **Manning's equation**, V = R^(2/3) S^(1/2) / n, at **bankfull** "
                "flow (NEH 630 Ch. 15). R is taken as the bankfull mean depth, which is fair for channels much wider "
                "than they are deep (Chow, 1959). Depth grows downstream with drainage area A as a regional curve "
                "(Dunne and Leopold, 1978): **depth = d(outlet) × (A / A outlet)^b**. These values depend on your "
                "river, so each one below says how to get it and asks the questions that decide it.")

    st.markdown("##### a. Bankfull mean depth at the outlet")
    depth_guide()
    c = st.columns([1, 1])
    num("Bankfull mean depth at the outlet (m) — required", "depth_out", 0.05, 50.0, None, 0.1,
        container=c[0], placeholder="Enter a value")
    sel("Where does this value come from?", "depth_source", DEPTH_SOURCES, DEPTH_SOURCES[0], container=c[1])

    st.markdown("##### b. How fast depth grows downstream (exponent b)")
    exponent_guide()
    c = st.columns([1, 1])
    num("Regional curve exponent b", "depth_exp", 0.1, 0.6, 0.30, 0.01, container=c[0],
        help="depth ∝ (drainage area)^b. Published regional curves: about 0.3 to 0.42.")
    sel("Where does this value come from?", "exp_source", EXP_SOURCES, EXP_SOURCES[0], container=c[1])

    st.markdown("##### c. Manning's n of the channels")
    manning_guide()
    c = st.columns([1, 1])
    num("Manning's n of the channels", "channel_n", 0.020, 0.150, 0.040, 0.005, "%.3f", container=c[0])
    sel("Where does this value come from?", "n_source", N_SOURCES, N_SOURCES[0], container=c[1])

    st.markdown("##### d. Where channels start")
    start_guide()
    c = st.columns(2)
    num("Channels start at an upstream area of (km²)", "channel_km2", 0.01, 100.0, 0.5, 0.05, container=c[0],
        help="Check against the satellite image or toposheet: the drawn streams should match real channels.")
    num("Minimum slope (m/m)", "min_slope", 0.00001, 0.01, 0.0005, 0.0001, "%.5f", container=c[1],
        help="A numerical floor: a zero slope would give an infinite travel time. Tested in the sensitivity check.")
    if ss.get("start_checked") is None:
        st.caption("After computing the results, open the travel time map, switch the background to **Satellite**, "
                   "and check that the blue streams start where real channels start. If not, come back and change "
                   "this value.")

    miss = settings_ok()
    if miss:
        st.warning("Still needed before the results: " + ", ".join(miss) + ".")
    nav_buttons("Compute the results  →", next_ok=not miss)


# ---------------------------------------------------------------------------
# STEP 3: Results
# ---------------------------------------------------------------------------
def travel_kwargs(shift=0, **over):
    k, n, water = lc_params(shift)
    kw = dict(overland_k=k, sheet_n=n, water=water, p2_mm=float(P("p2_mm")),
              channel_km2=float(P("channel_km2")), channel_n=float(P("channel_n")),
              depth_out_m=float(P("depth_out")), depth_exp=float(P("depth_exp")),
              min_slope=float(P("min_slope")))
    kw.update(over)
    return kw


def settings_key():
    lt = ss.lc_table.to_json() if ss.get("lc_table") is not None and P("lc_source") != LC_ONE else P("single_type")
    return (P("lc_source"), lt, P("p2_mm"), P("channel_km2"), P("channel_n"), P("depth_out"), P("depth_exp"),
            P("min_slope"), id(ss.T))


def get_R():
    key = settings_key()
    if ss.get("R_key") != key or "R" not in ss:
        R = tc_core.travel(ss.T, **travel_kwargs())
        shp = ss.T["shape"]
        th = R["travel_h"].reshape(shp)
        ins = ss.T["inside"].reshape(shp)
        tt_img, _ = geo_io.to_wgs84_image(geo_io.smooth_in_mask(th, ins, 1.5), ss.tr, ss.crs)
        v_img, _ = geo_io.to_wgs84_image(R["vel"].reshape(shp), ss.tr, ss.crs)
        sub_tc = np.zeros(int(ss.T["sub"].max()) + 1)
        for s_ in R["subbasins"]:
            sub_tc[s_["id"]] = s_["tc_velocity_h"]
        sub_grid = np.where(ss.T["sub"] > 0, sub_tc[ss.T["sub"]], np.nan).reshape(shp)
        sub_img, _ = geo_io.to_wgs84_image(sub_grid, ss.tr, ss.crs)
        ss.R, ss.R_key = R, key
        ss.R_extra = dict(tt_img=tt_img, v_img=v_img, sub_img=sub_img, iso={})
        ss.pop("sens", None)
    return ss.R


# Isochrone spacing: a display choice, not part of the method
ISO_STEPS = [5 / 60, 10 / 60, 15 / 60, 20 / 60, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 48]


def iso_choices(tc):
    """Spacings giving between 3 and 20 isochrones, and the automatic one (about 8)."""
    ok = [s_ for s_ in ISO_STEPS if 3 <= tc / s_ <= 20] or [tc_core.nice_step(tc / 8)]
    auto = min(ok, key=lambda s_: abs(tc / s_ - 8))
    return ok, auto


def iso_step(R):
    tc = R["basin"]["tc_velocity_h"]
    ok, auto = iso_choices(tc)
    v = P("iso_step")
    return auto if v == "Automatic" or v not in ok else v


def iso_layers(R, step):
    """Isochrone lines and labels for one spacing (cached per spacing)."""
    cache = ss.R_extra["iso"]
    if step not in cache:
        shp = ss.T["shape"]
        lines = geo_io.isochrone_lines(R["travel_h"].reshape(shp), ss.T["inside"].reshape(shp), ss.tr, ss.crs,
                                       step, R["basin"]["tc_velocity_h"], ss.T["dx"])
        cache[step] = (lines, geo_io.label_points(lines, "Travel time (h)"))
    return cache[step]


def label_every(R, step):
    return 2 if R["basin"]["tc_velocity_h"] / step > 9 else 1


def basin_table(R):
    bm = tc_formulas.all_methods(R["basin"])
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
        rows.append({
            "Subbasin": s["id"], "Area (km2)": round(s["area_km2"], 2),
            "Tc, velocity method (h)": round(s["tc_velocity_h"], 3),
            "Longest flow path (km)": round(s["length_m"] / 1000, 2), "Elevation drop (m)": round(s["drop_m"], 1),
            "Mean land slope (percent)": round(s["mean_slope"] * 100, 1),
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
    return df


def sensitivity(R):
    """One setting at a time, each over a range from the literature (or, for the
    user's own measurements, a stated uncertainty)."""
    base = R["basin"]["tc_velocity_h"]
    d0 = float(P("depth_out"))
    tests = [
        ("Manning's n of channels", "0.030 to 0.070 (Chow, 1959, natural and mountain streams)",
         dict(channel_n=0.030), dict(channel_n=0.070)),
        ("Bankfull depth at the outlet", f"half to 1.5 times your value ({d0 / 2:g} to {d0 * 1.5:g} m)",
         dict(depth_out_m=d0 / 2), dict(depth_out_m=d0 * 1.5)),
        ("Regional curve exponent b", "0.30 to 0.42 (published regional curves)",
         dict(depth_exp=0.30), dict(depth_exp=0.42)),
        ("Channel start area", "a quarter to 4 times your value", dict(channel_km2=float(P("channel_km2")) / 4),
         dict(channel_km2=float(P("channel_km2")) * 4)),
        ("Land cover to NRCS matching", "every class one type slower / one type faster (Table 15-3)", "slow", "fast"),
        ("2-year 24-hour rainfall", "minus to plus 25 percent", dict(p2_mm=float(P("p2_mm")) * 0.75),
         dict(p2_mm=float(P("p2_mm")) * 1.25)),
        ("Minimum slope", "0.0001 to 0.002", dict(min_slope=0.0001), dict(min_slope=0.002)),
    ]
    rows = []
    for label, rng, lo, hi in tests:
        out = []
        for o in (lo, hi):
            if o in ("slow", "fast"):
                kw = travel_kwargs(shift=-1 if o == "slow" else 1)
            else:
                kw = travel_kwargs(**o)
            out.append(tc_core.travel(ss.T, **kw)["basin"]["tc_velocity_h"])
        rows.append(dict(Setting=label, Range=rng, a=out[0], b=out[1]))
    # DEM cell size twice as coarse
    zc, vc = tc_core.coarsen(ss.z, ss.valid, 2)
    vc = vc & (tc_core.coarsen(ss.valid.astype(float), np.ones_like(ss.valid), 2)[0] >= 0.5)
    nx_ = ss.T["shape"][1]
    o = ss.T["outlet"]
    T2 = tc_core.terrain(zc, vc, ss.T["dx"] * 2, outlet_rc=((o // nx_) // 2, (o % nx_) // 2),
                         snap_m=ss.T["dx"] * 4, subbasin_km2=ss.T["subbasin_km2"])
    kw = travel_kwargs()
    for key in ("overland_k", "sheet_n", "water"):
        v = kw.get(key)
        if isinstance(v, np.ndarray) and v.size == ss.T["inside"].size:
            kw[key] = v.reshape(ss.T["shape"])[: T2["shape"][0] * 2: 2, : T2["shape"][1] * 2: 2].ravel()
    t2 = tc_core.travel(T2, **kw)["basin"]["tc_velocity_h"]
    rows.append(dict(Setting="DEM cell size", Range=f"{ss.T['dx']:.0f} m to {ss.T['dx'] * 2:.0f} m", a=t2, b=t2))
    df = pd.DataFrame(rows)
    df["Tc low setting (h)"] = df["a"].round(3)
    df["Tc high setting (h)"] = df["b"].round(3)
    df["Change low (percent)"] = ((df["a"] / base - 1) * 100).round(1)
    df["Change high (percent)"] = ((df["b"] / base - 1) * 100).round(1)
    return df.drop(columns=["a", "b"]), base


def warnings_panel(R):
    if R["fast_channel_share"] > 0.01:
        st.warning(f"{R['fast_channel_share'] * 100:.1f} percent of channel cells flow faster than 5 m/s (fastest "
                   f"{R['v_channel_max']:.1f} m/s). Natural rivers rarely do. Check the outlet depth and Manning's n.")
    if R["floored_share"] > 0.05:
        st.warning(f"{R['floored_share'] * 100:.1f} percent of cells are flatter than the minimum slope and use the "
                   "minimum. Their travel time depends on that setting (see the sensitivity check).")
    if R["water_share"] > 0.02:
        st.warning(f"Water bodies cover {R['water_share'] * 100:.1f} percent of the catchment and are treated as "
                   "channels; reservoir storage is not represented, so Tc may be too short.")
    if ss.checks["natural_share"] < 0.95:
        st.warning(f"{100 - ss.checks['natural_share'] * 100:.0f} percent of your boundary drains elsewhere on this "
                   "DEM and is left out of the results (see step 1).")


VIEWS = ["Travel time", "Flow speed", "Subbasins", "Formula check", "Sensitivity", "Downloads", "Method"]


def add_isochrones(m, R, step):
    lines, labels = iso_layers(R, step)
    if not len(lines):
        return
    every = label_every(R, step)
    major = lambda lv: int(round(lv / step)) % every == 0
    fg = folium.FeatureGroup(name="Isochrones")
    g = lines.to_crs(4326)
    g["major"] = [major(v) for v in g["Travel time (h)"]]
    g["Label"] = [fmt_h(v) for v in g["Travel time (h)"]]
    folium.GeoJson(g, interactive=False, style_function=lambda f: dict(
        color="#ffffff", weight=4.2 if f["properties"]["major"] else 3.0, opacity=0.85)).add_to(fg)
    folium.GeoJson(g, style_function=lambda f: dict(
        color=ISOLINE, weight=1.9 if f["properties"]["major"] else 0.9, opacity=1 if f["properties"]["major"] else 0.8),
        highlight_function=lambda f: dict(weight=3.5, color="#000000"),
        tooltip=folium.GeoJsonTooltip(["Label"], aliases=["Isochrone"])).add_to(fg)
    for _, r in labels.to_crs(4326).iterrows():
        lv = r["Travel time (h)"]
        if not major(lv):
            continue
        ang = -float(r.get("Angle", 0) or 0)
        folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
            html=f'<div style="transform:translate(-50%,-50%) rotate({ang:.0f}deg);width:max-content">'
                 f'<span style="{PILL}">{fmt_h(lv)}</span></div>', icon_size=(0, 0), icon_anchor=(0, 0))).add_to(fg)
    fg.add_to(m)


def view_travel_time(R):
    T, b = ss.T, R["basin"]
    ok, auto = iso_choices(b["tc_velocity_h"])
    c1, c2 = st.columns([1, 2.2])
    opts = ["Automatic"] + ok
    sel("Isochrone spacing", "iso_step", opts, "Automatic", container=c1,
        fmt=lambda v: f"Automatic ({fmt_h(auto)})" if v == "Automatic" else fmt_h(v),
        help="How far apart in time the isochrones (lines of equal travel time) are drawn. A display choice only: "
             "it does not change Tc. Automatic gives about 8 lines.")
    step = iso_step(R)
    every = label_every(R, step)
    lab = (f"Thick, labelled lines every {fmt_h(step * every)}." if every > 1 else "Every line is labelled.")
    c2.markdown(f"<div class='hint' style='padding-top:2.1rem'>Isochrones every <b>{fmt_h(step)}</b>. Each colour band "
                f"is the area whose water reaches the outlet within that time step. {lab}</div>", unsafe_allow_html=True)
    edges = tt_edges(R, step)
    cols_ = geo_io.ramp(TT_ANCHORS, len(edges) - 1)
    m = base_map()
    add_image(m, geo_io.stepped_rgba(ss.R_extra["tt_img"], edges, cols_, 0.8), "Travel time to outlet")
    add_isochrones(m, R, step)
    add_boundary(m)
    add_streams(m)
    add_line(m, b["slow_path"], "Slowest flow path (sets Tc)", PATH)
    add_outlet(m)
    StepColormap(cols_, index=edges, vmin=0, vmax=edges[-1], caption="Travel time to the outlet (hours)").add_to(m)
    m.get_root().html.add_child(legend_box([
        ("Isochrone", LINE(ISOLINE, False, 2)), ("Stream", LINE(STREAM)), ("Slowest flow path (sets Tc)", LINE(PATH)),
        ("Your boundary", LINE(BOUNDARY, True)), ("Outlet", DOT(TEXT))]))
    show_map(m, f"tt_{step}", 640)
    st.caption("Light colours reach the outlet first, dark blue last. Bands and lines are lightly smoothed for display "
               "(1.5 cells); Tc and all downloads use the unsmoothed values. Layers can be switched on and off at the "
               "top right of the map.")
    ta = R["time_area"]
    fig = go.Figure()
    fig.add_scatter(x=ta["time_h"], y=ta["cum_km2"] / T["area_km2"] * 100, mode="lines",
                    line=dict(color=SERIES_1, width=2), fill="tozeroy", fillcolor="rgba(37,125,224,0.10)",
                    name="Area reaching the outlet", hovertemplate="%{x:.2f} h: %{y:.1f} %<extra></extra>")
    style_fig(fig, "Time–area curve: share of the catchment reaching the outlet within a given time",
              "Travel time (hours)", "Area (percent)", 320, False)
    fig.update_yaxes(range=[0, 101])
    fig.update_xaxes(range=[0, b["tc_velocity_h"] * 1.02])
    st.plotly_chart(fig, width="stretch")


def view_speed(R):
    T = ss.T
    edges = vel_edges(R)
    cols_ = geo_io.ramp(VEL_ANCHORS, len(edges) - 1)
    m = base_map()
    add_image(m, geo_io.stepped_rgba(ss.R_extra["v_img"], edges, cols_, 0.82), "Flow speed")
    add_boundary(m)
    add_streams(m, show=False)
    add_outlet(m)
    StepColormap(cols_, index=edges, vmin=edges[0], vmax=edges[-1], caption="Flow speed (m/s)").add_to(m)
    m.get_root().html.add_child(legend_box([("Your boundary", LINE(BOUNDARY, True)), ("Outlet", DOT(TEXT))]))
    show_map(m, "vel", 620)
    v = R["vel"][T["inside"]]
    ch = R["channel"][T["inside"]]
    q = lambda a: np.round(np.quantile(a, [0.05, 0.5, 0.95]), 3) if a.size else [np.nan] * 3
    st.dataframe(pd.DataFrame({
        "Flow type": ["Overland (sheet and shallow concentrated)", "Channel"],
        "Share of catchment (percent)": [round((1 - ch.mean()) * 100, 1), round(ch.mean() * 100, 1)],
        "Speed, 5th percentile (m/s)": [q(v[~ch])[0], q(v[ch])[0]],
        "Speed, median (m/s)": [q(v[~ch])[1], q(v[ch])[1]],
        "Speed, 95th percentile (m/s)": [q(v[~ch])[2], q(v[ch])[2]],
    }), hide_index=True, width="stretch")
    st.caption("Speeds are shown as computed; none are capped. Overland speed is k √S (NEH 630 Table 15-3); channel "
               "speed is Manning's equation at bankfull. The median sheet flow time on ridge cells is "
               f"{R['sheet_h_median'] * 60:.1f} min.")


def view_subbasins(R):
    sdf = subbasin_table(R)
    tmax = max(sdf["Tc, velocity method (h)"].max(), 1e-6)
    step = tc_core.nice_step(tmax / 7)
    edges = [round(i * step, 6) for i in range(int(np.ceil(tmax / step - 1e-9)) + 1)]
    cols_ = geo_io.ramp(TT_ANCHORS, max(len(edges) - 1, 1))
    m = base_map()
    add_image(m, geo_io.stepped_rgba(ss.R_extra["sub_img"], edges, cols_, 0.75), "Subbasin Tc")
    subs = ss.TL["subbasins"][["Subbasin", "geometry"]].to_crs(4326).merge(sdf, on="Subbasin", how="left")
    fg = folium.FeatureGroup(name="Subbasins")
    folium.GeoJson(subs, style_function=lambda f: dict(color=SUBLINE, weight=1.8, fillOpacity=0.0),
                   highlight_function=lambda f: dict(weight=3.5, fillColor="#ffffff", fillOpacity=0.25),
                   tooltip=folium.GeoJsonTooltip(
                       ["Subbasin", "Area (km2)", "Tc, velocity method (h)", "Drains to"],
                       aliases=["Subbasin", "Area (km²)", "Tc (h)", "Drains to"])).add_to(fg)
    tcs = dict(zip(sdf["Subbasin"], sdf["Tc, velocity method (h)"]))
    for _, r in ss.TL["subbasin_labels"].to_crs(4326).iterrows():
        sid = int(r["Subbasin"])
        folium.Marker([r.geometry.y, r.geometry.x], icon=folium.DivIcon(
            html=f'<div style="transform:translate(-50%,-50%);width:max-content"><span style="{BADGE}">{sid}'
                 f'<span style="font-weight:500"> · {tcs.get(sid, 0):.2f} h</span></span></div>',
            icon_size=(0, 0), icon_anchor=(0, 0))).add_to(fg)
    fg.add_to(m)
    add_boundary(m)
    add_streams(m)
    add_outlet(m)
    StepColormap(cols_, index=edges, vmin=0, vmax=edges[-1], caption="Subbasin Tc (hours)").add_to(m)
    show_map(m, "subs", 620)
    st.caption("Each subbasin is coloured by its own Tc: the largest travel time to its own outlet, where it joins the "
               "next subbasin. Labels: subbasin number · Tc. Hover over a subbasin for details.")
    st.dataframe(sdf, hide_index=True, width="stretch")


def view_formulas(R):
    bt = basin_table(R)
    st.markdown("The empirical formulas use only the longest flow path (length, drop, slope) and the area. Each was "
                "fitted on a particular kind of catchment, so they disagree, often by a factor of several (Grimaldi et "
                "al., 2012). They are a cross-check, not alternatives to the map.")
    order = bt.sort_values("Tc (hours)")
    mine = order["Method"].str.startswith("Velocity")
    ok = (order["Range check"] == "Within tested range") & ~mine
    out = ~ok & ~mine
    fig = go.Figure()
    for msk, name, col in ((mine, "This map (velocity method)", "#0b3d91"), (ok, "Formula, within its tested range",
                                                                               SERIES_1),
                           (out, "Formula, outside its tested range or no range published", SERIES_1_LIGHT)):
        fig.add_bar(y=order["Method"][msk], x=order["Tc (hours)"][msk], orientation="h", name=name,
                    marker=dict(color=col, cornerradius=4), text=[f"{v:.2f} h" for v in order["Tc (hours)"][msk]],
                    textposition="outside", hovertemplate="%{y}: %{x:.2f} h<extra></extra>")
    style_fig(fig, "Tc of the whole catchment", "Tc (hours)", "", 340)
    fig.update_layout(barmode="overlay", bargap=0.35,
                      yaxis=dict(categoryorder="array", categoryarray=list(order["Method"])))
    fig.update_xaxes(range=[0, order["Tc (hours)"].max() * 1.18])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(bt, hide_index=True, width="stretch")


def view_sensitivity(R):
    st.markdown("Each setting is changed on its own across a range taken from the literature (or, for your own "
                "measurements, a stated uncertainty), and Tc is recomputed. The longest bars show which inputs "
                "deserve the most care.")
    if st.button("Run the sensitivity check", type="primary"):
        with st.spinner("Recomputing Tc for each setting..."):
            ss.sens = sensitivity(R)
    if ss.get("sens") is None:
        return
    df, base = ss.sens
    lo = df[["Change low (percent)", "Change high (percent)"]].min(axis=1)
    hi = df[["Change low (percent)", "Change high (percent)"]].max(axis=1)
    d = df.assign(lo=lo, hi=hi, span=hi - lo).sort_values("span")
    fig = go.Figure()
    fig.add_bar(y=d["Setting"], x=d["span"].clip(lower=0.3), base=d["lo"], orientation="h",
                marker=dict(color=SERIES_1, cornerradius=4), customdata=np.stack([d["Range"], d["lo"], d["hi"]], 1),
                hovertemplate="%{y}<br>%{customdata[0]}<br>%{customdata[1]:.1f} to %{customdata[2]:.1f} percent"
                              "<extra></extra>")
    fig.add_vline(x=0, line_color="#888", line_width=1)
    style_fig(fig, f"Change in Tc from {base:.2f} h when each setting is varied", "Change in Tc (percent)", "", 400,
              False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df, hide_index=True, width="stretch")


def step3():
    R = get_R()
    T = ss.T
    b = R["basin"]
    st.subheader("Step 3. Travel time and time of concentration")
    sp = b["split_h"]
    c = st.columns(5)
    c[0].metric("Tc, velocity method", f"{b['tc_velocity_h']:.2f} h", border=True,
                help="The largest travel time from any point to the outlet.")
    c[1].metric("Catchment area", f"{T['area_km2']:,.2f} km²", border=True)
    c[2].metric("Longest flow path", f"{b['length_m'] / 1000:.2f} km", border=True)
    c[3].metric("Mean overland speed", f"{R['v_overland_mean']:.2f} m/s", border=True)
    c[4].metric("Mean channel speed", f"{R['v_channel_mean']:.2f} m/s", border=True)
    tot = max(sum(sp.values()), 1e-9)
    st.caption(f"Along the slowest path: sheet flow {sp['sheet'] * 60:.0f} min ({sp['sheet'] / tot * 100:.0f} %), "
               f"shallow concentrated flow {sp['shallow']:.2f} h ({sp['shallow'] / tot * 100:.0f} %), "
               f"channel flow {sp['channel']:.2f} h ({sp['channel'] / tot * 100:.0f} %).")
    warnings_panel(R)

    # One view at a time (not tabs): a map drawn inside a hidden tab gets the wrong size and zoom.
    c1, c2 = st.columns([3, 2])
    key = _seed("view", "Travel time", VIEWS)
    view = c1.segmented_control("Show", VIEWS, key=key, label_visibility="collapsed") or "Travel time"
    _keep("view", view)
    if view in ("Travel time", "Flow speed", "Subbasins"):
        with c2:
            st.markdown("<div class='hint'>Background map</div>", unsafe_allow_html=True)
            base_choice()
    st.write("")
    {"Travel time": view_travel_time, "Flow speed": view_speed, "Subbasins": view_subbasins,
     "Formula check": view_formulas, "Sensitivity": view_sensitivity, "Downloads": downloads,
     "Method": lambda R_: st.markdown(open(os.path.join(APP_DIR, "help.md"), encoding="utf-8").read())}[view](R)

    nav_buttons(None)
    if st.button("Start again with a new catchment"):
        for k in list(ss.keys()):
            if not k.startswith(("p_", "w_base", "theme")):
                del ss[k]
        st.rerun()


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def settings_table(R):
    T = ss.T
    rows = [
        ("Catchment boundary", ss.get("boundary_name", "Sample") if P("src") == SRC_UPLOAD else "Sample (DEM's own catchment)", "User input"),
        ("DEM", ss.checks["dem_source"], "User input" if ss.checks["dem_source"] == "Your DEM" else
         "Copernicus GLO-30 (ESA); fallback"),
        ("DEM cell size (m)", T["dx"], "Processing choice"),
        ("UTM zone (EPSG)", ss.epsg, ""),
        ("Catchment area (km2)", round(T["area_km2"], 3), ""),
        ("Share of boundary draining to the outlet (percent)", round(ss.checks["natural_share"] * 100, 2),
         "Check: DEM clipped to boundary, Priority-Flood (Barnes et al., 2014) and D8; the rest is left out"),
        ("Land cover source", P("lc_source") if P("lc_source") != LC_ONE else f"Single type: {P('single_type')}",
         "User input" if P("lc_source") == LC_UPLOAD else ("ESA WorldCover 2021 v200 (Zanaga et al., 2022)"
                                                            if P("lc_source") == LC_WC else "User choice")),
        ("Overland flow", "V = k S^0.5, k by NRCS flow type", "NEH 630 Ch. 15, Table 15-3 (USDA-NRCS, 2010)"),
        ("Sheet flow", "Tt = 0.007 (n L)^0.8 / (P2^0.5 S^0.4), L up to 100 ft", "NEH 630 Ch. 15, eq. 15-8; TR-55 (1986)"),
        ("2-year 24-hour rainfall P2 (mm)", P("p2_mm"), f"User input: {P('p2_source')}"),
        ("Channel flow", "Manning, V = R^(2/3) S^(1/2) / n at bankfull", "NEH 630 Ch. 15; Chow (1959)"),
        ("Bankfull mean depth at the outlet (m)", P("depth_out"), f"User input: {P('depth_source')}"),
        ("Regional curve exponent b", P("depth_exp"), f"{P('exp_source')} (regional curves: Dunne and Leopold, 1978)"),
        ("Manning's n of channels", P("channel_n"), P("n_source")),
        ("Channel start area (km2)", P("channel_km2"), "User choice, checked against imagery (NEH 630 Ch. 15)"),
        ("Isochrone spacing (h)", round(iso_step(R), 4), "Display choice only; does not change Tc"),
        ("Minimum slope (m/m)", P("min_slope"), "Numerical floor; tested in sensitivity check"),
        ("Channel slope", "Drop over about 1 km downstream on the filled DEM", "Processing choice"),
        ("Tc, velocity method (h)", round(R["basin"]["tc_velocity_h"], 4), "Result"),
        ("Run on", datetime.now().strftime("%Y-%m-%d %H:%M"), ""),
    ]
    return pd.DataFrame(rows, columns=["Setting", "Value", "Source"]).astype({"Value": str})


def png_maps(R):
    T = ss.T
    shp = T["shape"]
    o = ss.TL["outlets"]
    r = o[o["Main"]].iloc[0]
    oxy = (r.geometry.x, r.geometry.y)
    step = iso_step(R)
    edges = tt_edges(R, step)
    lines, labels = iso_layers(R, step)
    tt = figures.travel_time_png(
        ss.z, ss.valid, T["inside"].reshape(shp), R["travel_h"].reshape(shp), ss.tr, edges,
        geo_io.ramp(TT_ANCHORS, len(edges) - 1), ss.TL["streams"], ss.TL["basin"], oxy,
        geo_io.path_line(R["basin"]["slow_path"], shp, ss.tr), T["area_km2"], R["basin"]["tc_velocity_h"], ss.epsg,
        iso_lines=lines, iso_labels=labels, label_every=label_every(R, step))
    tcs = {s_["id"]: s_["tc_velocity_h"] for s_ in R["subbasins"]}
    tmax = max(tcs.values())
    st_ = tc_core.nice_step(tmax / 7)
    e2 = [round(i * st_, 6) for i in range(int(np.ceil(tmax / st_ - 1e-9)) + 1)]
    sb = figures.subbasin_png(ss.z, ss.valid, T["sub"].reshape(shp), ss.tr, ss.TL["subbasins"],
                              ss.TL["subbasin_labels"], tcs, e2, geo_io.ramp(TT_ANCHORS, max(len(e2) - 1, 1)),
                              ss.TL["streams"], ss.TL["basin"], oxy, ss.epsg)
    return tt, sb


def downloads(R):
    dl_key = (ss.R_key, iso_step(R), ss.get("sens") is not None)
    if st.button("Prepare the download files", type="primary"):
        with st.spinner("Preparing files (maps are drawn at print quality, this takes a few seconds)..."):
            files_ = make_files(R)
            ss.dl = (dl_key, files_, zip_files(files_))
    if ss.get("dl") is None or ss.dl[0] != dl_key:
        st.caption("Builds an Excel workbook (results, settings and sources), GeoTIFFs, map layers and two PNG maps. "
                   "Run the sensitivity check first to include it.")
        return
    files = ss.dl[1]
    st.download_button("Download everything (zip)", ss.dl[2],
                       "Spatial Tc results.zip", type="primary", width="stretch")
    cols_ = st.columns(3)
    for i, (k_, v) in enumerate(files.items()):
        cols_[i % 3].download_button(k_, v, k_, width="stretch", key=f"dl_{i}")
    c1, c2 = st.columns(2)
    c1.image(files["Travel time map.png"], caption="Travel time map")
    c2.image(files["Subbasin Tc map.png"], caption="Subbasin Tc map")
    st.caption("GeoTIFFs and shapefiles are in the local UTM zone; GeoJSON layers are in latitude and longitude.")


def zip_files(files):
    allbuf = io.BytesIO()
    with zipfile.ZipFile(allbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for k_, v in files.items():
            z.writestr(k_, v)
    return allbuf.getvalue()


def make_files(R):
    T = ss.T
    shp = T["shape"]
    ins = T["inside"].reshape(shp)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        settings_table(R).to_excel(xw, sheet_name="Settings and sources", index=False)
        basin_table(R).to_excel(xw, sheet_name="Whole catchment", index=False)
        subbasin_table(R).to_excel(xw, sheet_name="Subbasins", index=False)
        time_area_table(R).to_excel(xw, sheet_name="Time-area curve", index=False)
        if ss.get("lc_grid") is not None and P("lc_source") != LC_ONE:
            landcover.shares(ss.lc_grid, T["inside"], ss.lc_table).to_excel(xw, sheet_name="Land cover", index=False)
        if ss.get("sens") is not None:
            ss.sens[0].to_excel(xw, sheet_name="Sensitivity", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)
            ws.freeze_panes = "A2"
    layers = dict(ss.TL)
    layers.pop("subbasin_labels", None)
    layers.pop("flow_paths", None)
    step = iso_step(R)
    layers["isochrone_lines"] = iso_layers(R, step)[0]
    layers["isochrone_bands"] = geo_io.isochrone_bands(R["travel_h"].reshape(shp), ins, ss.tr, ss.crs,
                                                       step, T["dx"])
    sl = geo_io.path_line(R["basin"]["slow_path"], shp, ss.tr)
    if sl is not None:
        layers["slowest_flow_path"] = gpd.GeoDataFrame({"Name": ["Slowest flow path"]}, geometry=[sl], crs=ss.crs)
    layers["subbasins"] = layers["subbasins"].merge(
        subbasin_table(R)[["Subbasin", "Tc, velocity method (h)", "Drains to"]], on="Subbasin", how="left")
    tt_png, sb_png = png_maps(R)
    k, _, _ = lc_params()
    k_grid = np.broadcast_to(np.asarray(k, float), T["inside"].shape).reshape(shp)
    files = {
        "Spatial Tc results.xlsx": buf.getvalue(),
        "Travel time to outlet (hours).tif": geo_io.geotiff_bytes(np.where(ins, R["travel_h"].reshape(shp), np.nan), ss.tr, ss.crs),
        "Flow speed (m per s).tif": geo_io.geotiff_bytes(np.where(ins, R["vel"].reshape(shp), np.nan), ss.tr, ss.crs),
        "Overland coefficient k (m per s).tif": geo_io.geotiff_bytes(np.where(ins & ~R["channel"].reshape(shp), k_grid, np.nan), ss.tr, ss.crs),
        "DEM used (m).tif": geo_io.geotiff_bytes(np.where(ss.valid, ss.z, np.nan), ss.tr, ss.crs),
        "Map layers (GeoJSON).zip": geo_io.zip_layers(layers, "geojson"),
        "Map layers (shapefiles).zip": geo_io.zip_layers(layers, "shp"),
        "Travel time map.png": tt_png,
        "Subbasin Tc map.png": sb_png,
    }
    return files


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if ss.step > 1 and "T" not in ss:
    ss.step, ss.maxstep = 1, 1
if ss.step == 3 and settings_ok():
    ss.step = 2
try:
    {1: step1, 2: step2, 3: step3}[ss.step]()
except Exception as e:
    st.error(f"Something went wrong in this step: {e}")
    st.exception(e)
