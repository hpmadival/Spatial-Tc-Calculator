"""
Spatial Time of Concentration Calculator
=======================================
A Streamlit app that maps travel time to the outlet for every cell of a catchment,
draws isochrones, splits the catchment into subbasins, and compares the
velocity-based Tc with common empirical formulas.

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
from branca.colormap import LinearColormap
from rasterio import features
from streamlit_folium import st_folium

import geo_io
import tc_core
import tc_formulas

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DEM = os.path.join(APP_DIR, "sample_data", "sample_dem.tif")

# Sequential blue ramp (light to dark) and a second sequential hue for velocity
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGES = ["#fde3d1", "#fbc29f", "#f89c68", "#f47230", "#d3561a", "#a8410f", "#7a2e08"]
SERIES_BLUE = "#257de0"
SERIES_BLUE_LIGHT = "#84b9f3"
PATH_COLOUR = "#6a4ce2"
TEXT = "#191919"
TEXT_2 = "#666666"

st.set_page_config(page_title="Spatial Tc Calculator", page_icon="⏱️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem;}
    div[data-testid="stMetricValue"] {font-size: 1.55rem;}
    .small-note {color: #666; font-size: 0.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session defaults
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("lat", 14.2800)
ss.setdefault("lon", 74.7900)
if "pending_click" in ss:
    ss["lat"], ss["lon"] = ss.pop("pending_click")

# ---------------------------------------------------------------------------
# Sidebar: inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Catchment")
    mode = st.radio(
        "How do you want to define the catchment?",
        ["Click an outlet on the map", "Upload a catchment boundary", "Try the sample DEM"],
        help="Outlet: the app traces everything that drains to that point. "
             "Boundary: the app uses your polygon as it is and finds the outlet inside it.",
    )

    boundary_file = None
    if mode == "Click an outlet on the map":
        c1, c2 = st.columns(2)
        c1.number_input("Outlet latitude", key="lat", format="%.5f", step=0.001)
        c2.number_input("Outlet longitude", key="lon", format="%.5f", step=0.001)
        st.caption("Click the river on the map to set the outlet, or type the coordinates.")
        snap_m = st.slider("Snap outlet to the biggest stream within (m)", 0, 1000, 300, 50,
                           help="Clicked points are rarely exactly on the DEM stream, so the outlet is moved "
                                "to the cell with the largest upstream area within this distance.")
    elif mode == "Upload a catchment boundary":
        boundary_file = st.file_uploader("Catchment boundary", type=["zip", "geojson", "json", "gpkg", "kml"],
                                         help="A zipped shapefile (.zip with .shp, .shx, .dbf, .prj), GeoJSON, GeoPackage or KML.")
        snap_m = 0
    else:
        st.caption("Made-up test terrain, only for trying the app. It does not match the base map underneath.")
        snap_m = 0

    if mode != "Try the sample DEM":
        st.header("2. DEM")
        dem_mode = st.radio("Elevation data", ["Download Copernicus 30 m automatically", "Upload my own DEM (GeoTIFF)"])
        dem_file = None
        if dem_mode.startswith("Upload"):
            dem_file = st.file_uploader("DEM GeoTIFF", type=["tif", "tiff"])
        half_km = 20
        if mode == "Click an outlet on the map" and dem_mode.startswith("Download"):
            half_km = st.slider("Search area around the outlet (km each way)", 5, 80, 20, 5,
                                help="The DEM is downloaded for a square around the outlet. "
                                     "If the catchment touches the edge, make this bigger.")
        resolution = st.selectbox("Processing resolution", ["Automatic", "30", "60", "90"],
                                  help="Automatic uses 30 m when the area is small enough and coarser cells for big areas.")
    else:
        dem_mode, dem_file, half_km, resolution = "Sample", None, 0, "30"

    st.header("3. Settings")
    with st.expander("Stream network and subbasins", expanded=False):
        channel_km2 = st.number_input("Channel starts at upstream area of (km2)", 0.05, 50.0, 0.5, 0.05,
                                      help="Cells with less upstream area than this are treated as overland flow.")
        subbasin_km2 = st.number_input("Subbasin size: split at streams draining (km2), 0 = automatic", 0.0, 100000.0, 0.0, 1.0,
                                       help="Each stream junction on streams bigger than this becomes a subbasin outlet. "
                                            "Automatic gives roughly 10 to 20 subbasins.")
        n_bands = st.slider("Number of isochrone bands (approximate)", 5, 20, 10)
    with st.expander("Flow speed (velocity method)", expanded=False):
        land = st.selectbox("Main land cover (overland flow)", list(tc_core.LAND_COVER_K.keys()), index=2,
                            help="Sets k in the NRCS overland velocity relation V = k times the square root of slope.")
        channel_n = st.number_input("Manning's n for channels", 0.015, 0.15, 0.035, 0.005, format="%.3f")
        depth_a = st.number_input("Channel hydraulic radius at 1 km2 (m)", 0.05, 2.0, 0.2, 0.05,
                                  help="Flow depth grows with upstream area: R = this value times area to the power below.")
        depth_b = st.number_input("Growth power of hydraulic radius with area", 0.1, 0.6, 0.3, 0.05)
    with st.expander("Formula inputs", expanded=False):
        cn = st.number_input("Curve number (SCS lag)", 30, 98, 70)
        runoff_c = st.number_input("Runoff coefficient C (FAA)", 0.05, 0.95, 0.30, 0.05)
        kerby_n = st.number_input("Kerby retardance N", 0.02, 0.8, 0.4, 0.02,
                                  help="0.02 smooth pavement, 0.1 poor grass, 0.4 average grass, 0.6 deciduous forest, 0.8 dense forest.")
    run = st.button("Run analysis", type="primary", width="stretch")

opts = dict(cn=cn, runoff_c=runoff_c, kerby_n=kerby_n)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Spatial Time of Concentration Calculator")
st.markdown(
    "Maps how long water takes to reach the outlet from **every point** in a catchment, "
    "draws isochrones, works out Tc for the whole basin and each subbasin, and compares it "
    "with common formulas."
)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def load_dem():
    """Return z (UTM grid), transform, crs, epsg, valid mask, outlet (row, col) or None, notes."""
    notes = []
    if mode == "Try the sample DEM":
        with rasterio.open(SAMPLE_DEM) as ds:
            z = ds.read(1).astype("float32")
            z = np.where(z == ds.nodata, np.nan, z)
            return z, ds.transform, ds.crs.to_string(), ds.crs.to_epsg(), np.isfinite(z), None, notes

    boundary = None
    if mode == "Upload a catchment boundary":
        if boundary_file is None:
            raise RuntimeError("Please upload a catchment boundary first.")
        boundary = geo_io.read_boundary(boundary_file.name, boundary_file.getvalue())
        c = boundary.geometry.iloc[0].centroid
        epsg = geo_io.utm_epsg(c.x, c.y)
        b = boundary.to_crs(epsg).total_bounds
        bounds_utm = (b[0] - 1000, b[1] - 1000, b[2] + 1000, b[3] + 1000)
    else:
        epsg = geo_io.utm_epsg(ss.lon, ss.lat)
        bounds_utm = geo_io.bounds_around(ss.lon, ss.lat, half_km, epsg)

    if dem_mode.startswith("Upload"):
        if dem_file is None:
            raise RuntimeError("Please upload a DEM GeoTIFF, or switch to the automatic download.")
        arr, tr0, crs0, nod = geo_io.read_dem_bytes(dem_file.getvalue())
        if mode == "Click an outlet on the map":
            h, w = arr.shape
            db = rasterio.warp.transform_bounds(crs0, f"EPSG:{epsg}", *rasterio.transform.array_bounds(h, w, tr0))
            bounds_utm = db
    else:
        ll = geo_io.utm_to_ll_bounds(bounds_utm, epsg)
        arr, tr0, crs0 = geo_io.fetch_copernicus(ll)
        nod = -9999.0

    res_m, coarse = geo_io.choose_resolution(bounds_utm, resolution)
    if coarse:
        notes.append(f"The area is large, so it was processed at {res_m:.0f} m cells to keep the app fast.")
    z, tr, crs = geo_io.to_utm(arr, tr0, crs0, nod, epsg, bounds_utm, res_m)
    valid = np.isfinite(z)
    outlet_rc = None
    if boundary is not None:
        poly = boundary.to_crs(epsg).geometry.iloc[0]
        inside = features.rasterize([(poly, 1)], out_shape=z.shape, transform=tr, fill=0, dtype="uint8").astype(bool)
        valid &= inside
    else:
        outlet_rc = geo_io.lonlat_to_rc(ss.lon, ss.lat, tr, epsg)
        if not (0 <= outlet_rc[0] < z.shape[0] and 0 <= outlet_rc[1] < z.shape[1]):
            raise RuntimeError("The outlet is outside the DEM.")
    return z, tr, crs, epsg, valid, outlet_rc, notes


def params_for(item, area_km2):
    p = dict(item)
    p["area_km2"] = area_km2
    return p


def run_analysis():
    prog = st.progress(0.0, text="Getting the DEM")
    z, tr, crs, epsg, valid, outlet_rc, notes = load_dem()
    dx = float(tr.a)

    def cb(msg, frac):
        prog.progress(min(0.1 + 0.8 * frac, 0.95), text=msg)

    res = tc_core.analyse(
        z, valid, dx, outlet_rc=outlet_rc, snap_m=float(snap_m),
        channel_km2=float(channel_km2),
        subbasin_km2=float(subbasin_km2) if subbasin_km2 > 0 else None,
        overland_k=tc_core.LAND_COVER_K[land], channel_n=float(channel_n),
        depth_a=float(depth_a), depth_b=float(depth_b), n_bands=int(n_bands), progress=cb,
    )
    if res["basin"]["area_km2"] < 50 * dx * dx / 1e6:
        raise RuntimeError("The traced catchment is tiny. The outlet is probably not on a stream: "
                           "click closer to the river or increase the snap distance.")
    if res["edge_touch"] and mode == "Click an outlet on the map":
        notes.append("The catchment touches the edge of the DEM, so part of it may be cut off. "
                     "Increase the search area and run again.")

    prog.progress(0.95, text="Comparing formulas and preparing maps")
    basin_methods = tc_formulas.all_methods(res["basin"], opts)
    sub_methods = {s["id"]: tc_formulas.all_methods(s, opts) for s in res["subbasins"]}

    table_rows = []
    for s in res["subbasins"]:
        row = {
            "Subbasin": s["id"],
            "Area (km2)": round(s["area_km2"], 2),
            "Longest flow path (km)": round(s["length_m"] / 1000, 2),
            "Elevation drop (m)": round(s["drop_m"], 1),
            "Path slope (m/m)": round(s["slope"], 4),
            "Mean land slope (percent)": round(s["mean_slope"] * 100, 1),
            "Tc velocity method (h)": round(s["tc_velocity_h"], 2),
        }
        for m in sub_methods[s["id"]][1:]:
            row[f"{m['method']} (h)"] = round(m["tc_h"], 2)
        row["Drains to"] = "Basin outlet" if s["drains_to"] == 0 else f"Subbasin {s['drains_to']}"
        table_rows.append(row)

    layers = geo_io.build_layers(res, tr, crs, table_rows)
    tt_img, tt_bounds = geo_io.to_wgs84_image(res["travel_h"], tr, crs)
    vel = np.where(res["inside"], res["velocity"], np.nan)
    v_img, _ = geo_io.to_wgs84_image(vel, tr, crs)

    prog.progress(1.0, text="Done")
    prog.empty()
    ss["result"] = dict(
        res=res, tr=tr, crs=crs, epsg=epsg, notes=notes, basin_methods=basin_methods,
        sub_methods=sub_methods, table_rows=table_rows, layers=layers,
        tt_img=tt_img, tt_bounds=tt_bounds, v_img=v_img, mode=mode,
        settings={
            "Catchment input": mode,
            "DEM": dem_mode if mode != "Try the sample DEM" else "Sample DEM (synthetic)",
            "Cell size (m)": dx,
            "Outlet latitude": ss.lat if mode == "Click an outlet on the map" else "",
            "Outlet longitude": ss.lon if mode == "Click an outlet on the map" else "",
            "Channel threshold (km2)": channel_km2,
            "Subbasin threshold (km2)": round(res["subbasin_km2"], 3),
            "Land cover for overland flow": land,
            "Overland k (m/s)": tc_core.LAND_COVER_K[land],
            "Manning n for channels": channel_n,
            "Hydraulic radius at 1 km2 (m)": depth_a,
            "Hydraulic radius growth power": depth_b,
            "Curve number": cn, "Runoff coefficient C": runoff_c, "Kerby N": kerby_n,
            "Run on": datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
    )


if run:
    try:
        with st.spinner("Working..."):
            run_analysis()
    except Exception as e:  # show a friendly message instead of a crash
        st.error(f"Could not finish the analysis: {e}")

R = ss.get("result")

# ---------------------------------------------------------------------------
# Before a run: map for choosing the outlet
# ---------------------------------------------------------------------------
if R is None:
    if mode == "Click an outlet on the map":
        st.subheader("Click on the river where you want the outlet")
        m = folium.Map(location=[ss.lat, ss.lon], zoom_start=11, control_scale=True, tiles=None)
        folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery", name="Satellite").add_to(m)
        folium.Marker([ss.lat, ss.lon], tooltip="Outlet").add_to(m)
        if dem_mode.startswith("Download"):
            epsg = geo_io.utm_epsg(ss.lon, ss.lat)
            b = geo_io.utm_to_ll_bounds(geo_io.bounds_around(ss.lon, ss.lat, half_km, epsg), epsg, 0)
            folium.Rectangle([[b[1], b[0]], [b[3], b[2]]], color=TEXT_2, weight=1, fill=False,
                             tooltip="DEM search area").add_to(m)
        folium.LayerControl().add_to(m)
        out = st_folium(m, height=560, use_container_width=True, returned_objects=["last_clicked"], key="pick")
        if out and out.get("last_clicked"):
            la, lo = out["last_clicked"]["lat"], out["last_clicked"]["lng"]
            if abs(la - ss.lat) > 1e-7 or abs(lo - ss.lon) > 1e-7:
                ss["pending_click"] = (round(la, 5), round(lo, 5))
                st.rerun()
    elif mode == "Upload a catchment boundary":
        st.info("Upload your catchment boundary in the sidebar, then press **Run analysis**. "
                "The outlet is found automatically as the lowest, biggest-flow point inside your boundary.")
    else:
        st.info("Press **Run analysis** to try the app on a made-up test catchment.")
    with st.expander("How does this app work?", expanded=True):
        st.markdown(open(os.path.join(APP_DIR, "help.md"), encoding="utf-8").read())
    st.stop()

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
res = R["res"]
basin = res["basin"]
layers = R["layers"]
for n_ in R["notes"]:
    st.warning(n_)

formula_vals = [m["tc_h"] for m in R["basin_methods"][1:] if np.isfinite(m["tc_h"])]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Catchment area", f"{basin['area_km2']:,.1f} km²")
c2.metric("Longest flow path", f"{basin['length_m']/1000:,.2f} km")
c3.metric("Tc, velocity method", f"{basin['tc_velocity_h']:.2f} h")
c4.metric("Tc range of formulas", f"{min(formula_vals):.2f} – {max(formula_vals):.2f} h")
c5.metric("Subbasins", f"{len(res['subbasins'])}")


def build_map():
    lat0 = (R["tt_bounds"][0][0] + R["tt_bounds"][1][0]) / 2
    lon0 = (R["tt_bounds"][0][1] + R["tt_bounds"][1][1]) / 2
    m = folium.Map(location=[lat0, lon0], zoom_start=11, control_scale=True, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Light Gray Canvas", name="Light map").add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map", show=False).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite", show=False).add_to(m)

    tmax = basin["tc_velocity_h"]
    cmap_tt = matplotlib.colors.LinearSegmentedColormap.from_list("b", BLUES)
    folium.raster_layers.ImageOverlay(
        geo_io.colourise(R["tt_img"], cmap_tt, 0, tmax, 0.75), bounds=R["tt_bounds"],
        name="Travel time to outlet", opacity=1, zindex=2).add_to(m)

    vmax = float(np.nanpercentile(R["v_img"], 99)) if np.isfinite(R["v_img"]).any() else 1
    cmap_v = matplotlib.colors.LinearSegmentedColormap.from_list("o", ORANGES)
    folium.raster_layers.ImageOverlay(
        geo_io.colourise(R["v_img"], cmap_v, 0, vmax, 0.8), bounds=R["tt_bounds"],
        name="Flow velocity", opacity=1, show=False, zindex=3).add_to(m)

    iso = layers["isochrones"].to_crs(4326)
    folium.GeoJson(
        iso, name="Isochrones",
        style_function=lambda f: dict(color="#ffffff", weight=1.3, fillOpacity=0.0, opacity=0.95),
        tooltip=folium.GeoJsonTooltip(["From (h)", "To (h)"], aliases=["From (hours)", "To (hours)"]),
    ).add_to(m)

    folium.GeoJson(
        layers["streams"].to_crs(4326), name="Main streams",
        style_function=lambda f: dict(color="#0e3d7e",
                                      weight=1 + 2.5 * min(f["properties"]["Upstream area (km2)"] / max(basin["area_km2"], 1e-6), 1) ** 0.5),
    ).add_to(m)

    subs = layers["subbasins"].to_crs(4326)
    folium.GeoJson(
        subs, name="Subbasins",
        style_function=lambda f: dict(color=TEXT, weight=2, fillOpacity=0.0),
        highlight_function=lambda f: dict(weight=3.5, fillColor="#ffffff", fillOpacity=0.15),
        tooltip=folium.GeoJsonTooltip(["Subbasin", "Area (km2)", "Tc velocity method (h)", "Longest flow path (km)", "Drains to"],
                                      aliases=["Subbasin", "Area (km²)", "Tc, velocity method (h)", "Longest flow path (km)", "Drains to"]),
    ).add_to(m)

    folium.GeoJson(
        layers["flow_paths"].to_crs(4326), name="Longest flow paths", show=True,
        style_function=lambda f: dict(color=PATH_COLOUR, weight=3 if f["properties"]["Name"] == "Whole basin" else 1.8,
                                      dashArray=None if f["properties"]["Name"] == "Whole basin" else "5,4"),
        tooltip=folium.GeoJsonTooltip(["Name", "Length (km)"]),
    ).add_to(m)

    fg = folium.FeatureGroup(name="Outlets")
    for _, r in layers["outlets"].to_crs(4326).iterrows():
        big = r["Name"] == "Basin outlet"
        folium.CircleMarker([r.geometry.y, r.geometry.x], radius=7 if big else 4,
                            color="#ffffff", weight=2, fill=True, fill_color=TEXT if big else "#1757ac",
                            fill_opacity=1, tooltip=r["Name"]).add_to(fg)
    fg.add_to(m)

    cm = LinearColormap(BLUES, vmin=0, vmax=tmax, caption="Travel time to basin outlet (hours)")
    cm.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    b = R["tt_bounds"]
    m.fit_bounds(b)
    return m


st.subheader("Travel-time map")
st.caption("Blue shading = hours for water to reach the basin outlet (darker = longer). White lines = isochrones (equal travel time). "
           "Black outlines = subbasins. Purple = longest flow paths. Hover for values; use the layer box to switch layers.")
st_folium(build_map(), height=620, use_container_width=True, returned_objects=[], key="resultmap")

tabs = st.tabs(["Whole basin", "Subbasins", "HEC-HMS parameters", "Time–area curve", "Downloads", "How it works"])

# ---- Whole basin ----------------------------------------------------------
with tabs[0]:
    bm = R["basin_methods"]
    df = pd.DataFrame({
        "Method": [m["method"] for m in bm],
        "Tc (hours)": [round(m["tc_h"], 2) for m in bm],
        "Tc (minutes)": [round(m["tc_h"] * 60, 0) for m in bm],
        "Range check": [m["warning"] if m["warning"] else "Within tested range" for m in bm],
        "About this method": [m["note"] for m in bm],
    })
    order = df.sort_values("Tc (hours)")
    ok = order["Range check"] == "Within tested range"
    fig = go.Figure()
    fig.add_bar(y=order["Method"][ok], x=order["Tc (hours)"][ok], orientation="h", name="Within the formula's tested range",
                marker=dict(color=SERIES_BLUE, cornerradius=4), hovertemplate="%{y}: %{x:.2f} h<extra></extra>")
    fig.add_bar(y=order["Method"][~ok], x=order["Tc (hours)"][~ok], orientation="h", name="Outside the formula's tested range",
                marker=dict(color=SERIES_BLUE_LIGHT, cornerradius=4), hovertemplate="%{y}: %{x:.2f} h<extra></extra>")
    fig.update_layout(
        height=380, margin=dict(l=10, r=20, t=40, b=40), bargap=0.35, barmode="overlay",
        title=dict(text="Time of concentration of the whole basin by method", font=dict(size=15, color=TEXT)),
        xaxis=dict(title="Tc (hours)", gridcolor="#eeeeee", zeroline=False, color=TEXT_2),
        yaxis=dict(categoryorder="array", categoryarray=list(order["Method"]), color=TEXT),
        legend=dict(orientation="h", y=-0.18, font=dict(color=TEXT_2)), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df, hide_index=True, width="stretch")
    spread = max(formula_vals) / max(min(formula_vals), 1e-9)
    st.markdown(
        f"**Reading this:** the formulas disagree by a factor of about **{spread:.1f}**. That is normal: each was fitted "
        "to a different kind of catchment. Prefer formulas whose tested range matches your catchment, and treat the "
        "velocity method as a physically based cross-check that depends on the land cover and channel settings."
    )
    with st.expander("Inputs the formulas used"):
        st.dataframe(pd.DataFrame({
            "Quantity": ["Area (km2)", "Longest flow path (km)", "Elevation drop along path (m)",
                         "Average path slope (m/m)", "10–85 path slope (m/m)", "Mean land slope (percent)",
                         "Mean elevation above outlet (m)", "Overland part of path for Kerby (m)"],
            "Value": [round(basin["area_km2"], 2), round(basin["length_m"] / 1000, 3), round(basin["drop_m"], 1),
                      round(basin["slope"], 4), round(basin["slope_1085"], 4), round(basin["mean_slope"] * 100, 2),
                      round(basin["mean_elev"] - basin["outlet_elev"], 1), round(basin["overland_len_m"], 0)],
        }), hide_index=True)

# ---- Subbasins ------------------------------------------------------------
with tabs[1]:
    sdf = pd.DataFrame(R["table_rows"])
    st.markdown("Subbasins are numbered from upstream to downstream. Each subbasin's Tc is measured to **its own outlet**.")
    st.dataframe(sdf, hide_index=True, width="stretch")
    fig2 = go.Figure()
    fig2.add_bar(x=[f"Subbasin {i}" for i in sdf["Subbasin"]], y=sdf["Tc velocity method (h)"],
                 marker=dict(color=SERIES_BLUE, cornerradius=4),
                 hovertemplate="%{x}: %{y:.2f} h<extra></extra>")
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=30), bargap=0.35,
                       title=dict(text="Tc of each subbasin, velocity method", font=dict(size=15, color=TEXT)),
                       yaxis=dict(title="Tc (hours)", gridcolor="#eeeeee", color=TEXT_2),
                       xaxis=dict(color=TEXT), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
    st.plotly_chart(fig2, width="stretch")

# ---- HEC-HMS -------------------------------------------------------------
method_names = [m["method"] for m in R["basin_methods"]]
with tabs[2]:
    st.markdown("Ready-to-use transform parameters for each subbasin. Pick which Tc to use:")
    cc1, cc2 = st.columns([2, 1])
    tc_pick = cc1.selectbox("Tc method for HEC-HMS", method_names + ["Average of all methods"], index=0)
    r_ratio = cc2.number_input("Clark ratio R / (Tc + R)", 0.1, 0.9, 0.5, 0.05,
                               help="0.5 means R equals Tc. This is only a starting value; calibrate R with observed floods.")

    def pick_tc(methods):
        if tc_pick == "Average of all methods":
            return float(np.nanmean([m["tc_h"] for m in methods]))
        return next(m["tc_h"] for m in methods if m["method"] == tc_pick)

    hrows = []
    for s in res["subbasins"]:
        tc = pick_tc(R["sub_methods"][s["id"]])
        hrows.append({
            "Subbasin": s["id"],
            "Area (km2)": round(s["area_km2"], 3),
            "Tc (h)": round(tc, 3),
            "SCS unit hydrograph lag (min)": round(0.6 * tc * 60, 1),
            "Clark time of concentration (h)": round(tc, 3),
            "Clark storage coefficient R (h)": round(tc_formulas.clark_r(tc, r_ratio), 3),
            "Drains to": "Basin outlet" if s["drains_to"] == 0 else f"Subbasin {s['drains_to']}",
        })
    hdf = pd.DataFrame(hrows)
    st.dataframe(hdf, hide_index=True, width="stretch")
    st.caption("SCS lag = 0.6 × Tc (NRCS). Clark R from the ratio you chose. "
               "For ModClark, use the travel-time GeoTIFF from the Downloads tab.")

# ---- Time-area -----------------------------------------------------------
with tabs[3]:
    ta = res["time_area"]
    tot = basin["area_km2"]
    tdf = pd.DataFrame({
        "Time (h)": np.round(ta["time_h"], 3),
        "Time (percent of Tc)": np.round(ta["time_h"] / max(basin["tc_velocity_h"], 1e-9) * 100, 1),
        "Cumulative area (km2)": np.round(ta["cum_km2"], 3),
        "Cumulative area (percent)": np.round(ta["cum_km2"] / tot * 100, 2),
    })
    tdf["Incremental area (km2)"] = np.round(np.diff(np.concatenate([[0], ta["cum_km2"]])), 3)
    fig3 = go.Figure()
    fig3.add_scatter(x=tdf["Time (h)"], y=tdf["Cumulative area (percent)"], mode="lines",
                     line=dict(color=SERIES_BLUE, width=2), name="Time–area curve",
                     hovertemplate="%{x:.2f} h: %{y:.1f} percent of area<extra></extra>")
    fig3.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=40), hovermode="x unified",
                       title=dict(text="Share of the catchment contributing at the outlet over time", font=dict(size=15, color=TEXT)),
                       xaxis=dict(title="Time since rain started (hours)", gridcolor="#eeeeee", color=TEXT_2),
                       yaxis=dict(title="Cumulative contributing area (percent)", gridcolor="#eeeeee", range=[0, 101], color=TEXT_2),
                       plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", showlegend=False)
    st.plotly_chart(fig3, width="stretch")
    st.markdown("This curve comes straight from the travel-time map. In HEC-HMS you can enter it as a user-specified "
                "time–area (percentage) curve for the Clark unit hydrograph.")
    st.dataframe(tdf, hide_index=True, width="stretch")

# ---- Downloads ------------------------------------------------------------
def excel_bytes():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Whole basin methods", index=False)
        sdf.to_excel(xw, sheet_name="Subbasins", index=False)
        hdf.to_excel(xw, sheet_name="HEC-HMS parameters", index=False)
        tdf.to_excel(xw, sheet_name="Time-area curve", index=False)
        pd.DataFrame({"Setting": list(R["settings"].keys()), "Value": [str(v) for v in R["settings"].values()]}) \
            .to_excel(xw, sheet_name="Settings used", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
            ws.freeze_panes = "A2"
    return buf.getvalue()


def png_map():
    tr = R["tr"]
    ny, nx = res["shape"]
    ext = [tr.c / 1000, (tr.c + nx * tr.a) / 1000, (tr.f + ny * tr.e) / 1000, tr.f / 1000]
    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    cmap_tt = matplotlib.colors.LinearSegmentedColormap.from_list("b", BLUES)
    tt = np.where(res["inside"], res["travel_h"], np.nan)
    im = ax.imshow(tt, extent=ext, cmap=cmap_tt, origin="upper", interpolation="nearest")
    xs = np.linspace(ext[0], ext[1], nx)
    ys = np.linspace(ext[3], ext[2], ny)
    levels = np.arange(res["band_w"], basin["tc_velocity_h"], res["band_w"])
    if levels.size:
        cs = ax.contour(xs, ys, tt, levels=levels, colors="#ffffff", linewidths=0.7)
        ax.clabel(cs, fmt=lambda v: f"{v:g} h", fontsize=7, colors="#ffffff")
    km = lambda g: g.set_geometry(g.geometry.scale(0.001, 0.001, origin=(0, 0)))
    km(layers["subbasins"].copy()).boundary.plot(ax=ax, color=TEXT, linewidth=0.8)
    fp = layers["flow_paths"]
    if len(fp):
        km(fp[fp["Name"] == "Whole basin"].copy()).plot(ax=ax, color=PATH_COLOUR, linewidth=1.4)
    o = km(layers["outlets"].copy())
    o.plot(ax=ax, color=TEXT, markersize=10, zorder=5)
    for _, r in layers["subbasins"].iterrows():
        p = r.geometry.representative_point()
        ax.text(p.x / 1000, p.y / 1000, str(r["Subbasin"]), fontsize=7, ha="center", va="center", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    b = layers["basin"].total_bounds / 1000
    pad = 0.05 * max(b[2] - b[0], b[3] - b[1])
    ax.set_xlim(b[0] - pad, b[2] + pad)
    ax.set_ylim(b[1] - pad, b[3] + pad)
    ax.set_xlabel(f"Easting (km), UTM EPSG {R['epsg']}")
    ax.set_ylabel("Northing (km)")
    ax.set_title(f"Travel time to the outlet. Area {basin['area_km2']:.1f} km², Tc {basin['tc_velocity_h']:.2f} h", fontsize=10)
    for s_ in ax.spines.values():
        s_.set_color("#999999")
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("Travel time to outlet (hours)")
    ax.set_aspect("equal")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


with tabs[4]:
    tr, crs = R["tr"], R["crs"]
    files = {
        "Spatial Tc results.xlsx": excel_bytes(),
        "Travel time to outlet (hours).tif": geo_io.geotiff_bytes(np.where(res["inside"], res["travel_h"], np.nan), tr, crs),
        "Flow velocity (m per s).tif": geo_io.geotiff_bytes(np.where(res["inside"], res["velocity"], np.nan), tr, crs),
        "Map layers (GeoJSON).zip": geo_io.zip_layers(layers, "geojson"),
        "Map layers (shapefiles).zip": geo_io.zip_layers(layers, "shp"),
        "Travel time map.png": png_map(),
    }
    allbuf = io.BytesIO()
    with zipfile.ZipFile(allbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    st.download_button("Download everything (zip)", allbuf.getvalue(), "Spatial Tc results.zip",
                       type="primary", width="stretch")
    st.markdown("Or download single files:")
    cols = st.columns(3)
    for i, (k, v) in enumerate(files.items()):
        cols[i % 3].download_button(k, v, k, width="stretch")
    st.image(files["Travel time map.png"], caption="Preview of the PNG map", width=560)
    st.caption("GeoTIFFs are in the local UTM zone. GeoJSON layers are in latitude and longitude (EPSG 4326); "
               "shapefiles keep the UTM projection.")

with tabs[5]:
    st.markdown(open(os.path.join(APP_DIR, "help.md"), encoding="utf-8").read())

if st.button("Start a new analysis"):
    ss.pop("result", None)
    st.rerun()
