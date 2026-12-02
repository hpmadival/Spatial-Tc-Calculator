"""
Getting DEMs in, and maps and files out.

- Copernicus GLO-30 DEM is read straight from the free public AWS bucket
  (no account or key needed).
- Everything is processed in the local UTM zone so cell sizes are in metres.
- Results are turned into GeoJSON / shapefile layers and coloured map images.
"""

import io
import math
import os
import tempfile
import zipfile

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.io import MemoryFile
from rasterio.merge import merge
from rasterio.transform import from_origin, rowcol
from rasterio.warp import Resampling, reproject, transform_bounds, calculate_default_transform
from shapely.geometry import LineString, Point, shape
from shapely.ops import linemerge

COP_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
GDAL_ENV = dict(
    AWS_NO_SIGN_REQUEST="YES",
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_MAX_RETRY="3",
    GDAL_HTTP_RETRY_DELAY="1",
)
MAX_CELLS = 6_000_000


def utm_epsg(lon, lat):
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


def copernicus_tile_names(west, south, east, north):
    names = []
    for la in range(int(math.floor(south)), int(math.floor(north - 1e-9)) + 1):
        for lo in range(int(math.floor(west)), int(math.floor(east - 1e-9)) + 1):
            ns = "N" if la >= 0 else "S"
            ew = "E" if lo >= 0 else "W"
            names.append(f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM")
    return names


def fetch_copernicus(bounds_ll, res_m=30.0):
    """Download Copernicus DEM for (west, south, east, north) in degrees.

    res_m is the cell size wanted. For big areas the tiles are read at a coarser
    cell size straight from the server (the files carry ready-made reduced
    copies), so a 500 km area does not need gigabytes of memory.
    Returns (array, transform, crs) in EPSG:4326."""
    lat0 = 0.5 * (bounds_ll[1] + bounds_ll[3])
    dlat = max(res_m, 30.0) / 111320.0
    dlon = dlat / max(math.cos(math.radians(lat0)), 0.2)
    names = copernicus_tile_names(*bounds_ll)
    with rasterio.Env(**GDAL_ENV):
        srcs = []
        for n in names:
            try:
                srcs.append(rasterio.open("/vsicurl/" + COP_URL.format(n=n)))
            except Exception:
                pass  # tile does not exist (open sea) or could not be reached
        if not srcs:
            raise RuntimeError("No Copernicus DEM tiles could be read for this area. "
                               "It may be over the sea, or the DEM server could not be reached.")
        arr, tr = merge(srcs, bounds=bounds_ll, res=(dlon, dlat), nodata=-9999.0)
        crs = srcs[0].crs
        for s in srcs:
            s.close()
    return arr[0].astype("float32"), tr, crs


def read_dem_bytes(data):
    """Read an uploaded GeoTIFF. Returns (array, transform, crs, nodata)."""
    with MemoryFile(data) as mf, mf.open() as ds:
        arr = ds.read(1).astype("float32")
        return arr, ds.transform, ds.crs, ds.nodata


RES_STEPS = (30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 250.0, 350.0, 500.0, 750.0, 1000.0)


def choose_resolution(bounds_utm, wanted, max_cells=MAX_CELLS):
    """Smallest standard cell size that keeps the grid under max_cells."""
    w = bounds_utm[2] - bounds_utm[0]
    h = bounds_utm[3] - bounds_utm[1]
    if wanted != "Automatic":
        r = float(wanted)
        if (w / r) * (h / r) <= max_cells * 1.05:
            return r, False
    for r in RES_STEPS:
        if (w / r) * (h / r) <= max_cells:
            return r, r > 30
    return RES_STEPS[-1], True


def to_utm(arr, tr, crs, nodata, epsg, bounds_utm, res):
    """Reproject a DEM onto a square UTM grid covering bounds_utm."""
    w, s, e, n = bounds_utm
    nx = int(math.ceil((e - w) / res))
    ny = int(math.ceil((n - s) / res))
    if nx * ny > MAX_CELLS * 1.05:
        raise RuntimeError(f"The area is too big for this resolution ({nx} x {ny} cells). "
                           "Choose a coarser resolution or a smaller search area.")
    dst_tr = from_origin(w, n, res, res)
    out = np.full((ny, nx), np.nan, dtype="float32")
    src = np.where((arr == nodata) if nodata is not None else np.zeros_like(arr, bool), np.nan, arr)
    src = np.where(src < -1000, np.nan, src).astype("float32")
    # averaging when making cells bigger, smooth interpolation otherwise
    resampling = Resampling.average if res > 45 else Resampling.bilinear
    reproject(src, out, src_transform=tr, src_crs=crs, src_nodata=np.nan,
              dst_transform=dst_tr, dst_crs=f"EPSG:{epsg}", dst_nodata=np.nan,
              resampling=resampling)
    return out, dst_tr, f"EPSG:{epsg}"


def read_boundary(name, data):
    """Read an uploaded catchment boundary (zipped shapefile, GeoJSON, GPKG or KML)."""
    suffix = os.path.splitext(name)[1].lower()
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "upload" + suffix)
        with open(p, "wb") as f:
            f.write(data)
        if suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                z.extractall(tmp)
            shp = [os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs if f.lower().endswith(".shp")]
            if not shp:
                raise RuntimeError("No .shp file found inside the zip.")
            gdf = gpd.read_file(shp[0])
        else:
            gdf = gpd.read_file(p)
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    gdf = gdf.to_crs(4326)
    geom = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.unary_union
    return gpd.GeoDataFrame(geometry=[geom], crs=4326)


# ---------------------------------------------------------------------------
# Results -> vector layers
# ---------------------------------------------------------------------------
def polygons_from_labels(labels, tr, crs, mask, simplify, name):
    shapes = features.shapes(labels.astype("int32"), mask=mask, transform=tr, connectivity=8)
    recs = {}
    for geom, val in shapes:
        recs.setdefault(int(val), []).append(shape(geom))
    rows = []
    for v, gs in recs.items():
        g = gpd.GeoSeries(gs, crs=crs).union_all() if hasattr(gpd.GeoSeries, "union_all") else gpd.GeoSeries(gs).unary_union
        rows.append({name: v, "geometry": g.simplify(simplify)})
    return gpd.GeoDataFrame(rows, crs=crs)


def cell_xy(idx, shape_, tr):
    ny, nx = shape_
    r = idx // nx
    c = idx % nx
    x = tr.c + (c + 0.5) * tr.a
    y = tr.f + (r + 0.5) * tr.e
    return x, y


def path_line(path, shape_, tr):
    x, y = cell_xy(np.asarray(path), shape_, tr)
    if len(x) < 2:
        return None
    return LineString(np.column_stack([x, y]))


def stream_lines(T, tr, crs, simplify):
    """Stream network as lines, one row per stretch of equal Strahler order."""
    net = np.flatnonzero(T["net"])
    dn = T["down"][net]
    keep = dn >= 0
    net, dn = net[keep], dn[keep]
    if net.size == 0:
        return gpd.GeoDataFrame({"Stream order": []}, geometry=[], crs=crs)
    x1, y1 = cell_xy(net, T["shape"], tr)
    x2, y2 = cell_xy(dn, T["shape"], tr)
    order = T["sorder"][net]
    rows = []
    for o in np.unique(order):
        sel = np.flatnonzero(order == o)
        segs = [LineString([(x1[i], y1[i]), (x2[i], y2[i])]) for i in sel]
        merged = linemerge(segs)
        geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        for g in geoms:
            rows.append({"Stream order": int(o), "geometry": g.simplify(simplify)})
    return gpd.GeoDataFrame(rows, crs=crs)


def terrain_layers(T, tr, crs):
    """Vector layers that depend only on the terrain (built once)."""
    simp = T["dx"] * 0.75
    shape_ = T["shape"]
    inside = T["inside"].reshape(shape_)
    basin = polygons_from_labels(inside.astype("int32"), tr, crs, inside, simp, "Basin")
    basin["Area (km2)"] = round(T["area_km2"], 2)
    basin = basin.drop(columns=["Basin"])
    sub = T["sub"].reshape(shape_)
    subs = polygons_from_labels(sub, tr, crs, sub > 0, simp, "Subbasin")
    subs = subs.sort_values("Subbasin").reset_index(drop=True)
    area = {s["id"]: s["area_km2"] for s in T["subbasins"]}
    subs["Area (km2)"] = [round(area.get(int(i), np.nan), 2) for i in subs["Subbasin"]]
    labels = []
    for _, r in subs.iterrows():
        labels.append({"Subbasin": int(r["Subbasin"]), "geometry": r.geometry.representative_point()})
    labels = gpd.GeoDataFrame(labels, crs=crs)

    paths = []
    g = path_line(T["basin"]["path"], shape_, tr)
    if g is not None:
        paths.append({"Name": "Whole basin", "Length (km)": round(g.length / 1000, 2), "geometry": g})
    for s in T["subbasins"]:
        g = path_line(s["path"], shape_, tr)
        if g is not None:
            paths.append({"Name": f"Subbasin {s['id']}", "Length (km)": round(g.length / 1000, 2), "geometry": g})
    paths = gpd.GeoDataFrame(paths, crs=crs)

    outs = []
    for s in T["subbasins"]:
        x, y = cell_xy(np.array([s["outlet"]]), shape_, tr)
        main = s["outlet"] == T["outlet"]
        outs.append({"Name": "Basin outlet" if main else f"Subbasin {s['id']} outlet",
                     "Subbasin": s["id"], "Main": main, "geometry": Point(float(x[0]), float(y[0]))})
    outs = gpd.GeoDataFrame(outs, crs=crs)
    streams = stream_lines(T, tr, crs, simp)
    return dict(basin=basin, subbasins=subs, subbasin_labels=labels, flow_paths=paths,
                outlets=outs, streams=streams)


def smooth_in_mask(arr, mask, sigma=1.0):
    """Gently smooth a grid inside a mask (used so the colour bands and the
    isochrone lines on the map match each other)."""
    from scipy.ndimage import gaussian_filter
    w = mask.astype(float)
    a = np.where(mask, np.nan_to_num(arr), 0.0)
    with np.errstate(all="ignore"):
        out = gaussian_filter(a, sigma) / gaussian_filter(w, sigma)
    return np.where(mask, out, np.nan)


def isochrone_lines(travel_h, inside, tr, crs, band_w, tmax, dx):
    """Smooth isochrone lines (equal travel time) from the travel-time grid."""
    import contourpy
    ts = np.ma.masked_invalid(smooth_in_mask(travel_h, inside, 1.5))
    ny, nx = ts.shape
    xs = tr.c + (np.arange(nx) + 0.5) * tr.a
    ys = tr.f + (np.arange(ny) + 0.5) * tr.e
    gen = contourpy.contour_generator(xs, ys, ts)
    rows = []
    lev = band_w
    while lev < tmax - 1e-9:
        for seg in gen.lines(lev):
            if len(seg) >= 3:
                g = LineString(seg).simplify(dx * 0.75)
                if g.length > 12 * dx:
                    rows.append({"Travel time (h)": round(float(lev), 4), "geometry": g})
        lev += band_w
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs) if rows else \
        gpd.GeoDataFrame({"Travel time (h)": []}, geometry=[], crs=crs)


def isochrone_bands(travel_h, inside, tr, crs, band_w, dx):
    bands = np.where(inside, np.floor(np.nan_to_num(travel_h) / band_w).astype(np.int64) + 1, 0)
    iso = polygons_from_labels(bands, tr, crs, bands > 0, dx * 0.75, "Band")
    iso["From (h)"] = (iso["Band"] - 1) * band_w
    iso["To (h)"] = iso["Band"] * band_w
    return iso.sort_values("Band").reset_index(drop=True).drop(columns=["Band"])


def label_points(lines, field):
    """One label per level, on the longest line of that level, placed at the
    line's middle and turned to follow the line (Angle, in degrees, kept upright)."""
    pts = []
    for _, r in lines.iterrows():
        g = r.geometry
        if g.length <= 0:
            continue
        p0 = g.interpolate(0.47, normalized=True)
        p1 = g.interpolate(0.53, normalized=True)
        ang = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        pts.append({field: r[field], "Angle": round(ang, 1), "geometry": g.interpolate(0.5, normalized=True),
                    "len": g.length})
    if not pts:
        return gpd.GeoDataFrame({field: [], "Angle": []}, geometry=[], crs=lines.crs)
    out = gpd.GeoDataFrame(pts, crs=lines.crs)
    out = out.sort_values("len", ascending=False).groupby(field).head(1)
    return out.drop(columns=["len"])


def hillshade(z, valid, dx, az=315.0, alt=45.0):
    zz = np.where(valid, z, np.nan)
    zp = np.pad(zz, 1, mode="edge")
    dzdx = (zp[1:-1, 2:] - zp[1:-1, :-2]) / (2 * dx)
    dzdy = (zp[2:, 1:-1] - zp[:-2, 1:-1]) / (2 * dx)
    slope = np.arctan(np.hypot(dzdx, dzdy) * 2.0)  # vertical exaggeration 2
    aspect = np.arctan2(-dzdx, dzdy)
    a = math.radians(360 - az + 90)
    e = math.radians(alt)
    hs = np.sin(e) * np.cos(slope) + np.cos(e) * np.sin(slope) * np.cos(a - aspect)
    return np.where(valid, np.clip(hs, 0, 1), np.nan)


def grey_image(hs, alpha=0.55):
    g = np.nan_to_num(hs, nan=1.0)
    rgba = np.zeros(hs.shape + (4,), dtype="uint8")
    v = (60 + 195 * g).astype("uint8")
    rgba[..., 0] = v
    rgba[..., 1] = v
    rgba[..., 2] = v
    rgba[..., 3] = np.where(np.isfinite(hs), int(alpha * 255), 0)
    return rgba


def stepped_rgba(arr, edges, colours, alpha=0.78):
    """Colour a grid with one colour per band between 'edges'."""
    from matplotlib.colors import to_rgb
    idx = np.clip(np.digitize(np.nan_to_num(arr, nan=-1), edges[1:-1]), 0, len(colours) - 1)
    pal = (np.array([to_rgb(c) for c in colours]) * 255).astype("uint8")
    rgba = np.zeros(arr.shape + (4,), dtype="uint8")
    rgba[..., :3] = pal[idx]
    rgba[..., 3] = np.where(np.isfinite(arr), int(alpha * 255), 0)
    return rgba


def ramp(colours, n):
    """n colours sampled evenly from a list of anchor colours."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cm = LinearSegmentedColormap.from_list("r", colours)
    return [to_hex(cm(x)) for x in np.linspace(0, 1, n)]


# ---------------------------------------------------------------------------
# Rasters
# ---------------------------------------------------------------------------
def geotiff_bytes(arr, tr, crs, nodata=-9999.0):
    a = np.where(np.isfinite(arr), arr, nodata).astype("float32")
    with MemoryFile() as mf:
        with mf.open(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                     crs=crs, transform=tr, nodata=nodata, compress="deflate") as ds:
            ds.write(a, 1)
        return mf.read()


def to_wgs84_image(arr, tr, crs, max_px=1400):
    """Reproject a result grid to lat/lon for the web map. Returns (array, bounds)."""
    ny, nx = arr.shape
    dst_tr, w, h = calculate_default_transform(crs, "EPSG:4326", nx, ny,
                                               *rasterio.transform.array_bounds(ny, nx, tr))
    scale = max(1.0, max(w, h) / max_px)
    w2, h2 = int(w / scale), int(h / scale)
    dst_tr = dst_tr * dst_tr.scale(w / w2, h / h2)
    out = np.full((h2, w2), np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=tr, src_crs=crs, src_nodata=np.nan,
              dst_transform=dst_tr, dst_crs="EPSG:4326", dst_nodata=np.nan,
              resampling=Resampling.nearest)
    west, north = dst_tr.c, dst_tr.f
    east = west + dst_tr.a * w2
    south = north + dst_tr.e * h2
    return out, [[south, west], [north, east]]


def colourise(arr, cmap, vmin, vmax, alpha=0.8):
    import matplotlib
    cm = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    norm = (arr - vmin) / max(vmax - vmin, 1e-9)
    rgba = cm(np.clip(norm, 0, 1))
    rgba[..., 3] = np.where(np.isfinite(arr), alpha, 0.0)
    return (rgba * 255).astype("uint8")


def zip_layers(layers, fmt):
    """Zip all vector layers as GeoJSON or shapefiles."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z, tempfile.TemporaryDirectory() as tmp:
        for name, g in layers.items():
            if g is None or len(g) == 0:
                continue
            nice = name.replace("_", " ").title().replace(" ", "")
            if fmt == "geojson":
                z.writestr(f"{nice}.geojson", g.to_crs(4326).to_json())
            else:
                gg = g.copy()
                # shapefile column names are limited to 10 characters
                gg.columns = [c if c == "geometry" else c.replace(" (", "").replace(")", "")[:10] for c in gg.columns]
                p = os.path.join(tmp, nice)
                os.makedirs(p, exist_ok=True)
                gg.to_file(os.path.join(p, nice + ".shp"))
                for f in os.listdir(p):
                    z.write(os.path.join(p, f), f"{nice}/{f}")
    return buf.getvalue()


def lonlat_to_rc(lon, lat, tr, epsg):
    from pyproj import Transformer
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = t.transform(lon, lat)
    r, c = rowcol(tr, x, y)
    return int(r), int(c)


def bounds_around(lon, lat, half_km, epsg):
    from pyproj import Transformer
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = t.transform(lon, lat)
    h = half_km * 1000
    return (x - h, y - h, x + h, y + h)


def utm_to_ll_bounds(b, epsg, pad_deg=0.01):
    w, s, e, n = transform_bounds(f"EPSG:{epsg}", "EPSG:4326", *b)
    return (w - pad_deg, s - pad_deg, e + pad_deg, n + pad_deg)
