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


def fetch_copernicus(bounds_ll):
    """Download Copernicus 30 m DEM for (west, south, east, north) in degrees.
    Returns (array, transform, crs) in EPSG:4326."""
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
        arr, tr = merge(srcs, bounds=bounds_ll, nodata=-9999.0)
        crs = srcs[0].crs
        for s in srcs:
            s.close()
    return arr[0].astype("float32"), tr, crs


def read_dem_bytes(data):
    """Read an uploaded GeoTIFF. Returns (array, transform, crs, nodata)."""
    with MemoryFile(data) as mf, mf.open() as ds:
        arr = ds.read(1).astype("float32")
        return arr, ds.transform, ds.crs, ds.nodata


def choose_resolution(bounds_utm, wanted):
    w = bounds_utm[2] - bounds_utm[0]
    h = bounds_utm[3] - bounds_utm[1]
    if wanted != "Automatic":
        return float(wanted), False
    for r in (30.0, 60.0, 90.0, 120.0, 180.0, 250.0):
        if (w / r) * (h / r) <= MAX_CELLS:
            return r, r > 30
    return 250.0, True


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
    reproject(src, out, src_transform=tr, src_crs=crs, src_nodata=np.nan,
              dst_transform=dst_tr, dst_crs=f"EPSG:{epsg}", dst_nodata=np.nan,
              resampling=Resampling.bilinear)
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


def stream_lines(res, tr, crs, simplify):
    """Main streams (above the subbasin threshold) as merged line segments (cell centre to downstream centre)."""
    ch = np.flatnonzero(res["stream"].ravel())
    dn = res["down"][ch]
    keep = dn >= 0
    ch, dn = ch[keep], dn[keep]
    if ch.size == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    x1, y1 = cell_xy(ch, res["shape"], tr)
    x2, y2 = cell_xy(dn, res["shape"], tr)
    segs = [LineString([(a, b), (c, d)]) for a, b, c, d in zip(x1, y1, x2, y2)]
    merged = linemerge(segs)
    geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    acc = res["acc_km2"]
    rows = []
    for g in geoms:
        # upstream area at the downstream end of each line, for line width
        xe, ye = g.coords[-1]
        c = int((xe - tr.c) / tr.a)
        r = int((ye - tr.f) / tr.e)
        r = min(max(r, 0), res["shape"][0] - 1)
        c = min(max(c, 0), res["shape"][1] - 1)
        rows.append({"Upstream area (km2)": round(float(acc[r * res["shape"][1] + c]), 2),
                     "geometry": g.simplify(simplify)})
    return gpd.GeoDataFrame(rows, crs=crs)


def build_layers(res, tr, crs, table_rows):
    dx = res["dx"]
    simp = dx * 0.75
    inside = res["inside"]
    basin = polygons_from_labels(inside.astype("int32"), tr, crs, inside, simp, "Basin")
    basin["Area (km2)"] = round(res["basin"]["area_km2"], 2)
    basin["Tc velocity method (h)"] = round(res["basin"]["tc_velocity_h"], 2)
    basin = basin.drop(columns=["Basin"])

    subs = polygons_from_labels(res["sub"], tr, crs, res["sub"] > 0, simp, "Subbasin")
    info = {r["Subbasin"]: r for r in table_rows}
    for col in ["Area (km2)", "Tc velocity method (h)", "Longest flow path (km)", "Drains to"]:
        subs[col] = [info.get(int(s), {}).get(col) for s in subs["Subbasin"]]
    subs = subs.sort_values("Subbasin").reset_index(drop=True)

    bw = res["band_w"]
    iso = polygons_from_labels(res["bands"], tr, crs, res["bands"] > 0, simp, "Band")
    iso["From (h)"] = (iso["Band"] - 1) * bw
    iso["To (h)"] = iso["Band"] * bw
    iso = iso.sort_values("Band").reset_index(drop=True)

    paths = []
    b = res["basin"]
    g = path_line(b["path"], res["shape"], tr)
    if g is not None:
        paths.append({"Name": "Whole basin", "Length (km)": round(b["length_m"] / 1000, 2), "geometry": g})
    for s in res["subbasins"]:
        g = path_line(s["path"], res["shape"], tr)
        if g is not None:
            paths.append({"Name": f"Subbasin {s['id']}", "Length (km)": round(s["length_m"] / 1000, 2), "geometry": g})
    paths = gpd.GeoDataFrame(paths, crs=crs)

    outs = []
    for s in res["subbasins"]:
        x, y = cell_xy(np.array([s["outlet"]]), res["shape"], tr)
        outs.append({"Name": "Basin outlet" if s["outlet"] == b["outlet"] else f"Subbasin {s['id']} outlet",
                     "Subbasin": s["id"], "geometry": Point(float(x[0]), float(y[0]))})
    outs = gpd.GeoDataFrame(outs, crs=crs)

    streams = stream_lines(res, tr, crs, simp)
    return dict(basin=basin, subbasins=subs, isochrones=iso, flow_paths=paths,
                outlets=outs, streams=streams)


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
