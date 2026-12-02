"""
Publication-style PNG maps of the results (matplotlib), shared by the app's
download and by tests. Everything is drawn in the local UTM grid, in km.
"""

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

import geo_io

TEXT = "#191919"
MUTED = "#5f5f5f"
STREAM = "#0b62c4"
PATH = "#c2185b"
BOUNDARY = "#2b2b2b"
HALO = [pe.withStroke(linewidth=2.6, foreground="white")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 10.5, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb",
})


def fmt_h(h):
    if h < 1 - 1e-9:
        return f"{h * 60:.0f} min"
    return f"{h:g} h"


def _extent(tr, shape):
    ny, nx = shape
    return [tr.c / 1000, (tr.c + nx * tr.a) / 1000, (tr.f + ny * tr.e) / 1000, tr.f / 1000]


def _scale_bar(ax, length_km):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    w = x1 - x0
    bx, by = x0 + 0.04 * w, y0 + 0.05 * (y1 - y0)
    half = length_km / 2
    ax.add_patch(plt.Rectangle((bx, by), half, 0.012 * (y1 - y0), fc=TEXT, ec=TEXT, lw=0.6, zorder=8))
    ax.add_patch(plt.Rectangle((bx + half, by), half, 0.012 * (y1 - y0), fc="white", ec=TEXT, lw=0.6, zorder=8))
    for x, t in ((bx, "0"), (bx + half, f"{half:g}"), (bx + length_km, f"{length_km:g} km")):
        ax.text(x, by + 0.025 * (y1 - y0), t, ha="center", va="bottom", fontsize=7, color=TEXT, zorder=8,
                path_effects=HALO)


def _north(ax):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x1 - 0.05 * (x1 - x0), y1 - 0.13 * (y1 - y0)
    ax.annotate("N", xy=(x, y + 0.08 * (y1 - y0)), xytext=(x, y), ha="center", va="center", fontsize=9,
                fontweight="bold", color=TEXT, zorder=8, path_effects=HALO,
                arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.2))


def _nice_len(span_km):
    for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500):
        if v >= span_km / 5:
            return v
    return 1000


def _is_major(lv, edges, every):
    step = edges[1] - edges[0]
    return int(round(lv / step)) % every == 0


def _fade_outside(ax, inside, ext):
    """Wash out the hillshade outside the catchment so the eye stays inside."""
    veil = np.zeros(inside.shape + (4,))
    veil[~inside] = (1, 1, 1, 0.55)
    ax.imshow(veil, extent=ext, interpolation="nearest", zorder=0.5)


def travel_time_png(z, valid, inside, travel_h, tr, edges, colours, streams, boundary, outlet_xy, slow_line,
                    area_km2, tc_h, epsg, iso_lines=None, iso_labels=None, dpi=220, label_every=1):
    """Travel time bands with isochrones, streams, slowest path, outlet, scale bar
    and north arrow. 'edges' are the isochrone times (h), starting at 0."""
    shape = inside.shape
    ext = _extent(tr, shape)
    fig, ax = plt.subplots(figsize=(8.0, 7.6), dpi=dpi)
    hs = geo_io.hillshade(z, valid, tr.a)
    ax.imshow(hs, extent=ext, cmap="Greys_r", vmin=-0.4, vmax=1.25, interpolation="bilinear", zorder=0)

    sm = geo_io.smooth_in_mask(travel_h, inside, 1.5)
    shown = np.where(inside, sm, np.nan)
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(edges, cmap.N)
    im = ax.imshow(shown, extent=ext, cmap=cmap, norm=norm, alpha=0.82, interpolation="nearest", zorder=1)
    _fade_outside(ax, inside, ext)

    # isochrones: the same cleaned lines as the web map (short loops removed)
    if iso_lines is not None and len(iso_lines):
        for _, r in iso_lines.iterrows():
            lv = r["Travel time (h)"]
            major = _is_major(lv, edges, label_every)
            x, y = r.geometry.xy
            ax.plot(np.array(x) / 1000, np.array(y) / 1000, color="#1a1a1a" if major else "#3a3a3a",
                    lw=0.95 if major else 0.45, alpha=1 if major else 0.75, zorder=3)
        for _, r in iso_labels.iterrows():
            lv = r["Travel time (h)"]
            if not _is_major(lv, edges, label_every):
                continue
            ax.text(r.geometry.x / 1000, r.geometry.y / 1000, fmt_h(lv), rotation=r.get("Angle", 0), ha="center",
                    va="center", fontsize=6.8, fontweight="bold", color=TEXT, zorder=6, path_effects=HALO,
                    rotation_mode="anchor")

    for _, r in streams.iterrows():
        x, y = r.geometry.xy
        w = 0.25 + 0.32 * r["Stream order"]
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color="white", lw=w + 0.9, solid_capstyle="round", zorder=4)
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=STREAM, lw=w, solid_capstyle="round", zorder=4)
    if slow_line is not None:
        x, y = slow_line.xy
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color="white", lw=2.8, zorder=5)
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=PATH, lw=1.5, zorder=5, label="Slowest flow path")
    for geom in getattr(boundary.geometry.iloc[0], "geoms", [boundary.geometry.iloc[0]]):
        x, y = geom.exterior.xy
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=BOUNDARY, lw=1.1, zorder=6)
    ax.plot(outlet_xy[0] / 1000, outlet_xy[1] / 1000, "o", ms=7.5, mfc=TEXT, mec="white", mew=1.4, zorder=7)
    ax.annotate("Outlet", (outlet_xy[0] / 1000, outlet_xy[1] / 1000), xytext=(7, -3), textcoords="offset points",
                fontsize=7.5, fontweight="bold", color=TEXT, path_effects=HALO, zorder=7)

    bb = boundary.total_bounds / 1000
    pad = 0.06 * max(bb[2] - bb[0], bb[3] - bb[1])
    ax.set_xlim(bb[0] - pad, bb[2] + pad)
    ax.set_ylim(bb[1] - pad, bb[3] + pad)
    ax.set_aspect("equal")
    _scale_bar(ax, _nice_len(bb[2] - bb[0]))
    _north(ax)
    ax.set_xlabel(f"Easting (km), UTM, EPSG {epsg}")
    ax.set_ylabel("Northing (km)")
    ax.tick_params(length=2.5, labelsize=7)
    ax.set_title("Travel time to the outlet", loc="left", fontweight="bold", color=TEXT, pad=16)
    ax.text(0, 1.012, f"Area {area_km2:,.1f} km²   ·   Tc {tc_h:.2f} h   ·   isochrones every "
                      f"{fmt_h(edges[1])}   ·   NRCS velocity method (NEH 630, Ch. 15)",
            transform=ax.transAxes, fontsize=7.6, color=MUTED, va="bottom")
    if slow_line is not None:
        ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.9, edgecolor="#cccccc")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.09, aspect=40,
                      ticks=edges if len(edges) <= 13 else edges[::2])
    cb.set_label("Travel time to the outlet (hours)", color=MUTED)
    cb.outline.set_edgecolor("#bbbbbb")
    cb.ax.tick_params(labelsize=7, length=2)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def subbasin_png(z, valid, sub, tr, subbasins_gdf, labels_gdf, tc_by_id, edges, colours, streams, boundary,
                 outlet_xy, epsg, dpi=220):
    """Subbasins coloured by their own Tc."""
    shape = sub.shape
    ext = _extent(tr, shape)
    fig, ax = plt.subplots(figsize=(8.0, 7.6), dpi=dpi)
    ax.imshow(geo_io.hillshade(z, valid, tr.a), extent=ext, cmap="Greys_r", vmin=-0.4, vmax=1.25,
              interpolation="bilinear", zorder=0)
    lut = np.full(sub.max() + 1, np.nan)
    for k, v in tc_by_id.items():
        lut[k] = v
    grid = np.where(sub > 0, lut[sub], np.nan)
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(edges, cmap.N)
    im = ax.imshow(grid, extent=ext, cmap=cmap, norm=norm, alpha=0.78, interpolation="nearest", zorder=1)
    _fade_outside(ax, sub > 0, ext)
    for _, r in subbasins_gdf.iterrows():
        for geom in getattr(r.geometry, "geoms", [r.geometry]):
            x, y = geom.exterior.xy
            ax.plot(np.array(x) / 1000, np.array(y) / 1000, color="#2b2b2b", lw=0.8, zorder=3)
    for _, r in streams.iterrows():
        x, y = r.geometry.xy
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=STREAM, lw=0.25 + 0.3 * r["Stream order"], zorder=4,
                alpha=0.9)
    for _, r in labels_gdf.iterrows():
        sid = int(r["Subbasin"])
        ax.text(r.geometry.x / 1000, r.geometry.y / 1000, f"{sid}\n{tc_by_id.get(sid, np.nan):.2f} h", ha="center",
                va="center", fontsize=6.8, color=TEXT, zorder=6, linespacing=1.1,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2b2b2b", lw=0.6, alpha=0.92))
    for geom in getattr(boundary.geometry.iloc[0], "geoms", [boundary.geometry.iloc[0]]):
        x, y = geom.exterior.xy
        ax.plot(np.array(x) / 1000, np.array(y) / 1000, color=BOUNDARY, lw=1.2, zorder=5)
    ax.plot(outlet_xy[0] / 1000, outlet_xy[1] / 1000, "o", ms=7.5, mfc=TEXT, mec="white", mew=1.4, zorder=7)
    bb = boundary.total_bounds / 1000
    pad = 0.06 * max(bb[2] - bb[0], bb[3] - bb[1])
    ax.set_xlim(bb[0] - pad, bb[2] + pad)
    ax.set_ylim(bb[1] - pad, bb[3] + pad)
    ax.set_aspect("equal")
    _scale_bar(ax, _nice_len(bb[2] - bb[0]))
    _north(ax)
    ax.set_xlabel(f"Easting (km), UTM, EPSG {epsg}")
    ax.set_ylabel("Northing (km)")
    ax.tick_params(length=2.5, labelsize=7)
    ax.set_title("Time of concentration of each subbasin", loc="left", fontweight="bold", color=TEXT, pad=16)
    ax.text(0, 1.012, "Largest travel time to each subbasin's own outlet. Labels: subbasin number and Tc.",
            transform=ax.transAxes, fontsize=7.6, color=MUTED, va="bottom")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.09, aspect=40, ticks=edges)
    cb.set_label("Subbasin Tc (hours)", color=MUTED)
    cb.outline.set_edgecolor("#bbbbbb")
    cb.ax.tick_params(labelsize=7, length=2)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
