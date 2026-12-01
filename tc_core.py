"""
Core terrain and travel-time engine for the Spatial Time of Concentration app.

Everything works on a DEM in a projected coordinate system (metres, square cells).
Cells are stored as flat indices (row * ncols + col). "down[i]" is the index of the
cell that cell i drains into (D8 steepest descent), or -1 if it drains nowhere.

Plain-English summary of the method
-----------------------------------
1. Fill pits so water can always run downhill to an edge (priority flood).
2. Each cell sends its water to the steepest of its 8 neighbours (D8).
3. Count how many cells drain through each cell (flow accumulation).
4. Give each cell a flow speed: overland cells use the NRCS velocity-slope
   relation (V = k * sqrt(S)), channel cells use Manning's equation.
5. Time to cross one cell = step length / speed. Adding these times along the
   flow path down to the outlet gives the travel time of every cell.
   The largest travel time in a catchment is its time of concentration.
"""

import heapq
import math

import numpy as np
from numba import njit

SQRT2 = math.sqrt(2.0)

# D8 neighbour offsets (row, col)
DR = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int64)
DC = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int64)

# NRCS (NEH Part 630, Ch. 15) shallow-flow velocity coefficients, metric:
# V (m/s) = k * sqrt(S), S in m/m.
LAND_COVER_K = {
    "Forest with heavy ground litter": 0.76,
    "Minimum tillage cultivation, contour or strip crops, woodland": 1.52,
    "Short grass pasture": 2.13,
    "Cultivated straight row crops": 2.74,
    "Nearly bare and untilled, alluvial fans": 3.05,
    "Grassed waterway": 4.57,
    "Unpaved surface": 4.88,
    "Paved area or small upland gullies": 6.10,
}


# ----------------------------------------------------------------------------
# 1. Depression filling (Priority-Flood with a tiny gradient, Barnes et al. 2014)
# ----------------------------------------------------------------------------
@njit(cache=True)
def fill_depressions(z, valid, eps=1e-5):
    ny, nx = z.shape
    out = z.copy()
    closed = np.zeros((ny, nx), dtype=np.bool_)
    heap = [(0.0, np.int64(0))]
    heap.pop()
    for r in range(ny):
        for c in range(nx):
            if not valid[r, c]:
                continue
            edge = r == 0 or c == 0 or r == ny - 1 or c == nx - 1
            if not edge:
                for k in range(8):
                    if not valid[r + DR[k], c + DC[k]]:
                        edge = True
                        break
            if edge:
                closed[r, c] = True
                heapq.heappush(heap, (out[r, c], np.int64(r * nx + c)))
    while len(heap) > 0:
        e, i = heapq.heappop(heap)
        r = i // nx
        c = i % nx
        for k in range(8):
            rr = r + DR[k]
            cc = c + DC[k]
            if rr < 0 or cc < 0 or rr >= ny or cc >= nx:
                continue
            if closed[rr, cc] or not valid[rr, cc]:
                continue
            closed[rr, cc] = True
            if out[rr, cc] <= e:
                out[rr, cc] = e + eps
            heapq.heappush(heap, (out[rr, cc], np.int64(rr * nx + cc)))
    return out


# ----------------------------------------------------------------------------
# 2. D8 flow direction
# ----------------------------------------------------------------------------
@njit(cache=True)
def d8_flow(zf, valid, dx):
    ny, nx = zf.shape
    down = -np.ones(ny * nx, dtype=np.int64)
    step = np.zeros(ny * nx, dtype=np.float64)
    for r in range(ny):
        for c in range(nx):
            if not valid[r, c]:
                continue
            best = 0.0
            bi = -1
            bl = 0.0
            for k in range(8):
                rr = r + DR[k]
                cc = c + DC[k]
                if rr < 0 or cc < 0 or rr >= ny or cc >= nx:
                    continue
                if not valid[rr, cc]:
                    continue
                L = dx * (1.4142135623730951 if (DR[k] != 0 and DC[k] != 0) else 1.0)
                g = (zf[r, c] - zf[rr, cc]) / L
                if g > best:
                    best = g
                    bi = rr * nx + cc
                    bl = L
            down[r * nx + c] = bi
            step[r * nx + c] = bl if bi >= 0 else dx
    return down, step


# ----------------------------------------------------------------------------
# 3. Flow accumulation (number of cells draining through each cell, incl. itself)
# ----------------------------------------------------------------------------
@njit(cache=True)
def accumulation(down, valid_flat):
    n = down.size
    indeg = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if valid_flat[i] and down[i] >= 0:
            indeg[down[i]] += 1
    acc = np.zeros(n, dtype=np.float64)
    stack = np.empty(n, dtype=np.int64)
    top = 0
    for i in range(n):
        if valid_flat[i]:
            acc[i] = 1.0
            if indeg[i] == 0:
                stack[top] = i
                top += 1
    while top > 0:
        top -= 1
        i = stack[top]
        d = down[i]
        if d >= 0:
            acc[d] += acc[i]
            indeg[d] -= 1
            if indeg[d] == 0:
                stack[top] = d
                top += 1
    return acc


@njit(cache=True)
def upstream_mask(down, outlet, n):
    """Cells whose flow path passes through 'outlet' (the catchment)."""
    # follow each path with memo: 1 = reaches outlet, 0 = no, -1 unknown
    state = -np.ones(n, dtype=np.int8)
    state[outlet] = 1
    path = np.empty(n, dtype=np.int64)
    for s in range(n):
        if state[s] != -1:
            continue
        m = 0
        i = s
        while i >= 0 and state[i] == -1:
            path[m] = i
            m += 1
            i = down[i]
        res = 0 if i < 0 else state[i]
        for j in range(m):
            state[path[j]] = res
    return state == 1


@njit(cache=True)
def upstream_max_length(down, step, order_desc_acc):
    """Longest flow length from the divide down to each cell (metres)."""
    n = down.size
    up = np.zeros(n, dtype=np.float64)
    # process from upstream (small acc) to downstream (large acc)
    for t in range(order_desc_acc.size - 1, -1, -1):
        i = order_desc_acc[t]
        d = down[i]
        if d >= 0:
            v = up[i] + step[i]
            if v > up[d]:
                up[d] = v
    return up


# ----------------------------------------------------------------------------
# Helpers that work along flow paths with "pointer jumping" (fast, vectorised)
# ----------------------------------------------------------------------------
def sum_to_root(down, value):
    """For each cell, sum 'value' over itself and every cell below it on its
    flow path (the root cell contributes 'value' too; set it to 0 if needed)."""
    n = down.size
    nxt = np.where(down >= 0, down, n).astype(np.int64)
    nxt = np.append(nxt, n)
    s = np.append(value.astype(np.float64), 0.0)
    for _ in range(64):
        if np.all(nxt[:-1] == n):
            break
        s = s + s[nxt]
        nxt = nxt[nxt]
    return s[:-1]


def jump_k(down, k):
    """Index of the cell k steps downstream (stops at the last cell)."""
    n = down.size
    me = np.arange(n, dtype=np.int64)
    one = np.where(down >= 0, down, me)
    res = me.copy()
    p = one
    while k > 0:
        if k & 1:
            res = p[res]
        p = p[p]
        k >>= 1
    return res


def first_marked_downstream(down, marked):
    """For each cell, the first cell at or below it on its path that is marked."""
    n = down.size
    me = np.arange(n, dtype=np.int64)
    j = np.where(marked | (down < 0), me, down)
    for _ in range(64):
        jj = j[j]
        if np.array_equal(jj, j):
            break
        j = jj
    return j


def horn_slope(z, dx, valid):
    """Terrain slope (m/m) with Horn's 3x3 method. A missing neighbour (edge or
    no-data) is replaced by mirroring the opposite neighbour through the centre,
    so slopes at catchment edges are not underestimated."""
    zp = np.pad(np.where(valid, z, np.nan), 1, mode="constant", constant_values=np.nan)
    zc = zp[1:-1, 1:-1]
    H, W = zp.shape

    def raw(dr, dc):
        return zp[1 + dr:H - 1 + dr, 1 + dc:W - 1 + dc]

    def nb(dr, dc):
        a = raw(dr, dc)
        o = raw(-dr, -dc)
        a = np.where(np.isnan(a), 2 * zc - o, a)
        return np.where(np.isnan(a), zc, a)

    a, b, c = nb(-1, -1), nb(-1, 0), nb(-1, 1)
    d, f = nb(0, -1), nb(0, 1)
    g, h, i = nb(1, -1), nb(1, 0), nb(1, 1)
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dx)
    sl = np.sqrt(dzdx ** 2 + dzdy ** 2)
    return np.where(valid, np.nan_to_num(sl), 0.0)


# ----------------------------------------------------------------------------
# Main analysis
# ----------------------------------------------------------------------------
def analyse(
    z,
    valid,
    dx,
    outlet_rc=None,
    snap_m=300.0,
    channel_km2=0.5,
    subbasin_km2=None,
    overland_k=2.13,
    channel_n=0.035,
    depth_a=0.2,
    depth_b=0.3,
    min_slope=0.0005,
    n_bands=10,
    progress=None,
):
    """Run the whole spatial Tc analysis.

    z, valid : 2D arrays (elevation in m, True where data exists)
    dx       : cell size in m
    outlet_rc: (row, col) near the outlet, or None to use the largest-flow cell
    Returns a dict with grids and per-subbasin information.
    """
    def tell(msg, frac):
        if progress:
            progress(msg, frac)

    ny, nx = z.shape
    n = ny * nx
    z = z.astype(np.float64)
    valid = valid & np.isfinite(z)
    cell_km2 = dx * dx / 1e6

    tell("Filling pits in the DEM", 0.05)
    zf = fill_depressions(np.where(valid, z, 0.0), valid)
    tell("Finding flow directions", 0.2)
    down, step = d8_flow(zf, valid, float(dx))
    vflat = valid.ravel()
    tell("Counting upstream area", 0.3)
    acc = accumulation(down, vflat)

    # outlet
    if outlet_rc is None:
        outlet = int(np.argmax(np.where(vflat, acc, -1)))
    else:
        r0, c0 = outlet_rc
        rad = max(1, int(round(snap_m / dx)))
        r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
        c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
        win = acc.reshape(ny, nx)[r1:r2, c1:c2]
        rr, cc = np.unravel_index(np.argmax(win), win.shape)
        outlet = int((r1 + rr) * nx + (c1 + cc))

    tell("Tracing the catchment", 0.4)
    down_c = down.copy()
    down_c[outlet] = -1
    inside = upstream_mask(down_c, outlet, n) & vflat
    down_c = np.where(inside & (down_c >= 0) & inside[np.maximum(down_c, 0)], down_c, -1)
    down_c[~inside] = -1

    area_km2 = inside.sum() * cell_km2
    acc_km2 = acc * cell_km2

    # edge check: does the catchment touch the DEM edge or a no-data cell?
    ins2 = inside.reshape(ny, nx)
    edge_touch = bool(ins2[0, :].any() or ins2[-1, :].any() or ins2[:, 0].any() or ins2[:, -1].any())

    # ------------------------------------------------------------------
    tell("Working out flow speeds", 0.5)
    channel = inside & (acc_km2 >= channel_km2)
    s_terrain = np.maximum(horn_slope(z, dx, valid).ravel(), 0.001)
    # channel slope: drop over a reach of about 1 km downstream on the filled DEM.
    # A long reach smooths out flat spots left by pit filling (bridges, DSM trees).
    k8 = jump_k(down_c, max(8, int(round(1000.0 / dx))))
    length8 = sum_to_root(down_c, np.where(inside, step, 0.0))
    reach_len = length8 - length8[k8]
    zflat = zf.ravel()
    s_reach = np.where(reach_len > 0, (zflat - zflat[k8]) / np.maximum(reach_len, 1e-9), min_slope)
    s_reach = np.maximum(s_reach, min_slope)

    v_over = overland_k * np.sqrt(s_terrain)
    radius = depth_a * np.power(np.maximum(acc_km2, 1e-6), depth_b)
    v_chan = (1.0 / channel_n) * np.power(radius, 2.0 / 3.0) * np.sqrt(s_reach)
    vel = np.where(channel, np.clip(v_chan, 0.1, 5.0), np.clip(v_over, 0.01, 3.0))
    vel = np.where(inside, vel, np.nan)

    seg_t = np.where(inside & (down_c >= 0), step / np.where(inside, vel, 1.0), 0.0)
    seg_l = np.where(inside & (down_c >= 0), step, 0.0)

    tell("Adding up travel times", 0.6)
    T = sum_to_root(down_c, seg_t)  # seconds to basin outlet
    D = sum_to_root(down_c, seg_l)  # metres to basin outlet
    T = np.where(inside, T, np.nan)
    D = np.where(inside, D, np.nan)

    # ------------------------------------------------------------------
    tell("Splitting into subbasins", 0.7)
    if subbasin_km2 is None or subbasin_km2 <= 0:
        subbasin_km2 = max(channel_km2 * 2, area_km2 / 15.0)
    stream = inside & (acc_km2 >= subbasin_km2)
    dn = down_c
    inflow = np.bincount(dn[stream & (dn >= 0)], minlength=n)
    is_out = stream & (dn >= 0) & stream[np.maximum(dn, 0)] & (inflow[np.maximum(dn, 0)] >= 2)
    is_out[outlet] = True
    root = first_marked_downstream(dn, is_out)
    out_ids = np.flatnonzero(is_out)
    # number subbasins from upstream to downstream (by accumulation)
    out_ids = out_ids[np.argsort(acc[out_ids])]
    sb_num = np.zeros(n, dtype=np.int64)
    sb_num[out_ids] = np.arange(1, out_ids.size + 1)
    sub = np.where(inside, sb_num[root], 0)

    tell("Measuring flow paths", 0.8)
    zflat_orig = z.ravel()
    order = np.argsort(-acc)
    up_len = upstream_max_length(down_c, step, order.astype(np.int64))

    subbasins = []
    for o in out_ids:
        sid = int(sb_num[o])
        cells = np.flatnonzero(sub == sid)
        t_loc = T[cells] - T[o]
        d_loc = D[cells] - D[o]
        far = cells[int(np.argmax(d_loc))]
        slow = cells[int(np.argmax(t_loc))]
        path = trace_path(down_c, far, o)
        info = path_stats(path, zflat_orig, step, acc_km2, channel_km2)
        dn_o = dn[o]
        drains_to = int(sub[dn_o]) if dn_o >= 0 else 0
        subbasins.append(dict(
            id=sid,
            outlet=int(o),
            area_km2=cells.size * cell_km2,
            tc_velocity_h=float(np.nanmax(t_loc)) / 3600.0,
            path=path,
            slow_path=trace_path(down_c, slow, o),
            mean_elev=float(np.mean(zflat_orig[cells])),
            outlet_elev=float(zflat_orig[o]),
            mean_slope=float(np.mean(s_terrain[cells])),
            drains_to=drains_to,
            **info,
        ))

    basin_path = trace_path(down_c, int(np.nanargmax(D)), outlet)
    basin = dict(
        id=0,
        outlet=outlet,
        area_km2=area_km2,
        tc_velocity_h=float(np.nanmax(T)) / 3600.0,
        path=basin_path,
        slow_path=trace_path(down_c, int(np.nanargmax(T)), outlet),
        mean_elev=float(np.mean(zflat_orig[inside])),
        outlet_elev=float(zflat_orig[outlet]),
        mean_slope=float(np.mean(s_terrain[inside])),
        drains_to=0,
        **path_stats(basin_path, zflat_orig, step, acc_km2, channel_km2),
    )

    # ------------------------------------------------------------------
    tell("Building isochrones and the time-area curve", 0.9)
    Th = T / 3600.0
    tc = basin["tc_velocity_h"]
    band_w = nice_step(tc / n_bands)
    bands = np.where(inside, np.floor(np.nan_to_num(Th) / band_w).astype(np.int64) + 1, 0)

    tsorted = np.sort(Th[inside])
    nsteps = 40
    times = np.linspace(0, tc, nsteps + 1)
    cum = np.searchsorted(tsorted, times, side="right") * cell_km2
    time_area = dict(time_h=times, cum_km2=cum)

    tell("Done", 1.0)
    return dict(
        shape=(ny, nx), dx=dx,
        inside=ins2, travel_h=Th.reshape(ny, nx), velocity=vel.reshape(ny, nx),
        flowlen_m=D.reshape(ny, nx), sub=sub.reshape(ny, nx), bands=bands.reshape(ny, nx),
        band_w=band_w, channel=channel.reshape(ny, nx), stream=stream.reshape(ny, nx),
        down=down_c, acc_km2=acc_km2, basin=basin, subbasins=subbasins,
        time_area=time_area, edge_touch=edge_touch, subbasin_km2=subbasin_km2,
        channel_km2=channel_km2,
    )


def trace_path(down, start, stop):
    path = [int(start)]
    i = int(start)
    guard = 0
    while i != stop and down[i] >= 0 and guard < 10_000_000:
        i = int(down[i])
        path.append(i)
        guard += 1
    return np.array(path, dtype=np.int64)


def path_stats(path, z, step, acc_km2, channel_km2):
    """Length, drop and slopes along a flow path, plus the overland/channel split
    used by the Kerby-Kirpich method."""
    if path.size < 2:
        return dict(length_m=0.0, drop_m=0.0, slope=0.0, slope_1085=0.0,
                    overland_len_m=0.0, overland_drop_m=0.0,
                    channel_len_m=0.0, channel_drop_m=0.0)
    seg = step[path[:-1]]
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    zz = z[path]
    drop = float(max(zz[0] - zz[-1], 0.0))
    # 10-85 slope (USGS): elevations at 10% and 85% of length from the outlet
    dist_from_outlet = L - cum
    z10 = np.interp(0.10 * L, dist_from_outlet[::-1], zz[::-1])
    z85 = np.interp(0.85 * L, dist_from_outlet[::-1], zz[::-1])
    s1085 = max((z85 - z10) / (0.75 * L), 0.0) if L > 0 else 0.0
    # overland part: from the top until the path first reaches a channel cell,
    # capped at 365 m (upper limit of the Kerby equation)
    ch = np.flatnonzero(acc_km2[path] >= channel_km2)
    j = int(ch[0]) if ch.size else path.size - 1
    lov = min(float(cum[j]), 365.0)
    jo = int(np.searchsorted(cum, lov, side="right")) - 1
    jo = min(max(jo, 0), path.size - 1)
    lov = float(cum[jo])
    zov = float(max(zz[0] - zz[jo], 0.0))
    return dict(
        length_m=L, drop_m=drop, slope=drop / L if L > 0 else 0.0, slope_1085=float(s1085),
        overland_len_m=lov, overland_drop_m=zov,
        channel_len_m=L - lov, channel_drop_m=float(max(zz[jo] - zz[-1], 0.0)),
    )


def nice_step(x):
    """Round a time step (hours) to a friendly value."""
    if x <= 0 or not np.isfinite(x):
        return 1.0
    choices = [1/60, 2/60, 5/60, 10/60, 15/60, 0.25, 0.5, 1, 2, 3, 4, 6, 12, 24, 48]
    for c in choices:
        if c >= x * 0.999:
            return c
    return float(math.ceil(x / 24) * 24)
