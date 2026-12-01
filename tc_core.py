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
# Stream order (Strahler)
# ----------------------------------------------------------------------------
@njit(cache=True)
def strahler(down, stream, order_up):
    """Strahler order for stream cells. 'order_up' lists cells from upstream to
    downstream (ascending flow accumulation)."""
    n = down.size
    maxin = np.zeros(n, dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    out = np.zeros(n, dtype=np.int64)
    for t in range(order_up.size):
        i = order_up[t]
        if not stream[i]:
            continue
        if maxin[i] == 0:
            o = 1
        elif cnt[i] >= 2:
            o = maxin[i] + 1
        else:
            o = maxin[i]
        out[i] = o
        d = down[i]
        if d >= 0 and stream[d]:
            if o > maxin[d]:
                maxin[d] = o
                cnt[d] = 1
            elif o == maxin[d]:
                cnt[d] += 1
    return out


# ----------------------------------------------------------------------------
# Stage 1: terrain (slow, done once)
# ----------------------------------------------------------------------------
def terrain(z, valid, dx, outlet_rc=None, snap_m=300.0, subbasin_km2=None, progress=None):
    """Pit filling, flow direction, catchment, subbasins and flow paths.

    z, valid : 2D arrays (elevation in m, True where data exists)
    dx       : cell size in m
    outlet_rc: (row, col) near the outlet, or None to use the largest-flow cell
    """
    def tell(msg, frac):
        if progress:
            progress(msg, frac)

    ny, nx = z.shape
    n = ny * nx
    valid = valid & np.isfinite(z)
    z = np.where(valid, z, 0.0).astype(np.float64)
    cell_km2 = dx * dx / 1e6

    tell("Filling pits in the DEM", 0.1)
    zf = fill_depressions(z, valid)
    tell("Finding flow directions", 0.35)
    down, step = d8_flow(zf, valid, float(dx))
    vflat = valid.ravel()
    tell("Counting upstream area", 0.5)
    acc = accumulation(down, vflat)

    if outlet_rc is None:
        outlet = int(np.argmax(np.where(vflat, acc, -1)))
    else:
        r0, c0 = outlet_rc
        rad = max(0, int(round(snap_m / dx)))
        r1, r2 = max(0, r0 - rad), min(ny, r0 + rad + 1)
        c1, c2 = max(0, c0 - rad), min(nx, c0 + rad + 1)
        win = acc.reshape(ny, nx)[r1:r2, c1:c2]
        rr, cc = np.unravel_index(np.argmax(win), win.shape)
        outlet = int((r1 + rr) * nx + (c1 + cc))

    tell("Tracing the catchment", 0.6)
    down_c = down.copy()
    down_c[outlet] = -1
    inside = upstream_mask(down_c, outlet, n) & vflat
    down_c = np.where(inside & (down_c >= 0) & inside[np.maximum(down_c, 0)], down_c, -1)
    down_c[~inside] = -1
    area_km2 = inside.sum() * cell_km2
    acc_km2 = acc * cell_km2
    ins2 = inside.reshape(ny, nx)
    edge_touch = bool(ins2[0, :].any() or ins2[-1, :].any() or ins2[:, 0].any() or ins2[:, -1].any())

    tell("Measuring slopes", 0.7)
    s_terrain = np.maximum(horn_slope(z, dx, valid).ravel(), 0.001)
    seg_l = np.where(inside & (down_c >= 0), step, 0.0)
    D = sum_to_root(down_c, seg_l)  # flow length to the outlet (m)
    # channel slope: drop over about 1 km downstream on the filled DEM.
    # A long reach smooths out flat spots left by pit filling (bridges, DSM trees).
    kk = jump_k(down_c, max(8, int(round(1000.0 / dx))))
    reach_len = D - D[kk]
    s_reach = np.where(reach_len > 0, (zf.ravel() - zf.ravel()[kk]) / np.maximum(reach_len, 1e-9), 0.0)

    tell("Splitting into subbasins", 0.8)
    if subbasin_km2 is None or subbasin_km2 <= 0:
        subbasin_km2 = max(100 * cell_km2, area_km2 / 15.0)
    stream = inside & (acc_km2 >= subbasin_km2)
    inflow = np.bincount(down_c[stream & (down_c >= 0)], minlength=n)
    dnm = np.maximum(down_c, 0)
    is_out = stream & (down_c >= 0) & stream[dnm] & (inflow[dnm] >= 2)
    is_out[outlet] = True
    root = first_marked_downstream(down_c, is_out)
    # merge very small subbasins (short reaches between two close junctions)
    # into the subbasin downstream of them
    cnt = np.bincount(root[inside], minlength=n)
    small = is_out & (cnt * cell_km2 < 0.2 * subbasin_km2)
    small[outlet] = False
    if small.any():
        is_out &= ~small
        root = first_marked_downstream(down_c, is_out)
    out_ids = np.flatnonzero(is_out)
    out_ids = out_ids[np.argsort(acc[out_ids])]
    sb_num = np.zeros(n, dtype=np.int64)
    sb_num[out_ids] = np.arange(1, out_ids.size + 1)
    sub = np.where(inside, sb_num[root], 0)

    tell("Finding stream order and flow paths", 0.9)
    order_up = np.argsort(acc, kind="stable").astype(np.int64)
    show_km2 = max(area_km2 / 400.0, 25 * cell_km2)
    net = inside & (acc_km2 >= show_km2)
    sorder = strahler(down_c, net, order_up)

    zflat = z.ravel()
    subs = []
    for o in out_ids:
        sid = int(sb_num[o])
        cells = np.flatnonzero(sub == sid)
        d_loc = D[cells] - D[o]
        far = cells[int(np.argmax(d_loc))]
        dn_o = down_c[o]
        subs.append(dict(
            id=sid, outlet=int(o), cells=cells, area_km2=cells.size * cell_km2,
            path=trace_path(down_c, far, o),
            mean_elev=float(zflat[cells].mean()), outlet_elev=float(zflat[o]),
            mean_slope=float(s_terrain[cells].mean()),
            drains_to=int(sub[dn_o]) if dn_o >= 0 else 0,
        ))
    in_cells = np.flatnonzero(inside)
    basin = dict(
        id=0, outlet=outlet, cells=in_cells, area_km2=area_km2,
        path=trace_path(down_c, int(in_cells[np.argmax(D[in_cells])]), outlet),
        mean_elev=float(zflat[in_cells].mean()), outlet_elev=float(zflat[outlet]),
        mean_slope=float(s_terrain[in_cells].mean()), drains_to=0,
        max_elev=float(zflat[in_cells].max()),
    )
    tell("Terrain ready", 1.0)
    return dict(
        shape=(ny, nx), dx=float(dx), cell_km2=cell_km2, z=zflat, zf=zf.ravel(),
        down=down_c, step=step, inside=inside, acc_km2=acc_km2, outlet=outlet,
        area_km2=area_km2, edge_touch=edge_touch, s_terrain=s_terrain, s_reach=s_reach,
        D=D, sub=sub, subbasin_km2=subbasin_km2, stream=stream, net=net, sorder=sorder,
        show_km2=show_km2, basin=basin, subbasins=subs,
    )


# ----------------------------------------------------------------------------
# Stage 2: flow speeds and travel times (fast, redone whenever settings change)
# ----------------------------------------------------------------------------
def travel(T, overland_k=2.13, channel_km2=0.5, channel_n=0.035, depth_a=0.2,
           depth_b=0.3, min_slope=0.0005, n_bands=10):
    """overland_k can be one number or an array with one value per cell."""
    inside, down, step = T["inside"], T["down"], T["step"]
    channel = inside & (T["acc_km2"] >= channel_km2)
    s_reach = np.maximum(T["s_reach"], min_slope)
    v_over = np.asarray(overland_k) * np.sqrt(T["s_terrain"])
    radius = depth_a * np.power(np.maximum(T["acc_km2"], 1e-6), depth_b)
    v_chan = (1.0 / channel_n) * np.power(radius, 2.0 / 3.0) * np.sqrt(s_reach)
    vel = np.where(channel, np.clip(v_chan, 0.1, 5.0), np.clip(v_over, 0.01, 3.0))
    vel = np.where(inside, vel, np.nan)
    seg_t = np.where(inside & (down >= 0), step / np.where(inside, vel, 1.0), 0.0)
    Ts = sum_to_root(down, seg_t)
    Th = np.where(inside, Ts / 3600.0, np.nan)

    zflat = T["z"]

    def info(item):
        o = item["outlet"]
        cells = item["cells"]
        t_loc = Th[cells] - Th[o]
        slow = cells[int(np.argmax(t_loc))]
        d = dict(item)
        d.pop("cells")
        d["tc_velocity_h"] = float(np.max(t_loc))
        d["slow_path"] = trace_path(down, slow, o)
        d.update(path_stats(item["path"], zflat, step, T["acc_km2"], channel_km2))
        return d

    basin = info(T["basin"])
    subs = [info(s) for s in T["subbasins"]]

    tc = basin["tc_velocity_h"]
    band_w = nice_step(tc / n_bands)
    tin = Th[inside]
    tsorted = np.sort(tin)
    times = np.linspace(0, tc, 41)
    cum = np.searchsorted(tsorted, times, side="right") * T["cell_km2"]
    return dict(
        vel=vel, travel_h=Th, channel=channel, basin=basin, subbasins=subs,
        band_w=band_w, time_area=dict(time_h=times, cum_km2=cum),
        v_overland_mean=float(np.nanmean(vel[inside & ~channel])) if (inside & ~channel).any() else float("nan"),
        v_channel_mean=float(np.nanmean(vel[channel])) if channel.any() else float("nan"),
        channel_share=float(channel[inside].mean()),
    )


def analyse(z, valid, dx, outlet_rc=None, snap_m=300.0, subbasin_km2=None, progress=None, **kw):
    """Both stages in one call (kept for scripts and tests)."""
    T = terrain(z, valid, dx, outlet_rc, snap_m, subbasin_km2, progress)
    R = travel(T, **kw)
    return T, R


# ----------------------------------------------------------------------------
# Extras: click-a-point, Clark unit hydrograph, scenarios
# ----------------------------------------------------------------------------
def point_info(T, R, idx):
    if idx < 0 or idx >= T["inside"].size or not T["inside"][idx]:
        return None
    path = trace_path(T["down"], idx, T["outlet"])
    return dict(
        idx=int(idx), travel_h=float(R["travel_h"][idx]), dist_km=float(T["D"][idx]) / 1000.0,
        elev=float(T["z"][idx]), drop=float(T["z"][idx] - T["z"][T["outlet"]]),
        subbasin=int(T["sub"][idx]), path=path,
        upstream_km2=float(T["acc_km2"][idx]),
    )


def clark_uh(travel_h_inside, cell_km2, R_h, D_h, steps_per_tc=40):
    """Clark unit hydrograph for 1 cm of excess rain falling evenly over D hours.

    1. Time-area histogram from the travel-time map (area reaching the outlet in each time step).
    2. Turn each slice of area into inflow for 1 cm of rain.
    3. Route the inflow through a linear reservoir with storage coefficient R
       (O2 = C I + (1 - C) O1, C = dt / (R + dt / 2)).
    4. Average over D hours to get the D-hour unit hydrograph.
    """
    t = travel_h_inside[np.isfinite(travel_h_inside)]
    tc = float(t.max())
    m = max(1, int(math.ceil(D_h / max(tc / steps_per_tc, 1e-6))))
    dt = D_h / m
    nb = int(math.ceil(tc / dt)) + 1
    inc, _ = np.histogram(t, bins=np.arange(nb + 1) * dt)
    inc = inc * cell_km2
    I = inc * 1e6 * 0.01 / (dt * 3600.0)  # m3/s for 1 cm over each slice
    C = dt / (R_h + 0.5 * dt)
    out = []
    o = 0.0
    j = 0
    peak = 0.0
    while True:
        i_now = I[j] if j < I.size else 0.0
        o = C * i_now + (1 - C) * o
        out.append(o)
        peak = max(peak, o)
        j += 1
        if j > I.size and (o < 0.001 * peak or j > 100000):
            break
    O = np.array(out)
    U = np.convolve(O, np.ones(m) / m)[: O.size + m - 1]
    times = np.arange(U.size + 1) * dt
    U = np.concatenate([[0.0], U])
    area = inc.sum()
    vol_cm = U.sum() * dt * 3600.0 / (area * 1e6) * 100.0 if area > 0 else float("nan")
    return dict(time_h=times, q=U, dt=dt, peak=float(U.max()), tp=float(times[int(np.argmax(U))]),
                volume_cm=vol_cm, tc=tc)


def scenario_k(T, R, base_k, target_k, percent, pattern, seed=11):
    """Change 'percent' of the catchment to a new land cover (new overland k).
    pattern: 'Near streams first', 'Near the outlet first' or 'Scattered'."""
    inside = T["inside"]
    cells = np.flatnonzero(inside)
    nconv = int(round(cells.size * percent / 100.0))
    k = np.full(inside.size, float(base_k))
    changed = np.zeros(inside.size, dtype=bool)
    if nconv <= 0:
        return k, changed
    if pattern == "Near the outlet first":
        rank = T["D"][cells]
    elif pattern == "Scattered":
        rank = np.random.default_rng(seed).random(cells.size)
    else:
        ch = R["channel"]
        first = first_marked_downstream(T["down"], ch)
        dist = T["D"] - T["D"][first]
        dist = np.where(ch[first], dist, T["D"])
        rank = dist[cells]
    pick = cells[np.argsort(rank, kind="stable")[:nconv]]
    k[pick] = target_k
    changed[pick] = True
    return k, changed


def coarsen(z, valid, factor):
    """Block-average a DEM by an integer factor (for the resolution check)."""
    ny, nx = z.shape
    ny2, nx2 = ny // factor, nx // factor
    zz = np.where(valid, z, np.nan)[: ny2 * factor, : nx2 * factor]
    zz = zz.reshape(ny2, factor, nx2, factor)
    with np.errstate(all="ignore"):
        m = np.nanmean(zz, axis=(1, 3))
    return m, np.isfinite(m)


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
