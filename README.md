# Spatial Time of Concentration Calculator

A free, light web app that maps **how long water takes to reach the outlet from every point in a catchment**.

Most tools give time of concentration (Tc) as one number. This app also gives you:

- a **travel-time map** of the whole catchment
- **isochrones** (lines of equal travel time)
- **Tc for the whole basin and for every subbasin**
- a side-by-side **comparison of 8 methods**, with a warning when a formula is used outside its tested range
- the **time–area curve**, ready for the Clark unit hydrograph
- **HEC-HMS parameters** for each subbasin (SCS lag, Clark Tc and R)
- downloads: Excel, GeoTIFF, GeoJSON, shapefiles and a PNG map

## How to use it: 8 steps, in order

A step bar at the top shows where you are. Each step opens once the step before it is done, and **Back / Next** buttons move you along.

1. **Location.** Use the map tools (same as IMD Data Puller): 📍 place the outlet, ⬠ or ▭ draw the catchment outline, 🔍 search a place. Or type coordinates, upload a boundary file, or try the sample DEM. Choose Copernicus 30 m (downloaded automatically) or upload your own DEM.
2. **Terrain and streams.** Check the traced catchment, the streams (thicker = higher Strahler order), the subbasins and the longest flow path. Change the subbasin size if needed.
3. **Flow speeds.** Choose land cover, channel threshold, Manning's n and channel size. See the flow speed of every cell.
4. **Travel time and Tc.** Travel-time map with colour bands and labelled isochrones. Click any point to see its travel time and the path to the outlet. Compare Tc from 8 methods.
5. **Subbasins and HEC-HMS.** Tc of every subbasin (map and table), SCS lag and Clark Tc and R.
6. **Flood response.** (A) Time–area curve, (B) Clark unit hydrograph with a volume check, (C) design rainfall from an IDF formula or table, Rational Method peaks for 2 to 100 years, and a design flood hydrograph.
7. **What if?** (A) Change a percentage of the catchment to another land cover (near streams first, near the outlet first, or scattered) and compare Tc, the time–area curve and the unit hydrograph. (B) Sensitivity check showing which setting Tc depends on most.
8. **Downloads.** Excel (all tables), GeoTIFFs, GeoJSON and shapefiles, and PNG maps.

The slow DEM work is done once in step 2. Changing settings in later steps takes about a second.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run takes about 10 to 20 seconds longer while the fast terrain functions are compiled.

## Light and dark mode

Use the ☀️ Light / 🌙 Dark / 💻 System switch at the top right. Every map also has a background picker: Light map, Dark map, Street map or Satellite. The colours are set in `.streamlit/config.toml`.

## Updating the app on Streamlit Cloud

Replace **all** files, including `.streamlit/config.toml`, then **reboot** the app (Manage app → ⋮ → Reboot app). If the server still holds an older copy of a file, the app reloads it automatically and, if that is not enough, tells you which file is out of date.

## Put it online (Streamlit Community Cloud)

1. Push this folder to a new GitHub repository.
2. Go to share.streamlit.io, choose **New app**, pick the repository and `app.py`.
3. Deploy. No API keys are needed.

The free cloud tier has about 1 GB of memory. The app automatically switches to coarser cells (60 m, 90 m and so on) for big areas, so it stays within about 6 million cells.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit user interface, maps, charts and downloads |
| `tc_core.py` | Engine. Stage 1 (terrain): pit filling, D8 flow direction, accumulation, catchment, subbasins, stream order. Stage 2 (travel): flow speeds, travel times, Tc, time–area curve. Also the Clark unit hydrograph, land use scenarios and click-a-point |
| `tc_formulas.py` | The empirical Tc formulas in SI units with validity checks, the IDF formula and table, and the Rational Method |
| `geo_io.py` | Copernicus DEM download, reprojection to UTM, vector and raster outputs |
| `help.md` | The plain-English explanation shown inside the app |
| `sample_data/sample_dem.tif` | Synthetic test terrain |

## Method in brief

- **Overland flow:** NRCS velocity relation V = k √S (NEH Part 630, Ch. 15), with k from the chosen land cover.
- **Channel flow:** Manning's equation. The hydraulic radius grows with upstream area: R = a × A^b (defaults a = 0.2 m, b = 0.3), which roughly represents bankfull flow.
- **Channel slope** is measured over about 1 km downstream on the pit-filled DEM. This stops flat spots left by pit filling from giving unrealistically slow channels.
- **Travel time** of each cell is the sum of (step length ÷ speed) along its D8 flow path to the outlet. **Tc is the largest travel time.** Subbasin Tc is measured to each subbasin's own outlet.

## Checks done

- Travel time on a simple uniform slope matches the hand calculation L ÷ V, for both overland (NRCS) and channel (Manning) flow.
- Formula outputs were checked against hand calculations. Kirpich and the IRC SP-13 form give the same answer, as they should, because they are the same equation in different units.
- The outlet, boundary and uploaded-DEM paths give the same catchment area for the sample terrain.
- The Clark unit hydrograph holds 1 cm of runoff (volume check 0.999 cm).
- Rational Method peaks match a hand calculation (25-year: i = 24.9 mm/h, Q = 315 m³/s for the sample).
- All 8 steps were clicked through in a browser.

The Copernicus download could not be tested where this was built (no internet access there), so try a real outlet first when you deploy it.

## Planned next

A land cover map (for example ESA WorldCover) instead of one land cover class for the whole catchment.
