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

## How to use it

1. Choose how to define the catchment:
   - **Click an outlet on the map.** The app traces everything that drains to that point.
   - **Upload a catchment boundary** (zipped shapefile, GeoJSON, GeoPackage or KML).
   - **Try the sample DEM** (made-up test terrain).
2. Choose the DEM: **Copernicus 30 m** is downloaded automatically from the free public AWS bucket, or upload your own GeoTIFF.
3. Adjust the settings if you want (land cover, Manning's n, channel and subbasin thresholds, CN, C, Kerby N).
4. Press **Run analysis**.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run takes about 10 to 20 seconds longer while the fast terrain functions are compiled.

## Put it online (Streamlit Community Cloud)

1. Push this folder to a new GitHub repository.
2. Go to share.streamlit.io, choose **New app**, pick the repository and `app.py`.
3. Deploy. No API keys are needed.

The free cloud tier has about 1 GB of memory. The app automatically switches to coarser cells (60 m, 90 m and so on) for big areas, so it stays within about 6 million cells.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit user interface, maps, charts and downloads |
| `tc_core.py` | Terrain engine: pit filling, D8 flow direction, flow accumulation, flow speeds, travel times, subbasins, isochrones, time–area curve |
| `tc_formulas.py` | The empirical Tc formulas in SI units, with validity checks |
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

The Copernicus download could not be tested where this was built (no internet access there), so try a real outlet first when you deploy it.

## Planned next

Land cover map (ESA WorldCover) instead of one class, a "what if" land use slider, rainfall IDF and Rational Method peak flow, click-anywhere travel time, a unit hydrograph from the isochrones, and a sensitivity check for thresholds and DEM resolution.
