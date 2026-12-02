# Spatial Time of Concentration Calculator

A Streamlit app that maps the **travel time** from every point of a catchment to its outlet, and reports the **time of concentration (Tc)** of the catchment and its subbasins.

It uses one published method, the **NRCS velocity method** (USDA-NRCS 2010, National Engineering Handbook Part 630, Chapter 15), applied to every DEM cell:
- sheet flow for the first 100 ft of each flow path
- shallow concentrated flow, V = k√S
- channel flow by Manning's equation at bankfull

The method is **static**: speeds do not depend on the intensity of a particular storm.

## Three steps

1. **Catchment.** Upload your own boundary (zipped shapefile, GeoJSON, KML or GeoPackage) and DEM, or use Copernicus GLO-30 as a fallback. The app checks how well the boundary and the DEM agree.
2. **Land cover and flow settings.** Upload your own supervised land cover map (or use ESA WorldCover as a fallback) and match each class to an NRCS flow type. Then enter the 2-year 24-hour rainfall and the bankfull depth at the outlet; both are required.
3. **Results.** Travel time map with isochrones, flow speed map, subbasin Tc, time–area curve, a cross-check against empirical formulas, a sensitivity check, and downloads (Excel with settings and sources, GeoTIFFs, shapefiles, GeoJSON, PNG).

**Best results come from your own data:** boundary, bare-earth DEM, supervised land cover, and measured outlet depth. Global datasets are only a fallback.

The full method, the source of every setting, the limitations and the references are in `help.md`, which is also shown in the app.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | What it does |
|---|---|
| `app.py` | The three-step app |
| `tc_core.py` | Terrain processing (pit filling, D8, catchment, subbasins) and travel time engine |
| `tc_formulas.py` | Empirical Tc formulas used as a cross-check |
| `landcover.py` | NRCS flow types, ESA WorldCover access, land cover to parameter maps |
| `geo_io.py` | DEM download and reprojection, map layers, GeoTIFF and shapefile export |
| `help.md` | Method, settings and sources, limitations, references |
| `sample_data/` | A synthetic DEM and land cover map for trying the app |
