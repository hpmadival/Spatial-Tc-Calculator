### What this tool does

It maps the **travel time** from every point of a catchment to its outlet, and reports the **time of concentration (Tc)**: the largest of those travel times. It is a **static** method. Flow speeds depend on terrain, land cover and channel size, not on the rainfall intensity of a particular storm.

The approach (a velocity field on a DEM, summed along flow paths) follows Maidment et al. (1996) and Melesse and Graham (2004). The speeds come from one source, the NRCS velocity method (USDA-NRCS, 2010, NEH Part 630 Chapter 15).

### Inputs

| Input | Recommended | Fallback |
|---|---|---|
| Catchment boundary | Your own (survey, published basin map, careful delineation) | None: required |
| DEM | Your own bare-earth DEM | Copernicus GLO-30 (a surface model, includes trees and buildings) |
| Land cover | Your own supervised classification | ESA WorldCover 2021 v200 (overall accuracy about 77 percent; Zanaga et al., 2022) |
| 2-year 24-hour rainfall P2 | Station frequency analysis or IMD data | None: required |
| Bankfull depth at the outlet | Surveyed cross-section, gauging station or field visit | None: required |

### Method, step by step

1. **Catchment.** The boundary is taken as the true catchment. The outlet is the cell inside it with the largest upstream area, or the point you give.
2. **Pit filling.** The DEM is clipped to the boundary and pits are filled with a Priority-Flood (Barnes et al., 2014). Water then goes where the DEM sends it. *Check:* any part of the boundary that the DEM drains out of the boundary somewhere other than the outlet is left out, reported and shown in grey. It is not forced to the outlet, because that would route water across artificially raised, flat ground and distort Tc. A large share left out means the boundary and the DEM disagree.
3. **Flow directions.** D8, the steepest of the eight neighbours (O'Callaghan and Mark, 1984). Terrain slope from Horn's (1981) method.
4. **Flow types along each path** (NEH 630 Ch. 15):
   - **Sheet flow**, the first 100 ft (30.5 m) of every flow path:  Tt = 0.007 (n L)^0.8 / (P2^0.5 S^0.4), with Tt in hours, L in ft and P2 in inches (eq. 15-8). Manning's n for sheet flow comes from TR-55 (1986) Table 3-1.
   - **Shallow concentrated flow**, after that until a channel:  V = k √S, with k from Table 15-3 for the NRCS surface type matched to each land cover class.
   - **Channel flow**, where the upstream area exceeds the channel start area, and in mapped water bodies:  Manning's equation V = R^(2/3) S^(1/2) / n at bankfull flow. R is taken as the bankfull mean depth, a fair approximation for wide channels (Chow, 1959). The depth along the network follows a regional curve, d = d(outlet) × (A / A outlet)^b (Dunne and Leopold, 1978). Channel slope is the drop over about 1 km downstream on the filled DEM.
5. **Travel time.** Time to cross a cell = flow length ÷ speed. Summed along the flow path to the outlet, this gives each cell's travel time. **Tc = the largest travel time.** Each subbasin's Tc is the largest travel time to its own outlet.
6. **Isochrones** are lines of equal travel time, drawn from the travel time grid. Their spacing is only a display choice (automatic: about 8 lines) and does not change Tc. For display, bands and lines are lightly smoothed (a Gaussian filter of 1.5 cells inside the catchment) and loops shorter than 12 cells are dropped; Tc and all downloaded grids use the unsmoothed values. The **time–area curve** is the share of the catchment that reaches the outlet within each time (the basis of the time–area method; Maidment et al., 1996).

### Getting your inputs

The tool gives **no general value** for anything that describes your own catchment. Each of these must come from data for your site; the app asks questions and has small calculators to help.

| Input | How to get it | Method and source |
|---|---|---|
| 2-year 24-hour rainfall P2 | Annual maximum daily rainfall from a rain gauge (best), or from IMD gridded rainfall (0.25°, Pai et al., 2014), or a published frequency analysis | Gumbel distribution by the method of moments, frequency factor K = −0.164 for 2 years (Chow, Maidment and Mays, 1988). Fixed-day (08:30 to 08:30) totals × 1.13 to get a true 24-hour maximum (Hershfield, 1961). Gridded values are areal averages, usually lower than gauge values |
| Bankfull mean depth at the outlet | Surveyed cross-section from a gauging station (CWC or state department), bridge or weir drawings, or a field visit using bankfull indicators | Mean depth = bankfull area ÷ bankfull top width. Bankfull indicators: top of point bars, change to permanent vegetation, break in bank slope (Harrelson et al., 1994). Bankfull flow recurs about every 1 to 2 years (Dunne and Leopold, 1978) |
| Regional curve exponent b | Bankfull depth at a second site with a known drainage area, or a published regional curve | b = ln(d1/d2) ÷ ln(A1/A2). Without data, 0.30, with 0.30 to 0.42 tested in the sensitivity check (Dunne and Leopold, 1978) |
| Manning's n of the channels | Description of the main channel (bed material, winding, pools, weeds) | Chow (1959) Table 5-6; check against the photographs of measured channels in Barnes (1967) |
| Channel start area | Where the smallest channels start on satellite images or Survey of India 1:50,000 toposheets | NEH 630 Ch. 15: channel flow begins where channels are visible on photographs or maps |

The app records where each value came from and writes it into the "Settings and sources" sheet of the Excel download.

### Settings and where they come from

| Setting | Default | Source |
|---|---|---|
| k for shallow flow | By NRCS surface type | NEH 630 Ch. 15, Table 15-3 |
| Sheet flow n | By NRCS surface type | TR-55 (1986), Table 3-1 |
| Sheet flow length | 100 ft | NEH 630 Ch. 15 |
| Channel Manning's n | 0.040 | Chow (1959): normal value for clean winding streams and gravel-bed mountain streams |
| Regional curve exponent b | 0.30 | Dunne and Leopold (1978); published regional curves give about 0.3 to 0.42 |
| Bankfull depth at the outlet | None | Your measurement |
| Channel start area | 0.5 km² | Your choice. NEH 630 says channels start where they are visible on aerial photographs or maps, so check the drawn streams against the satellite background |
| Minimum slope | 0.0005 | A numerical floor (a zero slope gives an infinite time), tested in the sensitivity check |

No speeds are capped. Unrealistic speeds (channel speeds above 5 m/s) are reported instead.

### Checks the app makes

- How much of your boundary drains to the outlet (the rest is left out and mapped), and how much of the catchment pit filling raised by more than 1 m.
- Share of the boundary without DEM data.
- Share of channel cells faster than 5 m/s, share of cells on the minimum slope, share of water bodies.
- **Formula cross-check:** Kirpich (1940), IRC SP-13 (2004), Bransby Williams and Giandotti (1934), each with its tested range. Formulas can differ from each other by several hundred percent (Grimaldi et al., 2012), so they are a cross-check only.
- **Sensitivity:** each uncertain setting changed on its own across a range from the literature, plus a DEM cell size twice as coarse.

### Limitations (state these when you report results)

- Static: speeds do not change with storm intensity. In real storms, Tc tends to get shorter as rainfall intensity rises.
- Lakes and reservoirs are treated as channels. Their storage, which slows water down, is not represented.
- Matching land cover classes to the NRCS surface types is a judgement (the table was written for US land uses).
- Results depend on the DEM; a surface model (Copernicus) includes trees and buildings.
- A map Tc should be validated against observed lag times (rainfall to peak flow) on gauged catchments before it is used for design.

### References

- Barnes, R., Lehman, C., Mulla, D. (2014). Priority-flood: An optimal depression-filling and watershed-labeling algorithm for digital elevation models. *Computers & Geosciences*, 62, 117–127.
- Barnes, H.H. (1967). Roughness characteristics of natural channels. USGS Water-Supply Paper 1849.
- Chow, V.T. (1959). *Open-Channel Hydraulics*. McGraw-Hill, New York.
- Chow, V.T., Maidment, D.R., Mays, L.W. (1988). *Applied Hydrology*. McGraw-Hill, New York.
- Dunne, T., Leopold, L.B. (1978). *Water in Environmental Planning*. W.H. Freeman, San Francisco.
- European Space Agency (2021). Copernicus DEM GLO-30. doi:10.5270/ESA-c5d3d65.
- Giandotti, M. (1934). Previsione delle piene e delle magre dei corsi d'acqua. *Memorie e Studi Idrografici*, 8, 107–117.
- Grimaldi, S., Petroselli, A., Tauro, F., Porfiri, M. (2012). Time of concentration: a paradox in modern hydrology. *Hydrological Sciences Journal*, 57(2), 217–228.
- Harrelson, C.C., Rawlins, C.L., Potyondy, J.P. (1994). Stream channel reference sites: an illustrated guide to field technique. USDA Forest Service General Technical Report RM-245.
- Hershfield, D.M. (1961). Rainfall frequency atlas of the United States. Technical Paper 40, US Weather Bureau, Washington, DC.
- Horn, B.K.P. (1981). Hill shading and the reflectance map. *Proceedings of the IEEE*, 69(1), 14–47.
- Indian Roads Congress (2004). IRC SP-13: Guidelines for the Design of Small Bridges and Culverts. New Delhi.
- Kirpich, Z.P. (1940). Time of concentration of small agricultural watersheds. *Civil Engineering*, 10(6), 362.
- Leopold, L.B., Maddock, T. (1953). The hydraulic geometry of stream channels and some physiographic implications. USGS Professional Paper 252.
- Maidment, D.R., Olivera, F., Calver, A., Eatherall, A., Fraczek, W. (1996). Unit hydrograph derived from a spatially distributed velocity field. *Hydrological Processes*, 10(6), 831–844.
- Melesse, A.M., Graham, W.D. (2004). Storm runoff prediction based on a spatially distributed travel time method utilizing remote sensing and GIS. *Journal of the American Water Resources Association*, 40(4), 863–879.
- O'Callaghan, J.F., Mark, D.M. (1984). The extraction of drainage networks from digital elevation data. *Computer Vision, Graphics, and Image Processing*, 28(3), 323–344.
- Pai, D.S., Sridhar, L., Rajeevan, M., Sreejith, O.P., Satbhai, N.S., Mukhopadhyay, B. (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period (1901–2010) daily gridded rainfall data set over India and its comparison with existing data sets over the region. *Mausam*, 65(1), 1–18.
- Pilgrim, D.H., Cordery, I. (1993). Flood runoff. In: Maidment, D.R. (ed.), *Handbook of Hydrology*, McGraw-Hill (Bransby Williams formula).
- USDA-NRCS (2010). National Engineering Handbook, Part 630 Hydrology, Chapter 15: Time of Concentration. Washington, DC.
- USDA-SCS (1986). Urban Hydrology for Small Watersheds, Technical Release 55 (TR-55). Washington, DC.
- Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. doi:10.5281/zenodo.7254221.
