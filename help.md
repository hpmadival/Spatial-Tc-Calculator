#### What is time of concentration?

Time of concentration (Tc) is the time water takes to travel from the **hydraulically most distant point** of a catchment to its outlet. Once rain has fallen for this long, the whole catchment is contributing flow at the outlet, so Tc controls the design storm duration and the peak flow.

Most textbooks give Tc as **one number** from a formula. This app also gives the **whole picture**: the travel time from every point in the catchment.

#### What the app does, step by step

1. **Gets the ground surface (DEM).** It downloads the Copernicus 30 m DEM or uses yours, and puts it into the local UTM zone so every cell size is in metres.
2. **Fills small pits** in the DEM so water can always run downhill.
3. **Finds the flow direction.** Each cell sends its water to the steepest of its 8 neighbours (the D8 method).
4. **Counts the upstream area** of every cell. Cells with a big upstream area are channels; the rest are overland flow.
5. **Gives every cell a flow speed:**
   - Overland cells: NRCS velocity relation, **V = k × √S**. The value of k depends on the land cover you choose (for example 0.76 m/s for forest with heavy litter, 6.1 m/s for paved areas).
   - Channel cells: **Manning's equation**, V = (1/n) R^(2/3) S^(1/2). The hydraulic radius R grows with upstream area, so big rivers flow faster than small streams. This is roughly a bankfull flood.
6. **Adds up travel times.** Time to cross one cell = step length ÷ speed. Adding these along the flow path down to the outlet gives the travel time of every cell. This is the **travel-time map**.
7. **Tc is the largest travel time** in the catchment (the velocity method). For a subbasin, it is the largest travel time to **that subbasin's own outlet**.
8. **Isochrones** are lines of equal travel time, like contour lines but for time.
9. **Time–area curve:** the share of the catchment area whose travel time is less than t, for each t. It is used by the Clark unit hydrograph.

#### The formulas compared

All formulas use the **longest flow path** (its length L, elevation drop H and average slope S) and some also use area, curve number or land slope.

| Method | Formula (SI units) |
|---|---|
| Kirpich (1940) | Tc (min) = 0.0195 L^0.77 S^−0.385, L in m |
| IRC SP-13 / CWC | Tc (h) = (0.87 L³ / H)^0.385, L in km, H in m |
| Kerby-Kirpich | Kerby for overland (first ≤ 365 m): t (min) = 1.44 (L N)^0.467 S^−0.235, plus Kirpich for the channel |
| Bransby Williams | Tc (min) = 14.6 L A^−0.1 S^−0.2, L in km, A in km² |
| Giandotti (1934) | Tc (h) = (4√A + 1.5 L) / (0.8 √Hm), Hm = mean elevation above the outlet |
| SCS / NRCS lag | Lag (h) = L^0.8 (1000/CN − 9)^0.7 / (1900 √Y), L in ft, Y = mean land slope in percent; Tc = Lag / 0.6 |
| FAA (1970) | Tc (min) = 3.26 (1.1 − C) L^0.5 / S^(1/3), L in m, S in percent |

A slope floor of 0.0005 is used so very flat paths do not give endless times.

#### Good to know (limitations)

- **Formulas disagree a lot.** This is normal. Each was fitted on a particular kind of catchment, and the app flags when your catchment is outside that range.
- **The velocity method depends on your settings:** land cover k, Manning's n and channel size. It is a physically based cross-check, not the "true" answer. If you have observed rainfall and flood hydrographs, calibrate against them.
- The longest path (used by the formulas) and the slowest path (which sets the velocity-method Tc) are not always the same path.
- Copernicus GLO-30 is a surface model, so tree tops and buildings are included. In flat areas this can misplace streams. Upload a better DEM if you have one.
- In this version land cover is one class for the whole catchment. A land cover map (for example ESA WorldCover) is planned.
