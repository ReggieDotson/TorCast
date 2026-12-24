# TorCast Data Provenance & Verified Public Endpoints

Every dataset used to train, validate, test, and run TorCast is **publicly accessible without API keys or commercial licenses**. All HTTP/HTTPS endpoints and AWS S3 buckets below were programmatically verified returning **HTTP 200 OK** on December 24, 2026.

## Primary Public Feeds

| Dataset | Exact Source / Bucket / Pattern | Resolution / Cadence | Train/Val Coverage | 2024–2025 Blind Test Coverage | License & Notes |
|---|---|---|---|---|---|
| **SPC Historical Tornado Tracks** | `https://www.spc.noaa.gov/climo/reports/` & `https://www.spc.noaa.gov/wcm/data/1950-2025_torn.csv.zip` (plus shapefile `https://www.spc.noaa.gov/gis/svrgis/zipped/1950-2025-torn-aspath.zip`) | Event-level lat/lon, UTC, EF rating | 1950–2021 priors (6,784 in-cell tracks); 2015–2023 labels | 1,504 `y_1_6h` / 322 `y_1_2h` positives | NOAA/NWS Public Domain. Spotter/population reporting bias audited in `docs/REPORT.md`. |
| **ASOS Surface Stations** | `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py` | Hourly obs (52 ICAO stations IDW-interpolated to 40 km grid) | 2015–2023 (100%) | 2024–2025 (100%) | Public Domain (NOAA/NWS via Iowa Environmental Mesonet). |
| **NOAA HRRR Analysis (`wrfsfcf00`)** | `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{YYYYMMDD}/conus/hrrr.t{HH}z.wrfsfcf00.grib2` | 3 km native → 40 km cell stats, hourly | 2015–2023 (100% val) | 3,737 / 3,737 (100.0%) | NOAA Open Data / Public Domain. |
| **NOAA HRRR Earlier-Run (`t−2h` F04/F06/F08)** | `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{YYYYMMDD}/conus/hrrr.t{HH-2}z.wrfsfcf{04,06,08}.grib2` | 3 km native (2–5 km & 0–2 km UH, updraft velocity, storm motion) | 2015–2023 | 3,737 / 3,737 (100.0%) | NOAA Open Data / Public Domain. Strictly issued at `t−2h`. |
| **NOAA HRRR Native Levels (`wrfnatf00`)** | `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{YYYYMMDD}/conus/hrrr.t{HH}z.wrfnatf00.grib2` | 3 km hybrid sigma-pressure winds (0–500 m SRH, shear, veering) | 2015–2023 (99.5% active hrs; `r = 0.9988`) | 3,737 / 3,737 (100.0%; median `r = 0.99915`) | NOAA Open Data / Public Domain. |
| **NWS Warning Polygons (`TO.W` / `SV.W`)** | `https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py` | Polygon UTC issue/expire across 11-state corridor (EPSG:5070) | 2015–2023 | 17,005 events (3,177 TO.W, 13,828 SV.W) | NOAA/NWS Public Domain via IEM. Deduplicated; strictly `issue <= t`. |
| **GOES-16 / GOES-19 GLM Lightning** | `https://noaa-goes16.s3.amazonaws.com/` (< 2025-04-07) & `https://noaa-goes19.s3.amazonaws.com/` (≥ 2025-04-07), prefix `GLM-L2-LCFA/{YYYY}/{JJJ}/{HH}/` | 20 s flash NetCDF → 15/60-min cell counts, energy, area | Feb 2018–2023 (78.5% active hrs; 0% 2015–2017) | 4,172 / 4,177 clock hrs (2024: 99.81% G16; 2025: 99.88% G16/G19) | NOAA Open Data / Public Domain. Missing pre-2018 hours flagged via `g_avail`. |
| **MRMS Doppler Rotation Tracks** | `https://noaa-mrms-pds.s3.amazonaws.com/` (`RotationTrack30min_00.50`, `RotationTrack60min_00.50`, `RotationTrackML30min_00.50`, `RotationTrackML60min_00.50`) | 0.01° (~1 km) CONUS, 6 slots incl. `t−30m` | Oct 2020–2023 (57.0% active hrs; 0% 2015–2019) | 3,737 / 3,737 (100.0%) | NOAA Open Data / Public Domain. Missing pre-Oct 2020 hours flagged via `r_avail`. |
| **Copernicus DEM GLO-90** | `https://copernicus-dem-90m.s3.amazonaws.com/{tile}/{tile}.tif` | 90 m raster → 40 km cell elevation, relief, slope | Static | Static | Copernicus Open License (attribution required). |
| **Natural Earth 10m Physical** | `https://naciscdn.org/naturalearth/10m/physical/` (`ne_10m_coastline.zip`, `ne_10m_lakes.zip`, `ne_10m_lakes_north_america.zip`, `ne_10m_ocean.zip`, `ne_10m_rivers_lake_centerlines.zip`, `ne_10m_rivers_north_america.zip`) | 1:10M vectors | Static | Static | Public Domain. |
| **USGS NLCD (2001 / 2011 / 2021)** | `https://www.mrlc.gov/geoserver/mrlc_download/wcs` (see `https://www.mrlc.gov/data`) | 240 m raster (EPSG:5070) imperviousness, growth, land cover, water | Static | Static | USGS Public Domain. |
| **U.S. Census State Boundaries** | `https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip` | 1:500K state polygons | Static | Static | Public Domain. |

## Documented Archive Gaps
1. **Historical NEXRAD VAD Wind Profiles (VWP):** Not publicly archived beyond ~30 days. Replaced by HRRR `wrfnatf00` hybrid-level winds for 0–500 m SRH, shear, and veering (validated against HRRR native 0–1 km helicity at `r = 0.9988` in 2015–2023 and median `r = 0.99915` in 2024–2025).
2. **GOES-16/19 GLM Archive Start:** Operational GLM data begins February 2018 (0% coverage for 2015–2017 training hours; explicitly indicated with `g_avail`).
3. **MRMS Rotation Track Archive Start:** Public AWS archive begins October 14, 2020 (0% coverage for 2015–2019 training hours; explicitly indicated with `r_avail`).
4. **GOES-16 → GOES-19 Operational Transition:** GOES-19 replaced GOES-16 as GOES-East on **April 7, 2025**. `torcast.live.goes_glm_base()` automatically switches buckets at `2025-04-07T00:00:00Z`.
