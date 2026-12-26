# TorCast v2 Live Dual-Model A/B Runner

Real-time 5-minute NEXRAD Level-II inference pipeline across all 8 MS/AL/TN WSR-88D stations (`KBMX`, `KHTX`, `KMXX`, `KMOB`, `KGWX`, `KDGX`, `KNQA`, `KOHX`). Replaces retired TorCast v1 (30-min regional HRRR grid heatmap).

## Zero-Key Public Data Feeds
- **NEXRAD Level-II:** `https://unidata-nexrad-level2.s3.amazonaws.com/` (pure-Python Msg31 decoder)
- **HRRR F00 + F02 SRH05:** `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/` (byte-range `.idx`, cached hourly)
- **Official NWS Tornado Warnings:** `https://api.weather.gov/alerts/active?event=Tornado%20Warning&area=MS,AL,TN`

## Shared Backbone, Dual Frozen Heads
Runs the frozen Phase 7D **18-channel Spatial CNN** (seeds 42 & 137, 4-rotation SO(2) TTA) and **162-feature LightGBM/XGBoost 50/50 ensemble** once per active storm object, then scores both frozen heads side-by-side in live shadow A/B mode:
- **Model A (`7D_Fus_EWMA_Uncon` — High-Recall / Life-Safety):** `w_tab=0.676784, w_sp=0.317592, intercept=0.284443`, `causal_ewma(halflife_s=270)`, policy `[0.14, 0.11, 0.36, 2]`.
- **Model B (`P8A_WinFr14_Uncon` — Low-False-Alarm / Marginal-Calibrated):** `w_tab=0.640212, w_sp=0.323411, w_lfr14=0.094428, intercept=0.028937`, strictly backward-looking 60-min `w_fr14_1h`, `causal_ewma(halflife_s=270)`, policy `[0.15, 0.13, 0.38, 2]`.

**Disclaimer:** Experimental research output only. NOT an official NOAA/NWS/SPC warning. Always defer to https://www.weather.gov/ and https://www.spc.noaa.gov/.

## Impacted communities, counties, and active warning timeframes (schema 1.1)

Every active warning polygon in `latest_v2.json` (Model A, Model B, and official NWS Tornado Warnings) carries:

| Field | Meaning |
| --- | --- |
| `issued_utc` | TorCast: scan time when this storm track first fired for this model in the current warning episode (kept while the track keeps firing on consecutive scans, gap <= 20 min). NWS: official `onset`/`effective`/`sent`. |
| `expires_utc` | TorCast: latest scan valid time + 30 min (the cone is the storm's 30-minute downstream reach). NWS: official `expires`. |
| `active_window_min` | Minutes from `issued_utc` to `expires_utc`. |
| `horizon_min` | TorCast only: 30-minute nowcast horizon. |
| `impacted_communities` | `["Fayetteville, TN", ...]` populated places inside the polygon, incorporated cities/towns and Census designated places first, then by distance to the storm. |
| `impacted_community_details` | Objects with `name`, `county`, `state`, `lat`, `lon`, `class` (`city`, `town`, `village`, `cdp`, `community`). |
| `impacted_counties` | `["Lincoln County, TN", ...]` counties intersecting the polygon. |
| `communities_match` | `inside`, `nearby` (no place inside, nearest places within 3 km listed), or `none`. |

Places come from `v2/live/data/gazetteer_ms_al_tn.json`: USGS GNIS Populated Places for Tennessee, Alabama, and Mississippi (historical places removed), classed with the US Census Bureau 2024 Gazetteer places file, plus US Census cartographic county boundaries (`cb_2023_us_county_5m`). Matching is pure Python, so no new workflow dependency is needed. Top-level `communities_status` reports `ok` when enrichment ran.

Synthetic verification: `python v2/live/test_communities.py`.
