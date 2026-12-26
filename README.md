# TorCast v2 Live Dual-Model A/B Artifacts

Auto-published every 5 minutes by `.github/workflows/live-torcast-v2.yml`.
TorCast v1 (30-min regional HRRR heatmap) is **retired**.

- `latest_v2.json` — live 8-radar MS/AL/TN NEXRAD Level-II + HRRR + NWS Tornado Warnings + Dual-Model A/B polygons
- `live_v2_state.json` — persistent causal track history, EWMA, anti-blip, and trailing 60-min `w_fr14_1h` ring buffer
- `ab_shadow_log.jsonl` — rolling shadow A/B telemetry log (last 2,880 runs / ~10 days)
- `live_hrrr_cache.json` — hourly cached 263-cell HRRR environment table

Experimental research output only. NOT an official NOAA/NWS/SPC warning.
Always defer to https://www.weather.gov/ and https://www.spc.noaa.gov/.
