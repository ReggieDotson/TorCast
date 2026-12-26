# TorCast

**Open-source, storm-scale multi-modal tornado nowcasting for Mississippi, Alabama, and Tennessee.**

[**Live Radar**](https://vectorworx.io/torcast/live) · [**Project Overview & API Docs**](https://vectorworx.io/torcast) · [**Research Monograph**](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md) · [**Research Roadmap**](ROADMAP.md) · [**License**](LICENSE)

TorCast ingests public NOAA NEXRAD Level-II volume scans, HRRR atmospheric analyses, and terrain covariates every five minutes across all eight MS/AL/TN WSR-88D radars, tracks individual storm cells, and scores two complementary frozen tornado-probability models simultaneously against live official NWS Tornado Warnings. All source code, trained weights, frozen evaluation manifests, and validation outputs are published openly as defensive prior art.

> **Experimental Research Disclaimer — Not an Official Warning System**
> TorCast is an independent open-source research system intended for scientific study, verification, and situational awareness only. It is **not** an official NOAA, NWS, or SPC forecast, watch, or warning and must never be used for life-safety decisions. Always rely on [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

---

## System Architecture & Dual-Model A/B Design

Every active storm object is evaluated once by a shared, frozen multi-modal backbone before passing into two lightweight scoring heads running side by side in live shadow A/B testing:

- **Shared Spatial Vision Backbone:** An 18-channel Spatial CNN (51,697 parameters; two training seeds, 42 and 137; 4-rotation SO(2) test-time augmentation) operating on radar-centered storm patches across all eight radars (`KBMX`, `KHTX`, `KMXX`, `KMOB`, `KGWX`, `KDGX`, `KNQA`, `KOHX`).
- **Shared Tabular Backbone:** A 162-feature LightGBM + XGBoost 50/50 ensemble combining multi-radar kinematics, azimuthal shear, twin-storm composites, fluid-dynamics ratios, and storm-minus-inflow HRRR environmental profiles.
- **Dual Scoring Heads (<1% incremental latency):** Both operational profiles reuse identical upstream feature extraction, CNN forward passes, and tabular inference.

| Mode | Frozen Configuration | Fusion Layer | Policy Tuple | Role |
|---|---|---|---|---|
| **Model A** | `7D_Fus_EWMA_Uncon` | `σ(0.676784·z_tab + 0.317592·z_sp + 0.284443)` | `[0.14, 0.11, 0.36, 2]` | **High-Recall:** life-safety sentinel prioritizing strong-tornado detection and outbreak lead time. |
| **Model B** | `P8A_WinFr14_Uncon` | `σ(0.640212·z_tab + 0.323411·z_sp + 0.094428·ln(1 + 100·w_fr14_1h) + 0.028937)` | `[0.15, 0.13, 0.38, 2]` | **Low-False-Alarm:** adds a strictly causal trailing 60-minute activity prior (`w_fr14_1h`, `p_tab_raw ≥ 0.14`) to suppress marginal-day false alarms. |

Both heads apply identical causal track smoothing (`EWMA`, 270 s half-life) and emit narrow, storm-following warning polygons. Because the fusion and prior layers require only a scalar lookback and dot product, maintaining both models in live parallel shadow mode adds negligible compute overhead while preserving an unconfounded prospective A/B record.

---

## Benchmark Verification (2017–2026)

All metrics below are taken directly from [`v2/phase8/phase8_results.json`](v2/phase8/phase8_results.json) and verified against [`v2/phase8/missed_tornado_size_audit.json`](v2/phase8/missed_tornado_size_audit.json) (12/12 exact checks). TorCast polygons are compared primarily against **NWS Initial (Audited)** first-issued `TO.W` polygons for an apples-to-apples initial-warning comparison. All statistical tests use centered two-sided paired day-block bootstrap resampling (*B* = 5,000).

| Cohort | System | POD | EF2+ | FAR | CSI (rate) | CSI (count) | Lead | Init Area | Warned Area-Time | Episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Nested LOYO** *(2017–2023, 54d, 656 tor, 135 EF2+)* | NWS Initial (Audited) | 81.5% | 125/135 (92.6%) | 53.5% | 0.421 | 0.464 | 16.0 m | 979 km² | 596,120 km²·hr | 927 |
| | Model A (`7D_Fus_EWMA_Uncon`) | 77.6% | 125/135 (92.6%) | 48.9% | 0.445 | **0.544** | **24.0 m** | **517 km²** | 1,499,164 km²·hr | 570 |
| | Model B (`P8A_WinFr14_Uncon`) | 74.4% | 123/135 (91.1%) | **46.5%** | **0.452** | 0.540 | 23.5 m | 518 km² | 1,323,818 km²·hr | 531 |
| **OOS Outbreaks** *(2024–2025, 15d, 205 tor, 30 EF2+)* | NWS Initial (Audited) | **82.0%** | 29/30 (96.7%) | 58.2% | 0.383 | 0.419 | 17.0 m | 1,076 km² | 274,214 km²·hr | 337 |
| | Model A (`7D_Fus_EWMA_Uncon`) | 78.5% | **29/30 (96.7%)** | 53.9% | 0.410 | **0.510** | **24.5 m** | **513 km²** | 621,077 km²·hr | 206 |
| | Model B (`P8A_WinFr14_Uncon`) | 74.2% | 28/30 (93.3%) | **52.0%** | **0.411** | 0.495 | 24.2 m | 514 km² | 569,506 km²·hr | 196 |
| **Marginal Days†** *(2025–2026, 43d, 101 tor, 4 EF2+)* | NWS Initial (Audited) | **69.3%** | **4/4 (100.0%)** | **65.1%** | **0.303** | **0.357** | 15.0 m | 794 km² | 79,748 km²·hr | 146 |
| | Model A (`7D_Fus_EWMA_Uncon`) | 55.5% | **4/4 (100.0%)** | 71.3% | 0.233 | 0.306 | **15.2 m** | 450 km² | 164,983 km²·hr | 115 |
| | Model B (`P8A_WinFr14_Uncon`) | 49.5% | 3/4 (75.0%) | 67.4% | 0.244 | 0.315 | 14.0 m | **449 km²** | 119,957 km²·hr | 86 |
| **Combined OOS** *(2024–2026, 58d, 306 tor, 34 EF2+)* | NWS Initial (Audited) | **77.8%** | **33/34 (97.1%)** | 60.3% | **0.357** | 0.399 | 17.0 m | 992 km² | 353,962 km²·hr | 483 |
| | Model A (`7D_Fus_EWMA_Uncon`) | 70.9% | **33/34 (97.1%)** | 60.1% | 0.343 | **0.435** | 21.7 m | **500 km²** | 786,060 km²·hr | 321 |
| | Model B (`P8A_WinFr14_Uncon`) | 66.0% | 31/34 (91.2%) | **56.7%** | 0.354 | 0.434 | **21.9 m** | 503 km² | 689,463 km²·hr | 282 |

*†Cohort status disclosure: the 2025–2026 marginal-day cohort (Tier 3) was sealed confirmatory for `7D_Fus_EWMA_Uncon` (Model A) and is a **now-seen diagnostic cohort** for `P8A_WinFr14_Uncon` (Model B). For lifecycle reference on Combined OOS, **NWS Union (Audited)**—which incorporates subsequent warning updates and extensions—attains 83.7% POD, 34/34 EF2+, 53.0% FAR, 0.431 rate-CSI, and 1,298,180 km²·hr. Full bootstrap confidence intervals and p-values appear in the [research monograph](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md).*

### Key Scientific Takeaways

- **Strengths on severe outbreaks (2024–2025 OOS):** Both heads cut initial warning polygon area in half (`~513 km²` vs. `1,076 km²`) and deliver `+7.2` to `+7.5 min` of additional median lead time over initial NWS polygons. Model A matches NWS initial EF2+ capture (`29/30`), while Model B lowers outbreak FAR to `52.0%` vs. `58.2%` (*p* = 0.0340 centered; *p* = 0.0532 percentile).
- **Remaining gap on marginal days:** On the 43-day low-tornado cohort, official NWS warnings still lead on POD (`69.3%` vs. `55.5%` / `49.5%`), FAR (`65.1%` vs. `71.3%` / `67.4%`), and rate-CSI (`0.303` vs. `0.233` / `0.244`). Adding the causal `w_fr14_1h` prior in Model B reduces marginal-day warned area-time by **27.3%** (`−45,026 km²·hr`, *p* = 0.0034), and scan-level discrimination remains high (ROC-AUC `0.9141`), isolating training-set imbalance (41 of 54 development days were outbreaks) as the primary next target.
- **Missed-tornado severity & path-size audit:** Across all 10 evaluation years (2017–2026), both Model A and Model B detected **33/33 EF3+ tornadoes (100%)** (NWS Initial: `32/33`). Across Combined OOS (`306` tornadoes), **98.9%** of Model A misses (`88/89`) and **97.1%** of Model B misses (`101/104`) were weak `EFU/EF0/EF1` tornadoes; finalized miss dimensions share a median of **2.70 mi × 150 yd** (`n = 51` Model A; `n = 61` Model B). The **91 preliminary 2026 SPC reports** lack finalized length/width measurements and are excluded from path-size medians rather than imputed.
- **Zero urban bias:** Post-hoc evaluation against USGS NLCD 2021 impervious surface fraction across all 58 out-of-sample days (*n* = 543,131 scans) yields **Spearman ρ = −0.0029** (*p* = 0.033; negligible effect size attributable to sample size) for predicted probability and **ρ = +0.0517** (*p* = 0.368) for Model A detection POD (NWS Initial: `ρ = +0.0731`, *p* = 0.202). NLCD data are never used as model inputs.

![Historical Benchmark Calibration — 2017–2026 (Archive, not live radar)](v2/phase8/phase8_marginal_calibration.png)
*Historical evaluation output (2017–2026, non-live): Model A (`7D Frozen`) and Model B (`P8A WinFr`) compared against NWS Initial across outbreak and marginal cohorts. Full historical progression and case-study maps are archived in [`v2/README.md`](v2/README.md).*

---

## Live Radar Pipeline & Public Open-Science API

[`.github/workflows/live-torcast-v2.yml`](.github/workflows/live-torcast-v2.yml) executes every 5 minutes (`*/5 * * * *`, plus manual dispatch) using public, zero-key data sources:

- **NEXRAD Level-II:** `unidata-nexrad-level2.s3.amazonaws.com` (pure-Python Msg31 decoder)
- **HRRR Environment (F00 + F02 SRH0–500m):** `noaa-hrrr-bdp-pds.s3.amazonaws.com`
- **Official NWS Warnings:** `api.weather.gov/alerts/active?event=Tornado%20Warning&area=MS,AL,TN`

Each run publishes `latest_v2.json` and persistent causal A/B state to the orphan [`live-data`](https://github.com/ReggieDotson/TorCast/tree/live-data) branch, consumed by the live radar viewer at [**vectorworx.io/torcast/live**](https://vectorworx.io/torcast/live) and edge-cached Cloudflare Pages Functions:

| Endpoint | Format | Description |
|---|---|---|
| `GET https://vectorworx.io/api/torcast` | JSON | Full live Dual-Model A/B feed: radar freshness, HRRR run metadata, tracked storm objects, cumulative shadow ledger, and warning polygons. |
| `GET https://vectorworx.io/api/torcast/polygons?model=all` | GeoJSON | Standard `FeatureCollection` (`model=a|b|both|nws|all`) for Leaflet, MapLibre, QGIS, or mobile clients. |
| `GET https://vectorworx.io/api/torcast/point?lat=35.090&lon=-86.472` | JSON | Ray-casting point-in-polygon check across Model A, Model B, and live NWS warnings, plus distance to the nearest tracked storm cell. |

All endpoints are public, read-only (`GET`/`HEAD`/`OPTIONS`), CORS-open (`Access-Control-Allow-Origin: *`), edge-cached (60 s TTL), and carry strict input validation and non-operational research disclaimers.

```bash
curl -s https://vectorworx.io/api/torcast | jq '.status, .generated_at_utc, .summary'
curl -s "https://vectorworx.io/api/torcast/polygons?model=all" | jq '.metadata'
curl -s "https://vectorworx.io/api/torcast/point?lat=35.090&lon=-86.472" | jq '.'
```

### Running Locally

```bash
pip install -r requirements-live-v2.txt
python v2/live/run_live_v2.py --output-dir /tmp/torcast-v2-live --max-age-min 25
```

Optional flags: `--state-dir <path>` to persist causal EWMA and `w_fr14_1h` history across invocations, and `--skip-nws` to omit active NWS polygon fetching. See [`v2/live/README.md`](v2/live/README.md) for runner architecture and replay verification.

---

## Research Monograph, Reproducibility & Licensing

Full methodology, mathematical derivations, paired bootstrap diagnostics, threats to validity, preliminary-report disclosures, and prospective 2027 evaluation protocols are published in:

- [**`docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md`**](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md) — Complete open-science technical monograph and enabling defensive prior-art disclosure.

Key frozen artifact digests (full checksum table in Chapter 8 of the monograph):
- `v2/phase8/phase8_frozen_manifest.json` — `e80e2b7b6819b9d376e45141433ec4516ef3121f475ef79a93fd15214274e285`
- `v2/phase7/manifests/tier3_windows_manifest.json` — `7e3322c0461931443e33ed6311c07689aaef0df9572ea89591aaec9d7ebb1c94`

### Repository Layout

| Path | Contents |
|---|---|
| `docs/` | Full research monograph and defensive prior-art disclosure. |
| [`ROADMAP.md`](ROADMAP.md) | Open research directions for future contributors: prospective 2027 live shadow A/B verification, marginal-day and QLCS weak-tornado recall, multi-state domain expansion, and reproducibility. |
| `v2/live/` | Real-time 5-minute NEXRAD Level-II + HRRR Dual-Model A/B inference pipeline and outbreak replay test. |
| `v2/phase7/` | Frozen 18-channel Spatial CNN weights, LightGBM/XGBoost tabular models, manifests, and evaluation scorecards. |
| `v2/phase8/` | Causal prior calibration (`P8A_WinFr14_Uncon`), frozen manifest, missed-tornado size audit, and benchmark outputs. |
| `v2/phase1_mrms/` – `v2/phase6_loyo_ensemble/` | Historical storm-scale benchmark archive, ablation scripts, JSON metrics, and outbreak overlay figures. |
| `src/`, `scripts/`, `models/`, `metrics/`, `plots/` | Archived regional 40×40 km HRRR grid baseline (v1), retained solely for historical reproducibility (`live-nowcast.yml`, manual dispatch only). |

### Historical Note

An earlier regional baseline (**TorCast v1**) scored 263 broad 40×40 km HRRR grid cells every 30 minutes without Doppler radar data. It has been superseded by the storm-scale NEXRAD pipeline documented above and remains preserved in the repository history for reproducibility.

### Licensing & Citation

- **Source code:** [MIT License](LICENSE)
- **Manuscript, trained weights, manifests, metrics, and figures:** [CC-BY-4.0](LICENSE-WEIGHTS.md)
- **Underlying public datasets:** NOAA/NWS/SPC archives, Unidata NEXRAD Level-II, NOAA HRRR, Iowa Environmental Mesonet (IEM), USGS NLCD 2021 (audit only), and Copernicus DEM GLO-90.

```bibtex
@misc{dotson2026torcast,
  author       = {Dotson, Reggie},
  title        = {TorCast: Open-Source, Zero-Urban-Bias Multi-Modal Tornado Nowcasting},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/ReggieDotson/TorCast/blob/main/docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md}},
  note         = {MIT (code) / CC-BY-4.0 (manuscript, weights, manifests, figures)}
}
```

Copyright © 2026 Reggie Dotson and TorCast Contributors.
