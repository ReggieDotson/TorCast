# TorCast v2 — Storm-Scale Research Archive & Live Pipeline

This directory houses the storm-scale NEXRAD Level-II + HRRR research archive, frozen model weights, validation manifests, and real-time Dual-Model A/B runner for Mississippi, Alabama, and Tennessee.

For the top-level overview, live API documentation, and citation details, see the [root README](../README.md). For complete derivations, paired bootstrap tests, SHA-256 checksums, and threats to validity, see [`docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md`](../docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md).

> **Experimental Research Disclaimer**
> All outputs in this directory are experimental research artifacts, not official NOAA/NWS/SPC forecasts or warnings. Always rely on [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

---

## Frozen Production Configurations

Both models execute simultaneously on a shared frozen backbone (18-channel Spatial CNN, 51,697 params, seeds 42 and 137 with 4-rotation SO(2) TTA; plus a 162-feature LightGBM/XGBoost 50/50 ensemble) across eight WSR-88D stations (`KBMX`, `KHTX`, `KMXX`, `KMOB`, `KGWX`, `KDGX`, `KNQA`, `KOHX`):

- **Model A (`7D_Fus_EWMA_Uncon` — High-Recall):** `w_tab=0.676784, w_sp=0.317592, b=0.284443`, causal EWMA half-life `270 s`, policy `[0.14, 0.11, 0.36, 2]`.
- **Model B (`P8A_WinFr14_Uncon` — Low-False-Alarm):** `w_tab=0.640212, w_sp=0.323411, w_lfr14=0.094428, b=0.028937`, trailing 60-minute `w_fr14_1h` (`p_tab_raw ≥ 0.14`), causal EWMA half-life `270 s`, policy `[0.15, 0.13, 0.38, 2]`.

---

## Verified Benchmark Summary (2017–2026)

Source: [`phase8/phase8_results.json`](phase8/phase8_results.json) (manifest SHA-256: `e80e2b7b6819b9d376e45141433ec4516ef3121f475ef79a93fd15214274e285`). Missed-tornado severity audit: [`phase8/missed_tornado_size_audit.json`](phase8/missed_tornado_size_audit.json).

| Cohort | System | POD | EF2+ | FAR | CSI (rate) | CSI (count) | Lead | Init Area | Warned Area-Time | Episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Nested LOYO** *(2017–2023, 54d, 656 tor, 135 EF2+)* | NWS Initial | 81.5% | 125/135 (92.6%) | 53.5% | 0.421 | 0.464 | 16.0 m | 979 km² | 596,120 km²·hr | 927 |
| | Model A (`7D`) | 77.6% | 125/135 (92.6%) | 48.9% | 0.445 | 0.544 | 24.0 m | 517 km² | 1,499,164 km²·hr | 570 |
| | Model B (`P8A`) | 74.4% | 123/135 (91.1%) | 46.5% | 0.452 | 0.540 | 23.5 m | 518 km² | 1,323,818 km²·hr | 531 |
| **OOS Outbreaks** *(2024–2025, 15d, 205 tor, 30 EF2+)* | NWS Initial | 82.0% | 29/30 (96.7%) | 58.2% | 0.383 | 0.419 | 17.0 m | 1,076 km² | 274,214 km²·hr | 337 |
| | Model A (`7D`) | 78.5% | 29/30 (96.7%) | 53.9% | 0.410 | 0.510 | 24.5 m | 513 km² | 621,077 km²·hr | 206 |
| | Model B (`P8A`) | 74.2% | 28/30 (93.3%) | 52.0% | 0.411 | 0.495 | 24.2 m | 514 km² | 569,506 km²·hr | 196 |
| **Marginal Days†** *(2025–2026, 43d, 101 tor, 4 EF2+)* | NWS Initial | 69.3% | 4/4 (100.0%) | 65.1% | 0.303 | 0.357 | 15.0 m | 794 km² | 79,748 km²·hr | 146 |
| | Model A (`7D`) | 55.5% | 4/4 (100.0%) | 71.3% | 0.233 | 0.306 | 15.2 m | 450 km² | 164,983 km²·hr | 115 |
| | Model B (`P8A`) | 49.5% | 3/4 (75.0%) | 67.4% | 0.244 | 0.315 | 14.0 m | 449 km² | 119,957 km²·hr | 86 |
| **Combined OOS** *(2024–2026, 58d, 306 tor, 34 EF2+)* | NWS Initial | 77.8% | 33/34 (97.1%) | 60.3% | 0.357 | 0.399 | 17.0 m | 992 km² | 353,962 km²·hr | 483 |
| | Model A (`7D`) | 70.9% | 33/34 (97.1%) | 60.1% | 0.343 | 0.435 | 21.7 m | 500 km² | 786,060 km²·hr | 321 |
| | Model B (`P8A`) | 66.0% | 31/34 (91.2%) | 56.7% | 0.354 | 0.434 | 21.9 m | 503 km² | 689,463 km²·hr | 282 |

*†Tier 3 (2025–2026 marginal days) was sealed confirmatory for Model A (`7D`) and is a now-seen diagnostic cohort for Model B (`P8A`). Preliminary 2026 SPC reports (`91` tornadoes) lack finalized path length/width values and are excluded from path-size medians.*

- **EF3+ Capture (2017–2026):** Model A `33/33 (100%)`, Model B `33/33 (100%)`, NWS Initial `32/33`.
- **Combined OOS Weak Misses:** `88/89 (98.9%)` of Model A misses and `101/104 (97.1%)` of Model B misses are `EFU/EF0/EF1`; finalized miss median is `2.70 mi × 150 yd`.
- **NWS Lifecycle Reference (Combined OOS Union):** `83.7%` POD, `34/34` EF2+, `53.0%` FAR, `0.431` rate-CSI, `1,298,180 km²·hr`.

---

## Directory Index

| Directory | Description |
|---|---|
| [`live/`](live/README.md) | 5-minute live NEXRAD Level-II + HRRR Dual-Model A/B inference runner and outbreak replay suite. |
| [`phase8/`](phase8/README.md) | Causal storm-activity prior (`P8A_WinFr14_Uncon`), frozen manifest, missed-tornado audit, and unified evaluation JSON/plots. |
| [`phase7/`](phase7/) | Frozen Spatial CNN weights (`seed42`, `seed137`), tabular LightGBM/XGBoost models, manifests, and confirmatory scorecards. |
| `phase6_loyo_ensemble/` | Leave-one-year-out 2021–2023 ensemble benchmark and locked 2024–2025 outbreak overlay figures. |
| `phase5_hrrr_calibration/` | Storm-minus-inflow HRRR profiles and smooth monotone calibration experiments. |
| `phase4_fluid_dynamics/` | Twin-storm composites, fluid-dynamics ratios, and SVS episode merging. |
| `phase3_multiradar/` | Lowest-beam multi-radar fusion and beam-height drift diagnostics. |
| `phase2_nexrad/` | Single-radar NEXRAD Level-II couplet tracking baseline. |
| `phase1_mrms/` | Initial MRMS composite baseline. |

Large intermediate binary caches (`*.parquet`, `*.npz`) are excluded from version control; every archive folder retains reproducible scripts, JSON metrics, manifests, and published figures.

---

## Licensing

- **Source code:** [MIT License](../LICENSE)
- **Documentation, JSON metrics, manifests, figures, and frozen model weights:** [CC-BY-4.0](../LICENSE-WEIGHTS.md)

Copyright © 2026 Reggie Dotson and TorCast Contributors.
