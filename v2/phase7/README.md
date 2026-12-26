# TorCast v2 — Phase 7A–7E Checkpoint (Open-Science Prior Art)

> **Checkpoint date:** 26 December 2026 (CST). **Status:** research checkpoint, published before Phase 8 marginal-day calibration.
> **Live product:** the live 30-minute heatmap at [vectorworx.io/torcast/live](https://vectorworx.io/torcast/live) is still **TorCast v1**. Nothing in this folder changes that feed.

> **Experimental research disclaimer.** TorCast is independent open-source research. It is **not** an official NOAA/NWS/SPC forecast, watch, or warning, and it must never be used for life-safety decisions. Always follow [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

## Licensing and defensive prior art

This checkpoint is published as **open-science defensive prior art** so that the methods, frozen weights, and benchmark results stay public and cannot be locked behind a later patent by anyone.

- **Code** (`scripts/*.py`): MIT License (repository root [`LICENSE`](../../LICENSE)).
- **Frozen model weights, manifests, results, figures, and documentation** (`frozen_model/*`, `manifests/*`, `results/*`, `plots/*`, `reports/*`, this README): Creative Commons Attribution 4.0 International (CC-BY-4.0), consistent with [`LICENSE-WEIGHTS.md`](../../LICENSE-WEIGHTS.md).
- Underlying observations are public-domain U.S. government data (NOAA NEXRAD Level-II on AWS, HRRR, SPC storm reports and outlooks, IEM-archived NWS warning polygons, USGS NLCD).

## Plain-English summary

A tornado warning has to do three things at once: cover the tornado, avoid false alarms, and not warn a huge area. TorCast v2 looks at individual rotating storms on public NEXRAD Doppler radar and draws its own warning cone for each one.

Phase 7 added a small **spatial radar CNN** — a neural network that looks at the actual 24×24-pixel radar image around each storm (reflectivity, velocity, rotation, and dual-polarization fields at low and mid levels) instead of only summary numbers. Its score is fused with the earlier tabular model and smoothed over time with a strictly backward-looking (causal) average.

What the frozen Phase 7D system did, compared with the **first polygon** the National Weather Service issues for a tornado warning ("NWS Initial"):

- **On big outbreak days it beat NWS Initial.** On the 2017–2023 development set (Tier 1) and on the unseen 2024–2025 outbreak set (Tier 2), it scored a higher CSI (the combined hit / false-alarm score), had fewer false alarms, gave more lead time, and drew warning cones roughly half the size.
- **On marginal, lower-end severe-weather days it did not.** On the sealed 2025–2026 Tier 3 cohort — mostly Slight/Enhanced-risk days with few tornadoes — it caught fewer tornadoes, had more false alarms, and scored a lower CSI than NWS Initial. It still caught all 4 strong (EF2+) tornadoes there and still drew cones about 43% smaller, but it kept warnings active longer, so its total warned area-time was about twice NWS Initial's.
- **The radar-image CNN helped everywhere.** It beat the tabular-only model in every cohort, including Tier 3, where it caught 4 of 4 EF2+ tornadoes versus 1 of 4 for tabular-only.
- **No city bias.** Across 543,131 out-of-sample storm detections, predicted risk had essentially no correlation with urban/impervious land cover (NLCD ρ = −0.0029), so rural areas are scored the same way as cities.

**Bottom line:** this is real progress on outbreak days and a clear failure on marginal days. It is published as an honest checkpoint, not as a claim that TorCast beats the NWS overall. Phase 8 works on calibrating the warning threshold to the storm environment so marginal days stop over-triggering.

## Headline scorecard — frozen `7D_Fus_EWMA_Uncon` vs audited Official NWS Initial Polygons

CSI_r = rate-based Critical Success Index; CSI_c = count-based CSI; POD = probability of detection; FAR = false-alarm ratio; lead and area are medians. Source: [`results/phase7e_confirmatory_report.md`](results/phase7e_confirmatory_report.md).

| Cohort | System | POD | EF2+ POD | FAR | CSI_r | CSI_c | Median lead (min) | Median cone area (km²) | km²-hr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1 Dev** — 2017–2023, 54 days, 656 tornadoes (nested LOYO) | **TorCast 7D fusion** | 77.1% | **92.6%** | **50.3%** | **0.4328** | **0.5343** | **24.1** | **517** | 1,527,189 |
| | NWS Initial | **81.6%** | 92.6% | 53.5% | 0.4207 | 0.4644 | 16.0 | 979 | **596,120** |
| **Tier 2 OOS** — 2024–2025, 15 days, 205 tornadoes, 30 EF2+ | **TorCast 7D fusion** | 78.5% | **96.7%** | **53.9%** | **0.4095** | **0.5095** | **24.5** | **512** | 621,077 |
| | NWS Initial | **82.0%** | 96.7% | 58.2% | 0.3831 | 0.4190 | 17.0 | 1,076 | **274,214** |
| **Sealed Tier 3** — 2025–2026, 43 days, 101 tornadoes, 4 EF2+ (primary confirmatory) | TorCast 7D fusion | 55.4% | **100.0%** (4/4) | 71.3% | 0.2332 | 0.3060 | **15.2** | **450** | 164,983 |
| | **NWS Initial** | **69.3%** | 100.0% (4/4) | **65.1%** | **0.3025** | **0.3571** | 15.0 | 794 | **79,748** |
| **Combined OOS** — Tier 2 + Tier 3, 58 days, 306 tornadoes, 34 EF2+ | TorCast 7D fusion | 70.9% | **97.1%** | **60.1%** | 0.3427 | **0.4349** | **21.7** | **500** | 786,060 |
| | NWS Initial | **77.8%** | 97.1% | 60.3% | **0.3570** | 0.3987 | 17.0 | 992 | **353,962** |

Tabular-only ablation (`7B_Tab_C0_Uncon`) CSI_r for comparison: Tier 1 0.4074, Tier 2 0.3889, Sealed Tier 3 0.2062, Combined OOS 0.3241. The fusion beat it in every cohort. On Tier 3 the fusion caught 4/4 EF2+ vs 1/4 for tabular-only.

![Phase 7E confirmatory scorecard](plots/phase7e_scorecard.png)

### Verdict, stated plainly

**Did frozen TorCast v2 Phase 7D cleanly beat Official NWS Initial Polygons out of sample? No.**

- **Tier 1 (development, nested leave-one-year-out):** fusion CSI_r **0.4328** vs NWS Initial **0.4207**.
- **Tier 2 (out-of-sample outbreak days):** fusion CSI_r **0.4095** vs **0.3831**, +7.5 min median lead (24.5 vs 17.0), −52% median cone area (512 vs 1,076 km²), EF2+ tie at 96.7%.
- **Sealed Tier 3 (primary preregistered confirmatory cohort, marginal days):** fusion CSI_r **0.2332** vs **0.3025** (paired day-block bootstrap difference −0.0693, 95% CI [−0.2370, +0.0275]), POD 55.4% vs 69.3%, FAR 71.3% vs 65.1%. EF2+ tied at 4/4 and lead tied (15.2 vs 15.0 min) in 43% smaller cones, but integrated warned area-time was about 2.1× NWS Initial (164,983 vs 79,748 km²-hr).
- **Combined out-of-sample:** fusion CSI_r 0.3427 vs 0.3570; CSI_c 0.4349 vs 0.3987.

**Diagnosis.** Tier 1 and Tier 2 are outbreak-heavy (about 12–14 tornadoes per day). The outcome-blind Tier 3 manifest is mostly marginal Slight/Enhanced days (2.3 tornadoes per day, scan base rate 0.54%). Thresholds calibrated on high-base-rate outbreak days over-triggered on weak marginal convection. **Next (Phase 8):** base-rate / environmental-regime calibration (conditioning the threshold on the real-time HRRR/SPC storm environment) and more marginal non-tornadic convection in training.

## What Phase 7 changed

### Phase 7A — forensic audit of the Phase 6 evaluation
Found and fixed evaluation issues that flattered earlier numbers: non-causal NWS-union lead/verification, non-causal episode unions, stride-2 cone skipping, bootstrap labeling, and leakage risks in early stopping and policy tuning. Phase 7 onward uses the audited causal evaluator `evaluate_causal_p7` (cone-by-cone causal hits, point-in-time union km²-hr, no stride skipping). See [`reports/phase7a_report.md`](reports/phase7a_report.md).

### Phase 7B — expanded Tier-1 archive and close-range tilt fix
- Built the 54-day Tier-1 (2017–2023) archive: 138 radar windows, **559,012** storm objects, 92,128 tracks, zero causal violations (`mid_age_s < 0` / `dp_age_s < 0`: 0 / 0).
- Removed the old 2.7° elevation cap so storms close to the radar are sampled in the true 3–5 km mid-level layer (inside 50 km, median mid-level beam height 3.81 km). On the original 21 days, **<50 km tornado detection rose from 40.7% to 67.8%**. On Tier 2, <50 km POD tied NWS Initial at 74.4%.
- Strictly nested LOYO threshold selection on Tier 1 only. See [`reports/phase7b_report.md`](reports/phase7b_report.md).

### Phase 7C — causal storm-track hazard and probabilistic cones
Tested causal EWMA smoothing, hazard models, anti-blip filters, and uncertainty cones on 2021–2023 nested LOYO. The causal EWMA candidate (`C0_CausalEWMA_P6`) was the best 7C option; the preregistered +0.020 CSI kill gate was not passed. See [`reports/phase7c_report.md`](reports/phase7c_report.md) and [`plots/phase7c_comparison.png`](plots/phase7c_comparison.png).

### Phase 7D — 18-channel spatial radar CNN + tabular fusion
- Input: 9 radar channels (`REF_low, VEL_low, AZSHR_low, CC_low, ZDR_low, KDP_low, REF_mid, VEL_mid, AZSHR_mid`) on 24×24 patches, plus 9 missing-pixel mask channels = **18 channels**.
- `TorCastSpatialCNN(in_ch=18, c1=24, c2=36, c3=48)`, 51,697 parameters, two seeds (42, 137), rotation augmentation and 4-rotation test-time averaging.
- Fusion: logistic combination of tabular and CNN logits (`w_tab=0.676784, w_sp=0.317592, intercept=0.284443`), then causal EWMA (half-life 270 s) per track.
- Frozen primary thresholds `7D_Fus_EWMA_Uncon = [0.14, 0.11, 0.36, 2]` (median across the 7 Tier-1 nested-LOYO folds).

### Phase 7E — preregistered confirmatory test, zero retraining
- Models, fusion coefficients, and thresholds were frozen and hash-locked **before** Tier 3 was scored (`manifests/frozen_bundle_manifest.json`, frozen 2026-12-26 00:43 CST).
- Tier 3 day lockfile SHA-256 `a2341d469b6c9a52e69b4fe7ff70e8ab881a3d4924d2a7d154c7fc309c8a112c`; Tier 3 radar windows selected 100% outcome-blind and warning-blind from HRRR F00 composite reflectivity, SHA-256 `7e3322c0461931443e33ed6311c07689aaef0df9572ea89591aaec9d7ebb1c94`.
- Tier 3 causal audit: 0 violations across 313,877 detections / 61,147 tracks.
- Ground truth: 2025 uses finalized SPC tornado records; 2026 uses preliminary SPC filtered daily storm reports.

## Folder layout

```
v2/phase7/
├── README.md                         this checkpoint document
├── scripts/                          Phase 7A–7E analysis code (MIT)
│   ├── phase7a_audit.py              7A forensic audit of the Phase 6 evaluator
│   ├── phase7c_hazard.py             7C causal evaluator (evaluate_causal_p7) and hazard models
│   ├── build_tier_manifest.py        7B Tier-1 / sealed Tier-3 day manifests
│   ├── extract_nexrad_v7b.py         7B multi-tilt NEXRAD extraction + 9-channel patches
│   ├── track_and_enrich_v7b.py       7B storm tracking and feature enrichment
│   ├── eval_verify_v7b.py            7B evaluation helpers imported by 7B/7D/7E scripts
│   ├── phase7b_nested_loyo.py        7B strictly nested LOYO on Tier 1
│   ├── train_spatial_cnn_v7d.py      7D 18-channel spatial CNN (defines TorCastSpatialCNN)
│   ├── phase7d_fusion_loyo.py        7D fusion + causal EWMA nested LOYO
│   ├── freeze_tabular_v7d.py         7D tabular model freeze on all Tier 1
│   ├── run_phase7e_eval.py           7E frozen confirmatory evaluation
│   └── augment_boot_and_report.py    7E paired bootstrap and report generation
├── manifests/                        hash-locked manifests (CC-BY-4.0)
├── results/                          JSON results and the 7E confirmatory report (CC-BY-4.0)
├── reports/                          7A, 7B, 7C phase reports (CC-BY-4.0)
├── frozen_model/                     frozen 7D weights, ~3.1 MB (CC-BY-4.0)
└── plots/                            phase7c_comparison.png, phase7e_scorecard.png (CC-BY-4.0)
```

Large intermediate data (tracked-storm parquet tables, raw NEXRAD scans, and the multi-GB 9-channel radar patch archives) are intentionally **not** committed. They can be regenerated from public NEXRAD Level-II data with the extraction scripts and the manifests here.

### Reproducibility notes
- The scripts were run on the research machine and still contain absolute paths under `/workspace/tornado-research/` (for example `torcast_v2_phase7b/`, `torcast_v2_phase7d/`, `torcast_v2_phase7e/`). To rerun, place the scripts in that layout or adjust the path constants at the top of each script. In this archive the scripts are collected together in `scripts/`.
- 7A/7C import earlier Phase 3/5/6 helpers, which are published in [`../phase3_multiradar/scripts`](../phase3_multiradar/scripts), [`../phase5_hrrr_calibration/scripts`](../phase5_hrrr_calibration/scripts), and [`../phase6_loyo_ensemble/scripts`](../phase6_loyo_ensemble/scripts).
- Main Python dependencies: numpy, pandas, geopandas, shapely, scipy, scikit-learn, lightgbm, xgboost, torch, rasterio, matplotlib.

### Verify the locks
```bash
cd v2/phase7
sha256sum manifests/tier3_locked_manifest.json      # a2341d469b6c9a52e69b4fe7ff70e8ab881a3d4924d2a7d154c7fc309c8a112c
sha256sum manifests/tier3_windows_manifest.json     # 7e3322c0461931443e33ed6311c07689aaef0df9572ea89591aaec9d7ebb1c94
cd frozen_model && sha256sum *                      # compare with ../manifests/frozen_bundle_manifest.json
```
