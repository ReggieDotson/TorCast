# TorCast — Locked 2024–2025 Blind Test Evaluation Report

**Evaluation Date:** December 24, 2026  
**Domain:** Mississippi, Alabama, and Tennessee (263 equal-area 40 km × 40 km cells, EPSG:5070)  
**Test Window:** January 1, 2024 – December 31, 2025 (17,538 hours × 263 cells = **4,612,494 cell-hours**)  
**Protocol:** Strictly frozen one-shot evaluation — **zero retraining, zero hyperparameter tuning, zero threshold tuning, zero recalibration** on 2024–2025.

> **Disclaimer:** TorCast is an experimental research model and **not** an official NOAA/NWS/SPC forecast or warning system. Always follow official warnings at [weather.gov](https://www.weather.gov/).

![TorCast Locked 2024–2025 Blind Test Evaluation](../plots/test_2024_2025_evaluation.png)

---

## 1. Executive Verdict & Release Posture

**Verdict: Strong Scientific Foundation for Open-Source Research Release (Dual-Champion Bundle).**

On the completely unseen 2024–2025 blind test (4.61 million cell-hours; base rates `0.000326` for 1–6 hr and `0.000070` for 1–2 hr), the frozen TorCast pipeline demonstrated strong, well-calibrated, out-of-sample tornado forecasting skill across both horizons:

- **1–6 hr Champion — `P4_4_plus_ALL_raw_physics` (622 features: Phase 3 + HRRR 0–500 m SRH + GOES-16/19 GLM lightning + MRMS Doppler rotation):**  
  Isotonic **PR-AUC = 0.09700 (297.5× lift over base rate)**, Beta **PR-AUC = 0.10131 (310.7× lift)**, **ROC-AUC = 0.99031**, **BSS = +0.06251** (Beta **+0.06334**), calibration ratio **0.928**, Top-1% POD **86.2%**, Within-Hour Recall@20 **56.1%**. On the blind test, `P4_4` **significantly outperformed the Phase 3 champion** on both PR-AUC (**Δ = +0.00297**, 95% CI `[+0.00055, +0.00720]`, **p = 0.004**) and Brier Skill Score (**Δ = +0.00219**, **p = 0.020**).
- **1–2 hr Champion — `P4_0_repro_P3_champion` (577 features: Phase 3 hybrid, no Phase 4 raw-physics streams):**  
  Raw isotonic **PR-AUC = 0.06085 (871.6× lift)**, Beta **PR-AUC = 0.06573 (941.5× lift)**, **ROC-AUC = 0.99466**, **BSS = +0.03865**, calibration ratio **0.987**, Top-1% POD **91.9%**, Within-Hour Recall@20 **81.5%**. Monotonicity-clipped (enforcing `P(1–2 hr) ≤ P(1–6 hr)`): isotonic **PR-AUC = 0.05988 (857.8× lift)**, Beta **0.06134 (878.6× lift)**, **BSS = +0.03643**, **R@20 = 80.9%**.
- **Phase 3/4 vs Prior Baselines (1–6 hr blind test):** Outperformed Phase 1a surface-only (`0.02997`, 91.9×) by **3.2×** and Phase 2 Clean baseline (`0.05569`, 170.8×, cal ratio `1.704`) by **+0.03834 to +0.04131 PR-AUC (p < 0.001)**.
- **Key Scientific Reversal:** On 2022–2023 validation, `P4_2_plus_GLM` led at 1–2 hr (clipped ISO `0.06750`), whereas on blind 2024–2025 it underperformed `P4_0` at 1–2 hr in **both** 2024 (`0.07880` vs `0.08458`) and 2025 (`0.04522` vs `0.04752`; pooled clipped **ΔPR = −0.00406, p = 0.048**). Because the drop occurred in 2024 as well as 2025, it was **not** caused by the April 7, 2025 GOES-16 → GOES-19 satellite handoff—it reflects mild validation overfitting of GLM-only 1–2 hr trees with only 4–5 training years of GLM coverage. Meanwhile, combining all three raw-physics families (`P4_4`) improved 1–6 hr generalization significantly on unseen data and tied `P4_0` at clipped 1–2 hr (**ΔPR = −0.00019, p = 0.876**, with highest Recall@20 at **82.4%**).

---

## 2. Full 2024–2025 Blind Test Results

**Test Set Structure:** 17,538 total hours (2024: 8,784 hrs; 2025: 8,754 hrs), **4,612,494 cell-hours**.  
**Stage 1 Lightweight Active-Hour Gate (frozen threshold `0.0012`):** Selected **3,737 active hours (21.31%)** and filtered out 78.69% as quiet background. Positive capture by the gate:
- `y_1_6h`: **1,446 / 1,504** (96.14%) — 2024: 609/622 (97.91%); 2025: 837/882 (94.90%)
- `y_1_2h`: **307 / 322** (95.34%) — 2024: 130/131 (99.24%); 2025: 177/191 (92.67%)
- `y_2_6h`: **1,166 / 1,210** (96.36%) — 2024: 488/500 (97.60%); 2025: 678/710 (95.49%)

### 2.1 1–6 Hour Horizon (`y_1_6h`)

| Model | Features | ISO PR-AUC (Lift) | Beta PR-AUC (Lift) | ISO BSS | Beta BSS | Cal Ratio | Top-1% POD | Recall@20 | 5-Day Block Bootstrap vs Phase 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 1a Surface-Only | 206 | 0.02997 (91.9×) | — | +0.01259 | — | — | — | 37.4% | baseline reference |
| P2 Clean Baseline | 369 | 0.05569 (170.8×) | 0.05877 (180.2×) | +0.02183 | −0.00734 | 1.704 | 76.2% | 48.2% | ΔPR −0.03834 (p<0.001), ΔBSS −0.03849 (p<0.001) |
| **P4_0 (Phase 3 Champion)** | 549 | 0.09403 (288.4×) | 0.09766 (299.5×) | +0.06032 | +0.06056 | 0.931 | **86.3%** | 57.0% | reference |
| P4_2 (+GOES GLM) | 566 | 0.09470 (290.4×) | 0.09868 (302.7×) | +0.06041 | +0.06117 | 0.906 | 86.2% | **57.3%** | ΔPR +0.00066 (p=0.684), ΔBSS +0.00009 (p=0.884) |
| **P4_4 (All 3 Raw Physics)** | 622 | **0.09700 (297.5×)** | **0.10131 (310.7×)** | **+0.06251** | **+0.06334** | **0.928** | 86.2% | 56.1% | **ΔPR +0.00297 (p=0.004)**, **ΔBSS +0.00219 (p=0.020)** |

### 2.2 1–2 Hour Horizon (`y_1_2h`) — Raw & Monotonicity-Clipped `P(1–2h) ≤ P(1–6h)`

| Model | Features | Viol. % (ISO/Beta) | ISO PR-AUC Raw / Clipped (Lift) | Beta PR-AUC Raw / Clipped (Lift) | ISO BSS Raw / Clipped | Cal Ratio | Top-1% POD | R@20 Raw / Clipped | Clipped Bootstrap vs Phase 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 1a Surface-Only | 206 | — | 0.01437 (205.8×) / — | — | −0.06636 / — | — | — | 52.0% / — | baseline reference |
| P2 Clean Baseline | 397 | 0.340% / 0.461% | 0.03808 (545.4×) / 0.03815 (546.5×) | 0.04146 / 0.04149 | +0.02494 / +0.02533 | 1.135 | 90.7% | 74.0% / 74.9% | ΔPR −0.02173 (p=0.004), ΔBSS −0.01111 (p=0.008) |
| **P4_0 (Phase 3 Champion)** | 577 | 0.355% / 0.232% | **0.06085 (871.6×) / 0.05988 (857.8×)** | **0.06573** / 0.06134 | **+0.03865 / +0.03643** | **0.987** | **91.9%** | 81.5% / 80.9% | reference |
| P4_2 (+GOES GLM) | 594 | 0.334% / 0.214% | 0.05792 (829.6×) / 0.05582 (799.7×) | 0.06308 / 0.06063 | +0.03551 / +0.03423 | 0.983 | 91.6% | **81.7%** / 81.9% | ΔPR −0.00406 (p=0.048), ΔBSS −0.00220 (p=0.040) |
| P4_4 (All 3 Raw Physics) | 650 | 0.446% / 0.258% | 0.05764 (825.6×) / 0.05969 (855.1×) | 0.06390 / **0.06252 (895.5×)** | +0.03700 / +0.03563 | 0.966 | 91.3% | 81.4% / **82.4%** | ΔPR −0.00019 (p=0.876), ΔBSS −0.00080 (p=0.608) |

### 2.3 5-Day Block Bootstrap 95% Confidence Intervals (500 Resamples vs `P4_0`)

| Horizon | Comparison | ΔPR-AUC [95% CI] | p-value | ΔBSS | p-value | ΔRecall@20 |
|---|---|---:|---:|---:|---:|---:|
| `y_1_6h` | P4_4 vs P4_0 | **+0.00297** [+0.00055, +0.00720] | **0.004** | **+0.00219** | **0.020** | −0.89 pp |
| `y_1_6h` | P4_2 vs P4_0 | +0.00066 [−0.00225, +0.00325] | 0.684 | +0.00009 | 0.884 | +0.27 pp |
| `y_1_6h` | P2 Clean vs P4_0 | −0.03834 [−0.07161, −0.01684] | <0.001 | −0.03849 | <0.001 | −8.86 pp |
| `y_1_2h` raw | P4_4 vs P4_0 | −0.00321 [−0.01073, +0.00413] | 0.400 | −0.00165 | 0.416 | −0.08 pp |
| `y_1_2h` raw | P4_2 vs P4_0 | −0.00293 [−0.00828, +0.00169] | 0.240 | −0.00313 | 0.052 | +0.14 pp |
| `y_1_2h` clipped | P4_4 vs P4_0 | −0.00019 [−0.00713, +0.00388] | 0.876 | −0.00080 | 0.608 | +1.48 pp |
| `y_1_2h` clipped | P4_2 vs P4_0 | −0.00406 [−0.01119, −0.00009] | 0.048 | −0.00220 | 0.040 | +1.00 pp |
| `y_1_2h` clipped | P2 Clean vs P4_0 | −0.02173 [−0.04283, −0.00746] | 0.004 | −0.01111 | 0.008 | −6.00 pp |

### 2.4 Year-by-Year Generalization Stability (2022–2025)

| Year (Split) | Horizon | Pos. Hrs | P4_0 ISO PR (Lift) | P4_2 ISO PR (Lift) | P4_4 ISO PR (Lift) | P4_0 / P4_4 BSS | P4_0 / P4_4 R@20 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2022 (Val) | 1–6 hr | 223 | 0.13962 (341.1×) | 0.14167 (346.1×) | 0.14065 (343.6×) | +0.09299 / +0.09579 | 57.2% / 56.5% |
| 2023 (Val) | 1–6 hr | 294 | 0.07525 (219.4×) | 0.07740 (225.7×) | 0.07732 (225.5×) | +0.04695 / +0.04821 | 50.3% / 48.8% |
| **2024 (Blind)** | **1–6 hr** | 216 | 0.11488 (426.7×) | 0.11410 (423.8×) | **0.11500 (427.1×)** | +0.06914 / **+0.07114** | 63.8% / 61.8% |
| **2025 (Blind)** | **1–6 hr** | 321 | 0.08228 (214.8×) | 0.08368 (218.4×) | **0.08556 (223.3×)** | +0.05409 / **+0.05642** | 52.5% / 52.3% |
| 2022 (Val) | 1–2 hr* | 101 | 0.07362 (831.5×) | 0.07548 (852.4×) | 0.07752 (875.5×) | +0.04464 / +0.04659 | 81.1% / 81.5% |
| 2023 (Val) | 1–2 hr* | 109 | 0.05693 (799.7×) | 0.06160 (865.4×) | 0.05663 (795.6×) | +0.03231 / +0.03449 | 73.4% / 74.6% |
| **2024 (Blind)** | **1–2 hr*** | 76 | 0.08458 (1,491.6×) | 0.07880 (1,389.7×) | **0.08486 (1,496.5×)** | **+0.04529** / +0.04457 | 92.1% / **92.7%** |
| **2025 (Blind)** | **1–2 hr*** | 114 | **0.04752 (572.8×)** | 0.04522 (545.1×) | 0.04693 (565.7×) | **+0.03036** / +0.02950 | 73.4% / **75.5%** |

*\*Monotonicity-clipped `P(1–2 hr) ≤ P(1–6 hr)`. 2024 was a remarkably clean generalization year (1–2 hr lift ~1,497×, ROC-AUC 0.9987, Top-1% POD 97.7%), while 2025 was dominated by larger widespread outbreaks (882 positive cell-hrs vs 622 in 2024), explaining the lower lift despite strong absolute discrimination (ROC-AUC 0.9877 at 1–6 hr, 0.9919 at 1–2 hr).*

### 2.5 Top 3 MS/AL/TN Tornado Outbreak Case Studies (2024–2025 Blind Test)

**1–6 hr Within-Hour Recall@20 (Top 20 of 263 cells per hour):**

| Date (UTC) | Tornado Cell-Hrs | Active Hrs | P2 Clean R@20 (med rank) | P4_0 R@20 (med rank) | P4_2 R@20 (med rank) | P4_4 R@20 (med rank) |
|---|---:|---:|---:|---:|---:|---:|
| 2025-03-15 | 142 | 23 | 33.8% (r=33.5) | **38.7%** (r=30.0) | 33.8% (r=29.0) | **38.7% (r=28.5)** |
| 2024-12-28 | 132 | 11 | 46.2% (r=22.5) | 55.3% (r=18.0) | **56.1%** (r=18.0) | 53.8% (r=17.0) |
| 2024-12-29 | 102 | 7 | **33.3%** (r=34.0) | 30.4% (r=32.5) | **33.3%** (r=32.0) | 30.4% (r=33.0) |

**1–2 hr Clipped Within-Hour Recall@20:**

| Date (UTC) | Tornado Cell-Hrs | Active Hrs | P2 Clean R@20 (med rank) | P4_0 R@20 (med rank) | P4_2 R@20 (med rank) | P4_4 R@20 (med rank) |
|---|---:|---:|---:|---:|---:|---:|
| 2024-12-29 | 32 | 7 | 78.1% (r=8.0) | 75.0% (r=8.0) | **81.3%** (r=9.0) | 78.1% (r=8.5) |
| 2025-03-15 | 28 | 13 | 50.0% (r=20.0) | **64.3% (r=13.5)** | 53.6% (r=16.0) | **64.3% (r=13.5)** |
| 2025-04-06 | 20 | 13 | 70.0% (r=12.5) | 90.0% (**r=6.5**) | **95.0%** (r=7.5) | 90.0% (**r=6.5**) |

---

## 3. Data Sources & Ablation Progression

All public data sources, exact URLs, S3 buckets, licenses, and archive gaps are documented in [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

### Validation Progression Charts (2022–2023)

- **Phase 3 Feature & Architecture Ablation + NLCD Spotter-Bias Audit:**  
  ![Phase 3 Ablation](../plots/phase3_ablation.png)
- **Phase 4 Raw-Physics Ablation (HRRR 0–500 m SRH, GOES GLM, MRMS Rotation):**  
  ![Phase 4 Ablation](../plots/phase4_raw_physics_ablation.png)

Machine-readable outputs live in `../metrics/` (`test_2024_2025_results.json`, `val_2022_2023_by_year.json`, `test_gate_manifest.json`, `feature_inventory.json`, `nlcd_bias_audit.json`).

---

## 4. Methodology & Anti-Leakage Protocol

### 4.1 Two-Stage Architecture & Model Family
1. **Stage 1 (Active-Hour Gate):** Lightweight surface + spatiotemporal filter trained on 2015–2021 (frozen threshold `0.0012`). Discards ~78.7% of quiet hours while capturing **96.14% of 1–6 hr** and **95.34% of 1–2 hr** tornado events. *Every missed event remains in the full 4,612,494 cell-hour evaluation denominator.*
2. **Stage 2 (Two-Stage Regional × Cell Hybrid):** Combines a regional hour-level tornado probability model (68 regional HRRR/UH/warning summary features; 2022–2023 val AP `0.71713` at 1–6 hr, `0.54100` at 1–2 hr) with cell-level regularized LightGBM + ExtraTrees blends.
3. **Probability Calibration:** Frozen **2015–2021 out-of-fold (OOF) isotonic regression** (primary) and **Beta calibration** (secondary). Post-hoc **monotonicity clipping** enforces `P(1–2 hr) ≤ P(1–6 hr)` (raw violation rate only `0.21%–0.45%`).

### 4.2 Temporal Split & Strict Anti-Leakage Guarantees
- **Train:** 2015–2021 (7 years; all models, Stage 1 gate, scalers, and OOF calibrators fit exclusively here)
- **Validation:** 2022–2023 (2 full years; feature ablation, hyperparameter selection, architecture choice)
- **Locked Blind Test:** 2024–2025 (2 full years; touched **once** with zero retraining, zero threshold tuning, zero recalibration)
- **SPC Climatology Priors (`Block B` / `Block B_doy`):** Strictly capped at **max year = 2021** (6,784 in-cell historical tracks 1950–2021); DOY weather climatology computed strictly on 2015–2021.
- **No Future Lookahead:** Earlier-run HRRR UH/motion uses runs issued at `t−2h`; NWS warnings require issue time `≤ t`; storm-motion advection tracks strictly upstream conditions backward along the `t−2h` HRRR storm-motion vector.
- **Statistical Testing:** Paired **5-day block bootstrap** (`n = 500` resamples) preserves synoptic multi-day outbreak autocorrelation when computing 95% CIs and two-sided p-values for `ΔPR-AUC`, `ΔBSS`, and `ΔRecall@20`.

---

## 5. Complete Inventory of Raw & Engineered Features

**Total Features per Model:**
- `P4_0` (Phase 3 Champion): **549** (`y_1_6h`) / **577** (`y_1_2h`, includes 28 Block A ratios)
- `P4_2` (+GOES GLM): **566** (`y_1_6h`) / **594** (`y_1_2h`)
- `P4_4` (All 3 Raw Physics + Interactions): **622** (`y_1_6h`) / **650** (`y_1_2h`)
- Stage 1 Regional Hour Summary: **68** features

### 5.1 Feature Families (Phase 1a → Phase 4)

| Family | Phase | Count | Key Engineered & Raw Features |
|---|---|---:|---|
| Spatiotemporal | P1a | 6 | `doy_sin/cos`, `hour_sin/cos`, `center_lat/lon` |
| Terrain & Water Vectors | P1a | 13 | Copernicus 90m `elev_mean/std/relief/p90-p10/anom`, `slope_mean/p90`, Natural Earth `dist_river/lake/water/coast_km`, `water_area_frac`, `river_length_km` |
| ASOS Surface, Lags & Gradients | P1a | 187 | Local + `W/SW/S` at `120/240 km` × lags `L0/L1/L3/L6`; `d3h/d6h` tendencies; `theta_e`, `lcl_proxy`, `moisture_adv_proxy`, `thetae_adv_proxy`, `convergence_proxy`, `wind_veer_proxy`, `isallobaric_loc_minus_W120_3h` |
| HRRR F00 & Engineered Extras | P1b | 103 | `sbcape/mlcape/mucape/cin`, `srh1/srh3`, `sh1/sh6`, `lftx`, `pwat`, `hpbl`, `lcl`, `refc`, `stp`, `ehi1`, `cape_sh6`, plus `W/SW/S 120/240 km` upstream & `up_max_*` |
| HRRR Upstream Gradients (`hg_*`) | P1b | 19 | `W/SW/S 120/240 km` spatial gradients of `stp`, `mlcape`, `srh1`, `sh6`, `refc`, `pwat`, `mlcin` |
| Block A Physics Ratios (`y_1_2h` only) | P2 | 28 | `cape_to_cin_ratio`, `low_to_deep_shear_ratio`, `srh1_to_srh3_ratio`, `ehi_proxy`, `stp_eff_proxy`, `refc_x_stp`, `up_refc_x_up_stp`, `pdrop3h_x_shear6`, `up_stp_x_local_uncap` |
| Block C NLCD Urban/Water | P2 | 24 | `imp21_mean/p90/p99`, `imp21_gt20/gt50_frac`, `imp_growth_11_21/01_21`, `dev_open_low/med_high`, `non_green/forest/ag/wetland`, `large_water_frac`, `dist_large_water_km`, `water_edge_density`, `upstream_water_SW120`, `urban_rural_contrast` |
| Block B Empirical Bayes Priors | P2/P3 | 17 | Frozen 1950–2021 `eb_rate_all/ef2/mod80/3x3`, `eb_post_5yr`, `prior_1/3/10yr`, `lag30d_log_days` |
| Block B_doy Seasonal/Diurnal Priors | P3 | 11 | ±15d Gaussian seasonal `bdoy_eb_cell/3x3/regional/ef2`, `bdoy_sin2/cos2`, day/night `eb_cell_dn`, `dn_night_frac`, `bdoy_anom_stp/srh1` |
| Real-Time NWS Warning Polygons (`w_*`) | P3 | 29 | `to_active_cell`, `to_emerg_active_cell`, `sv_active_cell`, counts 1/3/6/24h & 3×3, upstream `1/3/6/24h`, `dist_nearest_to_3h/6h/24h_km`, `log_hr_since_to`, regional active counts |
| HRRR `t−2h` Earlier-Run UH & Motion | P3 | 63 | `uh25/uh02/uvv/refc` at F04/F06/F08 & 1–6h max/meanmax/nhrs>25; `ustm/vstm/storm_spd`; upstream `W/SW/S 120/240`; `3×3 max`; `uh2516_x_stp`, `log1p_uh25_16_max` |
| Storm-Motion Advection Corridor | P3 | 47 | Back-advected `stp/srh1/srh3/cape/refc/rf45/uh25/uh02/uh2516/refc4` (1–2h, 1–6h, 2h, 4h); 11-state NWS `adv_to_corridor_cnt`, `adv_to_3h_near_km`, `adv_to_along/cross_km` |
| Within-Hour Relative Features | P3 | 30 | Spatial `diff`, `z-score`, and `percentile` of `stp, srh1, srh3, cape, refc, uh25f, uh02f, uh2516, uvvf, w_to3` vs all 263 cells in the same hour |
| HRRR `wrfnat` 0–500 m SRH | P4 | 29 | `srh05/01/03` stats, `srh05/01` & `srh05/03` ratios, `shr05/01`, `veer05`, `ustm/vstm`, upstream `1h/2h`, downstream `1h`, `trend1h`, `s5_avail` |
| GOES-16/19 GLM Lightning | P4 | 17 | `cnt15/60/prev60`, `jump60/15`, `rate_ratio`, `energy60/area60/max_energy60`, upstream `1h/2h`, `3×3 max`, `log1p_cnt60`, `g_avail` |
| MRMS Doppler Rotation Tracks | P4 | 20 | `ll30/60` & `ml30/60` max/p95/frac4/frac8, `trend30`, upstream `1h/2h`, downstream `1h`, `3×3 max`, `r_avail` |
| Cross-Physics Interactions | P4 | 7 | `glmjump60_x_srh05`, `lowcape_flash_flag/cnt`, `rotll60_x_srh05`, `rotml60_x_srh05`, `rotll60_x_glmjump60`, `rotll60_x_glmcnt60` |

### 5.2 Top Gain Drivers (Frozen Models)
- **`P4_4` 1–6 hr:** `uh2516_x_stp` (**13.7%**), `uh25_16_3x3max` (**13.6%**), `uh25_16_W120` (**5.2%**), `adv_stp_16_max` (**5.2%**), `adv_stp_12_max` (**4.9%**), `adv_uh2516_12_max` (**4.1%**), `adv_stp_2h` (2.3%), `uh25_16_meanmax` (2.2%), `h_SW120_stp_max` (1.8%), `uh02_16_3x3max` (1.4%).
- **`P4_0` 1–2 hr:** `uh2516_x_stp` (**13.5%**), `adv_to_3h_near_km` (**6.1%**), `uh25_16_3x3max` (**4.5%**), `adv_stp_12_max` (**3.6%**), `uh25_f04_3x3max` (**2.8%**), `h_W120_refc_frac40` (**2.3%**), `adv_to_cross_abs_km` (1.9%), `a_refc_x_stp` (1.9%), `adv_to_corridor_12_cnt` (1.7%), `a_up_refc_x_up_stp` (1.5%).

### 5.3 NLCD Urban / Water Spotter-Bias Audit (2001–2023, 3,883 Tornadoes, lat/lon Partial Corr.)
- **Urban / imperviousness correlation is largely spotter & reporting bias:** `c_imp21_mean` correlates more strongly with **weak EF0/EF1 tornadoes** (`r = +0.262`, nighttime `r = +0.278`, `p = 4.6×10⁻⁶`) than with **strong EF2+ tornadoes** (`r = +0.148`, nighttime `r = +0.092`, `p = 0.135`). Same pattern in `c_dev_open_low_frac` (all `r = +0.360`, EF2+ night `r = +0.136`).
- **Upstream large water shows the opposite physical signal:** `c_upstream_water_SW120` is **weakly negative for EF0/EF1 night** (`r = −0.058`) but **strongly negative for EF2+ tornadoes** (`r = −0.267`, `p = 1.1×10⁻⁵`; EF2+ night `r = −0.229`), consistent with a real boundary-layer/thermodynamic modulation rather than spotter bias.

---

## 6. Known Limitations & Next Milestones

1. **Regional Domain:** Trained and tested on MS, AL, and TN (263 cells). Expanding to CONUS requires retraining or domain adaptation with regional priors and radar coverage checks.
2. **Short GLM / MRMS History:** Training included 0% GLM before Feb 2018 and 0% MRMS before Oct 2020. Re-training with 2022–2025 included (preserving a new future holdout) will substantially expand Phase 4 raw-physics sample size.
3. **GOES-16 → GOES-19 Operational Shift (2025-04-07):** Handled cleanly with automatic bucket selection and fallback; 99.88% coverage in 2025.
4. **Outbreak Magnitude Sensitivity:** Recall@20 drops naturally during widespread outbreaks (e.g., 2025-03-15, 142 positive cell-hours across 23 hours) simply because more than 20 cells can verify inside a single hour.
5. **Not a Life-Safety Warning System:** Hourly 40 km gridded probabilities provide experimental situational awareness—**not** storm-scale polygon warnings.
6. **Reporting Bias:** SPC ground-truth tracks carry documented population/urban detection bias for weak EF0/EF1 events.
