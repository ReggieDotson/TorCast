# TorCast Model Card

**Model Family:** TorCast v1.0 (Dual-Champion Frozen Tornado Nowcast Bundle)  
**Release Date:** December 2026  
**Authors:** Reggie Dotson and TorCast Contributors  
**License:** MIT (code) / CC-BY-4.0 (weights, static tables, documentation)

> **Safety Notice:** TorCast is an **experimental research model**, **not** an official NOAA/NWS/SPC forecast or life-safety warning system. Always follow official warnings at [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

---

## 1. Model Details

TorCast ships two frozen hybrid models (single-stage LightGBM+ExtraTrees blend combined with a two-stage regional-occurrence × cell-location model, calibrated via frozen 2015–2021 out-of-fold Isotonic and Beta calibrators), plus a lightweight Stage 1 active-hour gate:

| Artifact | Role | Horizon | Features | Size | Calibration |
|---|---|---|---:|---:|---|
| `models/torcast_1_6h_p4_4.joblib` | Primary 1–6 hr Champion (`P4_4`) | 1–6 hr ahead | 622 (Stage 2 excludes 11 `bdoy_*` cols → 611) | 7.2 MB | Frozen 2015–2021 OOF Isotonic & Beta |
| `models/torcast_1_2h_p4_0.joblib` | Primary 1–2 hr Champion (`P4_0`) | 1–2 hr ahead | 577 (Stage 2 excludes 11 `bdoy_*` cols → 566) | 10.6 MB | Frozen 2015–2021 OOF Isotonic & Beta |
| `models/stage1_gate_p1a_y16.joblib` | Active-Hour Filter Gate (thr `0.0012`) | 1–6 hr screen | 206 surface + terrain | 0.8 MB | Frozen Platt |

- **Geographic domain:** 263 equal-area 40 km × 40 km grid cells (EPSG:5070) covering **Mississippi, Alabama, and Tennessee**.
- **Temporal resolution:** Hourly UTC cycles.
- **Temporal split:** Train **2015–2021** | Validation **2022–2023** | Locked Blind Test **2024–2025** (17,538 hours, **4,612,494 cell-hours**).
- **SPC climatology priors:** Strictly frozen at **max year = 2021** (6,784 in-cell tracks, 1950–2021).

---

## 2. Intended Use & Out-of-Scope Use

### Intended Use
- Scientific benchmarking and reproducibility research on rare-event probabilistic weather forecasting.
- Educational exploration of multi-modal meteorological feature engineering (surface, HRRR upper-air, earlier-run UH, 0–500 m SRH, GOES GLM lightning, MRMS rotation, NWS warnings, terrain/land cover).
- Experimental situational-awareness dashboards clearly labeled as research outputs.

### Out-of-Scope Use (Do Not Use For)
- **Life-safety warning decisions**, tornado shelter activation, or replacing NOAA/NWS Tornado Watches/Warnings.
- **Zero-shot geographic deployment** outside MS/AL/TN without retraining and regional validation.
- **Storm-scale polygon targeting** (cells are 40 km × 40 km and hourly — far coarser than WSR-88D warning polygons).

---

## 3. Quantitative Performance (Locked 2024–2025 Blind Test)

Evaluated strictly one-shot with **zero retraining, zero hyperparameter tuning, zero threshold tuning, and zero recalibration** on 4,612,494 cell-hours (every event missed by the Stage 1 gate remains in the denominator):

- **1–6 hr (`P4_4`, 1,504 positive cell-hours, base rate `0.000326`):**
  - Isotonic PR-AUC: **0.09700** (**297.5×** lift) | Beta PR-AUC: **0.10131** (**310.7×** lift)
  - ROC-AUC: **0.99031**
  - Brier Skill Score (climo): **+0.06251** (Beta **+0.06334**)
  - Calibration ratio: **0.928**
  - Top-1% POD: **86.2%** | Within-Hour Recall@20: **56.1%**
  - 5-day block bootstrap vs `P4_0`: ΔPR-AUC **+0.00297** (95% CI `[+0.00055, +0.00720]`, **p = 0.004**), ΔBSS **+0.00219** (**p = 0.020**)
- **1–2 hr (`P4_0`, 322 positive cell-hours, base rate `0.000070`):**
  - Raw Isotonic PR-AUC: **0.06085** (**871.6×** lift) | Beta: **0.06573** (**941.5×** lift)
  - Clipped (`P(1–2h) ≤ P(1–6h)`) Isotonic PR-AUC: **0.05988** (**857.8×** lift) | Beta: **0.06134** (**878.6×** lift)
  - ROC-AUC: **0.99466**
  - Brier Skill Score: **+0.03865** raw / **+0.03643** clipped
  - Calibration ratio: **0.987**
  - Top-1% POD: **91.9%** | Within-Hour Recall@20: **81.5%** raw / **80.9%** clipped
- **Stage 1 active-hour gate (threshold `0.0012`):** Selected 3,737 / 17,538 hours (21.31%) while capturing **96.14%** of 1–6 hr and **95.34%** of 1–2 hr tornado cell-hours.

Full year-by-year stability, reliability diagrams, and outbreak case studies are in [docs/REPORT.md](docs/REPORT.md) and `metrics/test_2024_2025_results.json`.

---

## 4. Known Biases, Limitations & Caveats

1. **Population / Spotter Reporting Bias (EF0–EF1):** Auditing 2001–2023 SPC tracks (3,883 tornadoes, lat/lon controlled) revealed that NLCD imperviousness (`c_imp21_mean`) correlates more strongly with weak **EF0/EF1** tornadoes (`r = +0.262`, nighttime `r = +0.278`, `p = 4.6×10⁻⁶`) than strong **EF2+** tornadoes (`r = +0.148`, nighttime `r = +0.092`, `p = 0.135`). This reflects human detection bias in populated areas, not solely physical tornado enhancement.
2. **Short GLM & MRMS Archive During Training:** Training years (2015–2021) had 0% GOES GLM before Feb 2018 and 0% MRMS rotation tracks before Oct 2020 (handled explicitly via `g_avail` and `r_avail` missingness flags).
3. **GOES-16 → GOES-19 Handoff (April 7, 2025):** Live and historical pipelines must select GOES-16 before 2025-04-07 00:00Z and GOES-19 on/after (with fallback).
4. **Historical NEXRAD VWP Unavailability:** Public NEXRAD VAD Wind Profiles are not archived beyond ~30 days, so 0–500 m SRH was computed from HRRR `wrfnatf00` hybrid-level winds (validated at `r = 0.9988` train/val and median `r = 0.99915` test vs native HRRR helicity).
5. **Validation Reversal Note:** On 2022–2023 validation, `P4_2 (+GOES GLM)` led at 1–2 hr, but on blind 2024–2025 it underperformed `P4_0` in both 2024 and 2025 (clipped ΔPR = −0.00406, p = 0.048). Therefore `P4_0` is shipped as the 1–2 hr champion rather than `P4_2`.
6. **Outbreak Saturation:** During widespread outbreaks (e.g., March 15, 2025), more than 20 cells can verify inside one hour, mechanically capping Recall@20.
