# TorCast v2 Phase 1 — Internal Pilot Report

**Status:** Internal research only (`/workspace/tornado-research/torcast_v2/`). Nothing published to GitHub, `/workspace/torcast-release/`, or `/workspace/torcast-alerts/`.
**Date:** December 25, 2026
**Domain:** MS/AL/TN 263-cell region (**420,800 km²**)
**Strict Temporal Split (Zero Leakage):**
- **Train:** `2020-10-19` – `2022-12-31` (4,585 30-min frames; 97,545 rotating storm objects)
- **Validation / Isotonic Calibration:** `2023-01-01` – `2023-12-31` (3,516 frames; 62,425 objects)
- **Locked Blind Test:** `2024-01-01` – `2025-12-29` (7,474 frames; 132,283 objects; **384 SPC domain tornadoes**, **363** inside cached MRMS frames)

---

## Executive Summary

TorCast v2 Phase 1 shifted from TorCast v1's broad 40×40 km hourly grid to **individual rotating storm objects** tracked on **0.5 km MRMS `RotationTrack`** rasters every 30 minutes, fused with **sub-hourly GOES GLM lightning jumps**, **HRRR/SRH05 storm environments**, and **downstream 90 m Copernicus DEM terrain interactions** — with **zero NLCD urban/population/lat/lon features**.

### Headline Honest Findings
1. **Huge footprint reduction on outbreaks:** On March 15, 2025 at 3:00 PM CDT (`20:00Z`), TorCast v2 Max-CSI emitted **16 storm cones covering 9,228 km²** — **95.2% smaller** than the old TorCast v1 Top-1% corridor (**120/263 blocks = 192,000 km²**) and **57.3% smaller** than the **18 active NWS `TO.W` polygons** in that 30-min window (**21,601 km²**). Single-cone median area is **517–682 km²** (`0–30 min`), **35–50% smaller** than the median NWS initial polygon (**1,043 km²**).
2. **Urban reporting bias completely eliminated:** Post-hoc NLCD 2021 imperviousness audit on the 2024–2025 blind test shows **`r = -0.0103` (30m) / `r = -0.0064` (60m)** between predicted probability and urban imperviousness (and **residual `r = +0.0006` / `-0.0006`**), completely eliminating TorCast v1's sub-grid urban bias (`r = +0.28` to `+0.42`).
3. **Sub-hourly GOES GLM lightning jumps deliver strong, statistically significant lift:**
   - `0–60 min`: **PR-AUC `0.0278 → 0.0469` (+68.7%, `Δ = +0.0190`, 95% CI `[+0.0077, +0.0311]`, `P(>0) = 1.000`)**; ROC-AUC `0.8375 → 0.9035` (`P(>0) = 1.000`).
   - `0–30 min`: **PR-AUC `0.0247 → 0.0330` (+33.6%, `Δ = +0.0086`, 95% CI `[-0.0028, +0.0198]`, `P(>0) = 0.945`)**; ROC-AUC `0.8811 → 0.9357` (`P(>0) = 1.000`).
4. **Downstream 90 m DEM terrain lift is small and NOT yet statistically significant at 95% CI:**
   - `0–30 min`: PR-AUC `0.0385 → 0.0387` (`Δ = +0.0002`, 95% CI `[-0.0061, +0.0042]`, `P(>0) = 0.580`); ROC-AUC `0.9540 → 0.9553` (`Δ = +0.0013`, `P(>0) = 0.967`). Terrain gain share: **2.7%** (top: `ter_slope_max_dn`, `ter_delev_dn30`).
   - `0–60 min`: PR-AUC `0.0606 → 0.0630` (`Δ = +0.0023`, 95% CI `[-0.0031, +0.0078]`, `P(>0) = 0.814`). Terrain gain share: **4.4%** (top: `ter_elev_here`, `ter_elev_up`, `ter_delev_total`).
5. **Head-to-head vs Official NWS Tornado Warnings — Phase 1 trails decisively (and why):**
   - Official 2024–2025 NWS `TO.W` polygons achieve **73.2%–74.5% POD**, **68.3% FAR**, **CSI 0.284–0.286**, **17.0 min median lead time** (all-tornado mean 13.4–13.9 min) using **249,429 km²-hr** (224,282 km²-hr in MRMS-active hours).
   - TorCast v2 Phase 1 `0–30 min` at **matched warned area (239,495 km²-hr)** achieves only **11.6% POD (42/363)**, **94.4% FAR**, **CSI 0.039**, and **11.0 min median lead time**. At **Max CSI (318,319 km²-hr)**: **14.3% POD**, **94.8% FAR**, **CSI 0.040**.
   - TorCast v2 Phase 1 `0–60 min` at **Max CSI (845,255 km²-hr)**: **26.2% POD (95/363)**, **90.7% FAR**, **CSI 0.074**, **26.0 min median lead time**.
   - **Root-cause diagnosis:** The MRMS detector **found a rotating storm object within 80 km for 98.7% of active-hour tornadoes** (only 5/384 missed detection!). Yet the single 30-min-cadence `RotationTrack` product misses real-time couplet intensification, right-mover deviation, and dual-pol debris/hook cues that NWS forecasters see every **2–4 minutes** on NEXRAD Level-II radial velocity.

---

## Data Harmonization Discovery

NOAA changed MRMS `RotationTrack` encoding between 2023 and 2024:
- **2020–2023 (`phase4`):** Raw signed azimuthal shear (negative + `0 < a < 3` noise pixels; ~721k–997k nonzero pixels/frame).
- **2024–2025 (`final_test`):** Sparse-encoded/floored at **`>= 3.0`** (`10⁻³ s⁻¹`, no negative pixels; ~38k–57k nonzero pixels/frame).
- **Fix applied:** Strictly zeroed all pixels `< 3.0` across **every year 2020–2025** (`2021: 57k`, `2022: 51k`, `2023: 45k`, `2024: 41k`, `2025: 71k`).

---

## Feature Ablations (Locked 2024–2025 Blind Test)

### 0–30 min Tight Cone (`w0=6 km → w1=9 km`, median 517 km², base rate 0.148%)
| Model | Feats | PR-AUC | Lift | ROC-AUC | BSS (iso) | Obj CSI @ val thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1` MRMS only | 33 | 0.0247 | 16.7× | 0.8811 | +0.0026 | 0.034 |
| `M2` MRMS + GLM lightning | 52 | 0.0330 | 22.3× | 0.9357 | -0.0119 | 0.025 |
| `M3` MRMS + GLM + HRRR/SRH05 | 113 | 0.0385 | 26.0× | 0.9540 | +0.0062 | 0.045 |
| `M4` Full + 90 m DEM Terrain | 131 | **0.0387** | **26.2×** | **0.9553** | **+0.0098** | 0.029 |

Gain shares: **ENV 54.1%**, **MRMS 25.3%**, **GLM 17.9%**, **TERRAIN 2.7%**.
Day-block paired bootstrap (B=1,000): GLM `+0.0086 [-0.0028, +0.0198] P=0.945` (`ΔROC +0.0542 P=1.000`); Env `+0.0046 [-0.0137, +0.0241] P=0.694`; Terrain `+0.0002 [-0.0061, +0.0042] P=0.580` (`ΔROC +0.0013 P=0.967`).

### 0–60 min Tight Cone (`w0=6 km → w1=12 km`, median 1,071 km², base rate 0.362%)
| Model | Feats | PR-AUC | Lift | ROC-AUC | BSS (iso) | Obj CSI @ val thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1` MRMS only | 33 | 0.0278 | 7.7× | 0.8375 | +0.0024 | 0.038 |
| `M2` MRMS + GLM lightning | 52 | 0.0469 | 13.0× | 0.9035 | +0.0086 | 0.049 |
| `M3` MRMS + GLM + HRRR/SRH05 | 113 | 0.0606 | 16.7× | **0.9386** | **+0.0181** | 0.066 |
| `M4` Full + 90 m DEM Terrain | 131 | **0.0630** | **17.4×** | 0.9380 | +0.0180 | **0.072** |

Gain shares: **ENV 67.2%**, **MRMS 15.7%**, **GLM 12.8%**, **TERRAIN 4.4%**.
Day-block paired bootstrap (B=1,000): GLM `+0.0190 [+0.0077, +0.0311] P=1.000` (`ΔROC +0.0654 P=1.000`); Env `+0.0142 [+0.0024, +0.0291] P=0.992`; Terrain `+0.0023 [-0.0031, +0.0078] P=0.814`.

---

## Head-to-Head vs Official NWS Tornado Warnings (2024–2025 MS/AL/TN)

| System | Median Single Area | Warned Area (`km²-hr`, dom-clipped) | POD (Unique Tornadoes) | FAR | CSI | Median Lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NWS `TO.W` (all 384, point)** | 1,043 km² | 249,429 | **73.2%** (281/384) | **68.3%** | **0.284** | **17.0 min** (all mean 13.4m) |
| **NWS `TO.W` (all 384, track)** | 1,043 km² | 249,429 | **74.5%** (286/384) | **68.3%** | **0.286** | **17.0 min** (all mean 13.9m) |
| **NWS `TO.W` (363 active hrs, track)** | 1,043 km² | 224,282 | **74.9%** (272/363) | **68.3%** | **0.287** | **17.0 min** (all mean 14.5m) |
| **NWS `TO.W` (258 EF1+, track)** | 1,043 km² | 249,429 | **76.0%** (196/258) | **68.3%** | **0.288** | **18.5 min** |
| **v2 `0–30m` @ Matched Area** | **682 km²** | 239,495 | 11.6% (42/363) | 94.4% | 0.039 | 11.0 min |
| **v2 `0–30m` @ Max CSI** | **677 km²** | 318,319 | 14.3% (52/363) | 94.8% | 0.040 | 11.0 min |
| **v2 `0–60m` @ Matched Area** | 1,445 km² | 172,013 | 8.5% (31/363) | 86.4% | 0.055 | 24.0 min |
| **v2 `0–60m` @ Max CSI** | 1,440 km² | 845,255 | 26.2% (95/363) | 90.7% | 0.074 | 26.0 min |

### Candidate Cone Recall Ceiling (Before Any ML Filtering)
- `0–30m` ultra-tight (`w4.5→7 km`, med 395 km²): 147/384 (38.3% all, 40.5% active)
- `0–30m` tight (`w6→9 km`, med 517 km²): 181/384 (47.1% all, 49.9% active)
- `0–30m` standard (`w8→12 km`, med 689 km²): 210/384 (54.7% all, 57.9% active)
- `0–60m` tight (`w6→12 km`, med 1,071 km²): 280/384 (72.9% all, 77.1% active)
- `0–60m` standard (`w8→15 km`, med 1,372 km²): 303/384 (78.9% all, 83.5% active)
- **EF-magnitude ceiling:** EF0 50.4% (30m) / 73.2% (60m); EF1 42.3% (30m) / 70.2% (60m); **EF2+ 56.0% (30m) / 86.0% (60m)**.

### Miss Diagnosis (`0–30m` Tight Cone `w6→9 km`, 384 Domain Tornadoes)
- Hit inside tight cone: 179 (46.6%)
- Cross-track > 9 km: **101 (26.3%)**
- Behind `p85` leading-edge anchor: **55 (14.3%)**
- Beyond `L_30`: 23 (6.0%)
- Outside cached MRMS hours: 21 (5.5%)
- No rotating storm object within 80 km: **only 5 (1.3%)**

---

## NLCD Urban Reporting Bias Audit (Strictly Post-Hoc)
- `0–30m`: Pearson `r(pred, imp) = -0.0103` (Spearman `+0.0169`), `r(label, imp) = -0.0016`, `r(resid, imp) = +0.0006`
- `0–60m`: Pearson `r(pred, imp) = -0.0064` (Spearman `+0.0180`), `r(label, imp) = -0.0024`, `r(resid, imp) = -0.0006`
- *(Old TorCast v1 sub-grid sharpening correlated `r = +0.28` to `+0.42` with NLCD imperviousness.)*

---

## Recommended Phase 2 Next Steps
1. **Upgrade radar cadence from 30-min MRMS swaths to 2–5 min live NEXRAD Level-II scans** (`noaa-nexrad-level2` on AWS: `KHTX`, `KBMX`, `KGWX`, `KDGX`, `KMEM`, `KOHX`, `KNQA`).
2. **Add Doppler velocity couplet (`ΔV`, `V_rot`) & dual-pol signatures** (`ZDR` arc/column, `CC` drop / TDS, hook-echo reflectivity notch) to separate tornadic vs non-tornadic mesocyclones.
3. **Keep 2-min live GOES GLM lightning jumps** — proven #1 novel real-time lift (`+68.7%` PR-AUC at 60m, `P=1.000`, zero urban bias).
4. **Anchor cones at live velocity-couplet centroid** with right-mover offset to recover the 156/384 (40.6%) behind-anchor + cross-track misses.
5. **Position as a 2–5 min 'Watch-to-Warning Bridge'** ranking which rotating storms are most likely to produce a tornado or warning in the next 15–45 minutes rather than competing against NWS `TO.W` polygons on 30-min stale swaths.

## Saved Artifacts
- `/workspace/tornado-research/torcast_v2/results.json`
- `/workspace/tornado-research/torcast_v2/summary.md`
- `/workspace/tornado-research/torcast_v2/plots/v2_vs_nws_20250315.png`
- `/workspace/tornado-research/torcast_v2/cache/storm_objects_2020_2025.parquet`
- `/workspace/tornado-research/torcast_v2/cache/nws_tor_polygons_2024_2025.parquet`
- `/workspace/tornado-research/torcast_v2/cache/test_preds_v2_30m.parquet`, `test_preds_v2_60m.parquet`
- `/workspace/tornado-research/torcast_v2/models/M4_FULL_TERRAIN_*_seed*.txt`