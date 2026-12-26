# TorCast v2 Phase 2 — Scientific Evaluation Summary
*(Strictly internal under `/workspace/tornado-research/torcast_v2_phase2/`; TorCast v1 / `vectorworx.io` / GitHub untouched)*

## 1. Dataset Scope & Rigor
- **Radar windows:** 100 radar-day windows across 8 WSR-88Ds (`KGWX`, `KDGX`, `KHTX`, `KBMX`, `KOHX`, `KMOB`, `KNQA`, `KMXX`; 15–150 km range rings)
- **NEXRAD Level-II scans:** 7,281 volume scans parsed (12,920 elevation cuts; 7,031 scans yielded >=1 couplet object)
- **Tracked storm objects:** 323,118 total Doppler velocity-couplet + dual-pol objects (**297,529 in-domain** MS/AL/TN)
- **Temporal split (zero leakage):**
  - Train (2021–2022): 33 windows (29 tornadic, 4 non-tornadic across 12 days; 100,308 in-domain rows)
  - Val / Isotonic Calibration (2023): 22 windows (18 tornadic, 4 non-tornadic across 9 days; 49,788 in-domain rows)
  - **Locked Blind Test (2024–2025):** 45 windows (37 tornadic, 8 non-tornadic across 15 days — 11 tornadic days + 4 high-shear non-tornadic days `2024-01-12`, `2024-05-17`, `2025-05-16`, `2025-05-17`; 147,433 in-domain rows; 27,636 tracks; **160 unique monitored hours**, **16,663,541 km²-hr** monitored area-time; **205 SPC tornadoes**: 62 EF0, 112 EF1, 22 EF2, 8 EF3, 1 EFU/-9)
- **Feature ban verification:** All 6 models (`P2-M1` through `P2-M6`) passed strict runtime ban assertions excluding `lat`, `lon`, `cell_idx`, `radar`, `day`, `year`, `az_deg`, `dist_km`, `nlcd*`, `imp*`, `pop*`, `urban*`, and all label columns.
- **Seeds & Calibration:** 5-seed LightGBM ensemble (`[42, 101, 202, 303, 404]`), isotonic calibration fitted strictly on 2023 validation set, paired day-block bootstrap (`B = 1,000`).

## 2. Head-to-Head vs. Official NWS `TO.W` & TorCast v2 Phase 1 (Same 205 Blind-Test Tornadoes)

| System | Operating Point | TD POD | Pre-TD POD | Track POD | EF2+ POD | Ep FAR (Raw FAR) | Ep CSI (Track CSI) | Med Pre-TD Lead | Med Cone/Poly Area | Warned Area-Time (`km²-hr`) | Episodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Official NWS `TO.W`** | TD Point (Union) | **87.8%** | **75.1%** | **88.3%** | **100.0%** | **51.3%** (48.4% trk) | **0.456** (0.483 trk) | **22.0 min** | `1,076 km²` | `274,214` (init) / `109,224` (seg) | 337 |
| Official NWS `TO.W` | Init Poly Only | 82.0% | 67.8% | — | 96.7% | 58.8% | 0.378 | 17.0 min | `1,076 km²` | `274,214` | 337 |
| TorCast v2 P1 (30m MRMS) | Max CSI | 27.3% | 20.5% | 30.7% | 43.3% | 91.1% (91.5%) | 0.072 (0.089) | 10.5 min | `700 km²` | `145,200` | 662 |
| TorCast v2 P1 (30m MRMS) | Matched Area | 35.1% | 28.3% | 40.5% | 53.3% | 93.3% (93.6%) | 0.059 (0.075) | 11.0 min | `689 km²` | `247,538` | 1,197 |
| **P2 `y_pre30` (M6)** | Max CSI | 57.6% | 54.6% | 61.5% | 66.7% | 73.1% (86.8%) | 0.225 (0.265) | 19.2 min | `487 km²` | `555,843` | 813 |
| P2 `y_pre30` (M6) | Matched Area | 41.0% | 40.5% | 45.4% | 46.7% | 73.9% (84.0%) | 0.190 (0.232) | 17.3 min | `484 km²` | `295,818` | 460 |
| P2 `y_pre30` (M6) | Match Pre-TD POD | 81.5% | **79.0%** | 84.4% | 93.3% | 77.4% (89.1%) | 0.215 (0.257) | 20.5 min | `489 km²` | `1,038,244` | 1,624 |
| P2 `y_pre30` (M6) | Match TD POD | **90.2%** | **89.3%** | **90.2%** | 93.3% | 81.5% (91.8%) | 0.181 (0.216) | 21.6 min | `488 km²` | `1,723,898` | 2,809 |
| **P2 `y_any30` (M6)** | Max CSI | 73.7% | 70.7% | 74.6% | 86.7% | 72.5% (84.9%) | **0.251** (0.293) | 19.3 min | `491 km²` | `611,832` | 890 |
| P2 `y_any30` (M6) | Matched Area | 48.8% | 45.4% | 53.7% | 63.3% | 70.2% (81.1%) | 0.227 (0.281) | 16.9 min | `493 km²` | `283,178` | 393 |
| P2 `y_any30` (M6) | Match Pre-TD POD | 79.0% | **77.1%** | 80.0% | 93.3% | 74.5% (86.4%) | 0.238 (0.282) | 19.5 min | `490 km²` | `792,756` | 1,143 |
| P2 `y_any30` (M6) | Match TD POD | **89.8%** | **88.3%** | **89.8%** | 96.7% | 79.1% (90.0%) | 0.204 (0.241) | 21.1 min | `489 km²` | `1,400,201` | 2,098 |
| P2 `y_pre30` (M2 noCC) | Max CSI | 63.9% | 60.0% | 65.4% | 76.7% | 74.6% (84.9%) | 0.222 (0.250) | 18.7 min | `475 km²` | `534,126` | 767 |
| P2 `y_pre30` (M2 noCC) | Match TD POD | 87.3% | **84.4%** | 87.8% | 96.7% | 78.9% (88.6%) | 0.205 (0.233) | 19.8 min | `485 km²` | `1,159,475` | 1,659 |
| **P2 `y_pre45` Bridge (M6)** | Max CSI | 73.7% | 72.2% | 77.6% | 80.0% | 71.3% (85.2%) | **0.260** (0.303) | **31.7 min** | `848 km²` | `1,342,033` | 1,268 |
| P2 `y_pre45` Bridge (M6) | Match TD POD | 87.3% | **86.3%** | **88.8%** | 90.0% | 74.0% (87.0%) | 0.250 (0.291) | **35.5 min** | `847 km²` | `2,004,351` | 2,060 |

*Note:* Non-tornadic high-shear blind-test days produced almost zero false alarms: `0.1%` of `y_pre30` Max-CSI cones (6/5,611) and `0.4%` of `y_any30` Max-CSI cones (22/5,711). Over **99.6%** of FAR originates inside active tornado outbreak days.

## 3. Feature Ablations & Paired Day-Block Bootstrap (1,000 resamples)

### `y_pre30` (test positives = 1,908 / 147,433 = 1.29%)
| Model | Feats | PR-AUC (Lift) | ROC-AUC | BSS (iso) | Obj CSI |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P2-M1_kinematic` | 62 | 0.0699 (5.4x) | 0.8473 | +0.0304 | 0.068 |
| `P2-M2_dualpol_noCC` | 86 | 0.0716 (5.5x) | 0.8592 | +0.0347 | 0.072 |
| `P2-M3_dualpol_CC` | 100 | 0.0716 (5.5x) | 0.8590 | +0.0342 | 0.068 |
| `P2-M4_plus_GLM2m` | 117 | 0.0667 (5.2x) | 0.8547 | +0.0305 | 0.072 |
| `P2-M5_plus_ENV` | 177 | 0.0721 (5.6x) | 0.8641 | +0.0300 | 0.069 |
| `P2-M6_full_DEM` | 194 | **0.0769 (5.9x)** | 0.8625 | +0.0321 | 0.072 |

Bootstrap ΔPR-AUC (95% CI, P(>0)):
- `M2 vs M1` (Pre-TD Dual-Pol, no CC): `+0.0017 [-0.0036, +0.0073]`, P=0.719 | ΔROC = `+0.0114`, **P=1.000**
- `M3 vs M2` (CC/TDS): `-0.0000 [-0.0041, +0.0039]`, P=0.481 | ΔROC = `-0.0001`, P=0.432
- `M4 vs M3` (2-min GLM): `-0.0046 [-0.0092, +0.0007]`, **P=0.036** (negative!) | ΔROC = `-0.0035`, P=0.170
- `M5 vs M4` (HRRR+SRH05): `+0.0062 [-0.0029, +0.0161]`, P=0.901 | ΔROC = `+0.0100`, P=0.939
- `M6 vs M5` (90m DEM): `+0.0053 [-0.0003, +0.0121]`, P=0.968 | ΔROC = `-0.0013`, P=0.236
- `M6 vs M1` (Total): `+0.0084 [-0.0029, +0.0215]`, P=0.921 | ΔROC = `+0.0165`, P=0.953

### `y_any30` (test positives = 3,396 / 147,433 = 2.30%)
- `M1`: PR=0.1480 (6.4x), ROC=0.8569, BSS=+0.0550
- `M2` (no CC dual-pol): PR=0.1707 (7.4x), ROC=0.8703, BSS=+0.0685 (**ΔPR=+0.0221 [+0.0083, +0.0369], P=1.000**; ΔROC=+0.0131, P=1.000)
- `M4` (+CC+GLM): PR=0.1509 (6.6x), ROC=0.8595, BSS=+0.0584 (**ΔPR=-0.0182 [-0.0324, -0.0046], P=0.008**; ΔROC=-0.0099, P=0.037)
- `M6` (+ENV+DEM): PR=**0.1842 (8.0x)**, ROC=**0.8795**, BSS=**+0.0890** (**ΔPR=+0.0334 [+0.0079, +0.0569], P=0.991**; ΔROC=+0.0203, P=0.997)

### `y_pre45` (test positives = 3,255 / 147,433 = 2.21%)
- `M1`: PR=0.0844 (3.8x), ROC=0.7988, BSS=+0.0323
- `M2`: PR=0.0894 (4.1x), ROC=0.8109, BSS=+0.0362 (**ΔPR=+0.0049 [+0.0014, +0.0081], P=0.999**; ΔROC=+0.0117, P=1.000)
- `M4`: PR=0.0809 (3.7x), ROC=0.8087, BSS=+0.0316 (ΔPR=-0.0071 [-0.0135, +0.0011], P=0.038)
- `M6`: PR=**0.0937 (4.2x)**, ROC=**0.8255**, BSS=**+0.0366** (ΔPR=+0.0132 [-0.0054, +0.0295], P=0.931)

**Why GLM hurt on top of NEXRAD Level-II:** Distribution audit found `glm_area_mean14` shifted **+11.2% median / +19.7% p90** between 2021–2023 (`431–436 km²`, p90 `975–980 km²`) and 2024–2025 (`485 km²`, p90 `1,173 km²`), yet it was the **#2 highest-gain feature** in `y_pre30` and `y_any30`. Normalized/jump-only GLM features should replace raw flash-area levels in Phase 3.

## 4. Post-Hoc NLCD 2021 Urban Bias Audit (n = 147,077 test rows)
- `y_pre30`: Pearson `r(pred, imp) = -0.0331`, Spearman `rho = -0.0496`, `r(resid, imp) = +0.0052`
- `y_any30`: Pearson `r(pred, imp) = -0.0292`, Spearman `rho = -0.0399`, `r(resid, imp) = +0.0021`
Zero urban reporting bias confirmed.

## 5. Anchor Lag & Miss Diagnosis (205 Test Tornadoes)
- Median min distance to pre-TD couplet (`[-30m, 0)`): **3.26 km**
- Within 10 km / 15 km / 25 km pre-TD: **82.0%** / **98.0%** (201/205) / **99.5%** (204/205)
- Aligned in cone window (`[-15m, 0)`): **89.8%** (only **8.8%** >8 km cross-track, **1.0%** behind anchor — down from **40.6%** in Phase 1!)
- Median |cross-track| error: **1.65 km**; median along-track offset: **1.96 km**
- Object-level proxy misses at `y_any30` MaxCSI (`thr=0.1761`): 54 missed (21 EF0, 30 EF1, 3 EF2; 0 EF3); only 1 had no couplet <=15 km. Missed couplets had much weaker low-level (`dv_g2g = 18.6` vs `30.5 m/s`) and mid-level (`mid_dv_max = 34.9` vs `45.8 m/s`) rotation.
- 3 EF2+ proxy misses: `2024-12-28` (85.6 km, `dv_g2g=16.0`, `mid_dv=47.8`), `2025-02-15` (80.9 km, `dv_g2g=15.3`, `mid_dv=43.3`), `2025-03-31` (128.9 km, beam height `1.77 km`).

## 6. Plots
- `/workspace/tornado-research/torcast_v2_phase2/plots/v2_phase2_vs_nws_20250315.png`
- `/workspace/tornado-research/torcast_v2_phase2/plots/v2_phase2_vs_nws_curves.png`
