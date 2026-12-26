# TorCast v2 Phase 3 — Scientific Evaluation Summary
*(Strictly internal under `/workspace/tornado-research/torcast_v2_phase3/`; TorCast v1, `vectorworx.io`, and GitHub remain untouched.)*

## Bottom Line
Phase 3 delivers a **statistically significant leap over Phase 2** on the locked 2024-2025 blind test (15 days, 160 monitored hours, 205 SPC tornadoes, 30 EF2+), using warning thresholds, cone geometry, and 2-scan hysteresis tuned **strictly on 2023 validation (zero test leakage)**:
- **2023-frozen P3 Full (842 km2 median cone — 22% smaller than NWS 1,076 km2):** **CSI 0.309** (track **0.348**), **FAR 64.7%**, **POD 71.2%** (65.9% pre-TD, **90.0% EF2+**, 27/30), **516 episodes** (**-42.0%** vs. Phase 2's 890), median pre-TD lead **19.1 min**.
- **Significant beat over Phase 2 (0.251 CSI, 72.5% FAR):** dCSI = **+0.0560** (95% CI [+0.0022, +0.1021], P(>0) = 0.982), dFAR = **-7.5 pp** ([-13.6, -0.3 pp], P(<0) = 0.979), -106,130 km2-hr union warned area-time.
- **2023-frozen threshold generalized with near-zero gap:** 0.3087 frozen vs. 0.3113 oracle diagnostic (d = 0.0026 CSI), confirming zero overfitting.
- **Honest verdict vs. Official NWS TO.W:** Not yet beating NWS. P3 Full trails NWS Init (0.378 CSI) by dCSI = -0.0706 ([-0.1256, -0.0180], P(>0) = 0.006) with **FAR CI overlapping zero** (+6.0 pp, [-0.4, +12.1 pp]), and trails NWS Union (0.456 CSI) by dCSI = -0.1476 ([-0.2019, -0.1034], P(>0) = 0.000).

## 1. Head-to-Head Table (Locked 2024-2025 Blind Test, 205 Tornadoes)
| System | Operating Point | TD POD | Pre-TD POD | EF2+ POD | Ep FAR (Raw) | Ep CSI (Track) | Med Pre-TD Lead | Med Area | Init km2-hr | Union km2-hr | Episodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Official NWS TO.W** | Union (337 warns) | **87.8%** | **75.1%** | **100.0%** | **51.3%** | **0.456** (0.483) | **22.0 min** | 1,076 km2 | 274,214 (SVS: 109,224) | 723,752 | 337 |
| Official NWS TO.W | Initial Poly Only | 82.0% | 67.8% | 96.7% | 58.8% | 0.378 | 17.0 min | 1,076 km2 | 274,214 | 271,478 | 337 |
| TorCast v2 Phase 1 | 30m MRMS Max CSI | 27.3% | 20.5% | 43.3% | 91.1% (91.5%) | 0.072 (0.089) | 10.5 min | 700 km2 | — | 145,200 | 662 |
| TorCast v2 Phase 2 (S0) | Max CSI (1-radar) | 73.7% | 70.7% | 86.7% | 72.5% (84.9%) | 0.251 (0.293) | 19.3 min | 491 km2 | 336,238 | 611,832 | 890 |
| **P3 Compact (y_any30)** | 2023-Frozen (k=2) | 62.4% | 57.1% | 73.3% | 69.6% (82.4%) | 0.257 (0.311) | 16.1 min | **496 km2** | **188,002** | 383,138 | 517 |
| **P3 Full (y_any30)** | 2023-Frozen (k=2) | **71.2%** | **65.9%** | **90.0%** | **64.7%** (75.7%) | **0.309** (**0.348**) | **19.1 min** | **842 km2** | 317,828 | 508,864 | **516** |
| P3 Raw-Prob (y_any30) | 2023-Frozen (k=2) | 70.2% | 64.4% | 90.0% | 65.8% (75.8%) | 0.299 (0.343) | 19.1 min | 844 km2 | 310,187 | 521,799 | 477 |
| P3 y_pre30 | 2023-Frozen (k=2) | 55.6% | 50.2% | 66.7% | 70.2% (83.6%) | 0.241 (0.280) | 15.6 min | 492 km2 | 170,203 | 336,752 | 459 |
| P3 y_pre45 Bridge | 2023-Frozen (k=2) | 61.0% | 55.1% | 66.7% | 64.5% (79.3%) | 0.290 (0.336) | **24.0 min** | 866 km2 | 376,120 | 598,995 | 439 |
| *P3 Full (Diagnostic)* | *2024-25 Oracle CSI* | *80.0%* | *75.6%* | *90.0%* | *66.2%* | *0.311 (0.347)* | *19.3 min* | *842 km2* | *454,845* | *705,080* | *705* |

### Paired Day-Block Bootstrap 95% CIs (B = 1,000, 15 Test Days)
| Comparison (B - A) | dCSI [95% CI] | dFAR [95% CI] | dPOD [95% CI] | dMed Pre-TD Lead [95% CI] | dUnion km2-hr [95% CI] |
| --- | --- | --- | --- | --- | --- |
| **P3 Full - Phase 2** | +0.0560 [+0.0022, +0.1021] | -0.0747 [-0.1361, -0.0032] | -0.0201 [-0.0702, +0.0620] | -0.42m [-3.33, +1.32] | -106,130 [-198,307, -28,908] |
| **P3 Full - NWS Init** | -0.0706 [-0.1256, -0.0180] | +0.0600 [-0.0036, +0.1213] | -0.1062 [-0.1674, -0.0250] | +1.25m [-3.18, +4.37] | +240,647 [+119,539, +364,232] |
| **P3 Full - NWS Union** | -0.1476 [-0.2019, -0.1034] | +0.1340 [+0.0798, +0.1934] | -0.1632 [-0.2189, -0.0821] | -3.58m [-10.12, +1.28] | -220,287 [-428,566, -41,975] |
| P3 Compact - Phase 2 | +0.0042 [-0.0356, +0.0333] | -0.0263 [-0.0702, +0.0310] | -0.1080 [-0.1839, +0.0000] | -2.79m [-6.28, -0.23] | -234,205 [-369,277, -110,917] |
| P3 Compact - NWS Union | -0.1994 [-0.2473, -0.1518] | +0.1824 [+0.1280, +0.2353] | -0.2510 [-0.3202, -0.1676] | -5.95m [-12.12, -0.15] | -348,362 [-591,718, -131,323] |

## 2. Phase 3 Ablation Waterfall (y_any30, 2024-2025 Blind Test)
| Stage | CSI (Pt) | CSI (Trk) | POD (Pt) | POD (Pre-TD) | EF2+ POD | Ep FAR | Med Lead | Area | Union km2-hr | Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 Phase 2 Baseline (1-radar) | 0.2506 | 0.2934 | 73.7% | 70.7% | 86.7% | 72.5% | 19.3m | 491 | 611,832 | 890 |
| S1a Drop Drifting Raw GLM Only | 0.2448 | 0.2864 | 60.0% | 55.1% | 80.0% | 70.8% | 17.9m | 492 | 437,003 | 612 |
| S1b + Drop doy/hour Memorizers | 0.2589 | 0.2969 | 65.4% | 60.5% | 83.3% | 70.0% | 18.0m | 491 | 461,987 | 660 |
| S2 + Multi-Radar Lowest-Beam Fusion | 0.2283 | 0.2690 | 83.9% | 81.5% | 96.7% | 76.1% | 18.5m | 494 | 779,767 | 1181 |
| S3 + Temporal Seq + Vertical + Rank | 0.2372 | 0.2788 | 78.5% | 74.1% | 86.7% | 74.6% | 18.9m | 493 | 683,934 | 974 |
| S4 + 4-Paradigm Ensemble (7 models) | 0.2546 | 0.2948 | 72.2% | 64.9% | 80.0% | 71.8% | 16.9m | 495 | 505,058 | 705 |
| S5c + 2023-Frozen k=2 (Compact) | 0.2568 | 0.3105 | 62.4% | 57.1% | 73.3% | 69.6% | 16.1m | 496 | 383,138 | 517 |
| **S5f + 2023-Frozen k=2 + 842 km2 (Full)** | 0.3087 | 0.3479 | 71.2% | 65.9% | 90.0% | 64.7% | 19.1m | 842 | 508,864 | 516 |

## 3. Fairness, Non-Tornadic Days, and EF2+ Miss Audits
- **NLCD 2021 Urban Bias:** y_any30 r=-0.0256 (resid +0.0007), y_pre30 r=-0.0264 (resid +0.0031), y_pre45 r=-0.0285 (resid +0.0007), mr_n_radars r=-0.0148.
- **4 Non-Tornadic Test Days (total episodes):** NWS=2, P2=8, P3c=8, P3f=8 (7 of 8 on 2025-05-17).
- **EF2+ Misses (30 total):** P3 Full hit 27/30 (**90.0%**, **0 EF3+ misses**; all 3 EF2 misses were single-radar n_radars=1 at 96-128 km range, 1.06-1.75 km AGL beam height). P3 Compact hit 22/30 (all 8 misses n_radars=1; 3 were track hits).

## 4. Remaining Gap Diagnosis vs. NWS Union (0.456 CSI)
- **Active-episode spatial overlap (nms_km=0 on 2023 val):** P3 Full 478/516 (92.6%) all, 304/334 (91.0%) false alarms vs. NWS 295/337 (87.5%).
- **Contingency vs. NWS Union (205 tornadoes):** both=139, NWS_only=41, P3f_only=7, neither=18.
- **P3 Full 59 missed tornadoes:** EF0/EFU=23, EF1=33, EF2=3, EF3+=0; no_obj_15km=1, single_radar_only=40/59, peaked_p>=0.16_failed_k2_or_cone=20/59.
- **March 15, 2025 (23 tornadoes):** NWS=61 (29 ver) | P2=206 (36 ver) | P3f=83 (30 ver).

## 5. Saved Plots
- /workspace/tornado-research/torcast_v2_phase3/plots/v2_phase3_vs_nws_waterfall.png
- /workspace/tornado-research/torcast_v2_phase3/plots/v2_phase3_vs_nws_20250315.png
