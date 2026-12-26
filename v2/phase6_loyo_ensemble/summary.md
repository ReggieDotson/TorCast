# TorCast v2 Phase 6 Summary (LOYO-Frozen 2021–2023)

Strictly internal under `/workspace/tornado-research/torcast_v2_phase6/`. Zero 2024–2025 blind-test peeking. Nothing touched in `/workspace/torcast-release/`, `/workspace/torcast-alerts/`, `vectorworx.io`, or GitHub.

## Verdict vs. Official NWS TO.W (Locked 2024–2025 Blind Test: 205 Tornadoes, 30 EF2+, 15 Days)
- **Primary LOYO-frozen Headline (`P6_Headline`):** **`0.3575` Episode CSI** (track `0.4086`), **`56.3%` FAR**, `66.3%` TD POD, `86.7%` EF2+ POD (`26/30`), `16.3 min` median lead, `349 km²` median initial cone, `174` episodes, `563,807 km²-hr` (**22.1% less area-time than NWS Union**).
  - **Statistically beats Phase 5 (`Meta_P5P3_SVS`, `0.3315`):** `dCSI = +0.0277 [+0.0005, +0.0617]`, `P = 0.976`.
  - **Beats NWS Initial Polygons on FAR** (`56.3%` vs. `58.8%`, `dFAR = −2.4 pp`, `P = 0.783`) and is **statistically indistinguishable on CSI** (`0.3575` vs. `0.3781`, `dCSI = −0.0208 [−0.0670, +0.0382]`, `P = 0.201`), while still trailing NWS Init on TD POD (`dPOD = −15.3 pp`, `P = 0.000`).
  - **Still behind NWS Union (`0.4558`):** `dCSI = −0.0978 [−0.1492, −0.0343]`, `P = 0.002`.
- **Cone-width ablation (`P6_FixedCone_at_Headline`, `453 km²` initial cone vs. `349 km²` adaptive):** **`0.3779` Episode CSI** (track `0.4317`), **`54.2%` FAR**, `68.3%` TD POD, **`90.0%` EF2+ POD (`27/30`)**, **`17.6 min` median lead** (vs. NWS Init `17.0 min`), `647,527 km²-hr` (**10.5% less than NWS Union**). Dead tie with NWS Init on point CSI (`dCSI = +0.0002 [−0.0505, +0.0678]`, `P = 0.480`) with lower point FAR (`dFAR = −4.7 pp`, `P = 0.907`).
- **Key isolated ablations (1,000-resample paired day-block bootstrap):**
  - 3-year LOYO vs. single-year 2023 tuning (`P6_Headline` vs. `P6_23tuned_ablation`): `dCSI = +0.0396 [+0.0167, +0.0743]`, `P = 1.000`.
  - +50% training data, 2021–2023 vs. 2021–2022 (`P6_Headline` vs. `P6_2yr_at_Headline`): `dCSI = +0.0425 [+0.0103, +0.0802]`, `P = 0.994`.
  - Adaptive cone tightening hurt slightly vs. fixed cone (`P6_FixedCone_at_Headline` vs. `P6_Headline`): `dCSI = +0.0211 [+0.0081, +0.0365]`, `P = 1.000`.
  - Forcing union footprint <= 1,200 km² (`P6_Compact_NWS1200`) broke long-track episodes into duplicates: `0.2821` CSI, `65.6%` FAR (`dCSI = −0.0976` vs. NWS Init, `P = 0.000`).

## Head-to-Head Table (Locked 2024–2025 Blind Test)

| System | TD POD | Pre-TD POD | EF2+ POD | Ep FAR | Ep CSI (Track) | Med Lead | Init Cone / Union (km²) | Union km²-hr | Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NWS TO.W (Union)** | 87.8% | — | 100.0% (30/30) | 51.3% | 0.4558 (—) | 22.0m | 1076 / — | 723,752 | 337 |
| **NWS TO.W (Init Poly)** | 82.0% | — | 96.7% (29/30) | 58.8% | 0.3781 | 17.0m | 1076 / — | 271,478 | 337 |
| P3 `S5f` (frozen) | 71.2% | 65.9% | 90.0% (27/30) | 64.7% | 0.3087 (0.3479) | 19.1m | 842 / 1794 | 508,864 | 516 |
| P4 `P3+SVS_cmp` | 62.4% | 57.1% | 73.3% (22/30) | 58.9% | 0.3298 (0.3784) | 16.1m | 496 / 2060 | 495,404 | 192 |
| P5 `Meta_P5P3_SVS` | 63.4% | 57.1% | 80.0% (24/30) | 59.0% | 0.3315 (0.3646) | 16.1m | 494 / 2113 | 514,762 | 161 |
| **P6 `Headline` (LOYO-frozen)** | 66.3% | 59.5% | 86.7% (26/30) | 56.3% | 0.3575 (0.4086) | 16.3m | 349 / 2127 | 563,807 | 174 |
| P6 `Compact_NWS1200` | 61.0% | 55.1% | 83.3% (25/30) | 65.6% | 0.2821 (0.3421) | 15.3m | 283 / 1212 | 417,780 | 215 |
| P6 `UnionChallenger` | 70.2% | 64.4% | 86.7% (26/30) | 58.4% | 0.3535 (0.4110) | 16.7m | 355 / 2229 | 688,121 | 178 |
| *P6 `FixedCone_at_Headline` (ablation)* | 68.3% | 62.4% | 90.0% (27/30) | 54.2% | 0.3779 (0.4317) | 17.6m | 453 / 2490 | 647,527 | 168 |
| *P6 `23tuned_ablation`* | 61.5% | 54.6% | 83.3% (25/30) | 60.1% | 0.3190 (0.3623) | 16.0m | 348 / 1661 | 457,199 | 163 |
| *P6 `2yr_at_Headline` (ablation)* | 64.9% | 57.6% | 80.0% (24/30) | 61.7% | 0.3169 (0.3584) | 15.8m | 353 / 2086 | 529,263 | 183 |

## Non-Tornadic Test Days (4 Days)
- `2024-01-12`, `2024-05-17`, `2025-05-16`, `2025-05-17`
- False-alarm episodes: **P6 Headline `3`**, P6 Compact `3`, P6 23-tuned `3`, P6 Challenger `4`, P5 Meta `4`, P3 S5f `8` vs. **NWS `2`**.

## NLCD 2021 Urban Imperviousness Bias Audit
- `p6_y_any30_hyb`: Pearson `r = −0.0262`, Spearman `rho = −0.0211`, residual `r = +0.0013`
- `p6_y_any30_f3`: Pearson `r = −0.0258`, Spearman `rho = −0.0221`, residual `r = +0.0018`
- `p6_y_pre30_hyb`: Pearson `r = −0.0297`, Spearman `rho = −0.0205`, residual `r = +0.0043`
- `p6_y_pre45_hyb`: Pearson `r = −0.0320`, Spearman `rho = −0.0105`, residual `r = +0.0023`

## Plots (Visually Verified)
- `/workspace/tornado-research/torcast_v2_phase6/plots/v2_phase6_vs_nws_breakthrough.png`
- `/workspace/tornado-research/torcast_v2_phase6/plots/v2_phase6_outbreak_maps.png`
