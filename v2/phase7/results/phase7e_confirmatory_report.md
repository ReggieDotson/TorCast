# TorCast v2 Phase 7E — Preregistered Out-of-Sample Confirmatory Report

**Protocol:** Strictly frozen Tier-1 (2017–2023, 54 days) models and thresholds. **ZERO retraining, ZERO threshold tuning.**
**Tier-3 Lockfile SHA-256:** `a2341d469b6c9a52e69b4fe7ff70e8ab881a3d4924d2a7d154c7fc309c8a112c` (verified)
**Tier-3 Window Selection:** 100% outcome-blind & warning-blind HRRR F00 REFC (`tier3_windows_manifest.json`, SHA-256 `7e3322c0461931443e33ed6311c07689aaef0df9572ea89591aaec9d7ebb1c94`)
**Frozen Fusion:** `w_tab=0.676784, w_sp=0.317592, intercept=0.284443`, `causal_ewma(halflife_s=270)`
**Frozen Thresholds:** Primary `7D_Fus_EWMA_Uncon=[0.14, 0.11, 0.36, 2]`, Secondary `7D_Fus_EWMA_MatchB=[0.3, 0.24, 0.58, 2]`, Ablation `7B_Tab_C0_Uncon=[0.13, 0.1, 0.34, 2]`
**Causal Audit (Tier 3):** `mid_age_s < 0: 0`, `dp_age_s < 0: 0`, `age_min < 0: 0` across 313,877 detections / 61,147 tracks

## 0. Tier 1 Reference (2017–2023 Nested-LOYO, Frozen Source)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 927 | 0.816 | 0.926 | 0.818 | 0.535 | **0.4207** | 0.4644 | 0.5200 | 16.0 | 979 | 596,120 |
| `NWS_Union_Audited` | 927 | 0.861 | 0.963 | 0.893 | 0.444 | **0.5099** | 0.5290 | 0.5800 | 21.0 | 979 | 2,198,403 |
| `7B_Tab_C0_Uncon` | 552 | 0.733 | 0.881 | 0.661 | 0.522 | **0.4074** | 0.5095 | 0.4450 | 23.9 | 531 | 1,313,166 |
| `7D_Fus_EWMA_Uncon` | 578 | 0.771 | 0.926 | 0.703 | 0.503 | **0.4328** | 0.5343 | 0.4613 | 24.1 | 517 | 1,527,189 |
| `7D_Fus_EWMA_MatchB` | 291 | 0.517 | 0.763 | 0.463 | 0.378 | **0.3933** | 0.4426 | 0.4372 | 22.1 | 517 | 572,826 |

## 1. PRIMARY CONFIRMATORY — Sealed Tier 3 (2025–2026)
- Coverage: **43 UTC days**, **159 radar windows**, **313,877 storm objects**, **101 covered tornadoes** (**4 EF2+**)
- Ground truth note: 2025 uses finalized `1950-2025_actual_tornadoes.csv`; 2026 uses official SPC filtered daily storm reports (`filtered_torn.csv`) with preliminary EF ratings parsed from NWS survey comments.

| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 146 | 0.693 | 1.000 | 0.727 | 0.651 | **0.3025** | 0.3571 | 0.3025 | 15.0 | 794 | 79,748 |
| `NWS_Union_Audited` | 146 | 0.743 | 1.000 | 0.773 | 0.589 | **0.3597** | 0.4011 | 0.3597 | 16.0 | 794 | 312,841 |
| `7D_Fus_EWMA_Uncon` | 115 | 0.554 | 1.000 | 0.591 | 0.713 | **0.2332** | 0.3060 | 0.2332 | 15.2 | 450 | 164,983 |
| `7D_Fus_EWMA_MatchB` | 25 | 0.247 | 0.250 | 0.045 | 0.640 | **0.1719** | 0.2137 | 0.1719 | 16.5 | 415 | 28,273 |
| `7B_Tab_C0_Uncon` | 91 | 0.426 | 0.250 | 0.409 | 0.714 | **0.2062** | 0.2590 | 0.2062 | 13.2 | 451 | 124,000 |

### Tier 3 Paired Day-Block Bootstrap (B=5000, all 10 metrics)
| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) | p (perc) |
|---|---|---:|---:|---:|---|---:|---:|
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_rate_pt` | 0.3025 | 0.2332 | **-0.0693** | [-0.2370, +0.0275] | 0.3742 | 0.2044 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_count_pt` | 0.3571 | 0.3060 | **-0.0511** | [-0.2530, +0.0703] | 0.5748 | 0.4476 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_rate_trk` | 0.3025 | 0.2332 | **-0.0693** | [-0.2370, +0.0275] | 0.3742 | 0.2044 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `pod_pt` | 0.6931 | 0.5545 | **-0.1386** | [-0.3404, +0.0102] | 0.1138 | 0.0596 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `ef2_pod` | 1.0000 | 1.0000 | **+0.0000** | [+0.0000, +0.0000] | 1.0000 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `pod_lt50km` | 0.7273 | 0.5909 | **-0.1364** | [-0.4118, +0.1111] | 0.2989 | 0.1348 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `far_pt` | 0.6507 | 0.7130 | **+0.0624** | [-0.0573, +0.2969] | 0.5422 | 0.3584 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `lead_min` | 15.0000 | 15.2275 | **+0.2275** | [-7.9318, +4.2572] | 0.9472 | 0.5593 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `area_km2` | 794.1331 | 450.0109 | **-344.1222** | [-555.4428, -221.3501] | 0.0004 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `km2_hr` | 79747.9042 | 164982.9630 | **+85235.0588** | [+17494.8727, +173722.0169] | 0.0306 | 0.0036 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_rate_pt` | 0.2062 | 0.2332 | **+0.0270** | [-0.0325, +0.0780] | 0.3170 | 0.3320 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_count_pt` | 0.2590 | 0.3060 | **+0.0470** | [-0.0125, +0.0960] | 0.0856 | 0.1132 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_rate_trk` | 0.2062 | 0.2332 | **+0.0270** | [-0.0325, +0.0780] | 0.3170 | 0.3320 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `pod_pt` | 0.4257 | 0.5545 | **+0.1287** | [+0.0385, +0.2083] | 0.0018 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `ef2_pod` | 0.2500 | 1.0000 | **+0.7500** | [+0.0000, +1.0000] | 0.0922 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `pod_lt50km` | 0.4091 | 0.5909 | **+0.1818** | [+0.0000, +0.3333] | 0.0630 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `far_pt` | 0.7143 | 0.7130 | **-0.0012** | [-0.0712, +0.0823] | 0.9756 | 0.9944 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `lead_min` | 13.2021 | 15.2275 | **+2.0254** | [-2.1419, +6.7533] | 0.6291 | 0.6093 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `area_km2` | 451.3532 | 450.0109 | **-1.3423** | [-19.2797, +11.6014] | 0.8356 | 0.7992 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `km2_hr` | 123999.9760 | 164982.9630 | **+40982.9870** | [+18788.9417, +68893.9877] | 0.0038 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_rate_pt` | 0.3025 | 0.1719 | **-0.1306** | [-0.3465, +0.0199] | 0.1776 | 0.0864 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_count_pt` | 0.3571 | 0.2137 | **-0.1435** | [-0.3898, +0.0307] | 0.2000 | 0.1164 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_rate_trk` | 0.3025 | 0.1719 | **-0.1306** | [-0.3465, +0.0199] | 0.1776 | 0.0864 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `pod_pt` | 0.6931 | 0.2475 | **-0.4455** | [-0.6232, -0.2152] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `ef2_pod` | 1.0000 | 0.2500 | **-0.7500** | [-1.0000, +0.0000] | 0.0922 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `pod_lt50km` | 0.7273 | 0.0455 | **-0.6818** | [-0.9167, -0.5000] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `far_pt` | 0.6507 | 0.6400 | **-0.0107** | [-0.2529, +0.3296] | 0.9416 | 0.9624 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `lead_min` | 15.0000 | 16.5435 | **+1.5435** | [-5.9534, +11.7423] | 0.6492 | 0.6183 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `area_km2` | 794.1331 | 414.8044 | **-379.3287** | [-592.1514, -254.7272] | 0.0002 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `km2_hr` | 79747.9042 | 28272.5293 | **-51475.3749** | [-124316.7336, -1063.4127] | 0.0888 | 0.0416 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_rate_pt` | 0.3597 | 0.2332 | **-0.1265** | [-0.3332, -0.0087] | 0.1734 | 0.0284 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_count_pt` | 0.4011 | 0.3060 | **-0.0951** | [-0.3197, +0.0462] | 0.3666 | 0.2252 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_rate_trk` | 0.3597 | 0.2332 | **-0.1265** | [-0.3332, -0.0087] | 0.1734 | 0.0284 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `pod_pt` | 0.7426 | 0.5545 | **-0.1881** | [-0.3846, -0.0345] | 0.0364 | 0.0096 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `ef2_pod` | 1.0000 | 1.0000 | **+0.0000** | [+0.0000, +0.0000] | 1.0000 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `pod_lt50km` | 0.7727 | 0.5909 | **-0.1818** | [-0.5000, +0.0556] | 0.1974 | 0.0680 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `far_pt` | 0.5890 | 0.7130 | **+0.1240** | [-0.0163, +0.4027] | 0.3404 | 0.1112 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `lead_min` | 16.0000 | 15.2275 | **-0.7725** | [-8.6622, +3.7572] | 0.7083 | 0.3757 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `area_km2` | 794.1331 | 450.0109 | **-344.1222** | [-555.4428, -221.3501] | 0.0004 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `km2_hr` | 312840.7055 | 164982.9630 | **-147857.7425** | [-433437.2473, +43123.6633] | 0.2224 | 0.2000 |

## 2. Internal Reference — Tier 2 (2024–2025, 15 days / 45 windows)
- Coverage: **15 UTC days**, **45 radar windows**, **229,254 storm objects**, **205 covered tornadoes** (**30 EF2+**)

| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 337 | 0.820 | 0.967 | 0.744 | 0.582 | **0.3831** | 0.4190 | 0.4339 | 17.0 | 1076 | 274,214 |
| `NWS_Union_Audited` | 337 | 0.883 | 1.000 | 0.861 | 0.504 | **0.4650** | 0.4827 | 0.5004 | 22.0 | 1076 | 985,340 |
| `7D_Fus_EWMA_Uncon` | 206 | 0.785 | 0.967 | 0.744 | 0.539 | **0.4095** | 0.5095 | 0.4411 | 24.5 | 512 | 621,077 |
| `7D_Fus_EWMA_MatchB` | 101 | 0.459 | 0.767 | 0.488 | 0.525 | **0.3044** | 0.3643 | 0.3519 | 18.5 | 492 | 201,135 |
| `7B_Tab_C0_Uncon` | 194 | 0.732 | 0.933 | 0.698 | 0.546 | **0.3889** | 0.4823 | 0.4210 | 22.3 | 519 | 532,778 |

### Tier 2 Paired Day-Block Bootstrap (B=5000, all 10 metrics)
| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) | p (perc) |
|---|---|---:|---:|---:|---|---:|---:|
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_rate_pt` | 0.3831 | 0.4095 | **+0.0265** | [-0.0219, +0.0670] | 0.2392 | 0.2704 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_count_pt` | 0.4190 | 0.5095 | **+0.0905** | [+0.0321, +0.1451] | 0.0020 | 0.0040 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_rate_trk` | 0.4339 | 0.4411 | **+0.0071** | [-0.0529, +0.0582] | 0.8080 | 0.8192 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `pod_pt` | 0.8195 | 0.7854 | **-0.0341** | [-0.1048, +0.0600] | 0.4176 | 0.3988 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `ef2_pod` | 0.9667 | 0.9667 | **+0.0000** | [-0.1176, +0.0952] | 1.0000 | 0.6940 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `pod_lt50km` | 0.7442 | 0.7442 | **+0.0000** | [-0.1695, +0.1875] | 1.0000 | 0.8820 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `far_pt` | 0.5816 | 0.5388 | **-0.0428** | [-0.0837, +0.0122] | 0.0798 | 0.1180 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `lead_min` | 17.0000 | 24.4791 | **+7.4791** | [+1.7715, +10.1907] | 0.0090 | 0.0180 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `area_km2` | 1076.4274 | 512.4805 | **-563.9469** | [-761.3941, -398.8843] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `km2_hr` | 274213.6375 | 621077.1656 | **+346863.5281** | [+157738.4706, +558936.8964] | 0.0016 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_rate_pt` | 0.3889 | 0.4095 | **+0.0206** | [-0.0158, +0.0539] | 0.2602 | 0.2640 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_count_pt` | 0.4823 | 0.5095 | **+0.0272** | [-0.0098, +0.0593] | 0.1084 | 0.1224 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_rate_trk` | 0.4210 | 0.4411 | **+0.0201** | [-0.0237, +0.0631] | 0.3694 | 0.3768 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `pod_pt` | 0.7317 | 0.7854 | **+0.0537** | [+0.0074, +0.1053] | 0.0366 | 0.0124 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `ef2_pod` | 0.9333 | 0.9667 | **+0.0333** | [+0.0000, +0.1364] | 0.5446 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `pod_lt50km` | 0.6977 | 0.7442 | **+0.0465** | [+0.0000, +0.1000] | 0.1530 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `far_pt` | 0.5464 | 0.5388 | **-0.0076** | [-0.0500, +0.0407] | 0.7438 | 0.7268 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `lead_min` | 22.3075 | 24.4791 | **+2.1716** | [-0.0529, +4.3708] | 0.0688 | 0.0564 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `area_km2` | 519.0322 | 512.4805 | **-6.5517** | [-14.0831, -1.0585] | 0.0512 | 0.0188 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `km2_hr` | 532777.5325 | 621077.1656 | **+88299.6331** | [+49294.6178, +129243.2392] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_rate_pt` | 0.3831 | 0.3044 | **-0.0787** | [-0.1538, -0.0055] | 0.0368 | 0.0340 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_count_pt` | 0.4190 | 0.3643 | **-0.0546** | [-0.1813, +0.0738] | 0.4084 | 0.4328 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_rate_trk` | 0.4339 | 0.3519 | **-0.0820** | [-0.1733, +0.0054] | 0.0728 | 0.0664 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `pod_pt` | 0.8195 | 0.4585 | **-0.3610** | [-0.4609, -0.2202] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `ef2_pod` | 0.9667 | 0.7667 | **-0.2000** | [-0.3794, +0.0000] | 0.0538 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `pod_lt50km` | 0.7442 | 0.4884 | **-0.2558** | [-0.4815, +0.0227] | 0.0568 | 0.0520 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `far_pt` | 0.5816 | 0.5248 | **-0.0568** | [-0.1432, +0.0236] | 0.1662 | 0.1500 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `lead_min` | 17.0000 | 18.5318 | **+1.5318** | [-2.7965, +4.7824] | 0.3232 | 0.4536 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `area_km2` | 1076.4274 | 492.2554 | **-584.1720** | [-773.4642, -445.2584] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `km2_hr` | 274213.6375 | 201135.2429 | **-73078.3947** | [-183038.7181, +15575.7706] | 0.1402 | 0.1184 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_rate_pt` | 0.4650 | 0.4095 | **-0.0554** | [-0.1171, -0.0019] | 0.0590 | 0.0440 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_count_pt` | 0.4827 | 0.5095 | **+0.0268** | [-0.0468, +0.0856] | 0.4282 | 0.4304 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_rate_trk` | 0.5004 | 0.4411 | **-0.0593** | [-0.1257, -0.0050] | 0.0544 | 0.0308 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `pod_pt` | 0.8829 | 0.7854 | **-0.0976** | [-0.1615, -0.0080] | 0.0190 | 0.0224 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `ef2_pod` | 1.0000 | 0.9667 | **-0.0333** | [-0.1364, +0.0000] | 0.5446 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `pod_lt50km` | 0.8605 | 0.7442 | **-0.1163** | [-0.2462, +0.0244] | 0.1152 | 0.0672 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `far_pt` | 0.5045 | 0.5388 | **+0.0344** | [-0.0239, +0.1060] | 0.2912 | 0.2548 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `lead_min` | 22.0000 | 24.4791 | **+2.4791** | [-3.2644, +6.6758] | 0.3844 | 0.4788 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `area_km2` | 1076.4274 | 512.4805 | **-563.9469** | [-761.3941, -398.8843] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `km2_hr` | 985339.7893 | 621077.1656 | **-364262.6237** | [-699535.1542, -70582.9872] | 0.0248 | 0.0152 |

## 3. Combined Out-of-Sample (Tier 2 + Tier 3)
- Coverage: **58 UTC days**, **204 radar windows**, **543,131 storm objects**, **306 covered tornadoes** (**34 EF2+**)

| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 483 | 0.778 | 0.971 | 0.739 | 0.603 | **0.3570** | 0.3987 | 0.3907 | 17.0 | 992 | 353,962 |
| `NWS_Union_Audited` | 483 | 0.837 | 1.000 | 0.831 | 0.530 | **0.4305** | 0.4555 | 0.4539 | 21.0 | 992 | 1,298,180 |
| `7D_Fus_EWMA_Uncon` | 321 | 0.709 | 0.971 | 0.692 | 0.601 | **0.3427** | 0.4349 | 0.3613 | 21.7 | 500 | 786,060 |
| `7D_Fus_EWMA_MatchB` | 126 | 0.389 | 0.706 | 0.339 | 0.548 | **0.2644** | 0.3173 | 0.2966 | 18.2 | 482 | 229,408 |
| `7B_Tab_C0_Uncon` | 285 | 0.631 | 0.853 | 0.600 | 0.600 | **0.3241** | 0.4046 | 0.3437 | 20.2 | 508 | 656,778 |

### Combined OOS Paired Day-Block Bootstrap (B=5000, all 10 metrics)
| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) | p (perc) |
|---|---|---:|---:|---:|---|---:|---:|
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_rate_pt` | 0.3570 | 0.3427 | **-0.0143** | [-0.0868, +0.0359] | 0.6400 | 0.6052 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_count_pt` | 0.3987 | 0.4349 | **+0.0362** | [-0.0513, +0.0963] | 0.3154 | 0.3868 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `csi_rate_trk` | 0.3907 | 0.3613 | **-0.0294** | [-0.1086, +0.0268] | 0.3832 | 0.3264 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `pod_pt` | 0.7778 | 0.7092 | **-0.0686** | [-0.1519, +0.0071] | 0.0902 | 0.0688 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `ef2_pod` | 0.9706 | 0.9706 | **+0.0000** | [-0.1035, +0.0851] | 1.0000 | 0.6780 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `pod_lt50km` | 0.7385 | 0.6923 | **-0.0462** | [-0.1864, +0.0984] | 0.5522 | 0.4404 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `far_pt` | 0.6025 | 0.6012 | **-0.0012** | [-0.0589, +0.0878] | 0.9754 | 0.9908 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `lead_min` | 17.0000 | 21.7161 | **+4.7161** | [-0.4618, +9.4126] | 0.0558 | 0.0652 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `area_km2` | 991.5308 | 500.2370 | **-491.2938** | [-654.7323, -372.2489] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Initial` | `km2_hr` | 353961.5417 | 786060.1287 | **+432098.5869** | [+200184.1427, +714585.3943] | 0.0022 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_rate_pt` | 0.3241 | 0.3427 | **+0.0186** | [-0.0115, +0.0472] | 0.1986 | 0.1976 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_count_pt` | 0.4046 | 0.4349 | **+0.0303** | [+0.0006, +0.0573] | 0.0368 | 0.0448 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `csi_rate_trk` | 0.3437 | 0.3613 | **+0.0176** | [-0.0156, +0.0494] | 0.2696 | 0.2720 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `pod_pt` | 0.6307 | 0.7092 | **+0.0784** | [+0.0373, +0.1275] | 0.0018 | 0.0004 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `ef2_pod` | 0.8529 | 0.9706 | **+0.1176** | [+0.0000, +0.3333] | 0.1466 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `pod_lt50km` | 0.6000 | 0.6923 | **+0.0923** | [+0.0260, +0.1622] | 0.0128 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `far_pt` | 0.6000 | 0.6012 | **+0.0012** | [-0.0345, +0.0415] | 0.9484 | 0.9700 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `lead_min` | 20.2087 | 21.7161 | **+1.5074** | [-0.5435, +4.6626] | 0.2778 | 0.1212 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `area_km2` | 508.4814 | 500.2370 | **-8.2444** | [-14.5602, -2.3949] | 0.0124 | 0.0088 |
| `7D_Fus_EWMA_Uncon_vs_7B_Tab_C0_Uncon` | `km2_hr` | 656777.5085 | 786060.1287 | **+129282.6201** | [+75785.4100, +191494.2934] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_rate_pt` | 0.3570 | 0.2644 | **-0.0926** | [-0.1775, -0.0224] | 0.0198 | 0.0056 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_count_pt` | 0.3987 | 0.3173 | **-0.0813** | [-0.1975, +0.0213] | 0.1466 | 0.1224 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `csi_rate_trk` | 0.3907 | 0.2966 | **-0.0942** | [-0.1890, -0.0160] | 0.0328 | 0.0124 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `pod_pt` | 0.7778 | 0.3889 | **-0.3889** | [-0.4893, -0.2727] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `ef2_pod` | 0.9706 | 0.7059 | **-0.2647** | [-0.4667, -0.0816] | 0.0172 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `pod_lt50km` | 0.7385 | 0.3385 | **-0.4000** | [-0.5926, -0.1905] | 0.0012 | 0.0012 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `far_pt` | 0.6025 | 0.5476 | **-0.0549** | [-0.1431, +0.0488] | 0.2416 | 0.2644 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `lead_min` | 17.0000 | 18.2312 | **+1.2312** | [-2.7444, +4.9014] | 0.4044 | 0.4400 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `area_km2` | 991.5308 | 481.7880 | **-509.7428** | [-660.7550, -405.0061] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_MatchB_vs_NWS_Initial` | `km2_hr` | 353961.5417 | 229407.7722 | **-124553.7695** | [-256249.5872, -16330.3255] | 0.0426 | 0.0224 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_rate_pt` | 0.4305 | 0.3427 | **-0.0878** | [-0.1731, -0.0225] | 0.0244 | 0.0080 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_count_pt` | 0.4555 | 0.4349 | **-0.0206** | [-0.1186, +0.0505] | 0.6182 | 0.5784 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `csi_rate_trk` | 0.4539 | 0.3613 | **-0.0926** | [-0.1799, -0.0255] | 0.0210 | 0.0064 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `pod_pt` | 0.8366 | 0.7092 | **-0.1275** | [-0.2079, -0.0520] | 0.0036 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `ef2_pod` | 1.0000 | 0.9706 | **-0.0294** | [-0.1176, +0.0000] | 0.5452 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `pod_lt50km` | 0.8308 | 0.6923 | **-0.1385** | [-0.2632, -0.0260] | 0.0298 | 0.0108 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `far_pt` | 0.5300 | 0.6012 | **+0.0712** | [-0.0046, +0.1726] | 0.1116 | 0.0632 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `lead_min` | 21.0000 | 21.7161 | **+0.7161** | [-4.6768, +6.9153] | 0.8328 | 0.6696 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `area_km2` | 991.5308 | 500.2370 | **-491.2938** | [-654.7323, -372.2489] | 0.0000 | 0.0000 |
| `7D_Fus_EWMA_Uncon_vs_NWS_Union` | `km2_hr` | 1298180.4948 | 786060.1287 | **-512120.3661** | [-971852.6614, -118372.9364] | 0.0222 | 0.0068 |

## 4. Tier 3 Sub-Breakdowns (2025 Finalized vs 2026 Preliminary Filtered)
### tier3_2025_official (13 days, 10 tor, 0 EF2+)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 13 | 0.500 | N/A | 0.500 | 0.615 | **0.2778** | 0.2778 | 0.2778 | 6.0 | 486 | 5,688 |
| `NWS_Union_Audited` | 13 | 0.500 | N/A | 0.500 | 0.538 | **0.3158** | 0.2941 | 0.3158 | 6.0 | 486 | 29,944 |
| `7D_Fus_EWMA_Uncon` | 17 | 0.300 | N/A | 0.500 | 0.824 | **0.1250** | 0.1250 | 0.1250 | 3.7 | 426 | 16,920 |
| `7D_Fus_EWMA_MatchB` | 3 | 0.100 | N/A | 0.000 | 0.667 | **0.0833** | 0.0833 | 0.0833 | 0.0 | 465 | 2,441 |
| `7B_Tab_C0_Uncon` | 11 | 0.200 | N/A | 0.500 | 0.818 | **0.1053** | 0.1053 | 0.1053 | 3.7 | 435 | 12,115 |

### tier3_2026_prelim_filtered (30 days, 91 tor, 4 EF2+)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 133 | 0.714 | 1.000 | 0.750 | 0.654 | **0.3038** | 0.3652 | 0.3038 | 16.0 | 841 | 74,060 |
| `NWS_Union_Audited` | 133 | 0.769 | 1.000 | 0.800 | 0.594 | **0.3619** | 0.4118 | 0.3619 | 17.0 | 841 | 282,896 |
| `7D_Fus_EWMA_Uncon` | 98 | 0.582 | 1.000 | 0.600 | 0.694 | **0.2510** | 0.3333 | 0.2510 | 15.6 | 452 | 148,063 |
| `7D_Fus_EWMA_MatchB` | 22 | 0.264 | 0.250 | 0.050 | 0.636 | **0.1805** | 0.2286 | 0.1805 | 16.5 | 413 | 25,831 |
| `7B_Tab_C0_Uncon` | 80 | 0.451 | 0.250 | 0.400 | 0.700 | **0.2196** | 0.2789 | 0.2196 | 14.4 | 453 | 111,885 |

## 5. Out-of-Sample NLCD 2021 Urban / Impervious Bias Audit
```json
{
  "tier3": {
    "torcast_p_fus_vs_nlcd_spearman": {
      "rho": 0.0177,
      "p": 0.0,
      "n_pts": 313877
    },
    "torcast_fire_vs_nlcd_spearman": {
      "rho": 0.0039,
      "p": 0.0276
    },
    "y_any30_vs_nlcd_spearman": {
      "rho": -0.0019,
      "p": 0.2895
    },
    "NWS_Init_pod_vs_nlcd": {
      "rho": 0.0362,
      "p": 0.7196,
      "mean_imp_hit": 3.27,
      "mean_imp_miss": 0.68
    },
    "TorCast_Fus_Uncon_pod_vs_nlcd": {
      "rho": -0.0387,
      "p": 0.7011,
      "mean_imp_hit": 1.79,
      "mean_imp_miss": 3.33
    },
    "NWS_Init_verify_vs_nlcd": {
      "rho": -0.0477,
      "p": 0.5677
    }
  },
  "tier2": {
    "torcast_p_fus_vs_nlcd_spearman": {
      "rho": -0.042,
      "p": 0.0,
      "n_pts": 229254
    },
    "torcast_fire_vs_nlcd_spearman": {
      "rho": -0.0202,
      "p": 0.0
    },
    "y_any30_vs_nlcd_spearman": {
      "rho": -0.0143,
      "p": 0.0
    },
    "NWS_Init_pod_vs_nlcd": {
      "rho": 0.0756,
      "p": 0.2814,
      "mean_imp_hit": 2.64,
      "mean_imp_miss": 2.89
    },
    "TorCast_Fus_Uncon_pod_vs_nlcd": {
      "rho": 0.0695,
      "p": 0.3224,
      "mean_imp_hit": 2.89,
      "mean_imp_miss": 1.93
    },
    "NWS_Init_verify_vs_nlcd": {
      "rho": 0.1086,
      "p": 0.0463
    }
  },
  "combined": {
    "torcast_p_fus_vs_nlcd_spearman": {
      "rho": -0.0029,
      "p": 0.033,
      "n_pts": 543131
    },
    "torcast_fire_vs_nlcd_spearman": {
      "rho": -0.007,
      "p": 0.0
    },
    "y_any30_vs_nlcd_spearman": {
      "rho": -0.0066,
      "p": 0.0
    },
    "NWS_Init_pod_vs_nlcd": {
      "rho": 0.0731,
      "p": 0.2023,
      "mean_imp_hit": 2.82,
      "mean_imp_miss": 1.88
    },
    "TorCast_Fus_Uncon_pod_vs_nlcd": {
      "rho": 0.0517,
      "p": 0.3676,
      "mean_imp_hit": 2.6,
      "mean_imp_miss": 2.64
    },
    "NWS_Init_verify_vs_nlcd": {
      "rho": 0.0652,
      "p": 0.1523
    }
  }
}
```

## 6. Transparent Tier-3 Availability Audit (36 Preregistered Days)
- Audited at: `2026-12-26T06:44:09Z` | HRRR 18Z OK: **36/36** | All 8 NEXRAD radars OK: **35/36** (partial: 2026-05-06 had 7/8 radars)
- Ground truth breakdown: 9 finalized 2025 days (`spc_official`), 27 preliminary 2026 days (`spc_daily`)

| Date (UTC) | SPC Cat | Rule | Synoptic Event | Radars OK | HRRR 18Z | Tor Source / Info |
|---|---|---|---|---:|---|---|
| 2025-06-06 | SLGT | SLGT_stratified_1of6 | T3_EVT_2025-06-06_07 | 8/8 | OK | spc_official (1) |
| 2025-06-07 | ENH | ENH_or_TOR5pct | T3_EVT_2025-06-06_07 | 8/8 | OK | spc_official (5) |
| 2025-06-18 | ENH | ENH_or_TOR5pct | T3_EVT_2025-06-18 | 8/8 | OK | spc_official (2) |
| 2025-09-23 | SLGT | SLGT_stratified_1of6 | T3_EVT_2025-09-23 | 8/8 | OK | spc_official (0) |
| 2025-10-18 | SLGT | ENH_or_TOR5pct | T3_EVT_2025-10-18 | 8/8 | OK | spc_official (2) |
| 2025-10-25 | SLGT | ENH_or_TOR5pct | T3_EVT_2025-10-25_26 | 8/8 | OK | spc_official (0) |
| 2025-10-26 | SLGT | ENH_or_TOR5pct | T3_EVT_2025-10-25_26 | 8/8 | OK | spc_official (6) |
| 2025-11-24 | SLGT | ENH_or_TOR5pct | T3_EVT_2025-11-24_25 | 8/8 | OK | spc_official (0) |
| 2025-11-25 | SLGT | ENH_or_TOR5pct | T3_EVT_2025-11-24_25 | 8/8 | OK | spc_official (3) |
| 2026-01-09 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-01-09_10 | 8/8 | OK | spc_daily(us=15) |
| 2026-01-10 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-01-09_10 | 8/8 | OK | spc_daily(us=2) |
| 2026-01-25 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-01-25 | 8/8 | OK | spc_daily(us=5) |
| 2026-02-14 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-02-14_15 | 8/8 | OK | spc_daily(us=44) |
| 2026-02-15 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-02-14_15 | 8/8 | OK | spc_daily(us=1) |
| 2026-03-10 | SLGT | SLGT_stratified_1of6 | T3_EVT_2026-03-10_11 | 8/8 | OK | spc_daily(us=44) |
| 2026-03-11 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-03-10_11 | 8/8 | OK | spc_daily(us=71) |
| 2026-03-15 | ENH | ENH_or_TOR5pct | T3_EVT_2026-03-15_16 | 8/8 | OK | spc_daily(us=68) |
| 2026-03-16 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-03-15_16 | 8/8 | OK | spc_daily(us=5) |
| 2026-04-02 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-04-02 | 8/8 | OK | spc_daily(us=15) |
| 2026-04-24 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-04-24 | 8/8 | OK | spc_daily(us=11) |
| 2026-04-27 | MDT | ENH_or_TOR5pct | T3_EVT_2026-04-27_28 | 8/8 | OK | spc_daily(us=28) |
| 2026-04-28 | ENH | ENH_or_TOR5pct | T3_EVT_2026-04-27_28 | 8/8 | OK | spc_daily(us=15) |
| 2026-05-05 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-05-05_07 | 8/8 | OK | spc_daily(us=0) |
| 2026-05-06 | ENH | ENH_or_TOR5pct | T3_EVT_2026-05-05_07 | 7/8 | OK | spc_daily(us=28) |
| 2026-05-07 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-05-05_07 | 8/8 | OK | spc_daily(us=3) |
| 2026-06-01 | SLGT | SLGT_stratified_1of6 | T3_EVT_2026-06-01 | 8/8 | OK | spc_daily(us=1) |
| 2026-06-18 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-06-18 | 8/8 | OK | spc_daily(us=37) |
| 2026-06-22 | SLGT | SLGT_stratified_1of6 | T3_EVT_2026-06-22 | 8/8 | OK | spc_daily(us=20) |
| 2026-07-11 | SLGT | SLGT_stratified_1of6 | T3_EVT_2026-07-11 | 8/8 | OK | spc_daily(us=1) |
| 2026-08-12 | SLGT | SLGT_stratified_1of6 | T3_EVT_2026-08-12 | 8/8 | OK | spc_daily(us=8) |
| 2026-10-09 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-10-09 | 8/8 | OK | spc_daily(us=1) |
| 2026-12-03 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-12-03 | 8/8 | OK | spc_daily(us=3) |
| 2026-12-05 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-12-05_06 | 8/8 | OK | spc_daily(us=29) |
| 2026-12-06 | ENH | ENH_or_TOR5pct | T3_EVT_2026-12-05_06 | 8/8 | OK | spc_daily(us=49) |
| 2026-12-22 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-12-22_23 | 8/8 | OK | spc_daily(us=14) |
| 2026-12-23 | SLGT | ENH_or_TOR5pct | T3_EVT_2026-12-22_23 | 8/8 | OK | spc_daily(us=0) |

## 7. Headline Summary (Tier 3 PRIMARY: `7D_Fus_EWMA_Uncon` vs `NWS_Initial_Audited`)
- CSI_r: **0.2332** vs **0.3025** (diff `-0.0693`, 95% CI `[-0.237, 0.0275]`, p_cent=`0.3742`, p_perc=`0.2044`)
- CSI_c: **0.3060** vs **0.3571** (diff `-0.0511`, 95% CI `[-0.253, 0.0703]`, p_cent=`0.5748`, p_perc=`0.4476`)
- TrkCSI: **0.2332** vs **0.3025** (diff `-0.0693`, 95% CI `[-0.237, 0.0275]`, p_cent=`0.3742`, p_perc=`0.2044`)
- POD: **0.5545** vs **0.6931** (diff `-0.1386`, 95% CI `[-0.3404, 0.0102]`, p_cent=`0.1138`, p_perc=`0.0596`)
- EF2+ POD: **1.0000** vs **1.0000** (diff `+0.0000`, 95% CI `[0.0, 0.0]`, p_cent=`1.0`, p_perc=`0.0`)
- <50km POD: **0.5909** vs **0.7273** (diff `-0.1364`, 95% CI `[-0.4118, 0.1111]`, p_cent=`0.2989`, p_perc=`0.1348`)
- FAR_p: **0.7130** vs **0.6507** (diff `+0.0624`, 95% CI `[-0.0573, 0.2969]`, p_cent=`0.5422`, p_perc=`0.3584`)
- Lead (min): **15.2275** vs **15.0000** (diff `+0.2275`, 95% CI `[-7.9318, 4.2572]`, p_cent=`0.9472`, p_perc=`0.5593`)
- Area (km2): **450.0109** vs **794.1331** (diff `-344.1222`, 95% CI `[-555.4428, -221.3501]`, p_cent=`0.0004`, p_perc=`0.0`)
- km2-hr: **164982.9630** vs **79747.9042** (diff `+85235.0588`, 95% CI `[17494.8727, 173722.0169]`, p_cent=`0.0306`, p_perc=`0.0036`)

## 8. Unvarnished Scientific Verdict
**Did frozen TorCast v2 Phase 7D cleanly beat Official NWS Initial Polygons out of sample? NO.**
- On the **primary preregistered confirmatory test (Sealed Tier 3, 2025–2026, 43 UTC days / 159 windows / 101 tornadoes)**, frozen `7D_Fus_EWMA_Uncon` underperformed `NWS_Initial_Audited` on CSI_r, CSI_c, TrkCSI, POD, <50 km POD, and FAR_p, while tying EF2+ POD (4/4 = 1.000) and Lead (15.2 vs 15.0 min) inside 43% smaller initial cones (450 vs 794 km2) with ~2.1x higher integrated km2-hr footprint.
- On the **outbreak-dense Tier 2 reference (2024–2025, 15 days / 205 tornadoes / 30 EF2+)**, frozen `7D_Fus_EWMA_Uncon` outperformed `NWS_Initial_Audited` on CSI_c, Lead (+7.5 min), and initial cone area (-52%), and edged ahead on CSI_r and FAR_p.
- **Spatial CNN fusion consistently beat Tabular-only (`7B_Tab_C0_Uncon`) in EVERY cohort** (Tier 1, Tier 2, Sealed Tier 3, and Combined OOS), notably capturing 4/4 EF2+ tornadoes in Tier 3 vs 1/4 for Tabular-only.
- **Key scientific diagnosis:** Threshold/probability calibration learned on high-base-rate outbreak days (Tier 1 & Tier 2) over-triggered in the low-base-rate, marginal SLGT/ENH outcome-blind Tier-3 regime (`y_any30 = 0.54%`, 2.3 tor/day vs 13.7 tor/day in Tier 2), driving FAR_p to 0.713 and lowering recall under frozen thresholds. Next engineering work should focus on prior/base-rate-aware calibration (e.g., environmental/SPC-regime prior conditioning) and false-alarm suppression on weak marginal convection.
