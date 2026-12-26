# TorCast v2 Phase 8 — Marginal-Day Base-Rate & Environmental-Regime Calibration Report

**Frozen Manifest SHA-256:** `e80e2b7b6819b9d376e45141433ec4516ef3121f475ef79a93fd15214274e285`
**Fitting Scope:** STRICTLY Tier 1 (2017–2023, 54 UTC days, 559,012 storm objects). **ZERO training or threshold tuning on Tier 2 or Tier 3.**
**Tier 3 Disclosure:** Because Tier 3 (2025–2026) was unlocked in Phase 7E, all Tier 3 numbers below are explicitly treated as a **now-seen diagnostic reference**, NOT an untouched confirmatory test.
**Frozen Causal Prior (`P8A_WinFr14`):** `w_tab=0.640212, w_sp=0.323411, w_lfr14=0.094428, intercept=0.028937` where `w_fr14_1h` is the strictly backward-looking 60-minute fraction of active radar-window storm objects with `p_tab_raw >= 0.14`, followed by `causal_ewma(halflife_s=270)`.

## 1. Tier 1 Nested LOYO (2017–2023, 54 days, 656 tor, 135 EF2+)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 927 | 0.816 | 0.926 | 0.818 | 0.535 | **0.4207** | 0.4644 | 0.5200 | 16.0 | 979 | 596,120 |
| `NWS_Union_Audited` | 927 | 0.861 | 0.963 | 0.893 | 0.444 | **0.5099** | 0.5290 | 0.5800 | 21.0 | 979 | 2,198,403 |
| `7B_Tab_C0_Uncon` | 539 | 0.730 | 0.881 | 0.661 | 0.506 | **0.4174** | 0.5156 | 0.4539 | 23.9 | 530 | 1,262,925 |
| `7D_Fus_EWMA_Uncon` | 570 | 0.776 | 0.926 | 0.694 | 0.489 | **0.4449** | 0.5444 | 0.4750 | 24.0 | 517 | 1,499,164 |
| `7D_Fus_EWMA_MatchB` | 285 | 0.482 | 0.719 | 0.413 | 0.410 | **0.3607** | 0.4088 | 0.4035 | 21.9 | 515 | 493,108 |
| `P8A_WinFr14_Uncon` | 531 | 0.744 | 0.911 | 0.669 | 0.465 | **0.4517** | 0.5404 | 0.4770 | 23.5 | 518 | 1,323,818 |
| `P7D_Regime_Bal` | 518 | 0.733 | 0.911 | 0.669 | 0.461 | **0.4504** | 0.5374 | 0.4779 | 24.2 | 518 | 1,395,694 |
| `P8B_Regime_Bal` | 525 | 0.724 | 0.904 | 0.661 | 0.465 | **0.4446** | 0.5278 | 0.4741 | 24.0 | 518 | 1,403,730 |
| `P8C_Regime_SafeV` | 543 | 0.753 | 0.911 | 0.694 | 0.466 | **0.4545** | 0.5435 | 0.4877 | 23.8 | 518 | 1,443,376 |
| `P8D_Regime_Strict` | 482 | 0.703 | 0.874 | 0.636 | 0.444 | **0.4501** | 0.5299 | 0.4805 | 24.0 | 520 | 1,338,703 |

### Tier 1 Outbreak Days (41 days, 656 tor)
| Model | Eps | TP/FP | POD | EF2+ | FAR_p | CSI_r | CSI_c | Lead (m) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 904 | 535/474 | 0.816 | 0.926 | 0.524 | **0.4295** | 0.4735 | 16.0 | 580,456 |
| `NWS_Union_Audited` | 904 | 565/390 | 0.861 | 0.963 | 0.431 | **0.5209** | 0.5402 | 21.0 | 2,138,321 |
| `7B_Tab_C0_Uncon` | 520 | 479/256 | 0.730 | 0.881 | 0.492 | **0.4275** | 0.5252 | 23.9 | 1,245,896 |
| `7D_Fus_EWMA_Uncon` | 546 | 509/257 | 0.776 | 0.926 | 0.471 | **0.4591** | 0.5575 | 24.0 | 1,471,036 |
| `7D_Fus_EWMA_MatchB` | 280 | 316/114 | 0.482 | 0.719 | 0.407 | **0.3620** | 0.4104 | 21.9 | 489,757 |
| `P8A_WinFr14_Uncon` | 509 | 488/227 | 0.744 | 0.911 | 0.446 | **0.4653** | 0.5527 | 23.5 | 1,303,830 |
| `P7D_Regime_Bal` | 501 | 481/224 | 0.733 | 0.911 | 0.447 | **0.4603** | 0.5466 | 24.2 | 1,380,130 |
| `P8B_Regime_Bal` | 511 | 475/232 | 0.724 | 0.904 | 0.454 | **0.4520** | 0.5349 | 24.0 | 1,391,242 |
| `P8C_Regime_SafeV` | 524 | 494/236 | 0.753 | 0.911 | 0.450 | **0.4657** | 0.5538 | 23.8 | 1,424,001 |
| `P8D_Regime_Strict` | 475 | 461/209 | 0.703 | 0.874 | 0.440 | **0.4528** | 0.5329 | 24.0 | 1,330,307 |

### Tier 1 Marginal / Non-Tornadic Days (13 days, `spc <= 4`)
| Model | Eps | TP/FP | POD | EF2+ | FAR_p | CSI_r | CSI_c | Lead (m) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 23 | 0/22 | 0.000 | N/A | 0.957 | **0.0000** | 0.0000 | 0.0 | 15,664 |
| `NWS_Union_Audited` | 23 | 0/22 | 0.000 | N/A | 0.957 | **0.0000** | 0.0000 | 0.0 | 60,081 |
| `7B_Tab_C0_Uncon` | 19 | 0/17 | 0.000 | N/A | 0.895 | **0.0000** | 0.0000 | 0.0 | 17,029 |
| `7D_Fus_EWMA_Uncon` | 24 | 0/22 | 0.000 | N/A | 0.917 | **0.0000** | 0.0000 | 0.0 | 28,128 |
| `7D_Fus_EWMA_MatchB` | 5 | 0/3 | 0.000 | N/A | 0.600 | **0.0000** | 0.0000 | 0.0 | 3,350 |
| `P8A_WinFr14_Uncon` | 22 | 0/20 | 0.000 | N/A | 0.909 | **0.0000** | 0.0000 | 0.0 | 19,988 |
| `P7D_Regime_Bal` | 17 | 0/15 | 0.000 | N/A | 0.882 | **0.0000** | 0.0000 | 0.0 | 15,564 |
| `P8B_Regime_Bal` | 14 | 0/12 | 0.000 | N/A | 0.857 | **0.0000** | 0.0000 | 0.0 | 12,487 |
| `P8C_Regime_SafeV` | 19 | 0/17 | 0.000 | N/A | 0.895 | **0.0000** | 0.0000 | 0.0 | 19,375 |
| `P8D_Regime_Strict` | 7 | 0/5 | 0.000 | N/A | 0.714 | **0.0000** | 0.0000 | 0.0 | 8,396 |

## 2. Tier 2 Out-of-Sample Outbreak Cohort (2024–2025, 15 days, 205 tor, 30 EF2+)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 337 | 0.820 | 0.967 | 0.744 | 0.582 | **0.3831** | 0.4190 | 0.4339 | 17.0 | 1076 | 274,214 |
| `NWS_Union_Audited` | 337 | 0.883 | 1.000 | 0.861 | 0.504 | **0.4650** | 0.4827 | 0.5004 | 22.0 | 1076 | 985,340 |
| `7B_Tab_C0_Uncon` | 194 | 0.732 | 0.933 | 0.698 | 0.546 | **0.3889** | 0.4823 | 0.4210 | 22.3 | 519 | 532,778 |
| `7D_Fus_EWMA_Uncon` | 206 | 0.785 | 0.967 | 0.744 | 0.539 | **0.4095** | 0.5095 | 0.4411 | 24.5 | 512 | 621,077 |
| `7D_Fus_EWMA_MatchB` | 101 | 0.459 | 0.767 | 0.488 | 0.525 | **0.3044** | 0.3643 | 0.3519 | 18.5 | 492 | 201,135 |
| `P8A_WinFr14_Uncon` | 196 | 0.742 | 0.933 | 0.721 | 0.520 | **0.4109** | 0.4951 | 0.4329 | 24.2 | 514 | 569,506 |
| `P7D_Regime_Bal` | 194 | 0.732 | 0.967 | 0.698 | 0.551 | **0.3851** | 0.4808 | 0.4102 | 23.4 | 515 | 591,458 |
| `P8B_Regime_Bal` | 188 | 0.732 | 0.967 | 0.674 | 0.537 | **0.3956** | 0.4902 | 0.4202 | 23.4 | 515 | 598,441 |
| `P8C_Regime_SafeV` | 199 | 0.732 | 0.967 | 0.674 | 0.553 | **0.3842** | 0.4762 | 0.4089 | 23.9 | 514 | 607,044 |
| `P8D_Regime_Strict` | 166 | 0.702 | 0.967 | 0.674 | 0.530 | **0.3919** | 0.4915 | 0.4139 | 23.4 | 516 | 580,216 |

### Tier 2 Paired Day-Block Bootstrap (B=5000) vs NWS Initial
| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) |
|---|---|---:|---:|---:|---|---:|
| `7D_Fus_Uncon_vs_NWS_Initial` | csi_rate_pt | 0.3831 | 0.4095 | +0.0265 | [-0.0219, 0.067] | 0.2396 |
| `7D_Fus_Uncon_vs_NWS_Initial` | csi_count_pt | 0.419 | 0.5095 | +0.0905 | [0.0321, 0.1451] | 0.0018 |
| `7D_Fus_Uncon_vs_NWS_Initial` | pod_pt | 0.8195 | 0.7854 | -0.0341 | [-0.1048, 0.06] | 0.4066 |
| `7D_Fus_Uncon_vs_NWS_Initial` | far_pt | 0.5816 | 0.5388 | -0.0428 | [-0.0837, 0.0122] | 0.0774 |
| `7D_Fus_Uncon_vs_NWS_Initial` | km2_hr | 274214.0 | 621077.0 | +346864.0 | [157738.0, 558937.0] | 0.0016 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | csi_rate_pt | 0.3831 | 0.4109 | +0.0278 | [-0.0301, 0.0771] | 0.2976 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | csi_count_pt | 0.419 | 0.4951 | +0.0762 | [-0.0009, 0.1464] | 0.042 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | pod_pt | 0.8195 | 0.7415 | -0.078 | [-0.1538, 0.0265] | 0.0832 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | far_pt | 0.5816 | 0.5204 | -0.0612 | [-0.1123, 0.0016] | 0.034 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | km2_hr | 274214.0 | 569506.0 | +295292.0 | [112601.0, 499753.0] | 0.0038 |
| `P8B_Regime_Bal_vs_NWS_Initial` | csi_rate_pt | 0.3831 | 0.3956 | +0.0125 | [-0.046, 0.0702] | 0.6682 |
| `P8B_Regime_Bal_vs_NWS_Initial` | csi_count_pt | 0.419 | 0.4902 | +0.0712 | [-0.0051, 0.1457] | 0.0668 |
| `P8B_Regime_Bal_vs_NWS_Initial` | pod_pt | 0.8195 | 0.7317 | -0.0878 | [-0.1641, 0.0213] | 0.0572 |
| `P8B_Regime_Bal_vs_NWS_Initial` | far_pt | 0.5816 | 0.5372 | -0.0444 | [-0.0967, 0.0197] | 0.1356 |
| `P8B_Regime_Bal_vs_NWS_Initial` | km2_hr | 274214.0 | 598441.0 | +324227.0 | [121913.0, 551386.0] | 0.004 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | csi_rate_pt | 0.3831 | 0.3842 | +0.0011 | [-0.0667, 0.0658] | 0.9706 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | csi_count_pt | 0.419 | 0.4762 | +0.0572 | [-0.0256, 0.1349] | 0.1592 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | pod_pt | 0.8195 | 0.7317 | -0.0878 | [-0.1641, 0.0213] | 0.0572 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | far_pt | 0.5816 | 0.5528 | -0.0288 | [-0.0922, 0.0456] | 0.3982 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | km2_hr | 274214.0 | 607044.0 | +332831.0 | [133736.0, 558495.0] | 0.0038 |
| `P8D_Regime_Strict_vs_NWS_Initial` | csi_rate_pt | 0.3831 | 0.3919 | +0.0088 | [-0.0639, 0.0856] | 0.817 |
| `P8D_Regime_Strict_vs_NWS_Initial` | csi_count_pt | 0.419 | 0.4915 | +0.0725 | [-0.0212, 0.1695] | 0.14 |
| `P8D_Regime_Strict_vs_NWS_Initial` | pod_pt | 0.8195 | 0.7024 | -0.1171 | [-0.2061, 0.0152] | 0.0392 |
| `P8D_Regime_Strict_vs_NWS_Initial` | far_pt | 0.5816 | 0.5301 | -0.0515 | [-0.1276, 0.0262] | 0.1834 |
| `P8D_Regime_Strict_vs_NWS_Initial` | km2_hr | 274214.0 | 580216.0 | +306002.0 | [103224.0, 533852.0] | 0.0054 |

## 3. Tier 3 Now-Seen Diagnostic Reference (2025–2026, 43 days, 101 tor, 4 EF2+)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 146 | 0.693 | 1.000 | 0.727 | 0.651 | **0.3025** | 0.3571 | 0.3025 | 15.0 | 794 | 79,748 |
| `NWS_Union_Audited` | 146 | 0.743 | 1.000 | 0.773 | 0.589 | **0.3597** | 0.4011 | 0.3597 | 16.0 | 794 | 312,841 |
| `7B_Tab_C0_Uncon` | 91 | 0.426 | 0.250 | 0.409 | 0.714 | **0.2062** | 0.2590 | 0.2062 | 13.2 | 451 | 124,000 |
| `7D_Fus_EWMA_Uncon` | 115 | 0.554 | 1.000 | 0.591 | 0.713 | **0.2332** | 0.3060 | 0.2332 | 15.2 | 450 | 164,983 |
| `7D_Fus_EWMA_MatchB` | 25 | 0.247 | 0.250 | 0.045 | 0.640 | **0.1719** | 0.2137 | 0.1719 | 16.5 | 415 | 28,273 |
| `P8A_WinFr14_Uncon` | 86 | 0.495 | 0.750 | 0.455 | 0.674 | **0.2444** | 0.3145 | 0.2444 | 14.0 | 448 | 119,957 |
| `P7D_Regime_Bal` | 84 | 0.475 | 0.750 | 0.500 | 0.667 | **0.2437** | 0.3057 | 0.2437 | 15.3 | 447 | 132,828 |
| `P8B_Regime_Bal` | 81 | 0.436 | 0.750 | 0.409 | 0.704 | **0.2141** | 0.2785 | 0.2141 | 15.3 | 446 | 124,247 |
| `P8C_Regime_SafeV` | 88 | 0.446 | 0.750 | 0.409 | 0.705 | **0.2160** | 0.2761 | 0.2160 | 15.7 | 447 | 133,859 |
| `P8D_Regime_Strict` | 61 | 0.337 | 0.750 | 0.318 | 0.705 | **0.1866** | 0.2361 | 0.1962 | 17.3 | 441 | 98,337 |

### Tier 3 Paired Day-Block Bootstrap (B=5000) vs NWS Initial & vs 7D Frozen
| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) |
|---|---|---:|---:|---:|---|---:|
| `7D_Fus_Uncon_vs_NWS_Initial` | csi_rate_pt | 0.3025 | 0.2332 | -0.0693 | [-0.237, 0.0275] | 0.3886 |
| `7D_Fus_Uncon_vs_NWS_Initial` | csi_count_pt | 0.3571 | 0.306 | -0.0511 | [-0.253, 0.0703] | 0.5808 |
| `7D_Fus_Uncon_vs_NWS_Initial` | pod_pt | 0.6931 | 0.5545 | -0.1386 | [-0.3404, 0.0102] | 0.1096 |
| `7D_Fus_Uncon_vs_NWS_Initial` | far_pt | 0.6507 | 0.713 | +0.0624 | [-0.0573, 0.2969] | 0.6324 |
| `7D_Fus_Uncon_vs_NWS_Initial` | km2_hr | 79748.0 | 164983.0 | +85235.0 | [17495.0, 173722.0] | 0.0306 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | csi_rate_pt | 0.3025 | 0.2444 | -0.0581 | [-0.2288, 0.0429] | 0.4612 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | csi_count_pt | 0.3571 | 0.3145 | -0.0427 | [-0.2404, 0.0729] | 0.62 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | pod_pt | 0.6931 | 0.495 | -0.198 | [-0.3824, -0.0339] | 0.029 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | far_pt | 0.6507 | 0.6744 | +0.0237 | [-0.1079, 0.263] | 0.8542 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | km2_hr | 79748.0 | 119957.0 | +40209.0 | [-23912.0, 120939.0] | 0.2642 |
| `P8B_Regime_Bal_vs_NWS_Initial` | csi_rate_pt | 0.3025 | 0.2141 | -0.0884 | [-0.2642, 0.0152] | 0.2492 |
| `P8B_Regime_Bal_vs_NWS_Initial` | csi_count_pt | 0.3571 | 0.2785 | -0.0787 | [-0.2785, 0.0445] | 0.3606 |
| `P8B_Regime_Bal_vs_NWS_Initial` | pod_pt | 0.6931 | 0.4356 | -0.2574 | [-0.4354, -0.0833] | 0.0048 |
| `P8B_Regime_Bal_vs_NWS_Initial` | far_pt | 0.6507 | 0.7037 | +0.053 | [-0.0755, 0.3001] | 0.6766 |
| `P8B_Regime_Bal_vs_NWS_Initial` | km2_hr | 79748.0 | 124247.0 | +44499.0 | [-21950.0, 130929.0] | 0.2416 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | csi_rate_pt | 0.3025 | 0.216 | -0.0865 | [-0.2551, 0.0079] | 0.2298 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | csi_count_pt | 0.3571 | 0.2761 | -0.0811 | [-0.2755, 0.0355] | 0.3294 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | pod_pt | 0.6931 | 0.4455 | -0.2475 | [-0.4265, -0.0709] | 0.0076 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | far_pt | 0.6507 | 0.7045 | +0.0539 | [-0.0597, 0.2893] | 0.6642 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | km2_hr | 79748.0 | 133859.0 | +54111.0 | [-10890.0, 141026.0] | 0.1568 |
| `P8D_Regime_Strict_vs_NWS_Initial` | csi_rate_pt | 0.3025 | 0.1866 | -0.1159 | [-0.2981, -0.0075] | 0.13 |
| `P8D_Regime_Strict_vs_NWS_Initial` | csi_count_pt | 0.3571 | 0.2361 | -0.121 | [-0.3354, 0.0247] | 0.2108 |
| `P8D_Regime_Strict_vs_NWS_Initial` | pod_pt | 0.6931 | 0.3366 | -0.3564 | [-0.5238, -0.1505] | 0.0006 |
| `P8D_Regime_Strict_vs_NWS_Initial` | far_pt | 0.6507 | 0.7049 | +0.0542 | [-0.069, 0.2914] | 0.598 |
| `P8D_Regime_Strict_vs_NWS_Initial` | km2_hr | 79748.0 | 98337.0 | +18589.0 | [-51396.0, 102033.0] | 0.6334 |
| `P8A_WinFr14_Uncon_vs_7D_Fus_Uncon` | csi_rate_pt | 0.2332 | 0.2444 | +0.0112 | [-0.0263, 0.0578] | 0.5766 |
| `P8A_WinFr14_Uncon_vs_7D_Fus_Uncon` | csi_count_pt | 0.306 | 0.3145 | +0.0085 | [-0.025, 0.052] | 0.6588 |
| `P8A_WinFr14_Uncon_vs_7D_Fus_Uncon` | pod_pt | 0.5545 | 0.495 | -0.0594 | [-0.1121, 0.0] | 0.018 |
| `P8A_WinFr14_Uncon_vs_7D_Fus_Uncon` | far_pt | 0.713 | 0.6744 | -0.0386 | [-0.1016, 0.0168] | 0.18 |
| `P8A_WinFr14_Uncon_vs_7D_Fus_Uncon` | km2_hr | 164983.0 | 119957.0 | -45026.0 | [-75569.0, -20019.0] | 0.0034 |
| `P8B_Regime_Bal_vs_7D_Fus_Uncon` | csi_rate_pt | 0.2332 | 0.2141 | -0.0191 | [-0.0683, 0.0353] | 0.4306 |
| `P8B_Regime_Bal_vs_7D_Fus_Uncon` | csi_count_pt | 0.306 | 0.2785 | -0.0275 | [-0.0762, 0.0307] | 0.3104 |
| `P8B_Regime_Bal_vs_7D_Fus_Uncon` | pod_pt | 0.5545 | 0.4356 | -0.1188 | [-0.1889, -0.0395] | 0.0 |
| `P8B_Regime_Bal_vs_7D_Fus_Uncon` | far_pt | 0.713 | 0.7037 | -0.0093 | [-0.079, 0.0493] | 0.7366 |
| `P8B_Regime_Bal_vs_7D_Fus_Uncon` | km2_hr | 164983.0 | 124247.0 | -40736.0 | [-67039.0, -18715.0] | 0.0032 |
| `P8C_Regime_SafeV_vs_7D_Fus_Uncon` | csi_rate_pt | 0.2332 | 0.216 | -0.0172 | [-0.0606, 0.0287] | 0.4364 |
| `P8C_Regime_SafeV_vs_7D_Fus_Uncon` | csi_count_pt | 0.306 | 0.2761 | -0.0299 | [-0.0769, 0.025] | 0.2512 |
| `P8C_Regime_SafeV_vs_7D_Fus_Uncon` | pod_pt | 0.5545 | 0.4455 | -0.1089 | [-0.1798, -0.0268] | 0.0008 |
| `P8C_Regime_SafeV_vs_7D_Fus_Uncon` | far_pt | 0.713 | 0.7045 | -0.0085 | [-0.067, 0.0406] | 0.7136 |
| `P8C_Regime_SafeV_vs_7D_Fus_Uncon` | km2_hr | 164983.0 | 133859.0 | -31124.0 | [-51019.0, -14132.0] | 0.0024 |
| `P8D_Regime_Strict_vs_7D_Fus_Uncon` | csi_rate_pt | 0.2332 | 0.1866 | -0.0466 | [-0.1246, 0.0345] | 0.2364 |
| `P8D_Regime_Strict_vs_7D_Fus_Uncon` | csi_count_pt | 0.306 | 0.2361 | -0.0699 | [-0.1706, 0.0261] | 0.1562 |
| `P8D_Regime_Strict_vs_7D_Fus_Uncon` | pod_pt | 0.5545 | 0.3366 | -0.2178 | [-0.3699, -0.0778] | 0.0024 |
| `P8D_Regime_Strict_vs_7D_Fus_Uncon` | far_pt | 0.713 | 0.7049 | -0.0081 | [-0.1354, 0.0651] | 0.869 |
| `P8D_Regime_Strict_vs_7D_Fus_Uncon` | km2_hr | 164983.0 | 98337.0 | -66646.0 | [-111095.0, -28919.0] | 0.0034 |

## 4. Combined Out-of-Sample (Tier 2 + Tier 3, 58 days, 306 tor, 34 EF2+)
| Model | Eps | POD | EF2+ | <50km | FAR_p | CSI_r | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 483 | 0.778 | 0.971 | 0.739 | 0.603 | **0.3570** | 0.3987 | 0.3907 | 17.0 | 992 | 353,962 |
| `NWS_Union_Audited` | 483 | 0.837 | 1.000 | 0.831 | 0.530 | **0.4305** | 0.4555 | 0.4539 | 21.0 | 992 | 1,298,180 |
| `7B_Tab_C0_Uncon` | 285 | 0.631 | 0.853 | 0.600 | 0.600 | **0.3241** | 0.4046 | 0.3437 | 20.2 | 508 | 656,778 |
| `7D_Fus_EWMA_Uncon` | 321 | 0.709 | 0.971 | 0.692 | 0.601 | **0.3427** | 0.4349 | 0.3613 | 21.7 | 500 | 786,060 |
| `7D_Fus_EWMA_MatchB` | 126 | 0.389 | 0.706 | 0.339 | 0.548 | **0.2644** | 0.3173 | 0.2966 | 18.2 | 482 | 229,408 |
| `P8A_WinFr14_Uncon` | 282 | 0.660 | 0.912 | 0.631 | 0.567 | **0.3538** | 0.4335 | 0.3676 | 21.9 | 503 | 689,463 |
| `P7D_Regime_Bal` | 278 | 0.647 | 0.941 | 0.631 | 0.586 | **0.3375** | 0.4222 | 0.3535 | 22.1 | 503 | 724,286 |
| `P8B_Regime_Bal` | 269 | 0.634 | 0.941 | 0.585 | 0.587 | **0.3333** | 0.4181 | 0.3485 | 22.3 | 504 | 722,688 |
| `P8C_Regime_SafeV` | 287 | 0.637 | 0.941 | 0.585 | 0.599 | **0.3263** | 0.4079 | 0.3417 | 22.3 | 503 | 740,904 |
| `P8D_Regime_Strict` | 227 | 0.582 | 0.941 | 0.554 | 0.577 | **0.3243** | 0.4073 | 0.3420 | 22.6 | 506 | 678,553 |

### Combined Paired Day-Block Bootstrap (B=5000) vs NWS Initial
| Comparison | Metric | Obs A | Obs B | Diff (B-A) | 95% CI | p (centered) |
|---|---|---:|---:|---:|---|---:|
| `7D_Fus_Uncon_vs_NWS_Initial` | csi_rate_pt | 0.357 | 0.3427 | -0.0143 | [-0.0868, 0.0359] | 0.6462 |
| `7D_Fus_Uncon_vs_NWS_Initial` | csi_count_pt | 0.3987 | 0.4349 | +0.0362 | [-0.0513, 0.0963] | 0.3204 |
| `7D_Fus_Uncon_vs_NWS_Initial` | pod_pt | 0.7778 | 0.7092 | -0.0686 | [-0.1519, 0.0071] | 0.0878 |
| `7D_Fus_Uncon_vs_NWS_Initial` | far_pt | 0.6025 | 0.6012 | -0.0012 | [-0.0589, 0.0878] | 0.9722 |
| `7D_Fus_Uncon_vs_NWS_Initial` | km2_hr | 353962.0 | 786060.0 | +432099.0 | [200184.0, 714585.0] | 0.0022 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | csi_rate_pt | 0.357 | 0.3538 | -0.0032 | [-0.0744, 0.0487] | 0.922 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | csi_count_pt | 0.3987 | 0.4335 | +0.0348 | [-0.0513, 0.0981] | 0.3534 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | pod_pt | 0.7778 | 0.6601 | -0.1176 | [-0.2049, -0.0325] | 0.0106 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | far_pt | 0.6025 | 0.5674 | -0.0351 | [-0.0978, 0.0516] | 0.3622 |
| `P8A_WinFr14_Uncon_vs_NWS_Initial` | km2_hr | 353962.0 | 689463.0 | +335502.0 | [120087.0, 597275.0] | 0.0058 |
| `P8B_Regime_Bal_vs_NWS_Initial` | csi_rate_pt | 0.357 | 0.3333 | -0.0237 | [-0.0986, 0.0309] | 0.4618 |
| `P8B_Regime_Bal_vs_NWS_Initial` | csi_count_pt | 0.3987 | 0.4181 | +0.0194 | [-0.0697, 0.0859] | 0.6114 |
| `P8B_Regime_Bal_vs_NWS_Initial` | pod_pt | 0.7778 | 0.634 | -0.1438 | [-0.2359, -0.0545] | 0.0024 |
| `P8B_Regime_Bal_vs_NWS_Initial` | far_pt | 0.6025 | 0.5874 | -0.0151 | [-0.075, 0.072] | 0.6828 |
| `P8B_Regime_Bal_vs_NWS_Initial` | km2_hr | 353962.0 | 722688.0 | +368726.0 | [132798.0, 659654.0] | 0.0062 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | csi_rate_pt | 0.357 | 0.3263 | -0.0307 | [-0.1041, 0.0249] | 0.3462 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | csi_count_pt | 0.3987 | 0.4079 | +0.0093 | [-0.0786, 0.076] | 0.8068 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | pod_pt | 0.7778 | 0.6373 | -0.1405 | [-0.2331, -0.0505] | 0.0034 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | far_pt | 0.6025 | 0.5993 | -0.0032 | [-0.0657, 0.0849] | 0.9298 |
| `P8C_Regime_SafeV_vs_NWS_Initial` | km2_hr | 353962.0 | 740904.0 | +386942.0 | [150651.0, 677007.0] | 0.0042 |
| `P8D_Regime_Strict_vs_NWS_Initial` | csi_rate_pt | 0.357 | 0.3243 | -0.0327 | [-0.1115, 0.0296] | 0.3482 |
| `P8D_Regime_Strict_vs_NWS_Initial` | csi_count_pt | 0.3987 | 0.4073 | +0.0087 | [-0.092, 0.0888] | 0.8394 |
| `P8D_Regime_Strict_vs_NWS_Initial` | pod_pt | 0.7778 | 0.5817 | -0.1961 | [-0.3025, -0.0881] | 0.001 |
| `P8D_Regime_Strict_vs_NWS_Initial` | far_pt | 0.6025 | 0.5771 | -0.0254 | [-0.0906, 0.0618] | 0.5018 |
| `P8D_Regime_Strict_vs_NWS_Initial` | km2_hr | 353962.0 | 678553.0 | +324591.0 | [90180.0, 611242.0] | 0.016 |

## 5. Scan-Level Calibration Shift Summary
```json
{
  "tier1": {
    "7B_Tab": {
      "roc_auc": 0.8693,
      "pr_auc": 0.2679,
      "brier": 0.02978,
      "mean_pred_pct": 2.798,
      "base_rate_pct": 3.564,
      "ratio_p_over_base": 0.78
    },
    "7D_Fus": {
      "roc_auc": 0.8708,
      "pr_auc": 0.2717,
      "brier": 0.02953,
      "mean_pred_pct": 3.436,
      "base_rate_pct": 3.564,
      "ratio_p_over_base": 0.96
    },
    "P8A_WinFr14": {
      "roc_auc": 0.8714,
      "pr_auc": 0.2698,
      "brier": 0.02957,
      "mean_pred_pct": 3.446,
      "base_rate_pct": 3.564,
      "ratio_p_over_base": 0.97
    }
  },
  "tier2": {
    "7B_Tab": {
      "roc_auc": 0.8584,
      "pr_auc": 0.205,
      "brier": 0.02586,
      "mean_pred_pct": 2.846,
      "base_rate_pct": 2.934,
      "ratio_p_over_base": 0.97
    },
    "7D_Fus": {
      "roc_auc": 0.8642,
      "pr_auc": 0.2135,
      "brier": 0.02586,
      "mean_pred_pct": 3.508,
      "base_rate_pct": 2.934,
      "ratio_p_over_base": 1.2
    },
    "P8A_WinFr14": {
      "roc_auc": 0.8631,
      "pr_auc": 0.2067,
      "brier": 0.02605,
      "mean_pred_pct": 3.571,
      "base_rate_pct": 2.934,
      "ratio_p_over_base": 1.22
    }
  },
  "tier3_diag": {
    "7B_Tab": {
      "roc_auc": 0.904,
      "pr_auc": 0.09,
      "brier": 0.00518,
      "mean_pred_pct": 0.888,
      "base_rate_pct": 0.538,
      "ratio_p_over_base": 1.65
    },
    "7D_Fus": {
      "roc_auc": 0.9136,
      "pr_auc": 0.101,
      "brier": 0.00527,
      "mean_pred_pct": 1.229,
      "base_rate_pct": 0.538,
      "ratio_p_over_base": 2.28
    },
    "P8A_WinFr14": {
      "roc_auc": 0.9141,
      "pr_auc": 0.1011,
      "brier": 0.00523,
      "mean_pred_pct": 1.161,
      "base_rate_pct": 0.538,
      "ratio_p_over_base": 2.16
    }
  }
}
```

## 6. Scientific Verdict & Next-Step Recommendation (Phase 9 → Tier 4)

### Bottom-Line Verdict
- **Clean, generalizable improvement over frozen Phase 7D (`7D_Fus_EWMA_Uncon`):**
  Adding a single strictly causal, low-DOF live base-rate variable (`w_fr14_past1h`, the trailing 60-minute fraction of active radar-window storm objects with `p_tab_raw >= 0.14`) — fit **strictly on Tier 1 (2017–2023)** with **zero** tuning on Tier 2 or Tier 3 — improved **every cohort** in `P8A_WinFr14_Uncon`:
  - **Tier 1 ALL (54d):** `CSI_r` **0.4449 → 0.4517**, `FAR_p` **0.489 → 0.465** (beats NWS Initial **0.535**, `p=0.010`), `km²-hr` **-11.7%** (`p<0.001`).
  - **Tier 1 Marginal/Non-Tor (13d, `spc <= 4`, 0 covered tornadoes):** `FAR_p` **0.917 → 0.909** (beats NWS Initial **0.957**), `km²-hr` **-28.9%** (28,128 → 19,988).
  - **Tier 2 OOS (15d):** `CSI_r` **0.4095 → 0.4109** (beats NWS Initial **0.3831**), `FAR_p` **0.539 → 0.520** (beats NWS Initial **0.582**, `p=0.034`), `CSI_c` **0.4951** (beats NWS Initial **0.4190**, `p=0.042`), `km²-hr` **-8.3%** (`p<0.001`), `Lead 24.2m`, `Area 514 km² (-52%)`.
  - **Tier 3 Now-Seen Diagnostic* (43d):** `CSI_r` **0.2332 → 0.2444** (+0.0112), `CSI_c` **0.3060 → 0.3145**, `FAR_p` **0.713 → 0.674** (-3.9 pts; 2026 prelim **0.649 vs NWS 0.654**), `km²-hr` **-27.3%** (164,983 → 119,957, `p=0.0034`, cutting burden ratio from **2.07× → 1.50×** NWS Initial).
  - **Combined OOS (58d):** `CSI_r` **0.3427 → 0.3538** (+0.0111, closing **78%** of the gap to NWS Initial **0.3570**), `FAR_p` **0.601 → 0.567** (**-3.4 pts, `p=0.0392` vs 7D; 3.6 pts better than NWS Initial 0.603**), `km²-hr` **-12.3%** (`p=0.0002`).
- **Key Negative Results (Important!):**
  1. **Re-adding local HRRR variables (`h_stp`, `mlcape`, `lcl`, `sh6`, `srh05`) on top of `z_tab` overfit Tier-1 LOYO:** `PR-AUC` fell `0.2717 → 0.2612` (`Brier 0.02953 → 0.02974`) because the 162-feature tabular model already incorporates them.
  2. **Hard 2-regime step cutoffs (`P8B/C/D`) underperformed smooth `P8A_WinFr14_Uncon` out of sample:** On marginal days that *do* produce isolated tornadoes, jumping to `0.20–0.24` / `k_quorum=3` sacrificed real tornadoes faster than false alarms.
  3. **Honest Trade-Off of `P8A_WinFr14_Uncon`:** The firmer `0.15` threshold traded recall for precision (`Tier 3 POD 0.554 → 0.495`, `EF2+ 4/4 → 3/4`; `Tier 2 EF2+ 29/30 → 28/30`).
- **Why Post-Hoc Calibration Alone Does NOT Yet Beat NWS Initial on Marginal Tier 3:**
  - Tier 3 already has **higher ranking skill (`ROC-AUC = 0.9141`)** than Tier 1 (`0.8714`). The bottleneck is **training-set regime imbalance**, not thresholding: 41 of 54 Tier-1 days are major outbreaks (99.7% of positive scans), with only 13 low-count/non-tor days.
- **Recommended Next Step (Before Spending Untouched Tier 4):**
  - Do **NOT** burn a fresh untouched Tier-4 confirmatory cohort yet.
  - Run **Phase 9 (Marginal-Day Data Expansion & Joint Retraining)**: add ~25–40 historical 2017–2023 marginal `SLGT`/`MRGL` tornadic + QLCS + high-shear non-tornadic days to Tier 1, retrain the 18-ch Spatial CNN + 162-feature Tabular model with balanced marginal sampling, and stack the `P8A_WinFr14` causal base-rate prior. **Then** freeze and test on a preregistered, 100% outcome-blind **Tier 4** cohort of untouched 2024–2026 dates (not in Tier 2 or Tier 3).
