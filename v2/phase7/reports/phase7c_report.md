# TorCast v2 -- Phase 7C: Causal Storm-Track Hazard & Probabilistic Cones Report

**Scope:** Strictly 2021-2023 nested LOYO (21 days, 299 tornadoes, 67 EF2+), audited causal evaluator. **ZERO 2024-2025 access.**
**Runtime:** 135.1 s | **Best 7C candidate:** C0_CausalEWMA_P6
**Astra +0.020 & CI_lo>0 Kill Gate:** vs P6_FixedCone = **FAIL** | vs P6_FixedCone_NestedLOYO = **FAIL**

## 1. Audited Causal Nested-LOYO Comparison Table (2021-2023)

| Model | Eps | POD | Pre-TD POD | EF2+ POD | FAR | Ep CSI | Trk CSI | Lead (m) | Area (km2) | km2-hr | dCSI vs FX | 95% CI | p (2-sided) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| P6_Headline | 230 | 0.629 | 0.562 | 0.821 | 0.530 | 0.3676 | 0.4210 | 18.1 | 346 | 340,731 | -0.0179 | [-0.0340, -0.0032] | 0.016 |
| P6_FixedCone | 222 | 0.642 | 0.585 | 0.821 | 0.509 | 0.3855 | 0.4385 | 18.6 | 443 | 397,877 | ref | -- | -- |
| P6_FixedCone_NestedLOYO | 269 | 0.709 | 0.662 | 0.866 | 0.528 | 0.3955 | 0.4373 | 18.5 | 440 | 551,254 | +0.0100 | [-0.0299, +0.0434] | 0.609 |
| C0_CausalEWMA_P6 | 256 | 0.729 | 0.676 | 0.866 | 0.508 | 0.4161 | 0.4623 | 18.5 | 440 | 553,288 | +0.0306 | [-0.0050, +0.0623] | 0.097 |
| C1_Hazard_LogReg_Phys | 205 | 0.475 | 0.438 | 0.627 | 0.620 | 0.2678 | 0.3202 | 18.3 | 406 | 333,883 | -0.1177 | [-0.1819, -0.0669] | 0.000 |
| C2_Hazard_ShallowLGB_Phys | 299 | 0.689 | 0.635 | 0.866 | 0.615 | 0.3277 | 0.3727 | 18.7 | 436 | 519,608 | -0.0578 | [-0.1014, -0.0193] | 0.005 |
| C3_Hazard_Stack_LogReg | 247 | 0.696 | 0.649 | 0.836 | 0.530 | 0.3896 | 0.4409 | 18.5 | 432 | 566,179 | +0.0041 | [-0.0363, +0.0386] | 0.855 |
| C3_Hazard_Stack_Pre30 | 186 | 0.448 | 0.405 | 0.627 | 0.570 | 0.2812 | 0.3155 | 14.2 | 422 | 270,822 | -0.1043 | [-0.1495, -0.0588] | 0.000 |
| C3b_Blend_Stack_ShallowLGB | 245 | 0.672 | 0.615 | 0.836 | 0.571 | 0.3545 | 0.4056 | 18.1 | 432 | 458,647 | -0.0310 | [-0.0656, +0.0019] | 0.064 |
| C4_AntiBlip_on_P6 | 251 | 0.676 | 0.625 | 0.836 | 0.538 | 0.3782 | 0.4383 | 17.2 | 440 | 416,979 | -0.0073 | [-0.0311, +0.0138] | 0.507 |
| C4_AntiBlip_on_C3 | 279 | 0.692 | 0.649 | 0.836 | 0.584 | 0.3509 | 0.4057 | 18.5 | 430 | 607,806 | -0.0346 | [-0.0784, +0.0049] | 0.089 |
| C5_UncCone_on_P6 | 271 | 0.726 | 0.669 | 0.896 | 0.542 | 0.3901 | 0.4329 | 18.8 | 468 | 558,471 | +0.0046 | [-0.0330, +0.0400] | 0.834 |
| C5_UncCone_AntiBlip_on_C3 | 240 | 0.669 | 0.592 | 0.866 | 0.550 | 0.3680 | 0.4172 | 17.2 | 461 | 416,068 | -0.0175 | [-0.0633, +0.0237] | 0.413 |

## 2. Scan-Level Metrics & Weak-Rotation (<40 m/s) PR-AUC

| Model | PR-AUC | ROC-AUC | LogLoss | Brier |
|---|---:|---:|---:|---:|
| P6_p_cal (y_any30) | 0.2252 | 0.8698 | 0.0937 | 0.02299 |
| P6_p_pre30 (y_pre30) | 0.0762 | 0.8498 | 0.0647 | 0.01424 |
| C0_CausalEWMA_P6 (y_any30) | 0.2262 | 0.8697 | 0.0936 | 0.02297 |
| C1_Hazard_LogReg_Phys (y_any30) | 0.1575 | 0.8338 | 0.1011 | 0.02419 |
| C1_Hazard_LogReg_Phys (y_pre30) | 0.0632 | 0.8243 | 0.0675 | 0.01459 |
| C2_Hazard_ShallowLGB_Phys (y_any30) | 0.1856 | 0.8613 | 0.0963 | 0.02357 |
| C2_Hazard_ShallowLGB_Phys (y_pre30) | 0.0746 | 0.8504 | 0.0645 | 0.01421 |
| C3_Hazard_Stack_LogReg (y_any30) | 0.1850 | 0.8511 | 0.0979 | 0.02368 |
| C3_Hazard_Stack_LogReg (y_pre30) | 0.0709 | 0.8303 | 0.0667 | 0.01442 |
| C3b_Blend_Stack_ShallowLGB (y_any30) | 0.2000 | 0.8644 | 0.0952 | 0.02329 |

Weak-rotation (<40 m/s) PR-AUC: {'P6_p_cal': 0.1207, 'C1_LogReg_Phys': 0.0842, 'C2_ShallowLGB_Phys': 0.0998, 'C3_Stack_LogReg': 0.0996, 'C3b_Blend': 0.1086}

## 3. Range-Stratified POD (<50 / 50-100 / >=100 km)

| Model | <50km | 50-100km | >=100km |
|---|---:|---:|---:|
| P6_Headline | 0.585 | 0.697 | 0.569 |
| P6_FixedCone | 0.615 | 0.697 | 0.588 |
| P6_FixedCone_NestedLOYO | 0.677 | 0.758 | 0.667 |
| C1_Hazard_LogReg_Phys | 0.554 | 0.508 | 0.382 |
| C2_Hazard_ShallowLGB_Phys | 0.677 | 0.750 | 0.618 |
| C3_Hazard_Stack_LogReg | 0.677 | 0.758 | 0.627 |
| C4_AntiBlip_on_C3 | 0.708 | 0.735 | 0.627 |
| C5_UncCone_AntiBlip_on_C3 | 0.646 | 0.742 | 0.588 |

## 4. Leave-One-Day-Out Influence (C0_CausalEWMA_P6 vs P6_FixedCone)
- {'min_dcsi': 0.02270224845401031, 'worst_drop_day': '2022-03-30', 'max_dcsi': 0.04017830181020454, 'best_drop_day': '2023-01-12', 'median_dcsi': 0.030696341751204004, 'frac_positive': 1.0}

## 5. Honest Methodological Note
- C1_Hazard_LogReg_Phys and C2_Hazard_ShallowLGB_Phys are 100% standalone (zero Phase 6 OOF stacking, fixed iterations, zero outer-fold early stopping).
- C3_Hazard_Stack_LogReg builds strictly causal EWMA/trend/state features over Phase 6 p_cal/p_pre30/p_pre45 (which carry Phase 6 minor outer-fold early-stopping risk flagged in Phase 7A).
- All policy threshold searches (thr_e, thr_c, thr_i) were executed strictly inside the inner 2 years of each LOYO outer fold.
- Warning: Multiple candidate ablations (10) were compared on 21 days; treat unadjusted CIs as exploratory development evidence, NOT confirmatory proof.

## 6. Pure C0 Causal EWMA Verification (Matched Thresholds & Nested LOYO)
- **At exact Phase 6 thresholds (0.15, 0.12, 0.38):** `C0_CausalEWMA` drops CSI slightly (`0.3855 -> 0.3742`, obs `-0.0113`, 95% CI `[-0.0226, -0.00003]`, p=`0.050`) because EWMA compresses extreme tail spikes, reducing fired episodes `222 -> 215`.
- **Under strictly nested LOYO (matched ~552k km2-hr operating point):** Both `C0_nest` (all 3 folds) and `FX_nest` (2/3 folds) selected the lowest grid edge `(0.11, 0.09, 0.30, 2)`. At this matched ~552k km2-hr budget:
  - `C0_CausalEWMA_NestedLOYO`: **CSI 0.4161** (2021: `0.4277`, 2022: `0.3971`, 2023: `0.4470`), **Track CSI 0.4623**, **POD 0.729**, **FAR 0.508**, **256 episodes**, **553,288 km2-hr**.
  - `P6_FixedCone_NestedLOYO`: **CSI 0.3955** (2021: `0.3803`, 2022: `0.3727`, 2023: `0.4426`), **Track CSI 0.4373**, **POD 0.709**, **FAR 0.528**, **269 episodes**, **551,254 km2-hr**.
  - Paired bootstrap (`B=2000`, `C0_nest - FX_nest`): obs `+0.0206`, boot mean `+0.0206`, 95% CI `[-0.0020, +0.0449]`, `P(>0)=0.9685`, two-sided `p=0.063` (centered `0.079`).
  - Leave-One-Day-Out influence (`C0_nest - FX_nest`): **21/21 (100%) positive** (min `+0.0147`, median `+0.0210`, max `+0.0275`).
- **Grid-edge caveat:** Lowering the threshold from `0.15` to `0.11` raised warning burden from `397,877` to `553,288 km2-hr` (+39%), so Phase 7B should test `C0_CausalEWMA` across fixed area-time budgets on a much larger archive.
