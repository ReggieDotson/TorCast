# TorCast v2 -- Phase 7A Forensic Audit & Diagnostics Report

**Scope:** Strictly 2021-2023 development data (21 days, 55 radar-windows, 299 tornadoes, 67 EF2+). ZERO 2024-2025 access.
**Runtime:** 122.6 s

## 1. Evaluator, Causality & Bootstrap Audit

- BUG 1 (NWS Union non-causal lead & verification, step3a_nws_benchmark_p2.py): union_g merges ALL future SVS polygons across [init_issue, last_exp] and credits lead time from ORIGINAL init_issue even when the covering polygon was issued in a later SVS update.
- BUG 2 (TorCast episode FAR & km2-hr non-causal union, step2_loyo_policy_p6.py): ep_hit_pt verifies union_poly across entire [t_iss, t_exp] (allows retroactive hits from non-coincident cones); km2_hr integrates full future-merged union_poly over entire [t_iss, t_exp] instead of active-at-time-s cones.
- BUG 3 (Stride-2 cone skipping, step2_loyo_policy_p6.py line 128): unary_union(pl_a[es:i:2]) silently drops every second cone for episodes with >12 cones.
- REPORTING BUG 4 (Bootstrap estimator labeling, step4_svs_policy_p5.py full_6metric_bootstrap): reports bootstrap mean instead of observed point diff, and directional bootstrap superiority fraction (p_fav) instead of formal two-sided p-value.
- LEAKAGE RISK 5 (Outer-fold early stopping & feature selection, step1_loyo_ensemble_p6.py): LGB/XGB/CB early stopping uses outer validation fold val_yr; 643-feature subset and calibrator choice evaluated across pooled 2021-2023.
- LEAKAGE RISK 6 (Policy tuning, step2_loyo_policy_p6.py): P6_Headline thresholds/geometry selected on pooled 2021-2023 LOYO OOF scores rather than strictly nested inner folds.
- MINOR RISK 7 (Feature extractor, step2a_extract_nexrad.py): max_elev=2.7 truncates 3-6 km coverage at <50 km; mid_sw reused volume-wide (~60-120s intra-volume lookahead on sweep 1); dp_sw paired with abs(dt)<=120s.

| Variant | Episodes | POD | Pre-TD POD | EF2+ POD | Ep FAR | Ep CSI | Track CSI | km2-hr | Retro-only | >12-cone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P6_Headline (legacy) | 241 | 0.629 | 0.562 | 0.821 | 0.523 | 0.3723 | 0.4271 | 651,784 | 4 | 164 |
| P6_Headline (fix stride) | 230 | 0.629 | 0.562 | 0.821 | 0.526 | 0.3703 | 0.4267 | 684,116 | 3 | 156 |
| P6_Headline (CAUSAL) | 230 | 0.629 | 0.562 | 0.821 | 0.530 | 0.3676 | 0.4210 | 340,731 | 3 | 156 |
| P6_FixedCone (legacy) | 230 | 0.642 | 0.585 | 0.821 | 0.500 | 0.3910 | 0.4433 | 751,736 | 3 | 162 |
| P6_FixedCone (CAUSAL) | 222 | 0.642 | 0.585 | 0.821 | 0.509 | 0.3855 | 0.4385 | 397,877 | 3 | 157 |

### Bootstrap Reconciliation (P6_FixedCone - P6_Headline, Causal, B=2000, seed=42)
- Observed point dCSI: +0.0179 (0.3855 - 0.3676)
- Bootstrap mean dCSI: +0.0182 (bias +0.0003)
- 95% CI: [+0.0032, +0.0340]
- Directional bootstrap fraction P(d>0): 0.992
- Two-sided p-value (percentile / centered): 0.016 / 0.025

### Episode Aggregation Sensitivity (P6_FixedCone, Causal)
| merge_km | merge_ovl | Episodes | POD | FAR | Ep CSI | Track CSI | km2-hr |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 584 | 0.642 | 0.670 | 0.2791 | 0.3455 | 397,877 |
| 15 | 0.00 | 506 | 0.642 | 0.644 | 0.2969 | 0.3648 | 397,877 |
| 25 | 0.22 | 239 | 0.642 | 0.527 | 0.3742 | 0.4269 | 397,877 |
| 32 | 0.22 | 222 | 0.642 | 0.509 | 0.3855 | 0.4385 | 397,877 |
| 40 | 0.22 | 205 | 0.642 | 0.468 | 0.4102 | 0.4581 | 397,877 |

## 2. Fixed-Lead Parent-Storm Miss Decomposition (111 Causal Headline Misses)
- Parent matched: 299/299 tornadoes.

| Horizon | (a) Unobs/Unext | (b) Track Loss | (c) Persist Supp | (d) Low Score | (e) Spatial Disp |
|---|---:|---:|---:|---:|---:|
| T-30 min | 26 | 28 | 1 | 52 | 4 |
| T-20 min | 16 | 26 | 3 | 64 | 2 |
| T-15 min | 11 | 28 | 3 | 66 | 3 |
| T-10 min | 10 | 20 | 3 | 76 | 2 |
| T-05 min | 3 | 13 | 6 | 86 | 3 |
| T-00 min | 6 | 5 | 7 | 89 | 4 |

Overall strictly pre-TD miss modes: {'a_no_parent_in_pre30': 0, 'b_tracking_fragmented_only': 9, 'c_persistence_suppressed_only': 8, 'd_low_classifier_score': 60, 'e_spatial_displacement_track_hit': 3, 'e_spatial_displacement_off_path': 31, 'e_hit_only_after_td': 0}

## 3. Close-Range (<50 km) Recall Drop Diagnosis
| Range Bin | N | POD_hl | EF0 | EF1 | EF2+ | mid_ht | <2.5km | mid_dv NaN | MR2 | base y | mean p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| <50km | 65 | 0.538 | 0.438 | 0.560 | 0.875 | 1.16 | 100.0% | 0.0% | 7.7% | 0.0288 | 0.0293 |
| 50-100km | 127 | 0.740 | 0.633 | 0.683 | 0.914 | 2.49 | 50.4% | 0.0% | 26.0% | 0.0307 | 0.0317 |
| >=100km | 96 | 0.594 | 0.409 | 0.596 | 0.762 | 4.58 | 0.0% | 1.0% | 18.8% | 0.0222 | 0.0225 |

- Case-mix adj OR (<50 vs 50-100): 0.50 (coef -0.699, 95% CI [-1.547, +0.199])
- Sub-bins: <25 km (n=16, POD=0.750, mid_ht=0.61 km) vs 25-50 km (n=49, POD=0.469, mid_ht=1.32 km).

## 4. Matched Weak-Rotation (<40 m/s) Study
- Matched: 686 tornadic vs 2058 non-tornadic tracks.

| Feature | AUC | 95% CI | Cohen d | Med+ | Med- |
|---|---:|---|---:|---:|---:|
| p_cal | 0.875 | [0.850, 0.900] | +0.970 | 0.04 | 0.00 |
| p_pre30 | 0.868 | [0.843, 0.893] | +0.965 | 0.02 | 0.00 |
| ref_area50 | 0.812 | [0.777, 0.848] | +0.920 | 41.11 | 0.00 |
| mr_max_mid_dv | 0.798 | [0.762, 0.830] | +1.186 | 27.98 | 14.20 |
| mid_dv_max | 0.784 | [0.743, 0.819] | +1.124 | 27.96 | 15.80 |
| kdp_area2 | 0.783 | [0.742, 0.823] | +0.867 | 36.77 | 0.98 |
| kdp_p95_12 | 0.780 | [0.744, 0.821] | +1.083 | 2.59 | 1.49 |
| ref_max_4 | 0.770 | [0.738, 0.800] | +1.030 | 54.00 | 42.50 |
| ll_mid_dv_ratio | 0.231 | [0.193, 0.263] | -0.788 | 0.51 | 1.17 |
| h_stp_max | 0.733 | [0.678, 0.788] | +0.767 | 1.96 | 0.74 |
| ll_mid_dv_diff | 0.280 | [0.229, 0.320] | -0.664 | 2.74 | 14.25 |
| fused_n_scans | 0.700 | [0.665, 0.731] | +0.756 | 6.00 | 3.00 |
| h_mlcape_mean | 0.669 | [0.602, 0.746] | +0.348 | 686.28 | 307.96 |
| h_srh1_max | 0.646 | [0.538, 0.728] | +0.416 | 412.50 | 327.00 |
| dv_g2g | 0.360 | [0.303, 0.404] | -0.289 | 15.90 | 20.50 |
| zdr_area35 | 0.623 | [0.576, 0.679] | +0.274 | 0.85 | 0.23 |
| mr_max_dv | 0.389 | [0.336, 0.429] | -0.219 | 17.00 | 21.00 |
| couplet_diam_km | 0.610 | [0.583, 0.640] | +0.384 | 5.03 | 3.88 |
| cc_min_3 | 0.391 | [0.340, 0.449] | -0.159 | 0.90 | 0.93 |
| conv_max | 0.398 | [0.345, 0.438] | -0.210 | 16.00 | 20.50 |

## 5. Supplemental Low-Level Radar Sweep Inventory (2021-2023)
- Windows: 55, Volumes: 3,793, Cuts: 6,843
- Cuts/vol: {'1': 743, '2': 3050} (80.4% >=2, 0.0% >=3)
- Effective inter-cut dt (p25/p50/p75): [165.0, 205.0, 230.0] s
- Low el p5/p50/p95: [0.26, 0.48, 0.53] deg; Mid el p5/p50/p95: [1.76, 1.76, 1.85] deg (missing 0.0%)

- step2a_extract_nexrad.py DOES enable SAILS/MESO-SAILS by default (use_sails=True, up to 3 cuts >=140s apart).
- Timestamps use sweep-exact midpoint cut_ts = 0.5*(ts_start + ts_end), NOT volume-start timestamp.
- CRITICAL TRUNCATION: parse_msg31_sweeps(..., max_elev=2.7) discards ALL tilts >2.7 deg -- so <50 km storms have NO true 3-6 km mid-level mesocyclone observation.
- MINOR INTRA-VOLUME LOOKAHEAD: mid_sw (1.5-2.7 deg) is picked ONCE per volume and attached to sweep 1 (~60-120s later in VCP 212/215) and reused for SAILS cuts.
- MINOR DUAL-POL PAIRING: dp_sw allows abs(dt) <= 120s (can pair a slightly later split-cut dual-pol sweep with VEL).
- Raw Archive-II binary files are NOT cached locally; Phase 7B should archive native multi-tilt patches.
