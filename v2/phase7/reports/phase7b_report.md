# TorCast v2 — Phase 7B: Expanded Tier-1 Archive + Audited Strictly Causal Nested LOYO

**Scope:** STRICTLY Tier 1 (2017–2023, 54 days). **ZERO access to Tier 2 (2024–2025) or Tier 3 (2025–2026).** All work local; nothing pushed to GitHub.
**Tier 3 lockfile SHA-256 re-verified:** `a2341d469b6c9a52e69b4fe7ff70e8ab881a3d4924d2a7d154c7fc309c8a112c` (unchanged).
**Nested LOYO run:** `phase7b_nested_loyo.py` (PID 1275469) finished cleanly — `DONE nested 556.4` s. No restart was needed. Raw output: `phase7b_nested_results.json`; combined: `phase7b_results.json`.

Evaluator: Phase 7A/7C audited causal evaluator (`evaluate_causal_p7`: no stride-2 skipping, cone-by-cone causal hits, point-in-time union km²-hr). Policy thresholds (thr_e, thr_c, thr_i) for each outer year chosen using ONLY the other Tier-1 years (score = 0.65·mean + 0.35·min inner CSI). Covered tornadoes: **656** Tier-1 (EF2+ **135**); original 21 days: **299** (EF2+ **67**). Features: 142 shared, 162 with 7B extras.

## 1. Archive audit (`archive_audit_v7b.json`)

| Check | Value |
|---|---|
| Manifest windows / parquet present | 138 / 138 (missing: none) |
| Empty windows | 1 — `tier1_2023-03-27_KMXX_00_10` (0 Level-II keys; no patch file). Day 2023-03-27 still covered by KBMX. |
| Days | 54 |
| Storm objects (raw = tracked) | **559,012** (extraction-log cumulative 544,745 counted only the 136 windows run in that pass; 2 windows from 2022-03-31 were extracted just before it) |
| Tracks | 92,128; y_any30 positives 19,925 (3.56%) |
| Causal violations: mid_age_s < 0 / dp_age_s < 0 | **0 / 0** |
| Causal violations: mid_ts after cut / dp_ts after cut | **0 / 0** |
| mid_age_s NaN (no causal mid-level available) | 1,960 (0.35%) |
| Volumes / MESO-SAILS | 8,954 volumes; cuts per volume {1: 1312, 2: 2296, 3: 5074, 4: 272}; **85.3%** of volumes have ≥2 low-level cuts, 59.7% have ≥3 |
| Patch rows / bad patch files | 559,012 / **0** |
| Patch size | 1.856 GB (npz); scans 0.157 GB |
| Free disk on /workspace (now) | **38.5 GB** (35.8 GiB) |

### Mid-level beam height recovery by radar range

| Range | n objects | median mid_ht_km | IQR | frac 3–5 km | frac 2.5–6 km | median mid elev | frac mid elev > 2.7° |
|---|---:|---:|---|---:|---:|---:|---:|
| <25 km | 43,678 | 3.64 | 3.29–4.00 | 0.827 | 0.886 | 12.35° | 0.992 |
| 25–50 km | 60,935 | 3.90 | 3.68–4.16 | 0.986 | 0.992 | 6.37° | 0.993 |
| **<50 km** | 104,613 | **3.81** | 3.59–4.11 | **0.920** | 0.948 | 7.95° | 0.993 |
| 50–100 km | 156,909 | 4.00 | 3.72–4.23 | 0.995 | 0.995 | 2.46° | 0.498 |
| ≥100 km | 297,490 | 4.10 | 3.81–4.41 | 0.993 | 0.997 | 1.32° | 0.000 |

The close-range mid-level fix works physically: inside 50 km the mid-level sample now comes from higher tilts (median 7.95°, 99.3% above the old 2.7° cap) and sits at a median 3.81 km height, i.e. in the intended 3–5 km mid-level layer.

## 2. Experiment A — tilt fix on the original 21 days (2021–2023 nested LOYO)

| Model | Eps | POD | Pre-TD POD | EF2+ POD | FAR | Ep CSI | Trk CSI | Lead (min) | Area km² | km²-hr | <25 km POD | 25–50 km POD | **<50 km POD** | 50–100 km | ≥100 km |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy ≤2.7° P6Fixed | 200 | 0.485 | 0.458 | 0.642 | 0.505 | 0.3244 | 0.3963 | 17.26 | 448 | 269,291 | 7/18 = 0.389 | 17/41 = 0.415 | **24/59 = 0.407** | 0.559 | 0.451 |
| Legacy ≤2.7° C0 | 181 | 0.478 | 0.452 | 0.612 | 0.475 | 0.3338 | 0.4044 | 17.49 | 444 | 278,001 | 8/18 = 0.444 | 17/41 = 0.415 | **25/59 = 0.424** | 0.576 | 0.410 |
| **7B causal >2.7° orig21 P6Fixed** | 307 | 0.756 | 0.709 | 0.910 | 0.534 | 0.4049 | 0.4302 | 24.09 | 518 | 651,114 | 14/18 = 0.778 | 26/41 = 0.634 | **40/59 = 0.678** | 0.831 | 0.721 |
| 7B causal >2.7° orig21 C0 | 280 | 0.712 | 0.672 | 0.896 | 0.525 | 0.3986 | 0.4463 | 23.96 | 516 | 618,268 | 14/18 = 0.778 | 24/41 = 0.585 | **38/59 = 0.644** | 0.814 | 0.648 |
| 7B orig21, shared feats only, P6Fixed | 297 | 0.706 | 0.649 | 0.821 | 0.562 | 0.3701 | 0.4200 | 23.74 | 521 | 569,971 | 14/18 = 0.778 | 24/41 = 0.585 | **38/59 = 0.644** | 0.797 | 0.648 |
| 7B orig21, shared feats only, C0 | 250 | 0.676 | 0.632 | 0.821 | 0.516 | 0.3927 | 0.4310 | 24.00 | 519 | 542,674 | 13/18 = 0.722 | 24/41 = 0.585 | **37/59 = 0.627** | 0.763 | 0.615 |

Scan-level (y_any30): legacy PR-AUC 0.2117 / ROC 0.8655 / Brier 0.02540; 7B PR-AUC 0.2619 / ROC 0.8521 / Brier 0.03519; 7B shared-feats PR-AUC 0.2626 / ROC 0.8511 / Brier 0.03523.

**<50 km close-range POD recovery (orig 21 days):** 0.407 → **0.678** (P6Fixed, +0.271, 24/59 → 40/59) and 0.424 → **0.644** (C0, +0.220). Even with only the shared legacy feature set, <50 km POD is 0.644 / 0.627, so the recovery comes from the tilt fix itself, not only from the 20 new features.

### Paired day-block bootstrap, Exp A (B = 2000, b − a)

| Comparison | Metric | Diff | 95% CI | p two-sided (centered) | p two-sided (percentile) |
|---|---|---:|---|---:|---:|
| 7B P6 − Legacy P6 | Ep CSI | +0.0804 | [+0.0209, +0.1308] | 0.007 | 0.013 |
| | POD | +0.2709 | [+0.2091, +0.3383] | <0.001 | <0.001 |
| | EF2+ POD | +0.2687 | [+0.1739, +0.3572] | <0.001 | <0.001 |
| | FAR | +0.0292 | [−0.0475, +0.1052] | 0.469 | 0.490 |
| | Lead (min) | +6.83 | [+1.27, +10.73] | 0.010 | 0.016 |
| | km²-hr | +381,823 | [+209,026, +590,210] | <0.001 | <0.001 |
| 7B C0 − Legacy C0 | Ep CSI | +0.0648 | [+0.0099, +0.1170] | 0.019 | 0.023 |
| | POD | +0.2341 | [+0.1818, +0.2948] | <0.001 | <0.001 |
| | EF2+ POD | +0.2836 | [+0.1613, +0.4000] | <0.001 | <0.001 |
| | FAR | +0.0499 | [−0.0210, +0.1202] | 0.144 | 0.154 |
| | Lead (min) | +6.48 | [+1.73, +9.49] | 0.005 | 0.010 |
| | km²-hr | +340,267 | [+174,145, +541,398] | <0.001 | <0.001 |
| 7B shared C0 − Legacy C0 | Ep CSI | +0.0590 | [+0.0126, +0.1055] | 0.015 | 0.015 |
| | POD | +0.1973 | [+0.1455, +0.2571] | <0.001 | <0.001 |
| | EF2+ POD | +0.2090 | [+0.0933, +0.3333] | 0.001 | <0.001 |
| | FAR | +0.0409 | [−0.0218, +0.0986] | 0.167 | 0.180 |
| | Lead (min) | +6.51 | [+2.17, +8.78] | 0.004 | 0.007 |
| | km²-hr | +264,673 | [+130,852, +437,251] | <0.001 | <0.001 |

Caveat: the gain is **not at matched warning burden**. 7B issues more cones (3,332 → 11,899 cones on the 21 days) because SAILS/MRLE low-level cuts roughly triple the scan cadence, and km²-hr rises ~2.2–2.4×. Part of the POD and lead-time gain is therefore bought with more warning area-time. A matched-burden comparison is still needed before claiming the lead-time gain is purely from better detection.

## 3. Experiment B — full 54-day Tier-1 nested LOYO (2017–2023)

| Model | Eps | POD | Pre-TD POD | POD trk | EF2+ POD | FAR | FAR trk | Ep CSI | Trk CSI | Lead (min) | Area km² | km²-hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P6_FixedCone_NestedLOYO** | 617 | 0.747 | 0.715 | 0.771 | 0.896 | 0.525 | 0.494 | **0.4091** | 0.4398 | 23.76 | 533 | 1,332,490 |
| **C0_CausalEWMA_NestedLOYO** | 552 | 0.733 | 0.706 | 0.759 | 0.882 | 0.522 | 0.482 | **0.4074** | 0.4450 | 23.87 | 531 | 1,313,166 |
| P6_FixedCone frozen thr (0.15, 0.12, 0.38) | 567 | 0.713 | 0.678 | 0.736 | 0.889 | 0.527 | 0.501 | 0.3972 | 0.4234 | 22.99 | 532 | 1,129,253 |
| C0_CausalEWMA frozen thr (0.15, 0.12, 0.38) | 492 | 0.671 | 0.643 | 0.700 | 0.852 | 0.506 | 0.463 | 0.3975 | 0.4361 | 23.23 | 530 | 1,056,250 |
| NWS Initial (audited) | 927 | 0.816 | 0.704 | — | 0.926 | 0.430 | — | 0.5071 | — | 14.0 | 979 | 596,120 |
| NWS Union (audited, causal) | 927 | 0.861 | 0.755 | — | 0.963 | 0.370 | — | 0.5656 | — | 17.0 | 979 | 2,198,403 |

Nested thresholds chosen: P6 (0.13, 0.10, 0.34, 2) in 6/7 years, (0.14, 0.11, 0.34, 2) for 2018; C0 (0.13, 0.10, 0.34, 2) in 5/7, (0.11, 0.09, 0.30, 2) for 2017 and 2019.

Scan-level (y_any30): P6 PR-AUC 0.2649 / ROC 0.8690 / Brier 0.02978; C0 PR-AUC 0.2679 / ROC 0.8693 / Brier 0.02978.

### Range-stratified POD, 54 days

| Model | <25 km | 25–50 km | **<50 km** | 50–100 km | ≥100 km |
|---|---|---|---|---|---|
| P6_FixedCone_NestedLOYO | 21/28 = 0.750 | 62/93 = 0.667 | **83/121 = 0.686** | 217/268 = 0.810 | 190/267 = 0.712 |
| C0_CausalEWMA_NestedLOYO | 21/28 = 0.750 | 59/93 = 0.634 | **80/121 = 0.661** | 213/268 = 0.795 | 188/267 = 0.704 |
| P6 frozen thr | 21/28 = 0.750 | 58/93 = 0.624 | 79/121 = 0.653 | 206/268 = 0.769 | 183/267 = 0.685 |
| C0 frozen thr | 20/28 = 0.714 | 55/93 = 0.591 | 75/121 = 0.620 | 197/268 = 0.735 | 168/267 = 0.629 |

Close-range POD is no longer the weak stratum it was in the legacy archive (legacy orig-21 <50 km POD 0.41); on 54 days it is 0.66–0.69, close to the ≥100 km stratum.

### Per-year (nested LOYO)

| Year | Tornadoes | P6 POD | P6 FAR | P6 CSI | C0 POD | C0 FAR | C0 CSI |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 70 | 0.786 | 0.562 | 0.392 | 0.800 | 0.587 | 0.375 |
| **2018** | 68 | **0.353** | 0.595 | **0.233** | **0.324** | 0.548 | **0.232** |
| 2019 | 114 | 0.754 | 0.378 | 0.517 | 0.772 | 0.389 | 0.518 |
| 2020 | 80 | 0.925 | 0.578 | 0.408 | 0.900 | 0.585 | 0.396 |
| 2021 | 65 | 0.692 | 0.380 | 0.486 | 0.631 | 0.415 | 0.436 |
| 2022 | 164 | 0.713 | 0.571 | 0.366 | 0.695 | 0.568 | 0.363 |
| 2023 | 95 | 0.937 | 0.533 | 0.453 | 0.926 | 0.491 | 0.489 |

**2018 is a clear weak year** (POD ~0.32–0.35, CSI ~0.23) and deserves a miss-mode diagnostic in 7D.

### Paired day-block bootstrap, Exp B

| Comparison | Metric | Diff | 95% CI | p two-sided (centered) | p two-sided (percentile) |
|---|---|---:|---|---:|---:|
| C0 − P6 nested | Ep CSI | −0.0017 | [−0.0235, +0.0189] | 0.877 | 0.841 |
| | POD | −0.0137 | [−0.0298, −0.0013] | 0.067 | 0.014 |
| | EF2+ POD | −0.0148 | [−0.0400, 0.0000] | 0.227 | 0.000 |
| | FAR | −0.0034 | [−0.0292, +0.0243] | 0.810 | 0.843 |
| | Lead (min) | +0.10 | [−0.59, +0.93] | 0.784 | 0.795 |
| | km²-hr | −19,324 | [−51,572, +15,450] | 0.267 | 0.252 |
| P6 nested vs NWS Initial | Ep CSI | −0.0071 | [−0.0654, +0.0478] | 0.838 | |
| P6 nested vs NWS Union | Ep CSI | −0.0656 | [−0.1238, −0.0083] | 0.024 | |
| C0 nested vs NWS Initial | Ep CSI | +0.0024 | [−0.0543, +0.0587] | 0.884 | |
| C0 nested vs NWS Union | Ep CSI | −0.0560 | [−0.1158, +0.0037] | 0.065 | |

(The percentile p-values of 0.000/0.014 for POD/EF2+ alongside centered p 0.227/0.067 reflect a bootstrap distribution piled against a boundary — C0 never beats P6 on POD in the resamples but the differences are small; read them as "C0 detects slightly fewer tornadoes", not as a strong effect.)

## 4. Interpretation

- **Original 21 vs expanded 54 days:** On the original 21 days, 7B P6Fixed Ep CSI is 0.4049 and C0 0.3986; on the full 54 days, P6 0.4091 and C0 0.4074. Skill holds up on the 2.6× larger archive, so the 21-day result was not a small-sample fluke. POD is similar (0.756 → 0.747 P6; 0.712 → 0.733 C0).
- **P6_FixedCone vs C0_CausalEWMA:** On 54 days they are statistically indistinguishable (ΔCSI −0.0017, CI [−0.024, +0.019], p 0.88). The Phase 7C 21-day edge for C0 (+0.021, p ≈ 0.06–0.08) does **not** replicate on the expanded archive. C0 has slightly higher Track CSI (0.445 vs 0.440) and slightly lower POD. Treat C0 as a tie, not an improvement.
- **NWS Tier-1 benchmark:** TorCast ≈ NWS Initial on Ep CSI (C0 +0.002, p 0.88; P6 −0.007, p 0.84) — a tie — and is below NWS Union (P6 −0.066, p 0.024; C0 −0.056, p 0.065). TorCast cones are about half the NWS polygon area (median 531 vs 979 km²) and its median pre-touchdown lead is longer (23.8 vs 14.0 min NWS Initial / 17.0 min NWS Union), but TorCast uses ~2.2× the km²-hr of NWS Initial (1.33M vs 0.60M) while NWS Union uses 2.20M. NWS also has higher POD (0.816 / 0.861 vs 0.73–0.75) and lower FAR (0.43 / 0.37 vs 0.52). So on Tier 1, TorCast matches NWS Initial on CSI with smaller polygons and longer lead, at higher total area-time and higher FAR; it does not beat NWS Union.
- All numbers are Tier-1 development evidence with multiple comparisons; not confirmatory.

## 5. Phase 7D readiness (low-capacity native spatial radar encoder)

Verified alignment:
- `cache/tracked_tier1_v7b.parquet`: 559,012 rows × 264 cols, 137 windows, years 2017–2023 only, 54 days.
- `cache/patches/`: 137 npz files (the empty KMXX window has none), each `patches` int8 [N, 9, 24, 24], channels REF_low, VEL_low, AZSHR_low, CC_low, ZDR_low, KDP_low, REF_mid, VEL_mid, AZSHR_mid; −128 = missing; 0.75 km spacing (18 × 18 km box). 0 bad files.
- Join key `(window_id, patch_row)`: 0 duplicates, 0 out-of-range, and **0 identity mismatches** when each tracked row is matched back to the raw scan row at its patch_row (radar, scan_key, timestamp, lat, lon). Raw rows = tracked rows = 559,012, so no rows were dropped in tracking.
- `cache/oof_preds_tier1_v7b.npz` (p_p6, p_c0, yr, day) is row-aligned to the tracked parquet (day and year sequences identical, no NaNs), so the tabular baseline score can be fused/compared row-by-row.

Caveats for 7D:
- Patches are storm-centered and **north-up**, not motion-rotated (despite the "storm-relative" label in the extractor). `ux`/`uy` (motion unit vector, no NaNs) are available if rotation into a storm-motion frame is wanted.
- Missing pixels: REF_low 5.4%, CC_low 5.5%, ZDR_low 5.5%, VEL_low 26.3%, AZSHR_low 41.9%, KDP_low 60.9%, REF_mid 20.0%, VEL_mid 31.7%, AZSHR_mid 36.8%. 5,891 rows (1.05%) have all mid-level channels missing (2,070 of 104,613 rows inside 50 km). The encoder needs an explicit missing mask (q == −128).
- Temporal encoder: 92,128 tracks, median 3 objects per track (mean 6.1, max 116); track_id is unique per radar stream.
- Disk: 38.5 GB free, enough to memory-map or decompress patches for training on CPU; a full float32 decode would be ~2.9 GB.

**Assessment: READY for Phase 7D.** Patches and tracked table are cleanly indexed and aligned, with the OOF tabular baseline aligned too. Handle the missing-value mask and the north-up orientation explicitly.

## 6. Files
- `phase7b_results.json` — combined audit, nested LOYO results, alignment checks, disk.
- `phase7b_nested_results.json`, `nested_loyo_v7b.log` — raw nested LOYO output.
- `archive_audit_v7b.json` — archive audit.
- `cache/patches/`, `cache/tracked_tier1_v7b.parquet`, `cache/oof_preds_tier1_v7b.npz` — Phase 7D inputs.
