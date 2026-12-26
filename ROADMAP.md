# TorCast Research Roadmap: Open Directions for Future Work

**Document type:** Open-science research roadmap and enabling defensive prior-art disclosure (35 U.S.C. § 102(a)(1); EPC Art. 54)  
**Publication date:** December 26, 2026  
**Project:** TorCast Open-Science Project — [github.com/ReggieDotson/TorCast](https://github.com/ReggieDotson/TorCast)  
**Companion documents:** [Research monograph](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md) · [Root README](README.md) · [v2 research archive](v2/README.md)  
**Licensing:** MIT (source code) · CC-BY-4.0 (this document, trained weights, manifests, metrics, and figures)

[**Live Radar**](https://vectorworx.io/torcast/live) · [**Project Overview & API Docs**](https://vectorworx.io/torcast) · [**Research Monograph**](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md) · [**Root README**](README.md)

---

## Status

TorCast v2 is **frozen and operating live**. Every five minutes, [`.github/workflows/live-torcast-v2.yml`](.github/workflows/live-torcast-v2.yml) ingests NEXRAD Level-II volumes from the eight Mississippi, Alabama, and Tennessee WSR-88D radars (`KBMX`, `KHTX`, `KMXX`, `KMOB`, `KGWX`, `KDGX`, `KNQA`, `KOHX`), HRRR atmospheric analyses, and active NWS Tornado Warnings. It then scores two complementary frozen models side by side and publishes the result to the [`live-data`](https://github.com/ReggieDotson/TorCast/tree/live-data) branch, which feeds [vectorworx.io/torcast/live](https://vectorworx.io/torcast/live) and the public API.

| Mode | Frozen configuration | Role | Hysteresis tuple `[t_enter, t_cont, t_init, k_quorum]` |
|---|---|---|---|
| **Model A** | `7D_Fus_EWMA_Uncon` | High-recall, life-safety sentinel | `[0.14, 0.11, 0.36, 2]` |
| **Model B** | `P8A_WinFr14_Uncon` | Low-false-alarm, marginal-day calibrated | `[0.15, 0.13, 0.38, 2]` |

Both heads share one frozen backbone: an 18-channel Spatial CNN (51,697 parameters; seeds 42 and 137; 4-rotation SO(2) test-time augmentation) and a 162-feature LightGBM + XGBoost 50/50 tabular ensemble. Both also apply causal track smoothing (EWMA, 270 s half-life). Model B adds a strictly causal trailing 60-minute storm-activity prior, `w_fr14_1h`.

This roadmap sets out scientifically grounded, open research directions for meteorologists, machine-learning researchers, and outside contributors. It extends the prospective-evaluation protocol in [Chapter 6, §6.3](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#63-exact-falsifiable-hypotheses-for-2027-prospective-live-testing) and the forward-looking items in [Chapter 7, §7.2](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#72-phase-9-research-roadmap) of the monograph. Publishing these designs in full places them on the public, timestamped record as **defensive prior art** under CC-BY-4.0, so that the methods stay free for anyone to study, reproduce, and extend.

Every metric cited below comes from the frozen artifacts [`v2/phase8/phase8_results.json`](v2/phase8/phase8_results.json) and [`v2/phase8/missed_tornado_size_audit.json`](v2/phase8/missed_tornado_size_audit.json). The audit reproduces the Phase 8 probability of detection (POD) and EF2+ values exactly in 12 of 12 checks. The frozen configurations are pinned by [`v2/phase8/phase8_frozen_manifest.json`](v2/phase8/phase8_frozen_manifest.json) (SHA-256 `e80e2b7b6819b9d376e45141433ec4516ef3121f475ef79a93fd15214274e285`).

> **Experimental Research Disclaimer — Not an Official Warning System**  
> TorCast is an independent open-source research system intended for scientific study, verification, and situational awareness only. It is **not** an official NOAA, NWS, or SPC forecast, watch, or warning and must never be used for life-safety decisions. Always rely on [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

---

## Contents

1. [Baseline Findings That Motivate Future Work](#1-baseline-findings-that-motivate-future-work)
2. [Research Track 1 — Prospective 2027 Live Shadow A/B Verification](#2-research-track-1--prospective-2027-live-shadow-ab-verification)
3. [Research Track 2 — Marginal-Day & QLCS Weak-Tornado Recall](#3-research-track-2--marginal-day--qlcs-weak-tornado-recall)
4. [Research Track 3 — Multi-State WSR-88D Domain Expansion & Terrain Generalization](#4-research-track-3--multi-state-wsr-88d-domain-expansion--terrain-generalization)
5. [Research Track 4 — Open-Science Reproducibility, Probabilistic Calibration & Community Interfaces](#5-research-track-4--open-science-reproducibility-probabilistic-calibration--community-interfaces)
6. [Cross-Cutting Scientific Safeguards](#6-cross-cutting-scientific-safeguards)
7. [Defensive Prior Art & Licensing Notice](#7-defensive-prior-art--licensing-notice)

---

## 1. Baseline Findings That Motivate Future Work

The frozen v2 benchmark compares TorCast polygons with **NWS Initial (Audited)**, the first-issued `TO.W` polygons, so that initial warnings are compared with initial warnings. All statistical tests use centered two-sided paired day-block bootstrap resampling (*B* = 5,000).

| Cohort | System | POD | EF2+ | FAR | CSI (rate) | Median lead | Median initial area | Warned area-time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 2 OOS outbreaks** (2024–2025, 15 d, 205 tor, 30 EF2+) | NWS Initial (Audited) | 82.0% | 29/30 | 58.2% | 0.383 | 17.0 min | 1,076 km² | 274,214 km²·hr |
| | Model A (`7D_Fus_EWMA_Uncon`) | 78.5% | 29/30 | 53.9% | 0.410 | 24.5 min | 513 km² | 621,077 km²·hr |
| | Model B (`P8A_WinFr14_Uncon`) | 74.2% | 28/30 | 52.0% | 0.411 | 24.2 min | 514 km² | 569,506 km²·hr |
| **Tier 3 marginal/mixed days** (2025–2026, 43 d, 101 tor, 4 EF2+) | NWS Initial (Audited) | 69.3% | 4/4 | 65.1% | 0.303 | 15.0 min | 794 km² | 79,748 km²·hr |
| | Model A (`7D_Fus_EWMA_Uncon`) | 55.5% | 4/4 | 71.3% | 0.233 | 15.2 min | 450 km² | 164,983 km²·hr |
| | Model B (`P8A_WinFr14_Uncon`) | 49.5% | 3/4 | 67.4% | 0.244 | 14.0 min | 449 km² | 119,957 km²·hr |
| **Combined OOS** (2024–2026, 58 d, 306 tor, 34 EF2+) | NWS Initial (Audited) | 77.8% | 33/34 | 60.3% | 0.357 | 17.0 min | 992 km² | 353,962 km²·hr |
| | Model A (`7D_Fus_EWMA_Uncon`) | 70.9% | 33/34 | 60.1% | 0.343 | 21.7 min | 500 km² | 786,060 km²·hr |
| | Model B (`P8A_WinFr14_Uncon`) | 66.0% | 31/34 | 56.7% | 0.354 | 21.9 min | 503 km² | 689,463 km²·hr |

*Cohort-status disclosure:* Tier 3 was a sealed confirmatory cohort for Model A. For Model B it is a **now-seen diagnostic cohort**, so Tier 3 results for Model B are hypothesis-generating until they are replicated prospectively.

Four findings set the priorities for the tracks below:

1. **Strong-tornado capture is already complete at EF3+.** Across all ten evaluation years (2017–2026), both Model A and Model B detected **33 of 33 EF3+ tornadoes (100%)**. NWS Initial detected 32 of 33.
2. **The remaining misses are overwhelmingly weak and brief.** On Combined OOS (306 tornadoes), **98.9%** of Model A misses (88 of 89) and **97.1%** of Model B misses (101 of 104) were `EFU`, `EF0`, or `EF1` tornadoes. The finalized missed tracks have a median size of **2.70 mi × 150 yd** for both models (*n* = 51 for Model A, *n* = 61 for Model B). The 91 preliminary 2026 SPC reports have no finalized length or width, so they are excluded from the path-size medians rather than imputed.
3. **Marginal days are the principal performance gap.** On Tier 3, NWS Initial leads both models on POD, FAR, rate-CSI, and warned area-time. Scan-level discrimination on Tier 3 nevertheless stays high (Model B ROC-AUC `0.9141`, against `0.8714` on Tier 1). At the same time, mean predicted probability is over-estimated by **2.16–2.28×** relative to the Tier 3 base rate (1.16–1.23% predicted against 0.538% observed). This pattern points to probability calibration and training-regime imbalance, not ranking skill, as the limiting factor: 41 of the 54 Tier 1 development days (75.9%) were major outbreaks and 13 (24.1%) were non-tornadic null days, which left marginal, QLCS, and low-tornado days under-represented.
4. **Cumulative warning burden exceeds un-updated initial NWS polygons.** TorCast emits narrower single polygons (about 449–518 km² against 794–1,076 km² for NWS Initial). Persistent active tracks, however, accumulate more `km²·hr` than the un-updated NWS Initial polygons. On Combined OOS the figures are 689,463–786,060 km²·hr against 353,962 km²·hr. Both models remain below the full NWS warning lifecycle, **NWS Union (Audited)**, at 1,298,180 km²·hr.

---

## 2. Research Track 1 — Prospective 2027 Live Shadow A/B Verification

**Objective.** Produce a fully prospective, real-time verification record of Model A, Model B, and official NWS Tornado Warnings over the 2027 severe-weather season, scored only after the ground truth is finalized.

### 2.1 Archival of live snapshots

The live pipeline currently keeps only a short rolling record. `latest_v2.json` is overwritten on every run, and `ab_shadow_log.jsonl` is a rolling ledger capped at 2,880 rows (about 10 days at a 5-minute cadence) that stores per-run counts rather than polygon geometry. Prospective polygon-level verification therefore needs a dedicated archive:

- **Append-only snapshot archive.** Copy each published `latest_v2.json` into a timestamped, immutable object, for example `archive/YYYY/MM/DD/latest_v2_YYYYMMDDTHHMMZ.json`, stored on a separate archive branch or in public object storage. Never rewrite earlier entries.
- **Content addressing.** Record the SHA-256 digest of every archived snapshot in a daily manifest, so that later verification can prove that no snapshot was altered after publication.
- **Completeness ledger.** Log every scheduled run, including failed, partial, or stale-radar runs (for example, when fewer than 8 of 8 radars are online), together with per-radar scan age and end-to-end latency from NEXRAD S3 arrival to polygon publication. Missing runs must be visible as gaps, not silently dropped.
- **Causal integrity.** Archive only information that was available at publication time. Later corrections to NWS polygons or radar files must be stored as separate, timestamped revisions.

### 2.2 Ground truth and scoring protocol

- **Preliminary vs. finalized reports.** Score against SPC preliminary storm reports only for monitoring. Publish headline prospective results only after NCEI *Storm Events Database* tornado tracks are finalized, including path length and width. Preliminary 2026 records show why this matters: they carry EF ratings parsed from survey comments but no finalized `len`/`wid`.
- **Identical matching rules.** Reuse the frozen verification rules in [monograph §3.5](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#35-anti-blip-hysteresis-state-machine-polygon-construction--verification-matching-rules) without modification, and keep both NWS baselines: `NWS_Initial_Audited` for the primary comparison and `NWS_Union_Audited` for the full warning lifecycle.
- **Metrics.** Report POD, EF2+ and EF3+ capture, FAR, rate-CSI and count-CSI, median initial polygon area, warned area-time (`km²·hr`), and episode counts, stratified into outbreak days and marginal/mixed days as in the historical tiers.

### 2.3 Lead-time distributions and warned area-time

- Publish full **lead-time distributions** (not only medians) for each system, separated into pre-touchdown detections and detections after touchdown, and stratified by EF rating and radar range band (`<25 km`, `25–50 km`, `50–100 km`, `≥100 km`).
- Report **warned area-time** alongside single-polygon area, so that the historical trade-off between narrow polygons and persistent tracks is measured prospectively.
- Report Model A / Model B agreement and disagreement rates by radar distance, storm mode, and environmental regime.

### 2.4 Preregistered hypotheses

The prospective season is governed by the four falsifiable hypotheses preregistered in [monograph §6.3](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#63-exact-falsifiable-hypotheses-for-2027-prospective-live-testing):

| Hypothesis | Statement (abridged; see monograph for exact wording) |
|---|---|
| **H1** | On 2027 marginal/Slight-risk days (≤4 confirmed tornadoes), Model B reduces cumulative `km²·hr` by ≥20% relative to Model A at paired day-block bootstrap *p* < 0.05. |
| **H2** | Model A matches or exceeds NWS Initial EF2+ POD within 5 percentage points on 2027 outbreak days and keeps ≥95% EF3+ capture across the season. |
| **H3** | Across prospective 2027 live detections, the absolute Spearman correlation between predicted probability and NLCD 2021 impervious surface stays below 0.05. |
| **H4** | On 2027 outbreak days (≥5 tornadoes), Model B achieves a lower episode FAR than NWS Initial, with median initial polygon area below 60% of NWS Initial. |

### 2.5 Open verification notebooks

Release the archive manifests, scoring code, and reproducible notebooks that regenerate every prospective table and figure from the archived snapshots and finalized NCEI tracks. Each prospective figure should be labeled with its date range and its live or archived status.

---

## 3. Research Track 2 — Marginal-Day & QLCS Weak-Tornado Recall

**Objective.** Improve detection of brief, weak (`EFU`/`EF0`/`EF1`) tornadoes, especially on marginal and mixed-mode days, without giving up the 33/33 EF3+ capture or the low-false-alarm behavior of Model B.

### 3.1 Evidence base

- On Tier 3 marginal/mixed days, Model A detected 56 of 101 tornadoes and Model B detected 50 of 101, against 70 of 101 for NWS Initial. All 45 Model A misses and 50 of 51 Model B misses were `EFU`/`EF0`/`EF1`.
- Across Combined OOS, weak tornadoes account for 98.9% (Model A) and 97.1% (Model B) of misses, with finalized median missed-path size 2.70 mi × 150 yd.
- The monograph identifies two physical contributors ([§6.2](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#62-threats-to-validity--methodological-limitations)): beyond 120 km, radar beams broaden and the lowest beam sits above 1.5 km AGL, which can miss shallow QLCS spin-ups; and localized Cumberland Plateau and Appalachian beam blockage is not modeled beyond valid-pixel masks.
- Documented negative results constrain the design space ([§6.1](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#61-documented-negative-results-phase-8)). Adding linear HRRR variables directly onto fused logits degraded Tier 1 performance (ROC-AUC 0.8708 → 0.8668), and hard two-regime step-cutoff policies underperformed the smooth `P8A_WinFr14` prior.

### 3.2 Dual-polarization feature refinement

The frozen 162-feature tabular set already includes dual-polarization summaries decoded from NEXRAD Level-II Message 31 records (`CC`, `ZDR`, `KDP`): `ZDR` arc descriptors (`zdr_arc_off_km`, `zdr_arc_align`, `zdr_arc_right_align`), `KDP`–`ZDR` separation (`kdp_zdr_sep_km`), low-`CC` areas (`cc_area85_35`, `cc_area80_40`, `cc_area70_45`), and a tornado debris signature score (`tds_score`) with causal 5- and 12-minute trends. The low-tilt Spatial CNN channels also include `CC_low`, `ZDR_low`, and `KDP_low`. The open question is whether these summaries capture the weaker, shorter-lived dual-pol signatures of marginal and QLCS tornadoes. Candidate refinements:

- **`ZDR` arc geometry for weak storms.** Measure arc prominence, length, and orientation relative to storm motion on shallow, low-topped storms, where arcs are often subtle.
- **`KDP` foot / `ZDR` arc separation.** Test separation and its temporal evolution as an inflow and size-sorting indicator in high-shear/low-CAPE environments.
- **Debris-signature (`CC` / TDS) confirmation.** Use co-located low `CC`, low or near-zero `ZDR`, and high reflectivity as a *confirmation* signal. Debris appears at or after tornadogenesis, so it can support ongoing-tornado detection and polygon persistence but cannot by itself supply pre-touchdown lead time. Any evaluation must separate these two roles.
- **Quality control.** Mask dual-pol gates affected by non-meteorological echoes, partial beam filling, and melting-layer contamination before computing signatures.

### 3.3 MRMS low-level azimuthal shear

The frozen model computes azimuthal shear from single-radar Level-II velocities (`az_sh_max`, `az_sh_tight_max`, `az_sh_p95`, and related features). Multi-Radar Multi-Sensor (MRMS) low-level (0–2 km AGL) azimuthal shear (`AzShear`) merges the lowest available tilts from neighboring radars. It is a candidate complement where a single radar's beam is high or blocked, and the repository already contains an initial MRMS baseline in [`v2/phase1_mrms/`](v2/phase1_mrms/). Proposed work:

- Associate MRMS 0–2 km `AzShear` (instantaneous and short-window maximum swaths) with tracked storm objects, using only products available before each scoring time.
- Quantify incremental skill specifically for QLCS mesovortices and for storms beyond 100 km from the nearest radar.
- Audit MRMS latency so that any live use respects the 5-minute cadence and the zero-future-leakage rules in [monograph §2.4](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#24-strict-zero-future-leakage-causal-audit).

### 3.4 Storm-mode conditioning

The frozen feature set contains no explicit storm-mode label. Tornado processes differ across discrete supercells, QLCS mesovortices, and tropical or miniature supercells, so a single decision surface may be poorly matched to any one mode. Proposed work:

- Derive causal, radar-only storm-mode descriptors, such as linearity and aspect ratio of the reflectivity field, the position of rotation relative to the leading convective line, and cell isolation.
- Use mode as a conditioning variable through smooth, mode-dependent calibration or mixture-of-experts heads. Prefer smooth conditioning, because hard regime switching underperformed in Phase 8.
- Report recall and FAR by mode, so that gains on QLCS days are not hidden by outbreak-day averages.

### 3.5 Inflow-layer thermodynamic structure

The frozen HRRR features describe storm-local means and maxima (for example `h_lcl_min`, `s5_srh05_mean`, `h_stp_max`) and storm-minus-inflow profiles. Proposed extensions target the spatial structure of the near-storm inflow layer:

- Horizontal gradients of low-level moisture, LCL height, and 0–500 m SRH across the inflow sector, and their position relative to boundaries.
- Boundary and airmass-discontinuity proximity derived from HRRR surface fields.
- Because direct linear addition of HRRR variables degraded Tier 1 results, new thermodynamic features should enter through the tabular backbone or through smooth calibration, and must be tested with nested leave-one-year-out validation.

### 3.6 Training-regime balance and a pristine holdout

Following [monograph §7.2](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#72-phase-9-research-roadmap):

1. Add 25–40 historical 2017–2023 marginal, QLCS, and low-tornado days strictly inside Tier 1.
2. Refit the tabular ensemble, Spatial CNN, and causal prior jointly inside nested 7-fold leave-one-year-out validation.
3. Preregister an untouched **Tier 4** holdout, disjoint from Tiers 2 and 3, with a hash-locked manifest published before unblinding. The prospective 2027 archive from Track 1 is a natural candidate.

Any candidate improvement must be reported with the full missed-tornado audit: EF rating, path length, and path width of every missed tornado, with preliminary reports disclosed separately.

---

## 4. Research Track 3 — Multi-State WSR-88D Domain Expansion & Terrain Generalization

**Objective.** Test whether the frozen storm-scale architecture generalizes beyond the eight MS/AL/TN radars, while keeping the physical-only input policy and the zero-urban-bias guarantee.

### 4.1 Candidate expansion domains

| Domain | Example neighboring states | Scientific interest |
|---|---|---|
| Dixie Alley extensions | Louisiana, Georgia | Continuation of the MS/AL convective regimes; Gulf Coast landfalling-tropical tornado environments |
| Mid-South and Ohio Valley | Arkansas, Kentucky, Missouri | QLCS and cool-season events; varied terrain from the Ozarks to the western Appalachians |
| Central and Southern Great Plains | For example Oklahoma, Kansas, Texas | Classic discrete-supercell regimes that contrast with the Southeast |

Each new domain needs its own radar list, projection checks (the current domain uses EPSG:5070 Albers Equal Area), and NWS `TO.W` archive coverage from the Iowa Environmental Mesonet (IEM) or an equivalent public source.

### 4.2 Transfer protocols

- **Zero-shot transfer.** Apply the frozen MS/AL/TN weights unchanged to a new domain, and report the result as a pure generalization test.
- **Regional refit.** Refit on the new domain's own development years with the same nested leave-one-year-out design, and compare against zero-shot transfer.
- **Baselines.** Score every domain against that domain's own NWS Initial and NWS Union polygons under identical matching rules.

### 4.3 Terrain generalization

Terrain enters the frozen tabular model through a single static elevation feature, `ter_elev_here`. Terrain also affects radar coverage through beam blockage. Proposed work:

- Add causal, storm-relative terrain descriptors from the Copernicus DEM GLO-90, such as local relief, slope orientation relative to storm motion, and elevation change along the inflow path. Keep them strictly physical and static.
- Model radar beam blockage explicitly with terrain-derived blockage fractions for each radar and tilt, rather than relying only on valid-pixel masks.
- Test whether terrain descriptors help or hurt, and publish negative results with the same prominence as positive ones.

### 4.4 Preserving zero urban bias

TorCast excludes SPC outlooks and watches, NWS warnings and statements, spotter reports, population rasters, and land-cover rasters from all model inputs. The post-hoc audit against USGS NLCD 2021 impervious surface, covering all 58 out-of-sample days (*n* = 543,131 scans), found:

| Audit metric | Spearman ρ | *p*-value |
|---|---:|---:|
| Fused probability vs. NLCD impervious % | **−0.0029** | 0.033 |
| Model A detection POD vs. NLCD impervious % | +0.0517 | 0.368 |
| NWS Initial detection POD vs. NLCD impervious % | +0.0731 | 0.202 |

With *n* = 543,131, a practically zero effect reaches nominal significance, so the interpretation rests on effect size: ρ² = 8.4×10⁻⁶. Every new domain should repeat this NLCD audit, keep NLCD strictly audit-only, and apply the preregistered criterion |ρ| < 0.05 from H3.

---

## 5. Research Track 4 — Open-Science Reproducibility, Probabilistic Calibration & Community Interfaces

### 5.1 Probabilistic calibration

- **Reliability diagrams at multiple thresholds.** Publish reliability curves and expected calibration error for both heads at several probability bins, separately for outbreak and marginal cohorts, to show where the Tier 3 over-prediction (2.16–2.28×) arises.
- **Smooth recalibration.** Evaluate smooth, monotone calibration fitted only within development folds. Phase 8 found that hard regime cutoffs underperformed the smooth prior.
- **Sharpness and skill decomposition.** Report Brier score decompositions (reliability, resolution, uncertainty) alongside ROC-AUC and PR-AUC.

### 5.2 Ensemble uncertainty quantification

- Quantify predictive spread across the tabular learners (LightGBM and XGBoost), the two CNN seeds, and the four test-time rotations, and test whether spread predicts error.
- Explore day-block bootstrap or conformal prediction intervals around polygon-level probabilities, with coverage verified on held-out days.

### 5.3 Community research feeds

- The public API already serves GeoJSON polygons at [`/api/torcast/polygons`](https://vectorworx.io/api/torcast/polygons?model=all) and point queries at [`/api/torcast/point`](https://vectorworx.io/api/torcast/point?lat=35.090&lon=-86.472). Future work may add archived GeoJSON snapshots keyed by issuance time for reproducible replay.
- A Common Alerting Protocol (CAP)-style *research* feed could make TorCast outputs easy to load into research GIS tools. Any such feed must carry explicit non-operational labeling, must not use official NWS event codes or identifiers in a way that could be mistaken for an official alert, and must link to official NWS sources.

### 5.4 Reproducibility and contribution guidelines

- **Reproduce before extending.** Verify the frozen manifests by SHA-256 (see [monograph Chapter 8](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#chapter-8--reproducibility-cryptographic-checksums--open-science-licensing)) and rerun [`v2/phase8/compute_missed_tornado_sizes.py`](v2/phase8/compute_missed_tornado_sizes.py) before proposing changes.
- **Keep the frozen models frozen.** Propose new configurations under new identifiers. Do not overwrite `7D_Fus_EWMA_Uncon`, `P8A_WinFr14_Uncon`, or their manifests, so that the prospective A/B record stays unconfounded.
- **Report completely.** Include confidence intervals, bootstrap settings, cohort-status disclosures (sealed, now-seen, or prospective), preliminary-report handling, and the missed-tornado EF and size audit.
- **Protect secrets.** Never commit API keys, passwords, tokens, or private notification-topic URLs.
- **Licensing of contributions.** Contributions are accepted under the repository licenses: **MIT** for source code and **CC-BY-4.0** for documentation, trained weights, manifests, metrics, and figures.

---

## 6. Cross-Cutting Scientific Safeguards

Every track above is expected to follow the governance established in the monograph:

1. **Strict causality.** Use only data available at or before each scoring time, following the zero-future-leakage audit in [§2.4](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#24-strict-zero-future-leakage-causal-audit).
2. **Physical-only inputs.** Do not use human-issued outlooks, watches, warnings, spotter reports, population, or land cover as predictors.
3. **Holdout integrity.** Hash-lock evaluation manifests before unblinding, and label now-seen cohorts as diagnostic.
4. **Paired, day-blocked inference.** Use paired day-block bootstrap confidence intervals, and interpret uncorrected *p*-values with the multiple-testing caveat in [§6.2](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#62-threats-to-validity--methodological-limitations).
5. **Transparent ground truth.** Keep finalized and preliminary tornado records separate, and never impute missing path dimensions.
6. **Fair baselines.** Compare against both NWS Initial and NWS Union polygons.

---

## 7. Defensive Prior Art & Licensing Notice

This roadmap, together with the research designs, feature definitions, evaluation protocols, archival specifications, and verification criteria it describes, is **intentionally published openly** as an enabling defensive prior-art disclosure under 35 U.S.C. § 102(a)(1), European Patent Convention Article 54, and equivalent international patent statutes. It supplements the dedication in the [research monograph](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md#explicit-defensive-prior-art-dedication). By placing these technical designs on the public, timestamped record, the TorCast Open-Science Project intends that they remain **free for all** to study, reproduce, modify, and extend, and that no party be able to obtain exclusive patent rights over them.

- **Source code:** [MIT License](LICENSE)
- **This document, the manuscript, trained weights, manifests, metrics, and figures:** [CC-BY-4.0](LICENSE-WEIGHTS.md)
- **Underlying public datasets:** NOAA/NWS/SPC archives, Unidata NEXRAD Level-II, NOAA HRRR, NOAA MRMS, Iowa Environmental Mesonet (IEM), USGS NLCD 2021 (audit only), and Copernicus DEM GLO-90.

**Citation:**
> Dotson, R. (2026). *TorCast Research Roadmap: Open Directions for Future Work.* TorCast Open-Science Project, December 26, 2026. `https://github.com/ReggieDotson/TorCast/blob/main/ROADMAP.md`

Copyright © 2026 Reggie Dotson and TorCast Contributors.
