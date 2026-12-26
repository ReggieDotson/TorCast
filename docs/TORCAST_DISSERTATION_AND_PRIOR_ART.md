# TorCast: Open-Source, Zero-Urban-Bias Multi-Modal Tornado Nowcasting (v1 & v2, Phases 1–8)

## A Research Monograph and Enabling Defensive Prior-Art Technical Disclosure

---

**Document Type:** Open-Science Research Monograph & Enabling Defensive Prior-Art Publication (35 U.S.C. § 102(a)(1); EPC Art. 54)  
**Publication Date:** December 26, 2026  
**Author:** Reggie Dotson — TorCast Open-Science Project  
**Repository:** [https://github.com/ReggieDotson/TorCast](https://github.com/ReggieDotson/TorCast)  
**Live Operational Research Feed (v1):** [https://vectorworx.io/torcast](https://vectorworx.io/torcast) · [https://vectorworx.io/torcast/live](https://vectorworx.io/torcast/live)  
**Status update (December 26, 2026):** TorCast v1 (the 30-minute regional grid feed) is **retired**. The live product is now the **5-minute NEXRAD TorCast v2 Dual-Model A/B pipeline** at [https://vectorworx.io/torcast/live](https://vectorworx.io/torcast/live), published every 5 minutes by `.github/workflows/live-torcast-v2.yml` and served through the public API at [https://vectorworx.io/api/torcast](https://vectorworx.io/api/torcast). References below to v1 running live (§3.6, §7.1) describe the deployment state at the time of writing and are retained for the historical record.  
**Licensing:** **MIT License** (all source code) · **CC-BY-4.0** (this manuscript, trained model weights, manifests, results, and figures)  
**Geographic Study Domain:** Mississippi, Alabama, and Tennessee (EPSG:5070 Albers Equal Area)  
**Temporal Archive:** 2015–2023 development / training · 2024–2025 out-of-sample outbreaks · 2025–2026 marginal/mixed cohort

> **Experimental Research & Life-Safety Disclaimer**  
> TorCast is an independent, open-source scientific research project. It is **not** an official NOAA, National Weather Service (NWS), or Storm Prediction Center (SPC) forecast, watch, or warning system and must **never** be used as a substitute for official warnings or emergency management instructions. For all life-safety decisions, always consult [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

---

## Explicit Defensive Prior-Art Dedication

This monograph, together with all companion source code, mathematical specifications, neural-network architectures, feature definitions, trained model weights, cryptographic hash manifests, verification scripts, and empirical results published in `ReggieDotson/TorCast` as of **December 26, 2026**, is **intentionally placed into the public domain / open-source ecosystem** as an **enabling defensive prior-art publication** under 35 U.S.C. § 102(a)(1), European Patent Convention Article 54, and equivalent international patent statutes.

By publishing complete algorithmic details, exact tensor layouts, normalization procedures, closed-form fusion and calibration equations, anti-blip hysteresis state-machine parameters, storm-following warning-cone geometry rules, dynamic SVS-style episode-merging logic, dual-model shadow A/B testing architecture, and verified reference weights under permissive open-source licenses (**MIT** for code; **CC-BY-4.0** for weights, data tables, figures, and manuscript), the author establishes that the methods described herein are **free for all humanity** to study, reproduce, modify, deploy, and improve—preventing any commercial entity from obtaining exclusive patent monopolies over these storm-scale tornado nowcasting techniques.

---

## Plain-English Executive Summary (For Laypersons & Emergency Managers)

Every year across Mississippi, Alabama, and Tennessee, tornadoes strike rural towns as often as major cities. Official NWS tornado warnings save countless lives, but they carry two persistent operational challenges: (1) large initial warning polygons (**979–1,076 km²** median, roughly 380–415 sq mi) that often alert entire multi-county blocks even when the tornado track is a few hundred yards wide, and (2) uneven human spotter/camera density between metropolitan corridors and rural counties.

**TorCast** evaluates a focused scientific question: *How close can a 100% automated, zero-urban-bias machine-learning system—using exclusively free public radar, high-resolution weather models, satellite lightning, and terrain—come to official human-issued NWS initial tornado warnings when verified under strict real-time causal rules?*

Across **10 years of data**, **112 storm days** (54 Tier 1 development + 15 Tier 2 out-of-sample outbreaks + 43 Tier 3 marginal/mixed days), **1,102,143 tracked storm-object scans** (559,012 Tier 1 + 543,131 combined Tier 2/3), and **962 covered tornadoes (169 EF2+)**, the verified findings are strictly balanced:

- **Where TorCast leads or matches NWS Initial (major outbreak days, Tier 2, 2024–2025, 15 days, 205 tornadoes, 30 EF2+):**
  - `7D_Fus_EWMA_Uncon` (Model A — High-Recall): **CSI_r = 0.4095 vs. 0.3831** (Δ = +0.0265, *p* = 0.2396; count-CSI **0.5095 vs. 0.4190**, ***p* = 0.0018**), identical **EF2+ POD (29/30 = 96.7%)**, **+7.5 min median pre-touchdown lead (24.5 vs. 17.0 min)**, lower FAR (**53.9% vs. 58.2%**, *p* = 0.0774), and **52% smaller median initial cone area (512 vs. 1,076 km²)**.
  - `P8A_WinFr14_Uncon` (Model B — Low-False-Alarm): **CSI_r = 0.4109 vs. 0.3831** (Δ = +0.0278, *p* = 0.2976), **statistically significantly lower false alarms than NWS Initial (52.0% vs. 58.2%, Δ = −0.0612, *p* = 0.0340 centered bootstrap; *p* = 0.0532 percentile)**, **+7.2 min lead (24.2 vs. 17.0 min)**, and **514 km²** median cone area, with the tradeoff of 1 fewer EF2 caught (28/30 = 93.3%).
- **Where NWS clearly still leads (marginal/mixed days, Tier 3, 2025–2026, 43 days, 101 tornadoes, 4 EF2+; and full warning lifecycle):**
  - On marginal days, **NWS Initial leads decisively**: **CSI_r = 0.3025 vs. 0.2332** (`7D`) and **0.2444** (`P8A`), with higher POD (**69.3% vs. 55.4% / 49.5%**) and lower cumulative `km²·hr` (**79,748 vs. 164,983 / 119,957**).
  - Across **all 58 combined out-of-sample days (306 tornadoes, 34 EF2+)**, **`NWS_Union_Audited`** (full updated warning lifecycle including SVS extensions and human spotter/TDS confirmations) remains the operational gold standard (**CSI_r = 0.4305**, **83.7% POD**, **34/34 = 100% EF2+**, **53.0% FAR**).
  - Relative to **`NWS_Initial_Audited`** on Combined 58-day OOS, `P8A_WinFr14_Uncon` is statistically indistinguishable on rate-CSI (**0.3538 vs. 0.3570**, Δ = −0.0032, *p* = 0.9220), has lower FAR (**56.7% vs. 60.3%**), longer lead (**21.9 vs. 17.0 min**), and half the median cone area (**503 vs. 992 km²**), though lower all-tornado POD (**66.0% vs. 77.8%**, *p* = 0.0106) and higher cumulative `km²·hr` (**689,463 vs. 353,962**, *p* = 0.0058).
- **Exact sizes of missed tornadoes:**
  - Across **all 33 EF3 and EF4+ tornadoes** in Tiers 1–3 combined (18 EF3 + 6 EF4+ Tier 1; 8 EF3 Tier 2; 1 EF3 Tier 3), **both `7D` and `P8A` caught 33/33 (100.0%)**.
  - On Combined 58-day OOS (306 tornadoes), **88/89 (98.9%)** of `7D` misses and **101/104 (97.1%)** of `P8A` misses were weak/brief **EFU, EF0, or EF1** tornadoes (median finalized path **2.70 mi × 150 yd**).
- **Zero urban bias verified out-of-sample:** Across **543,131 storm-object scans**, TorCast fused probability exhibits essentially zero correlation with post-hoc NLCD 2021 impervious surface (**Spearman ρ = −0.0029**, *p* = 0.033).

---

## Table of Contents

1. [Chapter 1 — Scientific Problem, Operational Motivation, & Equity](#chapter-1--scientific-problem-operational-motivation--equity)
2. [Chapter 2 — Multi-Modal Data Engineering, Holdout Integrity & Causal Governance](#chapter-2--multi-modal-data-engineering-holdout-integrity--causal-governance)
3. [Chapter 3 — Enabling Technical Architecture & Mathematical Formulation](#chapter-3--enabling-technical-architecture--mathematical-formulation)
4. [Chapter 4 — Experimental Verification Against Official NWS Warnings (Phases 1–8)](#chapter-4--experimental-verification-against-official-nws-warnings)
5. [Chapter 5 — Forensic Analysis of Missed Tornadoes (EF Rating & Physical Size Breakdown)](#chapter-5--forensic-analysis-of-missed-tornadoes)
6. [Chapter 6 — Negative Results, Threats to Validity, Limitations & Falsifiability](#chapter-6--negative-results-threats-to-validity-limitations--falsifiability)
7. [Chapter 7 — Dual-Model Live Shadow A/B Testing Architecture & Phase 9 Roadmap](#chapter-7--dual-model-live-shadow-ab-testing-architecture--phase-9-roadmap)
8. [Chapter 8 — Reproducibility, Cryptographic Checksums & Open-Science Licensing](#chapter-8--reproducibility-cryptographic-checksums--open-science-licensing)

---

## Chapter 1 — Scientific Problem, Operational Motivation, & Equity

### 1.1 The Mid-South Operational Warning Challenge

Tornadoes in Mississippi, Alabama, and Tennessee frequently form under conditions that degrade human spotter confirmation and challenge single-tilt radar interpretation: nocturnal boundary-layer regimes, high-precipitation (HP) rain-wrapped supercells, high-shear/low-CAPE (HSLC) quasi-linear convective systems (QLCS), and rolling/forested terrain spanning the Mississippi Alluvial Plain, Appalachian foothills, and Cumberland Plateau.

To protect life and property amid motion and storm-evolution uncertainty, official NWS **initial `TO.W` warning polygons** cover broad swaths—median initial polygon area in our audited archive is **979 km²** (Tier 1), **1,076 km²** (Tier 2), and **794 km²** (Tier 3). Because actual tornado paths are orders of magnitude narrower (median EF1 width is **175 yd**, EF2 is **475 yd**), broad warnings impose substantial shelter-in-place disruption and warning fatigue on unthreatened communities.

### 1.2 Fair NWS Baseline Disclosure (`NWS_Initial_Audited` vs. `NWS_Union_Audited`)

A scientifically defensible comparison must **never** conflate static initial human polygons with dynamically updated storm-tracking systems, nor cherry-pick only the weaker baseline. Therefore, every verification table reports **two distinct official NWS baselines** scored under the exact same causal touchdown-point evaluator:

1. **`NWS_Initial_Audited`:** Each official `TO.W` episode's **original issuance polygon** over `[ts_init_issue, ts_init_expire]`. This measures the NWS's *first warning* without credit for subsequent updates, and is the primary apples-to-apples benchmark for first-alert cone area, initial lead time, and false-alarm rate.
2. **`NWS_Union_Audited`:** The **full operational NWS warning lifecycle**, incorporating all Severe Weather Statement (`SVS`) polygon updates, extensions, cancellations, human spotter confirmations, law-enforcement reports, and radar-confirmed TDS upgrades—evaluated causally without retroactive lead credit (Phase 7A fix).

TorCast v2 **does not beat `NWS_Union_Audited`** on overall CSI, POD, or EF2+ recall. It demonstrates competitive/favorable first-alert efficiency against `NWS_Initial_Audited` specifically on outbreak-dense days, while lagging NWS on marginal/mixed days.

### 1.3 Zero-Urban-Bias Equity Principle & Post-Hoc NLCD Audit

Machine-learning systems trained on human-issued warning polygons, crowd-sourced social-media reports, or mobile sightings can inherit urban reporting-density biases. TorCast strictly excludes SPC outlooks, SPC watches, NWS warnings/SVSs, spotter reports, population rasters, and land-cover rasters from all model inputs.

Out-of-sample detections across **all 58 Tier 2 + Tier 3 days (*n* = 543,131 scans, 306 covered tornadoes, 483 NWS episodes)** were audited strictly post-hoc against **USGS NLCD 2021 Impervious Surface (%)**:

| Audit Metric | Spearman ρ | *p*-value | Mean Impervious % (Hit / Miss) | Sample *n* |
|---|---:|---:|---|---:|
| `torcast_p_fus` vs. NLCD impervious % | **−0.0029** | 0.033 | — | 543,131 scans |
| `torcast_fire` vs. NLCD impervious % | **−0.0070** | <0.0001 | — | 543,131 scans |
| `y_any30` (true tornado label) vs. NLCD % | **−0.0066** | <0.0001 | — | 543,131 scans |
| TorCast `7D_Fus_Uncon` POD vs. NLCD % | **+0.0517** | 0.3676 | **2.60% / 2.64%** | 306 tornadoes |
| NWS Initial POD vs. NLCD % | **+0.0731** | 0.2023 | **2.82% / 1.88%** | 306 tornadoes |
| NWS Initial episode verification vs. NLCD % | **+0.0652** | 0.1523 | — | 483 episodes |

*Interpretation note:* With *n* = 543,131, even an effect size of practically zero (|ρ| = 0.0029) achieves nominal *p* = 0.033 due to sample power. The scientific takeaway is **effect magnitude**: TorCast scores explain less than **0.001%** of rank variance in urban imperviousness (ρ² = 8.4×10⁻⁶), and mean imperviousness at hit vs. miss tornadoes differs by only **0.04 percentage points** (2.60% vs. 2.64%). Note also that neither TorCast nor NWS shows a statistically significant POD-vs-urban correlation (*p* = 0.3676 vs. 0.2023 at *n* = 306).

---

## Chapter 2 — Multi-Modal Data Engineering, Holdout Integrity & Causal Governance

### 2.1 Spatial Domain & Projection

All storm tracking, radar patches, warning cones, tornado tracks, and area integrals operate in **NAD83 / Conus Albers Equal Area (EPSG:5070)** over **Mississippi, Alabama, and Tennessee**. Coverage rings span **15–150 km range** from WSR-88D sites serving MS/AL/TN (including KGWX, KDGX, KBMX, KMXX, KNQA, KHTX, KMOB, KMRX, KOHX, KPAH, KFFC, KLZK, KLCH, KLIX), intersected with the MS/AL/TN union polygon.

### 2.2 Three-Tier Chronological Archive & Explicit Holdout Integrity Disclosure

To withstand rigorous peer review against hidden data leakage, **every cohort's exact epistemic status is disclosed explicitly**:

| Cohort | Years | Epistemic Status (Phase 7E / Phase 8) | UTC Days | Radar Windows | Storm Objects | Covered Tornadoes | EF2+ | Base Rate (`y_any30`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 1 (Dev)** | 2017–2023 | **Training & Nested 7-fold LOYO.** All weights, CNN stats, fusion logits, `P8A` prior & thresholds fit *strictly* here. | **54** (41 outbreak, 13 null `spc=0`) | 138 (137 non-empty) | **559,012** (92,128 tracks) | **656** | **135** | **3.564%** (19,925 pos) |
| **Tier 2 (OOS Outbreaks)** | 2024–2025 | **Strictly Out-of-Sample Outbreaks.** Zero retraining, zero feature selection, zero threshold tuning. | **15** | 45 | 229,254 | **205** | **30** | **2.934%** |
| **Tier 3 (Marginal/Mixed)** | 2025–2026 | **Phase 7E:** Sealed untouched confirmatory test (outcome- & warning-blind HRRR F00 REFC selection). **Phase 8:** ***Now-seen diagnostic cohort*** (unlocked in Phase 7E; zero Phase 8 tuning on Tier 3, *but* Phase 8 design motivation was informed by Phase 7E's finding). | **43** | 159 (158 extracted) | **313,877** (61,147 tracks) | **101** | **4** | **0.538%** |
| **Combined OOS** | 2024–2026 | Pooled deduplicated Tier 2 + Tier 3 (2024 from Tier 2 + 2025–2026 from Tier 3). | **58** | 204 | **543,131** | **306** | **34** | **1.549%** |

> **Critical Peer-Review Integrity Statement:** Because Tier 3 was unblinded in Phase 7E prior to Phase 8, **Phase 8 Tier 3 metrics cannot be claimed as a pristine confirmatory test**, even though Phase 8 coefficients were fit solely on Tier 1 (zero Tier 2/3 rows in training). True prospective blind validation of **`P8A_WinFr14_Uncon`** and the **Dual-Model Live Shadow A/B Architecture** will come exclusively from **live 2027 prospective shadow testing** (and a freshly locked, untouched **Tier 4** cohort in Phase 9).

### 2.3 Finalized vs. Preliminary 2026 SPC Ground-Truth Provenance

| Archive Segment | Source File | Total Tornadoes in Covered Cohorts | EF Ratings Source | Finalized `len` (mi) & `wid` (yd) Available? |
|---|---|---:|---|---|
| Tier 1 (2017–2023) | `spc_tier1_2017_2023.parquet` (from NOAA `1950-2025_actual_tornadoes.csv`) | **656** | Finalized SPC / NWS Storm Data | **656 / 656 (100%)** |
| Tier 2 (2024–2025) | `spc_official_2024_2025.parquet` (from NOAA `1950-2025_actual_tornadoes.csv`) | **205** | Finalized SPC / NWS Storm Data | **205 / 205 (100%)** |
| Tier 3 — 2025 subset | Joined by `tor_id` to `spc_official_2024_2025.parquet` | **10** | Finalized SPC / NWS Storm Data | **10 / 10 (100%)** |
| Tier 3 — 2026 subset | Official SPC filtered daily storm reports (`filtered_torn.csv`) | **91** | Preliminary EF ratings parsed from NWS survey comments | **0 / 91 (0%) — Excluded from median/IQR; never imputed** |

### 2.4 Strict Zero-Future-Leakage Causal Audit

Every feature at inference timestamp *t* satisfies backward causality:
- `mid_age_s = cut_ts − mid_ts ≥ 0` (no intra-volume lookahead to later high-elevation sweeps).
- `dp_age_s = cut_ts − dp_ts ≥ 0`.
- `age_min ≥ 0` along causal `track_id`.
- `w_fr14_1h(t)` inspects strictly `[t − 3600 s, t]` within the same radar window.
- `causal_ewma` runs strictly forward in time per `fused_track_id`.

Verified audit counts:
- **Tier 1 (559,012 objects, 8,954 volumes):** `mid_age_s < 0: 0`, `dp_age_s < 0: 0`, `mid_ts > cut_ts: 0`, `dp_ts > cut_ts: 0`, bad patch files: `0`, `mid_age_s = NaN: 1,960 (0.35%)`. MESO-SAILS cuts per volume: `{1: 1312, 2: 2296, 3: 5074, 4: 272}` (**85.3%** ≥2 cuts, **59.7%** ≥3 cuts).
- **Tier 3 (313,877 objects, 61,147 tracks):** `mid_age_s < 0: 0`, `dp_age_s < 0: 0`, `age_min < 0: 0`, bad patch files: `0`.

---

## Chapter 3 — Enabling Technical Architecture & Mathematical Formulation

*Self-contained technical specification for complete reproducibility and defensive prior-art enablement.*

### 3.1 Storm-Object Extraction & Close-Range NEXRAD Mid-Level Beam-Gap Fix

NEXRAD Level-II Archive-II volumes are decoded directly from Message 31 records (`REF`, `VEL`, `CC`, `ZDR`, `KDP`, `SW`), with MESO-SAILS low-level cut deduplication (`sails_dt ≥ 90.0 s`, `max_cuts = 4`).

- **Legacy defect (Phase 1–6):** Enforcing `max_elev = 2.7°` capped the radar beam below **2.4 km AGL** inside `r < 50 km`, missing the 3–6 km AGL mid-level mesocyclone near every WSR-88D site.
- **Physics fix (Phase 7B–7E):** Raising `max_elev` from **2.7° → 14.0°** restores causal 3–6 km AGL sampling down to `15 km` range:
  - Inside 25 km (*n* = 43,678 objects): median `mid_ht_km = 3.64 km` (IQR 3.29–4.00 km; 82.7% in 3–5 km; median elevation 12.35°; **99.2%** above old 2.7° cap).
  - Controlled original 21-day `<50 km` POD jump: **24/59 = 40.7% → 40/59 = 67.8%** (+27.1 pp, P6Fixed); **42.4% → 64.4%** (+22.0 pp, C0).
- **Binary target:** `y_any30 = 1` iff a verified tornado occurs in the downstream causal association window over `[t, t + 1800 s]`.

### 3.2 162-Feature Tabular Physics Ensemble (LightGBM + XGBoost)

Exploratory Phase 6 evaluated up to 643 engineered features; after the Phase 7A leakage audit, the frozen **Phase 7B/7D tabular pipeline** (`tabular_features_v7d.json`) uses **162 strictly causal features** (142 shared legacy + 20 Phase 7B close-range/MESO-SAILS extras):

- Kinematics/geometry (`dist_km`, `beam_ht_km`, `mid_ht_km`, `nyq_ms`, storm motion);
- Rotation & azimuthal shear (`v_rot`, `v_rot_cyc`, `is_cyc_orient`, `dv_box`, `dv_g2g`, `dv_2az`, `dv_4az`, `couplet_diam_km`, `az_sh_max`, `az_sh_tight_max`, `az_sh_p95`, `az_sh_mean`, `az_sh_anti`, `area_sh4`, `area_sh8`, `area_sht10`);
- Dual-pol microphysics (`CC`, `ZDR`, `KDP` quantiles & TDS co-location);
- Causal 3–6 km AGL mid-level structure & vertical continuity;
- Causal storm-local HRRR thermodynamics/kinematics (nearest prior hourly analysis).

The frozen tabular output averages equal **0.5 / 0.5** predictions from LightGBM (`tabular_lgb_tier1_v7d.txt`) and XGBoost (`tabular_xgb_tier1_v7d.json`), trained strictly on Tier 1 (**559,012 rows, 19,925 positives**, zero outer-fold early stopping in nested LOYO):

$$p_{\text{tab}}(x) = 0.5 \cdot p_{\text{LGB}}(x) + 0.5 \cdot p_{\text{XGB}}(x)$$

### 3.3 18-Channel Masked Multi-Tilt 24×24 Spatial Radar CNN (51,697 Parameters)

Each storm object carries a quantized `int8` radar patch of shape `(9, 24, 24)` (~1 km/pixel, sentinel `-128` for missing gates) covering:

- Low tilt (~0.5°): `REF_low`, `VEL_low`, `AZSHR_low`, `CC_low`, `ZDR_low`, `KDP_low`
- Causal 3–6 km AGL mid tilt: `REF_mid`, `VEL_mid`, `AZSHR_mid`

Nine explicit binary valid-pixel masks stack alongside the 9 standardized channels to form an `(18, 24, 24)` input tensor. Channel mean μ_c and standard deviation σ_c are computed **strictly over valid (`q ≠ -128`) training-fold pixels**:

$$m_c = \mathbb{I}[q_c \neq -128], \qquad \tilde{x}_c = m_c \cdot \left(\frac{\text{float}(q_c) - \mu_c}{\max(\sigma_c, 1.0)} + \epsilon_c\right), \quad \epsilon_c \sim \mathcal{N}(0, 0.05^2)\text{ (train only)}$$

**Exact Architecture (`TorCastSpatialCNN`, 51,697 trainable parameters):**
```text
Block 1: Conv2d(18→24, 3×3, pad=1, bias=False) → GroupNorm(6, 24) → SiLU
         Conv2d(24→24, 3×3, pad=1, bias=False) → GroupNorm(6, 24) → SiLU
         Dropout2d(0.10) → MaxPool2d(2)                  # 24×24 → 12×12
Block 2: Conv2d(24→36, 3×3, pad=1, bias=False) → GroupNorm(6, 36) → SiLU
         Conv2d(36→36, 3×3, pad=1, bias=False) → GroupNorm(6, 36) → SiLU
         Dropout2d(0.15) → MaxPool2d(2)                  # 12×12 → 6×6
Block 3: Conv2d(36→48, 3×3, pad=1, bias=False) → GroupNorm(8, 48) → SiLU
         Dropout2d(0.20)                                 # 6×6
Multi-Scale Pool: concat([GAP(h), GMP(h), mean(h[:, :, 2:4, 2:4])]) → 144 dims
Head:    LayerNorm(144) → Dropout(0.35) → Linear(144→48) → SiLU → Dropout(0.25) → Linear(48→1)
```

**Training & Exact Bayes Prior Calibration:**
- Subsampled negatives per epoch: `n_neg_sub = min(n_neg_tot, 3 · n_pos)`, uniformly resampled each epoch.
- Exact Bayes-optimal logit correction:
  $$\ell_{\text{cal}} = \ell_{\text{raw}} + \ln\!\left(\frac{n_{\text{neg,sub}}}{n_{\text{neg,tot}}}\right)$$
- **SO(2) discrete rotation augmentation only** ({0°, 90°, 180°, 270°}; **reflections prohibited** to preserve cyclonic vs. anticyclonic vorticity sign).
- Optimizer: AdamW (`lr = 1.5e-3`, `wd = 2e-2`, `batch_size = 512`, 10 fixed epochs, CosineAnnealingLR `eta_min = 1e-5`, SWA over final 3 epochs, **no outer-fold early stopping**).
- Frozen ensemble: average logits of `seed=42` and `seed=137` with **4-rotation Test-Time Augmentation (TTA)**.
- Tabular-vs-CNN correlation on Tier 1: `r = 0.6598` (vs. P6) and `0.6629` (vs. C0), confirming genuinely complementary spatial morphology.

### 3.4 Exact Logit Fusion Equations, Phase 8 Prior (`w_fr14_1h`), & Causal EWMA

Let $z_{\text{tab}} = \operatorname{logit}(\operatorname{clip}(p_{\text{tab}}, 10^{-4}, 1 - 10^{-4}))$ and $z_{\text{sp}} = \ell_{\text{cal}}$.

1. **Model A — Frozen Phase 7D Logistic Fusion (`C = 1.0`, fit strictly on Tier 1):**
   $$p_{\text{7D}}(t) = \sigma\!\left(0.676784 \, z_{\text{tab}}(t) + 0.317592 \, z_{\text{sp}}(t) + 0.284443\right)$$

2. **Model B — Frozen Phase 8A Causal Live Storm-Activity Prior (`C = 0.5`, fit strictly on Tier 1):**
   $$w_{\text{fr14,1h}}(t) = \frac{1}{|\mathcal{S}_w(t)|} \sum_{j \in \mathcal{S}_w(t)} \mathbb{I}\!\left[p_{\text{tab,raw}}(j) \ge 0.14\right], \qquad \mathcal{S}_w(t) = \{j \in \text{window } w : t - 3600\,\text{s} \le t_j \le t\}$$
   $$\ell_w(t) = \ln\!\left(1 + 100 \cdot \operatorname{clip}(w_{\text{fr14,1h}}(t), 0, 1)\right)$$
   $$p_{\text{P8A}}(t) = \sigma\!\left(0.640212 \, z_{\text{tab}}(t) + 0.323411 \, z_{\text{sp}}(t) + 0.094428 \, \ell_w(t) + 0.028937\right)$$
   *Fold-to-fold stability across all 7 Tier 1 LOYO years:* `w_lfr14` stays tightly positive in every fold (`0.08293` to `0.11500`), confirming stability rather than single-year artifact.

3. **Strictly Causal Track-Level EWMA (`halflife_s = 270 s`):**
   $$\alpha_k = 1 - 2^{-\Delta t_k / 270}, \qquad \tilde{p}_k = \alpha_k p_k + (1 - \alpha_k)\tilde{p}_{k-1}$$

### 3.5 Anti-Blip Hysteresis State Machine, Polygon Construction & Verification Matching Rules

**Anti-Blip Hysteresis `[t_enter, t_cont, t_init, k_quorum]` (`max_hyst_gap_s = 660 s`):**
Per causal `fused_track_id`, `is_active = (t − last_fire_ts) ≤ 660 s`. Whenever `p ≥ t_enter`, `entry_streak` increments (resetting to 1 if `t − last_entry_ts > 660 s`). A scan triggers a cone iff:
1. `p ≥ t_init` (instant high-confidence override), **OR**
2. `is_active ∧ (p ≥ t_cont)` (continuation), **OR**
3. `(p ≥ t_enter) ∧ (entry_streak ≥ k_quorum)` (quorum confirmation).

Frozen thresholds selected strictly on Tier 1 nested LOYO:
- `7D_Fus_EWMA_Uncon` (Model A): **`[0.14, 0.11, 0.36, 2]`** (exact median & 5/7 modal consensus across 7 LOYO folds)
- `P8A_WinFr14_Uncon` (Model B): **`[0.15, 0.13, 0.38, 2]`**
- `7D_Fus_EWMA_MatchB` (burden-matched secondary): **`[0.30, 0.24, 0.58, 2]`**
- `7B_Tab_C0_Uncon` (tabular-only ablation): **`[0.13, 0.10, 0.34, 2]`**

**Fixed-Geometry Storm-Following Polygon Construction (`evaluate_causal_p7`, `cone_mode = "fixed"`):**
Each triggered scan projects a trapezoidal storm-following cone from `(lat, lon)` along the causal motion unit vector `(ux, uy)`:
- **Backward pad:** `back_km = 3.5 km` behind storm centroid
- **Initial half-width:** `w0 = 4.5 km` (9.0 km full base width)
- **Downstream half-width:** `w1 = 7.5 km` (15.0 km full distal width)
- **Forward reach:** `L_30` (30-minute causal advection distance = `1800 s × motion_spd_ms`)
- **Valid horizon:** `horizon_min = 30 min` from issuance timestamp `ts_utc_s`

**Dynamic SVS-Style Episode Grouping & Merging:**
- Same-track cones chain into a single episode while inter-scan gap ≤ `ep_gap_min = 15.0 min` and duration ≤ `ep_dur_min = 90.0 min`. Episode expiration is `t_exp = min(last_cone_ts + 30 min, t_iss + 90 min)`.
- Overlapping/nearby active same-day episodes merge causally (within `t_iss ≤ k.t_exp` and `Δt ≤ 85 min`) if centroid distance ≤ `merge_km = 32.0 km` (scaled by `1.2×` when `qlcs ≥ 0.72`) **OR** intersection-over-minimum-area ≥ `merge_ovl = 0.22`.

**Strict Verification Matching Rules (Phase 7A Audited Causal Evaluator):**
- **Tornado touchdown hit (`pod_pt`):** Binary hit iff a tornado's starting point `pt_5070` falls inside an active polygon **issued at or before touchdown** (`lead > 0`, pre-TD strict scoring). Retroactive coverage after touchdown is marked a miss.
- **Episode verification (`far_pt`):** An episode verifies iff at least one of its constituent *active-at-time* cones intersects a tornado touchdown point inside `[t_c, t_c + 30 min]` (eliminating Phase 6 retroactive future-union verification).
- **Cumulative warning burden (`km²·hr`):** Exact time integral of the *point-in-time union* of currently active cones across all active intervals—no stride-2 skipping and no future-merged polygon inflation.
- **Rate CSI (`CSI_r`) & Count CSI (`CSI_c`):**
  $$\mathrm{CSI}_r = \left(\mathrm{POD}^{-1} + (1 - \mathrm{FAR}_p)^{-1} - 1\right)^{-1}, \qquad \mathrm{CSI}_c = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN} + \mathrm{FP}}$$

### 3.6 Companion Live Regional Layer: TorCast v1.0

TorCast v1.0 runs live every 30 minutes at [vectorworx.io/torcast/live](https://vectorworx.io/torcast/live) across 263 equal-area **40×40 km** MS/AL/TN cells (dual-champion LightGBM+ExtraTrees hybrids calibrated on frozen 2015–2021 OOF Isotonic & Beta calibrators: `torcast_1_6h_p4_4.joblib` 622 features, `torcast_1_2h_p4_0.joblib` 577 features, `stage1_gate_p1a_y16.joblib` 206 features). It remains 100% independent and untouched while TorCast v2 deploys alongside it.

---

## Chapter 4 — Experimental Verification Against Official NWS Warnings

*All p-values are centered two-sided paired day-block bootstrap tests (*B* = 5,000 resamples). All values copied verbatim from `v2/phase8/phase8_results.json`.*

### 4.1 Tier 1 — Nested 7-Fold LOYO (2017–2023, 54 days, 656 tor, 135 EF2+)

| Model | Eps | POD | EF2+ | <50km | FAR_p | **CSI_r** | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²·hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 927 | 0.816 | 0.926 | 0.818 | 0.535 | **0.4207** | 0.4644 | 0.5200 | 16.0 | 979 | 596,120 |
| `NWS_Union_Audited` | 927 | 0.861 | 0.963 | 0.893 | 0.444 | **0.5099** | 0.5290 | 0.5800 | 21.0 | 979 | 2,198,403 |
| `7B_Tab_C0_Uncon` | 539 | 0.730 | 0.881 | 0.661 | 0.506 | **0.4174** | 0.5156 | 0.4539 | 23.9 | 530 | 1,262,925 |
| `7D_Fus_EWMA_Uncon` (Model A) | 570 | 0.776 | 0.926 | 0.694 | 0.489 | **0.4449** | 0.5444 | 0.4750 | 24.0 | 517 | 1,499,164 |
| `7D_Fus_EWMA_MatchB` | 285 | 0.482 | 0.719 | 0.413 | 0.410 | **0.3607** | 0.4088 | 0.4035 | 21.9 | 515 | 493,108 |
| `P8A_WinFr14_Uncon` (Model B) | 531 | 0.744 | 0.911 | 0.669 | 0.465 | **0.4517** | 0.5404 | 0.4770 | 23.5 | 518 | 1,323,818 |

*Regime split:* On **41 outbreak days** (656 tor): `NWS_Initial` CSI_r **0.4295** (FAR 0.524) vs. `7D` **0.4591** (FAR 0.471) vs. `P8A` **0.4653** (FAR 0.446). On **13 non-tornadic null days** (0 tor): `NWS_Initial` 23 eps (22 FP, FAR 0.957, 15,664 km²·hr) vs. `7D` 24 eps (22 FP, FAR 0.917, 28,128 km²·hr) vs. `P8A` 22 eps (20 FP, FAR 0.909, 19,988 km²·hr, **−28.9%** burden vs. `7D`).

### 4.2 Tier 2 — Strictly Out-of-Sample Outbreaks (2024–2025, 15 days, 205 tor, 30 EF2+)

| Model | Eps | POD | EF2+ | <50km | FAR_p | **CSI_r** | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²·hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 337 | 0.820 | 0.967 | 0.744 | 0.582 | **0.3831** | 0.4190 | 0.4339 | 17.0 | 1,076 | 274,214 |
| `NWS_Union_Audited` | 337 | 0.883 | 1.000 | 0.861 | 0.504 | **0.4650** | 0.4827 | 0.5004 | 22.0 | 1,076 | 985,340 |
| `7B_Tab_C0_Uncon` | 194 | 0.732 | 0.933 | 0.698 | 0.546 | **0.3889** | 0.4823 | 0.4210 | 22.3 | 519 | 532,778 |
| `7D_Fus_EWMA_Uncon` (Model A) | 206 | 0.785 | 0.967 | 0.744 | 0.539 | **0.4095** | 0.5095 | 0.4411 | 24.5 | 512 | 621,077 |
| `7D_Fus_EWMA_MatchB` | 101 | 0.459 | 0.767 | 0.488 | 0.525 | **0.3044** | 0.3643 | 0.3519 | 18.5 | 492 | 201,135 |
| `P8A_WinFr14_Uncon` (Model B) | 196 | 0.742 | 0.933 | 0.721 | 0.520 | **0.4109** | 0.4951 | 0.4329 | 24.2 | 514 | 569,506 |

*Paired Day-Block Bootstrap (B = 5,000) vs. `NWS_Initial_Audited`:*
- `7D_Fus_EWMA_Uncon`: `CSI_r` +0.0265 [−0.0219, 0.0670], *p* = 0.2396 | `CSI_c` +0.0905 [0.0321, 0.1451], *p* = 0.0018 | `POD` −0.0341, *p* = 0.4066 | `FAR_p` −0.0428, *p* = 0.0774 | `km²·hr` +346,864, *p* = 0.0016.
- `P8A_WinFr14_Uncon`: `CSI_r` +0.0278 [−0.0301, 0.0771], *p* = 0.2976 | `CSI_c` +0.0762 [−0.0009, 0.1464], *p* = 0.0420 | `POD` −0.0780, *p* = 0.0832 | `FAR_p` −0.0612 [−0.1123, 0.0016], ***p* = 0.0340 centered** (*p* = 0.0532 percentile) | `km²·hr` +295,292, *p* = 0.0038.

### 4.3 Tier 3 — Marginal / Mixed Days (2025–2026, 43 days, 101 tor, 4 EF2+)
*(Phase 7E sealed confirmatory for `7D`; **now-seen diagnostic cohort** for Phase 8 `P8A`)*

| Model | Eps | POD | EF2+ | <50km | FAR_p | **CSI_r** | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²·hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 146 | 0.693 | 1.000 | 0.727 | 0.651 | **0.3025** | 0.3571 | 0.3025 | 15.0 | 794 | 79,748 |
| `NWS_Union_Audited` | 146 | 0.743 | 1.000 | 0.773 | 0.589 | **0.3597** | 0.4011 | 0.3597 | 16.0 | 794 | 312,841 |
| `7B_Tab_C0_Uncon` | 91 | 0.426 | 0.250 | 0.409 | 0.714 | **0.2062** | 0.2590 | 0.2062 | 13.2 | 451 | 124,000 |
| `7D_Fus_EWMA_Uncon` (Model A) | 115 | 0.554 | 1.000 | 0.591 | 0.713 | **0.2332** | 0.3060 | 0.2332 | 15.2 | 450 | 164,983 |
| `7D_Fus_EWMA_MatchB` | 25 | 0.247 | 0.250 | 0.045 | 0.640 | **0.1719** | 0.2137 | 0.1719 | 16.5 | 415 | 28,273 |
| `P8A_WinFr14_Uncon` (Model B) | 86 | 0.495 | 0.750 | 0.455 | 0.674 | **0.2444** | 0.3145 | 0.2444 | 14.0 | 448 | 119,957 |

*Key Tier 3 Paired Bootstraps (B = 5,000):*
- `P8A_WinFr14_Uncon` vs. `7D_Fus_EWMA_Uncon`: `km²·hr` **−45,026 (−27.3%)** [−75,569, −20,019], *p* = 0.0034 | `CSI_r` +0.0112, *p* = 0.5766 | `FAR_p` −0.0386, *p* = 0.1800 | `POD` −0.0594, *p* = 0.0180.
- `P8A_WinFr14_Uncon` vs. `NWS_Initial_Audited`: `CSI_r` −0.0581, *p* = 0.4612 | `POD` −0.1980, *p* = 0.0290 | `FAR_p` +0.0237, *p* = 0.8542 | `km²·hr` +40,209, *p* = 0.2642.
- *Sub-year split:* 2025 finalized (10 tor): `NWS` 0.2778, `7D` 0.1250, `P8A` 0.1000. 2026 prelim (91 tor): `NWS` 0.3038, `7D` 0.2510, `P8A` **0.2672**.

### 4.4 Combined Out-of-Sample (Tier 2 + Tier 3, 58 days, 306 tor, 34 EF2+)

| Model | Eps | POD | EF2+ | <50km | FAR_p | **CSI_r** | CSI_c | TrkCSI | Lead (m) | Area (km²) | km²·hr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NWS_Initial_Audited` | 483 | 0.778 | 0.971 | 0.739 | 0.603 | **0.3570** | 0.3987 | 0.3907 | 17.0 | 992 | 353,962 |
| `NWS_Union_Audited` | 483 | 0.837 | 1.000 | 0.831 | 0.530 | **0.4305** | 0.4555 | 0.4539 | 21.0 | 992 | 1,298,180 |
| `7B_Tab_C0_Uncon` | 285 | 0.631 | 0.853 | 0.600 | 0.600 | **0.3241** | 0.4046 | 0.3437 | 20.2 | 508 | 656,778 |
| `7D_Fus_EWMA_Uncon` (Model A) | 321 | 0.709 | 0.971 | 0.692 | 0.601 | **0.3427** | 0.4349 | 0.3613 | 21.7 | 500 | 786,060 |
| `7D_Fus_EWMA_MatchB` | 126 | 0.389 | 0.706 | 0.339 | 0.548 | **0.2644** | 0.3173 | 0.2966 | 18.2 | 482 | 229,408 |
| `P8A_WinFr14_Uncon` (Model B) | 282 | 0.660 | 0.912 | 0.631 | 0.567 | **0.3538** | 0.4335 | 0.3676 | 21.9 | 503 | 689,463 |

*Paired Bootstrap (B = 5,000) vs. `NWS_Initial_Audited`:*
- `7D_Fus_EWMA_Uncon`: `CSI_r` −0.0143 [−0.0868, 0.0359], *p* = 0.6462 | `CSI_c` +0.0362, *p* = 0.3204 | `POD` −0.0686, *p* = 0.0878 | `FAR_p` −0.0012, *p* = 0.9722 | `km²·hr` +432,099, *p* = 0.0022.
- `P8A_WinFr14_Uncon`: `CSI_r` −0.0032 [−0.0744, 0.0487], *p* = 0.9220 | `CSI_c` +0.0348, *p* = 0.3534 | `POD` −0.1176 [−0.2049, −0.0325], *p* = 0.0106 | `FAR_p` −0.0351, *p* = 0.3622 | `km²·hr` +335,502, *p* = 0.0058.

### 4.5 Scan-Level Discrimination & Calibration Diagnostics

| Cohort | Model (`7B` / `7D` / `P8A`) | ROC-AUC | PR-AUC | Brier | Mean Pred % | True Base Rate % | Ratio (`p/base`) |
|---|---|---|---|---|---|---|---|
| Tier 1 (54d) | `7B_Tab` / `7D_Fus` / `P8A` | 0.8693 / 0.8708 / **0.8714** | 0.2679 / **0.2717** / 0.2698 | 0.02978 / **0.02953** / 0.02957 | 2.798 / 3.436 / 3.446% | 3.564% | 0.78× / 0.96× / **0.97×** |
| Tier 2 OOS (15d) | `7B_Tab` / `7D_Fus` / `P8A` | 0.8584 / **0.8642** / 0.8631 | 0.2050 / **0.2135** / 0.2067 | **0.02586** / **0.02586** / 0.02605 | 2.846 / 3.508 / 3.571% | 2.934% | 0.97× / 1.20× / 1.22× |
| Tier 3 Diag (43d) | `7B_Tab` / `7D_Fus` / `P8A` | 0.9040 / 0.9136 / **0.9141** | 0.0900 / 0.1010 / **0.1011** | **0.00518** / 0.00527 / 0.00523 | 0.888 / 1.229 / 1.161% | 0.538% | 1.65× / **2.28×** / 2.16× |
| Combined OOS (58d) | `7B_Tab` / `7D_Fus` / `P8A` | 0.8969 / 0.9016 / **0.9023** | 0.1808 / **0.1895** / 0.1849 | **0.01391** / 0.01396 / 0.01402 | 1.714 / 2.191 / 2.179% | 1.549% | 1.11× / 1.41× / 1.41× |

![TorCast v2 Phase 7E Confirmatory Scorecard](../v2/phase7/plots/phase7e_scorecard.png)

![TorCast v2 Phase 8 Marginal-Day Calibration Scorecard](../v2/phase8/phase8_marginal_calibration.png)

---

## Chapter 5 — Forensic Analysis of Missed Tornadoes (EF Rating & Physical Size Breakdown)

*Computed verbatim by `v2/phase8/compute_missed_tornado_sizes.py` → `v2/phase8/missed_tornado_size_audit.json`. All 12 cohort × model POD and EF2+ checks matched `phase8_results.json` within ≤0.0005.*

### 5.1 Regional MS/AL/TN Finalized Baseline (SPC 2017–2025, *n* = 3,090)

| EF Rating | Count | Path Length Median (IQR), mi | Path Width Median (IQR), yd |
|---|---:|---:|---:|
| **EFU (`−9`)** | 36 | 1.15 (0.31–2.78) | 27.5 (25–50) |
| **EF0** | 875 | 1.40 (0.53–3.06) | 75 (50–100) |
| **EF1** | 1,118 | 3.48 (1.61–6.57) | 175 (100–325) |
| **EF2** | 279 | 8.81 (4.21–15.25) | 475 (250–800) |
| **EF3** | 51 | 19.34 (10.25–37.37) | 880 (450–1,500) |
| **EF4+** | 10 | 56.49 (42.29–67.89) | 1,825 (1,390–2,190.25) |

### 5.2 Exact Hit / Miss Counts & Finalized Physical Dimensions by Cohort

#### Tier 1 Nested LOYO (2017–2023, 54d, *n* = 656; finalized path data: 656/656)

| Model | Hit/Miss | EFU (5) | EF0 (193) | EF1 (323) | EF2 (111) | EF3 (18) | EF4+ (6) | **EF2+ (135)** | Miss Len Med (IQR) | Miss Wid Med (IQR) |
|---|---|---|---|---|---|---|---|---|---|---|
| `NWS_Initial_Audited` | 535/121 | 2/5 (m=3) | 137/193 (m=56) | 271/323 (m=52) | 102/111 (m=9) | 17/18 (m=1) | 6/6 (m=0) | **125/135 (92.6%)** | 3.14 mi (1.11–6.60) | 150 yd (75–300) |
| `7D_Fus_EWMA_Uncon` | 509/147 | 3/5 (m=2) | 126/193 (m=67) | 255/323 (m=68) | 101/111 (m=10) | **18/18 (m=0)** | **6/6 (m=0)** | **125/135 (92.6%)** | 2.83 mi (1.45–6.36) | 150 yd (75–300) |
| `P8A_WinFr14_Uncon` | 488/168 | 3/5 (m=2) | 121/193 (m=72) | 241/323 (m=82) | 99/111 (m=12) | **18/18 (m=0)** | **6/6 (m=0)** | **123/135 (91.1%)** | 2.95 mi (1.46–6.47) | 150 yd (75–350) |

#### Tier 2 OOS Outbreaks (2024–2025, 15d, *n* = 205; finalized path data: 205/205)

| Model | Hit/Miss | EFU (1) | EF0 (62) | EF1 (112) | EF2 (22) | EF3 (8) | **EF2+ (30)** | Miss Len Med (IQR) | Miss Wid Med (IQR) |
|---|---|---|---|---|---|---|---|---|---|
| `NWS_Initial_Audited` | 168/37 | 1/1 (m=0) | 49/62 (m=13) | 89/112 (m=23) | 21/22 (m=1) | 8/8 (m=0) | **29/30 (96.7%)** | 2.67 mi (1.37–6.01) | 194 yd (108–300) |
| `7D_Fus_EWMA_Uncon` | 161/44 | 1/1 (m=0) | 44/62 (m=18) | 87/112 (m=25) | 21/22 (m=1) | **8/8 (m=0)** | **29/30 (96.7%)** | 3.83 mi (1.74–6.74) | 200 yd (103.75–300) |
| `P8A_WinFr14_Uncon` | 152/53 | 1/1 (m=0) | 42/62 (m=20) | 81/112 (m=31) | 20/22 (m=2) | **8/8 (m=0)** | **28/30 (93.3%)** | 3.52 mi (1.63–6.77) | 175 yd (100–300) |

#### Tier 3 Marginal/Mixed Diagnostic (2025–2026, 43d, *n* = 101; finalized 2025: 10, prelim 2026 no `len`/`wid`: 91)

| Model | Hit/Miss | EFU (22) | EF0 (32) | EF1 (43) | EF2 (3) | EF3 (1) | **EF2+ (4)** | 2025 Miss Len (IQR) | 2025 Miss Wid (IQR) |
|---|---|---|---|---|---|---|---|---|---|
| `NWS_Initial_Audited` | 70/31 | 17/22 (m=5) | 23/32 (m=9) | 26/43 (m=17) | 3/3 (m=0) | 1/1 (m=0) | **4/4 (100%)** | 0.75 mi (0.60–2.60), *n*=5 | 70 yd (50–200), *n*=5 |
| `7D_Fus_EWMA_Uncon` | 56/45 | 14/22 (m=8) | 17/32 (m=15) | 21/43 (m=22) | 3/3 (m=0) | **1/1 (m=0)** | **4/4 (100%)** | 2.60 mi (1.23–5.59), *n*=7 | 100 yd (85–250), *n*=7 |
| `P8A_WinFr14_Uncon` | 50/51 | 14/22 (m=8) | 13/32 (m=19) | 20/43 (m=23) | 2/3 (m=1) | **1/1 (m=0)** | **3/4 (75%)** | 2.16 mi (0.71–5.11), *n*=8 | 100 yd (65–225), *n*=8 |

*Missing 2026 path-dimension disclosure:* 26/31 NWS misses, 38/45 `7D` misses, and 43/51 `P8A` misses occurred in 2026 preliminary filtered reports, which lack finalized NWS damage-survey `len`/`wid` and are **strictly excluded** from all length/width medians and IQRs (never imputed).

#### Combined OOS (Tier 2 + Tier 3, 58d, *n* = 306; finalized 2024–2025: 215, prelim 2026: 91)

| Model | Hit/Miss | EFU (23) | EF0 (94) | EF1 (155) | EF2 (25) | EF3 (9) | **EF2+ (34)** | Weak Share of Misses | Hit Len / Miss Len Med (IQR), *n* | Hit Wid / Miss Wid Med (IQR), *n* |
|---|---|---|---|---|---|---|---|---|---|---|
| `NWS_Initial_Audited` | 238/68 | 18/23 (m=5) | 72/94 (m=22) | 115/155 (m=40) | 24/25 (m=1) | 9/9 (m=0) | **33/34 (97.1%)** | 67/68 (**98.5%**) | 2.84 (1.40–5.39), *n*=173 / 1.90 (0.77–5.98), *n*=42 | 150 (75–250) / 150 (100–241.25) |
| `7D_Fus_EWMA_Uncon` | 217/89 | 15/23 (m=8) | 61/94 (m=33) | 108/155 (m=47) | 24/25 (m=1) | **9/9 (m=0)** | **33/34 (97.1%)** | 88/89 (**98.9%**) | 2.73 (1.23–5.29), *n*=164 / 2.70 (1.21–6.44), *n*=51 | 150 (75–200) / 150 (100–300) |
| `P8A_WinFr14_Uncon` | 202/104 | 15/23 (m=8) | 55/94 (m=39) | 101/155 (m=54) | 22/25 (m=3) | **9/9 (m=0)** | **31/34 (91.2%)** | 101/104 (**97.1%**) | 2.73 (1.29–5.27), *n*=154 / 2.70 (1.11–6.51), *n*=61 | 150 (76.25–218.75) / 150 (75–250) |

### 5.3 Complete Catalog of Out-of-Sample Missed EF2+ Tornadoes

- **EF3+ across ALL cohorts (33 tornadoes: 18 EF3 + 6 EF4+ Tier 1, 8 EF3 Tier 2, 1 EF3 Tier 3):** `7D` = **33/33 (100%)**, `P8A` = **33/33 (100%)**, `NWS_Initial` = 32/33 (missed 1 Tier-1 EF3: `2020-03-03`, 60.13 mi × 1,600 yd).
- **Tier 2 missed EF2s:** `NWS_Initial`: `2024-05-09` (`tor_id=279`, 5.88 mi × 600 yd). `7D`: `2024-12-29` (`tor_id=73`, 6.51 mi × 550 yd). `P8A`: `2024-12-29` (`tor_id=60`, 9.08 mi × 900 yd; `tor_id=73`, 6.51 mi × 550 yd).
- **Tier 3 missed EF2s:** `NWS_Initial`: none (0). `7D`: none (0). `P8A`: `2026-12-06` (`tor_id=100239`, prelim EF2, `len`/`wid` pending final NWS survey).

---

## Chapter 6 — Negative Results, Threats to Validity, Limitations & Falsifiability

### 6.1 Documented Negative Results (Phase 8)

1. **Double-counting local HRRR variables degraded Tier 1 LOYO:** Adding linear HRRR features onto fused logits (`P8A_EnvLin_C05`) worsened every headline metric vs. `P7D_Base`: `ROC-AUC` 0.8708 → 0.8668, `AP` 0.2717 → 0.2612, `Brier` 0.02953 → 0.02974, and null-day overprediction ratio 15.98× → **16.79×** (correlated variance double-counting across only 54 days).
2. **Hard two-regime step-cutoff policies underperformed smooth `P8A_WinFr14`:** Discontinuous regime switching trailed `P8A` on both Tier 2 (`P8B` 0.3956, `P8C` 0.3842, `P8D` 0.3919 vs. `P8A` **0.4109**) and Tier 3 (`P8B` 0.2141, `P8C` 0.2160, `P8D` 0.1866 vs. `P8A` **0.2444**).
3. **EF2 recall cost of tightening the prior:** `P8A_WinFr14` reduced false alarms and burden across every cohort, but missed 2 additional EF2s in Tier 1, 1 in Tier 2, and 1 in Tier 3 (preserving 100% EF3+ capture).

### 6.2 Threats to Validity & Methodological Limitations

1. **Training-regime imbalance (primary root cause):** 41/54 (75.9%) Tier 1 training days were major outbreaks and 13/54 (24.1%) were non-tornadic nulls, leaving severe under-representation of weak/marginal QLCS days. On Tier 3, `P8A` retains *higher* ranking skill (`ROC-AUC = 0.9141`) than on Tier 1 (`0.8714`), yet over-predicts mean probability **2.16–2.28×** (`1.16–1.23%` vs. `0.538%`).
2. **Seen-cohort status of Tier 3 in Phase 8:** Although Phase 8 weights were fit strictly on Tier 1, Tier 3 had already been unblinded in Phase 7E. Any Phase 8 Tier 3 improvement must therefore be treated as *hypothesis-generating*, not confirmatory, until prospective 2027 validation.
3. **Radar beam-height & terrain blockage:** Despite the `14.0°` close-range fix, storms beyond `120 km` still experience beam broadening and minimum heights >1.5 km AGL, potentially missing shallow QLCS spin-ups; localized Cumberland/Appalachian terrain beam blockage is not explicitly modeled beyond valid-pixel masks.
4. **Single-cone area vs. cumulative warning burden (`km²·hr`) tradeoff:** TorCast emits narrower single cones (~448–518 km² vs. 794–1,076 km²), yet persistent active tracks yield **higher cumulative `km²·hr` than un-updated `NWS_Initial`** (e.g., Combined OOS 689,463–786,060 vs. 353,962 km²·hr, *p* ≤ 0.0058), while remaining below full `NWS_Union_Audited` (1,298,180 km²·hr).
5. **Multiple-testing caveat:** Phase 8 evaluates multiple policies and 5 bootstrap metrics per cohort (Tier 2, Tier 3, Combined). Individual *p*-values near 0.03–0.05 (e.g., Tier 2 `P8A` FAR centered *p* = 0.0340, percentile *p* = 0.0532) are **not Bonferroni/FDR-corrected** and should be interpreted alongside effect sizes, confidence intervals, and prospective replication.
6. **Geographic & archive scope:** Results cover MS/AL/TN only; 2026 Tier 3 lacks finalized SPC path lengths/widths (91/101 rows); offline replay does not yet measure end-to-end live NEXRAD S3/HRRR ingest latency.

### 6.3 Exact Falsifiable Hypotheses for 2027 Prospective Live Testing

The following preregistered, falsifiable hypotheses govern the 2027 live shadow season:

- **H1 (Marginal-Day Burden Reduction):** On prospective 2027 marginal/Slight-risk days (≤4 confirmed tornadoes), Model B (`P8A_WinFr14_Uncon`) will reduce cumulative `km²·hr` by **≥20%** relative to Model A (`7D_Fus_EWMA_Uncon`) at paired day-block bootstrap *p* < 0.05. *(Falsified if burden reduction <20% or CIs cross zero.)*
- **H2 (Life-Safety Strong-Tornado Recall):** Model A (`7D_Fus_EWMA_Uncon`) will match or exceed `NWS_Initial_Audited` EF2+ POD within 5 percentage points on prospective 2027 outbreak days, and retain ≥95% EF3+ capture across the full season. *(Falsified if EF2+ POD trails NWS Initial by >5 pp or EF3+ <95%.)*
- **H3 (Zero Urban Bias Replication):** Across all prospective 2027 live storm-object detections, |Spearman ρ| between predicted probability and NLCD 2021 impervious % will remain **< 0.05**. *(Falsified if |ρ| ≥ 0.05.)*
- **H4 (Outbreak-Day False-Alarm Advantage):** On prospective 2027 outbreak days (≥5 tornadoes), Model B will achieve lower episode FAR than `NWS_Initial_Audited` with median initial cone area <60% of NWS Initial. *(Falsified if Model B FAR ≥ NWS Initial.)*

---

## Chapter 7 — Dual-Model Live Shadow A/B Testing Architecture & Phase 9 Roadmap

### 7.1 Dual-Model Live Shadow A/B Testing Architecture

Rather than prematurely forcing a single operating point between life-safety recall and false-alarm reduction, TorCast v2 will deploy **both frozen models side-by-side in live shadow A/B testing** (parallel to—and never disturbing—the live 30-minute TorCast v1 regional feed):

| Mode | Frozen Model | Fusion Layer | Threshold Tuple | Design Objective | Verified Historical Profile |
|---|---|---|---|---|---|
| **Model A** | **`7D_Fus_EWMA_Uncon`** | `w_tab=0.676784, w_sp=0.317592, b=0.284443` | `[0.14, 0.11, 0.36, 2]` | **High-Recall / Life-Safety** | **33/34 EF2+ OOS (97.1%)**, **4/4 Tier 3**, **33/33 EF3+**, 24.5 min Tier 2 lead, 512 km² cone |
| **Model B** | **`P8A_WinFr14_Uncon`** | `w_tab=0.640212, w_sp=0.323411, w_lfr14=0.094428, b=0.028937` | `[0.15, 0.13, 0.38, 2]` | **Low-False-Alarm / Marginal-Calibrated** | **56.7% Combined OOS FAR** vs. NWS 60.3%; **52.0% Tier 2 FAR** (*p*=0.0340 centered); **−27.3% Tier 3 burden** (*p*=0.0034) |

**Near-zero incremental compute cost:** Both Model A and Model B share the **exact same frozen feature extraction, 18-channel Spatial CNN (51,697 params, 2-seed 4-rotation TTA), and 162-feature LightGBM+XGBoost backbone**. Executing Model B alongside Model A adds only one scalar trailing-60-minute window-fraction lookup (`w_fr14_1h`), a 4-term logistic dot product, and a lightweight track-EWMA update—effectively **<1% extra compute latency** per radar volume.

**Telemetry logged during 2027 live shadow A/B testing (strictly non-operational research logs):**
- Per-volume wall-clock latency (NEXRAD S3 arrival → inference → cone GeoJSON)
- Agreement/disagreement rate between Model A and Model B by radar distance, storm mode, and environmental regime
- Prospective POD, EF2+/EF3+ capture, pre-TD lead time, FAR, `CSI_r`, `CSI_c`, cone area, `km²·hr`, and post-hoc NLCD bias vs. live NWS `TO.W` initial and full SVS lifecycle warnings.

### 7.2 Phase 9 Research Roadmap

1. **Balance Tier 1:** Add **25–40 historical 2017–2023 marginal, QLCS, and low-tornado days** strictly inside Tier 1.
2. **Jointly retrain:** Re-fit the 162-feature tabular ensemble, 18-channel Spatial CNN, and causal prior jointly inside nested 7-fold LOYO.
3. **Lock pristine Tier 4:** Preregister an untouched 2024–2026 **Tier 4** cohort (disjoint from Tiers 2 and 3) with hash-locked manifest before unblinding.
4. **Multi-region transfer:** Replicate outside MS/AL/TN (e.g., Central Plains / Midwest).

---

## Chapter 8 — Reproducibility, Cryptographic Checksums & Open-Science Licensing

### 8.1 SHA-256 Artifact Checksums

| File Path | SHA-256 Digest |
|---|---|
| `v2/phase7/frozen_model/spatial_cnn_seed42.pt` | `565c932e24dd7e413bd434dd286bc428bb3427e2194df757e39e5ed97e165168` |
| `v2/phase7/frozen_model/spatial_cnn_seed137.pt` | `efc65b57cd197146efcb3b80a88136283ddc65400945f30bb09c044214e2ec44` |
| `v2/phase7/frozen_model/spatial_cnn_meta.json` | `8c1bf6b98d82acef693fd7a56fb1bac354643e868f578fbc6c8b8a38daef5f17` |
| `v2/phase7/frozen_model/tabular_lgb_tier1_v7d.txt` | `cd2da8c1308457c2f60f53cec371987dc0d53c884ad92a3f50b8153ce57f23ef` |
| `v2/phase7/frozen_model/tabular_xgb_tier1_v7d.json` | `d46063e77545102f3cd9c9edf00b1c5a1c2641f3a07d5abd4abbb24c25c0684c` |
| `v2/phase7/frozen_model/tabular_features_v7d.json` | `4873161fbcb002703af50d7d7c4585a730e95efb4e9851cd79938f39146b9fd2` |
| `v2/phase7/manifests/tier3_windows_manifest.json` | `7e3322c0461931443e33ed6311c07689aaef0df9572ea89591aaec9d7ebb1c94` |
| `v2/phase8/phase8_frozen_manifest.json` | `e80e2b7b6819b9d376e45141433ec4516ef3121f475ef79a93fd15214274e285` |
| `tier3_locked_manifest.json` (Phase 7B reference) | `a2341d469b6c9a52e69b4fe7ff70e8ab881a3d4924d2a7d154c7fc309c8a112c` |
| `archive_manifest_v7b.json` (Phase 7B reference) | `9df05b165efbe8bdf97cb91b8a21a433368018f040223ca2633cdc55cb79bdeb` |

### 8.2 Software Stack & Public-Domain Data Attribution

- **Software:** Python 3.14, PyTorch, LightGBM, XGBoost, scikit-learn, SciPy, GeoPandas/Shapely, NumPy, Pandas, Matplotlib.
- **Data:** NOAA NEXRAD Level-II (`s3://unidata-nexrad-level2`), NOAA HRRR (`s3://noaa-hrrr-bdp-pds`), GOES-16/19 GLM, NOAA SPC tornado archives & 2026 filtered daily storm reports, Iowa Environmental Mesonet (IEM) NWS warning polygons & ASOS, USGS MRLC NLCD 2021 (audit-only), Copernicus DEM GLO-90 (v1).

### 8.3 Licensing & Citation

- **Source code:** MIT License ([`LICENSE`](../LICENSE)).
- **Manuscript, weights, manifests, results, figures:** Creative Commons Attribution 4.0 International (CC-BY-4.0, [`LICENSE-WEIGHTS.md`](../LICENSE-WEIGHTS.md)).

**Citation:**
> Dotson, R. (2026). *TorCast: Open-Source, Zero-Urban-Bias Multi-Modal Tornado Nowcasting (v1 & v2, Phases 1–8) — Research Monograph and Enabling Defensive Prior-Art Technical Disclosure.* TorCast Open-Science Project, December 26, 2026. `https://github.com/ReggieDotson/TorCast/blob/main/docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md`
