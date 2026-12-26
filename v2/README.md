# TorCast v2 — Storm-Scale NEXRAD Research (Phases 1–8)

> **Live TorCast v2 Dual-Model A/B radar (5-minute NEXRAD):** [vectorworx.io/torcast/live](https://vectorworx.io/torcast/live) · **Overview & public API:** [vectorworx.io/torcast](https://vectorworx.io/torcast)  
> The live product is the 5-minute NEXRAD TorCast v2 Dual-Model A/B pipeline ([`v2/live/`](live/README.md)): Model A `7D_Fus_EWMA_Uncon` (High-Recall) vs. Model B `P8A_WinFr14_Uncon` (Low-False-Alarm), with live NWS Tornado Warnings. This directory is the locked Phases 1–8 **research archive** behind it. TorCast v1 (30-minute 263-cell regional grid) is **retired** and kept only for historical reproducibility. v2 is **not** an official warning system.

> **Experimental research disclaimer.** TorCast is independent open-source research. It is **not** an official NOAA/NWS/SPC forecast, watch, or warning, and it must never be used for life-safety decisions. Always follow [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

---

## TorCast v2 Phase 8 — Marginal-Day Calibration, Missed-Tornado Size Audit & Dual-Model A/B Architecture (26 December 2026)

Full monograph & enabling defensive prior-art disclosure: [**`../docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md`**](../docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md) · Phase 8 artifacts: [`phase8/`](phase8/README.md).

- **Smooth causal live base-rate prior (`P8A_WinFr14_Uncon`):** Fit strictly on Tier 1 (`w_tab=0.640212, w_sp=0.323411, w_lfr14=0.094428, b=0.028937`). On Tier 2 OOS outbreaks: **CSI_r = 0.4109** vs. NWS Initial **0.3831**, with **statistically significantly lower FAR (52.0% vs. 58.2%, *p* = 0.0340 centered bootstrap)**. On Tier 3 now-seen diagnostic marginal days: **−27.3% warning burden** vs. 7D (*p* = 0.0034), FAR **71.3% → 67.4%**, CSI_r **0.2332 → 0.2444** (vs. NWS Initial **0.3025**). On Combined 58-day OOS (306 tor): **CSI_r = 0.3538 vs. NWS 0.3570** (*p* = 0.9220), FAR **56.7% vs. 60.3%**.
- **Exact missed-tornado EF & physical size audit:** Both `7D` and `P8A` caught **33/33 (100%) EF3+ tornadoes across Tiers 1–3**. On Combined OOS (306 tor), **88/89 (98.9%)** of `7D` misses and **101/104 (97.1%)** of `P8A` misses are weak EFU/EF0/EF1 (median finalized path **2.70 mi × 150 yd**; 91 prelim 2026 reports excluded from length/width stats).
- **Dual-Model Live Shadow A/B Testing Architecture:** Both frozen models—**Model A (`7D_Fus_EWMA_Uncon`, High-Recall / Life-Safety)** and **Model B (`P8A_WinFr14_Uncon`, Low-False-Alarm / Marginal-Calibrated)**—run side-by-side in live shadow A/B testing (live every 5 minutes via `.github/workflows/live-torcast-v2.yml`) sharing the exact same frozen 18-ch Spatial CNN + 162-feature tabular backbone at near-zero extra compute.

![TorCast v2 Phase 8 marginal-day calibration scorecard](phase8/phase8_marginal_calibration.png)

---
## TorCast v2 Phase 7A–7E Checkpoint (26 December 2026)

Full study, scripts, hash-locked manifests, frozen weights, and figures: [`phase7/`](phase7/README.md). This checkpoint is published as open-science defensive prior art (MIT code, CC-BY-4.0 weights and documentation).

Phase 7 audited the Phase 6 evaluation for causal and leakage issues (7A), expanded the 2017–2023 development archive and fixed close-range mid-level radar sampling (7B), tested causal track smoothing (7C), added an **18-channel spatial radar CNN** fused with the tabular model and a causal EWMA (7D), and ran a **preregistered, zero-retraining confirmatory test** (7E).

| Cohort | System | POD | EF2+ POD | FAR | CSI_r | CSI_c | Median lead (min) | Median cone area (km²) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1 Dev** (2017–2023, 54 days, 656 tornadoes) | **TorCast 7D fusion** | 77.1% | **92.6%** | **50.3%** | **0.4328** | **0.5343** | **24.1** | **517** |
| | NWS Initial | **81.6%** | 92.6% | 53.5% | 0.4207 | 0.4644 | 16.0 | 979 |
| **Tier 2 OOS** (2024–2025, 15 days, 205 tornadoes) | **TorCast 7D fusion** | 78.5% | **96.7%** | **53.9%** | **0.4095** | **0.5095** | **24.5** | **512** |
| | NWS Initial | **82.0%** | 96.7% | 58.2% | 0.3831 | 0.4190 | 17.0 | 1,076 |
| **Sealed Tier 3** (2025–2026, 43 marginal days, 101 tornadoes) | TorCast 7D fusion | 55.4% | **100.0%** (4/4) | 71.3% | 0.2332 | 0.3060 | **15.2** | **450** |
| | **NWS Initial** | **69.3%** | 100.0% (4/4) | **65.1%** | **0.3025** | **0.3571** | 15.0 | 794 |
| **Combined OOS** (Tier 2 + Tier 3, 58 days, 306 tornadoes) | TorCast 7D fusion | 70.9% | **97.1%** | **60.1%** | 0.3427 | **0.4349** | **21.7** | **500** |
| | NWS Initial | **77.8%** | 97.1% | 60.3% | **0.3570** | 0.3987 | 17.0 | 992 |

![TorCast v2 Phase 7E confirmatory scorecard](phase7/plots/phase7e_scorecard.png)

**What held up**

- **Beat Official NWS Initial Polygons on outbreak-dense days:** Tier 1 CSI_r **0.4328 vs 0.4207**; out-of-sample Tier 2 CSI_r **0.4095 vs 0.3831**, with **+7.5 min** median lead and **−52%** median cone area, and an EF2+ tie at 96.7%.
- **18-channel spatial radar CNN breakthrough:** the fusion beat the tabular-only model in every cohort (Tier 1, Tier 2, Sealed Tier 3, Combined OOS), including **4/4 vs 1/4** EF2+ tornadoes on Sealed Tier 3.
- **Close-range `<50 km` blind spot fixed:** lifting the old 2.7° elevation cap restored true 3–5 km mid-level sampling; `<50 km` detection on the original 21 days rose from **40.7% to 67.8%**.
- **Zero urban bias:** combined out-of-sample NLCD urban/impervious correlation **ρ = −0.0029** across 543,131 detections. Initial cones stayed **43–52% smaller** than NWS Initial.

**What did not hold up**

- **Sealed Tier 3 (marginal days) trailed NWS Initial:** CSI_r **0.2332 vs 0.3025**, POD 55.4% vs 69.3%, FAR **71.3% vs 65.1%**. Thresholds calibrated on outbreak-heavy days over-triggered on weak marginal convection, and integrated warned area-time was about 2.1× NWS Initial even though each cone was smaller. **Frozen Phase 7D did not cleanly beat NWS Initial out of sample.**
- **Next: Phase 8 marginal-day calibration** — base-rate / environmental-regime threshold calibration using the real-time storm environment, plus more marginal non-tornadic convection in training.

---

## Where TorCast v2 Beat the NWS, Where We Tied, and Where the NWS Still Leads

This section is written for readers who are **not** meteorologists.

A tornado warning is a race with three scores that all matter at once:

1. **Did the warning cover the tornado?** (hit rate)
2. **How many warnings were false alarms?**
3. **How large was the warned area, and for how long?**

The official National Weather Service issues **Tornado Warnings** (`TO.W`). On the locked 2024–2025 blind test used here — 15 storm days, 205 tornadoes, 30 of them strong (EF2 or stronger) — those official warnings remain the product people should trust for shelter decisions. TorCast v2 is a research system that draws its own storm-scale warning cones from public radar and weather data, then scores those cones with the same kind of hit / false-alarm / area math used to evaluate warnings.

**Where TorCast v2 beat the NWS**

- **Fewer false alarms than the first NWS warning polygon.** The Phase 6 headline system had a **56.3%** false-alarm rate, versus **58.8%** for official NWS initial polygons. The wider Phase 6 cone ablation did better still: **54.2%**.
- **Smaller first-warning footprint.** The Phase 6 headline cone had a median initial area of **349 km²**, versus **1,076 km²** for a typical NWS initial polygon — about one-third the size.
- **Less total warned area-time than the full NWS warning, including later updates.** Phase 6 headline used **563,807 km²-hours**, **22.1% less** than the official NWS warning union (**723,752 km²-hours**).
- **Far fewer warning episodes.** Phase 6 issued **174** episodes versus **337** official NWS tornado warnings on the same 15 days.
- **No urban “spotter bias.”** Predicted risk did not rise in cities. The Phase 6 urban-imperviousness correlation was **r = −0.026**, with a residual of **+0.0013**.

**Where TorCast v2 tied the NWS**

- **A dead heat with the first NWS polygon on the main skill score.** The Phase 6 fixed-cone ablation scored **0.378 CSI**, matching official NWS initial polygons at **0.378**. CSI (Critical Success Index) is a single number that rewards hits and punishes both misses and false alarms. A higher CSI is better.
- **Lead time close to the first NWS polygon.** Phase 6 headline median lead was **16.3 minutes**; the fixed-cone ablation reached **17.6 minutes**, slightly longer than NWS initial polygons at **17.0 minutes**.

**Where the NWS still leads**

- **Catching tornadoes.** Official NWS warnings, counting later updates, caught **87.8%** of the 205 tornadoes. Phase 6 headline caught **66.3%**. Even the wider Phase 6 cone caught **68.3%**. Missing fewer tornadoes is the NWS’s clearest remaining advantage.
- **Catching every strong tornado.** NWS warnings caught **30 of 30** EF2+ tornadoes. Phase 6 headline caught **26 of 30** (**86.7%**); the fixed-cone ablation caught **27 of 30** (**90.0%**).
- **The full updated NWS warning still has the best CSI.** Official NWS union CSI was **0.456**. Phase 6 headline CSI was **0.358**. The NWS also had a lower false-alarm rate on that full union product (**51.3%**).
- **Longer typical lead on the full warning.** NWS union median lead was **22.0 minutes**.
- **Quiet high-shear days.** Across the 4 non-tornadic test days, the NWS issued **2** warning episodes. Phase 6 headline issued **3**.

**Plain-English takeaway:** TorCast v2 Phase 6 learned to draw tighter, less trigger-happy storm cones than the first NWS polygon, and one cone-width setting tied that first polygon on CSI. The official NWS warning — especially after updates — still catches more tornadoes, including every strong tornado in this test, and still posts the highest overall CSI.

---

## Locked 2024–2025 Blind-Test Evaluation

All headline numbers below were scored **once** on years the models never trained on.

| Item | Locked value | Source |
|---|---|---|
| Radar-day windows | **100** windows across **8** WSR-88Ds | `phase2_nexrad/cache/dataset_manifest.json` |
| Radars | `KGWX`, `KDGX`, `KHTX`, `KBMX`, `KOHX`, `KMOB`, `KNQA`, `KMXX` | same |
| Range rings | 15–150 km | same |
| NEXRAD Level-II volume scans | **7,281** parsed (12,920 elevation cuts; 7,031 scans yielded ≥1 couplet) | `phase2_nexrad/summary.md` |
| Blind-test days | **15** days = **11 tornadic** + **4 high-shear non-tornadic** | `phase2_nexrad/results.json`, `phase6_loyo_ensemble/results.json` |
| Non-tornadic test days | `2024-01-12`, `2024-05-17`, `2025-05-16`, `2025-05-17` | `phase6_loyo_ensemble/results.json` |
| SPC tornadoes in the monitored test | **205** (30 EF2+) | `phase2_nexrad/results.json` |
| Official NWS `TO.W` warnings | **337** | `phase6_loyo_ensemble/results.json` |
| Test-set peeking | **Zero.** Thresholds, calibration, and warning policy were frozen before the 2024–2025 score. | phase summaries |
| Phase 6 calibration | **Zero isotonic regression.** Smooth monotone calibration only (`raw` / `platt` / `temp` / `beta`). | `phase6_loyo_ensemble/scripts/step1_loyo_ensemble_p6.py` |

Phase 6 trained a 3-year leave-one-year-out (LOYO) ensemble on **2021–2023**, froze the warning policy on those same years, then scored the locked **2024–2025** test. No 2024–2025 labels, thresholds, or calibrators were used to choose the headline system.

---

## Scientific Methodology

TorCast v1 scores a coarse **40 km × 40 km hourly grid**. TorCast v2 instead follows **individual rotating storms**.

1. **Phase 1 — MRMS rotation objects.** Detect rotating storm objects on 0.5 km MRMS `RotationTrack` rasters every 30 minutes, fuse GOES GLM lightning and HRRR environments, and draw downstream cones. This proved storm-scale footprints were possible, but 30-minute MRMS snapshots missed the 2–4 minute couplet evolution NWS forecasters watch on NEXRAD.
2. **Phase 2 — NEXRAD Level-II.** Parse WSR-88D volume scans, track Doppler velocity couplets and dual-polarization signatures, and score the same 205-tornado blind test. Urban, population, latitude, longitude, radar ID, and date features were banned.
3. **Phase 3 — Multi-radar fusion.** Combine the lowest usable beam from neighboring radars, drop drifting raw GLM levels, add temporal/vertical features, and freeze a 2-scan hysteresis warning policy on 2023.
4. **Phase 4 — Fluid-dynamics ratios and twin storms.** Compare tornadic storms with look-alike non-tornadic twins, add physically motivated ratios (stretching, swirl, streamwise vorticity, cold-pool terms), and merge cones with an NWS-like warning-update (SVS) policy.
5. **Phase 5 — HRRR profiles and smooth calibration.** Keep only stable storm-minus-inflow HRRR gradients, replace staircase isotonic calibration with smooth monotone maps, and diagnose a 2023-to-test base-rate shift that starved recall when thresholds were frozen on a single validation year.
6. **Phase 6 — LOYO-frozen ensemble.** Train 11 learners across 6 model families with leave-one-year-out folds on 2021–2023, select smooth calibration without isotonic regression, freeze the warning policy on those three years, and score 2024–2025 once.

Warning skill is reported as **episode CSI / FAR / POD**, median lead time, initial cone area, merged union area, and warned area-time in km²-hours. Official NWS scores are computed two ways:

- **NWS Init:** the first warning polygon only.
- **NWS Union:** the full warning, including later updates.

---

## Phase 1 → Phase 6 Progression vs. Official NWS

Locked 2024–2025 blind test, 205 tornadoes / 30 EF2+ / 15 days / 337 NWS `TO.W` warnings.

Phase 3–6 and NWS rows are read from `phase6_loyo_ensemble/results.json`. Phase 1 is the same-205-tornado Max-CSI score in `phase2_nexrad/results.json`. Phase 2 is the later apples-to-apples `P2_S0_baseline` re-score in `phase5_hrrr_calibration/results.json` (the series plotted in the Phase 6 breakthrough chart). Phase 2’s original locked-test Max-CSI headline was **0.251 CSI** (`phase2_nexrad/results.json`).

| System | TD POD | EF2+ POD | Episode FAR | Episode CSI (track) | Median lead | Init cone / union (km²) | Union km²-hr | Episodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NWS TO.W Union** | **87.8%** | **100.0% (30/30)** | **51.3%** | **0.4558** | **22.0 min** | 1,076 / — | 723,752 | 337 |
| **NWS TO.W Init** | 82.0% | 96.7% (29/30) | 58.8% | 0.3781 | 17.0 min | 1,076 / — | 271,478 | 337 |
| P1 MRMS Max CSI | 27.3% | 43.3% (13/30) | 91.1% | 0.0720 (0.0893) | 10.5 min | 700 / — | 145,200 | 662 |
| P2 S0 baseline | 56.6% | 73.3% (22/30) | 70.0% | 0.2439 (0.2981) | 17.3 min | 492 / 1,236 | 377,288 | 520 |
| P3 `S5f` frozen | 71.2% | 90.0% (27/30) | 64.7% | 0.3087 (0.3479) | 19.1 min | 842 / 1,794 | 508,864 | 516 |
| P4 `P3+SVS_cmp` | 62.4% | 73.3% (22/30) | 58.9% | 0.3298 (0.3784) | 16.1 min | 496 / 2,060 | 495,404 | 192 |
| P5 `Meta_P5P3_SVS` | 63.4% | 80.0% (24/30) | 59.0% | 0.3315 (0.3646) | 16.1 min | 494 / 2,113 | 514,762 | 161 |
| **P6 Headline (LOYO-frozen)** | 66.3% | 86.7% (26/30) | **56.3%** | **0.3575 (0.4086)** | 16.3 min | **349 / 2,127** | **563,807** | **174** |
| P6 Compact ≤1,200 km² | 61.0% | 83.3% (25/30) | 65.6% | 0.2821 (0.3421) | 15.3 min | 283 / 1,212 | 417,780 | 215 |
| P6 Union Challenger | 70.2% | 86.7% (26/30) | 58.4% | 0.3535 (0.4110) | 16.7 min | 355 / 2,229 | 688,121 | 178 |
| *P6 FixedCone ablation* | *68.3%* | *90.0% (27/30)* | *54.2%* | *0.3779 (0.4317)* | *17.6 min* | *453 / 2,490* | *647,527* | *168* |

### Phase 6 headline (`P6_Headline`, LOYO-frozen)

Exact JSON values, with the rounded figures used in the scorecard:

| Metric | Exact | Reported |
|---|---:|---:|
| Episode CSI (point) | 0.35754808357548085 | **0.358** |
| Episode CSI (track) | 0.40861900097943193 | **0.409** |
| Episode FAR | 0.5632183908045977 | **56.3%** |
| TD POD | 0.6634146341463415 | **66.3%** (136/205) |
| EF2+ POD | 0.8666666666666667 | **86.7% (26/30)** |
| Median pre-TD lead | 16.27521250049273 min | **16.3 min** |
| Median initial cone | 349.4670613205361 km² | **349 km²** |
| Median merged union | 2127.127811193842 km² | **2,127 km²** |
| Union area-time | 563807.3438399008 km²-hr | **563,807** (**−22.1%** vs NWS Union) |
| Episodes | 174 | **174** |
| Non-tornadic false-alarm episodes | 3 across 4 days | **3** (NWS: 2) |
| NLCD urban bias (`p6_y_any30_hyb`) | r = −0.026243055257976235; residual r = +0.0013324906079044852 | **r = −0.026 / residual +0.0013** |

Paired day-block bootstrap (`B = 1,000`) from the same JSON:

- vs Phase 5 Meta: `dCSI = +0.0277 [+0.0005, +0.0617]`, `P = 0.976`
- vs NWS Init: `dCSI = −0.0208 [−0.0670, +0.0382]`, `P = 0.201` (statistically indistinguishable on CSI); FAR `−2.4 pp`; TD POD still trails (`dPOD = −15.3 pp`, `P = 0.000`)
- vs NWS Union: `dCSI = −0.0978 [−0.1492, −0.0343]`, `P = 0.002`

### Phase 6 fixed-cone ablation (`P6_FixedCone_at_Headline`)

| Metric | Exact | Reported |
|---|---:|---:|
| Episode CSI (point) | 0.37791411042944784 | **0.378** (dead tie with NWS Init **0.378**) |
| Episode CSI (track) | 0.4317155756207675 | **0.432** |
| Episode FAR | 0.5416666666666667 | **54.2%** |
| TD POD | 0.6829268292682927 | **68.3%** |
| EF2+ POD | 0.9 | **90.0% (27/30)** |
| Median pre-TD lead | 17.60778333346049 min | **17.6 min** |
| Median initial cone | 453.44665998682626 km² | **453 km²** |
| Median merged union | 2489.515658416651 km² | **2,490 km²** |
| Union area-time | 647526.8924106278 km²-hr | **647,527** (**−10.5%** vs NWS Union) |
| Episodes | 168 | **168** |

vs NWS Init: `dCSI = +0.0002 [−0.0505, +0.0678]`, `P = 0.480`. This ablation is **not** the frozen headline; it shows that the adaptive cone tightening cost a little CSI relative to a fixed cone (`dCSI = +0.0211` for FixedCone vs Headline, `P = 1.000`).

---

## Key Plots

![Phase 6 vs Official NWS breakthrough chart](phase6_loyo_ensemble/plots/v2_phase6_vs_nws_breakthrough.png)

*Phase 1 → Phase 6 CSI/FAR progression, Roebber performance diagram, per-day CSI on the 11 tornadic test days, and warned area-time versus official NWS warnings.*

![Phase 6 outbreak maps vs NWS](phase6_loyo_ensemble/plots/v2_phase6_outbreak_maps.png)

*Side-by-side maps for 15 March 2025 (supercell / mixed outbreak) and 3 April 2025 (QLCS / multi-cell outbreak): Phase 6 headline cones versus official NWS `TO.W` union polygons and SPC tracks.*

![Phase 4 tornadic vs near-miss twin composite](phase4_fluid_dynamics/plots/twin_difference_composite.png)

*2021–2023 discovery composite: tornadic storms versus physically matched near-miss twins, including mid-level rotation, vortex stretching, and low-level couplet timing. Discovery used zero 2024–2025 test-set peeking.*

Additional phase figures live in each phase `plots/` directory.

---

## Repository Layout

```text
v2/
├── README.md                          # This document
├── phase1_mrms/                       # 30-min MRMS rotating-object pilot
├── phase2_nexrad/                     # NEXRAD Level-II couplet tracking
├── phase3_multiradar/                 # Lowest-beam multi-radar fusion
├── phase4_fluid_dynamics/             # Twin composites + fluid ratios + SVS merge
├── phase5_hrrr_calibration/           # HRRR profiles + smooth calibration
├── phase6_loyo_ensemble/              # LOYO-frozen 2021–2023 ensemble
└── phase7/                            # Phase 7A–7E checkpoint (spatial CNN, sealed Tier 3)
```

Each phase directory keeps:

- `scripts/` — research Python used to produce the phase
- `plots/` — published figures
- `results.json` — machine-readable locked-test metrics
- `summary.md` — phase scientific summary
- `cache/*.json` — lightweight manifests, ablations, and audit tables

Large binary caches (`*.parquet`, `*.npz`, model dumps) are **not** included. Scripts still contain the original research-workspace paths from the internal runs; they document the exact pipeline even when those bulky inputs are absent from Git.

---

## What TorCast v2 Is Not

- Not an official warning service. (TorCast v1, the former 30-minute 40 km grid nowcast, is retired; the live product is the 5-minute NEXRAD v2 Dual-Model A/B pipeline in [`v2/live/`](live/README.md).)
- Not an operational warning service.
- Not a CONUS-wide model. The locked test is MS/AL/TN storm windows on the eight radars listed above.
- Not free of misses. Official NWS warnings still catch more tornadoes on this test.

---

## Licensing

- **Source code** (`v2/**/scripts/*.py`): [MIT License](../LICENSE)
- **Documentation, summaries, JSON results, cache metadata, plots, manifests, and Phase 7 frozen weights:** [CC-BY-4.0](../LICENSE-WEIGHTS.md)
- **Underlying weather/radar/terrain data:** public NOAA/NWS/SPC/IEM products and the Copernicus DEM license already documented in the root README

Copyright © 2026 Reggie Dotson and TorCast Contributors.
