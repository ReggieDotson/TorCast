# TorCast

> **Live Interactive Heatmap & Demo:** [**vectorworx.io/torcast**](https://vectorworx.io/torcast) (MLOps overview & March 15, 2025 outbreak demo) · [**vectorworx.io/torcast/live**](https://vectorworx.io/torcast/live) (Live 30-minute MS/AL/TN nowcast)

**Open-source probabilistic tornado nowcasting trained entirely on public NOAA weather, radar, satellite, and terrain data.**

TorCast ships as two complementary research products:

- **TorCast v1 — Live 30-Minute Operational Grid Model.** A frozen 263-cell MS/AL/TN nowcaster that publishes 1–2 hr and 1–6 hr tornado probabilities every 30 minutes. This is the live site above.
- **TorCast v2 — Storm-Scale NEXRAD Research (Phases 1–8).** A locked 2024–2025 blind-test archive that tracks individual rotating storms and draws warning-scale cones. Full methods, scripts, JSON, and figures are in [`v2/`](v2/README.md). v2 is **not** the live operational feed.

> **⚠️ Experimental Research Disclaimer — Not an Official Warning System**  
> TorCast is an independent, open-source research project designed for scientific experimentation and situational awareness. It is **not** an official forecast product and must **never** be used as a substitute for official **NOAA/NWS/SPC** watches, warnings, or emergency management instructions. For life-safety decisions, always rely on [weather.gov](https://www.weather.gov/) and [spc.noaa.gov](https://www.spc.noaa.gov/).

> **📖 PhD-Caliber Research Monograph & Defensive Prior-Art Release (Dec 26, 2026):**  
> Read [**`docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md`**](docs/TORCAST_DISSERTATION_AND_PRIOR_ART.md) — full Phases 1–8 methods, equations, SHA-256 hashes, **Phase 8 marginal-day calibration** ([`v2/phase8/`](v2/phase8/README.md)), **exact missed-tornado EF/size audit** (**33/33 EF3+ caught**; 97–99% of OOS misses are weak EFU/EF0/EF1), and the **Dual-Model Live Shadow A/B Testing Architecture** (`7D` High-Recall + `P8A` Low-False-Alarm sharing one frozen CNN/tabular backbone). Published freely as prior art under **MIT** (code) and **CC-BY-4.0** (weights, figures, manuscript).

![TorCast Locked 2024–2025 Blind Test Evaluation](plots/test_2024_2025_evaluation.png)

---

## TorCast v2 Scorecard vs. Official NWS Tornado Warnings

Plain-English result from the locked 2024–2025 storm-scale blind test (15 days, 205 tornadoes, 30 EF2+, 337 official NWS `TO.W` warnings). Full methodology is in [`v2/README.md`](v2/README.md).

**Where TorCast v2 beat the NWS.** Phase 6 headline cones had a lower false-alarm rate than NWS initial polygons (**56.3%** vs **58.8%**), a much smaller median first cone (**349 km²** vs **1,076 km²**), **22.1%** less warned area-time than the full NWS warning union, and only **174** episodes versus **337** official warnings. Predicted risk also showed **zero urban bias** (NLCD `r = −0.026`, residual `+0.0013`).

**Where we tied.** The Phase 6 fixed-cone ablation scored **0.378 CSI**, a dead tie with NWS initial polygons at **0.378**, with **54.2%** FAR and **17.6 min** median lead.

**Where the NWS still leads.** Official warnings still catch more tornadoes (**87.8%** union POD vs Phase 6 headline **66.3%**), including **30/30** EF2+ events (Phase 6 headline **26/30**). Full NWS union CSI remains higher (**0.456** vs **0.358**), with longer typical lead (**22.0 min**) and fewer false-alarm episodes on the 4 non-tornadic test days (**2** vs **3**).

| System | TD POD | EF2+ POD | FAR | CSI (track) | Lead | Init / union km² | km²-hr | Episodes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NWS TO.W Union** | **87.8%** | **30/30** | **51.3%** | **0.456** | **22.0m** | 1,076 / — | 723,752 | 337 |
| **NWS TO.W Init** | 82.0% | 29/30 | 58.8% | 0.378 | 17.0m | 1,076 / — | 271,478 | 337 |
| v2 P1 MRMS | 27.3% | 13/30 | 91.1% | 0.072 | 10.5m | 700 / — | 145,200 | 662 |
| v2 P2 NEXRAD | 56.6% | 22/30 | 70.0% | 0.244 | 17.3m | 492 / 1,236 | 377,288 | 520 |
| v2 P3 multi-radar | 71.2% | 27/30 | 64.7% | 0.309 | 19.1m | 842 / 1,794 | 508,864 | 516 |
| v2 P4 fluid + SVS | 62.4% | 22/30 | 58.9% | 0.330 | 16.1m | 496 / 2,060 | 495,404 | 192 |
| v2 P5 Meta | 63.4% | 24/30 | 59.0% | 0.3315 | 16.1m | 494 / 2,113 | 514,762 | 161 |
| **v2 P6 Headline** | 66.3% | 26/30 | **56.3%** | **0.358 (0.409)** | 16.3m | **349 / 2,127** | **563,807** | **174** |
| *v2 P6 FixedCone* | *68.3%* | *27/30* | *54.2%* | *0.378 (0.432)* | *17.6m* | *453 / 2,490* | *647,527* | *168* |

![TorCast v2 Phase 6 vs Official NWS](v2/phase6_loyo_ensemble/plots/v2_phase6_vs_nws_breakthrough.png)

![TorCast v2 Phase 6 outbreak maps](v2/phase6_loyo_ensemble/plots/v2_phase6_outbreak_maps.png)

The live operational product remains **TorCast v1** at [vectorworx.io/torcast/live](https://vectorworx.io/torcast/live).

---

## TorCast v2 Phase 7A–7E Checkpoint (26 December 2026)

Full study, scripts, hash-locked manifests, frozen weights, and figures: [`v2/phase7/`](v2/phase7/README.md). This checkpoint is published as open-science defensive prior art (MIT code, CC-BY-4.0 weights and documentation).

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

![TorCast v2 Phase 7E confirmatory scorecard](v2/phase7/plots/phase7e_scorecard.png)

**What held up**

- **Beat Official NWS Initial Polygons on outbreak-dense days:** Tier 1 CSI_r **0.4328 vs 0.4207**; out-of-sample Tier 2 CSI_r **0.4095 vs 0.3831**, with **+7.5 min** median lead and **−52%** median cone area, and an EF2+ tie at 96.7%.
- **18-channel spatial radar CNN breakthrough:** the fusion beat the tabular-only model in every cohort (Tier 1, Tier 2, Sealed Tier 3, Combined OOS), including **4/4 vs 1/4** EF2+ tornadoes on Sealed Tier 3.
- **Close-range `<50 km` blind spot fixed:** lifting the old 2.7° elevation cap restored true 3–5 km mid-level sampling; `<50 km` detection on the original 21 days rose from **40.7% to 67.8%**.
- **Zero urban bias:** combined out-of-sample NLCD urban/impervious correlation **ρ = −0.0029** across 543,131 detections. Initial cones stayed **43–52% smaller** than NWS Initial.

**What did not hold up**

- **Sealed Tier 3 (marginal days) trailed NWS Initial:** CSI_r **0.2332 vs 0.3025**, POD 55.4% vs 69.3%, FAR **71.3% vs 65.1%**. Thresholds calibrated on outbreak-heavy days over-triggered on weak marginal convection, and integrated warned area-time was about 2.1× NWS Initial even though each cone was smaller. **Frozen Phase 7D did not cleanly beat NWS Initial out of sample.**
- **Next: Phase 8 marginal-day calibration** — base-rate / environmental-regime threshold calibration using the real-time storm environment, plus more marginal non-tornadic convection in training.


---

## What TorCast Is & What It Achieves

### What Problem Does TorCast Solve?
Tornadoes are notoriously rare and hard to pinpoint ahead of time. TorCast takes a map of **Mississippi, Alabama, and Tennessee** divided into **263 equal-size grid squares** (each 40 km × 40 km, or roughly 25 miles × 25 miles). Every hour, it reads publicly available weather data — surface stations, high-resolution computer weather analyses (HRRR), lightning flashes seen from space (GOES-16/19), Doppler radar rotation tracks (MRMS), active NWS warning polygons, and local terrain/water maps — and outputs a **calibrated tornado probability** for every square over the next **1–2 hours** and **1–6 hours**.

It runs strictly on **free, public government data with zero API keys required**, and every historical feature obeys strict *no-peeking* rules (no future weather data, no post-event reports).

### How Accurate Is It? (Locked 2024–2025 Blind Test)
To keep ourselves honest, the final models were trained only on **2015–2021**, tuned and selected on **2022–2023**, and then tested **once** on two completely unseen years — **2024 and 2025** (**4,612,494 square-hours**, zero retraining, zero retuning, zero recalibration):

| Forecast Window | Frozen Model | Tornadoes Caught in Top 1% Highest-Risk Squares | Within-Hour Recall@20 (Top 20 of 263 Squares) | Lift Over Random Guessing | ROC-AUC | PR-AUC (ISO / Beta) | Calibration Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| **1–2 hours ahead** | `P4_0` (577 features) | **91.9%** | **81.5%** *(80.9% clipped)* | **871.6×** *(857.8× clipped)* | **0.9947** | **0.06085 / 0.06573** *(clipped: 0.05988 / 0.06134)* | **0.987** *(~exact)* |
| **1–6 hours ahead** | `P4_4` (622 features) | **86.2%** | **56.1%** | **297.5×** *(310.7× Beta)* | **0.9903** | **0.09700 / 0.10131** | **0.928** |

What those numbers mean in everyday terms:
- **Pinpointing risk:** For 1–2 hour forecasts, flagging just the **top 1% highest-risk squares** across the map still captures **nearly 92% of all tornadoes** that occur. Putting it another way, ranking the 263 squares every hour puts **more than 8 out of 10 tornadoes** inside the top 20 squares.
- **Honest probabilities:** A calibration ratio near **1.00** means the probabilities actually mean what they say. On the 1–2 hr model (`0.987`), when TorCast gives a group of squares a ~10% chance, tornadoes actually occur in ~10% of those square-hours.
- **Huge jump over baselines:** On the unseen 2024–2025 test, the 1–6 hr model outperformed the surface-only baseline by **3.2×** (`0.02997 → 0.09700` PR-AUC) and significantly beat the previous Phase 3 champion by **+0.00297 PR-AUC** (`p = 0.004`) and **+0.00219 Brier Skill Score** (`p = 0.020`).

### Wait — Why Is a PR-AUC of 0.06–0.10 Actually Strong?
People used to everyday classification tasks often expect scores like 0.85 or 0.95. That intuition breaks down on extreme rare events:
- In 2024–2025, a tornado occurred in only **0.0326%** of 1–6 hr square-hours (**roughly 1 in 3,067**) and **0.0070%** of 1–2 hr square-hours (**roughly 1 in 14,325**).
- A random guesser earns a PR-AUC equal to that tiny base rate (`0.00033` for 1–6 hr, `0.00007` for 1–2 hr).
- Reaching **0.097** (1–6 hr) and **0.061** (1–2 hr) therefore represents a **298×** and **872×** concentration of true tornado risk above the background rate — while also maintaining ROC-AUCs above **0.990**.

### Important Honest Limitations
- **Regional scope:** Trained and tested only on **MS, AL, and TN** (263 cells). Applying it elsewhere requires regional retraining and validation.
- **Coarse scale:** Outputs **hourly 40 km × 40 km** probabilities — situational awareness, *not* storm-scale warning polygons.
- **Known reporting bias:** Our audit of 2001–2023 SPC tracks shows weak EF0/EF1 tornado counts correlate partly with urban/population density (spotter bias). Strong EF2+ tornadoes do not show that nighttime bias. See [docs/REPORT.md](docs/REPORT.md#53-nlcd-urban--water-spotter-bias-audit-20012023-3883-tornadoes-latlon-partial-corr) and [MODEL_CARD.md](MODEL_CARD.md).
- **Short satellite/radar archive:** GOES GLM began Feb 2018 and MRMS rotation tracks began Oct 2020, so the training window contained limited history for those streams.

---

## Quick Start

### 1. Install
Requires Python 3.10+.

```bash
git clone https://github.com/ReggieDotson/TorCast.git
cd TorCast
pip install -e .
```

For live NOAA feed pulls and plotting extras:
```bash
pip install -e ".[live]"
```

### 2. Run Offline Sample Inference & Verify Exact Parity (Zero Downloads)
TorCast ships with a real 2-hour sample fixture (`examples/sample_features.parquet`: one peak outbreak hour from **March 15, 2025 21:00 UTC** and one quiet active-gate hour from **February 12, 2024 19:00 UTC**).

```bash
python scripts/predict.py --sample
```

Expected output checks both frozen champions (`P4_4` 1–6 hr and `P4_0` 1–2 hr) against reference blind-test predictions and prints:
- `max |diff| < 1e-7` across both Isotonic and Beta calibrators
- `Parity status: PASS (exact match)`

### 3. Check All Live Public NOAA Feeds (No API Key Needed)
```bash
python scripts/live_nowcast.py --check-feeds
```

To pull live public ASOS observations, NWS warning metadata, and AWS S3 object manifests for a target UTC hour:
```bash
python scripts/live_nowcast.py --time 2025-03-15T21:00Z --output-dir outputs/live_sample --dry-run
```

### 3b. Run the 30-minute live nowcast
Install the live extras, then score the latest available UTC hour from public NOAA/IEM/AWS feeds:

```bash
pip install -r requirements-live.txt
python scripts/run_live_inference.py --output-dir /tmp/torcast-live
```

This writes `latest.json` (263 MS/AL/TN cells) and `latest-heatmap.png`. The GitHub Actions workflow `.github/workflows/live-nowcast.yml` repeats that job every 30 minutes and publishes both files to the orphan `live-data` branch.

### 4. Use TorCast in Python
```python
import pandas as pd
from torcast import load_models, predict_from_features

models = load_models()  # loads torcast_1_6h_p4_4.joblib, torcast_1_2h_p4_0.joblib, and stage1 gate
features = pd.read_parquet("examples/sample_features.parquet")
stage1 = pd.read_parquet("examples/sample_stage1_features.parquet")

preds = predict_from_features(features, stage1_df=stage1, models=models)
print(preds[["valid_time_utc", "cell_id", "state", "p_1_6h_iso", "p_1_2h_iso_clipped", "rank_1_6h"]].head())
```

---

## Verified Public Data Sources (No API Keys Required)

| Dataset | Public Endpoint / Bucket | Cadence / Resolution | License |
|---|---|---|---|
| **SPC Tornado Tracks** | [spc.noaa.gov/climo/reports/](https://www.spc.noaa.gov/climo/reports/) & [SVRGIS 1950–2025](https://www.spc.noaa.gov/wcm/data/1950-2025_torn.csv.zip) | Event-level lat/lon, UTC, EF rating | Public Domain |
| **ASOS Surface Stations** | [IEM ASOS](https://mesonet.agron.iastate.edu/request/download.phtml) (`cgi-bin/request/asos.py`) | Hourly obs (52 stations → 40 km grid) | Public Domain (NOAA/NWS via IEM) |
| **NOAA HRRR (`wrfsfcf00`, `t−2h`, `wrfnatf00`)** | `https://noaa-hrrr-bdp-pds.s3.amazonaws.com` | 3 km native → 40 km cell stats, hourly | NOAA Open Data (Public Domain) |
| **NWS Warning Polygons (`TO.W` / `SV.W`)** | [IEM Watch/Warn GIS](https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml) (`cgi-bin/request/gis/watchwarn.py`) | Polygon-level UTC issue/expire | Public Domain (NOAA/NWS via IEM) |
| **GOES-16 / GOES-19 GLM Lightning** | `https://noaa-goes16.s3.amazonaws.com` (< 2025-04-07) & `https://noaa-goes19.s3.amazonaws.com` (≥ 2025-04-07) | 20 s flashes → 15/60-min cell counts | NOAA Open Data (Public Domain) |
| **MRMS Doppler Rotation Tracks** | `https://noaa-mrms-pds.s3.amazonaws.com` | ~1 km CONUS azimuthal shear | NOAA Open Data (Public Domain) |
| **Copernicus DEM GLO-90** | `https://copernicus-dem-90m.s3.amazonaws.com` | 90 m terrain relief & slope | Copernicus Open License |
| **Natural Earth 10m Physical** | [naciscdn.org/naturalearth/10m/physical/](https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip) | Rivers, lakes, coastline, ocean | Public Domain |
| **USGS NLCD (2001/2011/2021)** | [mrlc.gov/data](https://www.mrlc.gov/data) (GeoServer WCS) | 240 m imperviousness & land cover | USGS Public Domain |
| **U.S. Census State Boundaries** | [cb_2023_us_state_500k.zip](https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip) | State polygons (EPSG:5070) | Public Domain |

Full provenance, exact object patterns, coverage stats, and documented gaps (including why historical NEXRAD VWP is replaced by HRRR native-level 0–500 m SRH) are in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

---

## Repository Layout

```text
TorCast/
├── README.md                          # Plain-English summary, quick start, verified links
├── MODEL_CARD.md                      # Intended use, metrics, biases, safety guidance
├── LICENSE                            # MIT License (source code)
├── LICENSE-WEIGHTS.md                 # CC-BY-4.0 (trained weights, static tables, docs)
├── pyproject.toml                     # Installable Python package (torcast)
├── requirements.txt
├── requirements-live.txt
├── models/
│   ├── torcast_1_6h_p4_4.joblib       # Frozen 1–6 hr champion (P4_4, 622 features, 7.2 MB)
│   ├── torcast_1_2h_p4_0.joblib       # Frozen 1–2 hr champion (P4_0, 577 features, 10.6 MB)
│   └── stage1_gate_p1a_y16.joblib     # Frozen Stage 1 active-hour gate (threshold 0.0012)
├── src/torcast/                       # Inference, calibration, grid helpers, live feed client
├── scripts/
│   ├── predict.py                     # Offline inference & parity verification CLI
│   ├── live_nowcast.py                # Live public NOAA feed check & manifest puller
│   └── run_live_inference.py          # 30-minute live NOAA nowcast runner
├── data/static/                       # 263-cell grid, terrain, NLCD, station/HRRR lookups, ≤2021 priors
├── examples/                          # Real 2-hour sample fixture + reference predictions
├── docs/
│   ├── REPORT.md                      # Full scientific evaluation report (2015–2025)
│   └── DATA_PROVENANCE.md             # Complete public endpoint, coverage, and gap audit
├── metrics/                           # Machine-readable test, validation, inventory & bias JSONs
├── plots/                             # Blind test, Phase 4, and Phase 3 evaluation charts
├── research/                          # Sanitized reproducible Phase 1a–4 & blind-test scripts
└── v2/                                # TorCast v2 Phases 1–7 storm-scale NEXRAD research (Phase 7 checkpoint in v2/phase7/)
```

---

## Documentation & Deep Dives

- **[Full Scientific Report (`docs/REPORT.md`)](docs/REPORT.md):** Complete methodology, anti-leakage protocol, 5-day block bootstrap tests, outbreak case studies, full feature inventory, and spotter-bias audit.
- **[Model Card (`MODEL_CARD.md`)](MODEL_CARD.md):** Intended/out-of-scope uses, fairness/reporting bias notes, calibration details, and versioned model specs.
- **[Data Provenance (`docs/DATA_PROVENANCE.md`)](docs/DATA_PROVENANCE.md):** Every verified NOAA/IEM/AWS/USGS/Copernicus endpoint, temporal coverage, and archive gap.
- **[TorCast v2 Research Archive (`v2/README.md`)](v2/README.md):** Storm-scale Phases 1–6 methods, locked 2024–2025 NWS benchmark, plots, and per-phase scripts/results.
- **[TorCast v2 Phase 7A–7E Checkpoint (`v2/phase7/README.md`)](v2/phase7/README.md):** Spatial radar CNN fusion, audited causal evaluation, and the preregistered sealed Tier 3 confirmatory test.

## Licensing

- **Source code:** [MIT License](LICENSE) — Copyright © 2026 Reggie Dotson and TorCast Contributors.
- **Model weights, static feature tables, documentation, and TorCast v2 results/plots:** [CC-BY-4.0](LICENSE-WEIGHTS.md).
- **Underlying public weather/terrain data:** Public Domain (NOAA/NWS/SPC/IEM/USGS/Natural Earth/Census) and Copernicus Open License (DEM GLO-90, attribution required).
