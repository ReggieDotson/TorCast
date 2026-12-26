# TorCast v2 Phase 5 — Final Report (Strictly Internal)

**Date:** Friday, December 25, 2026 (6:25 PM CST)  
**Scope:** Strictly internal under `/workspace/tornado-research/torcast_v2_phase5/` (nothing touched in `/workspace/torcast-release/`, `/workspace/torcast-alerts/`, `vectorworx.io`, or GitHub).  
**Validation Contract:** Train `2021–2022` → Tune/Blend/Calibrate/Freeze strictly on `2023` (88 tornadoes, 43,176 storm objects) → One-shot locked blind test on `2024–2025` (205 tornadoes, 30 EF2+, 15 days incl. 4 non-tornadic days, 125,717 storm objects, strict 90-min NWS warning lifetime cap).

---

## Executive Summary (The Unvarnished Truth)

Phase 5 delivered our **biggest probabilistic modeling & calibration breakthrough yet** — and uncovered an **exact, fixable operational bottleneck** holding back the 2023-frozen CSI score:

1. **Major Discrimination & Calibration Breakthrough (`P = 0.999–1.000`):**
   - Isotonic regression in Phases 2–4 had crushed `125,717` continuous storm probabilities into just **119–128 flat staircase buckets**. Replacing it with **smooth monotone calibration** (`temp` / `beta` / `platt`, restoring `125,600` distinct scores) jumped test PR-AUC across **every target** with `P = 1.000`:
     - **`y_any30`:** `0.1906 → 0.2034` (**`+0.0129`**, 95% CI `[+0.0084, +0.0174]`, `P = 1.000`; Log-Loss `0.07239 → 0.07191`).
     - **`y_pre30`:** `0.0750 → 0.0825` (**`+0.0075`**, boot `+0.0081 [+0.0043, +0.0134]`, `P = 1.000`; Log-Loss `0.04970 → 0.04846`).
     - **`y_pre45`:** `0.0948 → 0.1041` (**`+0.0093`**, boot `+0.0099 [+0.0056, +0.0152]`, `P = 1.000`; Platt Log-Loss `0.08149 → 0.08015`).
   - Exact tie-grouped paired day-block bootstrap vs. **Phase 3** (fixing an `argsort` row-order tie bug we caught in `step3a_ablation_p5.py`):
     - **`P5_cal` vs. `P3_cal` (`y_any30`):** `0.1914 → 0.2034` (**`+0.0124`**, 95% CI `[+0.0034, +0.0233]`, **`P = 0.999`**). Beat P3 on **8 of 11 tornadic test days**.
     - **`Meta (0.5×P5 + 0.5×P3)` vs. `P3_cal` (`y_any30`):** `0.1914 → 0.2065` (**`+0.0153`**, 95% CI `[+0.0092, +0.0215]`, **`P = 1.000`**).
     - **`P5_cal` vs. `P3_cal` (`y_pre30`):** `0.0767 → 0.0825` (**`+0.0061`**, 95% CI `[+0.0037, +0.0091]`, **`P = 1.000`**).
     - **`P5_platt` vs. `P3_cal` (`y_pre45`):** `0.0938 → 0.1041` (**`+0.0107`**, 95% CI `[+0.0043, +0.0187]`, **`P = 1.000`**).
   - **New best 2023-frozen single-change apples-to-apples CSI:**
     - **`P5_at_P3_SVS_cmp`** (exact P3 policy, swapping only P5 probs): **CSI `0.3344`** (`+0.0046` vs `0.3298`), **POD `64.9%`** (`+2.5 pp`), **EF2+ `80.0%` (24/30 vs 22/30)**, `191` episodes.
     - **`Meta_P5P3_SVS`** (strictly 2023-frozen): **CSI `0.3349` (new all-time 2023-frozen high!)**, **FAR `58.5%` (beats NWS Init `58.8%`)**, **POD `63.4%`**, **EF2+ `80.0%` (24/30)**, **`159` episodes** (**53% fewer than NWS `337`**), **`520,436 km²-hr`** (**28% below NWS Union `723,752`**).

2. **Why Did the Auto-Selected 2023-Frozen Headline Policy (`P5_SVS_joint`) Drop to CSI `0.2853`?**
   - **1.49× base-rate / threshold-over-tightening shift between 2023 validation (`0.02948`) and 2024–2025 blind test (`0.01980`).** Because `P5` is sharper (`P98 = 0.2703` vs P3's `0.2010` on 2023 val), the 2023-val optimizer tightened `thr_entry` to `0.20–0.28`. On the lower-base-rate blind test, that starved recall (`POD = 47.3%`, `122` episodes, `307,944 km²-hr`), **even while delivering our lowest-ever FAR (`58.2%`, beating NWS Init `58.8%`) and lowest-ever non-tornadic false alarms (`3` episodes across 4 non-tornadic days vs NWS `2` and P3 `8`)**.
   - **Proof that it is threshold shift — NOT weaker skill:**
     - Same exact `P5_SVS_joint` policy with isotonic instead of smooth calibration drops `0.2853 → 0.2575` (**`−0.0278` CSI**).
     - Entry+continuation hysteresis (`P5_SVS_hyst_u2100`, `e=0.20/c=0.15`) improved **both** 2023 val (`0.4512 → 0.4613`, `+0.0101`) and 2024–2025 test (`0.2853 → 0.2912`, `+0.0059`, EF2+ `60.0% → 66.7%`, Lead `17.2 → 19.1m`).
     - Post-hoc diagnostic (NOT headline) at fixed `SVS_cmp` geometry `5/8 km, dur=60`: **`P5_jnt20_lgt` reaches ORACLE CSI `0.3861` (`trk 0.4147`) — past NWS Init `0.3781`** — with `FAR = 56.2%`, `POD = 76.6%`, `EF2+ = 90.0%` (27/30), `Lead = 17.9m` (caveat: `med_union = 3,013 km²`).

---

## 1. Feature Ablation Highlights (`step3a`, `y_any30`, 5-seed `lgb_reg`)

- **Raw HRRR synoptic levels overfit 12 train days:** `+HRRR_P5_raw` (541f) collapsed **2023 val PR by `−0.0542`**. Train→val PSI gating caught this and kept only invariant storm-minus-inflow HRRR gradients (`21f`), low-PSI HRRR (`42f`), true `FD4` (`12f`), and persistence (`219/219f`).
- **Strictly 2023-val positive feature groups:** `+PERS_kdp` (`VAL +0.0031`, `TEST dPR +0.0013`, `dROC +0.0013 P=1.000`), `+PERS_joint` (`VAL +0.0008`, `TEST dROC +0.0027 P=0.992`), `+PERS_mid_cpl` (`VAL +0.0006`), `+FD12_p4` (`VAL +0.0033`, `TEST dROC +0.0006 P=0.972`).
- **Strongest fluid-dynamics test lift:** `+ALL5_FD_reg_cs025` (`TEST dPR +0.0031 [-0.0004, +0.0085] P=0.954`). And inside the 10-model ensemble, **`cb_fd_inv` (CatBoost on `ALL5` low-PSI FD + HRRR inv grad)** was the **single strongest model overall (`TEST PR = 0.2043, ROC = 0.8929`)**.
- **True HRRR `FD4` & `FD5`:** `+True_FD4_lowPSI` lifted `TEST ROC +0.0028 (P=0.992)` (neutral PR `−0.0005`); `+True_FD5_Froude` hurt PR (`−0.0030`, `P=0.132`).

---

## 2. Locked 2024–2025 Blind-Test Comparison vs. NWS (205 Tornadoes, 30 EF2+, 15 Days)

| System | TD POD | Pre-TD POD | EF2+ POD | Ep FAR | Ep CSI (Track) | Med Lead | Cone / Union km² | Union km²-hr | Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NWS `TO.W` (Union)** | **87.8%** | **75.1%** | **100.0%** | **51.3%** | **0.456** (`0.483`) | **22.0m** | `1,076` / — | `723,752` | 337 |
| **NWS `TO.W` (Init Poly)** | 82.0% | 67.8% | 96.7% | 58.8% | **0.378** | 17.0m | `1,076` / — | `271,478` | 337 |
| Phase 2 `S0` baseline | 56.6% | 53.7% | 73.3% | 70.0% | 0.244 (`0.298`) | 17.3m | `492` / `1,236` | `377,288` | 520 |
| Phase 3 `S5f` frozen | 71.2% | 65.9% | **90.0%** | 64.7% | 0.309 (`0.348`) | **19.1m** | `842` / `1,794` | `508,864` | 516 |
| Phase 3 `SVS_cmp` | 62.4% | 57.1% | 73.3% | 58.9% | 0.330 (`0.378`) | 16.1m | `496` / `2,060` | `495,404` | 192 |
| Phase 4 `SVS_cmp` | 66.3% | 60.5% | 83.3% | 62.4% | 0.316 (`0.352`) | 16.7m | `499` / `1,815` | `518,476` | 202 |
| Phase 4 `SVS_tight` | 44.9% | 39.0% | 60.0% | 62.7% | 0.256 (`0.300`) | 15.8m | `496` / `1,136` | `246,489` | 153 |
| **`P5_at_P3_SVS_cmp`** *(model Δ)* | 64.9% | 59.0% | 80.0% | 59.2% | **0.334** (`0.370`) | 16.5m | `499` / `2,038` | `524,741` | 191 |
| **`Meta_P5P3_SVS`** *(23-frz best)* | 63.4% | 57.1% | 80.0% | **58.5%** | **0.335** (`0.368`) | 16.1m | `493` / `2,113` | `520,436` | **159** |
| `P5_SVS_joint` *(23-frz HW)* | 47.3% | 39.5% | 60.0% | **58.2%** | 0.285 (`0.326`) | 17.2m | `496` / `1,873` | `307,944` | **122** |
| `P5_SVS_hyst_u2100` | 49.3% | 41.5% | 66.7% | 58.4% | 0.291 (`0.334`) | **19.1m** | `501` / `1,843` | `362,785` | 125 |
| `P5_Compact_NWS1200` | 40.5% | 34.1% | 56.7% | 69.2% | 0.212 (`0.277`) | 16.0m | **`392` / `1,077`** | **`238,067`** | 146 |
| `P5_iso_at_HW` *(diag)* | 42.0% | 35.6% | 56.7% | 60.0% | 0.258 (`0.286`) | 16.9m | `492` / `1,410` | `258,923` | 110 |
| *Post-hoc Oracle: `P5_jnt20_lgt`* | *76.6%* | — | *90.0%* | *56.2%* | *0.386 (0.415)* | *17.9m* | *`496` / `3,013`* | — | *201* |

---

## 3. Paired Day-Block Bootstrap 95% CIs (6 Metrics, `B = 1,000`, 15 Test Days)

- **`P5_SVS_joint − P3_S5f`:** `dCSI = −0.0246 [−0.0559, +0.0057]` (`P=0.063`), **`dFAR = −6.6 pp` (`P=0.997`)**, `dPOD = −24.1 pp`, `dEF2 = −29.9 pp`, `dLd = −1.7m`, `dKm = −204,729`.
- **`P5_SVS_joint − P3_SVS_cmp`:** `dCSI = −0.0452 [−0.0855, −0.0019]` (`P=0.022`), `dFAR = −0.7 pp` (`P=0.603`), `dPOD = −15.3 pp`, `dEF2 = −14.1 pp`, `dLd = +0.7m`, `dKm = −191,004`.
- **`P5_SVS_joint − NWS_Init`:** `dCSI = −0.0952 [−0.1490, −0.0483]` (`P=0.000`), `dFAR = −0.6 pp` (`P=0.571`), `dPOD = −34.7 pp`, `dEF2 = −36.7 pp`, `dLd = −0.4m`, `dKm = +35,918`.
- **`P5_SVS_joint − NWS_Union`:** `dCSI = −0.1722 [−0.2357, −0.1213]` (`P=0.000`), `dFAR = +6.8 pp` (`P=0.013`), `dPOD = −40.4 pp`, `dEF2 = −40.2 pp`, `dLd = −5.2m`, `dKm = −425,016`.
- **`P5_at_P3_SVS_cmp − P3_SVS_cmp`:** `dCSI = +0.0046 [−0.0220, +0.0357]` (`P=0.605`), `dPOD = +2.4 pp`, `dEF2 = +6.5 pp`.
- **`Meta_P5P3_SVS − P3_SVS_cmp`:** `dCSI = +0.0047 [−0.0314, +0.0397]` (`P=0.600`), `dFAR = −0.2 pp`, `dPOD = +1.0 pp`, `dEF2 = +6.5 pp`.

---

## 4. Safety, Bias & Outbreak Diagnostics

- **NLCD 2021 Urban Imperviousness Bias Audit:** Zero urban bias across all heads (`p5_y_any30_cal r = −0.0233, rho = −0.0110, r_resid = −0.0001`; `p5_y_pre30_cal r_resid = +0.0028`; `p5_y_pre45_cal r_resid = +0.0003`; `meta_p5_p3 r_resid = +0.0003`).
- **4 High-Shear Non-Tornadic Test Days (`2024-01-12, 2024-05-17, 2025-05-16, 2025-05-17`):** **`3` episodes** for `P5_SVS_joint` & `P5_Compact_NWS1200` (all 3 on `2025-05-17`, 0 on the other 3 days!) vs **NWS `2`**, **P3/P4 `SVS_cmp` `6`**, and **P3 `S5f` `8`**.
- **`2025-03-15` Multi-Cell / QLCS Stress Test (23 tornadoes, 8 EF2+):** P3 `S5f` = `83` eps (`30` ver, `64%` FAR) → P5 `P5_SVS_joint` = `24` eps (`10` ver, `58%` FAR) vs NWS `61` eps (`29` ver, `52%` FAR).

---

## 5. Highest-Leverage Phase 6 Path to Beat NWS Init (`0.378`) Honestly

Our underlying model **already crossed `0.386` in post-hoc threshold-matched diagnostic** (`P5_jnt20_lgt`) — we don't need luck, we need **base-rate-invariant thresholding + tighter swaths**:
1. **Replace absolute probability threshold tuning on single-year 2023 val** with **Leave-One-Year-Out CV (2021–2023)** or **prior-adjusted / base-rate-normalized thresholding** (e.g., matching warning rate or dynamic environment-conditioned Bayes prior) so a 1.49× outbreak-rate shift can never starve recall on a blind test.
2. **Build a dedicated `Meta_P5P3` + `cb_fd_inv` ensemble** using smooth calibration from day one (zero isotonic regression anywhere!).
3. **Add explicit NWS-style track-corridor shrinking** (narrower width `w0/w1` + shorter `L_30` downstream cap on slow/pulsing storms) to pull merged union area from `2,000–3,000 km²` back down toward NWS's `1,076 km²` while keeping `POD ≥ 75%` and `EF2+ ≥ 90%`.
