"""TorCast v2 Live — Frozen Dual-Model A/B Scorer & GeoJSON Cone Builder.

Loads the EXACT frozen Phase 7D / Phase 8 weights from v2/phase7/frozen_model/:
  - Spatial CNN (TorCastSpatialCNN, 51,697 params, 18 ch = 9 radar + 9 mask, seeds 42 & 137, 4-rot TTA)
  - Tabular 50/50 LightGBM + XGBoost ensemble (162 features)

Runs the backbone ONCE per active storm object, then scores BOTH frozen heads:
  - Model A (7D_Fus_EWMA_Uncon — High-Recall / Life-Safety):
      w_tab=0.676784, w_sp=0.317592, intercept=0.284443
      causal_ewma(halflife_s=270.0), policy=[0.14, 0.11, 0.36, 2]
  - Model B (P8A_WinFr14_Uncon — Low-False-Alarm / Marginal-Calibrated):
      w_tab=0.640212, w_sp=0.323411, w_lfr14=0.094428, intercept=0.028937
      strictly backward-looking 60-min w_fr14_1h, causal_ewma(halflife_s=270.0),
      policy=[0.15, 0.13, 0.38, 2]
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.special import expit, logit

# Exact frozen coefficients
MODEL_A_CFG = {
    "id": "7D_Fus_EWMA_Uncon",
    "label": "High-Recall (Life-Safety)",
    "w_tab": 0.676784,
    "w_sp": 0.317592,
    "intercept": 0.284443,
    "halflife_s": 270.0,
    "thr_e": 0.14,
    "thr_c": 0.11,
    "thr_i": 0.36,
    "k_req": 2,
}

MODEL_B_CFG = {
    "id": "P8A_WinFr14_Uncon",
    "label": "Low-False-Alarm (Marginal-Calibrated)",
    "w_tab": 0.640212,
    "w_sp": 0.323411,
    "w_lfr14": 0.094428,
    "intercept": 0.028937,
    "lookback_s": 3600.0,
    "halflife_s": 270.0,
    "thr_e": 0.15,
    "thr_c": 0.13,
    "thr_i": 0.38,
    "k_req": 2,
}

MAX_HYST_GAP_S = 660.0
MAX_EWMA_GAP_S = 900.0
CONE_W0 = 4.5
CONE_W1 = 7.5
CONE_BACK_KM = 3.5


class TorCastSpatialCNN(nn.Module):
    """Exact 51,697-param Phase 7D architecture."""

    def __init__(self, in_ch: int = 18, c1: int = 24, c2: int = 36, c3: int = 48, drop_mlp: float = 0.35):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            nn.GroupNorm(6, c1), nn.SiLU(inplace=True),
            nn.Conv2d(c1, c1, 3, padding=1, bias=False),
            nn.GroupNorm(6, c1), nn.SiLU(inplace=True),
            nn.Dropout2d(0.10),
            nn.MaxPool2d(2),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.GroupNorm(6, c2), nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.GroupNorm(6, c2), nn.SiLU(inplace=True),
            nn.Dropout2d(0.15),
            nn.MaxPool2d(2),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, padding=1, bias=False),
            nn.GroupNorm(8, c3), nn.SiLU(inplace=True),
            nn.Dropout2d(0.20),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(c3 * 3),
            nn.Dropout(drop_mlp),
            nn.Linear(c3 * 3, 48),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b1(x)
        h = self.b2(h)
        h = self.b3(h)
        g_avg = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        c_avg = h[:, :, 2:4, 2:4].mean(dim=(2, 3))
        return self.head(torch.cat([g_avg, g_max, c_avg], dim=1)).squeeze(-1)


class FrozenDualEnsemble:
    """Holds frozen Phase 7D CNN (2 seeds) + LightGBM + XGBoost models for single-pass scoring."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        meta = json.loads((self.model_dir / "tabular_features_v7d.json").read_text())
        self.features: list[str] = meta["features"]
        self.n_features = len(self.features)

        self.lgb_model = lgb.Booster(model_file=str(self.model_dir / "tabular_lgb_tier1_v7d.txt"))
        self.xgb_model = xgb.Booster()
        self.xgb_model.load_model(str(self.model_dir / "tabular_xgb_tier1_v7d.json"))

        self.cnn_models = []
        for fn in ("spatial_cnn_seed42.pt", "spatial_cnn_seed137.pt"):
            ckpt = torch.load(self.model_dir / fn, map_location="cpu", weights_only=False)
            arch = ckpt["arch"]
            net = TorCastSpatialCNN(
                in_ch=int(arch["in_ch"]),
                c1=int(arch["c1"]),
                c2=int(arch["c2"]),
                c3=int(arch["c3"]),
                drop_mlp=float(arch["drop_mlp"]),
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.cnn_models.append({
                "net": net,
                "means": np.asarray(ckpt["means"], dtype=np.float32).reshape(1, 9, 1, 1),
                "stds": np.asarray(ckpt["stds"], dtype=np.float32).reshape(1, 9, 1, 1),
                "prior_shift": float(ckpt["prior_shift"]),
            })

    def score_backbone(self, X_tab: np.ndarray, patches_int8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run tabular 50/50 + spatial CNN (2 seeds × 4-rot TTA) once.

        Returns (p_tab_raw, z_sp_cnn, p_sp_cnn).
        """
        n = len(X_tab)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z

        X_f32 = np.asarray(X_tab, dtype=np.float32)
        p_lgb = self.lgb_model.predict(X_f32)
        dm = xgb.DMatrix(X_f32, feature_names=self.features)
        p_xgb = self.xgb_model.predict(dm)
        p_tab = np.clip(0.5 * p_lgb + 0.5 * p_xgb, 1e-6, 1.0 - 1e-6)

        # 18-channel input: 9 standardized + 9 validity masks, with 4-rotation SO(2) TTA
        arr = np.asarray(patches_int8, dtype=np.int8)
        mask = (arr != -128).astype(np.float32)
        vals = arr.astype(np.float32)

        logits_sum = np.zeros(n, dtype=np.float64)
        with torch.no_grad():
            for entry in self.cnn_models:
                z9 = ((vals - entry["means"]) / np.maximum(entry["stds"], 1e-6)) * mask
                x18 = np.concatenate([z9, mask], axis=1)  # [N, 18, 24, 24]
                xt = torch.from_numpy(x18)
                l_rot = np.zeros(n, dtype=np.float64)
                for k in range(4):
                    xr = torch.rot90(xt, k, dims=(2, 3)) if k > 0 else xt
                    l_rot += entry["net"](xr).numpy().astype(np.float64) + entry["prior_shift"]
                logits_sum += l_rot / 4.0
        z_sp = logits_sum / float(len(self.cnn_models))
        p_sp = expit(z_sp)
        return p_tab, z_sp, p_sp


def fuse_raw_probs(p_tab_raw: float, z_sp_cnn: float, w_fr14_1h: float) -> tuple[float, float]:
    """Compute instantaneous fused probabilities (before EWMA) for Model A (7D) and Model B (P8A)."""
    z_tab = float(logit(np.clip(p_tab_raw, 1e-5, 1.0 - 1e-5)))
    z_a = MODEL_A_CFG["w_tab"] * z_tab + MODEL_A_CFG["w_sp"] * z_sp_cnn + MODEL_A_CFG["intercept"]
    lfr14 = math.log1p(100.0 * max(0.0, float(w_fr14_1h)))
    z_b = (
        MODEL_B_CFG["w_tab"] * z_tab
        + MODEL_B_CFG["w_sp"] * z_sp_cnn
        + MODEL_B_CFG["w_lfr14"] * lfr14
        + MODEL_B_CFG["intercept"]
    )
    return float(expit(z_a)), float(expit(z_b))


def step_causal_ewma(prev_ewma_logit: float | None, prev_ts: float | None, curr_prob: float, curr_ts: float, halflife_s: float = 270.0) -> tuple[float, float]:
    """Exact Phase 7C/7D log-odds causal EWMA step."""
    x = float(logit(np.clip(curr_prob, 1e-4, 1.0 - 1e-4)))
    if prev_ewma_logit is not None and prev_ts is not None:
        dt = max(0.0, curr_ts - prev_ts)
        if dt <= MAX_EWMA_GAP_S:
            al = 1.0 - math.exp(-math.log(2.0) * dt / halflife_s)
            ew = al * x + (1.0 - al) * prev_ewma_logit
            return ew, float(expit(ew))
    return x, float(expit(x))


def step_antiblip(hyst_state: dict[str, Any] | None, prob: float, curr_ts: float, cfg: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Exact causal hysteresis / anti-blip state machine (apply_causal_antiblip_mask)."""
    st = dict(hyst_state) if hyst_state else {"last_fire_ts": -1e18, "last_entry_ts": -1e18, "entry_streak": 0}
    thr_e, thr_c, thr_i, k_req = cfg["thr_e"], cfg["thr_c"], cfg["thr_i"], int(cfg["k_req"])
    is_active = (curr_ts - float(st["last_fire_ts"])) <= MAX_HYST_GAP_S
    if prob >= thr_e:
        st["entry_streak"] = int(st["entry_streak"]) + 1 if (curr_ts - float(st["last_entry_ts"])) <= MAX_HYST_GAP_S else 1
        st["last_entry_ts"] = float(curr_ts)
    do_fire = False
    if prob >= thr_i:
        do_fire = True
    elif is_active and prob >= thr_c:
        do_fire = True
    elif prob >= thr_e and int(st["entry_streak"]) >= k_req:
        do_fire = True
    if do_fire:
        st["last_fire_ts"] = float(curr_ts)
    return do_fire, st


def build_cone_coords_4326(lat: float, lon: float, ux: float, uy: float, L_km: float, w0: float = CONE_W0, w1: float = CONE_W1, back_km: float = CONE_BACK_KM) -> list[list[float]]:
    """Exact build_cone_4326 trapezoidal warning cone polygon ring in [lon, lat] GeoJSON order."""
    n = math.hypot(ux, uy)
    if n < 1e-6:
        ux, uy = 0.866, 0.5  # default ENE storm motion if stationary/unknown
    else:
        ux, uy = ux / n, uy / n
    px, py = -uy, ux
    c_lat = 111.132
    c_lon = 111.320 * math.cos(math.radians(lat))
    pts = [
        (-back_km * ux - w0 * px, -back_km * uy - w0 * py),
        (L_km * ux - w1 * px, L_km * uy - w1 * py),
        (L_km * ux + w1 * px, L_km * uy + w1 * py),
        (-back_km * ux + w0 * px, -back_km * uy + w0 * py),
    ]
    ring = [[round(lon + x / c_lon, 5), round(lat + y / c_lat, 5)] for x, y in pts]
    ring.append(ring[0])
    return ring


def build_cone_feature(obj: dict[str, Any], model_key: str) -> dict[str, Any]:
    """Build a valid GeoJSON Polygon Feature for one warning-firing storm object."""
    lat, lon = float(obj["lat"]), float(obj["lon"])
    spd = float(obj.get("motion_spd_ms", 16.0))
    ux, uy = float(obj.get("ux", 0.866)), float(obj.get("uy", 0.5))
    L_km = max(18.0, min(62.0, spd * 1.8))  # 30-min reach (1800s / 1000m)
    ring = build_cone_coords_4326(lat, lon, ux, uy, L_km)
    is_a = (model_key == "model_a")
    prob = float(obj["p_7d_ewma"] if is_a else obj["p_8a_ewma"])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "source": "model_a_7d" if is_a else "model_b_8a",
            "model_id": MODEL_A_CFG["id"] if is_a else MODEL_B_CFG["id"],
            "model_label": MODEL_A_CFG["label"] if is_a else MODEL_B_CFG["label"],
            "track_id": obj["track_id"],
            "radar": obj["radar"],
            "probability": round(prob, 4),
            "p_7d_ewma": round(float(obj["p_7d_ewma"]), 4),
            "p_8a_ewma": round(float(obj["p_8a_ewma"]), 4),
            "max_dbz": obj.get("max_dbz"),
            "rot_proxy": obj.get("rot_proxy"),
            "motion_spd_ms": round(spd, 1),
            "cone_length_km": round(L_km, 1),
            "valid_time_utc": obj.get("scan_time_utc"),
            "disclaimer": "Experimental research guidance only — NOT an official NOAA/NWS/SPC warning.",
        },
    }
