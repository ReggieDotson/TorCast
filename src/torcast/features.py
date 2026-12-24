"""Shared meteorological feature engineering formulas for TorCast."""

from __future__ import annotations

import numpy as np


def engineer_hrrr_extras(H: np.ndarray, h_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Compute 22 leak-free current-hour HRRR upstream gradients and max-upstream summaries.

    Parameters
    ----------
    H : np.ndarray of shape (T, C, F)
        Raw HRRR cell-level features (100 columns).
    h_names : list[str]
        Column names corresponding to the last axis of H.
    """
    idx = {n: i for i, n in enumerate(h_names)}

    def col(n: str) -> np.ndarray:
        return H[:, :, idx[n]]

    extras: list[np.ndarray] = []
    enames: list[str] = []

    def add(name: str, arr: np.ndarray) -> None:
        extras.append(arr.astype(np.float32))
        enames.append(name)

    for p in ("W120", "SW120", "S120"):
        add(f"hg_stp_{p}", col("h_stp_max") - col(f"h_{p}_stp_max"))
        add(f"hg_mlcape_{p}", col("h_mlcape_mean") - col(f"h_{p}_mlcape_mean"))
        add(f"hg_srh1_{p}", col("h_srh1_max") - col(f"h_{p}_srh1_max"))
        add(f"hg_sh6_{p}", col("h_sh6_mean") - col(f"h_{p}_sh6_mean"))
        add(f"hg_refc_{p}", col("h_refc_max") - col(f"h_{p}_refc_max"))

    add("hg_refc_W240", col("h_refc_max") - col("h_W240_refc_max"))
    add("hg_refc_SW240", col("h_refc_max") - col("h_SW240_refc_max"))
    add("hg_pwat_S120", col("h_pwat_mean") - col("h_S120_pwat_mean"))
    add("hg_mlcin_W120", col("h_mlcin_max") - col("h_W120_mlcin_max"))
    add("h_up_max_refc", np.fmax(np.fmax(col("h_W120_refc_max"), col("h_SW120_refc_max")), col("h_S120_refc_max")))
    add("h_up_max_stp", np.fmax(np.fmax(col("h_W120_stp_max"), col("h_SW120_stp_max")), col("h_S120_stp_max")))
    add("h_up_max_srh1", np.fmax(np.fmax(col("h_W120_srh1_max"), col("h_SW120_srh1_max")), col("h_S120_srh1_max")))

    return np.stack(extras, axis=-1), enames


def build_raw_physics_interactions(
    mlcape_mean: np.ndarray,
    srh05_mean: np.ndarray,
    glm_jump60: np.ndarray,
    glm_cnt60: np.ndarray,
    rot_ll60_max: np.ndarray,
    rot_ml60_max: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Compute the 7 Phase-4 cross-stream physics interactions used by the 1-6 hr champion."""
    s05_pos = np.maximum(srh05_mean, 0.0)
    rll_pos = np.maximum(rot_ll60_max, 0.0)
    I_flat = np.column_stack([
        glm_jump60 * s05_pos / 100.0,
        np.where(np.isnan(glm_cnt60), np.nan, ((glm_cnt60 > 0) & (mlcape_mean < 500.0)).astype(np.float32)),
        np.where(np.isnan(glm_cnt60), np.nan, np.where(mlcape_mean < 500.0, np.log1p(np.maximum(glm_cnt60, 0.0)), 0.0)),
        rot_ll60_max * s05_pos / 100.0,
        rot_ml60_max * s05_pos / 100.0,
        np.log1p(rll_pos) * np.sign(glm_jump60) * np.log1p(np.abs(glm_jump60)),
        rot_ll60_max * np.log1p(np.maximum(glm_cnt60, 0.0)),
    ]).astype(np.float32)
    names = [
        "x_glmjump60_x_srh05",
        "x_lowcape_flash_flag",
        "x_lowcape_flash_cnt",
        "x_rotll60_x_srh05",
        "x_rotml60_x_srh05",
        "x_rotll60_x_glmjump60",
        "x_rotll60_x_glmcnt60",
    ]
    return I_flat, names
