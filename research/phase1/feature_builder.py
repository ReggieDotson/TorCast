"""Shared, zero-leakage feature builder for Phase 1a (ASOS surface + upstream lags + terrain + time).

Used identically by training, full-grid validation (2022-2023), locked test (2024-2025), and future live inference.
"""
from __future__ import annotations
import os

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(os.environ.get("TORCAST_WORKSPACE", ".")) / "phase1"
DATA_DIR = BASE / "data"

CUBE_OFFSET = 12  # station_cube starts 12 hours before 2015-01-01 00:00 UTC (at 2014-12-31 12:00 UTC)

TERRAIN_COLS = [
    "center_lat", "center_lon",
    "elev_mean_m", "elev_std_m", "elev_relief_m", "elev_p90_minus_p10_m",
    "slope_mean_deg", "slope_p90_deg", "elev_local_anom_m",
    "dist_river_km", "dist_lake_km", "dist_water_km", "dist_coast_km",
    "water_area_frac", "river_length_km",
]

LOCAL_LAG0_VARS = ["temp_c", "dwp_c", "depress_c", "relh", "pres_hpa", "u_ms", "v_ms", "wspd_ms", "p01i_mm", "theta_e_k"]
LOCAL_LAG_OTHER_VARS = ["temp_c", "dwp_c", "depress_c", "pres_hpa", "u_ms", "v_ms", "wspd_ms", "theta_e_k"]
LOCAL_OTHER_LAGS = [1, 3, 6]

UP_NEAR_PROBES = ["W120", "SW120", "S120"]
UP_NEAR_VARS = ["temp_c", "dwp_c", "pres_hpa", "u_ms", "v_ms", "theta_e_k"]
UP_NEAR_LAGS = [0, 1, 3, 6]

UP_FAR_PROBES = ["W240", "SW240", "S240"]
UP_FAR_VARS = ["temp_c", "dwp_c", "pres_hpa", "v_ms", "theta_e_k"]
UP_FAR_LAGS = [0, 3, 6]


class SurfaceFeatureStore:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.grid = pd.read_parquet(data_dir / "grid_cells.parquet").sort_values("cell_id").reset_index(drop=True)
        self.n_cells = len(self.grid)
        self.terrain_mat = self.grid[TERRAIN_COLS].to_numpy(dtype=np.float32)

        w_npz = np.load(data_dir / "idw_weights.npz")
        self.vars = list(w_npz["vars"])
        self.var_idx = {v: i for i, v in enumerate(self.vars)}
        self.weights = {
            k[2:]: w_npz[k].astype(np.float32)
            for k in w_npz.files if k.startswith("W_")
        }
        # Load raw station cube (96444, 52, 10) float32 ~200 MB
        self.cube = np.load(data_dir / "station_cube.npy")
        self.cube_nan_mask = np.isfinite(self.cube).astype(np.float32)
        self.cube_zero = np.nan_to_num(self.cube, nan=0.0).astype(np.float32)

        # Precompute time encodings for 2015-01-01 00Z..2025-12-31 23Z (96,432 hours)
        hours = pd.date_range("2015-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h", tz="UTC")
        doy = hours.dayofyear.to_numpy(dtype=np.float32)
        hr = hours.hour.to_numpy(dtype=np.float32)
        self.time_feats = np.column_stack([
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * hr / 24.0),
            np.cos(2.0 * np.pi * hr / 24.0),
        ]).astype(np.float32)

        # Cache per-probe interpolated cubes lazily? Better: interpolate a single (hour, probe, var) slice on demand in BLAS!
        self._feature_names = self._compute_feature_names()

    def _compute_feature_names(self) -> list[str]:
        names = ["doy_sin", "doy_cos", "hour_sin", "hour_cos"]
        names.extend(TERRAIN_COLS)
        for v in LOCAL_LAG0_VARS:
            names.append(f"loc_L0_{v}")
        for lag in LOCAL_OTHER_LAGS:
            for v in LOCAL_LAG_OTHER_VARS:
                names.append(f"loc_L{lag}_{v}")
        # Trends & cumulative precip
        for v in ["pres_hpa", "temp_c", "dwp_c", "depress_c", "theta_e_k", "v_ms", "wspd_ms"]:
            names.append(f"loc_d3h_{v}")
            names.append(f"loc_d6h_{v}")
        names.extend(["loc_precip_sum3h", "loc_precip_sum6h", "loc_lcl_proxy_m"])
        # Upstream near & far
        for p in UP_NEAR_PROBES:
            for lag in UP_NEAR_LAGS:
                for v in UP_NEAR_VARS:
                    names.append(f"{p}_L{lag}_{v}")
        for p in UP_FAR_PROBES:
            for lag in UP_FAR_LAGS:
                for v in UP_FAR_VARS:
                    names.append(f"{p}_L{lag}_{v}")
        # Spatial gradients & physical proxies
        names.extend([
            "grad_pres_loc_minus_W120", "grad_pres_loc_minus_W240",
            "grad_pres_loc_minus_SW120", "grad_pres_loc_minus_SW240",
            "grad_pres_loc_minus_S120",
            "grad_thetae_W120_minus_loc", "grad_thetae_SW120_minus_loc",
            "grad_thetae_S120_minus_loc", "grad_thetae_S240_minus_loc",
            "grad_dwp_W120_minus_loc", "grad_dwp_SW120_minus_loc", "grad_dwp_S120_minus_loc",
            "grad_temp_W120_minus_loc", "grad_temp_W240_minus_loc",
            "moisture_adv_proxy", "thetae_adv_proxy",
            "convergence_proxy", "wind_veer_proxy",
            "isallobaric_loc_minus_W120_3h",
        ])
        return names

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def _idw_full_hours(self, h_start: int, h_end: int, probe: str, var: str) -> np.ndarray:
        """Interpolate cube[h_start:h_end, :, var] onto all 263 cells for probe using NaN-aware IDW."""
        vi = self.var_idx[var]
        W_T = self.weights[probe].T  # (52, 263)
        Z = self.cube_zero[h_start:h_end, :, vi]     # (T, 52)
        M = self.cube_nan_mask[h_start:h_end, :, vi] # (T, 52)
        num = Z @ W_T
        den = M @ W_T
        out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
        return out.astype(np.float32)

    def build_block_for_hours(self, h_start: int, h_end: int) -> np.ndarray:
        """Build full feature tensor (T, 263, F) for label-hour indices [h_start, h_end).

        Fast BLAS path: ideal for scoring the entire continuous 2022-2023 validation set in chunks!
        """
        T = h_end - h_start
        C = self.n_cells
        F = len(self._feature_names)
        X = np.empty((T, C, F), dtype=np.float32)
        col = 0

        # Time (4)
        for ti in range(4):
            X[:, :, col] = self.time_feats[h_start:h_end, ti][:, None]
            col += 1

        # Terrain (15)
        for ci in range(len(TERRAIN_COLS)):
            X[:, :, col] = self.terrain_mat[:, ci][None, :]
            col += 1

        cs = h_start + CUBE_OFFSET
        ce = h_end + CUBE_OFFSET

        # Cache interpolated slices we reuse in trends/gradients
        cache: dict[tuple[str, int, str], np.ndarray] = {}

        def get_slice(probe: str, lag: int, var: str) -> np.ndarray:
            key = (probe, lag, var)
            if key not in cache:
                cache[key] = self._idw_full_hours(cs - lag, ce - lag, probe, var)
            return cache[key]

        # Local lag 0
        for v in LOCAL_LAG0_VARS:
            X[:, :, col] = get_slice("local", 0, v)
            col += 1

        # Local other lags
        for lag in LOCAL_OTHER_LAGS:
            for v in LOCAL_LAG_OTHER_VARS:
                X[:, :, col] = get_slice("local", lag, v)
                col += 1

        # Trends
        for v in ["pres_hpa", "temp_c", "dwp_c", "depress_c", "theta_e_k", "v_ms", "wspd_ms"]:
            X[:, :, col] = get_slice("local", 0, v) - get_slice("local", 3, v)
            col += 1
            X[:, :, col] = get_slice("local", 0, v) - get_slice("local", 6, v)
            col += 1

        # Cumulative precip (lags 0,1,2 and 0..5)
        p3 = np.zeros((T, C), dtype=np.float32)
        for lg in (0, 1, 2):
            p3 += np.nan_to_num(get_slice("local", lg, "p01i_mm"), nan=0.0)
        p6 = p3.copy()
        for lg in (3, 4, 5):
            p6 += np.nan_to_num(get_slice("local", lg, "p01i_mm"), nan=0.0)
        X[:, :, col] = p3; col += 1
        X[:, :, col] = p6; col += 1
        X[:, :, col] = 125.0 * get_slice("local", 0, "depress_c"); col += 1

        # Upstream near
        for p in UP_NEAR_PROBES:
            for lag in UP_NEAR_LAGS:
                for v in UP_NEAR_VARS:
                    X[:, :, col] = get_slice(p, lag, v)
                    col += 1

        # Upstream far
        for p in UP_FAR_PROBES:
            for lag in UP_FAR_LAGS:
                for v in UP_FAR_VARS:
                    X[:, :, col] = get_slice(p, lag, v)
                    col += 1

        # Gradients & physical proxies
        p_loc = get_slice("local", 0, "pres_hpa")
        te_loc = get_slice("local", 0, "theta_e_k")
        dw_loc = get_slice("local", 0, "dwp_c")
        t_loc = get_slice("local", 0, "temp_c")
        u_loc = get_slice("local", 0, "u_ms")
        v_loc = get_slice("local", 0, "v_ms")

        X[:, :, col] = p_loc - get_slice("W120", 0, "pres_hpa"); col += 1
        X[:, :, col] = p_loc - get_slice("W240", 0, "pres_hpa"); col += 1
        X[:, :, col] = p_loc - get_slice("SW120", 0, "pres_hpa"); col += 1
        X[:, :, col] = p_loc - get_slice("SW240", 0, "pres_hpa"); col += 1
        X[:, :, col] = p_loc - get_slice("S120", 0, "pres_hpa"); col += 1

        X[:, :, col] = get_slice("W120", 0, "theta_e_k") - te_loc; col += 1
        X[:, :, col] = get_slice("SW120", 0, "theta_e_k") - te_loc; col += 1
        X[:, :, col] = get_slice("S120", 0, "theta_e_k") - te_loc; col += 1
        X[:, :, col] = get_slice("S240", 0, "theta_e_k") - te_loc; col += 1

        X[:, :, col] = get_slice("W120", 0, "dwp_c") - dw_loc; col += 1
        X[:, :, col] = get_slice("SW120", 0, "dwp_c") - dw_loc; col += 1
        X[:, :, col] = get_slice("S120", 0, "dwp_c") - dw_loc; col += 1

        X[:, :, col] = get_slice("W120", 0, "temp_c") - t_loc; col += 1
        X[:, :, col] = get_slice("W240", 0, "temp_c") - t_loc; col += 1

        # Advection proxies (units: C or K per 120 km * m/s)
        X[:, :, col] = -(u_loc * (dw_loc - get_slice("W120", 0, "dwp_c")) + v_loc * (dw_loc - get_slice("S120", 0, "dwp_c"))) / 120.0; col += 1
        X[:, :, col] = -(u_loc * (te_loc - get_slice("W120", 0, "theta_e_k")) + v_loc * (te_loc - get_slice("S120", 0, "theta_e_k"))) / 120.0; col += 1
        # Convergence proxy: -(du/dx + dv/dy) approximated from W120 and S120 upstream differences
        X[:, :, col] = ((get_slice("W120", 0, "u_ms") - u_loc) + (get_slice("S120", 0, "v_ms") - v_loc)) / 120.0; col += 1
        # Wind veer / directional contrast proxy
        X[:, :, col] = v_loc * get_slice("W120", 0, "u_ms") - u_loc * get_slice("W120", 0, "v_ms"); col += 1
        # Isallobaric 3h pressure-tendency difference (local falling faster than W120?)
        X[:, :, col] = (p_loc - get_slice("local", 3, "pres_hpa")) - (get_slice("W120", 0, "pres_hpa") - get_slice("W120", 3, "pres_hpa")); col += 1

        assert col == F, f"Feature count mismatch: {col} != {F}"
        return X

    def build_for_pairs(self, hour_idx: np.ndarray, cell_idx: np.ndarray) -> np.ndarray:
        """Build 2D feature matrix (N, F) for arbitrary (hour_idx, cell_idx) pairs using unique-hour batching."""
        n = len(hour_idx)
        F = len(self._feature_names)
        X = np.empty((n, F), dtype=np.float32)

        # Group by hour for ultra-clean vectorized gathering
        order = np.argsort(hour_idx, kind="stable")
        hs = hour_idx[order]
        cs_cell = cell_idx[order]
        uniq_h, starts = np.unique(hs, return_index=True)
        # Process in chunks of 512 unique hours
        chunk_size = 512
        for bi in range(0, len(uniq_h), chunk_size):
            uh_chunk = uniq_h[bi: bi + chunk_size]
            pos_start = starts[bi]
            pos_end = starts[bi + chunk_size] if (bi + chunk_size) < len(uniq_h) else n
            sub_h = hs[pos_start:pos_end]
            sub_c = cs_cell[pos_start:pos_end]
            # Build block only for min..max? Better: build exact sparse rows if spread out, else contiguous.
            if (uh_chunk[-1] - uh_chunk[0]) <= 2048:
                h0 = int(uh_chunk[0])
                h1 = int(uh_chunk[-1]) + 1
                blk = self.build_block_for_hours(h0, h1)
                X[order[pos_start:pos_end]] = blk[sub_h - h0, sub_c]
            else:
                # Sparse direct per-hour fallback
                for uhi in range(len(uh_chunk)):
                    h = int(uh_chunk[uhi])
                    ps = starts[bi + uhi]
                    pe = starts[bi + uhi + 1] if (bi + uhi + 1) < len(uniq_h) else n
                    blk = self.build_block_for_hours(h, h + 1)
                    X[order[ps:pe]] = blk[0, cs_cell[ps:pe]]
        return X
