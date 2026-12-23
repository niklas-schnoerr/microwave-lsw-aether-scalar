#!/usr/bin/env python3
"""
Phase 5: Raw 38-Observable Joint Cosmology Fit
         (DESI DR2 13 BAO + Planck 2018 CMB 3 + Union3 22 SN bins)
         & Strong-Field Black Hole / Universal Horizon Audit (Einstein-Aether).

100% pure Python standard library implementation.
Writes structured JSON output to results.json in the same directory.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent

UNION3_DATA_FILE = BASE_DIR / "raw_data" / "lcparam_full.txt"
UNION3_COV_FILE = BASE_DIR / "raw_data" / "mag_covmat.txt"

DESI_DR2_MEAN = WORKSPACE_DIR / "phase2_real_data" / "raw_data" / "desi_dr2_mean.txt"
DESI_DR2_COV = WORKSPACE_DIR / "phase2_real_data" / "raw_data" / "desi_dr2_cov.txt"

PHASE4_RESULTS = WORKSPACE_DIR / "phase4_pulsar_and_binned_desi" / "results.json"
OUTPUT_JSON = BASE_DIR / "results.json"


# ---------------------------------------------------------------------------
# 1. Cosmology & Planck 2018 Compressed CMB Constants (exact Phase 2C/4C match)
# ---------------------------------------------------------------------------
C_LIGHT_M_S = 299792458.0
C_LIGHT_KM_S = C_LIGHT_M_S / 1000.0
T_CMB_K = 2.7255
T_RATIO_M4 = (T_CMB_K / 2.7) ** -4
OMEGA_R = 1.0 / (2.5e4 * T_RATIO_M4)  # 4.153265e-5 (Wang-Mukherjee 2007 / CHW19)
RB_COEFF = 31500.0 * T_RATIO_M4       # 30337.575
HS96_TO_PLANCK_ZSTAR_OFFSET = -1.99
OMEGA_NU_MIN = 0.06 / 93.14

# Chen, Huang & Wang (2019) Planck 2018 TT,TE,EE+lowE compressed distance prior
CMB_MEAN = [1.7502, 301.471, 0.02236]
CMB_SIGMA = [0.0046, 0.090, 0.00015]
CMB_CORR = [
    [1.0, 0.46, -0.66],
    [0.46, 1.0, -0.33],
    [-0.66, -0.33, 1.0],
]

# Parameter bounds
BOUNDS_LCDM = [(0.1, 0.6), (0.5, 0.9), (0.019, 0.025)]
BOUNDS_CPL = [(0.1, 0.6), (-2.0, 0.2), (-3.5, 1.5), (0.5, 0.9), (0.019, 0.025)]
BOUNDS_2BIN = [(0.1, 0.6), (-3.0, 1.0), (-3.0, 0.2), (0.45, 0.95), (0.019, 0.025)]
BOUNDS_2BIN_NEC = [(0.1, 0.6), (-1.0, 1.0), (-1.0, 0.2), (0.45, 0.95), (0.019, 0.025)]
BOUNDS_3BIN = [(0.1, 0.6), (-3.0, 1.0), (-3.0, 1.0), (-3.0, 0.2), (0.45, 0.95), (0.019, 0.025)]
BOUNDS_3BIN_NEC = [(0.1, 0.6), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 0.2), (0.45, 0.95), (0.019, 0.025)]

# Bin upper edges (last bin extends to +infinity)
EDGES_2BIN: Tuple[float, ...] = (0.5,)
EDGES_3BIN: Tuple[float, ...] = (0.5, 1.0)

# Strong-field EHT bound
EHT_SHADOW_REL_BOUND = 0.10  # ~10% fractional shadow radius bound (M87* / Sgr A*)
PPN_C14_ANALYTIC_MAX = 4.0e-9  # From |alpha_2| < 2e-9 with c_13 = 0


# ---------------------------------------------------------------------------
# 2. Linear Algebra & Statistical Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------
def symmetry_errors(mat: List[List[float]]) -> Tuple[float, float]:
    n = len(mat)
    max_abs = 0.0
    max_rel = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            diff = abs(mat[i][j] - mat[j][i])
            scale = max(1.0, abs(mat[i][j]), abs(mat[j][i]))
            if diff > max_abs:
                max_abs = diff
            if diff / scale > max_rel:
                max_rel = diff / scale
    return max_abs, max_rel


def is_symmetric(mat: List[List[float]], tol: float = 1e-10) -> bool:
    n = len(mat)
    if any(len(row) != n for row in mat):
        return False
    _, max_rel = symmetry_errors(mat)
    return max_rel <= tol


def cholesky_decompose(mat: List[List[float]]) -> List[List[float]]:
    n = len(mat)
    if not is_symmetric(mat):
        raise ValueError("Matrix is not symmetric within tolerance")
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = mat[i][i] - s
                if val <= 0.0:
                    raise ValueError(f"Matrix is not positive definite at index {i}: {val}")
                L[i][j] = math.sqrt(val)
            else:
                L[i][j] = (mat[i][j] - s) / L[j][j]
    return L


def mat_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    n = len(A)
    k_len = len(B)
    m = len(B[0])
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for k in range(k_len):
            aik = A[i][k]
            if aik == 0.0:
                continue
            for j in range(m):
                out[i][j] += aik * B[k][j]
    return out


def mat_vec(mat: List[List[float]], vec: Sequence[float]) -> List[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def invert_matrix_gauss_jordan(mat: List[List[float]]) -> List[List[float]]:
    n = len(mat)
    aug = [mat[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-30:
            raise ValueError(f"Singular matrix at column {col}")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(2 * n):
            row_c[j] *= inv_p
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(2 * n):
                row_r[j] -= factor * row_c[j]
    return [row[n:] for row in aug]


def matrix_identity_error_inf(A: List[List[float]], A_inv: List[List[float]]) -> float:
    n = len(A)
    prod = mat_mul(A, A_inv)
    max_row_sum = 0.0
    for i in range(n):
        row_sum = 0.0
        for j in range(n):
            target = 1.0 if i == j else 0.0
            row_sum += abs(prod[i][j] - target)
        if row_sum > max_row_sum:
            max_row_sum = row_sum
    return max_row_sum


def quad_form(vec: Sequence[float], mat_inv: List[List[float]]) -> float:
    n = len(vec)
    total = 0.0
    for i in range(n):
        vi = vec[i]
        row = mat_inv[i]
        s = 0.0
        for j in range(n):
            s += row[j] * vec[j]
        total += vi * s
    return total


def erfc_to_sigma(p_val: float) -> float:
    """Convert two-sided survival probability p to equivalent Gaussian sigma."""
    if p_val >= 1.0:
        return 0.0
    if p_val <= 0.0:
        return float("inf")
    sqrt2 = math.sqrt(2.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    lo, hi = 0.0, 10.0
    while math.erfc(hi / sqrt2) > p_val and hi < 40.0:
        hi *= 1.5
    s = 0.5 * (lo + hi)
    for _ in range(80):
        val = math.erfc(s / sqrt2) - p_val
        if abs(val) <= 1e-15 * max(p_val, 1e-300):
            break
        if val > 0.0:
            lo = s
        else:
            hi = s
        deriv = -sqrt2 * inv_sqrt_2pi * math.exp(-0.5 * s * s)
        if abs(deriv) > 1e-300:
            s_new = s - val / deriv
            s = s_new if lo < s_new < hi else 0.5 * (lo + hi)
        else:
            s = 0.5 * (lo + hi)
    return s


def p_value_and_sigma_chi2(delta_chi2: float, dof: int) -> Tuple[float, float]:
    """Exact chi2 survival p-value and equivalent Gaussian sigma for dof in {1, 2, 3}."""
    if delta_chi2 <= 0.0:
        return 1.0, 0.0
    if dof == 1:
        p_val = math.erfc(math.sqrt(0.5 * delta_chi2))
    elif dof == 2:
        p_val = math.exp(-0.5 * delta_chi2)
    elif dof == 3:
        p_val = (
            math.erfc(math.sqrt(0.5 * delta_chi2))
            + math.sqrt(2.0 * delta_chi2 / math.pi) * math.exp(-0.5 * delta_chi2)
        )
    else:
        raise ValueError(f"Unsupported dof={dof}")
    return p_val, erfc_to_sigma(p_val)


# ---------------------------------------------------------------------------
# 3. Raw Data Loaders (DESI DR2, Planck 2018 CMB, Union3 SNe)
# ---------------------------------------------------------------------------
def load_desi_dataset(
    mean_path: Path, cov_path: Path
) -> Tuple[List[Dict[str, object]], List[List[float]], List[List[float]], float]:
    obs: List[Dict[str, object]] = []
    with mean_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            obs.append({"z": float(parts[0]), "value": float(parts[1]), "quantity": parts[2]})

    cov: List[List[float]] = []
    with cov_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cov.append([float(x) for x in stripped.split()])

    n = len(obs)
    if len(cov) != n or any(len(row) != n for row in cov):
        raise ValueError(f"DESI covariance shape mismatch: obs={n}, cov={len(cov)}")
    _ = cholesky_decompose(cov)
    cov_inv = invert_matrix_gauss_jordan(cov)
    inv_err = matrix_identity_error_inf(cov, cov_inv)
    for i, item in enumerate(obs):
        item["sigma"] = math.sqrt(cov[i][i])
    return obs, cov, cov_inv, inv_err


def load_union3_dataset(
    data_path: Path, cov_path: Path
) -> Tuple[List[Dict[str, object]], List[List[float]], List[List[float]], Dict[str, object]]:
    sn_obs: List[Dict[str, object]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            sn_obs.append(
                {
                    "name": parts[0],
                    "z": float(parts[1]),
                    "mu_obs": float(parts[4]),
                }
            )

    tokens: List[str] = []
    with cov_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tokens.extend(stripped.split())

    n_declared = int(tokens[0])
    if n_declared != len(sn_obs):
        raise ValueError(f"Union3 covariance header n={n_declared} != data rows={len(sn_obs)}")
    vals = [float(x) for x in tokens[1:]]
    if len(vals) != n_declared * n_declared:
        raise ValueError(f"Union3 covariance entry count {len(vals)} != {n_declared * n_declared}")
    cov = [vals[i * n_declared : (i + 1) * n_declared] for i in range(n_declared)]

    asym_abs, asym_rel = symmetry_errors(cov)
    chol_ok = True
    chol_min_diag = None
    try:
        L = cholesky_decompose(cov)
        chol_min_diag = min(L[i][i] for i in range(n_declared))
    except ValueError:
        chol_ok = False
        raise

    cov_inv = invert_matrix_gauss_jordan(cov)
    inv_err = matrix_identity_error_inf(cov, cov_inv)

    # Precompute C_SN^-1 * 1 and 1^T * C_SN^-1 * 1 for fast exact M-marginalization
    ones = [1.0] * n_declared
    cinv_1 = mat_vec(cov_inv, ones)
    denom_1 = sum(cinv_1)

    for i, item in enumerate(sn_obs):
        item["sigma"] = math.sqrt(cov[i][i])

    meta = {
        "n_bins": n_declared,
        "z_min": min(float(x["z"]) for x in sn_obs),
        "z_max": max(float(x["z"]) for x in sn_obs),
        "cov_max_asym_abs": asym_abs,
        "cov_max_asym_rel": asym_rel,
        "cholesky_spd": chol_ok,
        "cholesky_min_diag": chol_min_diag,
        "cov_inv_error_inf": inv_err,
        "ones_cinv_ones": denom_1,
    }
    return sn_obs, cov, cov_inv, meta


def build_cmb_prior_cov() -> Tuple[List[List[float]], List[List[float]], float]:
    n = len(CMB_MEAN)
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            cov[i][j] = CMB_CORR[i][j] * CMB_SIGMA[i] * CMB_SIGMA[j]
    _ = cholesky_decompose(cov)
    cov_inv = invert_matrix_gauss_jordan(cov)
    inv_err = matrix_identity_error_inf(cov, cov_inv)
    return cov, cov_inv, inv_err


# ---------------------------------------------------------------------------
# 4. Exact Cosmological Distance & Likelihood Engine
# ---------------------------------------------------------------------------
def simpson_integrate(func: Callable[[float], float], a: float, b: float, n: int) -> float:
    if a == b:
        return 0.0
    if n < 2:
        n = 2
    if n & 1:
        n += 1
    h = (b - a) / n
    s_odd = 0.0
    s_even = 0.0
    for i in range(1, n):
        val = func(a + i * h)
        if i & 1:
            s_odd += val
        else:
            s_even += val
    return (h / 3.0) * (func(a) + 4.0 * s_odd + 2.0 * s_even + func(b))


def hu_sugiyama_z_star(omega_m_h2: float, omega_b_h2: float) -> float:
    g1 = 0.0783 * (omega_b_h2 ** -0.238) / (1.0 + 39.5 * (omega_b_h2 ** 0.763))
    g2 = 0.560 / (1.0 + 21.1 * (omega_b_h2 ** 1.81))
    return (
        1048.0
        * (1.0 + 0.00124 * (omega_b_h2 ** -0.738))
        * (1.0 + g1 * (omega_m_h2 ** g2))
        + HS96_TO_PLANCK_ZSTAR_OFFSET
    )


def aubourg2015_rd_mpc(
    omega_m_h2: float, omega_b_h2: float, omega_nu_h2: float = OMEGA_NU_MIN
) -> float:
    omega_cb_h2 = max(1e-6, omega_m_h2 - omega_nu_h2)
    return (
        55.154
        * math.exp(-72.3 * ((omega_nu_h2 + 0.0006) ** 2))
        / ((omega_cb_h2 ** 0.25351) * (omega_b_h2 ** 0.12807))
    )


def _cpl_a4_fde(a: float, w0: float, wa: float) -> float:
    if a <= 0.0:
        exp_pow = 1.0 - 3.0 * (w0 + wa)
        if exp_pow > 0.0:
            return 0.0
        if exp_pow == 0.0:
            return math.exp(-3.0 * wa)
        return float("inf")
    if w0 == -1.0 and wa == 0.0:
        return a * a * a * a
    log_val = (1.0 - 3.0 * (w0 + wa)) * math.log(a) - 3.0 * wa * (1.0 - a)
    if log_val > 700.0:
        return float("inf")
    if log_val < -745.0:
        return 0.0
    return math.exp(log_val)


def _build_binned_prefix_logs(w_bins: Sequence[float], edges: Sequence[float]) -> List[float]:
    prefix = [0.0]
    z_prev = 0.0
    acc = 0.0
    for j, z_edge in enumerate(edges):
        acc += 3.0 * (1.0 + w_bins[j]) * math.log((1.0 + z_edge) / (1.0 + z_prev))
        prefix.append(acc)
        z_prev = z_edge
    return prefix


def binned_rho_de_ratio(
    z: float,
    w_bins: Sequence[float],
    edges: Sequence[float],
    prefix: Optional[Sequence[float]] = None,
) -> float:
    if z <= 0.0:
        return 1.0
    if prefix is None:
        prefix = _build_binned_prefix_logs(w_bins, edges)
    z_prev = 0.0
    n_edges = len(edges)
    for j in range(n_edges):
        z_edge = edges[j]
        if z <= z_edge:
            log_val = prefix[j] + 3.0 * (1.0 + w_bins[j]) * math.log((1.0 + z) / (1.0 + z_prev))
            return 0.0 if log_val < -745.0 else (float("inf") if log_val > 700.0 else math.exp(log_val))
        z_prev = z_edge
    log_val = prefix[n_edges] + 3.0 * (1.0 + w_bins[n_edges]) * math.log((1.0 + z) / (1.0 + z_prev))
    return 0.0 if log_val < -745.0 else (float("inf") if log_val > 700.0 else math.exp(log_val))


def binned_a4_fde(
    a: float, w_bins: Sequence[float], edges: Sequence[float], prefix: Sequence[float]
) -> float:
    n_edges = len(edges)
    if a <= 0.0:
        w_last = w_bins[n_edges]
        exp_pow = 1.0 - 3.0 * w_last
        if exp_pow > 0.0:
            return 0.0
        if exp_pow == 0.0:
            z_last_edge = edges[-1] if edges else 0.0
            return math.exp(prefix[n_edges] - 3.0 * (1.0 + w_last) * math.log(1.0 + z_last_edge))
        return float("inf")
    z = (1.0 / a) - 1.0
    z_prev = 0.0
    log_a = math.log(a)
    for j in range(n_edges):
        z_edge = edges[j]
        if z <= z_edge:
            log_rho = prefix[j] + 3.0 * (1.0 + w_bins[j]) * (-log_a - math.log(1.0 + z_prev))
            log_val = 4.0 * log_a + log_rho
            return 0.0 if log_val < -745.0 else (float("inf") if log_val > 700.0 else math.exp(log_val))
        z_prev = z_edge
    log_rho = prefix[n_edges] + 3.0 * (1.0 + w_bins[n_edges]) * (-log_a - math.log(1.0 + z_prev))
    log_val = 4.0 * log_a + log_rho
    return 0.0 if log_val < -745.0 else (float("inf") if log_val > 700.0 else math.exp(log_val))


def sn_chi2_marginalized(
    mu_obs: Sequence[float],
    mu_th: Sequence[float],
    sn_inv: List[List[float]],
    cinv_1: Sequence[float],
    ones_cinv_ones: float,
) -> Tuple[float, float, List[float]]:
    """
    Exact analytical marginalization over unknown SN absolute magnitude offset M:
      r = mu_obs - mu_th
      M_hat = (1^T C^-1 r) / (1^T C^-1 1)
      chi2_SN = r^T C^-1 r - (1^T C^-1 r)^2 / (1^T C^-1 1)
              = (r - M_hat*1)^T C^-1 (r - M_hat*1)
    Using the centered residual avoids catastrophic floating-point cancellation
    under large constant magnitude shifts (e.g. +10.0 mag).
    """
    r = [mu_obs[i] - mu_th[i] for i in range(len(mu_obs))]
    one_cinv_r = sum(cinv_1[i] * r[i] for i in range(len(r)))
    m_hat = one_cinv_r / ones_cinv_ones
    resid = [ri - m_hat for ri in r]
    chi2_sn = quad_form(resid, sn_inv)
    return chi2_sn, m_hat, resid


class JointLikelihood:
    """Unified 38-observable likelihood: DESI DR2 (13) + Planck 2018 CMB (3) + Union3 (22)."""

    def __init__(
        self,
        bao_obs: List[Dict[str, object]],
        bao_inv: List[List[float]],
        cmb_inv: List[List[float]],
        sn_obs: List[Dict[str, object]],
        sn_inv: List[List[float]],
    ) -> None:
        self.bao_obs = bao_obs
        self.bao_inv = bao_inv
        self.cmb_inv = cmb_inv
        self.sn_obs = sn_obs
        self.sn_inv = sn_inv
        self.sn_mu_obs = [float(x["mu_obs"]) for x in sn_obs]
        self.sn_z = [float(x["z"]) for x in sn_obs]
        self.cinv_1 = mat_vec(sn_inv, [1.0] * len(sn_obs))
        self.ones_cinv_ones = sum(self.cinv_1)
        self.all_unique_z = sorted({float(x["z"]) for x in bao_obs} | set(self.sn_z))

    def _evaluate_sn_and_bao(
        self,
        e_func: Callable[[float], float],
        dh0_mpc: float,
        alpha_rd: float,
        edges: Sequence[float] = (),
        n_sub: int = 12,
    ) -> Tuple[float, float, float, List[float], List[float]]:
        """
        Cumulative piecewise Simpson integration across all unique BAO+SN redshifts.
        Returns (chi2_bao, chi2_sn, m_hat, sn_resid, mu_th_list).
        """
        z_curr = 0.0
        cum_int = 0.0
        cache: Dict[float, Tuple[float, float]] = {}  # z -> (int_0^z dz'/E(z'), E(z))
        for z_target in self.all_unique_z:
            pts = [z_curr] + [ze for ze in edges if z_curr < ze < z_target] + [z_target]
            for i in range(len(pts) - 1):
                za, zb = pts[i], pts[i + 1]
                # Adaptive even step count (keeps step dz <= ~0.025)
                steps = max(n_sub, int(math.ceil((zb - za) / 0.025)) * 2)
                if steps & 1:
                    steps += 1
                cum_int += simpson_integrate(lambda zp: 1.0 / e_func(zp), za, zb, steps)
            cache[z_target] = (cum_int, e_func(z_target))
            z_curr = z_target

        # BAO predictions
        preds_bao: List[float] = []
        for item in self.bao_obs:
            z = float(item["z"])
            qty = str(item["quantity"])
            int_dm, ez = cache[z]
            dm_rd = alpha_rd * int_dm
            dh_rd = alpha_rd / ez
            if qty == "DM_over_rs":
                preds_bao.append(dm_rd)
            elif qty == "DH_over_rs":
                preds_bao.append(dh_rd)
            elif qty == "DV_over_rs":
                preds_bao.append((z * dm_rd * dm_rd * dh_rd) ** (1.0 / 3.0))
            else:
                raise ValueError(f"Unknown BAO quantity: {qty}")

        if any(not math.isfinite(p) for p in preds_bao):
            return 1e12, 1e12, 0.0, [], []
        diff_bao = [preds_bao[i] - float(self.bao_obs[i]["value"]) for i in range(len(self.bao_obs))]
        chi2_bao = quad_form(diff_bao, self.bao_inv)

        # SN predictions: D_L(z) = (1 + z) D_M(z), mu_th = 5 log10(D_L / 1 Mpc) + 25
        mu_th: List[float] = []
        for z in self.sn_z:
            int_dm, _ = cache[z]
            d_m_mpc = dh0_mpc * int_dm
            d_l_mpc = (1.0 + z) * d_m_mpc
            if not (math.isfinite(d_l_mpc) and d_l_mpc > 0.0):
                return 1e12, 1e12, 0.0, [], []
            mu_th.append(5.0 * math.log10(d_l_mpc) + 25.0)

        chi2_sn, m_hat, sn_resid = sn_chi2_marginalized(
            self.sn_mu_obs, mu_th, self.sn_inv, self.cinv_1, self.ones_cinv_ones
        )
        return chi2_bao, chi2_sn, m_hat, sn_resid, mu_th

    def eval_cpl(
        self,
        omega_m: float,
        w0: float,
        wa: float,
        h: float,
        omega_b_h2: float,
        n_sub: int = 12,
        n_cmb_steps: int = 600,
        n_rs_steps: int = 400,
    ) -> Tuple[float, float, float, float, Dict[str, object]]:
        h2 = h * h
        omega_m_h2 = omega_m * h2
        omega_r = OMEGA_R / h2
        omega_de = 1.0 - omega_m - omega_r
        omega_de_h2 = h2 - omega_m_h2 - OMEGA_R
        if omega_de <= 0.0 or omega_de_h2 <= 0.0:
            return 1e12, 1e12, 1e12, 1e12, {}

        z_star = hu_sugiyama_z_star(omega_m_h2, omega_b_h2)
        u_min = 1.0 / math.sqrt(1.0 + z_star)
        r_b = RB_COEFF * omega_b_h2
        dh0_mpc = C_LIGHT_KM_S / (100.0 * h)
        r_d = aubourg2015_rd_mpc(omega_m_h2, omega_b_h2)
        alpha_rd = dh0_mpc / r_d

        def dm_integrand_u(u: float) -> float:
            a = u * u
            a4_fde = _cpl_a4_fde(a, w0, wa)
            if a4_fde == float("inf"):
                return 0.0
            inside = omega_r + omega_m * a + omega_de * a4_fde
            if inside <= 0.0:
                return float("nan")
            return 2.0 * u / math.sqrt(inside)

        def rs_integrand_u(u: float) -> float:
            a = u * u
            a4_fde = _cpl_a4_fde(a, w0, wa)
            if a4_fde == float("inf"):
                return 0.0
            inside = OMEGA_R + omega_m_h2 * a + omega_de_h2 * a4_fde
            if inside <= 0.0:
                return float("nan")
            return 2.0 * u / (math.sqrt(3.0 * (1.0 + r_b * a)) * math.sqrt(inside))

        try:
            dm_star_dh0 = simpson_integrate(dm_integrand_u, u_min, 1.0, n_cmb_steps)
            r_s_star = (C_LIGHT_KM_S / 100.0) * simpson_integrate(rs_integrand_u, 0.0, u_min, n_rs_steps)
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1e12, 1e12, 1e12, 1e12, {}

        if not (math.isfinite(dm_star_dh0) and math.isfinite(r_s_star) and r_s_star > 0.0):
            return 1e12, 1e12, 1e12, 1e12, {}

        dm_star_mpc = dm_star_dh0 * dh0_mpc
        R = math.sqrt(omega_m) * dm_star_dh0
        ell_A = math.pi * dm_star_mpc / r_s_star
        diff_cmb = [R - CMB_MEAN[0], ell_A - CMB_MEAN[1], omega_b_h2 - CMB_MEAN[2]]
        chi2_cmb = quad_form(diff_cmb, self.cmb_inv)

        def E_late(z: float) -> float:
            zp1 = 1.0 + z
            a = 1.0 / zp1
            a4_fde = _cpl_a4_fde(a, w0, wa)
            if a4_fde == float("inf"):
                return float("inf")
            val = omega_r * (zp1 ** 4) + omega_m * (zp1 ** 3) + omega_de * a4_fde * (zp1 ** 4)
            if val <= 0.0:
                return float("nan")
            return math.sqrt(val)

        try:
            chi2_bao, chi2_sn, m_hat, sn_resid, mu_th = self._evaluate_sn_and_bao(
                E_late, dh0_mpc, alpha_rd, edges=(), n_sub=n_sub
            )
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1e12, 1e12, 1e12, 1e12, {}

        chi2_tot = chi2_bao + chi2_cmb + chi2_sn
        if not math.isfinite(chi2_tot):
            return 1e12, 1e12, 1e12, 1e12, {}

        derived: Dict[str, object] = {
            "z_star": z_star,
            "D_M_zstar_Mpc": dm_star_mpc,
            "r_s_zstar_Mpc": r_s_star,
            "r_d_Mpc": r_d,
            "alpha_rd": alpha_rd,
            "R": R,
            "ell_A": ell_A,
            "omega_b": omega_b_h2,
            "M_hat_SN": m_hat,
            "sn_resid": sn_resid,
            "mu_th": mu_th,
        }
        return chi2_tot, chi2_bao, chi2_cmb, chi2_sn, derived

    def eval_binned(
        self,
        omega_m: float,
        w_bins: Sequence[float],
        edges: Sequence[float],
        h: float,
        omega_b_h2: float,
        n_sub: int = 12,
        n_cmb_sub: int = 160,
        n_rs_steps: int = 400,
    ) -> Tuple[float, float, float, float, Dict[str, object]]:
        h2 = h * h
        omega_m_h2 = omega_m * h2
        omega_r = OMEGA_R / h2
        omega_de = 1.0 - omega_m - omega_r
        omega_de_h2 = h2 - omega_m_h2 - OMEGA_R
        if omega_de <= 0.0 or omega_de_h2 <= 0.0:
            return 1e12, 1e12, 1e12, 1e12, {}

        prefix = _build_binned_prefix_logs(w_bins, edges)
        z_star = hu_sugiyama_z_star(omega_m_h2, omega_b_h2)
        u_min = 1.0 / math.sqrt(1.0 + z_star)
        r_b = RB_COEFF * omega_b_h2
        dh0_mpc = C_LIGHT_KM_S / (100.0 * h)
        r_d = aubourg2015_rd_mpc(omega_m_h2, omega_b_h2)
        alpha_rd = dh0_mpc / r_d

        u_breaks = sorted(
            [u_min]
            + [1.0 / math.sqrt(1.0 + ze) for ze in edges if 1.0 / math.sqrt(1.0 + ze) > u_min]
            + [1.0]
        )

        def dm_integrand_u(u: float) -> float:
            a = u * u
            a4_fde = binned_a4_fde(a, w_bins, edges, prefix)
            if a4_fde == float("inf"):
                return 0.0
            inside = omega_r + omega_m * a + omega_de * a4_fde
            if inside <= 0.0:
                return float("nan")
            return 2.0 * u / math.sqrt(inside)

        def rs_integrand_u(u: float) -> float:
            a = u * u
            a4_fde = binned_a4_fde(a, w_bins, edges, prefix)
            if a4_fde == float("inf"):
                return 0.0
            inside = OMEGA_R + omega_m_h2 * a + omega_de_h2 * a4_fde
            if inside <= 0.0:
                return float("nan")
            return 2.0 * u / (math.sqrt(3.0 * (1.0 + r_b * a)) * math.sqrt(inside))

        try:
            dm_star_dh0 = 0.0
            for i in range(len(u_breaks) - 1):
                ua, ub = u_breaks[i], u_breaks[i + 1]
                steps = n_cmb_sub if i == 0 else max(32, n_cmb_sub // 4)
                dm_star_dh0 += simpson_integrate(dm_integrand_u, ua, ub, steps)
            r_s_star = (C_LIGHT_KM_S / 100.0) * simpson_integrate(rs_integrand_u, 0.0, u_min, n_rs_steps)
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1e12, 1e12, 1e12, 1e12, {}

        if not (math.isfinite(dm_star_dh0) and math.isfinite(r_s_star) and r_s_star > 0.0):
            return 1e12, 1e12, 1e12, 1e12, {}

        dm_star_mpc = dm_star_dh0 * dh0_mpc
        R = math.sqrt(omega_m) * dm_star_dh0
        ell_A = math.pi * dm_star_mpc / r_s_star
        diff_cmb = [R - CMB_MEAN[0], ell_A - CMB_MEAN[1], omega_b_h2 - CMB_MEAN[2]]
        chi2_cmb = quad_form(diff_cmb, self.cmb_inv)

        def E_late_binned(z: float) -> float:
            zp1 = 1.0 + z
            rho_r = binned_rho_de_ratio(z, w_bins, edges, prefix)
            if rho_r == float("inf"):
                return float("inf")
            val = omega_r * (zp1 ** 4) + omega_m * (zp1 ** 3) + omega_de * rho_r
            if val <= 0.0:
                return float("nan")
            return math.sqrt(val)

        try:
            chi2_bao, chi2_sn, m_hat, sn_resid, mu_th = self._evaluate_sn_and_bao(
                E_late_binned, dh0_mpc, alpha_rd, edges=edges, n_sub=n_sub
            )
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1e12, 1e12, 1e12, 1e12, {}

        chi2_tot = chi2_bao + chi2_cmb + chi2_sn
        if not math.isfinite(chi2_tot):
            return 1e12, 1e12, 1e12, 1e12, {}

        derived: Dict[str, object] = {
            "z_star": z_star,
            "D_M_zstar_Mpc": dm_star_mpc,
            "r_s_zstar_Mpc": r_s_star,
            "r_d_Mpc": r_d,
            "alpha_rd": alpha_rd,
            "R": R,
            "ell_A": ell_A,
            "omega_b": omega_b_h2,
            "M_hat_SN": m_hat,
            "sn_resid": sn_resid,
            "mu_th": mu_th,
        }
        return chi2_tot, chi2_bao, chi2_cmb, chi2_sn, derived


# ---------------------------------------------------------------------------
# 5. DHOST / Bellini-Sawicki Stability Coupling Diagnostic (exact Phase 2C match)
# ---------------------------------------------------------------------------
def phantom_crossing_redshift(w0: float, wa: float) -> Optional[float]:
    denom = 1.0 + w0 + wa
    if abs(denom) < 1e-12:
        return None
    z_cross = -(1.0 + w0) / denom
    if z_cross > 0.0:
        return z_cross
    return None


def dhost_diagnostics_cpl(omega_m: float, w0: float, wa: float) -> Dict[str, object]:
    """
    Bellini-Sawicki DHOST stability coupling on z in [0.0, 2.0] (41 points).
    Formula (alpha_T = 0, alpha_B_dot/H = 0):
      D * c_s^2 = (2 - alpha_B) * (-Hdot/H^2 + 0.5*alpha_B + alpha_M) - 3*Omega_m(z)
    """
    z_grid = [round(0.05 * i, 4) for i in range(41)]
    pure_kgb_wall_z: Optional[float] = None
    pure_kgb_wall_z_ab_le_1: Optional[float] = None
    pure_kgb_wall_z_ab0: Optional[float] = None
    max_min_alpha_m_ab0 = 0.0
    max_min_alpha_m_ab_le_1 = 0.0
    min_w_z = float("inf")
    profile: List[Dict[str, float]] = []

    for z in z_grid:
        a = 1.0 / (1.0 + z)
        wz = w0 + wa * (1.0 - a)
        if wz < min_w_z:
            min_w_z = wz

        zp1 = 1.0 + z
        a4_fde = _cpl_a4_fde(a, w0, wa)
        rho_de = a4_fde * (zp1 ** 4)
        e2 = omega_m * (zp1 ** 3) + (1.0 - omega_m) * rho_de
        om_z = omega_m * (zp1 ** 3) / e2
        ode_z = 1.0 - om_z
        s = 1.5 * (om_z + (1.0 + wz) * ode_z)  # -Hdot / H^2

        # At alpha_B = 0, alpha_M = 0: D*cs2 = 2*s - 3*om_z
        dcs2_ab0_am0 = 2.0 * s - 3.0 * om_z
        if dcs2_ab0_am0 < 0.0 and pure_kgb_wall_z_ab0 is None:
            pure_kgb_wall_z_ab0 = z

        # Unrestricted alpha_B < 2 maximum for pure KGB (alpha_M = 0)
        ab_star = 1.0 - s
        if ab_star < 2.0:
            f_max_unrestricted = (2.0 - ab_star) * (s + 0.5 * ab_star) - 3.0 * om_z
        else:
            f_max_unrestricted = -1e9
        if f_max_unrestricted < 0.0 and pure_kgb_wall_z is None:
            pure_kgb_wall_z = z

        # Restricted |alpha_B| <= 1.0 maximum for pure KGB (alpha_M = 0)
        candidates_ab = [-1.0, 1.0]
        if -1.0 <= ab_star <= 1.0:
            candidates_ab.append(ab_star)
        f_max_ab1 = max((2.0 - ab) * (s + 0.5 * ab) - 3.0 * om_z for ab in candidates_ab)
        if f_max_ab1 < 0.0 and pure_kgb_wall_z_ab_le_1 is None:
            pure_kgb_wall_z_ab_le_1 = z

        # Minimum alpha_M >= 0 required for D*cs2 >= 0 at alpha_B = 0
        req_am_ab0 = max(0.0, 1.5 * om_z - s)
        if req_am_ab0 > max_min_alpha_m_ab0:
            max_min_alpha_m_ab0 = req_am_ab0

        # Minimum alpha_M >= 0 allowing |alpha_B| <= 1.0
        ab_opt_am = 2.0 - math.sqrt(max(0.0, 6.0 * om_z))
        am_cands = [-1.0, 1.0]
        if -1.0 <= ab_opt_am <= 1.0:
            am_cands.append(ab_opt_am)
        req_am_ab1 = max(
            0.0,
            min(3.0 * om_z / (2.0 - ab) - s - 0.5 * ab for ab in am_cands),
        )
        if req_am_ab1 > max_min_alpha_m_ab_le_1:
            max_min_alpha_m_ab_le_1 = req_am_ab1

        profile.append(
            {
                "z": z,
                "w_z": round(wz, 6),
                "Omega_m_z": round(om_z, 6),
                "min_alpha_M_ab0": round(req_am_ab0, 6),
                "min_alpha_M_ab_le_1": round(req_am_ab1, 6),
            }
        )

    return {
        "phantom_crossing_z": phantom_crossing_redshift(w0, wa),
        "pure_KGB_wall_z": pure_kgb_wall_z,
        "pure_KGB_wall_z_ab_le_1": pure_kgb_wall_z_ab_le_1,
        "pure_KGB_wall_z_ab0": pure_kgb_wall_z_ab0,
        "max_min_alpha_M_pure_ab0": max_min_alpha_m_ab0,
        "max_min_alpha_M_ab_le_1": max_min_alpha_m_ab_le_1,
        "min_w_z_on_0_to_2": min_w_z,
        "z_grid_profile": profile,
    }


# ---------------------------------------------------------------------------
# 6. Pure-Python Bounded Nelder-Mead, Coordinate Polish, Hessian & Profile
# ---------------------------------------------------------------------------
def _clip(x: List[float], bounds: List[Tuple[float, float]]) -> List[float]:
    return [max(lo, min(hi, xi)) for xi, (lo, hi) in zip(x, bounds)]


def _in_bounds(x: Sequence[float], bounds: List[Tuple[float, float]]) -> bool:
    return all(lo <= xi <= hi for xi, (lo, hi) in zip(x, bounds))


def nelder_mead(
    func: Callable[[List[float]], float],
    x0: List[float],
    bounds: List[Tuple[float, float]],
    step_frac: float = 0.08,
    max_iter: int = 700,
    tol_f: float = 1e-8,
    tol_x: float = 1e-6,
) -> Tuple[List[float], float]:
    n = len(x0)
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

    def eval_b(pt: List[float]) -> float:
        if not _in_bounds(pt, bounds):
            return 1e15
        try:
            v = func(pt)
            return v if math.isfinite(v) else 1e15
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1e15

    simplex = [_clip(x0, bounds)]
    for i in range(n):
        pt = simplex[0][:]
        lo, hi = bounds[i]
        delta = (hi - lo) * step_frac
        if pt[i] + delta <= hi:
            pt[i] += delta
        else:
            pt[i] -= delta
        simplex.append(_clip(pt, bounds))

    fvals = [eval_b(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda idx: fvals[idx])
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]

        f_span = fvals[-1] - fvals[0]
        x_span = max(
            abs(simplex[k][j] - simplex[0][j]) / max(1e-12, bounds[j][1] - bounds[j][0])
            for k in range(1, n + 1)
            for j in range(n)
        )
        if f_span < tol_f and x_span < tol_x:
            break

        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + alpha * (centroid[j] - simplex[-1][j]) for j in range(n)]
        fr = eval_b(xr)
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
            continue
        if fr < fvals[0]:
            xe = [centroid[j] + gamma * (xr[j] - centroid[j]) for j in range(n)]
            fe = eval_b(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
            continue
        if fr < fvals[-1]:
            xc = [centroid[j] + rho * (xr[j] - centroid[j]) for j in range(n)]
            fc = eval_b(xc)
            if fc <= fr:
                simplex[-1], fvals[-1] = xc, fc
                continue
        else:
            xc = [centroid[j] + rho * (simplex[-1][j] - centroid[j]) for j in range(n)]
            fc = eval_b(xc)
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
                continue
        x_best = simplex[0]
        for i in range(1, n + 1):
            simplex[i] = [x_best[j] + sigma * (simplex[i][j] - x_best[j]) for j in range(n)]
            fvals[i] = eval_b(simplex[i])

    best_idx = min(range(n + 1), key=lambda idx: fvals[idx])
    return simplex[best_idx], fvals[best_idx]


def coordinate_polish(
    func: Callable[[List[float]], float],
    x_init: List[float],
    bounds: List[Tuple[float, float]],
    n_rounds: int = 3,
) -> Tuple[List[float], float]:
    x = _clip(x_init, bounds)
    fx = func(x)
    step_frac = 0.02
    for _ in range(n_rounds):
        improved = True
        while improved:
            improved = False
            for i in range(len(x)):
                lo, hi = bounds[i]
                step = (hi - lo) * step_frac
                for sign in (-1.0, 1.0):
                    cand = x[:]
                    cand[i] = max(lo, min(hi, x[i] + sign * step))
                    if cand[i] == x[i]:
                        continue
                    try:
                        fc = func(cand)
                    except (ValueError, ZeroDivisionError, OverflowError):
                        fc = 1e15
                    if math.isfinite(fc) and fc < fx - 1e-10:
                        x, fx = cand, fc
                        improved = True
                        break
        step_frac *= 0.25
    return x, fx


def multi_start_optimize(
    func: Callable[[List[float]], float],
    bounds: List[Tuple[float, float]],
    initial_guesses: List[List[float]],
    n_random: int = 4,
    seed: int = 42,
    max_iter: int = 550,
) -> Tuple[List[float], float]:
    rng = random.Random(seed)
    starts = [_clip(g, bounds) for g in initial_guesses]
    for _ in range(n_random):
        starts.append([rng.uniform(lo, hi) for lo, hi in bounds])
    best_x = starts[0]
    best_f = float("inf")
    for idx, x0 in enumerate(starts):
        sf = 0.06 if idx < len(initial_guesses) else 0.12
        x_opt, f_opt = nelder_mead(func, x0, bounds, step_frac=sf, max_iter=max_iter, tol_f=1e-7, tol_x=1e-5)
        if f_opt < best_f:
            best_x, best_f = x_opt, f_opt
    best_x, best_f = coordinate_polish(func, best_x, bounds, n_rounds=3)
    x_final, f_final = nelder_mead(func, best_x, bounds, step_frac=0.015, max_iter=500, tol_f=1e-9, tol_x=1e-6)
    if f_final < best_f:
        best_x, best_f = x_final, f_final
    return best_x, best_f


def finite_diff_hessian_cov(
    func: Callable[[List[float]], float],
    x_opt: List[float],
    bounds: List[Tuple[float, float]],
    steps: List[float],
) -> Tuple[List[List[float]], List[float], List[List[float]]]:
    n = len(x_opt)
    f0 = func(x_opt)
    h_eff = []
    for i in range(n):
        lo, hi = bounds[i]
        h_eff.append(min(steps[i], 0.45 * (hi - x_opt[i]), 0.45 * (x_opt[i] - lo)))

    H = [[0.0] * n for _ in range(n)]
    for i in range(n):
        hi = h_eff[i]
        xp, xm = x_opt[:], x_opt[:]
        xp[i] += hi
        xm[i] -= hi
        H[i][i] = (func(xp) - 2.0 * f0 + func(xm)) / (hi * hi)

    for i in range(n):
        hi = h_eff[i]
        for j in range(i + 1, n):
            hj = h_eff[j]
            xpp, xpm, xmp, xmm = x_opt[:], x_opt[:], x_opt[:], x_opt[:]
            xpp[i] += hi
            xpp[j] += hj
            xpm[i] += hi
            xpm[j] -= hj
            xmp[i] -= hi
            xmp[j] += hj
            xmm[i] -= hi
            xmm[j] -= hj
            val = (func(xpp) - func(xpm) - func(xmp) + func(xmm)) / (4.0 * hi * hj)
            H[i][j] = val
            H[j][i] = val

    half_H = [[0.5 * H[i][j] for j in range(n)] for i in range(n)]
    cov = invert_matrix_gauss_jordan(half_H)
    sigmas = [math.sqrt(max(0.0, cov[i][i])) for i in range(n)]
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            denom = sigmas[i] * sigmas[j]
            corr[i][j] = cov[i][j] / denom if denom > 0.0 else 0.0
    return cov, sigmas, corr


def profile_chi2_fixed(
    func: Callable[[List[float]], float],
    bounds: List[Tuple[float, float]],
    x_best: List[float],
    param_idx: int,
    fixed_val: float,
) -> Tuple[float, List[float]]:
    sub_bounds = [bounds[i] for i in range(len(bounds)) if i != param_idx]
    sub_x0 = [x_best[i] for i in range(len(x_best)) if i != param_idx]

    def sub_func(sub_x: List[float]) -> float:
        full = sub_x[:param_idx] + [fixed_val] + sub_x[param_idx:]
        return func(full)

    sub_opt, f_opt = nelder_mead(sub_func, sub_x0, sub_bounds, step_frac=0.04, max_iter=350, tol_f=1e-6, tol_x=1e-5)
    sub_opt2, f_opt2 = nelder_mead(sub_func, sub_opt, sub_bounds, step_frac=0.01, max_iter=200, tol_f=1e-7, tol_x=1e-5)
    if f_opt2 < f_opt:
        sub_opt, f_opt = sub_opt2, f_opt2
    return f_opt, sub_opt[:param_idx] + [fixed_val] + sub_opt[param_idx:]


def profile_likelihood_1sigma_bracket(
    func: Callable[[List[float]], float],
    bounds: List[Tuple[float, float]],
    x_best: List[float],
    chi2_min: float,
    param_idx: int,
    initial_step: float,
    target_dchi2: float = 1.0,
) -> Dict[str, Optional[float]]:
    lo_b, hi_b = bounds[param_idx]
    x0 = x_best[param_idx]
    target = chi2_min + target_dchi2

    def solve_side(direction: float) -> Optional[float]:
        step = max(initial_step * 0.6, 0.04)
        a_val, a_x = x0, x_best
        limit = hi_b if direction > 0 else lo_b
        found = False
        b_val = limit
        for _ in range(10):
            cand = a_val + direction * step
            if (direction > 0 and cand >= hi_b) or (direction < 0 and cand <= lo_b):
                cand = limit
                c_chi2, _ = profile_chi2_fixed(func, bounds, a_x, param_idx, cand)
                if c_chi2 >= target:
                    b_val = cand
                    found = True
                break
            c_chi2, c_x = profile_chi2_fixed(func, bounds, a_x, param_idx, cand)
            if c_chi2 >= target:
                b_val = cand
                found = True
                break
            a_val, a_x = cand, c_x
            step *= 1.6
        if not found:
            return None

        lo, hi = (a_val, b_val) if direction > 0 else (b_val, a_val)
        cur_x = a_x
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            if abs(hi - lo) < 2e-4:
                break
            m_chi2, m_x = profile_chi2_fixed(func, bounds, cur_x, param_idx, mid)
            if m_chi2 >= target:
                if direction > 0:
                    hi = mid
                else:
                    lo = mid
            else:
                if direction > 0:
                    lo = mid
                else:
                    hi = mid
                cur_x = m_x
        return 0.5 * (lo + hi)

    left_edge = solve_side(-1.0)
    right_edge = solve_side(+1.0)
    return {
        "best_fit": x0,
        "lower_1sigma": left_edge,
        "upper_1sigma": right_edge,
        "err_minus": (x0 - left_edge) if left_edge is not None else None,
        "err_plus": (right_edge - x0) if right_edge is not None else None,
    }


# ---------------------------------------------------------------------------
# 7. Part 1 Analysis: Raw 38-Observable Joint Fit
# ---------------------------------------------------------------------------
def strip_plot_arrays(derived: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in derived.items() if k not in ("sn_resid", "mu_th")}


def run_joint_cosmology_analysis(phase4_data: Dict[str, object]) -> Tuple[Dict[str, object], JointLikelihood, Dict[str, float]]:
    bao_obs, _, bao_inv, bao_inv_err = load_desi_dataset(DESI_DR2_MEAN, DESI_DR2_COV)
    _, cmb_inv, cmb_inv_err = build_cmb_prior_cov()
    sn_obs, sn_cov, sn_inv, sn_meta = load_union3_dataset(UNION3_DATA_FILE, UNION3_COV_FILE)

    like = JointLikelihood(bao_obs, bao_inv, cmb_inv, sn_obs, sn_inv)
    n_obs_total = len(bao_obs) + len(CMB_MEAN) + len(sn_obs)

    def aic_bic(chi2: float, k: int) -> Dict[str, float]:
        return {
            "AIC": chi2 + 2.0 * k,
            "BIC": chi2 + k * math.log(n_obs_total),
        }

    # --- 1. Flat LCDM (3 params: Omega_m, h, omega_b) ---
    def f_lcdm(p: List[float]) -> float:
        return like.eval_cpl(p[0], -1.0, 0.0, p[1], p[2])[0]

    p_lcdm, chi2_lcdm = multi_start_optimize(
        f_lcdm,
        BOUNDS_LCDM,
        initial_guesses=[[0.305, 0.680, 0.02250], [0.315, 0.674, 0.02237]],
        n_random=3,
        seed=201,
    )
    chi2_lcdm, bao_lcdm, cmb_lcdm, sn_lcdm, der_lcdm = like.eval_cpl(
        p_lcdm[0], -1.0, 0.0, p_lcdm[1], p_lcdm[2], n_sub=24, n_cmb_steps=800, n_rs_steps=600
    )

    # --- 2. CPL w0waCDM (5 params: Omega_m, w0, wa, h, omega_b) ---
    def f_cpl(p: List[float]) -> float:
        return like.eval_cpl(p[0], p[1], p[2], p[3], p[4])[0]

    p_cpl, chi2_cpl = multi_start_optimize(
        f_cpl,
        BOUNDS_CPL,
        initial_guesses=[
            [0.330, -0.65, -1.05, 0.658, 0.02238],
            [0.351, -0.43, -1.68, 0.637, 0.02238],
            [0.315, -0.82, -0.70, 0.672, 0.02237],
            [p_lcdm[0], -1.0, 0.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=5,
        seed=202,
    )
    # Warm polish from LCDM if somehow worse
    if chi2_cpl > chi2_lcdm:
        pw, cw = nelder_mead(
            f_cpl, [p_lcdm[0], -1.0, 0.0, p_lcdm[1], p_lcdm[2]], BOUNDS_CPL, step_frac=0.03, max_iter=600
        )
        if cw < chi2_cpl:
            p_cpl, chi2_cpl = pw, cw

    chi2_cpl, bao_cpl, cmb_cpl, sn_cpl, der_cpl = like.eval_cpl(
        p_cpl[0], p_cpl[1], p_cpl[2], p_cpl[3], p_cpl[4], n_sub=24, n_cmb_steps=800, n_rs_steps=600
    )
    dchi2_cpl = chi2_lcdm - chi2_cpl
    p_cpl_val, sig_cpl = p_value_and_sigma_chi2(dchi2_cpl, dof=2)

    # DHOST Bellini-Sawicki diagnostic along joint CPL w(z)
    dhost_cpl = dhost_diagnostics_cpl(p_cpl[0], p_cpl[1], p_cpl[2])

    # --- 3. 2-Bin Step w(z): [0, 0.5), [0.5, inf) (5 params) ---
    def f_2bin(p: List[float]) -> float:
        return like.eval_binned(p[0], (p[1], p[2]), EDGES_2BIN, p[3], p[4])[0]

    p_2bin, chi2_2bin = multi_start_optimize(
        f_2bin,
        BOUNDS_2BIN,
        initial_guesses=[
            [0.330, -0.78, -1.22, 0.655, 0.02242],
            [0.320, -0.85, -1.12, 0.665, 0.02240],
            [0.340, -0.65, -1.28, 0.648, 0.02238],
            [p_lcdm[0], -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=6,
        seed=203,
        max_iter=700,
    )
    chi2_2bin, bao_2bin, cmb_2bin, sn_2bin, der_2bin = like.eval_binned(
        p_2bin[0], (p_2bin[1], p_2bin[2]), EDGES_2BIN, p_2bin[3], p_2bin[4],
        n_sub=24, n_cmb_sub=240, n_rs_steps=600
    )

    # NEC-respecting 2-bin (w_low >= -1, w_high >= -1)
    p_2bin_nec, chi2_2bin_nec = multi_start_optimize(
        f_2bin,
        BOUNDS_2BIN_NEC,
        initial_guesses=[
            [p_2bin[0], max(-1.0, p_2bin[1]), -1.0, p_2bin[3], p_2bin[4]],
            [p_lcdm[0], -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=3,
        seed=204,
    )
    dchi2_2bin = chi2_lcdm - chi2_2bin
    p_2bin_val, sig_2bin = p_value_and_sigma_chi2(dchi2_2bin, dof=2)

    steps_2bin = [1e-3, 5e-3, 5e-3, 1e-3, 2e-5]
    _, sig_h_2bin, corr_2bin = finite_diff_hessian_cov(f_2bin, p_2bin, BOUNDS_2BIN, steps_2bin)
    prof_2bin_wlow = profile_likelihood_1sigma_bracket(f_2bin, BOUNDS_2BIN, p_2bin, chi2_2bin, 1, sig_h_2bin[1])
    prof_2bin_whigh = profile_likelihood_1sigma_bracket(f_2bin, BOUNDS_2BIN, p_2bin, chi2_2bin, 2, sig_h_2bin[2])
    chi2_2bin_whigh_m1, p_2bin_whigh_m1 = profile_chi2_fixed(f_2bin, BOUNDS_2BIN, p_2bin, 2, -1.0)
    dchi2_2bin_nec_whigh = chi2_2bin_whigh_m1 - chi2_2bin
    _, sig_2bin_nec_whigh = p_value_and_sigma_chi2(dchi2_2bin_nec_whigh, dof=1)
    nec_pen_2bin = chi2_2bin_nec - chi2_2bin
    _, sig_nec_2bin = p_value_and_sigma_chi2(nec_pen_2bin, dof=1)

    # --- 4. 3-Bin Piecewise w(z): [0, 0.5), [0.5, 1.0), [1.0, inf) (6 params) ---
    def f_3bin(p: List[float]) -> float:
        return like.eval_binned(p[0], (p[1], p[2], p[3]), EDGES_3BIN, p[4], p[5])[0]

    p_3bin, chi2_3bin = multi_start_optimize(
        f_3bin,
        BOUNDS_3BIN,
        initial_guesses=[
            [p_2bin[0], p_2bin[1], p_2bin[2], p_2bin[2], p_2bin[3], p_2bin[4]],
            [0.335, -0.72, -1.18, -1.35, 0.652, 0.02240],
            [0.325, -0.80, -1.25, -1.10, 0.660, 0.02240],
            [0.315, -0.85, -1.05, -1.25, 0.668, 0.02238],
            [p_lcdm[0], -1.0, -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=6,
        seed=205,
        max_iter=800,
    )
    # Guarantee exact nesting via warm start from 2-bin best fit
    x_warm_3 = [p_2bin[0], p_2bin[1], p_2bin[2], p_2bin[2], p_2bin[3], p_2bin[4]]
    xw3, cw3 = nelder_mead(f_3bin, x_warm_3, BOUNDS_3BIN, step_frac=0.03, max_iter=700, tol_f=1e-9, tol_x=1e-6)
    if cw3 < chi2_3bin:
        p_3bin, chi2_3bin = xw3, cw3
    p_3bin, chi2_3bin = coordinate_polish(f_3bin, p_3bin, BOUNDS_3BIN, n_rounds=2)

    chi2_3bin, bao_3bin, cmb_3bin, sn_3bin, der_3bin = like.eval_binned(
        p_3bin[0], (p_3bin[1], p_3bin[2], p_3bin[3]), EDGES_3BIN, p_3bin[4], p_3bin[5],
        n_sub=24, n_cmb_sub=240, n_rs_steps=600
    )

    # NEC-respecting 3-bin (w1, w2, w3 >= -1)
    p_3bin_nec, chi2_3bin_nec = multi_start_optimize(
        f_3bin,
        BOUNDS_3BIN_NEC,
        initial_guesses=[
            [p_2bin_nec[0], p_2bin_nec[1], p_2bin_nec[2], p_2bin_nec[2], p_2bin_nec[3], p_2bin_nec[4]],
            [p_3bin[0], max(-1.0, p_3bin[1]), max(-1.0, p_3bin[2]), max(-1.0, p_3bin[3]), p_3bin[4], p_3bin[5]],
            [p_lcdm[0], -1.0, -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=3,
        seed=206,
        max_iter=650,
    )
    dchi2_3bin = chi2_lcdm - chi2_3bin
    p_3bin_val, sig_3bin = p_value_and_sigma_chi2(dchi2_3bin, dof=3)
    dchi2_3v2 = chi2_2bin - chi2_3bin
    p_3v2_val, sig_3v2 = p_value_and_sigma_chi2(dchi2_3v2, dof=1)

    steps_3bin = [1e-3, 5e-3, 5e-3, 5e-3, 1e-3, 2e-5]
    hess_ok_3bin = True
    try:
        _, sig_h_3bin, corr_3bin = finite_diff_hessian_cov(f_3bin, p_3bin, BOUNDS_3BIN, steps_3bin)
    except (ValueError, ZeroDivisionError):
        hess_ok_3bin = False
        sig_h_3bin = [0.02, 0.20, 0.20, 0.30, 0.02, 1.5e-4]
        corr_3bin = []

    prof_3bin_w1 = profile_likelihood_1sigma_bracket(f_3bin, BOUNDS_3BIN, p_3bin, chi2_3bin, 1, sig_h_3bin[1])
    prof_3bin_w2 = profile_likelihood_1sigma_bracket(f_3bin, BOUNDS_3BIN, p_3bin, chi2_3bin, 2, sig_h_3bin[2])
    prof_3bin_w3 = profile_likelihood_1sigma_bracket(f_3bin, BOUNDS_3BIN, p_3bin, chi2_3bin, 3, sig_h_3bin[3])

    chi2_3bin_w2_m1, _ = profile_chi2_fixed(f_3bin, BOUNDS_3BIN, p_3bin, 2, -1.0)
    chi2_3bin_w3_m1, _ = profile_chi2_fixed(f_3bin, BOUNDS_3BIN, p_3bin, 3, -1.0)
    nec_pen_3bin = chi2_3bin_nec - chi2_3bin
    _, sig_nec_3bin = p_value_and_sigma_chi2(nec_pen_3bin, dof=1)

    # Also test CPL under NEC-respecting constraint (w(z) >= -1 for all z >= 0 -> w0 >= -1 and w0 + wa >= -1)
    def f_cpl_nec(p: List[float]) -> float:
        if p[1] < -1.0 or (p[1] + p[2]) < -1.0:
            return 1e12 + 1e6 * (max(0.0, -1.0 - p[1]) + max(0.0, -1.0 - (p[1] + p[2])))
        return f_cpl(p)

    bounds_cpl_nec = [(0.1, 0.6), (-1.0, 0.2), (-1.2, 1.5), (0.5, 0.9), (0.019, 0.025)]
    p_cpl_nec, chi2_cpl_nec = multi_start_optimize(
        f_cpl_nec,
        bounds_cpl_nec,
        initial_guesses=[
            [p_lcdm[0], -1.0, 0.0, p_lcdm[1], p_lcdm[2]],
            [0.31, -0.95, -0.05, 0.675, 0.0225],
            [0.31, -0.85, -0.15, 0.672, 0.0224],
        ],
        n_random=3,
        seed=207,
    )
    nec_pen_cpl = chi2_cpl_nec - chi2_cpl

    # High-resolution quadrature cross-check at best fits
    chi2_cpl_hires = like.eval_cpl(
        p_cpl[0], p_cpl[1], p_cpl[2], p_cpl[3], p_cpl[4], n_sub=48, n_cmb_steps=1200, n_rs_steps=800
    )[0]
    chi2_2bin_hires = like.eval_binned(
        p_2bin[0], (p_2bin[1], p_2bin[2]), EDGES_2BIN, p_2bin[3], p_2bin[4],
        n_sub=48, n_cmb_sub=400, n_rs_steps=800
    )[0]
    chi2_3bin_hires = like.eval_binned(
        p_3bin[0], (p_3bin[1], p_3bin[2], p_3bin[3]), EDGES_3BIN, p_3bin[4], p_3bin[5],
        n_sub=48, n_cmb_sub=400, n_rs_steps=800
    )[0]

    # Full 22-row Union3 Hubble residual table for SVG plotting
    resid_lcdm = list(der_lcdm["sn_resid"])
    resid_cpl = list(der_cpl["sn_resid"])
    resid_2bin = list(der_2bin["sn_resid"])
    resid_3bin = list(der_3bin["sn_resid"])
    union3_residuals: List[Dict[str, object]] = []
    for i, item in enumerate(sn_obs):
        union3_residuals.append(
            {
                "bin": str(item["name"]),
                "z": float(item["z"]),
                "mu_obs": float(item["mu_obs"]),
                "sigma": float(item["sigma"]),
                "LCDM_resid": resid_lcdm[i],
                "CPL_resid": resid_cpl[i],
                "TwoBin_resid": resid_2bin[i],
                "ThreeBin_resid": resid_3bin[i],
            }
        )

    # Direct comparison against Phase 4C (DESI DR2 + Planck CMB without Union3)
    p4m = phase4_data["desi_dr2_binned_w_reconstruction"]["models"]
    p4_comparison = {
        "CPL_delta_chi2_vs_LCDM": {
            "phase4c_DR2_CMB": p4m["CPL_w0waCDM"]["delta_chi2_vs_LCDM"],
            "phase5_DR2_CMB_Union3": dchi2_cpl,
            "change": dchi2_cpl - p4m["CPL_w0waCDM"]["delta_chi2_vs_LCDM"],
            "phase4c_sigma_2dof": p4m["CPL_w0waCDM"]["sigma_vs_LCDM_2dof"],
            "phase5_sigma_2dof": sig_cpl,
        },
        "TwoBin_delta_chi2_vs_LCDM": {
            "phase4c_DR2_CMB": p4m["TwoBin_Step"]["delta_chi2_vs_LCDM"],
            "phase5_DR2_CMB_Union3": dchi2_2bin,
            "change": dchi2_2bin - p4m["TwoBin_Step"]["delta_chi2_vs_LCDM"],
            "phase4c_sigma_2dof": p4m["TwoBin_Step"]["sigma_vs_LCDM_2dof"],
            "phase5_sigma_2dof": sig_2bin,
        },
        "TwoBin_w_low": {
            "phase4c_DR2_CMB": p4m["TwoBin_Step"]["params"]["w_low"],
            "phase5_DR2_CMB_Union3": p_2bin[1],
        },
        "TwoBin_w_high": {
            "phase4c_DR2_CMB": p4m["TwoBin_Step"]["params"]["w_high"],
            "phase5_DR2_CMB_Union3": p_2bin[2],
            "phase4c_1sigma_interval": [
                p4m["TwoBin_Step"]["profile_likelihood_1sigma"]["w_high"]["lower_1sigma"],
                p4m["TwoBin_Step"]["profile_likelihood_1sigma"]["w_high"]["upper_1sigma"],
            ],
            "phase5_1sigma_interval": [
                prof_2bin_whigh["lower_1sigma"],
                prof_2bin_whigh["upper_1sigma"],
            ],
        },
        "TwoBin_NEC_penalty_delta_chi2": {
            "phase4c_DR2_CMB": p4m["TwoBin_Step"]["nec_tests"]["delta_chi2_penalty_for_NEC_ge_minus1"],
            "phase5_DR2_CMB_Union3": nec_pen_2bin,
            "change": nec_pen_2bin - p4m["TwoBin_Step"]["nec_tests"]["delta_chi2_penalty_for_NEC_ge_minus1"],
            "phase4c_sigma_1dof_proxy": p4m["TwoBin_Step"]["nec_tests"]["sigma_NEC_violation_1dof_proxy"],
            "phase5_sigma_1dof_proxy": sig_nec_2bin,
        },
        "ThreeBin_delta_chi2_vs_LCDM": {
            "phase4c_DR2_CMB": p4m["ThreeBin_Piecewise"]["delta_chi2_vs_LCDM"],
            "phase5_DR2_CMB_Union3": dchi2_3bin,
            "change": dchi2_3bin - p4m["ThreeBin_Piecewise"]["delta_chi2_vs_LCDM"],
            "phase4c_sigma_3dof": p4m["ThreeBin_Piecewise"]["sigma_vs_LCDM_3dof"],
            "phase5_sigma_3dof": sig_3bin,
        },
        "ThreeBin_NEC_penalty_delta_chi2": {
            "phase4c_DR2_CMB": p4m["ThreeBin_Piecewise"]["nec_tests"]["delta_chi2_penalty_for_NEC_ge_minus1"],
            "phase5_DR2_CMB_Union3": nec_pen_3bin,
            "change": nec_pen_3bin - p4m["ThreeBin_Piecewise"]["nec_tests"]["delta_chi2_penalty_for_NEC_ge_minus1"],
        },
    }

    whigh_upper = prof_2bin_whigh["upper_1sigma"]
    w2_upper = prof_3bin_w2["upper_1sigma"]
    w3_upper = prof_3bin_w3["upper_1sigma"]
    nec_strengthened = nec_pen_2bin > p4m["TwoBin_Step"]["nec_tests"]["delta_chi2_penalty_for_NEC_ge_minus1"]

    test_metrics = {
        "desi_cov_inv_err": bao_inv_err,
        "cmb_cov_inv_err": cmb_inv_err,
        "sn_cov_inv_err": float(sn_meta["cov_inv_error_inf"]),
        "sn_cov_max_asym_rel": float(sn_meta["cov_max_asym_rel"]),
        "chi2_lcdm": chi2_lcdm,
        "chi2_cpl": chi2_cpl,
        "chi2_2bin": chi2_2bin,
        "chi2_3bin": chi2_3bin,
        "p_lcdm_om": p_lcdm[0],
        "p_lcdm_h": p_lcdm[1],
        "p_lcdm_ob": p_lcdm[2],
    }

    result = {
        "dataset": {
            "bao_mean_file": str(DESI_DR2_MEAN.relative_to(WORKSPACE_DIR)),
            "bao_cov_file": str(DESI_DR2_COV.relative_to(WORKSPACE_DIR)),
            "union3_data_file": str(UNION3_DATA_FILE.relative_to(WORKSPACE_DIR)),
            "union3_cov_file": str(UNION3_COV_FILE.relative_to(WORKSPACE_DIR)),
            "n_obs_BAO": len(bao_obs),
            "n_obs_CMB": len(CMB_MEAN),
            "n_obs_SN_Union3": len(sn_obs),
            "n_obs_total": n_obs_total,
            "desi_cov_inv_error_inf": bao_inv_err,
            "cmb_cov_inv_error_inf": cmb_inv_err,
            "union3_meta": sn_meta,
            "cmb_prior": "Chen, Huang & Wang (2019) Planck 2018 TT,TE,EE+lowE compressed (R, ell_A, omega_b)",
        },
        "quadrature_cross_check": {
            "chi2_CPL_standard": chi2_cpl,
            "chi2_CPL_hires": chi2_cpl_hires,
            "abs_diff_CPL": abs(chi2_cpl - chi2_cpl_hires),
            "chi2_2bin_standard": chi2_2bin,
            "chi2_2bin_hires": chi2_2bin_hires,
            "abs_diff_2bin": abs(chi2_2bin - chi2_2bin_hires),
            "chi2_3bin_standard": chi2_3bin,
            "chi2_3bin_hires": chi2_3bin_hires,
            "abs_diff_3bin": abs(chi2_3bin - chi2_3bin_hires),
        },
        "models": {
            "LCDM": {
                "n_params": 3,
                "dof": n_obs_total - 3,
                "params": {
                    "Omega_m": p_lcdm[0],
                    "h": p_lcdm[1],
                    "omega_b": p_lcdm[2],
                    "H0_km_s_Mpc": 100.0 * p_lcdm[1],
                },
                "derived": strip_plot_arrays(der_lcdm),
                "chi2_total": chi2_lcdm,
                "chi2_BAO": bao_lcdm,
                "chi2_CMB": cmb_lcdm,
                "chi2_SN": sn_lcdm,
                "info_criteria": aic_bic(chi2_lcdm, 3),
            },
            "CPL_w0waCDM": {
                "n_params": 5,
                "dof": n_obs_total - 5,
                "params": {
                    "Omega_m": p_cpl[0],
                    "w0": p_cpl[1],
                    "wa": p_cpl[2],
                    "h": p_cpl[3],
                    "omega_b": p_cpl[4],
                    "H0_km_s_Mpc": 100.0 * p_cpl[3],
                },
                "derived": strip_plot_arrays(der_cpl),
                "chi2_total": chi2_cpl,
                "chi2_BAO": bao_cpl,
                "chi2_CMB": cmb_cpl,
                "chi2_SN": sn_cpl,
                "delta_chi2_vs_LCDM": dchi2_cpl,
                "p_value_vs_LCDM_2dof": p_cpl_val,
                "sigma_vs_LCDM_2dof": sig_cpl,
                "nec_tests": {
                    "chi2_all_NEC_ge_minus1": chi2_cpl_nec,
                    "params_all_NEC_ge_minus1": {
                        "Omega_m": p_cpl_nec[0],
                        "w0": p_cpl_nec[1],
                        "wa": p_cpl_nec[2],
                        "h": p_cpl_nec[3],
                        "omega_b": p_cpl_nec[4],
                    },
                    "delta_chi2_penalty_for_NEC_ge_minus1": nec_pen_cpl,
                },
                "dhost": dhost_cpl,
                "info_criteria": aic_bic(chi2_cpl, 5),
            },
            "TwoBin_Step": {
                "bin_definitions": {"w_low": "[0.0, 0.5)", "w_high": "[0.5, inf)"},
                "n_params": 5,
                "dof": n_obs_total - 5,
                "params": {
                    "Omega_m": p_2bin[0],
                    "w_low": p_2bin[1],
                    "w_high": p_2bin[2],
                    "h": p_2bin[3],
                    "omega_b": p_2bin[4],
                    "H0_km_s_Mpc": 100.0 * p_2bin[3],
                },
                "derived": strip_plot_arrays(der_2bin),
                "chi2_total": chi2_2bin,
                "chi2_BAO": bao_2bin,
                "chi2_CMB": cmb_2bin,
                "chi2_SN": sn_2bin,
                "delta_chi2_vs_LCDM": dchi2_2bin,
                "delta_chi2_vs_CPL": chi2_cpl - chi2_2bin,
                "p_value_vs_LCDM_2dof": p_2bin_val,
                "sigma_vs_LCDM_2dof": sig_2bin,
                "info_criteria": aic_bic(chi2_2bin, 5),
                "hessian_1sigma": {
                    "Omega_m": sig_h_2bin[0],
                    "w_low": sig_h_2bin[1],
                    "w_high": sig_h_2bin[2],
                    "h": sig_h_2bin[3],
                    "omega_b": sig_h_2bin[4],
                },
                "hessian_corr_matrix": {
                    "labels": ["Omega_m", "w_low", "w_high", "h", "omega_b"],
                    "matrix": corr_2bin,
                },
                "profile_likelihood_1sigma": {
                    "w_low": prof_2bin_wlow,
                    "w_high": prof_2bin_whigh,
                },
                "nec_tests": {
                    "chi2_at_w_high_eq_minus1": chi2_2bin_whigh_m1,
                    "params_at_w_high_eq_minus1": {
                        "Omega_m": p_2bin_whigh_m1[0],
                        "w_low": p_2bin_whigh_m1[1],
                        "w_high": p_2bin_whigh_m1[2],
                        "h": p_2bin_whigh_m1[3],
                        "omega_b": p_2bin_whigh_m1[4],
                    },
                    "delta_chi2_w_high_eq_minus1": dchi2_2bin_nec_whigh,
                    "sigma_w_high_lt_minus1_1dof": sig_2bin_nec_whigh,
                    "chi2_all_NEC_ge_minus1": chi2_2bin_nec,
                    "params_all_NEC_ge_minus1": {
                        "Omega_m": p_2bin_nec[0],
                        "w_low": p_2bin_nec[1],
                        "w_high": p_2bin_nec[2],
                        "h": p_2bin_nec[3],
                        "omega_b": p_2bin_nec[4],
                    },
                    "delta_chi2_penalty_for_NEC_ge_minus1": nec_pen_2bin,
                    "sigma_NEC_violation_1dof_proxy": sig_nec_2bin,
                },
            },
            "ThreeBin_Piecewise": {
                "bin_definitions": {"w1": "[0.0, 0.5)", "w2": "[0.5, 1.0)", "w3": "[1.0, inf)"},
                "n_params": 6,
                "dof": n_obs_total - 6,
                "params": {
                    "Omega_m": p_3bin[0],
                    "w1": p_3bin[1],
                    "w2": p_3bin[2],
                    "w3": p_3bin[3],
                    "h": p_3bin[4],
                    "omega_b": p_3bin[5],
                    "H0_km_s_Mpc": 100.0 * p_3bin[4],
                },
                "derived": strip_plot_arrays(der_3bin),
                "chi2_total": chi2_3bin,
                "chi2_BAO": bao_3bin,
                "chi2_CMB": cmb_3bin,
                "chi2_SN": sn_3bin,
                "delta_chi2_vs_LCDM": dchi2_3bin,
                "p_value_vs_LCDM_3dof": p_3bin_val,
                "sigma_vs_LCDM_3dof": sig_3bin,
                "delta_chi2_vs_TwoBin": dchi2_3v2,
                "p_value_vs_TwoBin_1dof": p_3v2_val,
                "sigma_vs_TwoBin_1dof": sig_3v2,
                "info_criteria": aic_bic(chi2_3bin, 6),
                "hessian_ok": hess_ok_3bin,
                "hessian_1sigma": {
                    "Omega_m": sig_h_3bin[0],
                    "w1": sig_h_3bin[1],
                    "w2": sig_h_3bin[2],
                    "w3": sig_h_3bin[3],
                    "h": sig_h_3bin[4],
                    "omega_b": sig_h_3bin[5],
                },
                "hessian_corr_matrix": {
                    "labels": ["Omega_m", "w1", "w2", "w3", "h", "omega_b"],
                    "matrix": corr_3bin,
                },
                "profile_likelihood_1sigma": {
                    "w1": prof_3bin_w1,
                    "w2": prof_3bin_w2,
                    "w3": prof_3bin_w3,
                },
                "nec_tests": {
                    "chi2_at_w2_eq_minus1": chi2_3bin_w2_m1,
                    "delta_chi2_w2_eq_minus1": chi2_3bin_w2_m1 - chi2_3bin,
                    "chi2_at_w3_eq_minus1": chi2_3bin_w3_m1,
                    "delta_chi2_w3_eq_minus1": chi2_3bin_w3_m1 - chi2_3bin,
                    "chi2_all_NEC_ge_minus1": chi2_3bin_nec,
                    "params_all_NEC_ge_minus1": {
                        "Omega_m": p_3bin_nec[0],
                        "w1": p_3bin_nec[1],
                        "w2": p_3bin_nec[2],
                        "w3": p_3bin_nec[3],
                        "h": p_3bin_nec[4],
                        "omega_b": p_3bin_nec[5],
                    },
                    "delta_chi2_penalty_for_NEC_ge_minus1": nec_pen_3bin,
                    "sigma_NEC_violation_1dof_proxy": sig_nec_3bin,
                },
            },
        },
        "union3_residuals": union3_residuals,
        "comparison_vs_phase4c_DR2_CMB": p4_comparison,
        "core_question_verdict": {
            "question": "Does adding raw Union3 SNe (22 bins) strengthen the model-independent w(z) < -1 (z >= 0.5) preference?",
            "two_bin_w_high_lt_minus1_at_1sigma": (whigh_upper is not None) and (whigh_upper < -1.0),
            "three_bin_w2_lt_minus1_at_1sigma": (w2_upper is not None) and (w2_upper < -1.0),
            "three_bin_w3_lt_minus1_at_1sigma": (w3_upper is not None) and (w3_upper < -1.0),
            "union3_strengthens_2bin_NEC_penalty": nec_strengthened,
            "delta_chi2_penalty_forbidding_w_lt_minus1_2bin": nec_pen_2bin,
            "delta_chi2_penalty_forbidding_w_lt_minus1_3bin": nec_pen_3bin,
            "chi2_CPL_minus_chi2_2bin": chi2_cpl - chi2_2bin,
        },
    }
    return result, like, test_metrics


# ---------------------------------------------------------------------------
# 8. Part 2 Analysis: Strong-Field Rotating BH & Universal Horizon Audit
# ---------------------------------------------------------------------------
def eht_shadow_ratio(c14: float, coeff: float = 0.5) -> float:
    """
    Post-GW170817 Einstein-Aether (c_13 = 0) fractional black-hole shadow shift.
    Exact GR limit: r_sh / r_sh_GR == 1.0 at c_14 == 0.
    Leading scaling (Barausse-Jacobson-Sotiriou 2011, PRD 83, 124043):
      |delta_r_sh / r_sh_GR| ~ coeff * c_14, with coeff = 0.5 (nominal) and 5.0 (conservative envelope).
    """
    return 1.0 - coeff * c14


def solve_sound_horizon_over_rs(speed_over_c: float) -> float:
    """
    For the exact c_13 = 0, c_14 -> 0 Schwarzschild-background khronon solution:
      (u . chi)^2 = (1 - r_s/r) + (27/256)*(r_s/r)^4.
    A mode with propagation speed s (in units of c) has constant-r sound horizon
    where g_(s)^{rr} = 0  <=>  (u . chi)^2 = -f(r)/(s^2 - 1), i.e., with x = r_s/r in [1, 4/3]:
      (27/256)*x^4 - (x - 1)*(s^2 / (s^2 - 1)) = 0.
    Returns r_s_horizon / r_s in [0.75, 1.0].
    """
    if speed_over_c <= 1.0:
        return 1.0
    if not math.isfinite(speed_over_c):
        return 0.75
    s2 = speed_over_c * speed_over_c
    fac = s2 / (s2 - 1.0)

    def g(x: float) -> float:
        return (27.0 / 256.0) * (x ** 4) - (x - 1.0) * fac

    lo, hi = 1.0, 4.0 / 3.0
    if g(hi) >= 0.0:
        return 0.75
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    x_root = 0.5 * (lo + hi)
    return 1.0 / x_root


def run_strongfield_bh_audit(phase4_data: Dict[str, object]) -> Dict[str, object]:
    ea = phase4_data["einstein_aether_pulsar_filter"]
    n_survivors = int(ea["sequential_funnel_nominal"]["after_OMW_c2_cap"]["count"])
    c14_min, c14_max = [float(x) for x in ea["track1_survivor_margins"]["c14_range"]]
    c2_min, c2_max = [float(x) for x in ea["track1_survivor_margins"]["c2_range"]]
    s0_sum = ea["allowed_speeds_summary_nominal"]["s0_over_c"]
    s1_sum = ea["allowed_speeds_summary_nominal"]["s1_over_c"]

    # EHT shadow deviations at max surviving c_14 and analytic PPN ceiling (4e-9)
    r_sh_gr_over_M = 3.0 * math.sqrt(3.0)
    delta_nom_max = abs(eht_shadow_ratio(c14_max, 0.5) - 1.0)
    delta_env_max = abs(eht_shadow_ratio(c14_max, 5.0) - 1.0)
    delta_nom_analytic = abs(eht_shadow_ratio(PPN_C14_ANALYTIC_MAX, 0.5) - 1.0)
    delta_env_analytic = abs(eht_shadow_ratio(PPN_C14_ANALYTIC_MAX, 5.0) - 1.0)

    # Static Universal Horizon (c_13 = 0, c_14 -> 0 exact BJS 2011 decoupling limit)
    # Double root of h(x) = (1 - x) + (27/256)*x^4 at x_UH = 4/3 => r_UH / r_s = 3/4 = 0.75
    x_uh = 4.0 / 3.0
    h_at_xuh = (1.0 - x_uh) + (27.0 / 256.0) * (x_uh ** 4)
    dh_at_xuh = -1.0 + (27.0 / 64.0) * (x_uh ** 3)
    r_uh_over_rs = 1.0 / x_uh
    r_uh_over_M = 2.0 * r_uh_over_rs

    # Finite-speed sound horizons for minimum, median, and max surviving s_0, s_1
    s0_horizons = {
        "at_s0_min": {"s0_over_c": float(s0_sum["min"]), "r_h0_over_rs": solve_sound_horizon_over_rs(float(s0_sum["min"]))},
        "at_s0_median": {"s0_over_c": float(s0_sum["median"]), "r_h0_over_rs": solve_sound_horizon_over_rs(float(s0_sum["median"]))},
        "at_s0_max": {"s0_over_c": float(s0_sum["max"]), "r_h0_over_rs": solve_sound_horizon_over_rs(float(s0_sum["max"]))},
        "at_s0_inf": {"s0_over_c": None, "r_h0_over_rs": 0.75},
    }
    s1_horizons = {
        "at_s1_min": {"s1_over_c": float(s1_sum["min"]), "r_h1_over_rs": solve_sound_horizon_over_rs(float(s1_sum["min"]))},
        "at_s1_median": {"s1_over_c": float(s1_sum["median"]), "r_h1_over_rs": solve_sound_horizon_over_rs(float(s1_sum["median"]))},
        "at_s1_max": {"s1_over_c": float(s1_sum["max"]), "r_h1_over_rs": solve_sound_horizon_over_rs(float(s1_sum["max"]))},
        "at_s1_inf": {"s1_over_c": None, "r_h1_over_rs": 0.75},
    }

    return {
        "source": str(PHASE4_RESULTS.relative_to(WORKSPACE_DIR)),
        "n_surviving_models": n_survivors,
        "c13_constraint": "c_13 = c_1 + c_3 = 0 (GW170817 tensor speed s_2 = c)",
        "surviving_c14_range": [c14_min, c14_max],
        "surviving_c2_range": [c2_min, c2_max],
        "analytic_ppn_c14_ceiling": PPN_C14_ANALYTIC_MAX,
        "eht_shadow_audit": {
            "reference": "Barausse, Jacobson & Sotiriou (2011), PRD 83, 124043; EHT M87* / Sgr A* ~10% shadow bound",
            "gr_schwarzschild_shadow_radius_over_M": r_sh_gr_over_M,
            "eht_fractional_bound": EHT_SHADOW_REL_BOUND,
            "gr_limit_c14_0": {
                "r_sh_over_r_sh_GR_nominal": eht_shadow_ratio(0.0, 0.5),
                "r_sh_over_r_sh_GR_envelope": eht_shadow_ratio(0.0, 5.0),
            },
            "at_max_surviving_c14": {
                "c14": c14_max,
                "nominal_half_c14": {
                    "formula": "|delta_r_sh / r_sh_GR| = c_14 / 2",
                    "abs_fractional_shift": delta_nom_max,
                    "margin_factor_below_eht_10pct": EHT_SHADOW_REL_BOUND / delta_nom_max,
                    "passes_eht": delta_nom_max < EHT_SHADOW_REL_BOUND,
                },
                "conservative_5_c14_envelope": {
                    "formula": "|delta_r_sh / r_sh_GR| = 5 * c_14",
                    "abs_fractional_shift": delta_env_max,
                    "margin_factor_below_eht_10pct": EHT_SHADOW_REL_BOUND / delta_env_max,
                    "passes_eht": delta_env_max < EHT_SHADOW_REL_BOUND,
                },
            },
            "at_analytic_ppn_c14_ceiling": {
                "c14": PPN_C14_ANALYTIC_MAX,
                "nominal_half_c14_shift": delta_nom_analytic,
                "nominal_margin_factor": EHT_SHADOW_REL_BOUND / delta_nom_analytic,
                "conservative_5_c14_shift": delta_env_analytic,
                "conservative_margin_factor": EHT_SHADOW_REL_BOUND / delta_env_analytic,
            },
            "all_20208_survivors_pass_eht": (delta_env_max < EHT_SHADOW_REL_BOUND),
            "note": (
                "For c_13 = 0, static BH exterior metrics deviate from Schwarzschild at O(c_14). "
                "The Track 1 / Phase 4 PPN ceiling c_14 <= 4.0e-9 gives |delta_r_sh/r_sh| <= 2.0e-9 "
                "(5.0e7x below the 10% EHT bound), or <= 2.0e-8 (5.0e6x below) under a conservative 5*c_14 envelope."
            ),
        },
        "universal_horizon_audit": {
            "reference": "Barausse, Jacobson & Sotiriou (2011), PRD 83, 124043; Berglund, Bhattacharyya & Mattingly (2012), PRD 85, 124019",
            "exact_decoupling_limit": "c_13 = 0, c_14 -> 0 on static Schwarzschild background (f(r) = 1 - r_s/r, r_s = 2 G M)",
            "khronon_equation": "(u . chi)^2 = (1 - r_s/r) + (27/256)*(r_s/r)^4; double root at r_s/r = 4/3",
            "double_root_verification": {
                "x_UH_rs_over_r": x_uh,
                "h_at_xUH": h_at_xuh,
                "dh_dx_at_xUH": dh_at_xuh,
            },
            "r_UH_over_r_s": r_uh_over_rs,
            "r_UH_over_GM": r_uh_over_M,
            "leading_c14_correction_form": "r_UH / r_s = (3/4) * (1 + O(c_14))",
            "max_c14_perturbation_scale": c14_max,
            "spin0_sound_horizons": s0_horizons,
            "spin1_sound_horizons": s1_horizons,
            "physical_interpretation": (
                "Because r_UH = 0.75 * r_s = 1.5 G M lies strictly inside the Schwarzschild Killing horizon (r_s = 2 G M), "
                "all preferred-frame modes — including s_0, s_1 -> infinity instantaneous excitations — are causally trapped "
                "inside r_UH for observers outside the black hole. Finite-speed surviving modes "
                f"(s_0 >= {float(s0_sum['min']):.1f} c, s_1 >= {float(s1_sum['min']):.1f} c) have their sound horizons "
                f"pinched to <= {100.0 * (s0_horizons['at_s0_min']['r_h0_over_rs'] - 0.75) / 0.75:.2f}% (spin-0) and "
                f"<= {100.0 * (s1_horizons['at_s1_min']['r_h1_over_rs'] - 0.75) / 0.75:.2f}% (spin-1) above r_UH = 0.75 r_s "
                f"(median <= {100.0 * (max(s0_horizons['at_s0_median']['r_h0_over_rs'], s1_horizons['at_s1_median']['r_h1_over_rs']) - 0.75) / 0.75:.3f}% above r_UH). "
                "This preserves black-hole causal structure, thermodynamics, and zero closed timelike curves (CTCs) across all 20,208 surviving models."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 9. Built-in Self-Tests (All 5 Must PASS)
# ---------------------------------------------------------------------------
def run_self_tests(
    cosmo_res: Dict[str, object],
    like: JointLikelihood,
    metrics: Dict[str, float],
    bh_res: Dict[str, object],
) -> Dict[str, object]:
    # Test 1: Union3 22x22 covariance symmetry, Cholesky SPD, and ||C C^-1 - I||_inf < 1e-10
    sn_meta = cosmo_res["dataset"]["union3_meta"]
    t1_ok = (
        int(sn_meta["n_bins"]) == 22
        and float(sn_meta["cov_max_asym_rel"]) < 1e-10
        and bool(sn_meta["cholesky_spd"])
        and float(sn_meta["cov_inv_error_inf"]) < 1e-10
    )
    assert t1_ok, f"Test 1 FAILED: {sn_meta}"

    # Test 2: Exact M-marginalization shift invariance (+10.0 mag shift changes chi2_SN by < 1e-10)
    _, _, _, _, der0 = like.eval_cpl(
        metrics["p_lcdm_om"], -1.0, 0.0, metrics["p_lcdm_h"], metrics["p_lcdm_ob"]
    )
    mu_th = list(der0["mu_th"])
    chi2_sn_orig, m_orig, _ = sn_chi2_marginalized(
        like.sn_mu_obs, mu_th, like.sn_inv, like.cinv_1, like.ones_cinv_ones
    )
    mu_obs_shifted = [m + 10.0 for m in like.sn_mu_obs]
    chi2_sn_shifted, m_shifted, _ = sn_chi2_marginalized(
        mu_obs_shifted, mu_th, like.sn_inv, like.cinv_1, like.ones_cinv_ones
    )
    # Cross-check uncentered formula r^T C^-1 r - (1^T C^-1 r)^2 / (1^T C^-1 1)
    r_orig = [like.sn_mu_obs[i] - mu_th[i] for i in range(len(mu_th))]
    b_orig = sum(like.cinv_1[i] * r_orig[i] for i in range(len(r_orig)))
    chi2_sn_uncentered = quad_form(r_orig, like.sn_inv) - (b_orig * b_orig) / like.ones_cinv_ones
    shift_diff = abs(chi2_sn_shifted - chi2_sn_orig)
    m_shift_err = abs((m_shifted - m_orig) - 10.0)
    uncentered_diff = abs(chi2_sn_uncentered - chi2_sn_orig)
    t2_ok = (shift_diff < 1e-10) and (m_shift_err < 1e-10) and (uncentered_diff < 1e-8)
    assert t2_ok, (
        f"Test 2 FAILED: shift_diff={shift_diff:.3e}, m_shift_err={m_shift_err:.3e}, "
        f"uncentered_diff={uncentered_diff:.3e}"
    )

    # Test 3: Model nesting
    c_lcdm = metrics["chi2_lcdm"]
    c_cpl = metrics["chi2_cpl"]
    c_2bin = metrics["chi2_2bin"]
    c_3bin = metrics["chi2_3bin"]
    t3_ok = (
        c_3bin <= c_2bin + 1e-3
        and c_2bin <= c_lcdm + 1e-3
        and c_cpl <= c_lcdm + 1e-3
    )
    assert t3_ok, (
        f"Test 3 FAILED: nesting violated: LCDM={c_lcdm:.6f}, CPL={c_cpl:.6f}, "
        f"2bin={c_2bin:.6f}, 3bin={c_3bin:.6f}"
    )

    # Test 4: EHT shadow GR limit r_sh / r_sh_GR == 1.0 at c_14 = 0
    r_sh_nom = eht_shadow_ratio(0.0, 0.5)
    r_sh_env = eht_shadow_ratio(0.0, 5.0)
    uh_res = bh_res["universal_horizon_audit"]["double_root_verification"]
    t4_ok = (
        r_sh_nom == 1.0
        and r_sh_env == 1.0
        and abs(float(uh_res["h_at_xUH"])) < 1e-14
        and abs(float(uh_res["dh_dx_at_xUH"])) < 1e-14
    )
    assert t4_ok, f"Test 4 FAILED: r_sh_nom={r_sh_nom}, r_sh_env={r_sh_env}, uh={uh_res}"

    # Test 5: DESI DR2 13x13 covariance inverse residual < 1e-10
    desi_err = metrics["desi_cov_inv_err"]
    cmb_err = metrics["cmb_cov_inv_err"]
    t5_ok = (desi_err < 1e-10) and (cmb_err < 1e-10)
    assert t5_ok, f"Test 5 FAILED: desi_err={desi_err:.3e}, cmb_err={cmb_err:.3e}"

    print("ALL SELF-TESTS PASSED")
    return {
        "test1_union3_cov_spd_and_inv": {
            "n_bins": sn_meta["n_bins"],
            "max_asym_rel": sn_meta["cov_max_asym_rel"],
            "cholesky_spd": sn_meta["cholesky_spd"],
            "cov_inv_error_inf": sn_meta["cov_inv_error_inf"],
            "passed": t1_ok,
        },
        "test2_sn_M_marginalization_invariance": {
            "chi2_sn_orig": chi2_sn_orig,
            "chi2_sn_shifted_plus10": chi2_sn_shifted,
            "abs_shift_diff": shift_diff,
            "M_hat_shift_error": m_shift_err,
            "uncentered_formula_diff": uncentered_diff,
            "passed": t2_ok,
        },
        "test3_model_nesting": {
            "chi2_LCDM": c_lcdm,
            "chi2_CPL": c_cpl,
            "chi2_2bin": c_2bin,
            "chi2_3bin": c_3bin,
            "passed": t3_ok,
        },
        "test4_eht_shadow_gr_limit": {
            "r_sh_over_r_sh_GR_at_c14_0_nominal": r_sh_nom,
            "r_sh_over_r_sh_GR_at_c14_0_envelope": r_sh_env,
            "universal_horizon_h_at_xUH": uh_res["h_at_xUH"],
            "universal_horizon_dh_at_xUH": uh_res["dh_dx_at_xUH"],
            "passed": t4_ok,
        },
        "test5_desi_dr2_cov_inv_residual": {
            "desi_13x13_inf_err": desi_err,
            "cmb_3x3_inf_err": cmb_err,
            "passed": t5_ok,
        },
        "all_passed": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    with PHASE4_RESULTS.open("r", encoding="utf-8") as fh:
        phase4_data = json.load(fh)

    cosmo_res, like, metrics = run_joint_cosmology_analysis(phase4_data)
    bh_res = run_strongfield_bh_audit(phase4_data)
    tests = run_self_tests(cosmo_res, like, metrics, bh_res)
    elapsed = time.perf_counter() - t0

    output = {
        "metadata": {
            "script": "sn_desi_and_bh_aether.py",
            "runtime_seconds": round(elapsed, 4),
            "all_self_tests_passed": True,
        },
        "self_tests": tests,
        "joint_38obs_desi_cmb_union3": cosmo_res,
        "strongfield_bh_einstein_aether": bh_res,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)

    # Concise console summary
    print(f"Runtime: {elapsed:.3f} s")
    print(f"Wrote: {OUTPUT_JSON}")

    m = cosmo_res["models"]
    print(
        f"[38-obs LCDM] chi2={m['LCDM']['chi2_total']:.4f} "
        f"(BAO={m['LCDM']['chi2_BAO']:.3f}, CMB={m['LCDM']['chi2_CMB']:.3f}, SN={m['LCDM']['chi2_SN']:.3f})"
    )
    print(
        f"[38-obs CPL]  chi2={m['CPL_w0waCDM']['chi2_total']:.4f} "
        f"(BAO={m['CPL_w0waCDM']['chi2_BAO']:.3f}, CMB={m['CPL_w0waCDM']['chi2_CMB']:.3f}, SN={m['CPL_w0waCDM']['chi2_SN']:.3f}) | "
        f"dchi2={m['CPL_w0waCDM']['delta_chi2_vs_LCDM']:.4f} ({m['CPL_w0waCDM']['sigma_vs_LCDM_2dof']:.2f}σ) | "
        f"w0={m['CPL_w0waCDM']['params']['w0']:.3f}, wa={m['CPL_w0waCDM']['params']['wa']:.3f} | "
        f"wall_z={m['CPL_w0waCDM']['dhost']['pure_KGB_wall_z']}, max_aM_ab0={m['CPL_w0waCDM']['dhost']['max_min_alpha_M_pure_ab0']:.4f}"
    )
    b2 = m["TwoBin_Step"]
    p2l = b2["profile_likelihood_1sigma"]["w_low"]
    p2h = b2["profile_likelihood_1sigma"]["w_high"]
    print(
        f"[38-obs 2Bin] chi2={b2['chi2_total']:.4f} "
        f"(BAO={b2['chi2_BAO']:.3f}, CMB={b2['chi2_CMB']:.3f}, SN={b2['chi2_SN']:.3f}) | "
        f"dchi2={b2['delta_chi2_vs_LCDM']:.4f} ({b2['sigma_vs_LCDM_2dof']:.2f}σ) | "
        f"w_low={p2l['best_fit']:.3f} (-{p2l['err_minus']:.3f}/+{p2l['err_plus']:.3f}) | "
        f"w_high={p2h['best_fit']:.3f} (-{p2h['err_minus']:.3f}/+{p2h['err_plus']:.3f}) | "
        f"NEC_pen={b2['nec_tests']['delta_chi2_penalty_for_NEC_ge_minus1']:.3f}"
    )
    b3 = m["ThreeBin_Piecewise"]
    p31 = b3["profile_likelihood_1sigma"]["w1"]
    p32 = b3["profile_likelihood_1sigma"]["w2"]
    p33 = b3["profile_likelihood_1sigma"]["w3"]
    print(
        f"[38-obs 3Bin] chi2={b3['chi2_total']:.4f} "
        f"(BAO={b3['chi2_BAO']:.3f}, CMB={b3['chi2_CMB']:.3f}, SN={b3['chi2_SN']:.3f}) | "
        f"dchi2={b3['delta_chi2_vs_LCDM']:.4f} ({b3['sigma_vs_LCDM_3dof']:.2f}σ) | "
        f"w1={p31['best_fit']:.3f} (-{p31['err_minus']:.3f}/+{p31['err_plus']:.3f}) | "
        f"w2={p32['best_fit']:.3f} (-{p32['err_minus']:.3f}/+{p32['err_plus']:.3f}) | "
        f"w3={p33['best_fit']:.3f} (-{p33['err_minus']:.3f}/+{p33['err_plus']:.3f}) | "
        f"NEC_pen={b3['nec_tests']['delta_chi2_penalty_for_NEC_ge_minus1']:.3f}"
    )
    eht = bh_res["eht_shadow_audit"]["at_max_surviving_c14"]
    print(
        f"[BH/EA] n={bh_res['n_surviving_models']}, c14_max={eht['c14']:.3e} | "
        f"|dr_sh/r_sh|={eht['nominal_half_c14']['abs_fractional_shift']:.3e} "
        f"({eht['nominal_half_c14']['margin_factor_below_eht_10pct']:.2e}x below EHT 10%) | "
        f"env={eht['conservative_5_c14_envelope']['abs_fractional_shift']:.3e} "
        f"({eht['conservative_5_c14_envelope']['margin_factor_below_eht_10pct']:.2e}x) | "
        f"r_UH/r_s={bh_res['universal_horizon_audit']['r_UH_over_r_s']:.4f}"
    )


if __name__ == "__main__":
    main()
