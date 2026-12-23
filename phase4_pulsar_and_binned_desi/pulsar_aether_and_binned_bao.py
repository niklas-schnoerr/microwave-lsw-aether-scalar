#!/usr/bin/env python3
"""
Phase 4: Strong-Field Binary-Pulsar Einstein-Aether Filter &
         Model-Independent Binned w(z) Reconstruction on Raw DESI DR2 + Planck CMB.

100% pure Python standard library implementation.
Writes structured JSON output to results.json in the same directory.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR.parent
RAW_DATA_DIR = WORKSPACE_DIR / "phase2_real_data" / "raw_data"
DESI_DR2_MEAN = RAW_DATA_DIR / "desi_dr2_mean.txt"
DESI_DR2_COV = RAW_DATA_DIR / "desi_dr2_cov.txt"
TRACK1_RESULTS = WORKSPACE_DIR / "track1_modified_gravity" / "results.json"
PHASE2_RESULTS = WORKSPACE_DIR / "phase2_real_data" / "results.json"
OUTPUT_JSON = BASE_DIR / "results.json"


# ---------------------------------------------------------------------------
# 1. Einstein-Aether Constants (Track 1 + Phase 4 Strong-Field Bounds)
# ---------------------------------------------------------------------------
EA_N_SAMPLES = 50_000
EA_SEED = 42

# PPN / BBN / GW170817 bounds (matching Track 1 exactly)
PPN_ALPHA1_MAX = 4e-5
PPN_ALPHA2_MAX = 2e-9
BBN_DEV_MAX = 0.1

# Strong-field / stability bounds (Phase 4)
# 1. PSR J0337+1715 triple-pulsar SEP (Voisin et al. 2020, A&A 638, A24)
SEP_BOUND = 2.6e-6
S_NS_NOMINAL = 0.16
S_NS_ENHANCED_3X = 0.48
S_WD_TYPICAL = 1e-4

# 2. PSR J1738+0333 orbital-decay dipolar radiation (Freire et al. 2012, MNRAS 423, 3328;
#    Yagi et al. 2014, PRD 89, 084067, Eq. 122-126)
J1738_PDOT_RATIO_TOL = 0.004
J1738_V_ORB_OVER_C = 1.07e-3
J1738_M_NS_MSUN = 1.46
J1738_M_WD_MSUN = 0.181
J1738_ETA = (J1738_M_NS_MSUN * J1738_M_WD_MSUN) / ((J1738_M_NS_MSUN + J1738_M_WD_MSUN) ** 2)

# 3. Oost-Mukohyama-Wang (2018, PRD 97, 124023) / Sarbach et al. (2019) c_2 cap
C2_OMW_MAX = 0.095


# ---------------------------------------------------------------------------
# 2. Cosmology & Planck 2018 Compressed CMB Constants (matching Phase 2C)
# ---------------------------------------------------------------------------
C_LIGHT_M_S = 299792458.0
C_LIGHT_KM_S = C_LIGHT_M_S / 1000.0
T_CMB_K = 2.7255
T_RATIO_M4 = (T_CMB_K / 2.7) ** -4
OMEGA_R = 1.0 / (2.5e4 * T_RATIO_M4)  # 4.153265e-5 (WM07/CHW19 calibration)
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

# Phase 2C reference benchmark
PHASE2C_DELTA_CHI2_CPL_REF = 8.151

# Parameter bounds
BOUNDS_LCDM = [(0.1, 0.6), (0.5, 0.9), (0.019, 0.025)]
BOUNDS_CPL = [(0.1, 0.6), (-2.0, 0.0), (-3.0, 1.5), (0.5, 0.9), (0.019, 0.025)]
BOUNDS_2BIN = [(0.1, 0.6), (-3.0, 1.0), (-3.0, 0.2), (0.45, 0.95), (0.019, 0.025)]
BOUNDS_2BIN_NEC = [(0.1, 0.6), (-1.0, 1.0), (-1.0, 0.2), (0.45, 0.95), (0.019, 0.025)]
BOUNDS_3BIN = [(0.1, 0.6), (-3.0, 1.0), (-3.0, 1.0), (-3.0, 0.2), (0.45, 0.95), (0.019, 0.025)]
BOUNDS_3BIN_NEC = [(0.1, 0.6), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 0.2), (0.45, 0.95), (0.019, 0.025)]

# Bin upper edges (last bin extends to +infinity)
EDGES_2BIN: Tuple[float, ...] = (0.5,)
EDGES_3BIN: Tuple[float, ...] = (0.5, 1.0)


# ---------------------------------------------------------------------------
# 3. Statistical & Linear Algebra Helpers
# ---------------------------------------------------------------------------
def percentile(sorted_vals: List[float], p: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return math.nan
    if n == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize(values: List[float]) -> Dict[str, object]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "median": None,
            "p95": None,
            "max": None,
            "mean": None,
        }
    s = sorted(values)
    return {
        "count": len(s),
        "min": s[0],
        "p05": percentile(s, 5.0),
        "median": percentile(s, 50.0),
        "p95": percentile(s, 95.0),
        "max": s[-1],
        "mean": statistics.fmean(s),
    }


def evenly_spaced_sample(items: List[dict], k: int = 200) -> List[dict]:
    n = len(items)
    if n <= k:
        return items
    step = (n - 1) / float(k - 1)
    return [items[int(round(i * step))] for i in range(k)]


def log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return 10.0 ** rng.uniform(math.log10(lo), math.log10(hi))


def is_symmetric(mat: List[List[float]], tol: float = 1e-10) -> bool:
    n = len(mat)
    if any(len(row) != n for row in mat):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            scale = max(1.0, abs(mat[i][j]), abs(mat[j][i]))
            if abs(mat[i][j] - mat[j][i]) > tol * scale:
                return False
    return True


def cholesky_decompose(mat: List[List[float]]) -> List[List[float]]:
    n = len(mat)
    if not is_symmetric(mat):
        raise ValueError("Matrix is not symmetric")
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
# 4. Part 1: Strong-Field Binary-Pulsar & Triple-Pulsar Einstein-Aether Filter
# ---------------------------------------------------------------------------
def einstein_aether_observables(c1: float, c14: float, c2: float) -> Dict[str, Optional[float]]:
    """Post-GW170817 (c_13 = c_1 + c_3 = 0) Einstein-Aether observables matching Track 1."""
    c3 = -c1
    c4 = c14 - c1
    alpha_1 = -4.0 * c14
    if c2 == 0.0 or (2.0 - c14) == 0.0:
        alpha_2: Optional[float] = None
    else:
        alpha_2 = (c14 * (c14 - c2 + 2.0 * c2 * c14)) / (c2 * (2.0 - c14))
    bbn_ratio = (1.0 - 0.5 * c14) / (1.0 + 1.5 * c2)
    bbn_dev = abs(bbn_ratio - 1.0)
    if c14 > 0.0 and (2.0 + 3.0 * c2) > 0.0:
        s0_sq: Optional[float] = (c2 * (2.0 - c14)) / (c14 * (2.0 + 3.0 * c2))
        s1_sq: Optional[float] = c1 / c14
    else:
        s0_sq = None
        s1_sq = None
    return {
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "c14": c14,
        "alpha_1": alpha_1,
        "alpha_2": alpha_2,
        "bbn_dev": bbn_dev,
        "s0_sq": s0_sq,
        "s1_sq": s1_sq,
    }


def ea_pulsar_observables(
    c1: float,
    c14: float,
    c2: float,
    alpha_1: float,
    alpha_2: float,
    s0_sq: Optional[float],
    s1_sq: Optional[float],
    s_ns: float = S_NS_NOMINAL,
    s_wd: float = S_WD_TYPICAL,
    v_orb: float = J1738_V_ORB_OVER_C,
) -> Dict[str, float]:
    """
    Strong-field Einstein-Aether pulsar observables in the post-GW170817 (c_13 = 0) limit:
      1. Weak-to-strong-field sensitivity (Foster 2007; Yagi et al. 2014; Gupta et al. 2021):
           sigma_A = -(alpha_1 - (2/3) * alpha_2) * (s_A / 4)
         so at c_14 = 0, sigma_NS = 0.0 identically.
      2. Orbital-period derivative ratio Pdot_b_AE / Pdot_b_GR for PSR J1738+0333
         (Yagi et al. 2014, PRD 89, 084067, Eq. 122-126, c_13 = 0):
           - Quadrupole: A_1 = 1, A_2 = 0 (since beta_1 = 0 at c_13 = 0),
                         A_3 = (3/2) * (c_14 / (2 - c_14))
                         Pdot_b_quad / Pdot_b_GR = (1 - c_14/2) * (A_1 + A_2 + A_3)
                         (also track scalar B_3 quadrupole sensitivity contribution separately)
           - Dipole (primary specification):
               Pdot_b_dip / Pdot_b_GR = (5/96) * (c/v_orb)^2 * (s_NS - s_WD)^2
                 * [ c_14^2 / (c_1 * s_1^3) + (3/2) * c_14^2 / (c_2 * s_0^3) * (2 - c_14)/(2 + 3*c_2) ]
           - Dipole (conservative Foster/Yagi scaling diagnostics for cross-check):
               (a) yagi_sigma_dipole: (5/96) * (c/v_orb)^2 * (sigma_NS - sigma_WD)^2 / c_14 * (1/s_1^3 + 3/(2*s_0^3))
               (b) enhanced_1_over_c_dipole: same as primary with c_14 instead of c_14^2 (1/c_14 stronger)
         In the exact GR limit (c_14 = 0, c_2 -> 0), Pdot_b_AE / Pdot_b_GR = 1.0 identically.
    """
    sigma_ns = -(alpha_1 - (2.0 / 3.0) * alpha_2) * (s_ns / 4.0)
    sigma_wd = -(alpha_1 - (2.0 / 3.0) * alpha_2) * (s_wd / 4.0)
    delta_sigma = abs(sigma_ns - sigma_wd)

    # Quadrupole coefficients (c_13 = 0)
    beta_1 = 0.0
    beta_2 = -c14 / (2.0 - c14) if (2.0 - c14) != 0.0 else 0.0
    a1 = 1.0
    a2 = 0.0
    a3 = 1.5 * (c14 / (2.0 - c14)) if (2.0 - c14) != 0.0 else 0.0
    quad_ratio = (1.0 - 0.5 * c14) * (a1 + a2 + a3)

    # Dipole and scalar-quadrupole sensitivity terms (vanish smoothly as c_14 -> 0)
    if c14 == 0.0 or s0_sq is None or s1_sq is None or s0_sq <= 0.0 or s1_sq <= 0.0 or c1 <= 0.0 or c2 <= 0.0:
        b3_quad_suppressed = 0.0
        dip_ratio = 0.0
        dip_yagi_sigma = 0.0
        dip_enhanced = 0.0
    else:
        s0 = math.sqrt(s0_sq)
        s1 = math.sqrt(s1_sq)
        s0_3 = s0_sq * s0
        s1_3 = s1_sq * s1
        s0_5 = s0_3 * s0_sq

        b3 = 0.25 * (1.0 + 2.0 * (2.0 - c14) / (1.0 + 1.5 * c2)) ** 2
        b3_quad_suppressed = b3 * abs(beta_2) / s0_5

        s_diff = s_ns - s_wd
        pref = (5.0 / 96.0) * ((1.0 / v_orb) ** 2) * (s_diff ** 2)
        scalar_factor = (2.0 - c14) / (2.0 + 3.0 * c2)
        bracket_primary = (c14 * c14) / (c1 * s1_3) + 1.5 * (c14 * c14) / (c2 * s0_3) * scalar_factor
        bracket_enhanced = c14 / (c1 * s1_3) + 1.5 * c14 / (c2 * s0_3) * scalar_factor

        dip_ratio = pref * bracket_primary
        dip_enhanced = pref * bracket_enhanced
        dip_yagi_sigma = (
            (5.0 / 96.0)
            * ((1.0 / v_orb) ** 2)
            * ((sigma_ns - sigma_wd) ** 2 / c14)
            * (1.0 / s1_3 + 1.5 / s0_3)
        )

    pdot_ratio = quad_ratio + b3_quad_suppressed + dip_ratio
    pdot_dev = abs(pdot_ratio - 1.0)
    pdot_dev_yagi_sigma = abs(quad_ratio + b3_quad_suppressed + dip_yagi_sigma - 1.0)
    pdot_dev_enhanced = abs(quad_ratio + b3_quad_suppressed + dip_enhanced - 1.0)

    return {
        "sigma_NS": sigma_ns,
        "sigma_WD": sigma_wd,
        "abs_delta_sigma": delta_sigma,
        "beta_1": beta_1,
        "beta_2": beta_2,
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "quad_ratio": quad_ratio,
        "b3_quad_suppressed": b3_quad_suppressed,
        "dip_ratio_primary": dip_ratio,
        "dip_ratio_yagi_sigma": dip_yagi_sigma,
        "dip_ratio_enhanced_c14": dip_enhanced,
        "Pdot_b_AE_over_GR": pdot_ratio,
        "Pdot_b_dev": pdot_dev,
        "Pdot_b_dev_yagi_sigma": pdot_dev_yagi_sigma,
        "Pdot_b_dev_enhanced_c14": pdot_dev_enhanced,
    }


def run_einstein_aether_pulsar_analysis() -> Dict[str, object]:
    rng = random.Random(EA_SEED)

    # Track 1 funnel counts
    n_total = EA_N_SAMPLES
    seq_a1 = 0
    seq_a2 = 0
    seq_bbn = 0
    seq_stab = 0

    # Phase 4 sequential counts (nominal s_NS = 0.16)
    seq_sep_nom = 0
    seq_dip_nom = 0
    seq_omw_nom = 0

    # Phase 4 sequential counts (3x enhanced s_NS = 0.48)
    seq_sep_3x = 0
    seq_dip_3x = 0
    seq_omw_3x = 0

    # Individual constraint pass counts across all 50,000 samples
    ind_sep_nom = 0
    ind_sep_3x = 0
    ind_dip_nom = 0
    ind_dip_3x = 0
    ind_dip_yagi_nom = 0
    ind_dip_enhanced_nom = 0
    ind_omw = 0

    # Pre-pulsar diagnostic extremes (over all 20,208 Track 1 survivors)
    pre_c14: List[float] = []
    pre_c2: List[float] = []
    pre_alpha1: List[float] = []
    pre_delta_sigma_nom: List[float] = []
    pre_delta_sigma_3x: List[float] = []
    pre_pdot_dev_nom: List[float] = []
    pre_pdot_dev_3x: List[float] = []
    pre_pdot_dev_yagi_nom: List[float] = []
    pre_pdot_dev_enh_nom: List[float] = []
    pre_dip_only_nom: List[float] = []

    # Final survivor stats
    surv_s0: List[float] = []
    surv_s1: List[float] = []
    surv_s0_3x: List[float] = []
    surv_s1_3x: List[float] = []
    surv_records: List[dict] = []

    for _ in range(n_total):
        # Exact sampling order matching track1_modified_gravity/dhost_aether_filter.py
        c1 = log_uniform(rng, 1e-6, 0.5)
        c14 = log_uniform(rng, 1e-12, 1e-4)
        c2 = log_uniform(rng, 1e-5, 0.2)

        obs = einstein_aether_observables(c1=c1, c14=c14, c2=c2)
        a1 = obs["alpha_1"]
        a2 = obs["alpha_2"]
        bbn_dev = obs["bbn_dev"]
        s0_sq = obs["s0_sq"]
        s1_sq = obs["s1_sq"]
        assert a1 is not None and a2 is not None and bbn_dev is not None

        p_nom = ea_pulsar_observables(
            c1=c1, c14=c14, c2=c2, alpha_1=a1, alpha_2=a2, s0_sq=s0_sq, s1_sq=s1_sq, s_ns=S_NS_NOMINAL
        )
        p_3x = ea_pulsar_observables(
            c1=c1, c14=c14, c2=c2, alpha_1=a1, alpha_2=a2, s0_sq=s0_sq, s1_sq=s1_sq, s_ns=S_NS_ENHANCED_3X
        )

        # Individual strong-field pass flags
        ok_sep_nom = p_nom["abs_delta_sigma"] < SEP_BOUND
        ok_sep_3x = p_3x["abs_delta_sigma"] < SEP_BOUND
        ok_dip_nom = p_nom["Pdot_b_dev"] < J1738_PDOT_RATIO_TOL
        ok_dip_3x = p_3x["Pdot_b_dev"] < J1738_PDOT_RATIO_TOL
        ok_dip_yagi_nom = p_nom["Pdot_b_dev_yagi_sigma"] < J1738_PDOT_RATIO_TOL
        ok_dip_enh_nom = p_nom["Pdot_b_dev_enhanced_c14"] < J1738_PDOT_RATIO_TOL
        ok_omw = c2 <= C2_OMW_MAX

        if ok_sep_nom:
            ind_sep_nom += 1
        if ok_sep_3x:
            ind_sep_3x += 1
        if ok_dip_nom:
            ind_dip_nom += 1
        if ok_dip_3x:
            ind_dip_3x += 1
        if ok_dip_yagi_nom:
            ind_dip_yagi_nom += 1
        if ok_dip_enh_nom:
            ind_dip_enhanced_nom += 1
        if ok_omw:
            ind_omw += 1

        # Track 1 sequential funnel
        pass_a1 = abs(a1) < PPN_ALPHA1_MAX
        pass_a2 = abs(a2) < PPN_ALPHA2_MAX
        pass_bbn = bbn_dev < BBN_DEV_MAX
        pass_stab = (
            c1 > 0.0
            and c14 > 0.0
            and c2 > 0.0
            and s0_sq is not None
            and s1_sq is not None
            and s0_sq >= 1.0
            and s1_sq >= 1.0
        )

        if pass_a1:
            seq_a1 += 1
            if pass_a2:
                seq_a2 += 1
                if pass_bbn:
                    seq_bbn += 1
                    if pass_stab:
                        seq_stab += 1
                        assert s0_sq is not None and s1_sq is not None
                        s0 = math.sqrt(s0_sq)
                        s1 = math.sqrt(s1_sq)

                        pre_c14.append(c14)
                        pre_c2.append(c2)
                        pre_alpha1.append(abs(a1))
                        pre_delta_sigma_nom.append(p_nom["abs_delta_sigma"])
                        pre_delta_sigma_3x.append(p_3x["abs_delta_sigma"])
                        pre_pdot_dev_nom.append(p_nom["Pdot_b_dev"])
                        pre_pdot_dev_3x.append(p_3x["Pdot_b_dev"])
                        pre_pdot_dev_yagi_nom.append(p_nom["Pdot_b_dev_yagi_sigma"])
                        pre_pdot_dev_enh_nom.append(p_nom["Pdot_b_dev_enhanced_c14"])
                        pre_dip_only_nom.append(p_nom["dip_ratio_primary"])

                        # Nominal strong-field funnel
                        if ok_sep_nom:
                            seq_sep_nom += 1
                            if ok_dip_nom:
                                seq_dip_nom += 1
                                if ok_omw:
                                    seq_omw_nom += 1
                                    surv_s0.append(s0)
                                    surv_s1.append(s1)
                                    surv_records.append(
                                        {
                                            "c1": c1,
                                            "c2": c2,
                                            "c14": c14,
                                            "alpha_1": a1,
                                            "alpha_2": a2,
                                            "bbn_dev": bbn_dev,
                                            "s0_over_c": s0,
                                            "s1_over_c": s1,
                                            "sigma_NS_nom": p_nom["sigma_NS"],
                                            "abs_delta_sigma_nom": p_nom["abs_delta_sigma"],
                                            "Pdot_b_dev_nom": p_nom["Pdot_b_dev"],
                                            "dip_ratio_nom": p_nom["dip_ratio_primary"],
                                            "Pdot_b_dev_yagi_sigma_nom": p_nom["Pdot_b_dev_yagi_sigma"],
                                            "Pdot_b_dev_enhanced_nom": p_nom["Pdot_b_dev_enhanced_c14"],
                                        }
                                    )

                        # Conservative 3x strong-field enhancement funnel
                        if ok_sep_3x:
                            seq_sep_3x += 1
                            if ok_dip_3x:
                                seq_dip_3x += 1
                                if ok_omw:
                                    seq_omw_3x += 1
                                    surv_s0_3x.append(s0)
                                    surv_s1_3x.append(s1)

    def entry(count: int) -> Dict[str, object]:
        return {
            "count": count,
            "fraction_of_total": count / n_total,
            "percent_of_total": 100.0 * count / n_total,
            "fraction_of_track1_survivors": (count / seq_stab) if seq_stab > 0 else 0.0,
        }

    return {
        "conventions": {
            "gw170817": "c_13 = c_1 + c_3 = 0 (tensor speed s_2 = c)",
            "sep_bound_PSR_J0337": f"|sigma_NS - sigma_WD| < {SEP_BOUND} (Voisin et al. 2020), s_WD = {S_WD_TYPICAL}",
            "sep_formula": "sigma_A = -(alpha_1 - (2/3)*alpha_2) * (s_A / 4) (Foster 2007; Yagi et al. 2014; Gupta et al. 2021)",
            "dipole_bound_PSR_J1738": (
                f"|Pdot_b_AE / Pdot_b_GR - 1| < {J1738_PDOT_RATIO_TOL} (Freire et al. 2012; Yagi et al. 2014 Eq. 122-126); "
                f"v_orb/c = {J1738_V_ORB_OVER_C}, M_NS = {J1738_M_NS_MSUN} M_sun, M_WD = {J1738_M_WD_MSUN} M_sun, eta = {J1738_ETA:.6f}"
            ),
            "quadrupole_formula": "beta_1 = 0, beta_2 = -c_14/(2-c_14), A_1 = 1, A_2 = 0, A_3 = (3/2)*c_14/(2-c_14); Pdot_b_quad/Pdot_b_GR = (1-c_14/2)*(A_1+A_2+A_3) + B_3*|beta_2|/s_0^5",
            "dipole_formula_primary": "(5/96)*(c/v_orb)^2*(s_NS-s_WD)^2 * [c_14^2/(c_1*s_1^3) + (3/2)*c_14^2/(c_2*s_0^3)*(2-c_14)/(2+3*c_2)]",
            "omw_c2_bound": f"c_2 <= {C2_OMW_MAX} (Oost-Mukohyama-Wang 2018; Sarbach et al. 2019)",
            "caveat_strong_field": (
                "Both the sensitivity scaling sigma_NS ~ -(alpha_1 - 2*alpha_2/3)*(s_NS/4) and the dipolar radiation "
                "cross-checks rely on the weak-to-strong-field expansion around the GR limit (c_14 -> 0). "
                "Fully non-perturbative numerical NS sensitivities for arbitrary c_1, c_2 in the small-c_14 regime "
                "confirm smooth vanishing as c_14 -> 0 (Gupta et al. 2021), though testing s_NS_eff = 3*s_NS = 0.48 "
                "and alternative dipole scalings directly bounds enhancement sensitivity."
            ),
        },
        "scan_config": {
            "n_samples": n_total,
            "seed": EA_SEED,
            "sampling": "log10-uniform",
            "c1_range": [1e-6, 0.5],
            "c14_range": [1e-12, 1e-4],
            "c2_range": [1e-5, 0.2],
            "s_NS_nominal": S_NS_NOMINAL,
            "s_NS_enhanced_3x": S_NS_ENHANCED_3X,
            "s_WD": S_WD_TYPICAL,
        },
        "individual_strong_field_counts_all_50k": {
            "PSR_J0337_SEP_nominal": {"count": ind_sep_nom, "fraction": ind_sep_nom / n_total, "percent": 100.0 * ind_sep_nom / n_total},
            "PSR_J0337_SEP_3x_enhanced": {"count": ind_sep_3x, "fraction": ind_sep_3x / n_total, "percent": 100.0 * ind_sep_3x / n_total},
            "PSR_J1738_dipole_primary_nominal": {"count": ind_dip_nom, "fraction": ind_dip_nom / n_total, "percent": 100.0 * ind_dip_nom / n_total},
            "PSR_J1738_dipole_primary_3x_enhanced": {"count": ind_dip_3x, "fraction": ind_dip_3x / n_total, "percent": 100.0 * ind_dip_3x / n_total},
            "PSR_J1738_dipole_yagi_sigma_nominal": {"count": ind_dip_yagi_nom, "fraction": ind_dip_yagi_nom / n_total, "percent": 100.0 * ind_dip_yagi_nom / n_total},
            "PSR_J1738_dipole_enhanced_c14_nominal": {"count": ind_dip_enhanced_nom, "fraction": ind_dip_enhanced_nom / n_total, "percent": 100.0 * ind_dip_enhanced_nom / n_total},
            "OMW_c2_le_0p095": {"count": ind_omw, "fraction": ind_omw / n_total, "percent": 100.0 * ind_omw / n_total},
        },
        "sequential_funnel_nominal": {
            "total": entry(n_total),
            "after_ppn_alpha_1": entry(seq_a1),
            "after_ppn_alpha_2": entry(seq_a2),
            "after_bbn": entry(seq_bbn),
            "after_stability_no_cherenkov_track1": entry(seq_stab),
            "after_PSR_J0337_SEP": entry(seq_sep_nom),
            "after_PSR_J1738_dipole": entry(seq_dip_nom),
            "after_OMW_c2_cap": entry(seq_omw_nom),
        },
        "sequential_funnel_3x_enhanced_SEP": {
            "total": entry(n_total),
            "after_stability_no_cherenkov_track1": entry(seq_stab),
            "after_PSR_J0337_SEP_3x": entry(seq_sep_3x),
            "after_PSR_J1738_dipole_3x": entry(seq_dip_3x),
            "after_OMW_c2_cap_3x": entry(seq_omw_3x),
        },
        "track1_survivor_margins": {
            "c14_range": [min(pre_c14), max(pre_c14)],
            "c2_range": [min(pre_c2), max(pre_c2)],
            "bbn_analytic_c2_ceiling": (1.0 / 0.9 - 1.0) / 1.5,
            "max_abs_alpha_1": max(pre_alpha1),
            "alpha_1_reduction_factor_vs_PPN_bound": PPN_ALPHA1_MAX / max(pre_alpha1),
            "max_abs_delta_sigma_nominal": max(pre_delta_sigma_nom),
            "SEP_margin_factor_nominal": SEP_BOUND / max(pre_delta_sigma_nom),
            "max_abs_delta_sigma_3x": max(pre_delta_sigma_3x),
            "SEP_margin_factor_3x": SEP_BOUND / max(pre_delta_sigma_3x),
            "max_Pdot_b_dev_primary_nominal": max(pre_pdot_dev_nom),
            "max_dip_ratio_primary_nominal": max(pre_dip_only_nom),
            "Pdot_b_margin_factor_primary_nominal": J1738_PDOT_RATIO_TOL / max(pre_pdot_dev_nom),
            "max_Pdot_b_dev_primary_3x": max(pre_pdot_dev_3x),
            "max_Pdot_b_dev_yagi_sigma_nominal": max(pre_pdot_dev_yagi_nom),
            "max_Pdot_b_dev_enhanced_c14_nominal": max(pre_pdot_dev_enh_nom),
            "Pdot_b_margin_factor_enhanced_c14_nominal": J1738_PDOT_RATIO_TOL / max(pre_pdot_dev_enh_nom),
            "note_why_all_pass": (
                "Track 1's PPN |alpha_2| < 2e-9 cut already forces c_14 < 4.00e-9 (and |alpha_1| < 1.60e-8), "
                "which lies 1,350x below the 3x-enhanced PSR J0337+1715 SEP ceiling and >1e9x below the "
                "primary PSR J1738+0333 dipolar+quadrupole tolerance (still 4.3x below even the aggressively "
                "enhanced 1/c_14 dipole diagnostic). Likewise, Track 1's BBN cut already enforces c_2 <= 0.07407, "
                "strictly tighter than the Oost-Mukohyama-Wang cap c_2 <= 0.095."
            ),
        },
        "allowed_speeds_summary_nominal": {
            "s0_over_c": summarize(surv_s0),
            "s1_over_c": summarize(surv_s1),
        },
        "allowed_speeds_summary_3x_enhanced": {
            "s0_over_c": summarize(surv_s0_3x),
            "s1_over_c": summarize(surv_s1_3x),
        },
        "representative_survivors": evenly_spaced_sample(surv_records, k=200),
    }


# ---------------------------------------------------------------------------
# 5. Part 2: Raw DESI DR2 + Planck 2018 CMB Likelihood & Binned w(z) Engine
# ---------------------------------------------------------------------------
def load_desi_dataset(mean_path: Path, cov_path: Path) -> Tuple[List[Dict[str, object]], List[List[float]], List[List[float]], float]:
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
        raise ValueError(f"Covariance shape mismatch: obs={n}, cov={len(cov)}")
    _ = cholesky_decompose(cov)
    cov_inv = invert_matrix_gauss_jordan(cov)
    inv_err = matrix_identity_error_inf(cov, cov_inv)
    for i, item in enumerate(obs):
        item["sigma"] = math.sqrt(cov[i][i])
    return obs, cov, cov_inv, inv_err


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


def simpson_integrate(func: Callable[[float], float], a: float, b: float, n: int) -> float:
    if a == b:
        return 0.0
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
    return 1048.0 * (1.0 + 0.00124 * (omega_b_h2 ** -0.738)) * (1.0 + g1 * (omega_m_h2 ** g2)) + HS96_TO_PLANCK_ZSTAR_OFFSET


def aubourg2015_rd_mpc(omega_m_h2: float, omega_b_h2: float, omega_nu_h2: float = OMEGA_NU_MIN) -> float:
    omega_cb_h2 = max(1e-6, omega_m_h2 - omega_nu_h2)
    return (
        55.154
        * math.exp(-72.3 * ((omega_nu_h2 + 0.0006) ** 2))
        / ((omega_cb_h2 ** 0.25351) * (omega_b_h2 ** 0.12807))
    )


# --- CPL Dark-Energy Density Factor ---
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


# --- Piecewise-Constant Binned w(z) Density Factor ---
def _build_binned_prefix_logs(w_bins: Sequence[float], edges: Sequence[float]) -> List[float]:
    """
    Precompute cumulative log(rho_DE(z_j) / rho_DE(0)) at bin boundaries z_j = edges[j].
    prefix[0] = 0.0 (at z = 0)
    prefix[j] = sum_{m=0}^{j-1} 3*(1 + w_m) * log((1 + z_m) / (1 + z_{m-1}))
    """
    prefix = [0.0]
    z_prev = 0.0
    acc = 0.0
    for j, z_edge in enumerate(edges):
        acc += 3.0 * (1.0 + w_bins[j]) * math.log((1.0 + z_edge) / (1.0 + z_prev))
        prefix.append(acc)
        z_prev = z_edge
    return prefix


def binned_rho_de_ratio(z: float, w_bins: Sequence[float], edges: Sequence[float], prefix: Optional[Sequence[float]] = None) -> float:
    """
    Exact continuous analytical density ratio rho_DE(z) / rho_DE(0) for piecewise-constant w(z):
      rho_DE(z) / rho_DE(0) = prod_j ((1 + min(z, z_j)) / (1 + z_{j-1}))^(3*(1 + w_j))
    """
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


def binned_a4_fde(a: float, w_bins: Sequence[float], edges: Sequence[float], prefix: Sequence[float]) -> float:
    """Compute a^4 * f_DE(a) safely for piecewise-constant w(z) with a = 1 / (1 + z)."""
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


# --- Unified Likelihood Evaluation (LCDM, CPL, Piecewise-Constant Binned w(z)) ---
def evaluate_chi2_cpl(
    obs: List[Dict[str, object]],
    bao_inv: List[List[float]],
    cmb_inv: List[List[float]],
    omega_m: float,
    w0: float,
    wa: float,
    h: float,
    omega_b_h2: float,
    n_bao_steps: int = 400,
    n_cmb_steps: int = 800,
) -> Tuple[float, float, float, Dict[str, float]]:
    h2 = h * h
    omega_m_h2 = omega_m * h2
    omega_r = OMEGA_R / h2
    omega_de = 1.0 - omega_m - omega_r
    omega_de_h2 = h2 - omega_m_h2 - OMEGA_R
    if omega_de <= 0.0 or omega_de_h2 <= 0.0:
        return 1e12, 1e12, 1e12, {}

    z_star = hu_sugiyama_z_star(omega_m_h2, omega_b_h2)
    u_min = 1.0 / math.sqrt(1.0 + z_star)
    r_b = RB_COEFF * omega_b_h2
    dh0_mpc = C_LIGHT_KM_S / (100.0 * h)
    r_d = aubourg2015_rd_mpc(omega_m_h2, omega_b_h2)
    alpha_rd = dh0_mpc / r_d

    # CMB comoving distance D_M(z_*) * H0 / c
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
        r_s_star = (C_LIGHT_KM_S / 100.0) * simpson_integrate(rs_integrand_u, 0.0, u_min, n_cmb_steps)
    except (ValueError, ZeroDivisionError, OverflowError):
        return 1e12, 1e12, 1e12, {}

    if not (math.isfinite(dm_star_dh0) and math.isfinite(r_s_star) and r_s_star > 0.0):
        return 1e12, 1e12, 1e12, {}

    dm_star_mpc = dm_star_dh0 * dh0_mpc
    R = math.sqrt(omega_m) * dm_star_dh0
    ell_A = math.pi * dm_star_mpc / r_s_star
    diff_cmb = [R - CMB_MEAN[0], ell_A - CMB_MEAN[1], omega_b_h2 - CMB_MEAN[2]]
    chi2_cmb = quad_form(diff_cmb, cmb_inv)

    # BAO predictions (cached per unique z)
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

    cache: Dict[float, Tuple[float, float]] = {}
    preds: List[float] = []
    try:
        for item in obs:
            z = float(item["z"])
            qty = str(item["quantity"])
            if z not in cache:
                dm_rd = alpha_rd * simpson_integrate(lambda zp: 1.0 / E_late(zp), 0.0, z, n_bao_steps)
                dh_rd = alpha_rd / E_late(z)
                cache[z] = (dm_rd, dh_rd)
            dm_rd, dh_rd = cache[z]
            if qty == "DM_over_rs":
                preds.append(dm_rd)
            elif qty == "DH_over_rs":
                preds.append(dh_rd)
            elif qty == "DV_over_rs":
                preds.append((z * dm_rd * dm_rd * dh_rd) ** (1.0 / 3.0))
            else:
                raise ValueError(f"Unknown quantity: {qty}")
    except (ValueError, ZeroDivisionError, OverflowError):
        return 1e12, 1e12, 1e12, {}

    if any(not math.isfinite(p) for p in preds):
        return 1e12, 1e12, 1e12, {}

    diff_bao = [preds[i] - float(obs[i]["value"]) for i in range(len(obs))]
    chi2_bao = quad_form(diff_bao, bao_inv)
    derived = {
        "z_star": z_star,
        "D_M_zstar_Mpc": dm_star_mpc,
        "r_s_zstar_Mpc": r_s_star,
        "r_d_Mpc": r_d,
        "alpha_rd": alpha_rd,
        "R": R,
        "ell_A": ell_A,
        "omega_b": omega_b_h2,
    }
    return chi2_bao + chi2_cmb, chi2_bao, chi2_cmb, derived


def evaluate_chi2_binned(
    obs: List[Dict[str, object]],
    bao_inv: List[List[float]],
    cmb_inv: List[List[float]],
    omega_m: float,
    w_bins: Sequence[float],
    edges: Sequence[float],
    h: float,
    omega_b_h2: float,
    n_bao_sub: int = 24,
    n_cmb_sub: int = 160,
    n_rs_steps: int = 400,
) -> Tuple[float, float, float, Dict[str, float]]:
    """
    Exact piecewise-smooth likelihood for binned constant w(z):
    Integrates strictly between bin edges to eliminate any derivative-kink error.
    """
    h2 = h * h
    omega_m_h2 = omega_m * h2
    omega_r = OMEGA_R / h2
    omega_de = 1.0 - omega_m - omega_r
    omega_de_h2 = h2 - omega_m_h2 - OMEGA_R
    if omega_de <= 0.0 or omega_de_h2 <= 0.0:
        return 1e12, 1e12, 1e12, {}

    prefix = _build_binned_prefix_logs(w_bins, edges)
    z_star = hu_sugiyama_z_star(omega_m_h2, omega_b_h2)
    u_min = 1.0 / math.sqrt(1.0 + z_star)
    r_b = RB_COEFF * omega_b_h2
    dh0_mpc = C_LIGHT_KM_S / (100.0 * h)
    r_d = aubourg2015_rd_mpc(omega_m_h2, omega_b_h2)
    alpha_rd = dh0_mpc / r_d

    # Piecewise CMB comoving distance integral over u = sqrt(a) in [u_min, 1]
    u_breaks = sorted([u_min] + [1.0 / math.sqrt(1.0 + ze) for ze in edges if 1.0 / math.sqrt(1.0 + ze) > u_min] + [1.0])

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
            # Higher resolution on the high-z segment [u_min, u_edge_max]
            steps = n_cmb_sub if i == 0 else max(32, n_cmb_sub // 4)
            dm_star_dh0 += simpson_integrate(dm_integrand_u, ua, ub, steps)
        r_s_star = (C_LIGHT_KM_S / 100.0) * simpson_integrate(rs_integrand_u, 0.0, u_min, n_rs_steps)
    except (ValueError, ZeroDivisionError, OverflowError):
        return 1e12, 1e12, 1e12, {}

    if not (math.isfinite(dm_star_dh0) and math.isfinite(r_s_star) and r_s_star > 0.0):
        return 1e12, 1e12, 1e12, {}

    dm_star_mpc = dm_star_dh0 * dh0_mpc
    R = math.sqrt(omega_m) * dm_star_dh0
    ell_A = math.pi * dm_star_mpc / r_s_star
    diff_cmb = [R - CMB_MEAN[0], ell_A - CMB_MEAN[1], omega_b_h2 - CMB_MEAN[2]]
    chi2_cmb = quad_form(diff_cmb, cmb_inv)

    # Piecewise BAO comoving distance integrals accumulated across unique sorted redshifts
    def E_late_binned(z: float) -> float:
        zp1 = 1.0 + z
        rho_r = binned_rho_de_ratio(z, w_bins, edges, prefix)
        if rho_r == float("inf"):
            return float("inf")
        val = omega_r * (zp1 ** 4) + omega_m * (zp1 ** 3) + omega_de * rho_r
        if val <= 0.0:
            return float("nan")
        return math.sqrt(val)

    unique_z = sorted({float(item["z"]) for item in obs})
    cache: Dict[float, Tuple[float, float]] = {}
    z_curr = 0.0
    cum_dm = 0.0
    try:
        for z_target in unique_z:
            # Break [z_curr, z_target] at any bin edges strictly inside
            z_pts = [z_curr] + [ze for ze in edges if z_curr < ze < z_target] + [z_target]
            for i in range(len(z_pts) - 1):
                za, zb = z_pts[i], z_pts[i + 1]
                # Make step count even and proportional to width
                cum_dm += simpson_integrate(lambda zp: 1.0 / E_late_binned(zp), za, zb, n_bao_sub)
            ez = E_late_binned(z_target)
            cache[z_target] = (alpha_rd * cum_dm, alpha_rd / ez)
            z_curr = z_target
    except (ValueError, ZeroDivisionError, OverflowError):
        return 1e12, 1e12, 1e12, {}

    preds: List[float] = []
    for item in obs:
        z = float(item["z"])
        qty = str(item["quantity"])
        dm_rd, dh_rd = cache[z]
        if qty == "DM_over_rs":
            preds.append(dm_rd)
        elif qty == "DH_over_rs":
            preds.append(dh_rd)
        elif qty == "DV_over_rs":
            preds.append((z * dm_rd * dm_rd * dh_rd) ** (1.0 / 3.0))
        else:
            raise ValueError(f"Unknown quantity: {qty}")

    if any(not math.isfinite(p) for p in preds):
        return 1e12, 1e12, 1e12, {}

    diff_bao = [preds[i] - float(obs[i]["value"]) for i in range(len(obs))]
    chi2_bao = quad_form(diff_bao, bao_inv)
    derived = {
        "z_star": z_star,
        "D_M_zstar_Mpc": dm_star_mpc,
        "r_s_zstar_Mpc": r_s_star,
        "r_d_Mpc": r_d,
        "alpha_rd": alpha_rd,
        "R": R,
        "ell_A": ell_A,
        "omega_b": omega_b_h2,
    }
    return chi2_bao + chi2_cmb, chi2_bao, chi2_cmb, derived


# ---------------------------------------------------------------------------
# 6. Pure-Python Bounded Nelder-Mead + Coordinate Polish + Profile Likelihood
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
    max_iter: int = 600,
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
    """
    Compute 1-sigma parameter uncertainties and correlation matrix from the
    inverse Hessian of (1/2) * chi2, i.e., Cov = 2 * H^{-1}.
    """
    n = len(x_opt)
    f0 = func(x_opt)
    h_eff = []
    for i in range(n):
        lo, hi = bounds[i]
        hi_room = hi - x_opt[i]
        lo_room = x_opt[i] - lo
        h_eff.append(min(steps[i], 0.45 * hi_room, 0.45 * lo_room))

    H = [[0.0] * n for _ in range(n)]
    for i in range(n):
        hi = h_eff[i]
        xp = x_opt[:]
        xm = x_opt[:]
        xp[i] += hi
        xm[i] -= hi
        H[i][i] = (func(xp) - 2.0 * f0 + func(xm)) / (hi * hi)

    for i in range(n):
        hi = h_eff[i]
        for j in range(i + 1, n):
            hj = h_eff[j]
            xpp = x_opt[:]
            xpm = x_opt[:]
            xmp = x_opt[:]
            xmm = x_opt[:]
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

    # Hessian of 0.5 * chi2 is 0.5 * H -> Cov = 2 * H^{-1}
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
    """Minimize func over all coordinates except param_idx fixed at fixed_val."""
    sub_bounds = [bounds[i] for i in range(len(bounds)) if i != param_idx]
    sub_x0 = [x_best[i] for i in range(len(x_best)) if i != param_idx]

    def sub_func(sub_x: List[float]) -> float:
        full = sub_x[:param_idx] + [fixed_val] + sub_x[param_idx:]
        return func(full)

    sub_opt, f_opt = nelder_mead(sub_func, sub_x0, sub_bounds, step_frac=0.04, max_iter=400, tol_f=1e-6, tol_x=1e-5)
    # One tight polish pass
    sub_opt2, f_opt2 = nelder_mead(sub_func, sub_opt, sub_bounds, step_frac=0.01, max_iter=250, tol_f=1e-7, tol_x=1e-5)
    if f_opt2 < f_opt:
        sub_opt, f_opt = sub_opt2, f_opt2
    full_opt = sub_opt[:param_idx] + [fixed_val] + sub_opt[param_idx:]
    return f_opt, full_opt


def profile_likelihood_1sigma_bracket(
    func: Callable[[List[float]], float],
    bounds: List[Tuple[float, float]],
    x_best: List[float],
    chi2_min: float,
    param_idx: int,
    initial_step: float,
    target_dchi2: float = 1.0,
) -> Dict[str, Optional[float]]:
    """Find exact Delta_chi2 = 1.0 left and right profile-likelihood uncertainties."""
    lo_b, hi_b = bounds[param_idx]
    x0 = x_best[param_idx]
    target = chi2_min + target_dchi2

    def solve_side(direction: float) -> Optional[float]:
        step = max(initial_step * 0.6, 0.05)
        a_val, a_chi2, a_x = x0, chi2_min, x_best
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
            a_val, a_chi2, a_x = cand, c_chi2, c_x
            step *= 1.6
        if not found:
            return None

        # Bisection on [a_val, b_val]
        lo, hi = (a_val, b_val) if direction > 0 else (b_val, a_val)
        cur_x = a_x
        for _ in range(14):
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


def run_binned_desi_analysis() -> Dict[str, object]:
    obs, cov, bao_inv, bao_inv_err = load_desi_dataset(DESI_DR2_MEAN, DESI_DR2_COV)
    _, cmb_inv, cmb_inv_err = build_cmb_prior_cov()
    n_obs_total = len(obs) + len(CMB_MEAN)

    # 1. Flat LCDM (3 params: Omega_m, h, omega_b)
    def f_lcdm(p: List[float]) -> float:
        return evaluate_chi2_cpl(obs, bao_inv, cmb_inv, p[0], -1.0, 0.0, p[1], p[2])[0]

    p_lcdm, chi2_lcdm = multi_start_optimize(
        f_lcdm,
        BOUNDS_LCDM,
        initial_guesses=[[0.300, 0.685, 0.02255], [0.315, 0.674, 0.02237]],
        n_random=3,
        seed=101,
    )
    _, chi2_bao_lcdm, chi2_cmb_lcdm, der_lcdm = evaluate_chi2_cpl(
        obs, bao_inv, cmb_inv, p_lcdm[0], -1.0, 0.0, p_lcdm[1], p_lcdm[2]
    )

    # 2. CPL w0waCDM (5 params: Omega_m, w0, wa, h, omega_b)
    def f_cpl(p: List[float]) -> float:
        return evaluate_chi2_cpl(obs, bao_inv, cmb_inv, p[0], p[1], p[2], p[3], p[4])[0]

    p_cpl, chi2_cpl = multi_start_optimize(
        f_cpl,
        BOUNDS_CPL,
        initial_guesses=[
            [0.3515, -0.434, -1.678, 0.637, 0.02238],
            [0.31, -0.8, -0.7, 0.675, 0.02237],
            [p_lcdm[0], -1.0, 0.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=4,
        seed=102,
    )
    _, chi2_bao_cpl, chi2_cmb_cpl, der_cpl = evaluate_chi2_cpl(
        obs, bao_inv, cmb_inv, p_cpl[0], p_cpl[1], p_cpl[2], p_cpl[3], p_cpl[4]
    )
    dchi2_cpl = chi2_lcdm - chi2_cpl
    p_cpl_val, sig_cpl = p_value_and_sigma_chi2(dchi2_cpl, dof=2)

    # 3. 2-Bin Step w(z): [0, 0.5), [0.5, inf) (5 params: Omega_m, w_low, w_high, h, omega_b)
    def f_2bin(p: List[float]) -> float:
        return evaluate_chi2_binned(obs, bao_inv, cmb_inv, p[0], (p[1], p[2]), EDGES_2BIN, p[3], p[4])[0]

    p_2bin, chi2_2bin = multi_start_optimize(
        f_2bin,
        BOUNDS_2BIN,
        initial_guesses=[
            [0.34, -0.55, -1.25, 0.645, 0.02238],
            [0.33, -0.70, -1.15, 0.655, 0.02238],
            [0.32, -0.85, -1.08, 0.665, 0.02238],
            [p_lcdm[0], -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=6,
        seed=103,
        max_iter=800,
    )
    _, chi2_bao_2bin, chi2_cmb_2bin, der_2bin = evaluate_chi2_binned(
        obs, bao_inv, cmb_inv, p_2bin[0], (p_2bin[1], p_2bin[2]), EDGES_2BIN, p_2bin[3], p_2bin[4]
    )
    # Check NEC-respecting 2-bin (w_low >= -1, w_high >= -1)
    p_2bin_nec, chi2_2bin_nec = multi_start_optimize(
        f_2bin,
        BOUNDS_2BIN_NEC,
        initial_guesses=[
            [p_2bin[0], max(-1.0, p_2bin[1]), -1.0, p_2bin[3], p_2bin[4]],
            [p_lcdm[0], -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=3,
        seed=104,
    )
    dchi2_2bin = chi2_lcdm - chi2_2bin
    p_2bin_val, sig_2bin = p_value_and_sigma_chi2(dchi2_2bin, dof=2)

    # 2-bin inverse Hessian & profile-likelihood 1-sigma brackets
    steps_2bin = [1e-3, 5e-3, 5e-3, 1e-3, 2e-5]
    _, sig_h_2bin, corr_2bin = finite_diff_hessian_cov(f_2bin, p_2bin, BOUNDS_2BIN, steps_2bin)
    prof_2bin_wlow = profile_likelihood_1sigma_bracket(f_2bin, BOUNDS_2BIN, p_2bin, chi2_2bin, 1, sig_h_2bin[1])
    prof_2bin_whigh = profile_likelihood_1sigma_bracket(f_2bin, BOUNDS_2BIN, p_2bin, chi2_2bin, 2, sig_h_2bin[2])
    chi2_2bin_whigh_m1, p_2bin_whigh_m1 = profile_chi2_fixed(f_2bin, BOUNDS_2BIN, p_2bin, 2, -1.0)
    dchi2_2bin_nec_whigh = chi2_2bin_whigh_m1 - chi2_2bin
    _, sig_2bin_nec_whigh = p_value_and_sigma_chi2(dchi2_2bin_nec_whigh, dof=1)

    # 4. 3-Bin Piecewise w(z): [0, 0.5), [0.5, 1.0), [1.0, inf) (6 params: Omega_m, w1, w2, w3, h, omega_b)
    def f_3bin(p: List[float]) -> float:
        return evaluate_chi2_binned(obs, bao_inv, cmb_inv, p[0], (p[1], p[2], p[3]), EDGES_3BIN, p[4], p[5])[0]

    p_3bin, chi2_3bin = multi_start_optimize(
        f_3bin,
        BOUNDS_3BIN,
        initial_guesses=[
            [p_2bin[0], p_2bin[1], p_2bin[2], p_2bin[2], p_2bin[3], p_2bin[4]],
            [0.35, -0.50, -1.15, -1.40, 0.640, 0.02238],
            [0.34, -0.60, -1.30, -1.05, 0.650, 0.02238],
            [0.32, -0.80, -1.05, -1.25, 0.665, 0.02238],
            [p_lcdm[0], -1.0, -1.0, -1.0, p_lcdm[1], p_lcdm[2]],
        ],
        n_random=8,
        seed=105,
        max_iter=900,
    )
    # Guarantee nesting check with exact warm-start from 2-bin best fit
    x_warm_3 = [p_2bin[0], p_2bin[1], p_2bin[2], p_2bin[2], p_2bin[3], p_2bin[4]]
    x_warm_opt, chi2_warm_opt = nelder_mead(f_3bin, x_warm_3, BOUNDS_3BIN, step_frac=0.03, max_iter=800, tol_f=1e-9, tol_x=1e-6)
    if chi2_warm_opt < chi2_3bin:
        p_3bin, chi2_3bin = x_warm_opt, chi2_warm_opt

    _, chi2_bao_3bin, chi2_cmb_3bin, der_3bin = evaluate_chi2_binned(
        obs, bao_inv, cmb_inv, p_3bin[0], (p_3bin[1], p_3bin[2], p_3bin[3]), EDGES_3BIN, p_3bin[4], p_3bin[5]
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
        n_random=4,
        seed=106,
        max_iter=700,
    )
    dchi2_3bin = chi2_lcdm - chi2_3bin
    p_3bin_val, sig_3bin = p_value_and_sigma_chi2(dchi2_3bin, dof=3)
    dchi2_3bin_vs_2bin = chi2_2bin - chi2_3bin
    p_3v2_val, sig_3v2 = p_value_and_sigma_chi2(dchi2_3bin_vs_2bin, dof=1)

    # 3-bin inverse Hessian & profile-likelihood 1-sigma brackets
    steps_3bin = [1e-3, 5e-3, 5e-3, 5e-3, 1e-3, 2e-5]
    hess_ok_3bin = True
    try:
        _, sig_h_3bin, corr_3bin = finite_diff_hessian_cov(f_3bin, p_3bin, BOUNDS_3BIN, steps_3bin)
    except (ValueError, ZeroDivisionError):
        hess_ok_3bin = False
        sig_h_3bin = [0.02, 0.25, 0.25, 0.35, 0.02, 1.5e-4]
        corr_3bin = []

    prof_3bin_w1 = profile_likelihood_1sigma_bracket(f_3bin, BOUNDS_3BIN, p_3bin, chi2_3bin, 1, sig_h_3bin[1])
    prof_3bin_w2 = profile_likelihood_1sigma_bracket(f_3bin, BOUNDS_3BIN, p_3bin, chi2_3bin, 2, sig_h_3bin[2])
    prof_3bin_w3 = profile_likelihood_1sigma_bracket(f_3bin, BOUNDS_3BIN, p_3bin, chi2_3bin, 3, sig_h_3bin[3])

    chi2_3bin_w2_m1, _ = profile_chi2_fixed(f_3bin, BOUNDS_3BIN, p_3bin, 2, -1.0)
    chi2_3bin_w3_m1, _ = profile_chi2_fixed(f_3bin, BOUNDS_3BIN, p_3bin, 3, -1.0)

    # Also compute AIC and BIC for fair model comparison (N = 16 data points)
    def aic_bic(chi2: float, k: int) -> Dict[str, float]:
        return {
            "AIC": chi2 + 2.0 * k,
            "BIC": chi2 + k * math.log(n_obs_total),
        }

    # Direct quadrature accuracy verification against 800-step high-res evaluation
    chi2_2bin_hires = evaluate_chi2_binned(
        obs, bao_inv, cmb_inv, p_2bin[0], (p_2bin[1], p_2bin[2]), EDGES_2BIN, p_2bin[3], p_2bin[4],
        n_bao_sub=80, n_cmb_sub=400, n_rs_steps=800
    )[0]
    chi2_3bin_hires = evaluate_chi2_binned(
        obs, bao_inv, cmb_inv, p_3bin[0], (p_3bin[1], p_3bin[2], p_3bin[3]), EDGES_3BIN, p_3bin[4], p_3bin[5],
        n_bao_sub=80, n_cmb_sub=400, n_rs_steps=800
    )[0]

    # Answer core physics question honestly from the computed numbers
    whigh_upper = prof_2bin_whigh["upper_1sigma"]
    whigh_below_m1_1sigma = (whigh_upper is not None) and (whigh_upper < -1.0)
    w2_upper = prof_3bin_w2["upper_1sigma"]
    w3_upper = prof_3bin_w3["upper_1sigma"]
    nec_penalty_2bin = chi2_2bin_nec - chi2_2bin
    nec_penalty_3bin = chi2_3bin_nec - chi2_3bin
    _, sig_nec_2bin = p_value_and_sigma_chi2(nec_penalty_2bin, dof=1)

    return {
        "dataset": {
            "bao_mean_file": str(DESI_DR2_MEAN.relative_to(WORKSPACE_DIR)),
            "bao_cov_file": str(DESI_DR2_COV.relative_to(WORKSPACE_DIR)),
            "n_obs_BAO": len(obs),
            "n_obs_CMB": len(CMB_MEAN),
            "n_obs_total": n_obs_total,
            "desi_cov_inv_error_inf": bao_inv_err,
            "cmb_cov_inv_error_inf": cmb_inv_err,
            "cmb_prior": "Chen, Huang & Wang (2019) Planck 2018 TT,TE,EE+lowE compressed (R, ell_A, omega_b)",
        },
        "quadrature_cross_check": {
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
                "derived": der_lcdm,
                "chi2_total": chi2_lcdm,
                "chi2_BAO": chi2_bao_lcdm,
                "chi2_CMB": chi2_cmb_lcdm,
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
                "derived": der_cpl,
                "chi2_total": chi2_cpl,
                "chi2_BAO": chi2_bao_cpl,
                "chi2_CMB": chi2_cmb_cpl,
                "delta_chi2_vs_LCDM": dchi2_cpl,
                "p_value_vs_LCDM_2dof": p_cpl_val,
                "sigma_vs_LCDM_2dof": sig_cpl,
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
                "derived": der_2bin,
                "chi2_total": chi2_2bin,
                "chi2_BAO": chi2_bao_2bin,
                "chi2_CMB": chi2_cmb_2bin,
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
                    "delta_chi2_penalty_for_NEC_ge_minus1": nec_penalty_2bin,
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
                "derived": der_3bin,
                "chi2_total": chi2_3bin,
                "chi2_BAO": chi2_bao_3bin,
                "chi2_CMB": chi2_cmb_3bin,
                "delta_chi2_vs_LCDM": dchi2_3bin,
                "p_value_vs_LCDM_3dof": p_3bin_val,
                "sigma_vs_LCDM_3dof": sig_3bin,
                "delta_chi2_vs_TwoBin": dchi2_3bin_vs_2bin,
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
                    "delta_chi2_penalty_for_NEC_ge_minus1": nec_penalty_3bin,
                },
            },
        },
        "core_question_verdict": {
            "question": "Does effective NEC violation (w(z) < -1 at z >= 0.5) survive in raw DESI DR2 + Planck CMB without assuming CPL's linear parameterization?",
            "two_bin_w_high_lt_minus1_at_1sigma": whigh_below_m1_1sigma,
            "three_bin_w2_lt_minus1_at_1sigma": (w2_upper is not None) and (w2_upper < -1.0),
            "three_bin_w3_lt_minus1_at_1sigma": (w3_upper is not None) and (w3_upper < -1.0),
            "delta_chi2_penalty_forbidding_w_lt_minus1_2bin": nec_penalty_2bin,
            "delta_chi2_penalty_forbidding_w_lt_minus1_3bin": nec_penalty_3bin,
            "delta_chi2_2bin_minus_CPL_note": (
                "Positive (chi2_CPL - chi2_2bin > 0) means the model-independent 2-bin step fits "
                "BETTER than CPL with the exact same dof=2; negative means CPL's smooth slope fits better."
            ),
            "chi2_CPL_minus_chi2_2bin": chi2_cpl - chi2_2bin,
        },
    }


# ---------------------------------------------------------------------------
# 7. Built-in Self-Tests (All 5 Must PASS)
# ---------------------------------------------------------------------------
def run_self_tests(ea_res: Dict[str, object], desi_res: Dict[str, object]) -> Dict[str, object]:
    # Test 1: Exact Track 1 pre-pulsar Einstein-Aether survivors == 20,208 / 50,000
    t1_count = int(ea_res["sequential_funnel_nominal"]["after_stability_no_cherenkov_track1"]["count"])
    t1_ok = (t1_count == 20_208)
    assert t1_ok, f"Test 1 FAILED: expected 20208 Track 1 EA survivors, got {t1_count}"

    # Test 2: Pulsar GR limit at c_14 = 0, c_2 -> 0
    obs_gr = einstein_aether_observables(c1=0.01, c14=0.0, c2=1e-12)
    p_gr = ea_pulsar_observables(
        c1=0.01, c14=0.0, c2=1e-12,
        alpha_1=obs_gr["alpha_1"] or 0.0,
        alpha_2=obs_gr["alpha_2"] or 0.0,
        s0_sq=obs_gr["s0_sq"],
        s1_sq=obs_gr["s1_sq"],
    )
    t2_ok = (p_gr["sigma_NS"] == 0.0) and (abs(p_gr["Pdot_b_AE_over_GR"] - 1.0) < 1e-12)
    assert t2_ok, f"Test 2 FAILED: sigma_NS={p_gr['sigma_NS']}, Pdot_ratio={p_gr['Pdot_b_AE_over_GR']}"

    # Test 3: Phase 2C DESI DR2 + CMB CPL reproduction |Delta_chi2_CPL - 8.151| < 0.05
    dchi2_cpl = float(desi_res["models"]["CPL_w0waCDM"]["delta_chi2_vs_LCDM"])
    cpl_err = abs(dchi2_cpl - PHASE2C_DELTA_CHI2_CPL_REF)
    t3_ok = cpl_err < 0.05
    assert t3_ok, f"Test 3 FAILED: Delta_chi2_CPL={dchi2_cpl:.6f}, ref={PHASE2C_DELTA_CHI2_CPL_REF}, err={cpl_err:.6f}"

    # Test 4: Model nesting
    chi2_lcdm = float(desi_res["models"]["LCDM"]["chi2_total"])
    chi2_cpl = float(desi_res["models"]["CPL_w0waCDM"]["chi2_total"])
    chi2_2bin = float(desi_res["models"]["TwoBin_Step"]["chi2_total"])
    chi2_3bin = float(desi_res["models"]["ThreeBin_Piecewise"]["chi2_total"])
    t4_ok = (
        chi2_3bin <= chi2_2bin + 1e-4
        and chi2_2bin <= chi2_lcdm + 1e-4
        and chi2_cpl <= chi2_lcdm + 1e-4
    )
    assert t4_ok, (
        f"Test 4 FAILED: nesting violated: chi2_LCDM={chi2_lcdm:.6f}, "
        f"chi2_CPL={chi2_cpl:.6f}, chi2_2bin={chi2_2bin:.6f}, chi2_3bin={chi2_3bin:.6f}"
    )

    # Test 5: Covariance inverse residual ||C C^-1 - I||_inf < 1e-10
    desi_inv_err = float(desi_res["dataset"]["desi_cov_inv_error_inf"])
    cmb_inv_err = float(desi_res["dataset"]["cmb_cov_inv_error_inf"])
    t5_ok = (desi_inv_err < 1e-10) and (cmb_inv_err < 1e-10)
    assert t5_ok, f"Test 5 FAILED: desi_inv_err={desi_inv_err}, cmb_inv_err={cmb_inv_err}"

    # Bonus consistency check: exact chi2_3 survival function at x = 0 and x = 1.0
    p3_0, _ = p_value_and_sigma_chi2(0.0, 3)
    p3_1, _ = p_value_and_sigma_chi2(1.0, 3)
    assert p3_0 == 1.0 and abs(p3_1 - 0.8012519569012008) < 1e-12

    print("ALL SELF-TESTS PASSED")
    return {
        "test1_track1_ea_reproduction": {"count": t1_count, "expected": 20_208, "passed": t1_ok},
        "test2_pulsar_gr_limit": {
            "sigma_NS": p_gr["sigma_NS"],
            "Pdot_b_AE_over_GR": p_gr["Pdot_b_AE_over_GR"],
            "passed": t2_ok,
        },
        "test3_phase2c_cpl_reproduction": {
            "delta_chi2_CPL": dchi2_cpl,
            "reference": PHASE2C_DELTA_CHI2_CPL_REF,
            "abs_err": cpl_err,
            "passed": t3_ok,
        },
        "test4_model_nesting": {
            "chi2_LCDM": chi2_lcdm,
            "chi2_CPL": chi2_cpl,
            "chi2_2bin": chi2_2bin,
            "chi2_3bin": chi2_3bin,
            "passed": t4_ok,
        },
        "test5_cov_inverse_residual": {
            "desi_13x13_inf_err": desi_inv_err,
            "cmb_3x3_inf_err": cmb_inv_err,
            "passed": t5_ok,
        },
        "all_passed": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    ea_res = run_einstein_aether_pulsar_analysis()
    desi_res = run_binned_desi_analysis()
    tests = run_self_tests(ea_res, desi_res)
    elapsed = time.perf_counter() - t0

    output = {
        "metadata": {
            "script": "pulsar_aether_and_binned_bao.py",
            "runtime_seconds": round(elapsed, 4),
            "all_self_tests_passed": True,
        },
        "self_tests": tests,
        "einstein_aether_pulsar_filter": ea_res,
        "desi_dr2_binned_w_reconstruction": desi_res,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)

    # Concise console summary
    print(f"Runtime: {elapsed:.3f} s")
    print(f"Wrote: {OUTPUT_JSON}")

    sf = ea_res["sequential_funnel_nominal"]
    sm = ea_res["track1_survivor_margins"]
    print(
        f"[EA] Track1={sf['after_stability_no_cherenkov_track1']['count']} | "
        f"SEP_nom={sf['after_PSR_J0337_SEP']['count']} | "
        f"Dip_nom={sf['after_PSR_J1738_dipole']['count']} | "
        f"OMW={sf['after_OMW_c2_cap']['count']} | "
        f"3x_final={ea_res['sequential_funnel_3x_enhanced_SEP']['after_OMW_c2_cap_3x']['count']}"
    )
    print(
        f"[EA] max |delta_sigma_3x|={sm['max_abs_delta_sigma_3x']:.3e} (limit {SEP_BOUND:.1e}), "
        f"max Pdot_dev_nom={sm['max_Pdot_b_dev_primary_nominal']:.3e}, "
        f"max Pdot_dev_enh={sm['max_Pdot_b_dev_enhanced_c14_nominal']:.3e} (limit {J1738_PDOT_RATIO_TOL:.1e}), "
        f"c2_max={sm['c2_range'][1]:.5f}"
    )

    m = desi_res["models"]
    print(
        f"[DESI DR2+CMB] LCDM chi2={m['LCDM']['chi2_total']:.4f} | "
        f"CPL chi2={m['CPL_w0waCDM']['chi2_total']:.4f} (dchi2={m['CPL_w0waCDM']['delta_chi2_vs_LCDM']:.4f}, {m['CPL_w0waCDM']['sigma_vs_LCDM_2dof']:.2f}σ)"
    )
    b2 = m["TwoBin_Step"]
    p2l = b2["profile_likelihood_1sigma"]["w_low"]
    p2h = b2["profile_likelihood_1sigma"]["w_high"]
    print(
        f"[2-Bin] chi2={b2['chi2_total']:.4f} (dchi2={b2['delta_chi2_vs_LCDM']:.4f}, {b2['sigma_vs_LCDM_2dof']:.2f}σ) | "
        f"w_low={p2l['best_fit']:.3f} (-{p2l['err_minus']}/+{p2l['err_plus']}) | "
        f"w_high={p2h['best_fit']:.3f} (-{p2h['err_minus']}/+{p2h['err_plus']}) | "
        f"NEC_pen={b2['nec_tests']['delta_chi2_penalty_for_NEC_ge_minus1']:.3f}"
    )
    b3 = m["ThreeBin_Piecewise"]
    p31 = b3["profile_likelihood_1sigma"]["w1"]
    p32 = b3["profile_likelihood_1sigma"]["w2"]
    p33 = b3["profile_likelihood_1sigma"]["w3"]
    print(
        f"[3-Bin] chi2={b3['chi2_total']:.4f} (dchi2={b3['delta_chi2_vs_LCDM']:.4f}, {b3['sigma_vs_LCDM_3dof']:.2f}σ) | "
        f"w1={p31['best_fit']:.3f} (-{p31['err_minus']}/+{p31['err_plus']}) | "
        f"w2={p32['best_fit']:.3f} (-{p32['err_minus']}/+{p32['err_plus']}) | "
        f"w3={p33['best_fit']:.3f} (-{p33['err_minus']}/+{p33['err_plus']}) | "
        f"NEC_pen={b3['nec_tests']['delta_chi2_penalty_for_NEC_ge_minus1']:.3f}"
    )


if __name__ == "__main__":
    main()
