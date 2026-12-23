#!/usr/bin/env python3
"""
Phase 4: Exact 3D Two-Cavity TM_010 Green's Function & 1-Loop QFT Photon-LIV Bound
100% Pure Python standard library only (no numpy/scipy/sympy/matplotlib).

Computes:
1. Exact Bessel functions J0(x), J1(x) (power series for |x| <= 12, Hankel
   asymptotic expansion for |x| > 12), verified against the first root x_01 and
   exact TM_010 form factor C_010 = 4 / x_01^2.
2. Exact dimensionless 3D two-cavity Green's function G_geom(k_s) for identical
   cylindrical TM_010 cavities (Betz et al., PRD 88, 075014, 2013 /
   Hoogeveen-Ziegenhagen convention) via deterministic 6D Halton QMC:
     - Coaxial (end-to-end along z) and side-by-side (parallel along x)
     - Aspect ratios L/R in [1.0, 2.0]
     - Wall-gap ratios d_gap/R in [0.2, 0.5, 1.0, 2.0, 4.0]
     - Scalar speeds s0/c in [1.0, 51.0, 3655.0, "inf"] (k_s = 0 for "inf")
     - Far-field 1/d scaling check at k_s = 0 (10 R vs 20 R)
   Then plugs the exact computed |G_geom| back into the Phase 2 cavity portal
   architectures (from phase2_cavity_portal/audit_results.json) plus an upgraded
   1000 W Heterodyne AC-pump Nb SRF architecture (B_RF = 0.15 T < 0.20 T).
3. Exact 1-loop Euclidean frequency integrals J0(s), J2(s) both analytically and
   by composite Simpson quadrature using omega_E = k * tan(theta), yielding the
   exact dimensionless anisotropy factor F(s) = 2k(J2(s) - k^2 J0(s)) = (s-1)/(s(s+1)),
   inverted against Michelson-Morley (1e-18) and GRB 090510 (6.55e-20) to get
   Lambda_UV,max(g, s0) across g in [1e-14, 6.6e-11] GeV^-1.
"""

from __future__ import annotations

import cmath
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
OUT_PATH = BASE_DIR / "results.json"
AUDIT_PATH = BASE_DIR.parent / "phase2_cavity_portal" / "audit_results.json"

# SI Fundamental Constants (matching phase2_cavity_portal/audit_microwave_lsw.py)
HBAR = 1.054571817e-34      # J s
C_SI = 299792458.0          # m/s
E_CHARGE = 1.602176634e-19  # C
K_B = 1.380649e-23          # J/K
EPS0 = 8.8541878128e-12     # F/m
MU0 = 1.0 / (EPS0 * C_SI * C_SI)
GEV_TO_J = 1.0e9 * E_CHARGE

# Natural Unit Conversions (Heaviside-Lorentz)
T_TO_GEV2 = math.sqrt((HBAR * C_SI) ** 3 / MU0) / (GEV_TO_J ** 2)

# Benchmark Constants
NB_SUPERHEATING_FIELD_T = 0.20
CAST_G_LIMIT_GEVINV = 6.6e-11
X_01 = 2.4048255576957728   # First zero of J0(x)
C_010_EXACT = 4.0 / (X_01 ** 2)

# LIV Observational Bounds
MM_BOUND = 1.0e-18          # Michelson-Morley |delta c_gamma / c|
GRB090510_BOUND = 6.55e-20  # GRB 090510 |delta c_gamma / c|


# ---------------------------------------------------------------------------
# 1. Pure-Python Bessel Functions J0(x), J1(x)
# ---------------------------------------------------------------------------

def _bessel_jn_series(n: int, x: float, max_terms: int = 80, tol: float = 1e-16) -> float:
    """Power series for integer order n >= 0, accurate for |x| <= 12."""
    if x == 0.0:
        return 1.0 if n == 0 else 0.0
    half_x = 0.5 * x
    # First term: (x/2)^n / n!
    term = (half_x ** n) / math.factorial(n)
    total = term
    neg_q2 = -(half_x * half_x)
    for m in range(1, max_terms):
        term *= neg_q2 / (m * (m + n))
        total += term
        if abs(term) <= tol * abs(total) and m > abs(x):
            break
    return total


def _bessel_jn_hankel(n: int, x: float, max_k: int = 12) -> float:
    """Hankel asymptotic expansion for integer order n >= 0 and |x| > 12."""
    sign = 1.0
    ax = x
    if x < 0.0:
        ax = -x
        if n % 2 == 1:
            sign = -1.0

    mu = 4.0 * n * n
    eight_x = 8.0 * ax
    inv_8x = 1.0 / eight_x
    inv_8x2 = inv_8x * inv_8x

    # P(n, ax) = sum_{k>=0} (-1)^k a_{2k} / (8x)^{2k}
    # Q(n, ax) = sum_{k>=0} (-1)^k a_{2k+1} / (8x)^{2k+1}
    p_sum = 1.0
    p_term = 1.0
    prev_abs = abs(p_term)
    for k in range(1, max_k):
        m1 = 4 * k - 3
        m2 = 4 * k - 1
        next_term = -p_term * ((mu - m1 * m1) * (mu - m2 * m2)) * inv_8x2 / ((2 * k - 1) * (2 * k))
        if abs(next_term) > prev_abs:
            break
        p_term = next_term
        p_sum += p_term
        prev_abs = abs(p_term)
        if prev_abs <= 1e-16 * abs(p_sum):
            break

    q_term = (mu - 1.0) * inv_8x
    q_sum = q_term
    prev_abs = abs(q_term)
    for k in range(1, max_k):
        m1 = 4 * k - 1
        m2 = 4 * k + 1
        next_term = -q_term * ((mu - m1 * m1) * (mu - m2 * m2)) * inv_8x2 / ((2 * k) * (2 * k + 1))
        if abs(next_term) > prev_abs:
            break
        q_term = next_term
        q_sum += q_term
        prev_abs = abs(q_term)
        if prev_abs <= 1e-16 * abs(q_sum):
            break

    chi = ax - (0.5 * n + 0.25) * math.pi
    return sign * math.sqrt(2.0 / (math.pi * ax)) * (p_sum * math.cos(chi) - q_sum * math.sin(chi))


def bessel_j0(x: float) -> float:
    if abs(x) <= 12.0:
        return _bessel_jn_series(0, x)
    return _bessel_jn_hankel(0, x)


def bessel_j1(x: float) -> float:
    if abs(x) <= 12.0:
        return _bessel_jn_series(1, x)
    return _bessel_jn_hankel(1, x)


def simpson_integral(func, a: float, b: float, n_even: int) -> float:
    """Composite Simpson's rule on [a, b] with n_even (even) subintervals."""
    if n_even % 2 != 0:
        raise ValueError("n_even must be even")
    h = (b - a) / n_even
    acc = func(a) + func(b)
    for i in range(1, n_even):
        weight = 4.0 if (i % 2 == 1) else 2.0
        acc += weight * func(a + i * h)
    return acc * (h / 3.0)


def verify_bessel_and_form_factor() -> Dict[str, Any]:
    """Verify J0(x_01), series-Hankel continuity at x=12, and C_010 radial integral."""
    j0_root = bessel_j0(X_01)
    j1_root = bessel_j1(X_01)

    # Series vs Hankel continuity at x = 12.0
    j0_s12 = _bessel_jn_series(0, 12.0)
    j0_h12 = _bessel_jn_hankel(0, 12.0)
    j1_s12 = _bessel_jn_series(1, 12.0)
    j1_h12 = _bessel_jn_hankel(1, 12.0)

    # Numerical radial integrals for TM_010 form factor (R = 1.0)
    R = 1.0
    num_int = simpson_integral(lambda r: r * bessel_j0(X_01 * r / R), 0.0, R, 400)
    den_int = simpson_integral(lambda r: r * (bessel_j0(X_01 * r / R) ** 2), 0.0, R, 400)
    c_010_num = (num_int ** 2) / (0.5 * R * R * den_int)
    c_010_err = abs(c_010_num - C_010_EXACT)

    # Exact denominator check: int_V |E_z|^2 d^3x = L * pi * R^2 * J1(x_01)^2
    L = 1.5
    vol_int_num = 2.0 * math.pi * L * den_int
    vol_int_exact = L * math.pi * (R ** 2) * (j1_root ** 2)
    vol_int_rel_err = abs(vol_int_num - vol_int_exact) / vol_int_exact

    return {
        "x_01": X_01,
        "J0_at_x01": j0_root,
        "J1_at_x01": j1_root,
        "series_vs_hankel_x12_J0_err": abs(j0_s12 - j0_h12),
        "series_vs_hankel_x12_J1_err": abs(j1_s12 - j1_h12),
        "C_010_exact": C_010_EXACT,
        "C_010_numerical": c_010_num,
        "C_010_abs_err": c_010_err,
        "volume_norm_exact_L1p5": vol_int_exact,
        "volume_norm_num_L1p5": vol_int_num,
        "volume_norm_rel_err": vol_int_rel_err,
    }


# ---------------------------------------------------------------------------
# 2. 6D Halton QMC & Exact 3D Two-Cavity Green's Function G_geom(k_s)
# ---------------------------------------------------------------------------

def van_der_corput(index: int, base: int) -> float:
    """Radical inverse in given prime base (1-based index)."""
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def generate_halton_6d_arrays(n_points: int, r_cav: float = 1.0) -> Tuple[
    List[float], List[float], List[float],
    List[float], List[float], List[float],
    List[float],
]:
    """
    Precompute 6D Halton unit-cylinder samples (bases 2,3,5,7,11,13) with
    r = R * sqrt(u_r) for uniform area density:
      returns (x1, y1, u3, x2, y2, u6, ez_prod)
    where ez_prod = J0(x_01 * r1 / R) * J0(x_01 * r2 / R).
    """
    x1_list = [0.0] * n_points
    y1_list = [0.0] * n_points
    u3_list = [0.0] * n_points
    x2_list = [0.0] * n_points
    y2_list = [0.0] * n_points
    u6_list = [0.0] * n_points
    ez_list = [0.0] * n_points

    two_pi = 2.0 * math.pi
    vdc = van_der_corput
    j0 = bessel_j0
    k0 = X_01 / r_cav
    cos = math.cos
    sin = math.sin
    sqrt = math.sqrt

    for idx in range(n_points):
        k = idx + 1
        u1 = vdc(k, 2)
        u2 = vdc(k, 3)
        u3 = vdc(k, 5)
        u4 = vdc(k, 7)
        u5 = vdc(k, 11)
        u6 = vdc(k, 13)

        r1 = r_cav * sqrt(u1)
        th1 = two_pi * u2
        r2 = r_cav * sqrt(u4)
        th2 = two_pi * u5

        x1_list[idx] = r1 * cos(th1)
        y1_list[idx] = r1 * sin(th1)
        u3_list[idx] = u3
        x2_list[idx] = r2 * cos(th2)
        y2_list[idx] = r2 * sin(th2)
        u6_list[idx] = u6
        ez_list[idx] = j0(k0 * r1) * j0(k0 * r2)

    return x1_list, y1_list, u3_list, x2_list, y2_list, u6_list, ez_list


def compute_g_geom_multi_ks(
    samples: Tuple[List[float], List[float], List[float], List[float], List[float], List[float], List[float]],
    orientation: str,
    L_over_R: float,
    d_gap_over_R: float,
    s0_list: List[Any],
    j1_x01_sq: float,
    n_use: Optional[int] = None,
    d_cc_override: Optional[float] = None,
) -> Dict[str, complex]:
    """
    Compute exact dimensionless G_geom(k_s) for multiple scalar speeds simultaneously
    for a single (orientation, L/R, d_gap/R) geometry with R = 1.0:
      G(k_s) = -(omega^2 / (4 pi c^2)) * [int_Ve int_Vd Ez(x) Ez(y) exp(i k_s |x-y|)/|x-y|]
                                         / [int_V |Ez|^2 d^3x]
    With R = 1, omega/c = x_01, Ve = Vd = pi * L, int_V |Ez|^2 = pi * L * J1(x_01)^2:
      G(k_s) = -(x_01^2 * L / (4 * J1(x_01)^2)) * mean_j[ Ez(r1_j)*Ez(r2_j)*exp(i k_s d_j)/d_j ]
    """
    x1_l, y1_l, u3_l, x2_l, y2_l, u6_l, ez_l = samples
    N = len(ez_l) if n_use is None else n_use
    L = L_over_R
    d_gap = d_gap_over_R

    if orientation == "coaxial":
        dx_shift = 0.0
        dz_shift = (L + d_gap) if d_cc_override is None else d_cc_override
    elif orientation == "side_by_side":
        dx_shift = (2.0 + d_gap) if d_cc_override is None else d_cc_override
        dz_shift = 0.0
    else:
        raise ValueError(f"Unknown orientation: {orientation}")

    ks_vals: List[float] = []
    ks_keys: List[str] = []
    for s0 in s0_list:
        if s0 == "inf":
            ks_vals.append(0.0)
            ks_keys.append("inf")
        else:
            ks_vals.append(X_01 / float(s0))
            ks_keys.append(str(s0))

    n_k = len(ks_vals)
    sum_re = [0.0] * n_k
    sum_im = [0.0] * n_k

    # Fast loop over points
    sqrt = math.sqrt
    cos = math.cos
    sin = math.sin

    # Specialize dx_shift == 0 vs dz_shift == 0 slightly for speed
    if orientation == "coaxial":
        for i in range(N):
            dx = x2_l[i] - x1_l[i]
            dy = y2_l[i] - y1_l[i]
            dz = (u6_l[i] - u3_l[i]) * L + dz_shift
            dist = sqrt(dx * dx + dy * dy + dz * dz)
            w = ez_l[i] / dist
            for m in range(n_k):
                ks = ks_vals[m]
                if ks == 0.0:
                    sum_re[m] += w
                else:
                    phase = ks * dist
                    sum_re[m] += w * cos(phase)
                    sum_im[m] += w * sin(phase)
    else:
        for i in range(N):
            dx = x2_l[i] + dx_shift - x1_l[i]
            dy = y2_l[i] - y1_l[i]
            dz = (u6_l[i] - u3_l[i]) * L
            dist = sqrt(dx * dx + dy * dy + dz * dz)
            w = ez_l[i] / dist
            for m in range(n_k):
                ks = ks_vals[m]
                if ks == 0.0:
                    sum_re[m] += w
                else:
                    phase = ks * dist
                    sum_re[m] += w * cos(phase)
                    sum_im[m] += w * sin(phase)

    prefactor = -(X_01 * X_01 * L) / (4.0 * j1_x01_sq * N)
    result: Dict[str, complex] = {}
    for m in range(n_k):
        result[ks_keys[m]] = complex(prefactor * sum_re[m], prefactor * sum_im[m])
    return result


# ---------------------------------------------------------------------------
# 3. Cavity LSW Sensitivity Re-evaluation Using Exact |G_geom|
# ---------------------------------------------------------------------------

def evaluate_architecture(
    name: str,
    architecture: str,
    f_GHz: float,
    B_T: float,
    is_nb_srf: bool,
    Q_emit: float,
    Q_det: float,
    P_emit_W: float,
    T_sys_K: float,
    G_geom_abs: float,
    G_label: str,
    L_over_R: float,
    d_gap_over_R: float,
    t_int_s: float = 1.0e6,
    snr_req: float = 5.0,
    s0_over_c: float = 3655.0,
) -> Dict[str, Any]:
    """Exact Betz et al. (2013) / CROWS two-cavity LSW power formula."""
    omega_rad_s = 2.0 * math.pi * f_GHz * 1.0e9
    E_gamma_J = HBAR * omega_rad_s
    E_gamma_GeV = E_gamma_J / GEV_TO_J
    B_GeV2 = B_T * T_TO_GEV2

    # Physical TM_010 radius R = x_01 * c / omega
    R_m = X_01 * C_SI / omega_rad_s
    L_m = L_over_R * R_m
    d_gap_m = d_gap_over_R * R_m
    d_cc_m = L_m + d_gap_m

    lambda_gamma_m = C_SI / (f_GHz * 1.0e9)
    lambda_s_m = s0_over_c * lambda_gamma_m
    k_s_d_cc = (2.0 * math.pi / lambda_s_m) * d_cc_m

    quench_safe = (B_T < NB_SUPERHEATING_FIELD_T) if is_nb_srf else True

    P_thermal_coh_W = K_B * T_sys_K / t_int_s
    P_sql_W = E_gamma_J / t_int_s
    P_noise_eff_W = max(P_thermal_coh_W, P_sql_W) * snr_req
    P_dicke_1Hz_W = K_B * T_sys_K * math.sqrt(1.0 / t_int_s) * snr_req
    P_1_per_day_W = E_gamma_J / 86400.0

    K_GeV = B_GeV2 / E_gamma_GeV
    prefactor = P_emit_W * Q_emit * Q_det * (G_geom_abs ** 2)

    g_min_coh = ((P_noise_eff_W / prefactor) ** 0.25) / K_GeV
    g_min_dicke = ((P_dicke_1Hz_W / prefactor) ** 0.25) / K_GeV
    g_min_1_per_day = ((P_1_per_day_W / prefactor) ** 0.25) / K_GeV

    P_det_at_CAST_W = prefactor * ((CAST_G_LIMIT_GEVINV * K_GeV) ** 4)
    photons_per_day_at_CAST = (P_det_at_CAST_W / E_gamma_J) * 86400.0

    return {
        "name": name,
        "architecture": architecture,
        "geometry_label": G_label,
        "f_GHz": f_GHz,
        "B_T": B_T,
        "is_nb_srf": is_nb_srf,
        "nb_quench_safe": quench_safe,
        "Q_emit": Q_emit,
        "Q_det": Q_det,
        "P_emit_W": P_emit_W,
        "T_sys_K": T_sys_K,
        "R_m": R_m,
        "L_m": L_m,
        "d_gap_m": d_gap_m,
        "d_cc_m": d_cc_m,
        "k_s_d_cc_at_3655c": k_s_d_cc,
        "G_geom_exact": G_geom_abs,
        "G_ratio_vs_0p05": G_geom_abs / 0.05,
        "g_improvement_vs_0p05": math.sqrt(G_geom_abs / 0.05),
        "t_int_s": t_int_s,
        "snr_req": snr_req,
        "P_noise_eff_W": P_noise_eff_W,
        "P_dicke_1Hz_W": P_dicke_1Hz_W,
        "g_min_coherent_GeVinv": g_min_coh,
        "g_min_dicke_1Hz_GeVinv": g_min_dicke,
        "g_min_1_photon_per_day_GeVinv": g_min_1_per_day,
        "P_det_at_CAST_W": P_det_at_CAST_W,
        "photons_per_day_at_CAST": photons_per_day_at_CAST,
        "below_CAST_coherent": g_min_coh <= CAST_G_LIMIT_GEVINV,
        "below_CAST_1_per_day": g_min_1_per_day <= CAST_G_LIMIT_GEVINV,
    }


# ---------------------------------------------------------------------------
# 4. Exact 1-Loop QFT Photon-LIV Radiative Stability Calculation
# ---------------------------------------------------------------------------

def j0_analytic(s: float, k: float = 1.0) -> float:
    return 1.0 / (2.0 * s * (1.0 + s) * (k ** 3))


def j2_analytic(s: float, k: float = 1.0) -> float:
    return 1.0 / (2.0 * (1.0 + s) * k)


def anisotropy_F_analytic(s: float) -> float:
    """Exact dimensionless anisotropy factor F(s) = 2k(J2(s) - k^2 J0(s)) = (s - 1)/(s(s + 1))."""
    return (s - 1.0) / (s * (s + 1.0))


def _integrate_loop_simpson(s: float, k: float = 1.0) -> Tuple[float, float]:
    """
    Composite Simpson quadrature over omega_E = k * tan(theta), theta in [0, pi/2].
    With symmetry int_{-inf}^{inf} = 2 int_0^{inf}, d(omega_E) = k sec^2(theta) d(theta):
      J0(s) = (1 / (pi * k^3)) * int_0^{pi/2} cos^2(theta) / (sin^2(theta) + s^2 cos^2(theta)) d(theta)
      J2(s) = (1 / (pi * k))   * int_0^{pi/2} sin^2(theta) / (sin^2(theta) + s^2 cos^2(theta)) d(theta)
    Both integrands are C^inf bounded on [0, pi/2]. For large s, the transition layer near
    theta = pi/2 has width ~ 1/s, so we partition [0, pi/2] into logarithmically graded
    sub-intervals around theta = pi/2 to achieve machine-level accuracy with few evaluations.
    """
    s2 = s * s
    half_pi = 0.5 * math.pi

    def f0(th: float) -> float:
        st = math.sin(th)
        ct = math.cos(th)
        return (ct * ct) / (st * st + s2 * ct * ct)

    def f2(th: float) -> float:
        st = math.sin(th)
        ct = math.cos(th)
        return (st * st) / (st * st + s2 * ct * ct)

    # Breakpoints measured backward from pi/2 using arctan(alpha / s)
    if s <= 5.0:
        edges = [0.0, half_pi]
        n_per = 200
    else:
        # Resolve both the bulk and the O(1/s) boundary layer cleanly
        alphas = [100.0, 20.0, 5.0, 1.5, 0.5, 0.0]
        raw = [half_pi - math.atan(a / s) for a in alphas]
        edges = [0.0] + [e for e in raw if 0.0 < e < half_pi] + [half_pi]
        n_per = 200

    i0 = 0.0
    i2 = 0.0
    for idx in range(len(edges) - 1):
        a, b = edges[idx], edges[idx + 1]
        i0 += simpson_integral(f0, a, b, n_per)
        i2 += simpson_integral(f2, a, b, n_per)

    return i0 / (math.pi * (k ** 3)), i2 / (math.pi * k)


def compute_1loop_liv_analysis() -> Dict[str, Any]:
    """Compute exact 1-loop photon-LIV integrals, anisotropy F(s), and Lambda_UV,max grid."""
    test_s_values = [1.0, 1.5, 51.0, 3655.0]
    quad_checks: List[Dict[str, Any]] = []
    max_F_err = 0.0

    for s in test_s_values:
        j0_num, j2_num = _integrate_loop_simpson(s, k=1.0)
        j0_ex = j0_analytic(s, k=1.0)
        j2_ex = j2_analytic(s, k=1.0)
        F_num = 2.0 * (j2_num - j0_num)
        F_ex = anisotropy_F_analytic(s)
        abs_err = abs(F_num - F_ex)
        max_F_err = max(max_F_err, abs_err)
        quad_checks.append({
            "s0_over_c": s,
            "J0_analytic": j0_ex,
            "J0_simpson": j0_num,
            "J0_rel_err": abs(j0_num - j0_ex) / j0_ex,
            "J2_analytic": j2_ex,
            "J2_simpson": j2_num,
            "J2_rel_err": abs(j2_num - j2_ex) / j2_ex,
            "F_analytic": F_ex,
            "F_simpson": F_num,
            "F_abs_err": abs_err,
        })

    # Full parameter sweep for Lambda_UV,max(g, s0)
    g_grid = [1.0e-14, 1.0e-13, 1.0e-12, 1.0e-11, 6.6e-11]
    s_grid = [1.0, 1.5, 2.41421356, 51.0, 3655.0, 244940.0]

    # Peak value of F(s) at s = 1 + sqrt(2)
    s_peak = 1.0 + math.sqrt(2.0)
    F_peak = anisotropy_F_analytic(s_peak)

    rows: List[Dict[str, Any]] = []
    for s in s_grid:
        F_val = anisotropy_F_analytic(s)
        for g in g_grid:
            if abs(F_val) == 0.0:
                lam_mm = None
                lam_grb = None
                unconstrained = True
            else:
                pref = (4.0 * math.pi) / g
                lam_mm = pref * math.sqrt(MM_BOUND / abs(F_val))
                lam_grb = pref * math.sqrt(GRB090510_BOUND / abs(F_val))
                unconstrained = False
            rows.append({
                "s0_over_c": s,
                "g_phi_gg_GeVinv": g,
                "F_s": F_val,
                "unconstrained": unconstrained,
                "Lambda_UV_max_MM_GeV": lam_mm,
                "Lambda_UV_max_GRB090510_GeV": lam_grb,
            })

    return {
        "formula_note": (
            "Leading quadratic-cutoff 1-loop self-energy anisotropy scaling: "
            "|delta c_gamma / c|_1loop ~ (g^2 * Lambda_UV^2 / (16 * pi^2)) * |F(s0/c)|, "
            "with exact dimensionless anisotropy factor F(s) = 2k(J2(s) - k^2 J0(s)) = (s - 1) / (s * (s + 1)), "
            "up to an O(1) gauge/tensor-projection prefactor. F(1) = 0 identically; "
            "F peaks at s = 1 + sqrt(2) ~ 2.414 with F_max = 3 - 2*sqrt(2) ~ 0.17157; "
            "for s >> 1, F(s) ~ 1/s."
        ),
        "bounds": {
            "michelson_morley": MM_BOUND,
            "grb_090510": GRB090510_BOUND,
        },
        "peak_anisotropy": {
            "s_peak": s_peak,
            "F_peak": F_peak,
        },
        "quadrature_verification": quad_checks,
        "max_F_abs_err": max_F_err,
        "g_grid_GeVinv": g_grid,
        "s0_over_c_grid": s_grid,
        "lambda_uv_max_table": rows,
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()

    # Load Phase 2 audit_results.json for transparent comparison
    phase2_audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    phase2_by_arch = {a["name"]: a for a in phase2_audit["architectures"]}

    # 1. Verify Bessel functions & TM_010 form factor
    bessel_info = verify_bessel_and_form_factor()
    j1_x01_sq = bessel_info["J1_at_x01"] ** 2

    # 2. Precompute 6D Halton sequence (N = 32768 so N/2 = 16384 is exact integer)
    N_QMC = 32768
    samples = generate_halton_6d_arrays(N_QMC, r_cav=1.0)

    # 2a. Halton QMC convergence check: coaxial L/R = 1.0, d_gap/R = 0.5, k_s = 0
    g_half = compute_g_geom_multi_ks(samples, "coaxial", 1.0, 0.5, ["inf"], j1_x01_sq, n_use=N_QMC // 2)["inf"]
    g_full = compute_g_geom_multi_ks(samples, "coaxial", 1.0, 0.5, ["inf"], j1_x01_sq, n_use=N_QMC)["inf"]
    qmc_rel_diff = abs(abs(g_full) - abs(g_half)) / abs(g_full)

    # Also check side-by-side convergence for completeness
    gs_half = compute_g_geom_multi_ks(samples, "side_by_side", 1.0, 0.5, ["inf"], j1_x01_sq, n_use=N_QMC // 2)["inf"]
    gs_full = compute_g_geom_multi_ks(samples, "side_by_side", 1.0, 0.5, ["inf"], j1_x01_sq, n_use=N_QMC)["inf"]
    qmc_rel_diff_sbs = abs(abs(gs_full) - abs(gs_half)) / abs(gs_full)

    # 2b. Full sweep over orientations, L/R, d_gap/R, s0/c
    orientations = ["coaxial", "side_by_side"]
    aspect_ratios = [1.0, 2.0]
    gap_ratios = [0.2, 0.5, 1.0, 2.0, 4.0]
    s0_list: List[Any] = [1.0, 51.0, 3655.0, "inf"]

    g_geom_table: List[Dict[str, Any]] = []
    g_lookup: Dict[Tuple[str, float, float, str], float] = {}

    for orient in orientations:
        for L_R in aspect_ratios:
            for d_R in gap_ratios:
                res_map = compute_g_geom_multi_ks(samples, orient, L_R, d_R, s0_list, j1_x01_sq)
                d_cc_R = (L_R + d_R) if orient == "coaxial" else (2.0 + d_R)
                row_vals: Dict[str, Any] = {}
                for k_str, val in res_map.items():
                    row_vals[k_str] = {
                        "re": val.real,
                        "im": val.imag,
                        "abs": abs(val),
                    }
                    g_lookup[(orient, L_R, d_R, k_str)] = abs(val)
                g_geom_table.append({
                    "orientation": orient,
                    "L_over_R": L_R,
                    "d_gap_over_R": d_R,
                    "d_cc_over_R": d_cc_R,
                    "values_by_s0_over_c": row_vals,
                })

    # 2c. Far-field 1/d scaling check at k_s = 0 (coaxial & side-by-side, L/R = 1.0)
    g_ff_10_coax = abs(compute_g_geom_multi_ks(samples, "coaxial", 1.0, 0.0, ["inf"], j1_x01_sq, d_cc_override=10.0)["inf"])
    g_ff_20_coax = abs(compute_g_geom_multi_ks(samples, "coaxial", 1.0, 0.0, ["inf"], j1_x01_sq, d_cc_override=20.0)["inf"])
    ff_ratio_coax = g_ff_10_coax / g_ff_20_coax

    g_ff_10_sbs = abs(compute_g_geom_multi_ks(samples, "side_by_side", 1.0, 0.0, ["inf"], j1_x01_sq, d_cc_override=10.0)["inf"])
    g_ff_20_sbs = abs(compute_g_geom_multi_ks(samples, "side_by_side", 1.0, 0.0, ["inf"], j1_x01_sq, d_cc_override=20.0)["inf"])
    ff_ratio_sbs = g_ff_10_sbs / g_ff_20_sbs

    # 3. Re-evaluate cavity architectures using exact |G_geom| at s0 = 3655c
    g_best = g_lookup[("coaxial", 2.0, 0.2, "3655.0")]
    g_std = g_lookup[("coaxial", 1.0, 0.5, "3655.0")]
    g_sbs_close = g_lookup[("side_by_side", 1.0, 0.2, "3655.0")]

    arch_specs = [
        ("CROWS Benchmark (Betz et al. 2013, CERN)", "normal_conducting_copper_TM010_DC_magnet", 1.74, 3.0, False, 1.0e4, 1.0e4, 50.0, 300.0),
        ("Upgraded Copper TM010 (10 GHz, 14 T DC, 4 K)", "normal_conducting_copper_TM010_DC_magnet", 10.0, 14.0, False, 3.0e4, 3.0e4, 1.0e4, 4.0),
        ("HTS (REBCO) TM010 (10 GHz, 14 T DC, 4 K)", "hts_rebco_TM010_DC_magnet", 10.0, 14.0, False, 5.0e5, 5.0e5, 1.0e4, 4.0),
        ("Heterodyne AC-Pump Nb SRF (1.3 GHz, 0.15 T RF, 1.8 K)", "nb_srf_heterodyne_no_dc_magnet", 1.3, 0.15, True, 1.0e10, 1.0e10, 10.0, 1.8),
        ("Upgraded Heterodyne AC-Pump Nb SRF (1.3 GHz, 0.15 T RF, 1000 W, 1.8 K)", "nb_srf_heterodyne_no_dc_magnet", 1.3, 0.15, True, 1.0e10, 1.0e10, 1000.0, 1.8),
    ]

    geo_configs = [
        ("coaxial_close_L2_gap0p2", g_best, 2.0, 0.2),
        ("coaxial_std_L1_gap0p5", g_std, 1.0, 0.5),
    ]

    re_evaluated_architectures: List[Dict[str, Any]] = []
    for geo_label, g_abs, L_R, d_R in geo_configs:
        for spec in arch_specs:
            row = evaluate_architecture(*spec, G_geom_abs=g_abs, G_label=geo_label, L_over_R=L_R, d_gap_over_R=d_R)
            # Attach old G=0.05 placeholder baseline when present in audit_results.json
            old = phase2_by_arch.get(spec[0])
            if old is not None:
                row["phase2_placeholder_G0p05_g_min_coh_GeVinv"] = old["g_min_coherent_GeVinv"]
                row["phase2_placeholder_G0p05_g_min_1_per_day_GeVinv"] = old["g_min_1_photon_per_day_GeVinv"]
                row["phase2_placeholder_G0p05_photons_per_day_at_CAST"] = old["photons_per_day_at_CAST"]
            re_evaluated_architectures.append(row)

    # 4. Exact 1-loop QFT photon-LIV bound
    liv_results = compute_1loop_liv_analysis()

    # 5. Built-in Self-Tests
    nb_rows = [r for r in re_evaluated_architectures if r["is_nb_srf"]]
    self_tests = {
        "bessel_accuracy_and_C010": {
            "passed": (abs(bessel_info["J0_at_x01"]) < 1.0e-10) and (bessel_info["C_010_abs_err"] < 1.0e-6),
            "abs_J0_x01": abs(bessel_info["J0_at_x01"]),
            "C_010_abs_err": bessel_info["C_010_abs_err"],
            "volume_norm_rel_err": bessel_info["volume_norm_rel_err"],
            "series_vs_hankel_x12_J0_err": bessel_info["series_vs_hankel_x12_J0_err"],
            "series_vs_hankel_x12_J1_err": bessel_info["series_vs_hankel_x12_J1_err"],
        },
        "halton_qmc_convergence_under_2pct": {
            "passed": qmc_rel_diff < 0.02,
            "benchmark": "coaxial L/R=1.0, d_gap/R=0.5, k_s=0",
            "N_half": N_QMC // 2,
            "N_full": N_QMC,
            "abs_G_half": abs(g_half),
            "abs_G_full": abs(g_full),
            "rel_diff_coaxial": qmc_rel_diff,
            "rel_diff_side_by_side": qmc_rel_diff_sbs,
        },
        "far_field_1_over_d_scaling": {
            "passed": (1.90 <= ff_ratio_coax <= 2.10) and (1.90 <= ff_ratio_sbs <= 2.10),
            "coaxial_abs_G_10R": g_ff_10_coax,
            "coaxial_abs_G_20R": g_ff_20_coax,
            "coaxial_ratio_10R_over_20R": ff_ratio_coax,
            "analytic_far_field_limit_L_over_d_10R": 0.10,
            "analytic_far_field_limit_L_over_d_20R": 0.05,
            "side_by_side_abs_G_10R": g_ff_10_sbs,
            "side_by_side_abs_G_20R": g_ff_20_sbs,
            "side_by_side_ratio_10R_over_20R": ff_ratio_sbs,
        },
        "qft_1loop_simpson_vs_analytic": {
            "passed": (liv_results["max_F_abs_err"] < 1.0e-5) and (abs(anisotropy_F_analytic(1.0)) < 1.0e-12),
            "max_F_abs_err": liv_results["max_F_abs_err"],
            "abs_F_at_s1": abs(anisotropy_F_analytic(1.0)),
        },
        "nb_srf_quench_guard": {
            "passed": all((r["B_T"] < NB_SUPERHEATING_FIELD_T and r["nb_quench_safe"]) for r in nb_rows),
            "checked_count": len(nb_rows),
            "max_nb_B_RF_T": max(r["B_T"] for r in nb_rows),
            "B_sh_T": NB_SUPERHEATING_FIELD_T,
        },
    }
    all_passed = all(t["passed"] for t in self_tests.values())

    runtime_s = time.perf_counter() - t0

    # Summary: does ANY Nb SRF architecture beat CAST?
    nb_beats_cast_coh = any(r["below_CAST_coherent"] for r in nb_rows)
    nb_beats_cast_1pd = any(r["below_CAST_1_per_day"] for r in nb_rows)

    output = {
        "metadata": {
            "script": "exact_cavity_and_loop.py",
            "runtime_s": runtime_s,
            "qmc_method": "6D Halton sequence (bases 2,3,5,7,11,13) with r = R * sqrt(u_r)",
            "qmc_n_points": N_QMC,
            "cast_limit_GeVinv": CAST_G_LIMIT_GEVINV,
            "nb_superheating_field_T": NB_SUPERHEATING_FIELD_T,
            "all_self_tests_passed": all_passed,
        },
        "bessel_and_form_factor": bessel_info,
        "exact_G_geom_summary": {
            "coaxial_best_L2_gap0p2_at_3655c": g_best,
            "coaxial_std_L1_gap0p5_at_3655c": g_std,
            "side_by_side_close_L1_gap0p2_at_3655c": g_sbs_close,
            "ratio_best_vs_placeholder_0p05": g_best / 0.05,
            "ratio_std_vs_placeholder_0p05": g_std / 0.05,
            "any_nb_srf_below_CAST_coherent": nb_beats_cast_coh,
            "any_nb_srf_below_CAST_1_per_day": nb_beats_cast_1pd,
        },
        "far_field_scaling": {
            "coaxial_10R": g_ff_10_coax,
            "coaxial_20R": g_ff_20_coax,
            "coaxial_ratio": ff_ratio_coax,
            "side_by_side_10R": g_ff_10_sbs,
            "side_by_side_20R": g_ff_20_sbs,
            "side_by_side_ratio": ff_ratio_sbs,
            "analytic_limit_L_over_d_10R": 0.10,
            "analytic_limit_L_over_d_20R": 0.05,
        },
        "G_geom_table": g_geom_table,
        "re_evaluated_architectures": re_evaluated_architectures,
        "qft_1loop_liv": liv_results,
        "self_tests": self_tests,
    }

    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Console Report
    print(f"=== Phase 4: Exact 3D TM_010 Green's Function & 1-Loop QFT LIV ({runtime_s:.2f} s) ===")
    print(f"Bessel check: |J0(x_01)| = {abs(bessel_info['J0_at_x01']):.3e} | C_010 num = {bessel_info['C_010_numerical']:.8f} vs exact {C_010_EXACT:.8f} (err {bessel_info['C_010_abs_err']:.3e})")
    print(f"QMC (N={N_QMC}): coax L/R=1, gap/R=0.5, k_s=0 => |G|={abs(g_full):.5f} (half/full rel diff {qmc_rel_diff:.4%})")
    print(f"Far-field 1/d check (k_s=0, L/R=1): coax 10R={g_ff_10_coax:.5f}, 20R={g_ff_20_coax:.5f}, ratio={ff_ratio_coax:.4f} | sbs ratio={ff_ratio_sbs:.4f}")
    print(f"Exact |G_geom| @ s0=3655c:")
    print(f"  coaxial L/R=2.0, d_gap/R=0.2: {g_best:.5f} ({g_best/0.05:.2f}x vs 0.05 placeholder)")
    print(f"  coaxial L/R=1.0, d_gap/R=0.5: {g_std:.5f} ({g_std/0.05:.2f}x vs 0.05 placeholder)")
    print(f"  side-by-side L/R=1.0, d_gap/R=0.2: {g_sbs_close:.5f}")
    print("\n--- Re-Evaluated Architectures (coaxial_close_L2_gap0p2) ---")
    for r in re_evaluated_architectures:
        if r["geometry_label"] != "coaxial_close_L2_gap0p2":
            continue
        print(f"  {r['name']}")
        print(f"    |G|={r['G_geom_exact']:.4f}, g_coh={r['g_min_coherent_GeVinv']:.3e} (<=CAST: {r['below_CAST_coherent']}), g_1/day={r['g_min_1_photon_per_day_GeVinv']:.3e} (<=CAST: {r['below_CAST_1_per_day']}), gamma/day@CAST={r['photons_per_day_at_CAST']:.3e}")
    print("\n--- Re-Evaluated Architectures (coaxial_std_L1_gap0p5) ---")
    for r in re_evaluated_architectures:
        if r["geometry_label"] != "coaxial_std_L1_gap0p5":
            continue
        print(f"  {r['name']}")
        print(f"    |G|={r['G_geom_exact']:.4f}, g_coh={r['g_min_coherent_GeVinv']:.3e} (<=CAST: {r['below_CAST_coherent']}), g_1/day={r['g_min_1_photon_per_day_GeVinv']:.3e} (<=CAST: {r['below_CAST_1_per_day']}), gamma/day@CAST={r['photons_per_day_at_CAST']:.3e}")
    print("\n--- 1-Loop QFT Photon-LIV (F(s) = (s-1)/(s(s+1))) ---")
    for c in liv_results["quadrature_verification"]:
        print(f"  s={c['s0_over_c']:>7}: F_ex={c['F_analytic']:.8e}, F_simp={c['F_simpson']:.8e}, err={c['F_abs_err']:.3e}")
    print(f"  Max consistent UV cutoff @ CAST g=6.6e-11 GeV^-1:")
    for row in liv_results["lambda_uv_max_table"]:
        if row["g_phi_gg_GeVinv"] == 6.6e-11:
            if row["unconstrained"]:
                print(f"    s={row['s0_over_c']:>10}: unconstrained (F=0)")
            else:
                print(f"    s={row['s0_over_c']:>10}: MM={row['Lambda_UV_max_MM_GeV']:.3e} GeV | GRB090510={row['Lambda_UV_max_GRB090510_GeV']:.3e} GeV")
    print("\n--- Self-Tests ---")
    for k, t in self_tests.items():
        print(f"  [{'PASS' if t['passed'] else 'FAIL'}] {k}")
    if all_passed:
        print("ALL SELF-TESTS PASSED")
        return 0
    print("SELF-TEST FAILURE")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
