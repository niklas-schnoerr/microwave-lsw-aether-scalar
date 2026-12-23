#!/usr/bin/env python3
"""
Phase 5: Quench-Capped Nb SRF Engineering Blueprint & Scaling Audit
100% pure Python standard library only (no numpy/scipy/sympy/matplotlib).

Audits:
1. Exact cylindrical TM_010 stored energy and wall dissipation at B_peak = 0.15 T
   (< B_sh = 0.20 T), replacing Phase 4A's uncapped 1000 W single-cell assumption.
   Verifies the exact quench-safe omega^-6 power scaling law (g_min ~ omega^(3/2)).
2. Five quench-safe Nb SRF cavity designs linked to Phase 4A's exact
   |G_geom| = 0.97672 at s0 = 3,655 c, evaluating:
     - Single-mode B = 0.15 T reference (P_emit = P_diss)
     - Two-mode heterodyne splits (quadrature B_1 = B_2 = 0.10607 T, receiver
       at 0.15 T or 0.10607 T; linear in-phase worst-case B_1 = B_2 = 0.075 T)
     - Four sensitivity metrics (coherent 1 uHz, PLL 1 mHz, Dicke 1 Hz,
       single-photon 1/day + photons/day at CAST 6.6e-11 GeV^-1)
     - Cryogenic wall-plug power (750 W_wall / W_1.8K; DR note for Design 5)
     - EM crosstalk isolation requirement + 300 K Cu, RRR=100 cold Cu, and
       Nb London penetration-depth shielding thicknesses.
3. Microphonics Lorentzian detuning curve over 15 log-spaced df_rms in [0.005, 5.0] Hz
   for f = 1.3 GHz, 650 MHz, 350 MHz at Q = 1e10.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
PHASE4_RESULTS_PATH = BASE_DIR.parent / "phase4_s0_qft_cavity" / "results.json"
OUT_PATH = BASE_DIR / "results.json"

# SI Fundamental Constants
HBAR = 1.054571817e-34      # J s
C_SI = 299792458.0          # m/s
E_CHARGE = 1.602176634e-19  # C
K_B = 1.380649e-23          # J/K
EPS0 = 8.8541878128e-12     # F/m
MU0 = 1.0 / (EPS0 * C_SI * C_SI)
GEV_TO_J = 1.0e9 * E_CHARGE

# Natural Unit Conversion (Heaviside-Lorentz)
T_TO_GEV2 = math.sqrt((HBAR * C_SI) ** 3 / MU0) / (GEV_TO_J ** 2)

# Exact Cylindrical TM_010 Constants
X_01 = 2.4048255576957728
J1_AT_X01 = 0.5191474972894666
J1_MAX = 0.5818652242748148       # Peak of J1(x) at x ≈ 1.84118
B_AVG_SQ_OVER_B_PEAK_SQ = (J1_AT_X01 / J1_MAX) ** 2

# Hardware & Physics Benchmarks
NB_SUPERHEATING_FIELD_T = 0.20
B_MAX_OPERATING_T = 0.15
CAST_G_LIMIT_GEVINV = 6.6e-11
CRYO_EFFICIENCY_1P8K = 750.0      # W_wall / W_thermal at 1.8 K
DR_RECEIVER_WALL_PLUG_W = 15000.0 # Typical commercial dilution fridge overhead (W)
SIGMA_CU_300K = 5.96e7            # S/m (room-temperature OFHC copper)
SIGMA_CU_RRR100 = 6.0e9           # S/m (cryogenic RRR=100 copper)
NB_LONDON_DEPTH_M = 40.0e-9       # m (Nb London penetration depth)
DB_PER_NEPER_POWER = 20.0 / math.log(10.0)  # 8.68589 dB per field skin depth (e^-2 power)

# Default Integration / Detection Parameters
DEFAULT_T_INT_S = 1.0e6
DEFAULT_SNR_REQ = 5.0
DEFAULT_PLL_BW_HZ = 1.0e-3        # 1 mHz realistic PLL-locked narrowband
DEFAULT_DICKE_BW_HZ = 1.0         # 1 Hz raw Dicke radiometer
DEFAULT_ISOLATION_MARGIN_DB = 20.0
DEFAULT_S0_OVER_C = 3655.0
SECONDS_PER_DAY = 86400.0


def tm010_geometry(f_Hz: float, L_over_R: float = 2.0, V_mult: float = 1.0) -> Dict[str, float]:
    """Compute exact cylindrical TM_010 cavity dimensions and volume."""
    omega = 2.0 * math.pi * f_Hz
    R_m = X_01 * C_SI / omega
    L_1cell_m = L_over_R * R_m
    L_eff_m = V_mult * L_1cell_m
    d_gap_m = 0.2 * R_m
    V_1cell_m3 = math.pi * (R_m ** 2) * L_1cell_m
    V_eff_m3 = V_mult * V_1cell_m3
    return {
        "omega_rad_s": omega,
        "R_m": R_m,
        "L_1cell_m": L_1cell_m,
        "L_m": L_eff_m,
        "d_gap_m": d_gap_m,
        "V_1cell_m3": V_1cell_m3,
        "V_eff_m3": V_eff_m3,
    }


def stored_energy_and_loss(
    f_Hz: float,
    B_peak_T: float,
    Q_emit: float,
    L_over_R: float = 2.0,
    V_mult: float = 1.0,
) -> Dict[str, float]:
    """Exact TM_010 stored energy and wall dissipation at peak surface field B_peak_T."""
    geom = tm010_geometry(f_Hz, L_over_R=L_over_R, V_mult=V_mult)
    avg_B2 = B_AVG_SQ_OVER_B_PEAK_SQ * (B_peak_T ** 2)
    U_stored_J = (0.5 / MU0) * avg_B2 * geom["V_eff_m3"]
    P_diss_W = geom["omega_rad_s"] * U_stored_J / Q_emit
    return {
        **geom,
        "B_peak_T": B_peak_T,
        "avg_B2_T2": avg_B2,
        "U_stored_J": U_stored_J,
        "P_diss_W": P_diss_W,
    }


def compute_shielding(f_Hz: float, isolation_req_dB: float) -> Dict[str, float]:
    """Compute EM shielding thicknesses for 300 K Cu, RRR=100 cold Cu, and Nb Meissner wall."""
    omega = 2.0 * math.pi * f_Hz
    delta_Cu_300K_m = math.sqrt(2.0 / (omega * MU0 * SIGMA_CU_300K))
    delta_Cu_RRR100_m = math.sqrt(2.0 / (omega * MU0 * SIGMA_CU_RRR100))
    n_skin_depths = isolation_req_dB / DB_PER_NEPER_POWER
    return {
        "delta_Cu_300K_m": delta_Cu_300K_m,
        "delta_Cu_300K_um": delta_Cu_300K_m * 1.0e6,
        "delta_Cu_RRR100_m": delta_Cu_RRR100_m,
        "delta_Cu_RRR100_um": delta_Cu_RRR100_m * 1.0e6,
        "nb_lambda_L_m": NB_LONDON_DEPTH_M,
        "nb_lambda_L_nm": NB_LONDON_DEPTH_M * 1.0e9,
        "n_attenuation_lengths_required": n_skin_depths,
        "thickness_Cu_300K_mm": n_skin_depths * delta_Cu_300K_m * 1.0e3,
        "thickness_Cu_RRR100_mm": n_skin_depths * delta_Cu_RRR100_m * 1.0e3,
        "thickness_Nb_bulk_um": n_skin_depths * NB_LONDON_DEPTH_M * 1.0e6,
    }


def evaluate_design(
    design_id: str,
    name: str,
    f_GHz: float,
    B_tot_T: float,
    Q_emit: float,
    Q_det: float,
    T_sys_K: float,
    G_geom_abs: float,
    L_over_R: float = 2.0,
    V_mult: float = 1.0,
    is_dilution_fridge_receiver: bool = False,
    t_int_s: float = DEFAULT_T_INT_S,
    snr_req: float = DEFAULT_SNR_REQ,
    pll_bw_Hz: float = DEFAULT_PLL_BW_HZ,
    dicke_bw_Hz: float = DEFAULT_DICKE_BW_HZ,
    isolation_margin_dB: float = DEFAULT_ISOLATION_MARGIN_DB,
    notes: str = "",
) -> Dict[str, Any]:
    """Evaluate a quench-safe Nb SRF emitter-receiver design across all 4 detection metrics."""
    f_Hz = f_GHz * 1.0e9
    em = stored_energy_and_loss(f_Hz, B_tot_T, Q_emit, L_over_R=L_over_R, V_mult=V_mult)
    omega = em["omega_rad_s"]
    E_gamma_J = HBAR * omega
    E_gamma_GeV = E_gamma_J / GEV_TO_J
    T_sql_K = E_gamma_J / K_B
    n_thermal_be = 1.0 / (math.exp(T_sql_K / T_sys_K) - 1.0) if (T_sql_K / T_sys_K) < 700.0 else 0.0

    # Two-mode heterodyne quadrature split sharing the same niobium emitter wall
    B_hetero_quad_T = B_tot_T / math.sqrt(2.0)
    # Worst-case linear in-phase superposition split (if modes beat coherently)
    B_hetero_linear_T = 0.5 * B_tot_T

    # Single-mode reference prefactor (Betz et al. 2013, P_emit = P_diss(B_tot))
    B_tot_GeV2 = B_tot_T * T_TO_GEV2
    K_GeV = B_tot_GeV2 / E_gamma_GeV
    prefactor_single = em["P_diss_W"] * Q_emit * Q_det * (G_geom_abs ** 2) * (K_GeV ** 4)
    # Equivalently: omega * U_stored * Q_det * (G_geom)^2 * (B_tot_GeV2 / E_gamma_GeV)^4

    # Noise floors
    # 1. Ideal coherent matched filter (BW = 1/t_int)
    P_noise_coh_raw_W = max(K_B * T_sys_K / t_int_s, E_gamma_J / t_int_s)
    P_noise_coh_W = P_noise_coh_raw_W * snr_req

    # 2. Realistic PLL-locked narrowband (BW = 1 mHz, integrated over t_int)
    # Radiometer / matched-filter floor limited by PLL linewidth Δν_PLL:
    # P_min = snr_req * max(k_B T, hbar omega) * sqrt(Δν_PLL / t_int)
    P_noise_pll_W = max(K_B * T_sys_K, E_gamma_J) * math.sqrt(pll_bw_Hz / t_int_s) * snr_req

    # 3. Raw Dicke radiometer (BW = 1 Hz, integrated over t_int)
    P_noise_dicke_W = K_B * T_sys_K * math.sqrt(dicke_bw_Hz / t_int_s) * snr_req

    # 4. Single-photon threshold (1 photon / day)
    P_1_per_day_W = E_gamma_J / SECONDS_PER_DAY

    def g_from_power(P_target: float, pref: float) -> float:
        return (P_target / pref) ** 0.25

    # Single-mode B = B_tot baseline metrics
    g_min_coh = g_from_power(P_noise_coh_W, prefactor_single)
    g_min_pll = g_from_power(P_noise_pll_W, prefactor_single)
    g_min_dicke = g_from_power(P_noise_dicke_W, prefactor_single)
    g_min_1pd = g_from_power(P_1_per_day_W, prefactor_single)
    P_det_CAST_W = prefactor_single * (CAST_G_LIMIT_GEVINV ** 4)
    photons_per_day_CAST = (P_det_CAST_W / E_gamma_J) * SECONDS_PER_DAY

    # Two-mode heterodyne split factors relative to single-mode reference:
    # (a) Quadrature split on emitter (B1 = B2 = B_tot/sqrt(2)), full B_det = B_tot on receiver:
    #     P_emit_mode1 = 0.5 * P_diss(B_tot), B2^2 = 0.5 * B_tot^2 -> power factor = 1/4, g factor = 2^(1/2)
    f_g_quad_rx_full = 2.0 ** 0.5
    # (b) Quadrature split with receiver also at B_det = B_tot/sqrt(2):
    #     power factor = 1/8, g factor = 2^(3/4)
    f_g_quad_all = 2.0 ** 0.75
    # (c) Linear worst-case in-phase split on emitter (B1 = B2 = B_tot/2), receiver B_det = B_tot:
    #     P_emit_mode1 = 0.25 * P_diss(B_tot), B2^2 = 0.25 * B_tot^2 -> power factor = 1/16, g factor = 2.0
    f_g_linear_worst = 2.0

    # Heterodyne quadrature (emitter split, receiver full B_tot) explicit values
    prefactor_hetero_quad_rx_full = prefactor_single * 0.25
    P_det_CAST_hetero_quad_W = prefactor_hetero_quad_rx_full * (CAST_G_LIMIT_GEVINV ** 4)
    photons_per_day_CAST_hetero_quad = (P_det_CAST_hetero_quad_W / E_gamma_J) * SECONDS_PER_DAY

    # Cryogenic wall-plug power
    cryo_emitter_wall_plug_W = em["P_diss_W"] * CRYO_EFFICIENCY_1P8K
    cryo_total_wall_plug_W = (
        cryo_emitter_wall_plug_W + DR_RECEIVER_WALL_PLUG_W
        if is_dilution_fridge_receiver
        else cryo_emitter_wall_plug_W
    )

    # EM crosstalk isolation requirement relative to 5-sigma coherent noise floor
    isolation_req_dB = 10.0 * math.log10(em["P_diss_W"] / P_noise_coh_W) + isolation_margin_dB
    isolation_req_raw_1sigma_dB = 10.0 * math.log10(em["P_diss_W"] / P_noise_coh_raw_W) + isolation_margin_dB
    shielding = compute_shielding(f_Hz, isolation_req_dB)

    quench_safe = B_tot_T <= B_MAX_OPERATING_T and B_tot_T < NB_SUPERHEATING_FIELD_T

    return {
        "design_id": design_id,
        "name": name,
        "f_GHz": f_GHz,
        "L_over_R": L_over_R,
        "V_mult": V_mult,
        "Q_emit": Q_emit,
        "Q_det": Q_det,
        "T_sys_K": T_sys_K,
        "T_sql_K": T_sql_K,
        "n_thermal_bose_einstein": n_thermal_be,
        "is_dilution_fridge_receiver": is_dilution_fridge_receiver,
        "B_tot_T": B_tot_T,
        "B_hetero_quad_per_mode_T": B_hetero_quad_T,
        "B_hetero_linear_worst_per_mode_T": B_hetero_linear_T,
        "quench_safe": quench_safe,
        "R_m": em["R_m"],
        "L_1cell_m": em["L_1cell_m"],
        "L_m": em["L_m"],
        "d_gap_m": em["d_gap_m"],
        "V_eff_m3": em["V_eff_m3"],
        "U_stored_J": em["U_stored_J"],
        "U_stored_per_hetero_mode_J": 0.5 * em["U_stored_J"],
        "P_diss_W": em["P_diss_W"],
        "P_diss_per_hetero_mode_W": 0.5 * em["P_diss_W"],
        "cryo_efficiency_W_per_W": CRYO_EFFICIENCY_1P8K,
        "cryo_wall_plug_W": cryo_emitter_wall_plug_W,
        "receiver_dr_wall_plug_overhead_W": DR_RECEIVER_WALL_PLUG_W if is_dilution_fridge_receiver else 0.0,
        "cryo_total_wall_plug_W": cryo_total_wall_plug_W,
        "G_geom_abs": G_geom_abs,
        "t_int_s": t_int_s,
        "snr_req": snr_req,
        "pll_bw_Hz": pll_bw_Hz,
        "dicke_bw_Hz": dicke_bw_Hz,
        "E_gamma_J": E_gamma_J,
        "P_noise_coh_raw_1sigma_W": P_noise_coh_raw_W,
        "P_noise_coh_W": P_noise_coh_W,
        "P_noise_pll_W": P_noise_pll_W,
        "P_noise_dicke_W": P_noise_dicke_W,
        "P_1_photon_per_day_W": P_1_per_day_W,
        "single_mode_ref_B0p15": {
            "g_min_coherent_1uHz_GeVinv": g_min_coh,
            "g_min_pll_1mHz_GeVinv": g_min_pll,
            "g_min_dicke_1Hz_GeVinv": g_min_dicke,
            "g_min_1_photon_per_day_GeVinv": g_min_1pd,
            "P_det_at_CAST_W": P_det_CAST_W,
            "photons_per_day_at_CAST": photons_per_day_CAST,
            "below_CAST_coherent": g_min_coh <= CAST_G_LIMIT_GEVINV,
            "below_CAST_pll_1mHz": g_min_pll <= CAST_G_LIMIT_GEVINV,
            "below_CAST_dicke_1Hz": g_min_dicke <= CAST_G_LIMIT_GEVINV,
            "below_CAST_1_per_day": g_min_1pd <= CAST_G_LIMIT_GEVINV,
        },
        "heterodyne_split": {
            "B1_quad_T": B_hetero_quad_T,
            "B2_quad_T": B_hetero_quad_T,
            "g_factor_quad_emitter_rx_full": f_g_quad_rx_full,
            "g_factor_quad_both_cavities": f_g_quad_all,
            "g_factor_linear_worst_case_2x": f_g_linear_worst,
            "quad_emitter_rx_full": {
                "g_min_coherent_1uHz_GeVinv": g_min_coh * f_g_quad_rx_full,
                "g_min_pll_1mHz_GeVinv": g_min_pll * f_g_quad_rx_full,
                "g_min_dicke_1Hz_GeVinv": g_min_dicke * f_g_quad_rx_full,
                "g_min_1_photon_per_day_GeVinv": g_min_1pd * f_g_quad_rx_full,
                "P_det_at_CAST_W": P_det_CAST_hetero_quad_W,
                "photons_per_day_at_CAST": photons_per_day_CAST_hetero_quad,
                "below_CAST_coherent": (g_min_coh * f_g_quad_rx_full) <= CAST_G_LIMIT_GEVINV,
                "below_CAST_1_per_day": (g_min_1pd * f_g_quad_rx_full) <= CAST_G_LIMIT_GEVINV,
            },
            "linear_worst_case_2x": {
                "B1_T": B_hetero_linear_T,
                "B2_T": B_hetero_linear_T,
                "g_min_coherent_1uHz_GeVinv": g_min_coh * f_g_linear_worst,
                "g_min_pll_1mHz_GeVinv": g_min_pll * f_g_linear_worst,
                "g_min_dicke_1Hz_GeVinv": g_min_dicke * f_g_linear_worst,
                "g_min_1_photon_per_day_GeVinv": g_min_1pd * f_g_linear_worst,
                "photons_per_day_at_CAST": photons_per_day_CAST / 16.0,
                "below_CAST_coherent": (g_min_coh * f_g_linear_worst) <= CAST_G_LIMIT_GEVINV,
                "below_CAST_1_per_day": (g_min_1pd * f_g_linear_worst) <= CAST_G_LIMIT_GEVINV,
            },
        },
        "isolation_and_shielding": {
            "isolation_margin_dB": isolation_margin_dB,
            "isolation_req_dB_vs_5sigma_coh": isolation_req_dB,
            "isolation_req_dB_vs_1sigma_coh": isolation_req_raw_1sigma_dB,
            **shielding,
        },
        "notes": notes,
    }


def compute_microphonics_curves(Q: float = 1.0e10) -> Dict[str, Any]:
    """Lorentzian detuning efficiency across 15 log-spaced df_rms in [0.005, 5.0] Hz."""
    n_pts = 15
    df_min = 0.005
    df_max = 5.0
    df_grid = [df_min * ((df_max / df_min) ** (i / (n_pts - 1))) for i in range(n_pts)]
    freqs_GHz = [1.3, 0.65, 0.35]

    curves: Dict[str, Any] = {}
    for f_GHz in freqs_GHz:
        f_Hz = f_GHz * 1.0e9
        df_half_Hz = f_Hz / (2.0 * Q)
        points: List[Dict[str, float]] = []
        for df_rms in df_grid:
            ratio = (2.0 * Q * df_rms) / f_Hz
            eta = 1.0 / (1.0 + ratio * ratio)
            points.append({
                "df_rms_Hz": df_rms,
                "eta_detune_single_cavity": eta,
                "eta_detune_pair_uncorrelated": eta * eta,
                "loss_dB_single_cavity": -10.0 * math.log10(eta) if eta > 0.0 else float("inf"),
            })
        key = f"{int(round(f_GHz * 1000.0))}MHz"
        curves[key] = {
            "f_GHz": f_GHz,
            "f_Hz": f_Hz,
            "Q": Q,
            "df_half_Hz": df_half_Hz,
            "df_half_mHz": df_half_Hz * 1.0e3,
            "points": points,
        }
    return {
        "Q": Q,
        "df_rms_grid_Hz": df_grid,
        "curves": curves,
    }


def main() -> int:
    t0 = time.perf_counter()

    # Load Phase 4A exact |G_geom| for strict cross-phase consistency
    phase4 = json.loads(PHASE4_RESULTS_PATH.read_text(encoding="utf-8"))
    G_BEST = float(phase4["exact_G_geom_summary"]["coaxial_best_L2_gap0p2_at_3655c"])

    # Reference Phase 4A uncapped 1000 W 1.3 GHz entry (for audit comparison)
    p4_uncapped_list = [
        r for r in phase4["re_evaluated_architectures"]
        if r["geometry_label"] == "coaxial_close_L2_gap0p2"
        and r["is_nb_srf"]
        and abs(r["P_emit_W"] - 1000.0) < 1.0e-6
    ]
    p4_uncapped = p4_uncapped_list[0] if p4_uncapped_list else None

    # Evaluate 5 quench-safe Nb SRF designs
    designs = [
        evaluate_design(
            design_id="D1_1300MHz_1cell_1p8K",
            name="Single-cell 1.3 GHz Nb SRF (1.8 K, B_tot=0.15 T)",
            f_GHz=1.3,
            B_tot_T=B_MAX_OPERATING_T,
            Q_emit=1.0e10,
            Q_det=1.0e10,
            T_sys_K=1.8,
            G_geom_abs=G_BEST,
            L_over_R=2.0,
            V_mult=1.0,
            notes="Direct quench-capped replacement for Phase 4A's uncapped 1000 W single-cell baseline.",
        ),
        evaluate_design(
            design_id="D2_1300MHz_9cell_TESLA_1p8K",
            name="9-cell TESLA-length 1.3 GHz Nb SRF (V_mult=6.0, 1.8 K, B_tot=0.15 T)",
            f_GHz=1.3,
            B_tot_T=B_MAX_OPERATING_T,
            Q_emit=1.0e10,
            Q_det=1.0e10,
            T_sys_K=1.8,
            G_geom_abs=G_BEST,
            L_over_R=2.0,
            V_mult=6.0,
            notes="L_eff ~ 1.06 m (TESLA 9-cell scale). Uses |G_geom|=0.97672 baseline; multi-cell phased Green's function integral is deferred.",
        ),
        evaluate_design(
            design_id="D3_650MHz_1cell_1p8K",
            name="Single-cell 650 MHz PIP-II Nb SRF (1.8 K, B_tot=0.15 T)",
            f_GHz=0.65,
            B_tot_T=B_MAX_OPERATING_T,
            Q_emit=1.0e10,
            Q_det=1.0e10,
            T_sys_K=1.8,
            G_geom_abs=G_BEST,
            L_over_R=2.0,
            V_mult=1.0,
            notes="PIP-II frequency standard. Half of 1.3 GHz -> 64x signal power, 2.83x lower g_min.",
        ),
        evaluate_design(
            design_id="D4_350MHz_1cell_1p8K",
            name="Single-cell 350 MHz ESS/CERN Nb SRF (1.8 K, B_tot=0.15 T)",
            f_GHz=0.35,
            B_tot_T=B_MAX_OPERATING_T,
            Q_emit=1.0e10,
            Q_det=1.0e10,
            T_sys_K=1.8,
            G_geom_abs=G_BEST,
            L_over_R=2.0,
            V_mult=1.0,
            notes="ESS/CERN low-frequency standard. ~2608x signal power, ~7.15x lower g_min vs 1.3 GHz.",
        ),
        evaluate_design(
            design_id="D5_650MHz_1cell_JPA_50mK",
            name="Single-cell 650 MHz Nb SRF + Dilution Fridge JPA/TWPA (50 mK rx, 1.8 K tx)",
            f_GHz=0.65,
            B_tot_T=B_MAX_OPERATING_T,
            Q_emit=1.0e10,
            Q_det=1.0e10,
            T_sys_K=0.050,
            G_geom_abs=G_BEST,
            L_over_R=2.0,
            V_mult=1.0,
            is_dilution_fridge_receiver=True,
            notes="Emitter stays at 1.8 K; receiver cooled to 50 mK (SQL hbar*omega/k_B = 31.2 mK). Adds ~15 kW typical DR wall-plug overhead on receiver only.",
        ),
    ]

    # Exact omega^-6 scaling verification between 1300 MHz (D1) and 650 MHz (D3)
    d1, d2, d3, d4, d5 = designs
    p_ratio_650_vs_1300 = (
        d3["single_mode_ref_B0p15"]["P_det_at_CAST_W"]
        / d1["single_mode_ref_B0p15"]["P_det_at_CAST_W"]
    )
    g_ratio_1300_vs_650 = (
        d1["single_mode_ref_B0p15"]["g_min_coherent_1uHz_GeVinv"]
        / d3["single_mode_ref_B0p15"]["g_min_coherent_1uHz_GeVinv"]
    )
    p_ratio_350_vs_1300 = (
        d4["single_mode_ref_B0p15"]["P_det_at_CAST_W"]
        / d1["single_mode_ref_B0p15"]["P_det_at_CAST_W"]
    )
    g_ratio_1300_vs_350 = (
        d1["single_mode_ref_B0p15"]["g_min_coherent_1uHz_GeVinv"]
        / d4["single_mode_ref_B0p15"]["g_min_coherent_1uHz_GeVinv"]
    )

    # Audit comparison vs Phase 4A uncapped 1000 W assumption
    phase4a_audit = None
    if p4_uncapped is not None:
        phase4a_audit = {
            "phase4a_uncapped_P_emit_W": p4_uncapped["P_emit_W"],
            "quench_capped_P_diss_W": d1["P_diss_W"],
            "power_overestimate_factor": p4_uncapped["P_emit_W"] / d1["P_diss_W"],
            "phase4a_g_min_coh_GeVinv": p4_uncapped["g_min_coherent_GeVinv"],
            "quench_capped_g_min_coh_GeVinv": d1["single_mode_ref_B0p15"]["g_min_coherent_1uHz_GeVinv"],
            "g_min_optimistic_bias_factor": (
                d1["single_mode_ref_B0p15"]["g_min_coherent_1uHz_GeVinv"]
                / p4_uncapped["g_min_coherent_GeVinv"]
            ),
            "implied_B_peak_at_1000W_T": B_MAX_OPERATING_T * math.sqrt(p4_uncapped["P_emit_W"] / d1["P_diss_W"]),
        }

    # Microphonics detuning curves
    microphonics = compute_microphonics_curves(Q=1.0e10)

    # Built-in Self-Tests
    t1_quench = all(
        d["B_tot_T"] <= B_MAX_OPERATING_T and d["B_tot_T"] < NB_SUPERHEATING_FIELD_T and d["quench_safe"]
        for d in designs
    )
    t2_scaling = abs(p_ratio_650_vs_1300 - 64.0) < 1.0e-10
    t3_energy_loss = (28.0 <= d1["U_stored_J"] <= 34.0) and (22.0 <= d1["P_diss_W"] <= 28.0)
    t4_isolation = all(d["isolation_and_shielding"]["isolation_req_dB_vs_5sigma_coh"] > 240.0 for d in designs)

    self_tests = {
        "quench_guard_all_5_designs": {
            "passed": t1_quench,
            "max_B_tot_T": max(d["B_tot_T"] for d in designs),
            "B_operating_cap_T": B_MAX_OPERATING_T,
            "B_sh_T": NB_SUPERHEATING_FIELD_T,
        },
        "exact_omega_minus_6_scaling_law": {
            "passed": t2_scaling,
            "P_det_650_over_1300": p_ratio_650_vs_1300,
            "expected": 64.0,
            "abs_err": abs(p_ratio_650_vs_1300 - 64.0),
            "g_min_1300_over_650": g_ratio_1300_vs_650,
            "P_det_350_over_1300": p_ratio_350_vs_1300,
            "g_min_1300_over_350": g_ratio_1300_vs_350,
        },
        "stored_energy_and_wall_loss_1p3GHz": {
            "passed": t3_energy_loss,
            "R_cm": d1["R_m"] * 100.0,
            "L_cm": d1["L_m"] * 100.0,
            "V_m3": d1["V_eff_m3"],
            "U_stored_J": d1["U_stored_J"],
            "U_expected_range_J": [28.0, 34.0],
            "P_diss_W": d1["P_diss_W"],
            "P_diss_expected_range_W": [22.0, 28.0],
        },
        "isolation_above_240dB_all_5_designs": {
            "passed": t4_isolation,
            "min_isolation_dB": min(d["isolation_and_shielding"]["isolation_req_dB_vs_5sigma_coh"] for d in designs),
            "max_isolation_dB": max(d["isolation_and_shielding"]["isolation_req_dB_vs_5sigma_coh"] for d in designs),
            "threshold_dB": 240.0,
        },
    }
    all_passed = all(t["passed"] for t in self_tests.values())
    runtime_s = time.perf_counter() - t0

    output = {
        "metadata": {
            "script": "srf_engineering_audit.py",
            "runtime_s": runtime_s,
            "phase4_link_file": str(PHASE4_RESULTS_PATH.relative_to(BASE_DIR.parent)),
            "G_geom_coaxial_L2_gap0p2_at_3655c": G_BEST,
            "s0_over_c": DEFAULT_S0_OVER_C,
            "cast_limit_GeVinv": CAST_G_LIMIT_GEVINV,
            "nb_superheating_field_T": NB_SUPERHEATING_FIELD_T,
            "B_max_operating_T": B_MAX_OPERATING_T,
            "tm010_constants": {
                "x_01": X_01,
                "J1_at_x01": J1_AT_X01,
                "J1_max": J1_MAX,
                "avg_B2_over_B_peak2": B_AVG_SQ_OVER_B_PEAK_SQ,
            },
            "t_int_s": DEFAULT_T_INT_S,
            "snr_req": DEFAULT_SNR_REQ,
            "pll_bw_Hz": DEFAULT_PLL_BW_HZ,
            "dicke_bw_Hz": DEFAULT_DICKE_BW_HZ,
            "isolation_margin_dB": DEFAULT_ISOLATION_MARGIN_DB,
            "cryo_efficiency_W_per_W_1p8K": CRYO_EFFICIENCY_1P8K,
            "all_self_tests_passed": all_passed,
        },
        "phase4a_uncapped_1000W_audit": phase4a_audit,
        "omega_minus_6_scaling": {
            "formula": "P_det = omega * U(B_max, omega) * Q_det * (g * B_max / omega)^4 * |G|^2 ~ g^4 * B_max^6 * Q_det * omega^-6 * |G|^2",
            "g_min_scaling": "g_min ~ omega^(3/2) * B_max^(-3/2) * Q_det^(-1/4) * |G|^(-1/2)",
            "P_det_650_over_1300": p_ratio_650_vs_1300,
            "g_min_1300_over_650": g_ratio_1300_vs_650,
            "P_det_350_over_1300": p_ratio_350_vs_1300,
            "g_min_1300_over_350": g_ratio_1300_vs_350,
        },
        "designs": designs,
        "microphonics_detuning": microphonics,
        "self_tests": self_tests,
    }

    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Console Summary
    print(f"=== Phase 5: Quench-Capped Nb SRF Engineering Audit ({runtime_s:.3f} s) ===")
    print(f"TM_010 exact <B^2>/B_peak^2 = {B_AVG_SQ_OVER_B_PEAK_SQ:.6f} | |G_geom| = {G_BEST:.5f} (Phase 4A, s0=3655c)")
    if phase4a_audit:
        print(
            f"Phase 4A 1000 W audit: P_diss(0.15 T) = {phase4a_audit['quench_capped_P_diss_W']:.2f} W "
            f"(1000 W implies B_peak = {phase4a_audit['implied_B_peak_at_1000W_T']:.3f} T > 0.20 T quench! "
            f"power overestimate {phase4a_audit['power_overestimate_factor']:.2f}x, "
            f"g_min bias {phase4a_audit['g_min_optimistic_bias_factor']:.3f}x)"
        )
    print(
        f"Exact omega^-6 scaling: 650 vs 1300 MHz => P_det x{p_ratio_650_vs_1300:.12f}, g_min /{g_ratio_1300_vs_650:.4f} | "
        f"350 vs 1300 MHz => P_det x{p_ratio_350_vs_1300:.2f}, g_min /{g_ratio_1300_vs_350:.4f}"
    )
    print("\n--- 5 Quench-Safe Nb SRF Designs (Single-Mode B=0.15 T Ref | Hetero-Quad Rx-Full = 1.414x | Worst 2x) ---")
    for d in designs:
        sm = d["single_mode_ref_B0p15"]
        iso = d["isolation_and_shielding"]
        print(f"\n[{d['design_id']}] {d['name']}")
        print(
            f"  R={d['R_m']*100:.3f} cm, L={d['L_m']*100:.3f} cm, gap={d['d_gap_m']*100:.3f} cm, "
            f"U={d['U_stored_J']:.2f} J, P_diss={d['P_diss_W']:.2f} W, cryo={d['cryo_wall_plug_W']/1e3:.2f} kW"
            + (f" (+{d['receiver_dr_wall_plug_overhead_W']/1e3:.0f} kW DR)" if d["is_dilution_fridge_receiver"] else "")
        )
        print(
            f"  g_coh(1uHz)={sm['g_min_coherent_1uHz_GeVinv']:.3e} (<=CAST: {sm['below_CAST_coherent']}) | "
            f"g_PLL(1mHz)={sm['g_min_pll_1mHz_GeVinv']:.3e} (<=CAST: {sm['below_CAST_pll_1mHz']}) | "
            f"g_Dicke(1Hz)={sm['g_min_dicke_1Hz_GeVinv']:.3e}"
        )
        print(
            f"  g_1/day={sm['g_min_1_photon_per_day_GeVinv']:.3e} (<=CAST: {sm['below_CAST_1_per_day']}) | "
            f"gamma/day@CAST={sm['photons_per_day_at_CAST']:.2f} | "
            f"hetero_quad g_coh={d['heterodyne_split']['quad_emitter_rx_full']['g_min_coherent_1uHz_GeVinv']:.3e}"
        )
        print(
            f"  Iso_req={iso['isolation_req_dB_vs_5sigma_coh']:.1f} dB | "
            f"delta_Cu(300K)={iso['delta_Cu_300K_um']:.3f} um (t={iso['thickness_Cu_300K_mm']:.4f} mm) | "
            f"delta_Cu(RRR100)={iso['delta_Cu_RRR100_um']:.3f} um (t={iso['thickness_Cu_RRR100_mm']:.4f} mm) | "
            f"Nb_bulk(lambda_L=40nm)={iso['thickness_Nb_bulk_um']:.2f} um"
        )
    print("\n--- Microphonics Half-Power Detuning Half-Width (Q = 1e10) ---")
    for key, c in microphonics["curves"].items():
        print(f"  {key}: df_half = {c['df_half_Hz']:.5f} Hz ({c['df_half_mHz']:.2f} mHz)")

    print("\n--- Self-Tests ---")
    for name, info in self_tests.items():
        status = "PASS" if info["passed"] else "FAIL"
        print(f"  [{status}] {name}")

    if not all_passed:
        print("SELF-TESTS FAILED")
        return 1

    print("ALL SELF-TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
