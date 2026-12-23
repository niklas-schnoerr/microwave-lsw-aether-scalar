# Microwave Cavity Light-Shining-Through-a-Wall Recasting for Massless Superluminal Preferred-Frame Scalars

**Author:** Niklas Schnoerr (Independent Researcher)  
**Contact:** `niklas.schnoerr@proton.me`

Pure-Python reproducibility code, figures, and preprint note for recasting microwave cavity light-shining-through-a-wall (LSW) experiments onto massless spin-0 preferred-frame scalars (`s₀ ≫ c`) in post-GW170817 Einstein–Aether gravity.

## Preprint

- **Markdown (rendered directly on GitHub):** [`preprint/s0_microwave_lsw_preprint.md`](preprint/s0_microwave_lsw_preprint.md)
- **LaTeX source:** [`preprint/s0_microwave_lsw_preprint.tex`](preprint/s0_microwave_lsw_preprint.tex)

## Key Audited Results

- **Post-GW170817 Einstein–Aether window (`c₁₃ = 0`):** `20,208 / 50,000` (`40.42%`) log-uniform samples survive weak-field PPN (`α₁, α₂`), BBN, stability, absence of gravitational Cherenkov radiation, `PSR J0337+1715` triple-pulsar SEP (`4,435×` margin), `PSR J1738+0333` dipolar decay (`4.0 × 10⁶×` margin), and EHT black-hole shadow bounds (`5.0 × 10⁷×` margin), spanning `s₀/c ∈ [51.1, 2.45 × 10⁵]` (median `3,655`). Static decoupling-limit Universal Horizon sits at `r_UH / r_s = 0.75`.
- **Exact 3D `TM₀₁₀` scalar Green's function:** Using 6D Halton quasi-Monte-Carlo quadrature (`N = 32,768`, `0.049%` half-vs-full convergence), close-gap coaxial `TM₀₁₀` cavities (`L/R = 2.0, d_gap/R = 0.2`) yield `|G| = 0.9767` at `s₀ = 3,655c` (`8.0×` larger than for `s₀ = c`), avoiding the severe dephasing (`L_coh ~ λ/2`) suffered by long-baseline optical LSW.
- **Quench-safe Nb SRF scaling (`B_tot = 0.15 T < B_sh ≈ 0.20 T`):** Substituting `P_emit = ωU/Q_emit` into the Betz et al. (2013) standing-wave formula gives `P_det ∝ g⁴ B_max⁶ Q_det ω⁻⁶ |G|²` (`g_min ∝ ω^{3/2}`). Single-cell resonators at `650 MHz` and `350 MHz` reach `g_min = 3.10 × 10⁻¹¹` and `1.22 × 10⁻¹¹ GeV⁻¹` coherently (`2.90 × 10⁻¹¹ GeV⁻¹` at `1 mHz` PLL bandwidth for `350 MHz`), surpassing the CAST ceiling (`6.6 × 10⁻¹¹ GeV⁻¹`) without magnetic quenching.
- **1-loop photon LIV stability:** The anisotropic Euclidean frequency integral gives `F(s) = (s − 1)/[s(s + 1)] ~ 1/s` (verified against composite Simpson quadrature to `< 1.2 × 10⁻⁹`), permitting `Λ_UV ≤ 2.95–24.1 TeV` vs. GRB 090510 at `g_CAST`.
- **Joint BAO + CMB + SNe background check (38 observables):** Raw `DESI DR2 + Planck 2018 compressed CMB + Union3` gives CPL `Δχ² = 13.94` (`3.31σ`) and a model-independent 2-bin `w(z)` fit with `Δχ² = 12.56` (`3.11σ`, `w_high = −1.185 +0.076/−0.082`).

## Figures

| Figure | Description |
| :--- | :--- |
| [`figures/phase4_exact_cavity_and_loop.svg`](figures/phase4_exact_cavity_and_loop.svg) | 3D `TM₀₁₀` scalar Green's function `|G(s₀)|` and 1-loop photon-LIV suppression `F(s)` |
| [`figures/phase4_pulsar_binned_desi.svg`](figures/phase4_pulsar_binned_desi.svg) | Post-GW170817 Einstein–Aether survival with strong-field pulsars and binned DESI DR2 |
| [`figures/phase5_srf_engineering_blueprint.svg`](figures/phase5_srf_engineering_blueprint.svg) | Quench-safe `ω⁻⁶` Nb SRF sensitivity (`1.3 GHz`, `650 MHz`, `350 MHz`, `50 mK` rx) |
| [`figures/phase5_union3_desi_joint.svg`](figures/phase5_union3_desi_joint.svg) | Joint `DESI DR2 + Planck 2018 CMB + Union3` constraints on `w(z)` |

## Repository Structure

```text
.
├── preprint/
│   ├── s0_microwave_lsw_preprint.md
│   └── s0_microwave_lsw_preprint.tex
├── figures/
│   ├── phase4_exact_cavity_and_loop.svg
│   ├── phase4_pulsar_binned_desi.svg
│   ├── phase5_srf_engineering_blueprint.svg
│   └── phase5_union3_desi_joint.svg
├── phase2_cavity_portal/
│   └── audit_microwave_lsw.py          # Quench-safe LSW audit & CROWS benchmark
├── phase2_real_data/raw_data/
│   ├── desi_dr2_mean.txt               # Official DESI DR2 BAO mean vector (2025)
│   └── desi_dr2_cov.txt                # Official DESI DR2 BAO covariance matrix
├── phase4_s0_qft_cavity/
│   └── exact_cavity_and_loop.py        # 6D Halton-QMC Green's function & 1-loop F(s)
├── phase4_pulsar_and_binned_desi/
│   └── pulsar_aether_and_binned_bao.py # Pulsar/PPN/BBN filter & binned DESI DR2
├── phase5_srf_blueprint/
│   └── srf_engineering_audit.py        # Quench-safe 650/350 MHz Nb SRF engineering audit
└── phase5_sn_and_strongfield/
    ├── sn_desi_and_bh_aether.py        # Joint 38-obs fit & EHT/Universal Horizon check
    └── raw_data/
        ├── lcparam_full.txt            # Official Union3 22-bin SN data
        └── mag_covmat.txt              # Official Union3 covariance matrix
```

## Reproducing All Calculations

Every script uses **pure Python standard library only** (no `numpy`, `scipy`, `sympy`, or `matplotlib` required). Run from the repository root in order:

```bash
python3 phase2_cavity_portal/audit_microwave_lsw.py
python3 phase4_s0_qft_cavity/exact_cavity_and_loop.py
python3 phase5_srf_blueprint/srf_engineering_audit.py
python3 phase4_pulsar_and_binned_desi/pulsar_aether_and_binned_bao.py
python3 phase5_sn_and_strongfield/sn_desi_and_bh_aether.py
```

Each script runs internal consistency and benchmark self-tests and writes its JSON summary next to the script.

## Data Attribution

- **DESI DR2 BAO (2025):** DESI Collaboration official BAO distance measurements (`desi_dr2_mean.txt`, `desi_dr2_cov.txt`).
- **Union3 SNe Ia:** Rubin et al. (2023/2025) 22-bin compressed magnitude dataset (`lcparam_full.txt`, `mag_covmat.txt`).
- **Compressed CMB prior:** Planck 2018 shift parameters (`R, l_A, ω_b`).

## License

MIT License — see [`LICENSE`](LICENSE).
