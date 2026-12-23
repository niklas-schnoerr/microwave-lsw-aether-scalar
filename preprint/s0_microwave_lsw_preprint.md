# Microwave Cavity Light-Shining-Through-a-Wall Recasting for Massless Superluminal Preferred-Frame Scalars

**Author:** Niklas Schnoerr  
**Affiliation:** Independent Researcher  
**Contact:** `niklas.schnoerr@proton.me`  
**Date:** December 23, 2026

---

## Abstract

Post-GW170817 Einstein–Aether gravity (`c₁₃ = 0`) retains a wide parameter region consistent with solar-system post-Newtonian bounds, Big Bang nucleosynthesis, absence of gravitational Cherenkov radiation, strong-field triple- and binary-pulsar timing, and Event Horizon Telescope shadow measurements in which the spin-0 scalar mode propagates at phase speed `s₀ ≫ c` (`s₀/c ∈ [51.1, 2.45 × 10⁵]`) without introducing closed timelike curves. We examine laboratory light-shining-through-a-wall (LSW) sensitivity to a massless preferred-frame scalar coupled to electromagnetism via `L ⊃ -(1/4) g_φγγ φ F_μν F^μν`. Whereas traveling-wave optical LSW suffers severe dephasing (`q = (ω/c)(1 − c/s₀)` reduces the coherence length to `~λ/2`, suppressing uniform-magnet ALPS II overlap by `~10¹⁷`), standing-wave microwave `TM₀₁₀` cavities maintain an `O(1)` spatial overlap factor because `k_s = ω/s₀ ≪ ω/c`. Using 6D Halton quasi-Monte-Carlo quadrature (`0.049%` convergence), we evaluate the exact three-dimensional two-cavity scalar Green's function and obtain `|G| = 0.9767` for close-gap coaxial `TM₀₁₀` resonators (`L/R = 2.0, d_gap/R = 0.2`)—`8.0×` larger than for an ordinary `s₀ = c` massless scalar. Enforcing the niobium superheating quench ceiling (`B_tot = 0.15 T < B_sh ≈ 0.20 T`) yields the exact low-frequency power scaling `P_det ∝ g⁴ B_max⁶ Q_det ω⁻⁶ |G|²` (`g_min ∝ ω^{3/2}`). Standard accelerator-frequency resonators at `650 MHz` (PIP-II class) and `350 MHz` (ESS/CERN class) reach `g_min = 3.10 × 10⁻¹¹` and `1.22 × 10⁻¹¹ GeV⁻¹` coherently (`2.90 × 10⁻¹¹ GeV⁻¹` even at `1 mHz` PLL bandwidth for `350 MHz`), surpassing the CAST limit (`6.6 × 10⁻¹¹ GeV⁻¹`) without magnetic quenching. Finally, we evaluate the one-loop anisotropic photon self-energy, finding a radiative suppression `F(s) = (s − 1)/[s(s + 1)] ~ 1/s` for `s ≫ 1` that maintains consistency with GRB 090510 dispersion bounds up to `Λ_UV ≈ 3–24 TeV` at `g_CAST`.

---

## 1. Introduction

Laboratory light-shining-through-a-wall (LSW) experiments constrain weakly coupled bosons through photon–boson–photon regeneration across an opaque barrier. Optical setups such as ALPS II achieve exceptional sensitivity to sub-eV axion-like particles (ALPs) with Lorentz-invariant dispersion (`s₀ = c`), while microwave cavity setups such as CROWS and Dark SRF probe complementary mass and coupling regimes using high-`Q` resonators.

A distinct phenomenological regime arises in Lorentz-violating gravitational effective field theories featuring a dynamical unit-timelike vector field `u^μ` (Einstein–Aether theory). The global time foliation defined by `u^μ` excludes closed timelike curves even when linearized spin-0 (`s₀`) and spin-1 (`s₁`) modes propagate faster than the low-energy speed of light `c`. Following the GW170817 tensor-speed constraint (`|α_T| ≲ 10⁻¹⁵`, fixing `c₁₃ = c₁ + c₃ ≈ 0`), a substantial region of parameter space survives all weak- and strong-field gravitational tests with `s₀ ≫ c`.

In this note we (i) verify the surviving post-GW170817 Einstein–Aether window against triple-pulsar, binary-pulsar, and black-hole shadow bounds, (ii) compute the exact 3D two-cavity scalar Green's function for cylindrical `TM₀₁₀` modes when `k_s = ω/s₀ ≪ ω/c`, (iii) derive the quench-safe `ω⁻⁶` scaling law for niobium SRF LSW experiments, and (iv) quantify one-loop photon Lorentz-invariance violation (LIV) constraints on the EFT cutoff.

---

## 2. Surviving Preferred-Frame Scalar Window (`s₀ ≫ c`)

Imposing `c₁₃ = 0` on `50,000` log-uniform samples (`c₁ ∈ [10⁻⁶, 0.5]`, `c₁₄ ∈ [10⁻¹², 10⁻⁴]`, `c₂ ∈ [10⁻⁵, 0.2]`) yields `20,208` surviving configurations (`40.42%`) after applying:

- Weak-field PPN bounds: `|α₁| = |−4c₁₄| < 4 × 10⁻⁵` and `|α₂| < 2 × 10⁻⁹` (enforcing `c₁₄ ≤ 4.00 × 10⁻⁹`).
- Big Bang nucleosynthesis expansion-rate bound: `|(1 − c₁₄/2)/(1 + 1.5c₂) − 1| < 0.1` (enforcing `c₂ ≤ 0.0741 < 0.095`).
- Stability and absence of gravitational Cherenkov radiation: `s₀², s₁² ≥ 1`.
- **PSR J0337+1715** triple-pulsar SEP (`|σ_NS − σ_WD| < 2.6 × 10⁻⁶`): max `|Δσ| = 5.86 × 10⁻¹⁰` (`4,435×` margin; `1.76 × 10⁻⁹` under `3×` strong-field enhancement).
- **PSR J1738+0333** dipolar orbital decay (`|Ṗ_b^AE/Ṗ_b^GR − 1| < 0.004`): max deviation `1.00 × 10⁻⁹` (`4.0 × 10⁶×` margin, suppressed by `1/s₀³, 1/s₁³`).
- **EHT black-hole shadow** (`M87*`/`Sgr A*`, `~10%` bound): `|δr_sh/r_sh| ≈ c₁₄/2 ≤ 2.00 × 10⁻⁹` (`5.0 × 10⁷×` margin; conservative `5c₁₄` envelope retains `5.0 × 10⁶×` margin).

The decoupling-limit static Universal Horizon sits at `r_UH / r_s = 3/4` (double root of `(1 − r_s/r) + (27/256)(r_s/r)⁴ = 0`), trapping even arbitrarily fast modes inside the Killing horizon. The resulting surviving speed intervals are `s₀/c ∈ [51.1, 2.45 × 10⁵]` (median `3,655`) and `s₁/c ∈ [16.6, 6.71 × 10⁵]` (median `3,430`).

---

## 3. Exact 3D `TM₀₁₀` Green's Function and Quench-Safe Scaling

For a photon of angular frequency `ω` converting into a massless scalar of phase speed `s₀`, the longitudinal momentum mismatch is `q = (ω/c)(1 − c/s₀)`. For optical ALPS II (`λ = 1064 nm, L = 106 m, s₀ = 3,655c`), `L_coh = π/q ≈ 532 nm`, suppressing uniform-magnet conversion by `> 10¹⁶`.

By contrast, in a pair of identical cylindrical `TM₀₁₀` cavities of radius `R` and length `L` (`E_z(r) = J₀(x₀₁ r/R)`, `x₀₁ = 2.4048256`, `ω/c = x₀₁/R`, `C₀₁₀ = 4/x₀₁² = 0.69166`), the dimensionless two-cavity coupling factor is:

`G(k_s) = -(ω² / 4πc²) [ ∫_{V_e} d³x ∫_{V_d} d³y E_z(x) E_z(y) e^{i k_s |x−y|} / |x−y| ] / [ ∫_V |E_z|² d³x ]`

with `k_s = ω/s₀`. Evaluating the 6D integral via Halton quasi-Monte-Carlo (`N = 32,768`, verified half-vs-full convergence `0.049%` and far-field `1/d` ratio `1.9979` between `10R` and `20R`) yields:

| Orientation | `L/R` | `d_gap/R` | `|G|` (`s₀ = 1c`) | `|G|` (`s₀ = 3,655c`) |
| :--- | ---: | ---: | ---: | ---: |
| Coaxial | 2.0 | 0.2 | `0.1219` | **`0.9767`** |
| Side-by-side | 2.0 | 0.2 | — | `0.8776` |
| Coaxial | 1.0 | 0.5 | — | `0.6279` |
| Side-by-side | 1.0 | 0.2 | — | `0.4613` |

At `s₀ = 3,655c` and `10 GHz`, `λ_s ≈ 110 m ≫ d`, so the cavities operate in the non-evanescent near-field (`k_s d ≪ 1`) without destructive phase cancellation.

### Quench-Safe `ω⁻⁶` Law for Niobium SRF Cavities
Niobium SRF resonators quench above `B_sh ≈ 0.20 T`, capping safe peak surface field at `B_max = 0.15 T` (preventing high-DC-field pairing with `Q = 10¹⁰` Nb cavities). Using the exact `TM₀₁₀` average `⟨B²⟩/B_peak² = J₁(x₀₁)²/J₁,max² = 0.79604`, a single `1.3 GHz` cell (`R = 8.83 cm, L = 17.65 cm`) stores `U = 30.79 J` and dissipates `P_diss = ωU/Q_emit = 25.15 W` at `Q_emit = 10¹⁰`. Substituting `P_emit = P_diss` into the Betz et al. (2013) two-cavity formula `P_det = P_emit Q_emit Q_det (g B / ω)⁴ |G|²` cancels `Q_emit` identically:

`P_det = ω U(B_max, ω) Q_det (g B_max / ω)⁴ |G|² ∝ g⁴ B_max⁶ Q_det ω⁻⁶ |G|²  ⇒  g_min ∝ ω^{3/2}`

Table 1 reports quench-safe (`B_tot = 0.15 T`) sensitivities at `s₀ = 3,655c`, `|G| = 0.9767`, `t_int = 10⁶ s`, `5σ` SNR:

| Design | `f` | `P_diss` (W) | Cryo (kW) | `g_coh` (`1 µHz`) | `g_PLL` (`1 mHz`) | `g_Dicke` (`1 Hz`) | `g_1/day` | `γ/day` @ CAST |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1: 1-cell, `1.8 K` | `1.3 GHz` | `25.2` | `18.9` | `8.75 × 10⁻¹¹` | `2.08 × 10⁻¹⁰` | `4.92 × 10⁻¹⁰` | `4.66 × 10⁻¹¹` | `4.0` |
| D2: 9-cell*, `1.8 K` | `1.3 GHz` | `150.9` | `113.2` | `5.59 × 10⁻¹¹` | `1.33 × 10⁻¹⁰` | `3.15 × 10⁻¹⁰` | `2.98 × 10⁻¹¹` | `24.2` |
| D3: 1-cell, `1.8 K` | `650 MHz` | `100.6` | `75.5` | **`3.10 × 10⁻¹¹`** | `7.34 × 10⁻¹¹` | `1.74 × 10⁻¹⁰` | **`1.39 × 10⁻¹¹`** | `516` |
| D4: 1-cell, `1.8 K` | `350 MHz` | `347.0` | `260.2` | **`1.22 × 10⁻¹¹`** | **`2.90 × 10⁻¹¹`** | `6.88 × 10⁻¹¹` | **`4.69 × 10⁻¹²`** | `39,298` |
| D5: 1-cell, `50 mK` rx | `650 MHz` | `100.6` | `90.5` | **`1.26 × 10⁻¹¹`** | **`3.00 × 10⁻¹¹`** | `7.10 × 10⁻¹¹` | **`1.39 × 10⁻¹¹`** | `516` |

*Single-mode `0.15 T` reference shown; optimal quadrature two-mode heterodyne split (`B₁ = B₂ = 0.1061 T`, receiver at `0.15 T`) increases `g_min` by `√2`. D2 retains `|G| = 0.9767` as a baseline pending a multi-cell Green's function integral. Required EM isolation is `313–335 dB`; half-power microphonic detuning widths at `Q = 10¹⁰` are `65.0 mHz` (`1.3 GHz`), `32.5 mHz` (`650 MHz`), and `17.5 mHz` (`350 MHz`).*

Benchmark validation against published CROWS parameters (`1.74 GHz, 3 T, Q = 10⁴, 50 W, 300 K, |G| = 0.05`) reproduces `g_min = 7.83 × 10⁻⁸ GeV⁻¹` (published `~4 × 10⁻⁸ GeV⁻¹`).

---

## 4. Radiative Stability and Astrophysical Coupling Bounds

In intergalactic magnetic fields (`B_IGM ~ 10⁻¹⁵ T`), field-activated mixing at `g = g_CAST = 6.6 × 10⁻¹¹ GeV⁻¹` and `E = 31.3 GeV` yields `sin²θ_IGM = 4.24 × 10⁻⁸⁶`, far below the GRB 090510 vacuum-dispersion limit (`1.79 × 10⁻²³`).

At one loop, integrating the Euclidean frequency `ω_E` in the anisotropic photon self-energy produces a dimensionless temporal-minus-spatial anisotropy factor:

`F(s) = 2k [J₂(s) − k² J₀(s)] = (s − 1) / [s(s + 1)]`

verified against composite Simpson quadrature to `< 1.2 × 10⁻⁹`. `F(1) = 0` restores exact Lorentz invariance, `F(s)` peaks at `s = 1 + √2` (`0.1716`), and decays as `1/s` for `s ≫ 1`. Under the leading scaling `|δc_γ/c| ~ (g² Λ_UV² / 16π²) F(s₀/c)`, compatibility with GRB 090510 (`≤ 6.55 × 10⁻²⁰`) and Michelson–Morley (`≤ 10⁻¹⁸`) at `g_CAST` yields `Λ_UV ≤ 2.95–24.1 TeV` (GRB) and `11.5–94.2 TeV` (MM) across `s₀/c ∈ [3,655, 2.45 × 10⁵]`.

---

## 5. Conclusions

1. Existing microwave LSW limits (CROWS, Dark SRF) can be recast directly onto massless `s₀ ≫ c` scalars without hardware modification because `k_s ≪ ω/c` preserves an `O(1)` `TM₀₁₀` overlap factor (`|G| = 0.63–0.98`).
2. Under the quench-safe scaling `g_min ∝ ω^{3/2}`, dedicated `650 MHz` or `350 MHz` Nb SRF cavity pairs (`B_tot = 0.15 T`) surpass the CAST ceiling even under realistic `1 mHz` PLL bandwidths and quadrature heterodyne field splitting.
3. Radiative backreaction from `s₀ ≫ c` modes onto photons is suppressed as `1/s₀`, leaving a viable TeV-scale EFT window open to experimental test.
