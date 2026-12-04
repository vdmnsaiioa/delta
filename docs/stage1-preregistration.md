# Δ-locality pilot — pre-registration (Stage 0 done; Stage 1 not run)

*2 Dec 2026. Implements Stages 0–1 of §5.2 in `delta-learning-eft-literature.md`. Code: the `pilot/` package
delivered in chat on 2 Dec (to be pushed to the EC repository by Vadic); every number below is produced by
`stage0_monomer.py`, `stage0_response.py`, `predict.py` and `summarize.py`, and is stored in
`data/predictions_<basis>.json`. **Nothing on the registered Stage-1 grid has been computed.** Run before
registration: Stage 0 at aug-cc-pVDZ and aug-cc-pVTZ; one off-grid smoke test of the dimer driver (hbond,
R_com = 3.0 Å, aVDZ: CCSD(T) −4.306 kcal/mol, 197 s on one thread); the machinery tests of §3.3; a dry run of
the analysis on synthetic data built from the predictions (every check passes on ideal data, including with
contact terms of either sign).*

---

## 1. Question

Does the EFT decomposition Δ_b = Δ_contact + Σ_p ΔC_p K_p predict, with no fitted parameter, the long-range
part of Δ_b = E_int(CCSD(T)) − E_int(b) for the baselines used in cluster-to-bulk Δ-learning, and does it say
which baseline gives the most local Δ?

## 2. Setup (frozen)

- **System.** Rigid H₂O (r_OH 0.9572 Å, θ 104.52°), identical for every method. Three dimer orientations
  (`common.py`): `hbond` (near-equilibrium Cs dimer translated along its COM–COM axis), `dipnull` (both dipoles
  ⟂ the axis and ⟂ each other, so the R⁻³ term vanishes), `generic` (seeded random). COM distances 2.9–16 Å,
  19 values, skipping contacts < 1.75 Å, plus noise-floor probes at 30 and 50 Å: 63 points.
- **Methods.** Target CCSD(T). Thirteen baselines: HF, MP2, PBE, revPBE, r2SCAN, PBE0; PBE, revPBE and PBE0
  with D3(0) and D3(BJ); r2SCAN with D3(BJ) (the D3 library has no zero-damping r2SCAN parameters).
  Counterpoise throughout; frozen O 1s; SCF 10⁻¹², CC 10⁻¹¹; DFT grid level 5 (r2SCAN 7); D3 two-body cutoff
  400 bohr (the library default, about 60 bohr, would truncate the 50 Å probe).
- **Bases.** aug-cc-pVDZ (Stage 1 run in the sandbox) and aug-cc-pVTZ (optional Niflheim run), each with its
  own Stage 0 and its own predictions. Δ is defined at fixed basis, so the test is internally consistent at
  either basis.
- **Tail of method X.** Multipole electrostatics complete through R⁻⁶ (relaxed moments of rank 1–4 about the
  COM, by finite field); first-order induction with static dipole polarisabilities (complete at R⁻⁶);
  dispersion = 0 for HF and DFT, Casimir–Polder with UCHF α(iω) for MP2 (exact for supermolecular MP2),
  Casimir–Polder with static-scaled TDHF α(iω) for CCSD(T) (an estimate, registered as ±10 %); D3 added exactly.

## 3. Stage 0 — the registered inputs

### 3.1 Monomer properties

**aug-cc-pVDZ**

| method | μ (D) | Δμ vs CCSD(T) | ᾱ (a.u.) | Δᾱ vs CCSD(T) | Θ_xx, Θ_yy, Θ_zz primitive (a.u.) |
|---|---|---|---|---|---|
| ccsd(t) | 1.8472 | +0.00 % | 9.117 | +0.00 % | -5.837, -3.379, -4.699 |
| ccsd | 1.8670 | +1.07 % | 8.972 | -1.58 % | -5.815, -3.354, -4.675 |
| mp2 | 1.8662 | +1.03 % | 9.186 | +0.76 % | -5.883, -3.374, -4.722 |
| hf | 1.9985 | +8.19 % | 8.134 | -10.77 % | -5.642, -3.181, -4.504 |
| pbe | 1.7993 | -2.59 % | 9.855 | +8.10 % | -5.857, -3.435, -4.749 |
| revpbe | 1.7887 | -3.17 % | 9.857 | +8.12 % | -5.848, -3.434, -4.744 |
| r2scan | 1.8493 | +0.12 % | 9.313 | +2.16 % | -5.740, -3.324, -4.638 |
| pbe0 | 1.8656 | +1.00 % | 9.173 | +0.62 % | -5.757, -3.325, -4.639 |

C₆ (a.u.): TDHF 37.42; UCHF (= MP2's dispersion) 39.32; CCSD(T) static-scaled TDHF estimate 47.00 (registered ±10 %); D3 pair sum (40 Å) 44.78.

**aug-cc-pVTZ**

| method | μ (D) | Δμ vs CCSD(T) | ᾱ (a.u.) | Δᾱ vs CCSD(T) | Θ_xx, Θ_yy, Θ_zz primitive (a.u.) |
|---|---|---|---|---|---|
| ccsd(t) | 1.8385 | +0.00 % | 9.435 | +0.00 % | -5.776, -3.302, -4.644 |
| ccsd | 1.8607 | +1.21 % | 9.240 | -2.07 % | -5.748, -3.277, -4.616 |
| mp2 | 1.8512 | +0.69 % | 9.552 | +1.24 % | -5.831, -3.309, -4.678 |
| hf | 1.9824 | +7.83 % | 8.421 | -10.75 % | -5.619, -3.156, -4.491 |
| pbe | 1.7955 | -2.34 % | 10.276 | +8.91 % | -5.849, -3.396, -4.734 |
| revpbe | 1.7805 | -3.16 % | 10.280 | +8.96 % | -5.838, -3.396, -4.727 |
| r2scan | 1.8385 | +0.00 % | 9.750 | +3.34 % | -5.737, -3.283, -4.625 |
| pbe0 | 1.8582 | +1.07 % | 9.535 | +1.05 % | -5.744, -3.291, -4.626 |

C₆ (a.u.): TDHF 39.12; UCHF (= MP2's dispersion) 40.70; CCSD(T) static-scaled TDHF estimate 49.10 (registered ±10 %); D3 pair sum (40 Å) 44.78.

### 3.2 What Stage 0 already says

- **r2SCAN reproduces the CCSD(T) dipole** (aVDZ +0.12 %, aVTZ 0.00 %). PBE and revPBE are 2.3–3.2 % low; PBE0
  and MP2 about 1 % high; HF 8 % high.
- Semilocal polarisabilities are 8–9 % high (PBE, revPBE), r2SCAN 2–3 %, PBE0 and MP2 about 1 %, HF 11 % low —
  the trends of the Hait & Head-Gordon benchmark.
- The D3 pair C₆ of water (44.8 a.u.) lies inside the uncertainty of the CCSD(T) estimate (47.0 ± 4.7 a.u.
  aVDZ, 49.1 ± 4.9 a.u. aVTZ): for every D3 baseline the R⁻⁶ part of Δ is compatible with zero.
- The rankings are the same at both bases.

### 3.3 Machinery checks (passed)

- Multipole expansion against exact point-charge sums: the truncation error falls as R^−(L+2) for L = 2…6;
  fields against numerical gradients; rotation invariance; London C₆ for a one-oscillator α(iω).
- Finite-field moments against analytic SCF moments on the same grid: dipoles ≤ 6×10⁻⁸ a.u. (aVDZ) and
  ≤ 2×10⁻⁷ a.u. (aVTZ) for HF, PBE, revPBE, PBE0; r2SCAN rechecked at grid level 7: 1×10⁻⁸ and 3×10⁻⁸ a.u.;
  quadrupoles ≤ 2×10⁻⁶ (aVDZ) and ≤ 5×10⁻⁶ a.u. (aVTZ).
- TDHF static α equals the finite-field HF α to all printed digits at both bases.
- Five-point against three-point stencils differ by ≤ 8×10⁻⁴ a.u. in α, ≤ 6×10⁻⁴ in the quadrupole and
  ≤ 1×10⁻³ in the hexadecapole. Since the five-point moments match the analytic ones to 10⁻⁶, this bounds
  the three-point error, not the error of the registered values.

## 4. Predictions

### 4.1 In words

- **H-a — the tail is the dipolar mismatch.** In the polar orientations the long-range part of Δ is the R⁻³
  term ∝ μ²_CCSD(T) − μ²_b. For PBE and revPBE, with or without D3, |Δ| stays above 0.01 kcal/mol out to
  6.9–8.3 Å and above 0.001 kcal/mol out to about 15–16 Å (hbond, both bases).
- **H-b — r2SCAN-D3(BJ) has the most local Δ of the thirteen baselines**, because its dipole matches: below
  0.01 kcal/mol beyond about 4.9 Å and below 0.001 kcal/mol beyond about 6 Å (hbond and generic, both bases).
  Among D3 baselines the order is set by |Δμ| — r2SCAN-D3 < PBE0-D3 < PBE-D3 < revPBE-D3 — not by the size
  of the residual. This is a mechanism for O'Neill et al.'s empirical choice of r2SCAN.
- **H-c — without D3 the missing dispersion dominates** wherever the dipolar term is absent (dipnull): a
  reach of about 6 Å at 0.01 kcal/mol for every bare functional.
- **H-d — liquid estimates** (not tested in Stage 1; Stage 3's business). For D3 baselines the energy-side
  tail is small: ΔC̄₆ = +4.0 ± 4.9 a.u., about 0.8 meV per molecule missed and Δρ/ρ ≈ −0.4 % for a 6 Å
  cutoff. Without D3: ΔC̄₆ ≈ 49 a.u., Δρ/ρ ≈ −4.6 % (6 Å) and −1.9 % (8 Å). The dipolar mismatch is not an
  energy tail in a polar liquid: it enters orientational correlations and the dielectric response. So the
  prediction for condensed-phase Δ-models is that **D3 baselines differ in what their Δ-model cannot correct
  beyond its cutoff only through the dipolar sector**: nothing for r2SCAN-D3, 5–6 % in μ² for (rev)PBE-D3.

### 4.2 Predicted Δ_tail, aug-cc-pVDZ (cal/mol; sign = CCSD(T) − baseline)

**hbond**

| baseline | 5.3 Å | 7.0 Å | 10.4 Å | 16.0 Å | reach at 0.01 kcal/mol (Å) | reach at 0.001 kcal/mol (Å) |
|---|---|---|---|---|---|---|
| hf | +54.98 | +29.60 | +9.87 | +2.76 | 10.35 | 22.45 |
| mp2 | +11.28 | +4.87 | +1.41 | +0.37 | 5.50 | 11.55 |
| pbe | -58.08 | -17.03 | -3.78 | -0.90 | 7.95 | 15.45 |
| revpbe | -64.64 | -19.59 | -4.50 | -1.09 | 8.30 | 16.40 |
| r2scan | -32.65 | -6.24 | -0.56 | -0.03 | 6.45 | 9.45 |
| pbe0 | -21.87 | -2.08 | +0.59 | +0.27 | 5.85 | 7.40 |
| pbe-d3zero | -20.51 | -10.87 | -3.26 | -0.86 | 7.20 | 15.25 |
| revpbe-d3zero | -25.24 | -13.27 | -3.98 | -1.05 | 7.70 | 16.25 |
| pbe0-d3zero | +16.84 | +4.19 | +1.12 | +0.31 | 5.80 | 10.75 |
| pbe-d3bj | -23.13 | -10.92 | -3.26 | -0.86 | 7.20 | 15.25 |
| revpbe-d3bj | -19.15 | -12.57 | -3.95 | -1.05 | 7.60 | 16.25 |
| pbe0-d3bj | +14.34 | +4.24 | +1.12 | +0.31 | 5.70 | 10.80 |
| r2scan-d3bj | -4.16 | -0.35 | -0.04 | +0.01 | 4.90 | 5.95 |

Predicted ranking by |Δ_tail(7.0 Å)|, smallest first: r2scan-d3bj, pbe0, pbe0-d3zero, pbe0-d3bj, mp2, r2scan, pbe-d3zero, pbe-d3bj, revpbe-d3bj, revpbe-d3zero, pbe, revpbe, hf

**dipnull**

| baseline | 5.3 Å | 7.0 Å | 10.4 Å | 16.0 Å | reach at 0.01 kcal/mol (Å) | reach at 0.001 kcal/mol (Å) |
|---|---|---|---|---|---|---|
| hf | -26.60 | -5.00 | -0.47 | -0.04 | 6.20 | 9.15 |
| mp2 | -9.23 | -2.02 | -0.24 | -0.02 | 5.20 | 7.95 |
| pbe | -22.05 | -3.90 | -0.31 | -0.02 | 6.00 | 8.65 |
| revpbe | -21.38 | -3.73 | -0.29 | -0.01 | 5.95 | 8.60 |
| r2scan | -21.32 | -3.71 | -0.29 | -0.01 | 5.95 | 8.55 |
| pbe0 | -23.42 | -4.23 | -0.36 | -0.02 | 6.05 | 8.80 |
| pbe-d3zero | +6.10 | +1.37 | +0.17 | +0.02 | 4.80 | 7.40 |
| revpbe-d3zero | +7.92 | +1.66 | +0.20 | +0.02 | 5.05 | 7.65 |
| pbe0-d3zero | +5.51 | +1.13 | +0.13 | +0.01 | 4.75 | 7.15 |
| pbe-d3bj | +5.12 | +1.35 | +0.17 | +0.02 | 3.75 | 7.40 |
| revpbe-d3bj | +12.40 | +2.23 | +0.23 | +0.02 | 5.45 | 8.00 |
| pbe0-d3bj | +4.89 | +1.19 | +0.14 | +0.01 | 3.85 | 7.20 |
| r2scan-d3bj | +2.72 | +1.41 | +0.20 | +0.02 | 4.40 | 7.50 |

Predicted ranking by |Δ_tail(7.0 Å)|, smallest first: pbe0-d3zero, pbe0-d3bj, pbe-d3bj, pbe-d3zero, r2scan-d3bj, revpbe-d3zero, mp2, revpbe-d3bj, r2scan, revpbe, pbe, pbe0, hf

**generic**

| baseline | 5.3 Å | 7.0 Å | 10.4 Å | 16.0 Å | reach at 0.01 kcal/mol (Å) | reach at 0.001 kcal/mol (Å) |
|---|---|---|---|---|---|---|
| hf | +49.43 | +29.50 | +10.40 | +3.00 | 10.50 | 23.15 |
| mp2 | +4.73 | +3.29 | +1.22 | +0.36 | 3.75 | 11.15 |
| pbe | -51.13 | -15.55 | -3.71 | -0.94 | 7.85 | 15.65 |
| revpbe | -55.92 | -17.76 | -4.41 | -1.13 | 8.15 | 16.65 |
| r2scan | -26.56 | -4.57 | -0.27 | +0.02 | 6.15 | 8.75 |
| pbe0 | -19.34 | -1.21 | +0.80 | +0.32 | 5.75 | 7.05 |
| pbe-d3zero | -20.32 | -10.09 | -3.22 | -0.90 | 7.00 | 15.40 |
| revpbe-d3zero | -23.75 | -12.16 | -3.91 | -1.10 | 7.50 | 16.50 |
| pbe0-d3zero | +12.38 | +4.35 | +1.30 | +0.36 | 5.55 | 11.35 |
| pbe-d3bj | -21.83 | -10.12 | -3.22 | -0.90 | 7.00 | 15.40 |
| revpbe-d3bj | -18.73 | -11.55 | -3.89 | -1.10 | 7.40 | 16.45 |
| pbe0-d3bj | +11.16 | +4.40 | +1.30 | +0.36 | 5.45 | 11.35 |
| r2scan-d3bj | -1.49 | +0.71 | +0.21 | +0.05 | 4.75 | 5.35 |

Predicted ranking by |Δ_tail(7.0 Å)|, smallest first: r2scan-d3bj, pbe0, mp2, pbe0-d3zero, pbe0-d3bj, r2scan, pbe-d3zero, pbe-d3bj, revpbe-d3bj, revpbe-d3zero, pbe, revpbe, hf

### 4.3 Predicted Δ_tail, aug-cc-pVTZ (hbond; the full set is in `predictions_aug-cc-pvtz.json`)

**hbond**

| baseline | 5.3 Å | 7.0 Å | 10.4 Å | 16.0 Å | reach at 0.01 kcal/mol (Å) | reach at 0.001 kcal/mol (Å) |
|---|---|---|---|---|---|---|
| hf | +47.05 | +26.94 | +9.20 | +2.60 | 10.10 | 22.00 |
| mp2 | +7.17 | +3.29 | +0.97 | +0.25 | 4.55 | 10.25 |
| pbe | -55.48 | -15.82 | -3.42 | -0.81 | 7.80 | 14.95 |
| revpbe | -64.79 | -19.45 | -4.44 | -1.07 | 8.30 | 16.35 |
| r2scan | -32.98 | -6.40 | -0.63 | -0.05 | 6.45 | 9.60 |
| pbe0 | -22.33 | -1.97 | +0.67 | +0.30 | 5.85 | 7.35 |
| pbe-d3zero | -17.91 | -9.67 | -2.90 | -0.77 | 6.90 | 14.65 |
| revpbe-d3zero | -25.39 | -13.13 | -3.91 | -1.04 | 7.65 | 16.15 |
| pbe0-d3zero | +16.38 | +4.30 | +1.19 | +0.34 | 5.75 | 11.00 |
| pbe-d3bj | -20.53 | -9.71 | -2.90 | -0.77 | 6.90 | 14.65 |
| revpbe-d3bj | -19.30 | -12.43 | -3.89 | -1.04 | 7.55 | 16.15 |
| pbe0-d3bj | +13.88 | +4.34 | +1.20 | +0.34 | 5.70 | 11.05 |
| r2scan-d3bj | -4.49 | -0.50 | -0.11 | -0.02 | 4.95 | 6.10 |

*hbond:* Predicted ranking by |Δ_tail(7.0 Å)|, smallest first: r2scan-d3bj, pbe0, mp2, pbe0-d3zero, pbe0-d3bj, r2scan, pbe-d3zero, pbe-d3bj, revpbe-d3bj, revpbe-d3zero, pbe, revpbe, hf

*generic:* Predicted ranking by |Δ_tail(7.0 Å)|, smallest first: r2scan-d3bj, pbe0, mp2, pbe0-d3zero, pbe0-d3bj, r2scan, pbe-d3zero, pbe-d3bj, revpbe-d3bj, revpbe-d3zero, pbe, revpbe, hf

### 4.4 Liquid estimates, aug-cc-pVTZ (g = 1 beyond r_c)

ΔC̄₆ = Δ(C₆ + 2ᾱμ²), CCSD(T) minus baseline; dipolar mismatch = (μ²_CCSD(T) − μ²_b)/μ²_CCSD(T) (positive:
baseline too weak).

| baseline | ΔC̄₆ (a.u.) | missed energy r_c = 6 Å (meV/molecule) | Δρ/ρ r_c = 6 Å | Δρ/ρ r_c = 8 Å | dipolar mismatch Δ(μ²)/μ² |
|---|---|---|---|---|---|
| hf | +48.7 ± 4.9 | -9.44 | -4.57 % | -1.93 % | -16.27 % |
| mp2 | +8.1 ± 4.9 | -1.58 | -0.76 % | -0.32 % | -1.39 % |
| pbe | +48.7 ± 4.9 | -9.44 | -4.57 % | -1.93 % | +4.62 % |
| revpbe | +48.9 ± 4.9 | -9.47 | -4.58 % | -1.93 % | +6.21 % |
| r2scan | +48.8 ± 4.9 | -9.45 | -4.57 % | -1.93 % | -0.00 % |
| pbe0 | +48.8 ± 4.9 | -9.45 | -4.57 % | -1.93 % | -2.16 % |
| pbe-d3zero | +4.0 ± 4.9 | -0.77 | -0.37 % | -0.16 % | +4.62 % |
| revpbe-d3zero | +4.1 ± 4.9 | -0.80 | -0.39 % | -0.16 % | +6.21 % |
| pbe0-d3zero | +4.0 ± 4.9 | -0.78 | -0.38 % | -0.16 % | -2.16 % |
| pbe-d3bj | +4.0 ± 4.9 | -0.77 | -0.37 % | -0.16 % | +4.62 % |
| revpbe-d3bj | +4.0 ± 4.9 | -0.77 | -0.37 % | -0.16 % | +6.21 % |
| pbe0-d3bj | +4.0 ± 4.9 | -0.77 | -0.37 % | -0.16 % | -2.16 % |
| r2scan-d3bj | +4.0 ± 4.9 | -0.78 | -0.38 % | -0.16 % | -0.00 % |

## 5. Registered tests (`analyze_stage1.py`, verbatim)

- **H0 machinery.** For every method X, |E_int(X) − tail_X| ≤ 3 % |tail_X| + 2×10⁻⁸ Eh for R_com ≥ 8 Å
  (MP2 and CCSD(T): plus 10 % of their dispersion).
- **G precision.** At 30 and 50 Å, |E_int − tail| ≤ 2×10⁻⁸ Eh (wavefunction methods), 10⁻⁷ Eh (DFT).
- **P1 zero-parameter tail.** For R_com ≥ 7 Å and every baseline, |Δ_b − Δ_tail,b| ≤ 0.10 |E_disp,CCSD(T)| +
  0.05 |Δ_tail,b − ΔE_disp| + 3×10⁻⁸ Eh.
- **P1′ one target-only coefficient.** The CCSD(T) dispersion amplitude f is fitted on the hbond CCSD(T) curve
  over 9.4–16 Å after subtracting its predicted electrostatics and induction, then used for every orientation
  and baseline: |Δ_b − Δ′_tail,b| ≤ 0.05 |Δ′_tail,b| + 3×10⁻⁸ Eh for R_com ≥ 7 Å. f is reported against its
  registered estimate 1 ± 0.10.
- **P2 nothing slower is left.** The P1′ residual falls at least as fast as R⁻⁷ on 7–16 Å, or sits at the floor.
- **P3 reach.** On the Stage-1 grid, the last distance with |Δ_b| ≥ 0.01 kcal/mol equals the last distance
  with |Δ_tail,b| ≥ 0.01 kcal/mol within one grid step, for every baseline whose predicted reach is ≥ 6 Å.
  Shorter reaches are contact-dominated: reported only.
- **P4 ranking.** In hbond and generic, the Spearman correlation between |Δ_b(7 Å)| and |Δ_tail,b(7 Å)| over
  the thirteen baselines is ≥ 0.9. (In dipnull the D3 baselines differ by less than the C₆ uncertainty; no
  ranking is registered there.)
- **Exploratory.** The ranking by short-range residual (rms of Δ over R_com ≤ 3.4 Å) against the long-range
  ranking. The literature review's claim A4 is that these are different orderings; no direction is registered.

**Reading the outcomes.** H0 or G failing means a machinery or precision problem, fixed before any P-test is
read. P1 failing while P1′ passes means only the CCSD(T) C₆ estimate was off; the structure holds. P1′ failing
is the interesting failure — a missing operator, a wrong selection rule or a long-ranged contact part — and
P2's slope says which. P3 failing means the reach of Δ is not set by its tail; P4 failing means the baseline
ranking is not set by ΔC_p.

## 6. Run plan and resources

- **aVDZ in the sandbox:** 63 points serially, about 1.5–3 min each on 2 cores, roughly 2 h. No cluster time.
- **aVTZ on Niflheim, optional — decide after aVDZ:** `slurm/stage1_array.sh` (one point per task, 4 cores,
  10 GB, 1.5 h, at most 4 tasks at once; submit task 0 alone first and set `--time` from its `wall_s`).
- **Then** Stage 2 (trimers: the three-body Δ through Δα) and Stage 3 (Δ-model cutoff sweep, where H-d is tested).

## 7. Caveats

- Absolute aVDZ properties are off from the basis-set limit; the test is internal to a basis, and Stage 0 shows
  the same rankings at aVTZ.
- The CCSD(T) dispersion is an estimate; for D3 baselines the R⁻⁶ part of Δ lies inside its uncertainty, hence P1′.
- Rigid monomers at one geometry; first-order induction only; single-site COM expansion (adequate at
  R_com ≥ 7 Å, which H0 checks).
- The liquid numbers assume g = 1 beyond r_c and no screening of dispersion; they are order-of-magnitude estimates.
