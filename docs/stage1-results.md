# Δ-locality pilot — Stage 1 results (aug-cc-pVDZ)

*3 Dec 2026. Results for the tests registered in `delta-pilot-preregistration.md` (2 Dec). All 63 points ran
serially on 2 sandbox CPU cores (81–107 s per point, about 1.8 h; no cluster or GPU time). The registered
numbers come from `analyze_stage1.py` unchanged. Everything marked **post hoc** was done after seeing the
data and is labelled as such. Figures: `figs/stage1_aug-cc-pvdz_{hbond,dipnull,generic}.png` in the pilot
package. aVTZ has not been run.*

---

## 0. Verdict

**The decomposition works, and the headline claims hold.**

- **Δ beyond about 7 Å is its tail.** For every baseline, Δ beyond about 7 Å equals the tail predicted from
  monomer properties alone. At 10.4 and 16 Å the agreement is to 0.01–0.03 cal/mol in the polar
  orientations.
- **The contact part is exponential.** Its decay length is λ ≈ 0.4–0.5 Å, so it falls below 10⁻³ kcal/mol
  by about 7 Å.
- **What sets the reach is the dipolar mismatch.**
  - revPBE-D3 and PBE-D3 stay above 0.01 kcal/mol out to 7 Å.
  - r2SCAN-D3(BJ) drops below it by 4.4–5.3 Å.
  - The baseline ranking by tail size is reproduced (Spearman 0.98 in both polar orientations).
- **Residual size is a different ordering.** The ranking by short-range residual size is unrelated to the
  long-range ranking (Spearman −0.05, −0.45, 0.08) — the literature review's claim A4.

**Three things failed, all understood, none against the EFT structure:**

1. **MP2.** Supermolecular MP2's dimer coefficients are not products of MP2 monomer properties. A
   finite-order method gives the *linearised* product. Fixed post hoc, the MP2 tail error drops from 0.48 %
   to 0.003 %.
2. **The dipnull orientation.** Two separate problems:
   - The single-site expansion to rank 4 is too short when the R⁻³ and R⁻⁴ terms vanish by symmetry.
   - The 7 Å start of P1 is too early there, because the contact part is a large share of a small tail.
3. **P1′ was mis-registered.** One dispersion amplitude, matched in one orientation, does not transfer to
   the others: the anisotropy of the CCSD(T) dispersion is off by 5–10 % in the static-scaled estimate. On
   top of that, the 5 % tolerance was tighter than the expansion's own accuracy at 7 Å.

## 1. Registered outcomes

| test | pass | what failed, and why |
|---|---|---|
| H0 machinery | 15/21 | All six methods in **dipnull** fail. The relative error falls as R⁻² (−4.1 % at 8.5 Å, −1.2 % at 16 Å, −0.33 % at 30 Å): the omitted R⁻⁷ electrostatics against an R⁻⁵ leading term. In hbond and generic every method's tail matches to ≤ 0.02 % (HF, DFT, CCSD(T)) beyond 9 Å; MP2 is 0.4–0.5 %. |
| G precision | 20/21 | The floor probes are at 10⁻¹¹ Eh (HF, DFT) and 10⁻¹⁰ Eh (CCSD(T)). The one failure is MP2 at 30 Å in generic (2.2×10⁻⁸ against 2×10⁻⁸) — the MP2 effect of §2.1, not noise. |
| P1 zero-parameter tail | 24/39 | hbond: 12/13 (MP2 fails). generic: 11/13 (MP2; r2SCAN at ratio 1.11). dipnull: 1/13 (HF passes; every DFT baseline fails at 7–8.5 Å, where the contact part is still 40 % of a −3.9 cal/mol tail). |
| P1′ one matched coefficient | 8/39 | Fitted on hbond, f = 0.986. Failed broadly: see Verdict item 3. |
| P2 nothing slower left | 29/39 | The failures are MP2 (its residual is the R⁻³ linearisation term), PBE0 in hbond (residual at the floor, slope undefined), r2SCAN in hbond (slope −6.5: the common CCSD(T) dispersion error, R⁻⁶) and HF/MP2 in dipnull. |
| P3 reach | 37/39 | generic PBE-D3 (zero and BJ): the tail sits at 0.009–0.010 kcal/mol between 5.8 and 7 Å, right on the threshold. |
| P4 ranking | 2/2 | Spearman 0.984 (hbond), 0.978 (generic). |

## 2. Post-hoc analyses

### 2.1 MP2: finite-order coefficients are linearised

Supermolecular MP2 contains E_elst^(10) + E_elst,resp^(12): the HF moments of each monomer interacting with
the other's first-order correlation correction, but not the product of the two corrections. Its dimer
coefficients are therefore E[M_HF, M_HF] + E[δM, M_HF] + E[M_HF, δM] with δM = M_MP2 − M_HF, not
E[M_MP2, M_MP2]. The missing (δμ)² is 0.5 % of the dipole–dipole term, which is the observed offset.

| | 9.4 Å | 12.7 Å | 16 Å | 30 Å |
|---|---|---|---|---|
| hbond, product of MP2 moments | −0.37 % | −0.44 % | −0.46 % | −0.48 % |
| hbond, linearised | +0.06 % | +0.01 % | +0.003 % | +0.003 % |
| generic, product | −0.43 % | −0.49 % | −0.50 % | −0.50 % |
| generic, linearised | +0.09 % | +0.02 % | +0.009 % | +0.003 % |

CCSD(T), being infinite-order in intramonomer correlation, does factorise: its tail matches the product of
relaxed CCSD(T) moments to 0.02 %. In EFT terms, a perturbative baseline's matching is done at fixed order,
not by plugging in its own monomer properties. Any Δ-model on an MP2 (or other finite-order) baseline has to
use the linearised coefficients.

### 2.2 The contact part of Δ is exponential, with λ ≈ 0.4–0.5 Å

The excess of each functional's residual over HF's, (E − tail)_DFT − (E − tail)_HF in dipnull, fitted on
5.3–8.5 Å:

| functional | λ |
|---|---|
| PBE | 0.49 Å |
| revPBE | 0.53 Å |
| PBE0 | 0.46 Å |
| r2SCAN | 0.39 Å |

Its size at a given R also ranks GGA > r2SCAN ≈ PBE0. That is consistent with charge-penetration and overlap
terms that are larger for the semilocal functionals, whose density tails are too diffuse. In hbond the
residual |Δ − Δ_tail| falls from ~1 kcal/mol at 3 Å to 10⁻³ kcal/mol at ~7 Å and ~10⁻⁵ at 9–10 Å. It then
sits on a common 10⁻⁶ kcal/mol floor: the CCSD(T) dispersion estimate's error, shared by all baselines.

### 2.3 Measured against predicted

Δ measured / predicted tail, in cal/mol. "Reach" is the last distance on the grid where |Δ| ≥ 0.01 kcal/mol,
measured / predicted.

**hbond**

| baseline | 5.8 Å | 7.0 Å | 10.4 Å | 16.0 Å | reach (Å) |
|---|---|---|---|---|---|
| revPBE-D3(0) | −12.85 / −21.65 | −12.25 / −13.27 | −3.97 / −3.98 | −1.05 / −1.05 | 7.0 / 7.7 |
| revPBE-D3(BJ) | −9.73 / −18.52 | −11.55 / −12.57 | −3.94 / −3.95 | −1.05 / −1.05 | 7.0 / 7.0 |
| PBE-D3(0) | −8.40 / −17.65 | −10.07 / −10.87 | −3.26 / −3.26 | −0.86 / −0.86 | 7.0 / 7.0 |
| PBE0-D3(0) | +13.39 / +10.01 | +4.29 / +4.19 | +1.12 / +1.12 | +0.31 / +0.31 | 5.8 / 5.8 |
| r2SCAN-D3(BJ) | +2.69 / −1.42 | −0.10 / −0.35 | −0.04 / −0.04 | +0.01 / +0.01 | 4.4 / 4.8 |
| PBE | −29.11 / −38.36 | −16.22 / −17.03 | −3.78 / −3.78 | −0.90 / −0.90 | 7.7 / 7.7 |
| r2SCAN | −15.01 / −19.12 | −5.99 / −6.24 | −0.56 / −0.56 | −0.03 / −0.03 | 5.8 / 6.4 |
| MP2 | +7.12 / +8.65 | +4.11 / +4.87 | +1.15 / +1.41 | +0.29 / +0.37 | 3.4 / 5.3 |
| HF | +42.87 / +46.25 | +29.03 / +29.60 | +9.86 / +9.87 | +2.76 / +2.76 | 9.4 / 9.4 |

**generic**

| baseline | 5.8 Å | 7.0 Å | 10.4 Å | 16.0 Å | reach (Å) |
|---|---|---|---|---|---|
| revPBE-D3(0) | −11.41 / −19.68 | −10.99 / −12.16 | −3.88 / −3.91 | −1.09 / −1.10 | 7.0 / 7.0 |
| PBE-D3(0) | −7.74 / −16.58 | −9.07 / −10.09 | −3.19 / −3.22 | −0.90 / −0.90 | 4.8 / 7.0 |
| PBE0-D3(0) | +13.08 / +8.49 | +4.91 / +4.35 | +1.33 / +1.30 | +0.36 / +0.36 | 5.8 / 5.3 |
| r2SCAN-D3(BJ) | +6.59 / +0.41 | +1.38 / +0.71 | +0.24 / +0.21 | +0.06 / +0.05 | 5.3 / 4.4 |
| PBE | −25.26 / −34.09 | −14.53 / −15.55 | −3.67 / −3.71 | −0.93 / −0.94 | 7.7 / 7.7 |
| HF | +42.84 / +43.56 | +29.55 / +29.50 | +10.43 / +10.40 | +3.00 / +3.00 | 10.4 / 10.4 |

### 2.4 Exploratory: short-range residual size against long-range locality

The rms of Δ over R_com ≤ 3.4 Å (2–3 points per orientation, so indicative only) is uncorrelated with the
tail ranking: Spearman −0.05 (hbond), −0.45 (dipnull), 0.08 (generic).

- In hbond the smallest short-range residuals belong to MP2 (0.015 kcal/mol) and revPBE-D3(BJ) (0.040).
  revPBE-D3(BJ) has one of the *longest*-reaching tails.
- r2SCAN-D3(BJ) has one of the larger short-range residuals (0.57 kcal/mol) and by far the most local tail.

A baseline chosen for a small Δ is not thereby chosen for a local Δ. This is the dimer-level version of
"a better baseline can make Δ-learning worse".

## 3. What this means for the project

1. **The EFT statement about Δ is quantitatively right for the water dimer.** Δ = exponential contact
   (λ ≈ 0.4–0.5 Å) + a tail whose coefficients are differences of monomer properties. The tail takes over
   at 6–7 Å.
2. **For D3-corrected baselines the reach of Δ is set by the dipole mismatch** — a single monomer number, cheap
   to compute and tabulated for many functionals. r2SCAN-D3 is local because r2SCAN reproduces the CCSD(T)
   dipole of water, not because its Δ is small.
3. **Choosing a baseline should use the long-range mismatch**, which is independent of the short-range
   residual.
4. **For perturbative baselines the matching is order-by-order** (§2.1). This is a small but real point that
   standard Δ-learning practice does not account for.

## 4. Fixes before Stage 2 and the aVTZ run

- **Electrostatics:** add rank-5 moments (or distributed multipoles), so orientations with vanishing low
  orders are covered; re-register H0 with an order-aware tolerance.
- **MP2:** use the linearised coefficients.
- **CCSD(T) dispersion:** replace the static-scaled TDHF estimate with LR-CCSD α(iω) (Psi4, Dalton or CFOUR —
  the Phase 2 plan already lists these), so P1′ needs no matched coefficient at all; or match f per
  orientation.
- **P1 start:** begin at the distance where the predicted contact part, extrapolated with λ = 0.5 Å from
  5–6 Å, drops below 10 % of the tail, instead of a fixed 7 Å.
- **Stage 2 (trimers)** tests the three-body Δ through Δα. **Stage 3** (cluster Δ-model cutoff sweep) is
  where H-d and the dielectric consequence of the dipolar mismatch get tested; that is also where the GPU is
  useful.
