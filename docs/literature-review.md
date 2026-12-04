# Δ-learning DFT → CCSD(T) through the EFT lens: literature review and the point of attack

*2 Dec 2026. Scoping for the separate project raised on 28 Nov (does the EFT idea apply to the DFT → CC
correction?). Read against `multiscale-eft-proposal.md` §0–§2 (the dictionary), `effective-action-ir-sector.md`
(R1 and R6: the split scale as a redundancy, and the contact/response degeneracy), `power-counting-kappa-lepage.md`
Lemma 4.0 (counterterm absorption) and `long-range-models-survey.md` §8 (Family H). Marks on each reference:
✔ = the paper's page or full text was read for this note; ~ = from search-result snippets or abstracts only,
verify before citing. Two arXiv papers could not be fetched because arXiv rate-limited the requests
(Gameel et al. 2609.28782 and the SCME + MACE paper 2612.00567); they are marked ~.*

---

## 0. Verdict

There is a point to tackle, and it is not "Δ-learning again". The condensed-phase community now routinely
reaches CCSD(T) by training a *short-range* Δ-model on gas-phase clusters on top of a periodic DFT baseline
(water: cutoffs of 4 Å, cluster radii of 5.5 Å). The locality of Δ is the load-bearing assumption of the whole
approach, and it is justified only empirically, by watching observables converge as the cluster radius grows.
Nobody predicts that radius, nobody says what Δ contains beyond it, and the choice of baseline is made by the
size of the residual ("r2SCAN because Δ is smallest"). The authors themselves say the method "relies on the
DFT baseline for long-range behavior" and guess that MP2 or RPA baselines might work better because they are
"closer to CCSD(T) at long range". That guess is an EFT statement made informally. The EFT turns it into a theory:

- Δ = Δ_contact + Σ_p ΔC_p K_p, where the ΔC_p are *differences of fragment observables* (dipole, quadrupole,
  polarisability, C₆) between target and baseline;
- these ΔC_p are already tabulated for hundreds of molecules and dozens of functionals (Hait & Head-Gordon;
  Wilkins et al.), and are cheap to compute for one more;
- so the cutoff and cluster radius a Δ-model needs, and which baseline makes Δ most local, can be *predicted
  before any training*.

Recommended project (§5): **a power-counting theory of Δ-locality, with baseline selection as its first
application**, piloted on water on CPU. Follow-on (§4 B): Δ-models on long-range baselines are CCSD(T) in the
UV and DFT in the IR unless Δ carries its own matched sources; that one overlaps the main programme.

---

## 1. What the field does now

### 1.1 Molecular Δ-ML

- **Ramakrishnan et al.**, JCTC 11, 2087 (2015) ~ — the original Δ-ML.
- **Bowman, Nandi, Qu and co-workers** — PIP fits of V_LL plus a small PIP fit of ΔV_CC−LL; the stated
  rationale is that the difference "is usually not as strongly varying" as V_LL, so few CCSD(T) energies suffice
  (arXiv 2011.11601 ~; ethanol with PBE, M06, M06-2X, PBE0+MBD, JCTC 20, 8807 (2024) ✔ abstract; 4-body CCSD(T)
  correction to MB-pol, arXiv 2206.04254 ~; linear alkanes, JPCL 2025 ~).
- **Bogojeski et al.**, Nat. Commun. (2020) ✔ abstract — Δ-DFT: CC energies from DFT densities.
- **MOB-ML** (Welborn, Cheng, Miller) — the per-heavy-atom error transfers from QM7b-T to GDB-13-T
  (arXiv 1901.03309 ~). This is the only size-transfer statement found for molecular Δ, and it is about
  per-atom errors on molecules of similar local chemistry, not about the reach of Δ.

None of these asks how far Δ reaches; the molecules are small enough that the question does not arise.

### 1.2 Cluster-to-bulk Δ for condensed phases — where locality is load-bearing

| paper | baseline → target | Δ-model | training clusters | how locality is justified | what is said about long range |
|---|---|---|---|---|---|
| Daru, Forbert, Behler, Marx, PRL 129, 226001 (2022) ✔ abstract | cluster CC → periodic HDNNP; two-step Δ via DLPNO-MP2 → DLPNO-CCSD(T) (as described by Mészáros et al.) | HDNNP | finite clusters | transferability to bulk shown on observables | — |
| Mészáros, Szabó, Daru, JCTC 21, 5372 (2025) ✔ | SCAN → CC, with MB-SCAN and MB-pol as surrogates | ACE, **4.0 Å**, body order 3, energies only | 1000 × (H₂O)₁₅ (vs (H₂O)₆₄ before) | Δ-force error on the central molecule converges faster with cluster size than the total-force error | total-force error attributed to "long-range electrostatic interactions"; Δ attributed to "short-range exchange and correlation"; Δ's own tail not tested |
| O'Neill et al. (Michaelides group), 2025, PMC12659020 / arXiv 2508.13391 ✔ | revPBE-D3, PBE-D3, r2SCAN → CCSD(T); **r2SCAN chosen because its Δ is smallest** | MACE, **4 Å**, 64 channels | radii 2.5–7.5 Å; **5.5 Å (~23 waters) needed** to converge density, diffusion and the RDF | convergence of observables with radius only; "assumes that the condensed-phase properties can be learned in the limit of large cluster sizes" | Δ "relies on the DFT baseline for long-range behavior"; the lack of long-range electrostatics limits interfaces; MP2 or RPA baselines suggested as closer to CCSD(T) at long range |
| O'Neill, Shi, Baldwin, Bartók, Pickard, Michaelides, Csányi, Berkelbach, arXiv 2605.28798 (2026) ✔ | FHI-aims → PySCF (reproducibility study) | 4 Å Δ, justification deferred to the paper above | same clusters | not tested | only the baseline's long-range model is compared (density 0.921 vs 0.920 g cm⁻³) |
| Gawkowski, Li, Shi, Kapil, arXiv 2509.16601 (2025) ✔ | MACE-MP-0 (PBE) → MACE-OFF23 (ωB97M-D3(BJ)) as proxies, ice Ih | ACE | 4.0, 4.5, 6.0 Å clusters | larger clusters did *not* systematically improve the models | not analysed; with forces, Δ-learning was the least robust strategy; NPT is much harder than NVT |
| Chen, Lee, Ye, Berkelbach, Reichman, Markland, JCTC 2023 ✔ abstract | periodic AFQMC, CCSD, CCSD(T) via transfer learning | — | ≤ 200 periodic energies, 16-water boxes | avoids cluster-to-bulk, at the price of a very small box | — |
| Zaverkin et al., arXiv 2312.01414 ~ | DFT clusters → bulk | — | clusters | — | cluster-trained density depends strongly on the functional (BLYP-D3 1.12, revPBE-D3 1.02 g cm⁻³) |

**Common thread.** Locality of Δ is asserted and checked a posteriori by convergence with cluster radius. The
radius is not predicted, Δ's content beyond the cutoff is never measured, and baselines are ranked by residual
size. The Kapil-group result (bigger clusters do not systematically help) and the Michaelides-group result
(5.5 Å needed) are not obviously consistent with each other, and nothing in the literature explains either.

### 1.3 Baselines that carry long-range physics

- **Tu & Rowley**, J. Chem. Phys., doi 10.1063/5.0342595 ~: DFTB3 baseline → PBE0/aug-cc-pVTZ; DFTB3's
  electrostatics "partially correct the long-range behavior of local descriptor MLIPs outside of their
  predetermined cutoff", MAE 0.098 → 0.019 kcal/mol.
- **Ikeda et al.**, arXiv 2508.14306 (2025) ~: dispersion-corrected tight-binding baseline + a local Δ-MTP on
  molecular fragments reaches CCSD(T) for vdW-dominated periodic systems.
- **SCME + MACE**, arXiv 2612.00567 (Dec 2026) ~: polarisable physics baseline (permanent electrostatics and
  self-consistent induction, no dispersion); residual long-range errors about an order of magnitude below a
  purely local model; the authors note an explicit dispersion term is needed for the tail beyond the ML cutoff.
- **Gameel et al.**, arXiv 2609.28782 (Sep 2026) ~: residual scale is not learnability; a better baseline can
  make Δ-learning worse; "baseline complementarity" (they cite Tu & Rowley).

**Common thread.** Empirical evidence that *what the baseline does at long range* decides whether a local Δ
works, and that residual size is the wrong criterion. No theory says which property of the baseline matters.

---

## 2. The structure of the DFT → CC error

### 2.1 In body order

- **Gillan, Alfè, Bartók, Csányi**, JCP 139, 244504 (2013) ✔ abstract: after GAP correction of the 1-body and
  2-body errors of PBE and BLYP, "substantial beyond-2-body errors remain", with completely different character
  for the two functionals. Alfè et al., JCP 141, 014104 (2014) ~: the beyond-2-body errors in the liquid are
  closely related to those of clusters. Perspective: Gillan, Alfè, Michaelides, JCP 144, 130901 (2016) ✔.
- **Dasgupta, Lambros, Perdew, Paesani**, Nat. Commun. 12, 6359 (2021) ✔: density-corrected SCAN reaches
  CCSD(T) for water; SCAN's self-interaction error affects mainly the 2-body term; MB-SCAN(DC) reproduces the
  liquid.
- **Generalized MB-DFT** (Lambros et al., JCTC 2021 ~; Palos et al. review ✔): "all parameters are obtained
  from the desired DFA" — CM5 charges, XDM atomic polarisabilities, XDM C₆. The many-body community already
  treats each functional's long-range sector as its own set of coefficients; it has not drawn the
  consequence for Δ-learning.

### 2.2 Δ's long-range coefficients are already tabulated

These are the matching data for the IR sector of Δ.

- **Dipoles** — Hait & Head-Gordon, JCTC 2018 (arXiv 1709.05075) ✔: regularized RMS errors against
  CCSD(T)/CBS: PBE 11.89 %, SCAN 8.44 %, best meta-GGA (mBEEF) 7.56 %, hybrids 5–6 % (B3LYP 6.98 %), double
  hybrids 3.6–4.5 %, CCSD 3.95 %. H₂O benchmark 1.8601 D.
- **Static polarisabilities** — Hait & Head-Gordon, PCCP 2018 ✔: RMS relative error (mean relative error):
  PBE 10.11 % (+7.91 %), SCAN 5.31 % (+4.79 %), PBE0 4.29 % (+2.84 %), B3LYP 6.24 % (+4.18 %), double hybrids
  2.5–3.8 %. Most functionals overestimate, attributed to self-interaction error. H₂O benchmark 1.409 Å³.
- **Wilkins, Grisafi, Yang, Lao, DiStasio, Ceriotti**, PNAS 116, 3401 (2019) ✔: LR-CCSD polarisabilities of
  7,211 molecules; ML of α, and of Δ(CCSD − DFT) α, transferring to 52 larger molecules including conjugated
  systems; atom-centred decomposition "offers some insight into the shortcomings of DFT".

So across these sets, semilocal functionals overestimate α by roughly 5–8 % on average and miss dipoles by
roughly 8–12 % (regularized RMS). The water-specific values for the baselines in use (revPBE, r2SCAN) are not
in the abstracts read here; computing them is Stage 0 of §5.2. In the EFT both enter Δ at fixed powers of R,
with no fitting.

### 2.3 The target's own long-range sector

- **Masios, Irmler, Schäfer, Grüneis**, PRL 131, 186401 (2023) ✔: CCSD(T) has an infrared catastrophe for
  zero-gap systems; (cT) fixes it.
- **Schäfer et al.**, arXiv 2407.01442 ✔ snippet: CCSD(T) over-correlates large polarisable molecules (the
  parallel-displaced coronene dimer); (cT) resolves the CCSD(T)/DMC discrepancy.

A Δ trained on small clusters cannot see the target's own long-range error. The EFT answer is to match the
long-range coefficients to observables (α(iω), C₆), not to CCSD(T) energies of large systems.

---

## 3. Has anyone applied EFT or power counting to Δ?

No. Searches combining effective field theory, power counting or Wilson coefficients with Δ-learning,
DFT-to-CC corrections or cluster-to-bulk transfer returned nothing. The closest work:

1. MB-pol and MB-DFT: physics long-range sector plus learned short-range terms in *body order*, with
   coefficients per functional;
2. the long-range-baseline papers of §1.3;
3. learned dispersion corrections — Proppe, Gugler, Reiher, JCTC 15, 6046 (2019) ✔ (D3-GP: Gaussian-process
   correction of D3 against DLPNO-CCSD(T) and CCSD(T) dimer data).

None writes the decomposition, predicts the cutoff or cluster radius, or ranks baselines by their long-range
mismatch.

---

## 4. Candidate points of attack

| | claim | novelty | cost (CPU-first) | main risk |
|---|---|---|---|---|
| **A** | A power-counting theory of Δ-locality: the reach of Δ and the cutoff a local Δ-model needs follow from ΔC_p (fragment-property differences); baselines should be ranked by long-range mismatch, not residual size | high — no theory exists; the practice is empirical | low: monomer properties, dimer/trimer curves, small Δ-models | for water on D3 baselines the tails may be small; the paper must show where it matters (§5) |
| **B** | "CC in the UV, DFT in the IR": a Δ-model on a long-range baseline (LES, Ewald, SCME) inherits the baseline's dipoles, polarisabilities, Born charges and ε_∞; Δ must carry its own sources matched to CC response | high, and topical as long-range MLIPs spread | medium: needs a long-range baseline and condensed-phase MD | overlaps the main "electrostatics correct by construction" paper — may be better as a section there |
| **C** | Body-order versus distance locality: the EFT predicts which beyond-2-body Δ terms are long-range (induction through Δα) and which are contact | medium — the MB-DFT community covers much of it | low | incremental |
| **D** | The target's long-range sector: Δ trained on clusters inherits CCSD(T)'s over-correlation in large polarisable systems; matching to α(iω)/C₆ sidesteps it | medium–high | high (large-system CC to show it) | expensive; niche |
| **E** | Boundary cases where Δ cannot be local: delocalisation error (polyenes, spurious fractional charge on separated fragments → a 1/R term in Δ that neither theory's physics has) | medium | low–medium | a demonstration more than a programme |

---

## 5. Recommended: A, with B as the follow-on

### 5.1 Claims, each registrable before data

- **A1 — decomposition.** Δ(config) = Δ_contact + Σ_p ΔC_p K_p(R). For water on a semilocal baseline the
  candidates are R⁻³ (∝ μ_CC² − μ_base²), R⁻⁴ (dipole–quadrupole), R⁻⁵ (quadrupole–quadrupole) and R⁻⁶
  (−C₆^CC + C₆^base, plus induction through Δα and Δμ). The coefficients come from monomer properties; nothing
  is fitted.
- **A2 — zero-parameter tail.** Water-dimer Δ beyond the contact region is reproduced from monomer
  properties of both levels, orientation by orientation.
- **A3 — convergence law.** For a uniform fluid of density ρ, a local Δ-model with cutoff r_c misses, per
  molecule, about Σ_{p>3} 2πρ ΔC̄_p r_c^{3−p}/(p − 3) (orientation-averaged coefficients). The p = 3 sector
  averages out of the mean energy of an isotropic liquid but not out of orientational correlations, so it
  appears in dielectric and boundary-condition-dependent quantities rather than in energy per molecule. This
  is the prediction for which observables are sensitive (density through p ≥ 6; dielectric response through
  p = 3).
- **A4 — baseline ranking.** Local Δ-learnability ranks with the long-range mismatch of the slow channels
  (|Δμ|, |Δα|, |ΔC₆|), not with the residual RMS. Concrete predictions for the three baselines O'Neill et al.
  compared (revPBE-D3, PBE-D3, r2SCAN), plus PBE without D3, PBE0-D3 and MP2. This also gives a mechanism
  for Gameel et al.'s "better baseline, worse Δ" and for Tu & Rowley's DFTB3 result.
- **A5 — failure domain.** Charged solutes (charge–dipole terms in Δ), delocalisation error (a spurious R⁻¹
  in Δ from fractional charge on separated fragments) and baselines without dispersion. Here Δ is predicted
  to be non-local whatever the cutoff.

### 5.2 Pilot, CPU only and no cluster jobs at first

- **Stage 0 — monomer properties (hours).** Finite-field CCSD(T)/aug-cc-pVTZ dipole, quadrupole and static
  polarisability of H₂O, and the same for each baseline; C₆ from DOSD (target) and D3 (baselines with D3).
  Write the predicted tail coefficients per baseline into a pre-registration.
- **Stage 1 — dimer curves (estimate: about a day of CPU on one node at aVTZ; minutes at aVDZ for a first pass).**
  Two or three orientations, R_OO 2.6–12 Å, about 25 points each, CCSD(T) with counterpoise plus every
  baseline. Read off where Δ becomes tail-dominated (a "Δ-locality length" per baseline) and compare with the
  prediction and with the 4 Å and 5.5 Å values in use. The Phase 2 precision protocol
  (`phase2-reference-data.md` §4–5) carries over unchanged.
- **Stage 2 — trimers.** The 3-body Δ: induction through Δα against contact.
- **Stage 3 — Δ-model cutoff sweep.** Small local Δ-models with cutoffs 3–7 Å per baseline, on public cluster
  data if released (check the O'Neill et al. and Daru-group data), trained on CPU with the harness. The
  convergence curves are predicted before training (A3, A4).
- **Optional rehearsal with no quantum chemistry.** MBX surrogates: MB-pol as the "target" and an MB-DFT model
  whose long-range parameters are functional-specific as the "baseline". The exact bulk Δ is then computable
  at any size. First check which MB-DFT models MBX ships.

### 5.3 What would make it a paper

1. **The theory:** the reach of Δ is set by ΔC_p, a handful of fragment-property differences.
2. **The test:** a zero-parameter tail prediction, and a convergence law across at least four baselines.
3. **The rule:** choose the baseline by long-range mismatch, fix the tail with monomer-level CC response
   (cheap), and set the cluster radius from the formula instead of by trial.

**Honest caveat.** For water on D3 baselines the tail energies are small, so the paper has to show either an
observable that is sensitive (density through ΔC₆, dielectric response through Δμ) or systems where Δ is
large: ionic solutions, baselines without D3, polar organics.

### 5.4 Relation to the main programme

B is the same architecture as the "electrostatics correct by construction" programme (`programme-plan.md`),
with the sources learned as Δ-sources against a baseline. It could be a section of that paper rather than a
separate one. A stands on its own and shares only tooling: the Phase 2 precision protocol, Theorem 3's
selection rules, and the harness.

---

## 6. Sources

- Mészáros, Szabó, Daru — short-range Δ-ML: https://arxiv.org/html/2502.16930v1 ; JCTC 21, 5372 (2025):
  https://lammps.org/abstracts/abstract.41177.html
- O'Neill et al. — Δ-learned CC water: https://pmc.ncbi.nlm.nih.gov/articles/PMC12659020/ ;
  https://arxiv.org/html/2508.13391v1
- O'Neill et al. — reproducibility of liquid water: https://arxiv.org/pdf/2605.28798
- Gawkowski, Li, Shi, Kapil — clusters-to-bulk: https://arxiv.org/html/2509.16601v1
- Daru, Forbert, Behler, Marx — CCMD: https://link.aps.org/doi/10.1103/PhysRevLett.129.226001
- Chen et al. — periodic CC transfer learning: https://par.nsf.gov/servlets/purl/10409434
- Zaverkin et al. — periodic properties from cluster data: https://arxiv.org/pdf/2312.01414
- Tu & Rowley — Δ-learning with a DFTB3 baseline:
  https://www.citedrive.com/en/discovery/%CE%B4-learning-for-transferable-machine-learning-interatomic-potentials/
- Ikeda et al. — CCSD(T) for vdW systems via Δ-learning: https://arxiv.org/abs/2508.14306v1
- SCME + MACE for water: https://arxiv.org/html/2612.00567
- Gameel et al. — mechanics of Δ-learning: https://arxiv.org/html/2609.28782
- Gillan, Alfè, Bartók, Csányi — many-body analysis: https://discovery.ucl.ac.uk/id/eprint/1421830/
- Gillan, Alfè, Michaelides — perspective: https://arxiv.org/pdf/1603.01990
- Dasgupta, Lambros, Perdew, Paesani — DC-SCAN: https://pmc.ncbi.nlm.nih.gov/articles/PMC8569147
- Palos et al. — MB-DFT review: https://par.nsf.gov/servlets/purl/10411827
- Hait & Head-Gordon — dipoles: https://ar5iv.labs.arxiv.org/html/1709.05075
- Hait & Head-Gordon — polarisabilities: https://pubs.rsc.org/en/content/getauthorversionpdf/C8CP03569E
- Wilkins et al. — CC polarisabilities and ML: https://pmc.ncbi.nlm.nih.gov/articles/PMC6397574
- Masios et al. — infrared catastrophe: https://arxiv.org/abs/2303.16957
- Schäfer et al. — CCSD(T) for large molecules: https://arxiv.org/pdf/2407.01442
- Proppe, Gugler, Reiher — D3-GP: https://arxiv.org/abs/1906.09342v1
- Bogojeski et al. — Δ-DFT: https://www.nature.com/articles/s41467-020-19093-1
- Nandi et al. — Δ-ML ethanol: https://pubs.acs.org/doi/10.1021/acs.jctc.4c00977
