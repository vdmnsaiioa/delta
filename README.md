# delta — how local is the DFT → CCSD(T) correction?

Δ-learning to coupled-cluster accuracy (a cheap baseline plus a learned correction Δ = E_CCSD(T) − E_baseline)
rests on Δ being short-ranged. This project treats that as an effective-field-theory question:

  Δ = Δ_contact + Σ_p ΔC_p K_p(R),

a short-ranged contact part plus long-range tails whose coefficients ΔC_p are *differences of monomer
properties* between target and baseline (dipole, quadrupole, …, polarisability, C₆). If that holds, the reach
of Δ, the cutoff a Δ-model needs, and the baseline that makes Δ most local can be predicted before any training.

Background and plan: `docs/literature-review.md`. Pre-registered predictions: `docs/stage1-preregistration.md`.
Results: `docs/stage1-results.md`.

## Status

**Stage 0 (monomer properties) and Stage 1 (water dimers, aug-cc-pVDZ) are done.**

- Beyond about 7 Å, Δ equals the tail predicted from monomer properties alone: to 0.01–0.03 cal/mol at 10–16 Å
  for 13 baselines.
- The contact part decays exponentially, with λ ≈ 0.4–0.5 Å.
- The reach of Δ is set by the dipole mismatch. r2SCAN-D3(BJ), whose water dipole equals CCSD(T)'s, has the
  most local Δ: below 0.01 kcal/mol beyond 4.4–5.3 Å, against about 7 Å for (rev)PBE-D3.
- The baseline ranking is reproduced (Spearman 0.98), and it is unrelated to the size of the short-range
  residual.

Known issues, from `docs/stage1-results.md` §4:

- [ ] Rank-5 moments or distributed multipoles. The rank-4 single-site expansion is too short when the R⁻³ and
      R⁻⁴ terms vanish by symmetry (the `dipnull` orientation).
- [ ] Linearised long-range coefficients for MP2 (finite-order methods do not factorise).
- [ ] LR-CCSD α(iω) for the target dispersion, replacing the static-scaled TDHF estimate.
- [ ] Test start distance from the measured contact decay instead of a fixed 7 Å.

**Next:**

- density-corrected baseline test (HF-r2SCAN);
- Stage 2: trimers, the three-body Δ;
- aVTZ confirmation (Niflheim);
- Stage 3: Δ-model cutoff sweep and liquid observables (needs the GPU).

## Layout

| path | what |
|---|---|
| `common.py` | geometry, the three dimer orientations, R grid, methods, D3 variants |
| `qm.py` | PySCF drivers with tight thresholds; D3 interaction energies |
| `multipole.py` | Cartesian multipole electrostatics, fields, first-order induction, Casimir–Polder dispersion |
| `stage0_monomer.py` | finite-field relaxed multipoles (rank 1–4) and static α for all methods |
| `stage0_response.py` | UCHF / TDHF α(iω), C₆, static-scaled CCSD(T) estimate |
| `predict.py`, `summarize.py` | predicted Δ tails, reach, liquid estimates; markdown tables |
| `stage1_dimer.py` | counterpoise E_int for all methods at one dimer point (`--list` for the 63 tasks) |
| `analyze_stage1.py` | the registered checks (H0, G, P1, P1′, P2, P3, P4) and figures |
| `run_stage1_local.sh`, `slurm/stage1_array.sh` | serial local run; Niflheim job array (aVTZ, minimal resources) |
| `tests/` | multipole machinery against exact point-charge sums (`python -m pytest -q tests`) |
| `data/` | Stage 0 properties, predictions, Stage 1 points (aVDZ), analysis report |
| `figs/` | Stage 1 figures |

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests
python stage0_monomer.py --basis aug-cc-pvdz      # ~9 min on 2 cores
python stage0_response.py --basis aug-cc-pvdz
python predict.py --basis aug-cc-pvdz && python summarize.py aug-cc-pvdz
./run_stage1_local.sh                             # 63 points, ~1.8 h on 2 cores
python analyze_stage1.py --basis aug-cc-pvdz --plots
```

All calculations run on CPU. The GPU enters only in Stage 3 (Δ-model training and MD).
