"""Stage 0b: frequency-dependent polarisabilities α(iω) for the dispersion channel.

* UCHF α(iω) (frozen core)  -> the dispersion that supermolecular MP2 contains between
  non-overlapping monomers is exactly Casimir-Polder with uncoupled-HF propagators.
* TDHF/RPA α(iω): all-electron (static limit checked against finite-field HF) and frozen-core
  (frequency shape for the target estimate).
* Target estimate: α_CC(iω) ≈ s · α_TDHF,fc(iω) with s = ᾱ_CC(0) / ᾱ_TDHF,fc(0), where ᾱ_CC(0)
  is the finite-field CCSD(T) static polarisability from stage0_monomer (static-scaled TDHF).

Closed shell: α(iω) = 4 dᵀ [(A+B) + ω²(A−B)⁻¹]⁻¹ d,
  A+B = Δ + 4(ia|jb) − (ij|ab) − (ib|ja),   A−B = Δ − (ij|ab) + (ib|ja).

Usage: python stage0_response.py --basis aug-cc-pvdz
"""
import argparse, json
import numpy as np
from pyscf import lib, scf, ao2mo

from common import SYMBOLS, water_body
from qm import build_mol
import multipole as mp


def response_matrices(mf, ncore):
    mo, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    o = np.where(occ > 0)[0][ncore:]
    v = np.where(occ == 0)[0]
    Co, Cv = mo[:, o], mo[:, v]
    no, nv = len(o), len(v)
    mol = mf.mol
    iajb = ao2mo.general(mol, (Co, Cv, Co, Cv), compact=False).reshape(no, nv, no, nv)
    ijab = ao2mo.general(mol, (Co, Co, Cv, Cv), compact=False).reshape(no, no, nv, nv)
    ibja = iajb.transpose(0, 3, 2, 1)                       # (ib|ja) indexed [i,a,j,b]
    ijab_r = ijab.transpose(0, 2, 1, 3)                     # (ij|ab) indexed [i,a,j,b]
    delta = (e[v][None, :] - e[o][:, None]).reshape(-1)
    n = no * nv
    ApB = np.diag(delta) + (4 * iajb - ijab_r - ibja).reshape(n, n)
    AmB = np.diag(delta) + (-ijab_r + ibja).reshape(n, n)
    mol.set_common_orig((0.0, 0.0, 0.0))
    r = mol.intor('int1e_r')
    d = np.einsum('xpq,pi,qa->xia', r, Co, Cv).reshape(3, n)
    return ApB, AmB, delta, d


def alpha_iw(ApB, AmB, d, w):
    AmB_inv = np.linalg.inv(AmB)
    out = np.empty((len(w), 3, 3))
    for k, wk in enumerate(w):
        M = ApB + wk * wk * AmB_inv
        out[k] = 4 * d @ np.linalg.solve(M, d.T)
    return out


def alpha_uchf(delta, d, w):
    out = np.empty((len(w), 3, 3))
    for k, wk in enumerate(w):
        f = delta / (delta**2 + wk * wk)
        out[k] = 4 * (d * f) @ d.T
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--nfreq', type=int, default=32)
    args = ap.parse_args()
    lib.num_threads(args.threads)

    mol = build_mol(SYMBOLS, water_body(), args.basis)
    mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
    w, wt = mp.freq_grid(args.nfreq)

    s0 = json.load(open(f'data/stage0_{args.basis}.json'))
    alpha_cc0 = np.array(s0['results']['ccsd(t)']['alpha'])
    alpha_hf_ff = np.array(s0['results']['hf']['alpha'])

    ApB, AmB, delta, d = response_matrices(mf, ncore=0)
    a_tdhf_all = alpha_iw(ApB, AmB, d, np.r_[0.0, w])
    ApBf, AmBf, deltaf, df = response_matrices(mf, ncore=1)
    a_tdhf_fc = alpha_iw(ApBf, AmBf, df, np.r_[0.0, w])
    a_uchf_fc = alpha_uchf(deltaf, df, np.r_[0.0, w])

    s = np.trace(alpha_cc0) / np.trace(a_tdhf_fc[0])
    a_cc_est = s * a_tdhf_fc[1:]

    c6 = {
        'tdhf_all': mp.c6_iso(a_tdhf_all[1:], a_tdhf_all[1:], wt),
        'tdhf_fc': mp.c6_iso(a_tdhf_fc[1:], a_tdhf_fc[1:], wt),
        'uchf_fc (MP2 dispersion)': mp.c6_iso(a_uchf_fc[1:], a_uchf_fc[1:], wt),
        'ccsd(t) static-scaled TDHF (estimate)': mp.c6_iso(a_cc_est, a_cc_est, wt),
    }
    print('static alpha  TDHF(all e-) vs finite-field HF:')
    print('  ', np.round(np.diag(a_tdhf_all[0]), 5), np.round(np.diag(alpha_hf_ff), 5))
    print('scale factor s =', round(float(s), 5))
    for k, v in c6.items():
        print(f'C6 {k:40s} {v:8.3f} au')

    out = {'basis': args.basis, 'w': w.tolist(), 'wt': wt.tolist(),
           'alpha_static_tdhf_all': a_tdhf_all[0].tolist(),
           'alpha_static_hf_finite_field': alpha_hf_ff.tolist(),
           'scale_cc_over_tdhf_fc': float(s),
           'alpha_iw': {'uchf_fc': a_uchf_fc[1:].tolist(), 'tdhf_fc': a_tdhf_fc[1:].tolist(),
                        'ccsd(t)_est': a_cc_est.tolist()},
           'c6_iso': c6}
    with open(f'data/stage0b_{args.basis}.json', 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
