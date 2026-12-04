"""Stage 0: monomer properties by finite perturbation, for every method.

For a one-electron operator o(r) added to the core Hamiltonian with strength λ,
dE/dλ = ∫ n(r) o(r) dr for the *relaxed* density of each method (orbital relaxation included,
because the SCF is re-solved at every λ). Primitive moments of the total charge distribution about
the COM are then M = Σ_A Z_A R_A^{⊗n} − dE/dλ. The static polarisability is α_ii = −d²E/dF_i².
Derivatives use five-point (Richardson) stencils; the three-point estimate is stored as an error bar.

Only C2v-allowed components are computed (plane yz, C2 axis z: odd powers of x or y vanish).

Usage: python stage0_monomer.py --basis aug-cc-pvdz [--methods hf,mp2,...] [--threads 2]
"""
import argparse, itertools, json, os, time
import numpy as np
from pyscf import lib

from common import SYMBOLS, water_body, ALL_METHODS, ANG2BOHR, DFT_GRID_LEVEL
from qm import build_mol, run_methods

STEPS = {1: 2e-3, 2: 1e-3, 3: 1e-4, 4: 1e-5}
INTOR = {1: 'int1e_r', 2: 'int1e_rr', 3: 'int1e_rrr', 4: 'int1e_rrrr'}


def allowed(idx):
    return idx.count(0) % 2 == 0 and idx.count(1) % 2 == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--methods', default=','.join(ALL_METHODS))
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    lib.num_threads(args.threads)
    methods = args.methods.split(',')
    out = args.out or f'data/stage0_{args.basis}.json'

    xyz = water_body()
    mol = build_mol(SYMBOLS, xyz, args.basis)
    mol.set_common_orig((0.0, 0.0, 0.0))           # COM is the origin
    Z = mol.atom_charges().astype(float)
    Rb = mol.atom_coords()                           # bohr

    t0 = time.time()
    E0 = run_methods(mol, methods)
    calls = 1

    def energies(op, lam):
        nonlocal calls
        calls += 1
        return run_methods(mol, methods, hpert=lam * op)

    res = {m: {'E0': E0[m], 'moments': {}, 'moments_3pt': {}, 'alpha': np.zeros((3, 3)),
               'alpha_3pt': np.zeros((3, 3))} for m in methods}

    for n in (1, 2, 3, 4):
        ints = mol.intor(INTOR[n]).reshape((3,) * n + (mol.nao, mol.nao))
        h = STEPS[n]
        Mn = {m: np.zeros((3,) * n) for m in methods}
        Mn3 = {m: np.zeros((3,) * n) for m in methods}
        for idx in itertools.combinations_with_replacement(range(3), n):
            if not allowed(idx):
                continue
            op = ints[idx]
            Ep, Em = energies(op, h), energies(op, -h)
            E2p, E2m = energies(op, 2 * h), energies(op, -2 * h)
            Mnuc = float(np.sum(Z * np.prod(Rb[:, list(idx)], axis=1)))
            for m in methods:
                d5 = (8 * (Ep[m] - Em[m]) - (E2p[m] - E2m[m])) / (12 * h)
                d3 = (Ep[m] - Em[m]) / (2 * h)
                for perm in set(itertools.permutations(idx)):
                    Mn[m][perm] = Mnuc - d5
                    Mn3[m][perm] = Mnuc - d3
                if n == 1:                           # same calculations give alpha_ii
                    i = idx[0]
                    a5 = -(-E2p[m] + 16 * Ep[m] - 30 * E0[m] + 16 * Em[m] - E2m[m]) / (12 * h * h)
                    a3 = -(Ep[m] - 2 * E0[m] + Em[m]) / (h * h)
                    res[m]['alpha'][i, i] = a5
                    res[m]['alpha_3pt'][i, i] = a3
            print(f'  order {n} {idx} done  ({time.time() - t0:.0f} s)', flush=True)
        for m in methods:
            res[m]['moments'][n] = Mn[m]
            res[m]['moments_3pt'][n] = Mn3[m]

    # dipole-direction polarisabilities need fields along x and y as well (allowed() drops them
    # for the moments, which vanish by symmetry, but alpha_xx and alpha_yy do not)
    ints = mol.intor('int1e_r')
    h = STEPS[1]
    for i in (0, 1):
        op = ints[i]
        Ep, Em = energies(op, h), energies(op, -h)
        E2p, E2m = energies(op, 2 * h), energies(op, -2 * h)
        for m in methods:
            res[m]['alpha'][i, i] = -(-E2p[m] + 16 * Ep[m] - 30 * E0[m] + 16 * Em[m] - E2m[m]) / (12 * h * h)
            res[m]['alpha_3pt'][i, i] = -(Ep[m] - 2 * E0[m] + Em[m]) / (h * h)

    # analytic (unrelaxed = relaxed for SCF methods) moments of the SCF densities, as a check
    from pyscf import scf, dft
    checks = {}
    for m in [x for x in methods if x in ('hf', 'pbe', 'revpbe', 'r2scan', 'pbe0')]:
        mf = scf.RHF(mol) if m == 'hf' else dft.RKS(mol)
        if m != 'hf':
            mf.xc = m
            mf.grids.level = DFT_GRID_LEVEL.get(m, 5)     # same grid as the finite-field runs
        mf.conv_tol = 1e-12
        mf.kernel()
        dm = mf.make_rdm1()
        chk = {}
        for n in (1, 2):
            ints_n = mol.intor(INTOR[n]).reshape((3,) * n + (mol.nao, mol.nao))
            el = np.einsum('...pq,qp->...', ints_n, dm)
            nuc = np.zeros((3,) * n)
            for idx in itertools.product(range(3), repeat=n):
                nuc[idx] = np.sum(Z * np.prod(Rb[:, list(idx)], axis=1))
            chk[n] = (nuc - el).tolist()
        checks[m] = chk

    payload = {
        'basis': args.basis, 'methods': methods, 'symbols': SYMBOLS,
        'xyz_ang': xyz.tolist(), 'steps': STEPS, 'n_calls': calls,
        'wall_s': time.time() - t0,
        'results': {m: {'E0': r['E0'],
                        'moments': {str(k): v.tolist() for k, v in r['moments'].items()},
                        'moments_3pt': {str(k): v.tolist() for k, v in r['moments_3pt'].items()},
                        'alpha': r['alpha'].tolist(), 'alpha_3pt': r['alpha_3pt'].tolist()}
                    for m, r in res.items()},
        'analytic_scf_moments': checks,
    }
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w') as f:
        json.dump(payload, f, indent=1)
    print(f'wrote {out}: {calls} energy calls, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
