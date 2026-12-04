"""Stage 1: counterpoise-corrected interaction energies of rigid water dimers, every method.

One run = one (orientation, R, basis) point; output is one JSON file, so points can be farmed out
as a job array and the run is restartable (existing outputs are skipped).

E_int(X) = E_AB(X) − E_A(X; AB basis) − E_B(X; AB basis), for X in hf, mp2, ccsd, ccsd(t) and the
DFT functionals (no dispersion). D3 interaction energies are stored separately for each variant,
so "functional-D3" baselines are E_int(functional) + E_int(D3).

Usage:
  python stage1_dimer.py --orientation hbond --R 4.4 --basis aug-cc-pvdz
  python stage1_dimer.py --orientation hbond --index 5 --basis aug-cc-pvdz     (index into grid)
  python stage1_dimer.py --list                                               (print the task list)
"""
import argparse, json, os, time
import numpy as np
from pyscf import lib

from common import (SYMBOLS, ORIENTATIONS, ALL_METHODS, D3_VARIANTS, dimer_xyz, grid_for,
                    min_distance)
from qm import build_mol, run_methods, d3_energy


def tasks():
    return [(o, R) for o in ORIENTATIONS for R in grid_for(o)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orientation')
    ap.add_argument('--R', type=float)
    ap.add_argument('--index', type=int, help='index into the global task list (job arrays)')
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--methods', default=','.join(ALL_METHODS))
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 2)))
    ap.add_argument('--outdir', default='data/stage1')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()

    if args.list:
        for i, (o, R) in enumerate(tasks()):
            print(i, o, R)
        print('total', len(tasks()))
        return
    if args.index is not None:
        orient, R = tasks()[args.index]
    else:
        orient, R = args.orientation, args.R

    lib.num_threads(args.threads)
    methods = args.methods.split(',')
    outdir = os.path.join(args.outdir, args.basis)
    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, f'{orient}_R{R:07.3f}.json')
    if os.path.exists(fn):
        print('exists, skipping', fn)
        return

    A, B = dimer_xyz(orient, R)
    syms = SYMBOLS + SYMBOLS
    xyz = np.vstack([A, B])
    t0 = time.time()
    E_AB = run_methods(build_mol(syms, xyz, args.basis), methods)
    E_A = run_methods(build_mol(syms, xyz, args.basis, ghost=[0, 0, 0, 1, 1, 1]), methods)
    E_B = run_methods(build_mol(syms, xyz, args.basis, ghost=[1, 1, 1, 0, 0, 0]), methods)
    e_int = {m: E_AB[m] - E_A[m] - E_B[m] for m in methods}

    d3 = {}
    for name, (_, d3xc, ver) in D3_VARIANTS.items():
        d3[name] = (d3_energy(syms, xyz, d3xc, ver) - d3_energy(SYMBOLS, A, d3xc, ver)
                    - d3_energy(SYMBOLS, B, d3xc, ver))

    payload = dict(orientation=orient, R_com_ang=R, basis=args.basis,
                   min_atom_dist_ang=min_distance(A, B), xyz_ang=xyz.tolist(),
                   E_int=e_int, E_int_d3=d3, E_AB=E_AB, E_A=E_A, E_B=E_B,
                   wall_s=time.time() - t0, threads=args.threads)
    with open(fn, 'w') as f:
        json.dump(payload, f, indent=1)
    print(f'wrote {fn} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
