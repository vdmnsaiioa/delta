"""Electronic-structure drivers (PySCF). Every energy is computed with tight thresholds, because
long-range interaction energies at 16 Å are ~1e-6 Eh and their differences ~1e-7 Eh."""
import numpy as np
from pyscf import gto, scf, dft, mp, cc
from pyscf.dispersion import dftd3

from common import DFT_GRID_LEVEL

SCF_TOL = 1e-12
SCF_GRAD_TOL = 1e-8
CC_TOL = 1e-11
CC_TOL_T = 1e-8


def build_mol(symbols, xyz_ang, basis, ghost=None, verbose=0):
    """ghost: boolean mask; ghost atoms carry basis functions (and DFT grids) but no charge."""
    ghost = np.zeros(len(symbols), bool) if ghost is None else np.asarray(ghost)
    atoms = [(('ghost-' + s) if g else s, tuple(x)) for s, x, g in zip(symbols, xyz_ang, ghost)]
    mol = gto.M(atom=atoms, basis=basis, unit='Angstrom', verbose=verbose, max_memory=6000)
    return mol


def n_frozen(mol):
    """Freeze one core orbital per real (non-ghost) oxygen."""
    return int(sum(1 for z in mol.atom_charges() if z == 8))


def run_methods(mol, methods, hpert=None):
    """Total energies {method: E}. hpert: extra one-electron operator (AO matrix) added to hcore."""
    out = {}
    h = scf.hf.get_hcore(mol)
    if hpert is not None:
        h = h + hpert
    nfz = n_frozen(mol)

    wf = [m for m in methods if m in ('hf', 'mp2', 'ccsd', 'ccsd(t)')]
    if wf:
        mf = scf.RHF(mol)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = SCF_TOL, SCF_GRAD_TOL, 300
        mf.get_hcore = lambda *a, **k: h
        mf.kernel()
        if not mf.converged:
            raise RuntimeError('RHF did not converge')
        out['hf'] = mf.e_tot
        if 'mp2' in wf:
            out['mp2'] = mp.MP2(mf, frozen=nfz).run().e_tot
        if 'ccsd' in wf or 'ccsd(t)' in wf:
            mycc = cc.CCSD(mf, frozen=nfz)
            mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = CC_TOL, CC_TOL_T, 300
            mycc.kernel()
            if not mycc.converged:
                raise RuntimeError('CCSD did not converge')
            out['ccsd'] = mycc.e_tot
            if 'ccsd(t)' in wf:
                out['ccsd(t)'] = mycc.e_tot + mycc.ccsd_t()

    for xc in [m for m in methods if m not in ('hf', 'mp2', 'ccsd', 'ccsd(t)')]:
        mf = dft.RKS(mol)
        mf.xc = xc
        mf.grids.level = DFT_GRID_LEVEL.get(xc, 5)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = SCF_TOL, SCF_GRAD_TOL, 300
        mf.get_hcore = lambda *a, **k: h
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f'RKS/{xc} did not converge')
        out[xc] = mf.e_tot
    return out


def d3_energy(symbols, xyz_ang, d3_xc, version):
    mol = gto.M(atom=list(zip(symbols, map(tuple, xyz_ang))), basis='sto-3g', unit='Angstrom', verbose=0)
    disp = dftd3.DFTD3Dispersion(mol, xc=d3_xc, version=version)
    # library default two-body cutoff is ~60 bohr; the floor probes reach 94 bohr
    disp.set_realspace_cutoff(400.0, 60.0, 40.0)
    return float(disp.get_dispersion()['energy'])
