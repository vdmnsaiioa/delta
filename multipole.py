"""Long-range (IR-sector) energies from monomer properties.

Conventions
-----------
* Atomic units throughout (bohr, hartree).
* Primitive Cartesian moments of the *total* charge distribution (nuclei minus electrons)
  about the monomer centre of mass:  M^(n)_{i1..in} = sum_A Z_A R_Ai1..R_Ain - int n(r) r_i1..r_in.
  Stored as full symmetric numpy arrays of shape (3,)*n.
* D^k(R) = k-th gradient tensor of 1/|R| with respect to R (shape (3,)*k).
* Two distributions A (centre 0) and B (centre R):
      E_elst = sum_{n,m} (-1)^n / (n! m!)  M_A^(n) . M_B^(m) . D^(n+m)(R)
  (full contraction; trace parts drop out because laplacian(1/R) = 0 for R != 0).
* Field at A's centre from B:   F_A = sum_m 1/m!  M_B^(m) . D^(m+1)(R)      (one free index)
  Field at B's centre from A:   F_B = sum_n (-1)^(n+1)/n!  M_A^(n) . D^(n+1)(R)
* First-order classical induction with static dipole polarisabilities:
      E_ind = -1/2 F_A.alpha_A.F_A - 1/2 F_B.alpha_B.F_B
* Dispersion (Casimir-Polder, dipole-dipole, anisotropic):
      E_disp = -1/(2 pi) int_0^inf dw  Tr[alpha_A(iw) T alpha_B(iw) T],  T = D^2(R)
"""
from functools import lru_cache
from math import factorial

import numpy as np
import sympy as sp

_X, _Y, _Z = sp.symbols('x y z', real=True)
_RINV = 1 / sp.sqrt(_X**2 + _Y**2 + _Z**2)


@lru_cache(maxsize=None)
def _deriv_funcs(k):
    """Lambdified unique components of D^k, keyed by sorted index tuples."""
    import itertools
    syms = (_X, _Y, _Z)
    funcs = {}
    for idx in itertools.combinations_with_replacement(range(3), k):
        expr = _RINV
        for i in idx:
            expr = sp.diff(expr, syms[i])
        funcs[idx] = sp.lambdify((_X, _Y, _Z), sp.simplify(expr), 'numpy')
    return funcs


def deriv_tensor(R, k):
    """D^k(R): full symmetric tensor of the k-th derivatives of 1/|R|."""
    import itertools
    R = np.asarray(R, dtype=float)
    if k == 0:
        return np.array(1.0 / np.linalg.norm(R))
    funcs = _deriv_funcs(k)
    out = np.empty((3,) * k)
    for idx in itertools.product(range(3), repeat=k):
        out[idx] = funcs[tuple(sorted(idx))](*R)
    return out


def contract(a, b):
    """Contract all indices of a (rank n) with the first n indices of b."""
    n = np.ndim(a)
    if n == 0:
        return a * b
    return np.tensordot(a, b, axes=(list(range(n)), list(range(n))))


def rotate_moment(M, Rot):
    """Rotate a rank-n Cartesian tensor: M'_{i..} = Rot_{ia} .. M_{a..}."""
    out = np.asarray(M, dtype=float)
    for _ in range(np.ndim(out)):
        # move first axis to last while rotating it
        out = np.tensordot(out, Rot, axes=([0], [1]))
    return out


def elst_energy(MA, MB, R, max_total=5):
    """Multipole electrostatic energy between moment dicts {n: tensor} (n>=0).

    Terms with n + m <= max_total are kept. Returns (total, {power: energy}),
    where power = n + m + 1 is the R^-power of each group.
    """
    by_power = {}
    for n, Mn in MA.items():
        for m, Mm in MB.items():
            if n + m > max_total:
                continue
            D = deriv_tensor(R, n + m)
            t = contract(Mm, contract(Mn, D)) if (n + m) > 0 else Mn * Mm * D
            t = float(t) * (-1) ** n / (factorial(n) * factorial(m))
            by_power[n + m + 1] = by_power.get(n + m + 1, 0.0) + t
    return sum(by_power.values()), by_power


def field_at_A(MB, R, max_order=4):
    F = np.zeros(3)
    for m, Mm in MB.items():
        if m > max_order:
            continue
        D = deriv_tensor(R, m + 1)
        F += contract(Mm, D) / factorial(m) if m > 0 else Mm * D
    return F


def field_at_B(MA, R, max_order=4):
    F = np.zeros(3)
    for n, Mn in MA.items():
        if n > max_order:
            continue
        D = deriv_tensor(R, n + 1)
        term = contract(Mn, D) if n > 0 else Mn * D
        F += (-1) ** (n + 1) * term / factorial(n)
    return F


def ind_energy(MA, MB, alphaA, alphaB, R, max_order=4):
    FA = field_at_A(MB, R, max_order)
    FB = field_at_B(MA, R, max_order)
    return -0.5 * FA @ alphaA @ FA - 0.5 * FB @ alphaB @ FB


def disp_energy(alphaA_iw, alphaB_iw, weights, R):
    """alpha*_iw: arrays (nw,3,3) on a frequency grid with quadrature weights (nw,)."""
    T = deriv_tensor(R, 2)
    tr = np.einsum('wab,bc,wcd,da->w', alphaA_iw, T, alphaB_iw, T)
    return -np.sum(weights * tr) / (2 * np.pi)


def c6_iso(alphaA_iw, alphaB_iw, weights):
    aA = np.trace(alphaA_iw, axis1=1, axis2=2) / 3
    aB = np.trace(alphaB_iw, axis1=1, axis2=2) / 3
    return 3 / np.pi * np.sum(weights * aA * aB)


def freq_grid(n=24, w0=0.5):
    """Gauss-Legendre grid on [0, inf) via w = w0 (1+t)/(1-t)."""
    t, wt = np.polynomial.legendre.leggauss(n)
    w = w0 * (1 + t) / (1 - t)
    jac = 2 * w0 / (1 - t) ** 2
    return w, wt * jac


def moments_from_points(q, r, order=4):
    """Primitive moments of point charges q at positions r (n,3) about the origin."""
    out = {}
    for n in range(order + 1):
        M = np.zeros((3,) * n) if n > 0 else 0.0
        for qi, ri in zip(q, r):
            t = qi
            for _ in range(n):
                t = np.multiply.outer(t, ri)
            M = M + t
        out[n] = M
    return out
