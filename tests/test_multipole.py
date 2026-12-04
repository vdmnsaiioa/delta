"""Checks of the multipole machinery against exact point-charge sums. Run: python -m pytest -q tests"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import multipole as mp

rng = np.random.default_rng(7)


def cluster(n=5, scale=1.0):
    q = rng.normal(size=n); q -= q.mean()            # neutral
    r = rng.normal(size=(n, 3)) * scale
    return q, r


def exact_elst(qa, ra, qb, rb, R):
    return sum(qi * qj / np.linalg.norm(R + rj - ri) for qi, ri in zip(qa, ra) for qj, rj in zip(qb, rb))


def test_elst_convergence():
    qa, ra = cluster(); qb, rb = cluster()
    MA = mp.moments_from_points(qa, ra, 5); MB = mp.moments_from_points(qb, rb, 5)
    MA.pop(0); MB.pop(0)                              # neutral: drop zero charges
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    # truncation at n+m <= L leaves an error ~ R^-(L+2); read the slope far out, where the
    # first omitted group dominates (closer in, consecutive groups can cancel)
    for L, bound in ((2, -3.8), (3, -4.8), (4, -5.8), (5, -6.5), (6, -7.8)):
        errs = []
        for Rm in (80.0, 160.0):
            e_mp, _ = mp.elst_energy(MA, MB, Rm * d, max_total=L)
            errs.append(abs(e_mp - exact_elst(qa, ra, qb, rb, Rm * d)))
        slope = np.log(errs[1] / errs[0]) / np.log(2.0)
        assert slope < bound, (L, slope)


def test_power_split_dipole_dipole():
    muA = np.array([0.0, 0.0, 1.0]); muB = np.array([0.0, 0.0, 1.0])
    R = np.array([0.0, 0.0, 10.0])
    _, byp = mp.elst_energy({1: muA}, {1: muB}, R)
    expected = (muA @ muB - 3 * (muA @ R) * (muB @ R) / 100.0) / 1000.0
    assert np.isclose(byp[3], expected)


def test_field_against_numerical_gradient():
    qb, rb = cluster()
    MB = mp.moments_from_points(qb, rb, 4); MB.pop(0)
    R = np.array([3.0, -14.0, 9.0])                  # B centre relative to A centre (A at origin)
    def phi(p):                                       # exact potential of B's charges at point p
        return sum(q / np.linalg.norm(R + r - p) for q, r in zip(qb, rb))
    h = 1e-4
    F_num = -np.array([(phi(h * e) - phi(-h * e)) / (2 * h) for e in np.eye(3)])
    F_mp = mp.field_at_A(MB, R, max_order=4)
    assert np.allclose(F_mp, F_num, rtol=2e-3, atol=1e-9), (F_mp, F_num)

    qa, ra = cluster()
    MA = mp.moments_from_points(qa, ra, 4); MA.pop(0)
    def phiA(p):
        return sum(q / np.linalg.norm(p - r) for q, r in zip(qa, ra))
    FB_num = -np.array([(phiA(R + h * e) - phiA(R - h * e)) / (2 * h) for e in np.eye(3)])
    FB_mp = mp.field_at_B(MA, R, max_order=4)
    assert np.allclose(FB_mp, FB_num, rtol=2e-3, atol=1e-9), (FB_mp, FB_num)


def test_rotation_invariance():
    qa, ra = cluster(); qb, rb = cluster()
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    R = np.array([0.0, 0.0, 25.0])
    MA = mp.moments_from_points(qa, ra, 4); MB = mp.moments_from_points(qb, rb, 4)
    MA.pop(0); MB.pop(0)
    e1, _ = mp.elst_energy(MA, MB, R)
    MAr = {n: mp.rotate_moment(M, Q) for n, M in MA.items()}
    MBr = {n: mp.rotate_moment(M, Q) for n, M in MB.items()}
    e2, _ = mp.elst_energy(MAr, MBr, Q @ R)
    assert np.isclose(e1, e2, rtol=1e-10, atol=1e-14)
    # and the rotated moments equal the moments of the rotated charges
    MAq = mp.moments_from_points(qa, ra @ Q.T, 4)
    for n in (1, 2, 3, 4):
        assert np.allclose(MAr[n], MAq[n])


def test_isotropic_c6():
    w, wt = mp.freq_grid(48)
    a0, w1 = 9.6, 0.6                                  # one-oscillator alpha(iw)
    a = a0 / (1 + (w / w1) ** 2)
    A = a[:, None, None] * np.eye(3)
    c6 = mp.c6_iso(A, A, wt)
    assert np.isclose(c6, 0.75 * a0**2 * w1, rtol=1e-6)   # London: (3/4) a0^2 w1 for identical oscillators
    R = np.array([0.0, 0.0, 12.0])
    assert np.isclose(mp.disp_energy(A, A, wt, R), -c6 / 12.0**6, rtol=1e-10)
