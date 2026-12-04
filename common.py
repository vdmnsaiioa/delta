"""Shared definitions for the Δ-locality pilot: geometry, orientations, grids, methods."""
import numpy as np

BOHR = 0.529177210903            # Å per bohr
ANG2BOHR = 1.0 / BOHR
HARTREE2KCAL = 627.509474
KB_HARTREE = 3.166811563e-6      # Eh / K

# ---- water monomer (rigid, fixed for every method) -------------------------------------
R_OH = 0.9572                    # Å
THETA_HOH = 104.52               # degrees
MASS = {'O': 15.99491462, 'H': 1.00782503}
SYMBOLS = ['O', 'H', 'H']


def water_body():
    """Body frame, Å: COM at origin, molecular plane = yz, C2 axis = z (H atoms at negative z)."""
    th = np.deg2rad(THETA_HOH)
    xyz = np.array([[0.0, 0.0, 0.0],
                    [0.0, R_OH * np.sin(th / 2), -R_OH * np.cos(th / 2)],
                    [0.0, -R_OH * np.sin(th / 2), -R_OH * np.cos(th / 2)]])
    m = np.array([MASS[s] for s in SYMBOLS])
    return xyz - (m[:, None] * xyz).sum(0) / m.sum()


def _kabsch(body, lab):
    """Proper rotation Q with lab - com(lab) ≈ Q @ body (body already COM-centred)."""
    m = np.array([MASS[s] for s in SYMBOLS])
    lc = lab - (m[:, None] * lab).sum(0) / m.sum()
    H = body.T @ lc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def _com(xyz):
    m = np.array([MASS[s] for s in SYMBOLS])
    return (m[:, None] * xyz).sum(0) / m.sum()


def _rot_x(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _random_rotation(rng):
    Q, Rr = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q @ np.diag(np.sign(np.diag(Rr)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def _orientations():
    body = water_body()
    th = np.deg2rad(THETA_HOH)
    out = {}

    # (1) hbond: near-equilibrium Cs dimer (linear H-bond, acceptor flap 57°), built at R_OO = 2.91 Å
    R_OO, flap = 2.91, np.deg2rad(57.0)
    OA = np.zeros(3)
    HA1 = R_OH * np.array([1.0, 0.0, 0.0])
    HA2 = R_OH * np.array([np.cos(th), np.sin(th), 0.0])
    OB = np.array([R_OO, 0.0, 0.0])
    b = np.array([np.cos(flap), -np.sin(flap), 0.0])
    HB1 = OB + R_OH * (np.cos(th / 2) * b + np.sin(th / 2) * np.array([0, 0, 1.0]))
    HB2 = OB + R_OH * (np.cos(th / 2) * b - np.sin(th / 2) * np.array([0, 0, 1.0]))
    A = np.array([OA, HA1, HA2]); B = np.array([OB, HB1, HB2])
    n = _com(B) - _com(A)
    out['hbond'] = dict(RA=_kabsch(body, A), RB=_kabsch(body, B), n=n / np.linalg.norm(n))

    # (2) dipnull: both dipoles perpendicular to n and to each other -> the R^-3 term vanishes
    out['dipnull'] = dict(RA=_rot_x(90.0), RB=np.eye(3), n=np.array([1.0, 0.0, 0.0]))

    # (3) generic: seeded random orientations, every multipole order present
    rng = np.random.default_rng(20261202)
    out['generic'] = dict(RA=_random_rotation(rng), RB=_random_rotation(rng),
                          n=np.array([1.0, 0.0, 0.0]))
    return out


ORIENTATIONS = _orientations()

# COM-COM distances (Å). The last two are noise-floor probes.
R_GRID = [2.9, 3.1, 3.4, 3.7, 4.0, 4.4, 4.8, 5.3, 5.8, 6.4, 7.0, 7.7, 8.5, 9.4, 10.4, 11.5,
          12.7, 14.0, 16.0]
R_FLOOR = [30.0, 50.0]
MIN_ATOM_DIST = 1.75             # Å; grid points with closer contacts are skipped


def dimer_xyz(orient, R):
    """(xyz_A, xyz_B) in Å for COM separation R along the orientation's unit vector."""
    o = ORIENTATIONS[orient]
    body = water_body()
    A = body @ o['RA'].T
    B = body @ o['RB'].T + R * o['n']
    return A, B


def min_distance(A, B):
    return min(np.linalg.norm(a - b) for a in A for b in B)


def grid_for(orient, include_floor=True):
    pts = [R for R in R_GRID if min_distance(*dimer_xyz(orient, R)) >= MIN_ATOM_DIST]
    return pts + (R_FLOOR if include_floor else [])


# ---- methods ---------------------------------------------------------------------------
WF_METHODS = ['hf', 'mp2', 'ccsd', 'ccsd(t)']
DFT_METHODS = ['pbe', 'revpbe', 'r2scan', 'pbe0']
ALL_METHODS = WF_METHODS + DFT_METHODS
TARGET = 'ccsd(t)'
DFT_GRID_LEVEL = {'pbe': 5, 'revpbe': 5, 'pbe0': 5, 'r2scan': 7}

# D3 variants: name -> (functional, D3 functional key, damping)
D3_VARIANTS = {
    'pbe-d3zero': ('pbe', 'pbe', 'd3zero'),
    'revpbe-d3zero': ('revpbe', 'revpbe', 'd3zero'),
    'pbe0-d3zero': ('pbe0', 'pbe0', 'd3zero'),
    'pbe-d3bj': ('pbe', 'pbe', 'd3bj'),
    'revpbe-d3bj': ('revpbe', 'revpbe', 'd3bj'),
    'pbe0-d3bj': ('pbe0', 'pbe0', 'd3bj'),
    'r2scan-d3bj': ('r2scan', 'r2scan', 'd3bj'),
}
# Baselines whose Δ to the target is analysed
BASELINES = ['hf', 'mp2', 'pbe', 'revpbe', 'r2scan', 'pbe0'] + list(D3_VARIANTS)

# Liquid water at ambient conditions, for the A3 estimates
RHO_LIQ = 0.03343                # molecules / Å^3
KAPPA_T = 4.52e-10               # 1/Pa
T_LIQ = 300.0                    # K
