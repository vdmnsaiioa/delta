"""Predict the long-range (tail) part of Δ = E_int(target) − E_int(baseline) from Stage 0 only.

For each method X the tail is
    tail_X(R) = E_elst[M_X](R) + E_ind[M_X, α_X](R) + E_disp,X(R)
with E_elst complete through R^-6 (moments to rank 4, n+m <= 5), first-order induction with static
dipole polarisabilities (complete at R^-6), and dispersion
    hf, DFT (no D3): 0          (no dispersion between non-overlapping densities)
    mp2:             Casimir-Polder with UCHF α(iω)   (exact for supermolecular MP2)
    ccsd(t):         Casimir-Polder with static-scaled TDHF α(iω)   (estimate, ±10 % registered)
and for "functional-D3" baselines the exact D3 interaction energy is added.
    Δ_tail,b(R) = tail_target(R) − tail_b(R)

Writes data/predictions_<basis>.json and prints the registered summary.
Usage: python predict.py --basis aug-cc-pvdz
"""
import argparse, json
import numpy as np

import multipole as mp
from common import (ORIENTATIONS, SYMBOLS, D3_VARIANTS, BASELINES, TARGET, ANG2BOHR, HARTREE2KCAL,
                    KB_HARTREE, RHO_LIQ, KAPPA_T, T_LIQ, BOHR, dimer_xyz, grid_for)
from qm import d3_energy

KCAL = HARTREE2KCAL
CORE = {b: (D3_VARIANTS[b][0] if b in D3_VARIANTS else b) for b in BASELINES}


def load(basis):
    s0 = json.load(open(f'data/stage0_{basis}.json'))
    s0b = json.load(open(f'data/stage0b_{basis}.json'))
    props = {}
    for m, r in s0['results'].items():
        props[m] = dict(M={int(k): np.array(v) for k, v in r['moments'].items()},
                        alpha=np.array(r['alpha']))
    wt = np.array(s0b['wt'])
    aiw = {k: np.array(v) for k, v in s0b['alpha_iw'].items()}
    disp_src = {'mp2': aiw['uchf_fc'], 'ccsd(t)': aiw['ccsd(t)_est']}
    return props, wt, disp_src, s0b


def rot2(a, Q):
    return Q @ a @ Q.T


def tails(props, wt, disp_src, orient, R_ang, methods):
    o = ORIENTATIONS[orient]
    Rv = R_ang * ANG2BOHR * o['n']
    out = {}
    for m in methods:
        p = props[m]
        MA = {n: mp.rotate_moment(M, o['RA']) for n, M in p['M'].items()}
        MB = {n: mp.rotate_moment(M, o['RB']) for n, M in p['M'].items()}
        e_el, byp = mp.elst_energy(MA, MB, Rv, max_total=5)
        e_ind = mp.ind_energy(MA, MB, rot2(p['alpha'], o['RA']), rot2(p['alpha'], o['RB']), Rv)
        e_disp = 0.0
        if m in disp_src:
            aA = np.einsum('ia,wab,jb->wij', o['RA'], disp_src[m], o['RA'])
            aB = np.einsum('ia,wab,jb->wij', o['RB'], disp_src[m], o['RB'])
            e_disp = mp.disp_energy(aA, aB, wt, Rv)
        out[m] = dict(elst=e_el, elst_by_power={int(k): v for k, v in byp.items()}, ind=e_ind,
                      disp=e_disp, total=e_el + e_ind + e_disp)
    return out


def d3_int(orient, R_ang):
    A, B = dimer_xyz(orient, R_ang)
    syms = SYMBOLS + SYMBOLS
    xyz = np.vstack([A, B])
    out = {}
    for name, (_, xc, ver) in D3_VARIANTS.items():
        out[name] = d3_energy(syms, xyz, xc, ver) - d3_energy(SYMBOLS, A, xc, ver) - d3_energy(SYMBOLS, B, xc, ver)
    return out


def delta_tail(t, d3, b):
    tb = t[CORE[b]]['total'] + (d3[b] if b in D3_VARIANTS else 0.0)
    return t[TARGET]['total'] - tb


def liquid_c6bar(props, s0b, d3_c6):
    """Orientation-averaged R^-6 coefficient of a pair in the liquid: dispersion + Debye induction.

    The dipole-dipole (R^-3) sector is NOT averaged into an R^-6 Keesom term: in a polar liquid it is
    screened collectively and shows up in orientational structure and dielectric response, not as a
    pair tail of the energy. It is reported separately as the dipolar mismatch Δ(μ²)/μ².
    """
    c6disp = {'mp2': s0b['c6_iso']['uchf_fc (MP2 dispersion)'],
              'ccsd(t)': s0b['c6_iso']['ccsd(t) static-scaled TDHF (estimate)']}
    out = {}
    for b in [TARGET] + BASELINES:
        core = CORE.get(b, b)
        mu = np.linalg.norm(props[core]['M'][1])
        a = np.trace(props[core]['alpha']) / 3
        disp = c6disp.get(core, 0.0) + (d3_c6[b] if b in D3_VARIANTS else 0.0)
        out[b] = dict(disp=disp, debye=2 * a * mu**2, mu=mu, alpha=a)
        out[b]['total'] = disp + out[b]['debye']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis', default='aug-cc-pvdz')
    args = ap.parse_args()
    props, wt, disp_src, s0b = load(args.basis)
    methods = [TARGET] + sorted(set(CORE.values()))

    pred = {'basis': args.basis, 'orientations': {}}
    for o in ORIENTATIONS:
        rows = []
        for R in grid_for(o):
            t = tails(props, wt, disp_src, o, R, methods)
            d3 = d3_int(o, R)
            rows.append(dict(R=R, tails=t, d3=d3,
                             delta_tail={b: delta_tail(t, d3, b) for b in BASELINES}))
        pred['orientations'][o] = rows

    # fine grid for threshold distances
    fine = np.arange(2.9, 30.0, 0.05)
    thresholds = {0.01: {}, 0.001: {}}
    for o in ORIENTATIONS:
        vals = {b: [] for b in BASELINES}
        for R in fine:
            t = tails(props, wt, disp_src, o, R, methods)
            d3 = d3_int(o, R)
            for b in BASELINES:
                vals[b].append(abs(delta_tail(t, d3, b)) * KCAL)
        for X in thresholds:
            thresholds[X][o] = {}
            for b in BASELINES:
                v = np.array(vals[b])
                above = np.where(v >= X)[0]
                thresholds[X][o][b] = float(fine[above[-1]]) if len(above) else float(fine[0])
    pred['R_threshold_ang'] = {str(k): v for k, v in thresholds.items()}

    # liquid estimates (A3)
    d3_c6 = {b: -d3_int('hbond', 40.0)[b] * (40.0 * ANG2BOHR) ** 6 for b in D3_VARIANTS}   # C6 of the D3 pair sum
    c6bar = liquid_c6bar(props, s0b, d3_c6)
    rho = RHO_LIQ * BOHR**3                                     # molecules / bohr^3
    liq = {}
    for b in BASELINES:
        dC = c6bar[TARGET]['total'] - c6bar[b]['total']
        dC_unc = 0.10 * c6bar[TARGET]['disp']                       # registered C6(target) uncertainty
        liq[b] = {'dC6bar': dC, 'dC6bar_unc': dC_unc,
                  'components': {k: c6bar[TARGET][k] - c6bar[b][k] for k in ('disp', 'debye')},
                  'dipolar_mismatch_dmu2_over_mu2': (c6bar[TARGET]['mu']**2 - c6bar[b]['mu']**2) / c6bar[TARGET]['mu']**2}
        for rc in (4.0, 6.0, 8.0):
            rcb = rc * ANG2BOHR
            e_miss = -2 * np.pi * rho * dC / (3 * rcb**3)          # Eh / molecule
            p_miss = -4 * np.pi * rho**2 * dC / (3 * rcb**3)       # Eh / bohr^3
            p_pa = p_miss * 2.9421015697e13
            liq[b][f'rc{rc}'] = dict(e_miss_meV=e_miss * 27211.386, p_miss_bar=p_pa / 1e5,
                                     drho_over_rho=KAPPA_T * p_pa,
                                     drho_unc=abs(KAPPA_T * p_pa * dC_unc / dC) if dC else None)
    pred['liquid'] = liq
    pred['c6bar'] = c6bar
    pred['d3_c6'] = d3_c6

    with open(f'data/predictions_{args.basis}.json', 'w') as f:
        json.dump(pred, f, indent=1, default=float)

    # ---- printed summary ---------------------------------------------------------------
    print(f'== basis {args.basis} ==')
    print('monomer: |mu| (au), mean alpha (au), pair R^-6 parts (au)')
    for b in [TARGET] + BASELINES:
        c = c6bar[b]
        print(f'  {b:14s} mu={c["mu"]:.4f} alpha={c["alpha"]:.3f}  disp={c["disp"]:7.2f} debye={c["debye"]:6.2f}')
    for o in ORIENTATIONS:
        print(f'-- {o}: Δ_tail (kcal/mol) at R_com =')
        Rs = [4.0, 5.3, 7.0, 10.4]
        rows = {r['R']: r for r in pred['orientations'][o]}
        print('  ' + ' ' * 14 + ''.join(f'{R:>11.1f}' for R in Rs))
        for b in BASELINES:
            print(f'  {b:14s}' + ''.join(f'{rows[R]["delta_tail"][b] * KCAL:11.5f}' for R in Rs if R in rows))
    print('-- R beyond which |Δ_tail| < 0.01 kcal/mol (Å):')
    for b in BASELINES:
        print(f'  {b:14s}' + ''.join(f'{thresholds[0.01][o][b]:8.2f}' for o in ORIENTATIONS))
    print('-- liquid (g=1 beyond r_c): ΔC6bar ± C6 uncertainty (au); missed energy (meV/molecule) and density shift')
    print('   for r_c = 6 / 8 Å; dipolar mismatch Δ(μ²)/μ² (enters dielectric response, not the energy tail)')
    for b in BASELINES:
        L = liq[b]
        print(f'  {b:14s} dC6bar={L["dC6bar"]:7.2f}±{L["dC6bar_unc"]:.1f}  e(6)={L["rc6.0"]["e_miss_meV"]:7.3f} '
              f'e(8)={L["rc8.0"]["e_miss_meV"]:7.3f}  drho(6)={L["rc6.0"]["drho_over_rho"]*100:6.2f}% '
              f'drho(8)={L["rc8.0"]["drho_over_rho"]*100:6.2f}%  dmu2={L["dipolar_mismatch_dmu2_over_mu2"]*100:6.2f}%')


if __name__ == '__main__':
    main()
