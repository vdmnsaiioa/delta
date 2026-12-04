"""Stage 1 analysis: the registered checks of the pilot pre-registration.

H0  machinery: for every method X, E_int(X) − tail_X falls below 3 % of |tail_X| (+2e-8 Eh) for
    R_com >= 8 Å; the CCSD(T) and MP2 checks carry the dispersion estimate's tolerance.
G   precision: at the floor probes (30, 50 Å) |E_int − tail| <= 2e-8 Eh (wavefunction), 1e-7 Eh (DFT).
P1  zero-parameter tail of Δ: for R_com >= 7 Å, |Δ_b − Δ_tail,b| <= tol(R) for every baseline b,
    tol = 0.10 |E_disp,target| + 0.05 |Δ_tail − ΔE_disp| + 3e-8 Eh.
P1' one target-only coefficient: the CCSD(T) dispersion amplitude f·E_disp,est is matched on the
    hbond CCSD(T) curve over R_com in [9.4, 16] Å (after subtracting its predicted electrostatics +
    induction) and then used for every orientation and baseline; for R_com >= 7 Å,
    |Δ_b − Δ'_tail,b| <= 0.05 |Δ'_tail,b| + 3e-8 Eh.
P2  after subtracting Δ'_tail the residual falls at least as fast as R^-7 on [7, 16] Å, or sits at
    the floor.
P3  reach of Δ: on the Stage-1 grid, the last distance with |Δ_b| >= 0.01 kcal/mol equals the last
    distance with |Δ_tail,b| >= 0.01 kcal/mol within one grid step, for every baseline whose predicted
    reach is >= 6 Å (tail-dominated). Shorter predicted reaches are contact-dominated: reported only.
P4  the ranking of baselines by |Δ| at R_com = 7 Å equals the predicted ranking by |Δ_tail|
    (Spearman rho >= 0.9) in the polar orientations hbond and generic (in dipnull the D3 baselines
    differ by less than the C6 uncertainty, so no ranking is registered there).
Exploratory: ranking by short-range residual (rms of Δ over R_com <= 3.4 Å) against the long-range
ranking.

Usage: python analyze_stage1.py --basis aug-cc-pvdz [--plots]
"""
import argparse, glob, json, os
import numpy as np

from common import BASELINES, D3_VARIANTS, TARGET, ORIENTATIONS, HARTREE2KCAL, R_FLOOR

CORE = {b: (D3_VARIANTS[b][0] if b in D3_VARIANTS else b) for b in BASELINES}
WF = {'hf', 'mp2', 'ccsd', 'ccsd(t)'}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--basis', default='aug-cc-pvdz')
    ap.add_argument('--plots', action='store_true')
    args = ap.parse_args()
    pred = json.load(open(f'data/predictions_{args.basis}.json'))
    data = {}
    for fn in glob.glob(f'data/stage1/{args.basis}/*.json'):
        d = json.load(open(fn))
        data[(d['orientation'], round(d['R_com_ang'], 3))] = d

    report = {'H0': [], 'G': [], 'P1': [], "P1'": [], 'P2': [], 'P3': [], 'P4': [], 'exploratory': [],
              'matched_f': None}
    # P1': match the target's dispersion amplitude on the hbond curve, 9.4–16 Å
    f_match = 1.0
    if 'hbond' in ORIENTATIONS:
        rows_h = [r for r in pred['orientations']['hbond'] if ('hbond', round(r['R'], 3)) in data
                  and 9.4 <= r['R'] <= 16.0]
        if len(rows_h) >= 3:
            y = np.array([data[('hbond', round(r['R'], 3))]['E_int'][TARGET]
                          - r['tails'][TARGET]['elst'] - r['tails'][TARGET]['ind'] for r in rows_h])
            x = np.array([r['tails'][TARGET]['disp'] for r in rows_h])
            f_match = float(x @ y / (x @ x))
    report['matched_f'] = f_match
    for o in ORIENTATIONS:
        rows = [r for r in pred['orientations'][o] if (o, round(r['R'], 3)) in data]
        if not rows:
            continue
        R = np.array([r['R'] for r in rows])
        far = (R >= 8.0) & ~np.isin(R, R_FLOOR)
        floor = np.isin(R, R_FLOOR)
        E = {m: np.array([data[(o, round(r['R'], 3))]['E_int'][m] for r in rows])
             for m in data[(o, round(rows[0]['R'], 3))]['E_int']}
        D3 = {b: np.array([data[(o, round(r['R'], 3))]['E_int_d3'][b] for r in rows]) for b in D3_VARIANTS}
        tail = {m: np.array([r['tails'][m]['total'] for r in rows]) for m in rows[0]['tails']}
        disp_t = np.array([r['tails'][TARGET]['disp'] for r in rows])

        # H0 and G
        for m in tail:
            dev = np.abs(E[m] - tail[m])
            tol = 0.03 * np.abs(tail[m]) + 2e-8
            if m in ('mp2', 'ccsd(t)'):
                tol = tol + 0.10 * np.abs(np.array([r['tails'][m]['disp'] for r in rows]))
            report['H0'].append(dict(orientation=o, method=m, passed=bool(np.all(dev[far] <= tol[far])),
                                     max_rel=float(np.max(dev[far] / np.abs(tail[m][far])))))
            ftol = 2e-8 if m in WF else 1e-7
            report['G'].append(dict(orientation=o, method=m, passed=bool(np.all(dev[floor] <= ftol)),
                                    floor_dev=dev[floor].tolist()))

        # Δ per baseline
        delta = {b: E[TARGET] - E[CORE[b]] - (D3[b] if b in D3_VARIANTS else 0.0) for b in BASELINES}
        dtail = {b: np.array([r['delta_tail'][b] for r in rows]) for b in BASELINES}
        sel = (R >= 7.0) & ~floor
        for b in BASELINES:
            ddisp = disp_t - np.array([r['tails'][CORE[b]]['disp'] for r in rows]) \
                - (D3[b] if b in D3_VARIANTS else 0.0)
            tol = 0.10 * np.abs(disp_t) + 0.05 * np.abs(dtail[b] - ddisp) + 3e-8
            res = np.abs(delta[b] - dtail[b])
            report['P1'].append(dict(orientation=o, baseline=b, passed=bool(np.all(res[sel] <= tol[sel])),
                                     worst_ratio=float(np.max(res[sel] / tol[sel]))))
            dtail_m = dtail[b] + (f_match - 1.0) * disp_t
            res_m = np.abs(delta[b] - dtail_m)
            tol_m = 0.05 * np.abs(dtail_m) + 3e-8
            report["P1'"].append(dict(orientation=o, baseline=b, passed=bool(np.all(res_m[sel] <= tol_m[sel])),
                                      worst_ratio=float(np.max(res_m[sel] / tol_m[sel]))))
            res = res_m
            s2 = sel & (res > 3e-8)
            if s2.sum() >= 3:
                slope = np.polyfit(np.log(R[s2]), np.log(res[s2]), 1)[0]
                report['P2'].append(dict(orientation=o, baseline=b, slope=float(slope), passed=bool(slope <= -7.0)))
            else:
                report['P2'].append(dict(orientation=o, baseline=b, slope=None, passed=True, note='at floor'))
            # P3 (both distances read on the same Stage-1 grid)
            nf = ~floor
            def last_above(v):
                idx = np.where(np.abs(v[nf]) * HARTREE2KCAL >= 0.01)[0]
                return float(R[nf][idx[-1]]) if len(idx) else float(R[nf][0])
            meas, predR = last_above(delta[b]), last_above(dtail[b])
            grid = list(R[nf])
            steps = abs(grid.index(meas) - grid.index(predR))
            tested = predR >= 6.0                      # tail-dominated regime only
            report['P3'].append(dict(orientation=o, baseline=b, measured=meas, predicted=predR,
                                     predicted_fine=pred['R_threshold_ang']['0.01'][o][b],
                                     tested=tested, passed=bool(steps <= 1) if tested else True))
        # P4 (polar orientations only)
        i7 = int(np.argmin(np.abs(R - 7.0)))
        if o in ('hbond', 'generic'):
            rho = spearman([abs(delta[b][i7]) for b in BASELINES], [abs(dtail[b][i7]) for b in BASELINES])
            report['P4'].append(dict(orientation=o, spearman=rho, passed=bool(rho >= 0.9)))
        # exploratory
        sr = R <= 3.4
        if sr.sum():
            rms_sr = [float(np.sqrt(np.mean(delta[b][sr] ** 2))) for b in BASELINES]
            rho2 = spearman(rms_sr, [abs(dtail[b][i7]) for b in BASELINES])
            report['exploratory'].append(dict(orientation=o, spearman_shortrange_vs_tail=rho2,
                                              rms_shortrange_kcal={b: v * HARTREE2KCAL for b, v in zip(BASELINES, rms_sr)}))
        if args.plots:
            import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
            for b in ['pbe', 'revpbe-d3zero', 'r2scan-d3bj', 'pbe0-d3zero', 'mp2', 'hf']:
                l, = ax[0].loglog(R[~floor], np.abs(delta[b][~floor]) * HARTREE2KCAL, 'o', ms=3, label=b)
                ax[0].loglog(R[~floor], np.abs(dtail[b][~floor]) * HARTREE2KCAL, '-', color=l.get_color(), lw=1)
                ax[1].loglog(R[~floor], np.abs(delta[b] - dtail[b])[~floor] * HARTREE2KCAL, 'o-', ms=3, lw=0.8,
                             color=l.get_color(), label=b)
            ax[0].set(xlabel='R_com (Å)', ylabel='|Δ| (kcal/mol)', title=f'{o}: Δ (points) vs predicted tail (lines)')
            ax[1].set(xlabel='R_com (Å)', ylabel='|Δ − Δ_tail| (kcal/mol)', title='residual = contact part')
            ax[0].axhline(0.01, color='k', lw=0.5, ls=':'); ax[0].legend(fontsize=7)
            fig.tight_layout(); os.makedirs('figs', exist_ok=True)
            fig.savefig(f'figs/stage1_{args.basis}_{o}.png', dpi=150); plt.close(fig)

    with open(f'data/stage1_report_{args.basis}.json', 'w') as f:
        json.dump(report, f, indent=1)
    print(f"matched dispersion amplitude f = {report['matched_f']:.3f} (registered estimate: 1 ± 0.10)")
    for k, v in report.items():
        if k in ('exploratory', 'matched_f'):
            continue
        n_pass = sum(1 for x in v if x.get('passed'))
        print(f'{k}: {n_pass}/{len(v)} pass')


if __name__ == '__main__':
    main()
