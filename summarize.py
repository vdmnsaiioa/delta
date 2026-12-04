"""Print the registered summary tables (markdown) from Stage 0 + predictions for one basis."""
import json, sys
import numpy as np
from common import BASELINES, HARTREE2KCAL as K, TARGET, D3_VARIANTS
basis = sys.argv[1] if len(sys.argv) > 1 else 'aug-cc-pvdz'
s0 = json.load(open(f'data/stage0_{basis}.json'))['results']
s0b = json.load(open(f'data/stage0b_{basis}.json'))
p = json.load(open(f'data/predictions_{basis}.json'))
D = 2.541746
mu_t = abs(s0[TARGET]['moments']['1'][2]); a_t = np.trace(np.array(s0[TARGET]['alpha'])) / 3
print(f'### Stage 0, {basis}\n')
print('| method | μ (D) | Δμ vs CCSD(T) | ᾱ (a.u.) | Δᾱ vs CCSD(T) | Θ_xx, Θ_yy, Θ_zz primitive (a.u.) |')
print('|---|---|---|---|---|---|')
for m in ['ccsd(t)', 'ccsd', 'mp2', 'hf', 'pbe', 'revpbe', 'r2scan', 'pbe0']:
    mu = abs(s0[m]['moments']['1'][2]); a = np.trace(np.array(s0[m]['alpha'])) / 3
    Q = np.diag(np.array(s0[m]['moments']['2']))
    print(f'| {m} | {mu*D:.4f} | {(mu-mu_t)/mu_t*100:+.2f} % | {a:.3f} | {(a-a_t)/a_t*100:+.2f} % | {Q[0]:.3f}, {Q[1]:.3f}, {Q[2]:.3f} |')
c = s0b['c6_iso']
print(f"\nC₆ (a.u.): TDHF {c['tdhf_all']:.2f}; UCHF (= MP2's dispersion) {c['uchf_fc (MP2 dispersion)']:.2f}; "
      f"CCSD(T) static-scaled TDHF estimate {c['ccsd(t) static-scaled TDHF (estimate)']:.2f} (registered ±10 %); "
      f"D3 pair sum (40 Å) {np.mean(list(p['d3_c6'].values())):.2f}.\n")
print(f'### Predicted Δ_tail (cal/mol), {basis}\n')
for o, rows in p['orientations'].items():
    byR = {r['R']: r for r in rows}
    Rs = [R for R in (5.3, 7.0, 10.4, 16.0) if R in byR]
    print(f'**{o}**\n')
    print('| baseline | ' + ' | '.join(f'{R} Å' for R in Rs) + ' | reach at 0.01 kcal/mol (Å) | reach at 0.001 kcal/mol (Å) |')
    print('|---|' + '---|' * (len(Rs) + 2))
    for b in BASELINES:
        vals = ' | '.join(f'{byR[R]["delta_tail"][b]*K*1000:+.2f}' for R in Rs)
        print(f'| {b} | {vals} | {p["R_threshold_ang"]["0.01"][o][b]:.2f} | {p["R_threshold_ang"]["0.001"][o][b]:.2f} |')
    i7 = 7.0
    order = sorted(BASELINES, key=lambda b: abs(byR[i7]['delta_tail'][b]))
    print(f'\nPredicted ranking by |Δ_tail(7.0 Å)|, smallest first: ' + ', '.join(order) + '\n')
print(f'### Liquid estimates, {basis} (g = 1 beyond r_c)\n')
print('| baseline | ΔC̄₆ (a.u.) | missed energy r_c = 6 Å (meV/molecule) | Δρ/ρ r_c = 6 Å | Δρ/ρ r_c = 8 Å | dipolar mismatch Δ(μ²)/μ² |')
print('|---|---|---|---|---|---|')
for b in BASELINES:
    L = p['liquid'][b]
    print(f"| {b} | {L['dC6bar']:+.1f} ± {L['dC6bar_unc']:.1f} | {L['rc6.0']['e_miss_meV']:+.2f} | "
          f"{L['rc6.0']['drho_over_rho']*100:+.2f} % | {L['rc8.0']['drho_over_rho']*100:+.2f} % | "
          f"{L['dipolar_mismatch_dmu2_over_mu2']*100:+.2f} % |")
