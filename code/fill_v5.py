#!/usr/bin/env python
"""
fill_v5.py -- builds paper/echo_article_v5.tex from paper/echo_article_v5_template.tex by replacing every <<key>> marker with a
number or table computed from the stored outputs (no hand-typed numbers).  Aborts if a marker is unknown or left unresolved.
Inputs: <run>/params*.json, <run>/numbers.txt (summarize_numbers.py), <run>/figs/dip_numbers.json, <run>/figs/robustness.json,
        <run>/backreaction/backreaction_detectability.csv (stage 7), <run>/backreaction/backreaction_escape_vs_mass.csv, <runs>/convergence_table.json,
        <runs>/GW231123/ (second reference source), <runs>/T_chi*/ (spin templates), <run>/figs*/population_rates.json,
        <runs>/greybody_td/*.json (greybody_td_test.py), <run>/leak_scan.csv
Usage (from code/):  python fill_v5.py --run ../runs/V0 --runs ../runs --template ../paper/echo_article_v5_template.tex --out ../paper/echo_article_v5.tex
"""
import os, re, json, csv, argparse, math
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:   # astropy/pycbc config in the working directory (e.g. read-only home directories)
    os.makedirs(os.environ.get(k_, v_), exist_ok=True); os.environ.setdefault(k_, os.path.abspath(v_))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--run', default='../runs/V0', help='default run of the GW150914-like source: evaluation on the IMR remnant (M_f, chi_f) = the hole after absorption, with the mapping of the absorption by its progenitor'); ap.add_argument('--runs', default='../runs')
ap.add_argument('--pre-run', default='../runs/I0', help='the same source evaluated on the hole BEFORE absorption (bracket of Sec. III; kerr_echo_pipeline.py --absorbing-hole)')
ap.add_argument('--gw-run', default='../runs/GW231123', help='default run of the GW231123-like source'); ap.add_argument('--gw-pre-run', default='../runs/IG', help='GW231123-like source on the hole before absorption')
ap.add_argument('--template', default='../paper/echo_article_v5_template.tex'); ap.add_argument('--out', default='../paper/echo_article_v5.tex')
A = ap.parse_args()
O = A.run; P = json.load(open(f'{O}/params.json')); B = json.load(open(f'{O}/params_for_backreaction.json'))
OPRE = A.pre_run; PI = json.load(open(f'{OPRE}/params.json')); BI = json.load(open(f'{OPRE}/params_for_backreaction.json')); DNpre = json.load(open(f'{OPRE}/figs/dip_numbers.json'))   # *pre / PI, BI: evaluation on the hole before absorption (run I0)
MAP = B.get('pre_absorption_mapping'); assert MAP and MAP.get('settled_is_remnant') and P.get('settled_is_remnant'), f'{O} must be a settled-remnant run'
assert PI.get('absorbing_hole') and 'pre_absorption_mapping' not in BI and abs(MAP['M_pre_msun'] - PI['Mf']) < 1e-9*PI['Mf'] and abs(MAP['chi_pre'] - PI['chif']) < 1e-9, f'{OPRE} must be the evaluation on the progenitor of {O}'
RATIO = MAP['ratio']   # M_f/M_i: run O is in units of the remnant mass M_f; quantities of the block with _pre are in units of the progenitor mass M_i = M_f/RATIO
DN = json.load(open(f'{O}/figs/dip_numbers.json')); RB = json.load(open(f'{O}/figs/robustness.json')); CV = json.load(open(f'{A.runs}/convergence_table.json'))
NT = open(f'{O}/numbers.txt').read()   # packet, absorption and equal-area mapping of the default run (units of M_f)
PD_REF = list(csv.DictReader(open(f'{O}/backreaction/backreaction_detectability.csv')))      # GW150914-like run, all detectors (kept for the numerical checks made on that run)
# Space detectors: the two reference sources are stellar-mass binaries and are not rescaled to massive remnants.  Every space-detector number of the
# main text comes from generic templates with the same remnant spins (runs T_chi0p73, T_chi0p84: 65 Msun, mass ratio 0.8, equal aligned spins; launch_batch.py M).
SPACE_ = ('LISA', 'Taiji', 'TianQin', 'DECIGO'); OS73 = f'{A.runs}/T_chi0p73'; OS84 = f'{A.runs}/T_chi0p84'
PS73 = json.load(open(f'{OS73}/params.json')); PS84 = json.load(open(f'{OS84}/params.json'))
assert abs(PS73['chif'] - P['chif']) < 1e-3 and abs(PS84['chif'] - 0.84) < 1e-3 and PS73.get('settled_is_remnant') and PS84.get('settled_is_remnant'), 'generic space templates must have the remnant spins of the two reference sources'
PD = [r for r in PD_REF if r['detector'] not in SPACE_] + [r for r in csv.DictReader(open(f'{OS73}/backreaction/backreaction_detectability.csv')) if r['detector'] in SPACE_]
def snr_ref(det, M, col):
    for r in PD_REF:
        if r['detector'] == det and abs(float(r['M_msun']) - M) < 1e-6*M: return float(r[COLMAP.get(col, col)])
    return float('nan')
COLMAP = {'snr_survivor_boltzmann': 'snr_survivor_BR', 'snr_train_boltzmann': 'snr_echo_train_noBR', 'snr_imr': 'snr_imr'}
MSUN_S = 4.925491025543576e-06; Mf = P['Mf']; Mf_s = Mf*MSUN_S; Mi = Mf/RATIO
def sig(x, n=2):
    if x == 0 or not math.isfinite(x): return '--'
    e = math.floor(math.log10(abs(x))); v = round(x, -e + n - 1); e = math.floor(math.log10(abs(v))) if v else e; s = f'{v:.{max(n - 1 - e, 0)}f}'      # digits from the rounded value (9.96 -> '10', not '10.0')
    return s
def sci(x, n=2):
    m, e = f'{x:.{n-1}e}'.split('e'); return f'{m}\\times10^{{{int(e)}}}'
def grab(pattern, cast=float, text=NT):
    mm = re.search(pattern, text); assert mm, pattern; return cast(mm.group(1))
N = {}
# ---------------- remnant, source, packet
N['Mf'] = f'{Mf:.2f}'; N['chif'] = f"{P['chif']:.4f}"; N['zV0'] = f"{P['redshift']:.2f}"; N['Mfsrc'] = f"{Mf/(1 + P['redshift']):.2f}"; N['MfR'] = f'{Mf:.0f}'; N['mdetA'], N['mdetB'] = (f"{P['source'][i_]*(1 + P['redshift']):.2f}" for i_ in (0, 1))      # GW150914-like source: source-frame masses 36 + 29 Msun at z = 0.09; M_f is the detector-frame remnant mass
assert N['MfR'] == '67' and P['source'][:2] == [36.0, 29.0], 'the codes take 67 Msun as the rounded detector-frame remnant mass of the GW150914-like source'
N['ERD'] = f"{P['E_RD_phys_Msun']:.2f}"; N['ERDpct'] = f"{100*P['E_RD_phys_Msun']/Mf:.2f}"
# hole before absorption (progenitor of the remnant; block of the default run, units of M_f)
N['Mi'] = f'{Mi:.2f}'; N['Miratio'] = f'{1/RATIO:.4f}'; N['dMpct'] = f"{100*MAP['dM_over_Mf']:.2f}"; N['chii'] = f"{MAP['chi_pre']:.4f}"; N['chiishort'] = f"{MAP['chi_pre']:.3f}"; N['dchi'] = f"{P['chif'] - MAP['chi_pre']:.3f}"
N['mOmHi'] = f"{MAP['mOmH_pre_units']*RATIO:.4f}"; N['THi'] = f"{BI['T_H_over_Minv']*RATIO:.4f}"; N['fHi'] = f"{DNpre['f_H_Hz']:.0f}"; N['epsE'] = f"{MAP['eps_E_cap']:.2f}"; assert abs(MAP['eps_E_cap'] - 1) < 1e-12 and MAP['n_roots'] == 1
N['dtechoi'] = f"{PI['dt_echo_M']/RATIO:.0f}"; N['dtechosi'] = f"{PI['dt_echo_s']:.3f}"; N['rswalli'] = f"{BI['rstar_wall_M']/RATIO:.1f}"; N['dtechopct'] = f"{100*(P['dt_echo_s']/PI['dt_echo_s'] - 1):+.1f}"
# validation of the progenitor: the packet evolved on the progenitor itself (run I0) must settle on the remnant
N['ERDfrac'] = sci(P['E_RD_phys_Msun']/Mf, 3); EPSPHI = P['E_Hgross_over_E_RD_equalPhi']/MAP['amp_factor']**2; N['epsPhi'] = f"{EPSPHI:.4f}"      # equal-psi4 amplitude: gross flux onto the absorbing hole / E_RD
N['netgross'] = f"{MAP['net_over_gross_pre']:.3f}"; N['netgrossrem'] = f"{MAP['net_over_gross_on_remnant']:.3f}"; N['maxloopB'] = f"{P['max_loop']:.4f}"; N['ampfac'] = f"{MAP['amp_factor']:.3f}"
N['dtecho'] = f"{P['dt_echo_M']:.0f}"; N['dtechos'] = f"{P['dt_echo_s']:.3f}"; N['rswall'] = f"{B['rstar_wall_M']:.1f}"
_JE = MAP['dJ_over_Mf2']/MAP['dM_over_Mf']     # Delta J / E_in of the absorption, units of M_f
N['wbar'] = format(grab(r'M\*omega_bar = ([0-9.]+)'), '.3f'); N['JE'] = f"{_JE:.3f}"; N['mwbar'] = format(grab(r'm/omega_bar = ([0-9.]+)'), '.3f')
_AE = 1 - MAP['mOmH_pre_units']*RATIO/2*_JE     # (kappa/8pi) dA / E_in at linear order on the absorbing hole: 1 - Omega_H^(i) dJ/dE
N['AoverE'] = f"{_AE:.3f}"; N['dJover'] = format(100*(grab(r'm/omega_bar = ([0-9.]+)')/_JE - 1), '.0f')
# superradiant share of the net absorbed energy on the absorbing hole: E_-/E_net = (1 - n)/(2 n), n = net/gross
PL = open(f'{O}/pipeline.log').read(); _he = re.search(r'data end ([0-9.]+) M after the peak, \|h\|/\|h\|_peak there ([0-9.e+-]+)', PL); N['hEndRatio'] = sci(float(_he.group(2)), 2); assert f'{float(_he.group(1)):.0f}' == '527'      # end of the IMRPhenomT data (Appendix C; was hard-coded)
N['srshare'] = format(100*(1 - MAP['net_over_gross_pre'])/(2*MAP['net_over_gross_pre']), '.1f')
a_ = P['chif']; rp_ = 1 + math.sqrt(1 - a_**2); rm_ = 1 - math.sqrt(1 - a_**2); kap = (rp_ - rm_)/(2*(rp_**2 + a_**2))
N['kappa'] = f'{kap:.4f}'; N['growth'] = f"{4*kap*abs(B['rstar_wall_M'])/math.log(10):.0f}"; N['growth2'] = f"{8*kap*abs(B['rstar_wall_M'])/math.log(10):.0f}"
N['TH'] = f"{P['T_H']:.4f}"; N['mOmH'] = f"{2*P['OmH']:.4f}"; N['fH'] = f"{DN['f_H_Hz']:.0f}"; N['rpf'] = f"{rp_:.3f}"   # remnant = settled hole: threshold, temperature, band centre
# ---------------- backreaction geometry (numbers.txt of the default run: progenitor geometry, lengths in units of M_f)
g1 = re.search(r"settled remnant eps_E=1: chi_i=([0-9.]+), M_i=([0-9.]+) M_f, net/gross on the progenitor=([-+0-9.]+), dM=([-+0-9.e]+) M_f, dJ=([-+0-9.e]+) M_f\^2, chi_settled=([0-9.]+), dA/A=([0-9.e+-]+), r_eq-r\+=([0-9.e+-]+) M_f, r\*\(r_eq\)=([-0-9.]+) M_f, L\*=([0-9.]+) M_f, L_proper=([0-9.]+) M_f, k_c=([0-9.]+)/M_f, m\*Omega_H: ([0-9.]+) -> ([0-9.]+)/M_f \(shift ([-+0-9.]+) k_c\)", NT)
assert g1; N['dAA'] = sci(float(g1.group(7)), 2); N['dreq'] = sci(float(g1.group(8)), 2); N['rseq'] = g1.group(9); N['Lprop'] = g1.group(11)
assert abs(float(g1.group(1)) - MAP['chi_pre']) < 1e-5 and abs(float(g1.group(10)) - DN['L_star']) < 0.06 and abs(float(g1.group(6)) - P['chif']) < 1e-4 and abs(float(g1.group(14)) - 2*P['OmH']) < 1e-4, 'numbers.txt disagrees with the mapping stored in the run'
N['dOmH'] = f"{2*P['OmH'] - MAP['mOmH_pre_units']*RATIO:.4f}"; N['dOmHkc'] = f"{float(g1.group(15)):.1f}"
N['Lstar'] = f"{DN['L_star']:.1f}"; N['Lstarint'] = f"{DN['L_star']:.0f}"; N['kc'] = sci(DN['k_c'], 3); N['kcnum'] = f"{DN['k_c']:.5f}"; N['fc'] = f"{DN['f_c_Hz']:.2f}"
assert abs(DN['k_c'] - MAP['kc_pre_units']*RATIO) < 1e-8 and abs(DN['L_star'] - MAP['Lstar_pre_units']/RATIO) < 1e-4
for lab, eps in (('Phi', f'eps_E={EPSPHI:.3g}'), ('m3', 'eps_E=0.001')):
    mm = re.search('settled remnant ' + re.escape(eps) + r": .*?L\*=([0-9.]+) M_f", NT); assert mm, eps; N[f'Lstar{lab}'] = f"{float(mm.group(1)):.0f}"
N['Lstar1e6'] = format(grab(r'L\* at 1e6 Msun = ([0-9.]+) M'), '.0f')
mm = re.search(r"mean-frequency dJ \+ 4pi\(r\^2\+a\^2\) area: L\* = ([0-9.]+) M_f, chi_i = ([0-9.]+);  spectral dJ \+ approximate area: L\* = ([0-9.]+) M_f", NT)
N['LstarOld'] = mm.group(1); N['LstarApprox'] = mm.group(3); N['LstarExact'] = f"{DN['L_star']:.2f}"
# first law check (robustness log)
RL = open(f'{O}/robust.log').read(); N['flratio'] = format(grab(r'eps_E=1: .*?\(ratio ([0-9.]+)\)', text=RL), '.3f')
# ---------------- walls, first reflection
N['h1B'] = format(100*grab(r'Boltzmann first echo peak / merger peak = ([0-9.]+)'), '.2f')
N['E1B'] = format(100*grab(r'Boltzmann first echo / E_in\(gross\) = ([0-9.]+)'), '.2f')
# ---------------- survivor
sb = DN['survivor']['Boltzmann']
N['peakB'] = sci(sb['peak'], 3)
N['escE'] = sci(grab(r'escaping energy / first echo = ([0-9.e+-]+)'), 2)
N['RBmin'] = f"{DN['RB_min_in_escape_band']:.3f}"; N['RB08'] = f"{DN['RB_at_08kc']:.3f}"
N['x1'] = f"{DN['analytic_x_hump']:.4f}"; N['sepA'] = f"{DN['analytic_hump_sep_M']:.0f}"; N['sepAs'] = f"{DN['analytic_hump_sep_s']:.3f}"
N['sepB'] = f"{sb['hump_sep_M']:.0f}"; N['nodeB'] = f"{-sb['node_time_minus_echo_M']:.0f}"
N['dipB'] = f"{sb['dip_depth']:.3f}"; N['lobeLo'] = f"{100*sb['lobe_energy_below_above'][0]:.0f}"; N['lobeHi'] = f"{100*sb['lobe_energy_below_above'][1]:.0f}"
N['corrB'] = f"{DN['envelope_corr_with_analytic']['Boltzmann']:.4f}"; N['uechos'] = f"{DN['u_echo_s']:.3f}"
N['tau1'] = f"{DN['tau1_abs']:.4f}"
N['g1'] = format(grab(r'g1 = ([0-9.]+) M'), '.2f'); N['g2'] = format(grab(r'g2 = ([0-9.]+) M'), '.1f'); N['pplus'] = format(grab(r'p\(k>0\) = ([0-9.]+)'), '.2f'); N['pminus'] = format(grab(r'p\(k<0\) = ([0-9.]+)'), '.2f')
N['T0'] = sci(grab(r'\|T\(k=[-+0-9.e]+\)\| = ([0-9.e+-]+)'), 1)
# ---------------- leak scan
LS = {r['depth_M'] if 'depth_M' in r else list(r.values())[0]: r for r in csv.DictReader(open(f'{O}/leak_scan.csv'))} if os.path.exists(f'{O}/leak_scan.csv') else {}
mm = re.search(r"leak scan  E_leak/E_H: (\{.*?\})", NT); ls = eval(mm.group(1))
for k_, v_ in ls.items(): N[f'leak{k_.replace("-", "m").replace("naivem", "naive")}'] = sci(float(v_), 2)
N['leakphi'] = sci(grab(r'max\|Phi\| at r\*=\+150: ([0-9.e+-]+)'), 2)
# ---------------- detectability (stage-7 backreaction_detectability.csv, Boltzmann survivor)
def snr(det, M, col):
    for r in PD:
        if r['detector'] == det and abs(float(r['M_msun']) - M) < 1e-6*M: return float(r[COLMAP.get(col, col)])
    return float('nan')
GDET = ['aLIGO O4', 'aLIGO design', 'A+', 'Adv. Virgo', 'KAGRA', 'ET-D', 'CE']
rows = []
for M in (30.0, 67.0, 130.0, 300.0, 500.0, 800.0, 1200.0, 2000.0):
    cells = []
    for d in GDET:
        b = snr(d, M, 'snr_survivor_boltzmann')
        cells.append('--' if b < 1e-3 else f'{sig(b)}')
    rows.append(f'{M:g} & ' + ' & '.join(cells) + r'\\')
N['TABLE_SNR'] = '\n'.join(rows)
N['IMR62'] = ', '.join(f"{snr(d, 67.0, 'snr_imr'):.0f}" for d in GDET)
def spacelist(det, Ms): return ', '.join(f"{sig(snr(det, M, 'snr_survivor_boltzmann'))}" for M in Ms)
N['LISAlist'] = spacelist('LISA', [1e6, 3e6, 1e7, 3e7]); N['TJlist'] = spacelist('Taiji', [1e6, 3e6, 1e7, 3e7]); N['TQlist'] = spacelist('TianQin', [1e6, 3e6, 1e7]); N['DEClist'] = spacelist('DECIGO', [1e4, 3e4, 1e5, 3e5, 1e6])
for d, key in (('aLIGO O4', 'O4'), ('aLIGO design', 'Des'), ('A+', 'Ap'), ('Adv. Virgo', 'AdV'), ('KAGRA', 'KAG'), ('ET-D', 'ET'), ('CE', 'CE')):
    N[f'S62{key}'] = sig(snr(d, 67.0, 'snr_survivor_boltzmann'))
    N[f'D8{key}'] = sig(410.0*snr(d, 67.0, 'snr_survivor_boltzmann')/8.0)
N['ET1200B'] = sig(snr('ET-D', 1200.0, 'snr_survivor_boltzmann')); N['CE500B'] = sig(snr('CE', 500.0, 'snr_survivor_boltzmann'))
assert snr('CE', 500.0, 'snr_survivor_boltzmann') > 8; N['ET2000B'] = sig(snr('ET-D', 2000.0, 'snr_survivor_boltzmann'))
N['nres'] = f"{2.6*DN['k_c']/(math.pi/abs(B['rstar_wall_M'])):.1f}"
N['CE300B'] = sig(snr('CE', 300.0, 'snr_survivor_boltzmann'))
N['LISA3e6B'] = sig(snr('LISA', 3e6, 'snr_survivor_boltzmann'), 3); N['LISA1e7B'] = sig(snr('LISA', 1e7, 'snr_survivor_boltzmann'), 2)
# survivor / Boltzmann first echo SNR and survivor/IMR
fe = [float(r['snr_survivor_BR'])/float(r['snr_echo_train_noBR']) for r in PD if float(r['snr_echo_train_noBR']) > 0.1 and float(r['snr_survivor_BR']) > 1e-3]
N['survtrainmin'] = f'{100*min(fe):.1f}'; N['survtrainmax'] = f'{100*max(fe):.1f}'
si = [float(r['snr_survivor_BR'])/float(r['snr_imr']) for r in PD if float(r['snr_survivor_BR']) > 1e-3 and float(r['snr_imr']) > 8]
N['survimrmin'] = sci(min(si), 1); N['survimrmax'] = sci(max(si), 1)
# ---------------- robustness tables
def rrow(lab, r):
    b = r['Boltzmann']; K = list(b['snr'])
    node = f"${b['node_minus_echo_M']:+.0f}$" if math.isfinite(b['node_minus_echo_M']) else '--'
    return (f"{lab} & ${sci(b['peak'], 3)}$ & {sig(b['snr'][K[0]], 2)} & {sig(b['snr'][K[2]], 2)} & {sig(b['snr'][K[4]], 3)} & "
            f"{b['dip_depth']:.2f} & {b['hump_sep_M']:.0f} & {node}\\\\")
WL = {'raised cosine 0.7-1.3 (paper)': 'raised cosine $[0.7,1.3]k_c$ (adopted)', 'raised cosine 0.8-1.2': 'raised cosine $[0.8,1.2]k_c$', 'raised cosine 0.6-1.4': 'raised cosine $[0.6,1.4]k_c$',
      'raised cosine 0.5-1.5': 'raised cosine $[0.5,1.5]k_c$', 'top-hat |k|<k_c': 'top hat $|k|<k_c$', 'Gaussian (same integral)': 'Gaussian (same $\\int S\\,dk$)',
      'Butterworth n=4, zero phase': 'Butterworth $n=4$, zero phase', 'Butterworth n=4, causal': 'Butterworth $n=4$, causal'}
N['TABLE_ROBUST'] = '\n'.join(rrow(WL[k], v) for k, v in RB['window_shape'].items()) + '\n\\hline\n' + '\n'.join(rrow(f'$k_c\\to{float(f):g}\\,k_c$', v) for f, v in RB['kc_scale'].items() if float(f) != 1.0)
ws = RB['window_shape']; kcs = RB['kc_scale']
c = ws['Butterworth n=4, causal']['Boltzmann']; N['causalnode'] = f"{c['node_minus_echo_M']:.0f}"; N['causaldip'] = f"{c['dip_depth']:.2f}"; N['causalhr'] = f"{c['hump_ratio_early_late']:.2f}"
N['causalnodes'] = f"{c['node_minus_echo_M']*Mf_s:.3f}"
dips = [v['Boltzmann']['dip_depth'] for v in ws.values()]; seps = [v['Boltzmann']['hump_sep_M'] for v in ws.values()]
N['dipmin'] = f'{min(dips):.2f}'; N['dipmax'] = f'{max(dips):.2f}'; N['sepmin'] = f'{min(seps):.0f}'; N['sepmax'] = f'{max(seps):.0f}'
pk = [v['Boltzmann']['peak']/ws['raised cosine 0.7-1.3 (paper)']['Boltzmann']['peak'] for v in ws.values()]; N['pkwinmax'] = f'{100*(max(pk) - 1):.0f}'
sn = [v['Boltzmann']['snr']['aLIGO O4 67 Msun 410 Mpc']/ws['raised cosine 0.7-1.3 (paper)']['Boltzmann']['snr']['aLIGO O4 67 Msun 410 Mpc'] for v in ws.values()]
N['snrwinmin'] = f'{100*(min(sn) - 1):+.0f}'; N['snrwinmax'] = f'{100*(max(sn) - 1):+.0f}'
k05, k2 = kcs['0.5']['Boltzmann']['snr']['aLIGO O4 67 Msun 410 Mpc'], kcs['2.0']['Boltzmann']['snr']['aLIGO O4 67 Msun 410 Mpc']; k1 = ws['raised cosine 0.7-1.3 (paper)']['Boltzmann']['snr']['aLIGO O4 67 Msun 410 Mpc']
N['kc05snr'] = f'{k05/k1:.2f}'; N['kc2snr'] = f'{k2/k1:.1f}'
# cosmology
CO = {**RB['cosmology'], **{k: v for k, v in json.load(open(f'{OS73}/figs/robustness.json'))['cosmology'].items() if k.split()[0] in SPACE_}}; crow = []   # space rows: generic template
for key, lab in (('CE 300', 'CE, $300$'), ('CE 600', 'CE, $600$'), ('ET-D 1200', 'ET-D, $1200$'), ('LISA 3e+06', 'LISA, $3\\times10^6$'), ('LISA 1e+07', 'LISA, $10^7$'), ('Taiji 3e+06', 'Taiji, $3\\times10^6$'), ('DECIGO 100000', 'DECIGO, $10^5$')):
    if key not in CO: continue                # Taiji row: needs robustness_checks.py rerun with the Taiji curve
    b = CO[key]['Boltzmann']
    crow.append(f"{lab} & {sig(b['snr'][2], 2)} & {sig(b['snr'][5], 2)} & {sig(b['z_horizon'], 3)} & {sig(b['DL_horizon_Mpc']/1e3, 2)}\\\\")
N['TABLE_COSMO'] = '\n'.join(crow)
N['zCE300'] = sig(CO['CE 300']['Boltzmann']['z_horizon']); N['zLISA'] = sig(CO['LISA 3e+06']['Boltzmann']['z_horizon']); N['DLDEC'] = sig(CO['DECIGO 100000']['Boltzmann']['DL_horizon_Mpc']/1e3)
N['zDEC'] = sig(CO['DECIGO 100000']['Boltzmann']['z_horizon'])
mm = re.search(r"wall log with M_src vs M_det at z=1, M_src=62: L\* = ([0-9.]+) vs ([0-9.]+) M; first-echo delay ([0-9.]+) vs ([0-9.]+) M", RL)
N['Lsrc'] = mm.group(1); N['Ldet'] = mm.group(2); N['tsrc'] = mm.group(3); N['tdet'] = mm.group(4)
# ---------------- convergence table
LAB = {'V0': 'nominal', 'V1': '$\\Delta r_*=0.1M_f$', 'V2': '$\\Delta r_*=0.025M_f$', 'V3': 'barrier $\\times2$ denser', 'V4': 'barrier $\\times2$ coarser',
       'V5': 'boundaries moved', 'V7': '$\\delta\\omega=5\\times10^{-5}/M_f$'}
ref = CV['V0']; cr = []
for V in ['V0', 'V1', 'V2', 'V3', 'V4', 'V5', 'V7']:
    if V not in CV: continue
    r = CV[V]; d = lambda key: ('--' if V == 'V0' else ('$0.00\\%$' if abs(100*(r[key]/ref[key] - 1)) < 0.005 else f"${100*(r[key]/ref[key] - 1):+.2f}\\%$"))
    cr.append(f"{LAB[V]} & {r['Lstar']:.1f} & ${sci(r['peakB'], 4)}$ & {d('peakB')} & {r['snrB aLIGO O4 67']:.4f} & {r['snrB CE 300']:.3f} & {r['snrB LISA 3000000']:.2f} & "
              f"{r['dipB']:.3f} & {r['sepB']:.0f} & ${r['nodeB']:+.0f}$\\\\")
N['TABLE_CONV'] = '\n'.join(cr)
num = [V for V in CV if V != 'V0']
N['convpeak'] = f"{100*max(abs(CV[V]['peakB']/ref['peakB'] - 1) for V in num):.2f}"; N['convsnr'] = f"{100*max(abs(CV[V][k]/ref[k] - 1) for V in num for k in ('snrB aLIGO O4 67', 'snrB CE 300', 'snrB LISA 3000000')):.2f}"
N['convdip'] = f"{max(abs(CV[V]['dipB'] - ref['dipB']) for V in num):.4f}"
# default (reflection on the remnant, run O) versus evaluation on the hole before absorption (run OPRE = I0); the convergence table is for the default
def _csvsnr(run, det, M):
    for r_ in csv.DictReader(open(f'{run}/backreaction/backreaction_detectability.csv')):
        if r_['detector'] == det and abs(float(r_['M_msun']) - M) < 1e-6*M: return float(r_['snr_survivor_BR'])
_pkpre, _pkpost = DNpre['survivor']['Boltzmann']['peak'], DN['survivor']['Boltzmann']['peak']; N['prepeak'] = f"{100*(_pkpost/_pkpre - 1):+.0f}"; N['prepeakfac'] = f'{_pkpost/_pkpre:.2f}'
_sr = {d_: _csvsnr(O, d_, M_)/_csvsnr(OPRE, d_, M_) for d_, M_ in (('aLIGO O4', 67.0), ('CE', 300.0), ('ET-D', 1200.0), ('LISA', 3e6), ('DECIGO', 1e5))}
# same-source SNR ratios (remnant vs the hole before absorption) from metric_choice.json; the CSV rows compare equal masses of the two runs instead (within 3%)
_MC0 = json.load(open(f'{O}/figs/metric_choice.json'))[os.path.basename(O.rstrip('/'))]['summary']['snr_post_over_pre']
N['presnr'] = f"{100*(_MC0['aLIGO O4'] - 1):+.0f}"; N['prefaccube'] = f"{_MC0['aLIGO O4']**3:.1f}"; N['prefac'] = f"{_MC0['aLIGO O4']:.2f}"; N['prefacmin'] = f'{min(_MC0.values()):.2f}'; N['prefacmax'] = f'{max(_MC0.values()):.2f}'
assert abs(_sr['aLIGO O4']/_MC0['aLIGO O4'] - 1) < 0.04, ('CSV (equal run mass) and metric_choice (same source) SNR ratios disagree by more than 4%', _sr['aLIGO O4'], _MC0['aLIGO O4'])
N['predip'] = f"{DNpre['survivor']['Boltzmann']['dip_depth']:.3f}"; N['presep'] = f"{DNpre['survivor']['Boltzmann']['hump_sep_M']:.0f}"; N['prepeakB'] = sci(_pkpre, 3)
assert abs(ref['peakB'] - _pkpost) < 1e-3*_pkpost, 'convergence_table V0 row is not the default run'
# ---------------- greybody TD/FD (greybody_td_test.py)
GB = {}
for f_ in os.listdir(f'{A.runs}/greybody_td'):
    if f_.endswith('.json'): g = json.load(open(f'{A.runs}/greybody_td/{f_}')); GB[g['tag']] = g
def gbrow(tag, w):
    rr = min(GB[tag]['rows'], key=lambda r: abs(r['w'] - w)); return rr
for tag in GB:
    for w, lab in ((0.40, '040'), (0.50, '050'), (0.545, '0545'), (0.60, '060')):
        rr = gbrow(tag, w); N[f'gb{tag}{lab}td'] = f"{rr['G_td']:.3f}"; N[f'gb{tag}{lab}fd'] = f"{rr['G_fd']:.3f}"; N[f'gb{tag}{lab}fz'] = f"{rr['G_fd_frozen']:.3f}"; N[f'gb{tag}{lab}w'] = f"{rr['w']:.3f}"
N['lamR'] = f"{GB['K150']['lamR']:.4f}"
# ---------------- waterfall (waterfall_plot.py): SNR-8 reach at fixed source-frame mass, all ten detectors
# Taiji in the reach table and in the cosmology table needs the waterfall and robustness outputs of every template with the Taiji curve (waterfall_plot.py, robustness_checks.py)
TJ_WF = all('Taiji|Boltzmann' in json.load(open(f'{r_}/figs/waterfall_summary.json')) for r_ in (O, OS73, OS84, A.gw_run, f'{A.runs}/T_chi0p90'))
WF = json.load(open(f'{O}/figs/waterfall_summary.json')); WFS = json.load(open(f'{OS73}/figs/waterfall_summary.json')); assert abs(WFS['template']['chi_f'] - P['chif']) < 1e-3
WF = {**WF, **{k: v for k, v in WFS.items() if k.split('|')[0] in SPACE_}}      # space detectors: generic template of the same spin
WKEY = {'aLIGO O4': 'O4', 'aLIGO design': 'Des', 'A+': 'Ap', 'Adv. Virgo': 'AdV', 'KAGRA': 'KAG', 'ET-D': 'ET', 'CE': 'CE', 'LISA': 'LISA', **({'Taiji': 'TJ'} if TJ_WF else {}), 'TianQin': 'TQ', 'DECIGO': 'DEC'}
WLAB = {'aLIGO O4': 'LIGO O4', 'aLIGO design': 'LIGO design', 'A+': 'LIGO A+', 'Adv. Virgo': 'AdV', 'KAGRA': 'KAGRA', 'ET-D': 'ET-D', 'CE': 'CE', 'LISA': 'LISA', 'Taiji': 'Taiji', 'TianQin': 'TianQin', 'DECIGO': 'DECIGO'}
def dlfmt(x): return sig(x, 2) if x < 1e3 else sig(x/1e3, 2) + '\\,G'
def _chg(s): return s
def chgrow(row): return row
wrows = []
for det, k in WKEY.items():
    b = WF[f'{det}|Boltzmann']
    N[f'wfz{k}'] = sig(b['z8_max'], 2); N[f'wfD{k}'] = sig(b['D_L8_Mpc'], 2); N[f'wfM{k}'] = sig(b['M_at_z8_max'], 2) if b['M_at_z8_max'] < 1e4 else sci(b['M_at_z8_max'], 2)
    N[f'wfmax{k}'] = sig(b['snr_max'], 2)
    Mexp = f"{b['M_at_z8_max']:.1e}".split('e'); Mtex = f"${float(Mexp[0]):.1f}\\times10^{{{int(Mexp[1])}}}$" if b['M_at_z8_max'] >= 1e4 else f"{b['M_at_z8_max']:.0f}"
    wrows.append(f"{WLAB[det]} & {sig(b['z8_max'], 2)} & {dlfmt(b['D_L8_Mpc'])} & {Mtex}\\\\")
N['TABLE_WATERFALL'] = '\n'.join(wrows)
# ---------------- expected numbers from astrophysical populations (spin-aware population_rates.py; run_reformed_populations.py)
def _prj(name): return json.load(open(f'{O}/{name}/population_rates.json'))
PRS = {n: _prj(n) for n in ('figs', 'figs_reformed_min', 'figs_reformed_max', 'figs_kc05', 'figs_kc2', 'figs_single', 'figs_fixedspin', 'figs_seed2', 'figs_seed3', 'figs_wideband', 'figs_drop90', 'figs_spin084', 'figs_spin084_min', 'figs_spin084_max', 'figs_heavy084', 'figs_heavy084_min', 'figs_heavy084_max', 'figs_gwtc4', 'figs_mbh_oldgrid', 'figs_b23all', 'figs_b23all_min', 'figs_b23all_max')}
PRmed = PRS['figs']; PM = PRmed['meta']; assert PM['reformed'] and PM['gain_stat'] == 'median' and not PM['fixed_spin']
_tv = PM['templates']['V0']; assert abs(_tv['chi_f'] - P['chif']) < 1e-6 and abs(_tv['chi_settled'] - P['chif']) < 1e-6, 'population sets must use the settled-remnant templates (keyed by the remnant spin)'
assert PRS['figs_fixedspin']['meta']['fixed_spin'] and not PRS['figs_single']['meta']['reformed']
def nfmt(x):
    if x == 0 or not np.isfinite(x): return '0'
    if x < 0.01:
        e = int(np.floor(np.log10(x))); mnt = x/10**e
        return f'{mnt:.0f}\\times10^{{{e}}}' if round(mnt) < 10 else f'1\\times10^{{{e+1}}}'
    return sig(x, 2)
def rfmt(x): return '--' if not np.isfinite(x) else ('$' + (sig(x, 2) if x < 1e4 else sci(x, 1)) + '$')
PKEY = {'aLIGO design': 'Des', 'A+': 'Ap', 'ET-D': 'ET', 'CE': 'CE', 'LISA': 'LISA', 'Taiji': 'TJ', 'TianQin': 'TQ', 'DECIGO': 'DEC'}; MOK = {'pop3': 'pthree', 'Q3_nodelays': 'qnd', 'Q3_delays': 'qd'}; MOK4 = {**MOK, 'HS_nod_SN_high_accr': 'hsn'}
TNOTE = {'aLIGO design': '10 yr', 'A+': '10 yr', 'ET-D': '10 yr', 'CE': '10 yr', 'LISA': '4 yr', 'Taiji': '4 yr', 'TianQin': '5 yr$\\times$50\\%', 'DECIGO': '4 yr'}
KEYS = ('BBH_PLPP', 'pop3', 'Q3_nodelays', 'Q3_delays', 'HS_nod_SN_high_accr')            # BBH_PLPP: stellar-mass BBH population (LVK Default BBH model of GWTC-5.0; key name kept)
HSK = 'HS_nod_SN_high_accr'      # PTA-calibrated model of Barausse et al. (2023), weighted catalogue
KEYS_T = ('BBH_PLPP', 'GW231123like', 'pop3', 'Q3_nodelays', 'Q3_delays', HSK)        # columns of Table tab:rates (GW231123-like: single-event cross-check, not added to the population)
KEYS_POP = ('BBH_PLPP', 'pop3', 'Q3_nodelays', 'Q3_delays'); CATS = ('pop3', 'Q3_nodelays', 'Q3_delays', 'HS_nod_SN_high_accr')
def NM(run, det, thr=None):
    """expected numbers over the mission: SNR > 8 (default, key rates) or another threshold (key rates_by_threshold)"""
    return (PRS[run]['rates'] if thr is None else PRS[run]['rates_by_threshold'][thr])[f'{det}|Boltzmann']['N_mission']
def rr_(det, key, lo='figs_reformed_min', hi='figs_reformed_max', thr=None):
    a, b = NM(lo, det, thr)[key], NM(hi, det, thr)[key]; a_, b_ = nfmt(min(a, b)), nfmt(max(a, b)); return f'${a_}$' if a_ == b_ else f'${a_}$--${b_}$'
def NF(run, thr=None): return (PRS[run]['rates'] if thr is None else PRS[run]['rates_by_threshold'][thr])['DECIGO|Boltzmann']['N_mission_fcut']     # DECIGO signals with line frequency above 0.2 Hz
def rf_(key, thr=None):
    a, b = NF('figs_reformed_min', thr)[key], NF('figs_reformed_max', thr)[key]; a_, b_ = nfmt(min(a, b)), nfmt(max(a, b)); return f'${a_}$' if a_ == b_ else f'${a_}$--${b_}$'
assert all('5' in PRS[n]['rates_by_threshold'] for n in PRS) and all('loudest' in PRS[n] for n in ('figs', 'figs_reformed_min', 'figs_reformed_max')), 'rerun run_reformed_populations.py (SNR > 5 counts and loudest expected signal missing)'
_g231 = PM['GW231123_like']; assert _g231['R'] == [0.08, 0.01, 0.27] and abs(_g231['chi_f'] - 0.84) < 1e-9; N['gwRlo'], N['gwRhi'] = sig(_g231['R'][1]/_g231['R'][0], 2), sig(_g231['R'][2]/_g231['R'][0], 2)
# loudest expected signal: the SNR rho_1 that one source is expected to exceed in the mission (range over phi0)
def _r1(det, cls, sets=('figs_reformed_min', 'figs_reformed_max')):
    v = [PRS[n]['loudest'][det]['rho1'][cls] for n in sets]; fl = PRS['figs']['loudest'][det]['floor']
    if all(x is None for x in v): return f'$<{fl:g}$'
    lo_, hi_ = (sig(x, 2) if x is not None else f'<{fl:g}' for x in (min(v, key=lambda x: -1 if x is None else x), max(v, key=lambda x: -1 if x is None else x)))
    return f'${lo_}$' if lo_ == hi_ else f'${lo_}$--${hi_}$'
for _d, _c in PRS['figs']['loudest'].items():       # the histogram behind rho_1 must reproduce the exact threshold counts where these are not tiny
    for _k, _v in _c['check'].items():
        if _v['exact8'] > 0.05: assert abs(_v['hist8']/_v['exact8'] - 1) < 0.03, (_d, _k, _v)
        if (_v['exact5'] or 0) > 0.05: assert abs(_v['hist5']/_v['exact5'] - 1) < 0.03, (_d, _k, _v)
GROUNDK = ('aLIGO design', 'A+', 'ET-D', 'CE')
prow = ['\\multicolumn{10}{c}{expected number with SNR $>8$}\\\\']; prow5 = ['\\hline\\multicolumn{10}{c}{expected number with SNR $>5$}\\\\']; prowL = ['\\hline\\multicolumn{10}{c}{loudest expected signal: SNR $\\rho_1$ exceeded by one source in $T_{\\rm obs}$}\\\\']
for det, k in PKEY.items():
    R1 = PRmed['rates'][f'{det}|Boltzmann']['R_for_one_detection_Gpc3yr']; R15 = PRmed['rates_by_threshold']['5'][f'{det}|Boltzmann']['R_for_one_detection_Gpc3yr']
    prow.append(f"{WLAB.get(det, det)} & {TNOTE[det]} & " + ' & '.join(rr_(det, key) for key in KEYS_T) + f" & {rfmt(R1['300'])} & {rfmt(R1['1000'])}\\\\")
    prow5.append(f"{WLAB.get(det, det)} & {TNOTE[det]} & " + ' & '.join(rr_(det, key, thr='5') for key in KEYS_T) + f" & {rfmt(R15['300'])} & {rfmt(R15['1000'])}\\\\")
    prowL.append(f"{WLAB.get(det, det)} & {TNOTE[det]} & " + (f"{_r1(det, 'stellar')} & {_r1(det, 'GW231123like')} & -- & -- & -- & --" if det in GROUNDK else
                                                               "-- & -- & " + ' & '.join(_r1(det, mo) for mo in MOK4)) + " & & \\\\")
    if det == 'Taiji': prow[-1], prow5[-1], prowL[-1] = chgrow(prow[-1]), chgrow(prow5[-1]), chgrow(prowL[-1])
    if det == 'DECIGO':                      # usable-band scenario: catalogue signals whose line lies above 0.2 Hz (population_rates.py FCUT; key N_mission_fcut)
        prow.append('\\quad$f_H>0.2$~Hz & 4 yr & -- & -- & ' + ' & '.join(rf_(mo) for mo in MOK4) + ' & & \\\\'); prow5.append('\\quad$f_H>0.2$~Hz & 4 yr & -- & -- & ' + ' & '.join(rf_(mo, '5') for mo in MOK4) + ' & & \\\\')
    for Mx in ('300', '500', '1000', '2000'): N[f'RoneR{Mx}{k}'] = rfmt(R1[Mx]).strip('$')
    for key, mk in (('BBH_PLPP', 'bbh'), ('GW190521like', 'onenine'), ('GW231123like', 'gw'), ('pop3', 'pthree'), ('Q3_nodelays', 'qnd'), ('Q3_delays', 'qd'), (HSK, 'hsn')):
        N[f'R{mk}{k}'] = rr_(det, key).strip('$'); N[f'Rfive{mk}{k}'] = rr_(det, key, thr='5').strip('$')
        N[f'N{mk}{k}'] = nfmt(NM('figs_single', det)[key])
    N[f'Nbbhs{k}'] = nfmt(NM('figs_single', det)['BBH_PLPP'])
    if det in GROUNDK: N[f'rhoone{k}'] = _r1(det, 'stellar').strip('$'); N[f'rhoonegw{k}'] = _r1(det, 'GW231123like').strip('$')
    else:
        for mo, mk in MOK4.items(): N[f'rhoone{mk}{k}'] = _r1(det, mo).strip('$')
N['TABLE_RATES'] = '\n'.join(prow + prow5 + prowL)
# abstract: largest LISA count with SNR > 5 over models and phases, largest loudest-signal SNR in TianQin, and the check behind 'set by the GW231123-like channel at the median phase'
N['RfivemaxLISA'] = nfmt(max(NM('figs_reformed_max', 'LISA', '5')[mo] for mo in MOK4)); assert max(NM(n_, 'LISA', '5')[mo] for n_ in ('figs', 'figs_reformed_min', 'figs_reformed_max') for mo in MOK4) == max(NM('figs_reformed_max', 'LISA', '5')[mo] for mo in MOK4)
N['RfivemaxTJ'] = nfmt(max(NM('figs_reformed_max', 'Taiji', '5')[mo] for mo in MOK4)); assert max(NM(n_, 'Taiji', '5')[mo] for n_ in ('figs', 'figs_reformed_min', 'figs_reformed_max') for mo in MOK4) == max(NM('figs_reformed_max', 'Taiji', '5')[mo] for mo in MOK4)
N['rhoonemaxTQ'] = sig(max(PRS[n_]['loudest']['TianQin']['rho1'][mo] or 0 for n_ in ('figs', 'figs_reformed_min', 'figs_reformed_max') for mo in MOK4), 2)
# ---------------- stellar-mass BBH population: LVK Default BBH model (GWTC-5.0), hyperposterior marginalised (population_rates.py, gwtc_bbh_model.py)
_bm = PM['bbh_model']; assert 'gwtc5' in _bm['hyperposterior'] and _bm['m1_grid'][1] == 300.0, 'the default population set must use the GWTC-5.0 Default BBH hyperposterior'
N['gwtcNev'] = str(_bm['n_events']); N['kappaMed'], N['kappaLo'], N['kappaHi'] = (f'{x:.1f}' for x in (_bm['kappa'][1], _bm['kappa'][0], _bm['kappa'][2])); N['zfreeze'] = f"{_bm['z_freeze']:g}"
_hm = _bm['medians']; N['hmbreak'] = f"{_hm['break_mass']:.0f}"; N['halphaone'] = f"{_hm['alpha_1']:.1f}"; N['halphatwo'] = f"{_hm['alpha_2']:.1f}"; N['hmuchi'] = f"{_hm['mu_chi']:.2f}"; N['hsigchi'] = f"{_hm['sigma_chi']:.2f}"
N['hxi'] = f"{_hm['xi_spin']:.2f}"; N['hmut'] = f"{_hm['mu_spin']:.2f}"; N['hsigt'] = f"{_hm['sigma_spin']:.1f}"; N['hnused'] = str(_bm['n_used'])
_rh = _bm['rate_z0p2_m1_above']['100']; N['Rheavy'] = sig(_rh['mean'], 2); N['Rheavylo'], N['Rheavyhi'] = sig(_rh['lo'], 1), sig(_rh['hi'], 2); N['Rheavymed'] = sig(_rh['median'], 2)
def _bb(det, thr=None, run='figs'): return (PRS[run]['rates'] if thr is None else PRS[run]['rates_by_threshold'][thr])[f'{det}|Boltzmann']
_c5 = _bb('CE', '5'); _o5 = _c5['BBH_detected']; _py = _c5['BBH_PLPP_per_yr']
N['hypCElo'], N['hypCEhi'] = sig(_py['lo']/_py['median'], 2), sig(_py['hi']/_py['median'], 2)          # 5-95% interval of the population posterior relative to the expectation (CE, SNR > 5, median phase)
N['CEshareHundred'] = f"{100*_o5['share_m1_gt_100']:.0f}"; N['CEshareTwoHundred'] = f"{100*_o5['share_m1_gt_200']:.0f}"; N['CEshareSixty'] = f"{100*_o5['share_m1_gt_60']:.0f}"
N['CEmonemed'] = f"{_o5['m1'][1]:.0f}"; N['CEMflo'], N['CEMfmed'], N['CEMfhi'] = (f'{x:.0f}' for x in _o5['M_f']); N['CEzmed'], N['CEzhi'] = sig(_o5['z'][1], 2), sig(_o5['z'][2], 2); N['CEshareZone'] = f"{100*_o5['share_z_gt_1']:.0f}"
_e5 = _bb('ET-D', '5')['BBH_detected']; N['ETshareHundred'] = f"{100*_e5['share_m1_gt_100']:.0f}"
N['gwRratio'] = sig(0.08/_rh['mean'], 1)        # single-event rate of GW231123 over the population rate of primaries above 100 Msun
# every stellar-mass remnant with the spin of GW231123 (sets figs_spin084*): spin dependence of the stellar count
for _n in ('figs_spin084', 'figs_spin084_min', 'figs_spin084_max'):
    _m = PRS[_n]['meta']; assert _m['fixed_spin'] and _m['reformed'] and _m['ref_ground'] == 'GW231123' and 'gwtc5' in _m['bbh_model']['hyperposterior'], _n
def _rs(det, thr):
    a_, b_ = (sig(x, 2) for x in sorted(NM(n_, det, thr)['BBH_PLPP'] for n_ in ('figs_spin084_min', 'figs_spin084_max'))); return a_ if a_ == b_ else f'{a_}$--${b_}'
N['RfivespinCE'], N['RspinCE'], N['RfivespinET'] = _rs('CE', '5'), _rs('CE', None), _rs('ET-D', '5')
N['spinCEfac'] = sig(NM('figs_spin084', 'CE', '5')['BBH_PLPP']/NM('figs', 'CE', '5')['BBH_PLPP'], 2); N['spinCEmed'] = sig(NM('figs_spin084', 'CE', '5')['BBH_PLPP'], 2)
# only the binaries with primary mass above 100 Msun (the range populated by GW231123 alone) with the remnant spin of GW231123, the others with the Default-model spins (sets figs_heavy084*)
_HS = ('figs_heavy084_min', 'figs_heavy084', 'figs_heavy084_max'); _DS = ('figs_reformed_min', 'figs', 'figs_reformed_max')
assert PM.get('heavy_spin') is None
for _n, _d, _gst in zip(_HS, _DS, ('min', 'median', 'max')):
    _m = PRS[_n]['meta']; assert _m['reformed'] and _m['gain_stat'] == _gst and not _m['fixed_spin'] and 'gwtc5' in _m['bbh_model']['hyperposterior'], _n
    assert _m['heavy_spin']['m1_min'] == 100.0 and abs(_m['heavy_spin']['chi_f'] - 0.84) < 1e-3, _n
    for _det in ('aLIGO design', 'A+', 'ET-D', 'CE', 'LISA', 'Taiji', 'TianQin', 'DECIGO'):          # every other population is untouched by the variant
        for _t in (None, '5'): assert all(NM(_n, _det, _t)[k_] == NM(_d, _det, _t)[k_] for k_ in NM(_d, _det, _t) if not k_.startswith('BBH_PLPP')), (_n, _det)
def _rhv(det, thr):
    a_, b_ = (sig(x, 2) for x in sorted(NM(n_, det, thr)['BBH_PLPP'] for n_ in (_HS[0], _HS[2]))); return a_ if a_ == b_ else f'{a_}$--${b_}'
N['RfiveheavyCE'], N['RheavyCE'], N['RfiveheavyET'], N['RheavyET'] = _rhv('CE', '5'), _rhv('CE', None), _rhv('ET-D', '5'), _rhv('ET-D', None)
N['heavyCEmed'] = sig(NM('figs_heavy084', 'CE', '5')['BBH_PLPP'], 2); N['heavyCEfac'] = sig(NM('figs_heavy084', 'CE', '5')['BBH_PLPP']/NM('figs', 'CE', '5')['BBH_PLPP'], 2)
N['heavyETmed'] = sig(NM('figs_heavy084', 'ET-D', '5')['BBH_PLPP'], 2); N['heavyCEshare'] = f"{100*_bb('CE', '5', 'figs_heavy084')['BBH_detected']['share_m1_gt_100']:.0f}"
for _det, _k in (('aLIGO design', 'Des'), ('A+', 'Ap'), ('ET-D', 'ET'), ('CE', 'CE')): N[f'rhooneheavy{_k}'] = _r1(_det, 'stellar', (_HS[0], _HS[2])).strip('$')
N['rhooneheavyETmed'] = sig(PRS['figs_heavy084']['loudest']['ET-D']['rho1']['stellar'], 2); N['rhooneheavyCEmed'] = sig(PRS['figs_heavy084']['loudest']['CE']['rho1']['stellar'], 2)
# the abstract and Sec. VI quote the loudest echo for ET-D in this variant: fewer than one signal above SNR 5 at every phase; and the CE range brackets one
assert max(NM(n_, 'ET-D', '5')['BBH_PLPP'] for n_ in _HS) < 1 and NM(_HS[0], 'CE', '5')['BBH_PLPP'] < 1 < NM(_HS[2], 'CE', '5')['BBH_PLPP']
assert NM(_HS[0], 'CE', '5')['BBH_PLPP'] < NM(_DS[0], 'CE', '5')['BBH_PLPP'], 'least favourable phase: the variant no longer lies below the default (text of Sec. VI)'
# the GW231123-like binary with other remnant spins (key spin_scan of the same sets): SNR of ONE source against its spin
_ss = {g_: PRS[n_]['spin_scan'] for n_, g_ in zip(_HS, ('min', 'median', 'max'))}; _sm = _ss['median']
assert _sm['chi'][-1] == 0.84 and abs(_sm['rho']['CE'][-1] - PRmed['events']['GW231123|CE']) < 1e-9*PRmed['events']['GW231123|CE'], 'spin scan does not end on the GW231123-like reference SNR'
_gs_scan = _sm['rho']['CE'][-1]
N['GchiDMlo'], N['GchiDM'], N['GchiDMhi'] = (f'{x:.2f}' for x in _sm['chi_default_model'])
N['GsCEdmlo'], N['GsCEdm'], N['GsCEdmhi'] = (sig(x, 2) for x in _sm['rho_default_model']['CE']); N['GsETdm'] = sig(_sm['rho_default_model']['ET-D'][1], 2)
N['GsCEdmphilo'], N['GsCEdmphihi'] = sig(_ss['min']['rho_default_model']['CE'][1], 2), sig(_ss['max']['rho_default_model']['CE'][1], 2)
for _c, _k in ((0.65, 'sixfive'), (0.75, 'sevenfive'), (0.80, 'eighty')): N[f'GsCE{_k}'] = sig(_sm['rho']['CE'][_sm['chi'].index(_c)], 2)
assert max(_ss[g_]['rho_default_model']['CE'][1] for g_ in _ss) < 5 < _sm['rho']['CE'][-1], 'a face-on GW231123-like binary with the median Default-model spin is no longer below SNR 5 in CE (text of Sec. VI)'
N['GsCEdmdist'] = sig(_sm['rho_default_model']['CE'][1]/5.0, 1)   # fraction of the distance of GW231123 (Euclidean) at which that echo reaches SNR 5
N['GsCEdmratio'] = sig(_sm['rho']['CE'][-1]/_sm['rho_default_model']['CE'][1], 2)
# the same count with the GWTC-4.0 posterior of the Default model (set figs_gwtc4)
_g4 = PRS['figs_gwtc4']['meta']; assert 'gwtc4' in _g4['bbh_model']['hyperposterior'] and _g4['reformed'] and _g4['gain_stat'] == 'median' and not _g4['fixed_spin']
N['RfiveCEgwtcfour'] = sig(NM('figs_gwtc4', 'CE', '5')['BBH_PLPP'], 2); N['RfiveCEmedphase'] = sig(NM('figs', 'CE', '5')['BBH_PLPP'], 2); N['gwtcfourNev'] = str(_g4['bbh_model']['n_events'])
N['gwtcfourShare'] = f"{100*_bb('CE', '5', 'figs_gwtc4')['BBH_detected']['share_m1_gt_100']:.0f}"
_sh = [_bb('CE', '5', r_)['BBH_detected']['share_m1_gt_100'] for r_ in ('figs', 'figs_reformed_min', 'figs_reformed_max')]; N['CEshareHundredLo'], N['CEshareHundredHi'] = f'{100*min(_sh):.0f}', f'{100*max(_sh):.0f}'; assert min(_sh) > 0.5, f'CE count no longer dominated by m1 > 100 Msun: {_sh}'
# the heavy tail of the population fit rests on GW231123 (heaviest events of the fit, checks/evidence/gwtc5_default_bbh_check.json from extract_gwtc_hyper.py)
_gc = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', 'gwtc5_default_bbh_check.json'))); _hv = _gc['heaviest_events']
assert _gc['n_events_m1_median_gt_100'] == 1 and _hv[0]['event'].startswith('GW231123'), 'GW231123 is no longer the only event above 100 Msun in the population fit'
N['hvmone'] = f"{_hv[0]['m1'][1]:.0f}"; N['hvmonelo'], N['hvmonehi'] = f"{_hv[0]['m1'][0]:.0f}", f"{_hv[0]['m1'][2]:.0f}"; N['hvsecond'] = _hv[1]['event'].split('_')[0]; N['hvsecondm'] = f"{_hv[1]['m1'][1]:.0f}"
assert _gc['dRdm1_max_rel_dev']['median'] < 1e-3 and _gc['dRdq_max_rel_dev']['median'] < 1e-3 and abs(_gc['median_ratio_mine_over_file']['max'] - 1) < 5e-3, 'gwtc_bbh_model.py does not reproduce the LVK differential rates'
# detectors quoted in the abstract: fewer than one signal above SNR 5 from every population (all phases) in LIGO design/A+, ET-D, CE and TianQin; at least one above SNR 8 in DECIGO (Q3 catalogues)
assert all(NM(n_, d_, '5')['BBH_PLPP'] + max(NM(n_, d_, '5')[k_] for k_ in CATS) < 1 for n_ in ('figs', 'figs_reformed_min', 'figs_reformed_max') for d_ in ('aLIGO design', 'A+', 'ET-D', 'CE', 'TianQin')), \
'abstract: a detector listed with fewer than one signal above SNR 5 now has more'
assert min(NM('figs_reformed_min', 'DECIGO')[mo] for mo in ('Q3_nodelays', 'Q3_delays', HSK)) > 1 and max(NM('figs_reformed_max', 'LISA')[mo] for mo in MOK4) < 1
N['NBBHyr'] = sig(PM['N_BBH_per_yr_all']/1e4, 2) + '\\times10^4'
N['Rzlo'], N['Rzmed'], N['Rzhi'] = (sig(PM['R_0p2'][x], 3) for x in ('lo', 'median', 'hi'))
for mo, mk in MOK4.items():
    N[f'catrate{mk}'] = sig(PM['catalogue_rates_per_yr'][mo], 3); N[f'chi{mk}'] = f"{PM['chi_f_quantiles'][mo][2]:.2f}"; N[f'clamp{mk}'] = f"{100*PM['clamped_fraction'][mo]:.0f}"
_cs = PM['chi_f_quantiles']['stellar_all']; N['chiBBHlo'], N['chiBBHmed'], N['chiBBHhi'] = (f'{x:.2f}' for x in _cs)
_tch = sorted(v['chi_f'] for v in PM['templates'].values())
N['chigrid'] = ', '.join('$' + f'{c:.3f}'.rstrip('0') + '$' for c in _tch)
_DSm = PRmed['display']
N['inzCE'] = sig(_DSm['CE']['z_max_rho_fo_gt1'], 2); N['inzET'] = sig(_DSm['ET-D']['z_max_rho_fo_gt1'], 2); N['inCE'] = sig(_DSm['CE']['expected_rho_fo_gt1'], 2); N['inET'] = sig(_DSm['ET-D']['expected_rho_fo_gt1'], 2)
N['inCEeight'] = nfmt(_DSm['CE']['expected_rho_fo_gt8']); N['inETeight'] = nfmt(_DSm['ET-D']['expected_rho_fo_gt8'])
N['inDECpthree'] = str(_DSm['DECIGO|pop3']['n_rho_fo_gt1']); N['inDECqnd'] = str(_DSm['DECIGO|Q3_nodelays']['n_rho_fo_gt1']); N['inDECqd'] = str(_DSm['DECIGO|Q3_delays']['n_rho_fo_gt1'])
for _d, _k in (('aLIGO design', 'Des'), ('A+', 'Ap')): N[f'in{_k}'] = nfmt(_DSm[_d]['expected_rho_fo_gt1'])
_qq = [PRmed['rates']['DECIGO|Boltzmann'][mo + '_detected_quantiles'] for mo in MOK]
N['DECMlo'] = sci(min(q['M_f'][0] for q in _qq), 1); N['DECMhi'] = sci(max(q['M_f'][2] for q in _qq), 1)
N['DECzlo'] = sig(min(q['z'][0] for q in _qq), 1); N['DECzhi'] = sig(max(q['z'][2] for q in _qq), 2); N['DECzmedlo'] = sig(min(q['z'][1] for q in _qq), 2); N['DECzmedhi'] = sig(max(q['z'][1] for q in _qq), 2)
N['DECchilo'] = f"{min(q['chi_f'][0] for q in _qq):.2f}"; N['DECchihi'] = f"{max(q['chi_f'][2] for q in _qq):.3f}"
_s0 = lambda x: '0' if x == 0 else sig(x, 2)          # a realisation without detections is a count of 0 (sig() would print a dash)
N['DECrealpthree'], N['DECrealqnd'], N['DECrealqd'] = (f"{_s0(NM('figs_reformed_min', 'DECIGO')[mo + '_min'])}--{_s0(NM('figs_reformed_max', 'DECIGO')[mo + '_max'])}" for mo in MOK)
_gN = [NM('figs', 'DECIGO')[mo]/NM('figs_single', 'DECIGO')[mo] for mo in MOK]; N['gNDECmin'] = f'{min(_gN):.1f}'; N['gNDECmax'] = f'{max(_gN):.1f}'
N['gNCE'] = f"{NM('figs', 'CE')['BBH_PLPP']/NM('figs_single', 'CE')['BBH_PLPP']:.0f}"
# spin-blind comparison (every source with the GW150914-like template)
N['spinCEf'] = f"{NM('figs', 'CE')['BBH_PLPP']/NM('figs_fixedspin', 'CE')['BBH_PLPP']:.1f}"
_sd = [NM('figs', 'DECIGO')[mo]/NM('figs_fixedspin', 'DECIGO')[mo] for mo in MOK]; N['spinDECmin'] = f'{min(_sd):.1f}'; N['spinDECmax'] = f'{max(_sd):.1f}'
_sl = [NM('figs', 'LISA')[mo]/NM('figs_fixedspin', 'LISA')[mo] for mo in MOK if NM('figs_fixedspin', 'LISA')[mo] > 0]; N['spinLISAmin'] = f'{min(_sl):.0f}'; N['spinLISAmax'] = f'{max(_sl):.0f}'
# width brackets
_BF = json.load(open(f'{O}/population_bracket_factors.json'))
for key, mk in (('pop3', 'pthree'), ('Q3_nodelays', 'qnd'), ('Q3_delays', 'qd')):
    N[f'Rkc{mk}DEC'] = f"{nfmt(NM('figs_kc05', 'DECIGO')[key])}$--${nfmt(NM('figs_kc2', 'DECIGO')[key])}"; N[f'Rmed{mk}DEC'] = nfmt(NM('figs', 'DECIGO')[key])
_fd = [NM(s_, 'DECIGO')[key]/NM('figs', 'DECIGO')[key] for s_ in ('figs_kc05', 'figs_kc2') for key in MOK]
N['kcDECfmin'] = f'{min(max(f_, 1/f_) for f_ in _fd):.0f}'; N['kcDECfmax'] = f'{max(max(f_, 1/f_) for f_ in _fd):.0f}'
_fc = [NM(s_, 'CE')['BBH_PLPP']/NM('figs', 'CE')['BBH_PLPP'] for s_ in ('figs_kc05', 'figs_kc2')]; N['kcCEf'] = f'{np.sqrt(_fc[1]/_fc[0]):.0f}'; N['kcCEfE'] = f"{np.sqrt((_BF['figs_kc2']['amp_scale']/_BF['figs_kc05']['amp_scale'])**3):.0f}"
# Table VI: all scenarios
def zf(z): return r'$\ge20$' if not np.isfinite(z) or z >= 20 else sig(z, 2)
def zr(a, b): za, zb = zf(a), zf(b); return za if za == zb else f'{za}--{zb}'
def reach(run, det): return PRS[run]['reach'][f"{det}|{'T_chi0p73' if det in SPACE_ else 'V0'}"]['z8']
# detection-weighted share of the expected counts that comes from remnants outside the template spin range (evaluated at the edge template)
def _cl(run, det, mo):
    q = PRS[run]['rates'][f'{det}|Boltzmann'].get(f'{mo}_detected_quantiles'); return None if q is None else q['clamped_share']
def _clrange(det, mo):
    v = [_cl(r, det, mo) for r in ('figs_reformed_min', 'figs_reformed_max', 'figs') if _cl(r, det, mo) is not None]
    return (f"{100*min(v):.0f}" if abs(max(v) - min(v)) < 0.0075 else f"{100*min(v):.0f}--{100*max(v):.0f}") if v else '--'
for _det, _tag in (('LISA', 'LISA'), ('Taiji', 'TJ'), ('TianQin', 'TQ'), ('DECIGO', 'DEC'), ('CE', 'CE'), ('ET-D', 'ET')):
    for _mo, _mt in (('pop3', 'pthree'), ('Q3_nodelays', 'qnd'), ('Q3_delays', 'qd')): N[f'cl{_mt}{_tag}'] = _clrange(_det, _mo)
# ground detectors: pop3 gives ET-D no signal above SNR 8 at any phase and CE only a small number, none of it from clamped remnants (the share is undefined where nothing is detected)
_pg = {d_: [NM(r_, d_)['pop3'] for r_ in ('figs_reformed_min', 'figs', 'figs_reformed_max')] for d_ in ('CE', 'ET-D')}
assert max(_pg['ET-D']) == 0 and 0 < max(_pg['CE']) < 0.1 and all((_cl(r_, 'CE', 'pop3') or 0.0) == 0.0 for r_ in ('figs_reformed_min', 'figs', 'figs_reformed_max')), _pg
N['pthreeCEmax'] = sig(max(_pg['CE']), 2)
# ---------------- massive-BH catalogues: generic template grid, the PTA-calibrated model of Barausse et al. (2023) and the other models of that release
assert set(PM['templates_mbh']) == {'T_chi0p40', 'T_chi0p55', 'T_chi0p65', 'T_chi0p73', 'T_chi0p78', 'T_chi0p795', 'T_chi0p81', 'T_chi0p825', 'T_chi0p84', 'T_chi0p90', 'T_chi0p95'} and PM['ref_mbh'] == 'T_chi0p73', 'massive-BH catalogues must use the generic template grid'
assert all(abs(v['eta'] - 0.8/1.8**2) < 1e-6 for v in PM['templates_mbh'].values() if abs(v['chi_f'] - 0.955) > 1e-3), 'generic templates: mass ratio 0.8'
_wc = PM['weighted_catalogues'][HSK]; assert _wc['source_file'] == 'HS-nod-SN-high-accr.dat.bz2'
_b23c = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'populations', 'barausse23', 'CHECKSUMS.json'))); _hi = _b23c['HS-nod-SN-high-accr']; assert _hi['md5_bz2'] == _wc['source_md5']
N['hsnNent'] = sci(_hi['n_entries'], 2); N['hsnzlo'], N['hsnzmed'], N['hsnzhi'] = (sig(x, 2) for x in _hi['z']); N['hsnMlo'], N['hsnMhi'] = sci(_hi['M_tot'][0], 1), sci(_hi['M_tot'][2], 1); N['hsnqmed'] = f"{_hi['q'][1]:.2f}"
N['hsnchilo'], N['hsnchihi'] = f"{_hi['chi_f_HBR'][0]:.2f}", f"{_hi['chi_f_HBR'][2]:.2f}"; N['hsnafindiff'] = f"{_hi['hbr_minus_afin']['p95_abs']:.3f}"
N['hsnrateratio'] = f"{PM['catalogue_rates_per_yr'][HSK]/PM['catalogue_rates_per_yr']['Q3_nodelays']:.0f}"; N['hsnfouryr'] = sig(4*PM['catalogue_rates_per_yr'][HSK], 2)
_qh = PRmed['rates']['DECIGO|Boltzmann'][HSK + '_detected_quantiles']; N['hsnDECMlo'], N['hsnDECMhi'] = sci(_qh['M_f'][0], 1), sci(_qh['M_f'][2], 1); N['hsnDECzlo'], N['hsnDECzmed'], N['hsnDECzhi'] = (sig(x, 2) for x in _qh['z'])
N['hsnDECchilo'], N['hsnDECchimed'], N['hsnDECchihi'] = (f'{x:.2f}' for x in _qh['chi_f']); N['inDEChsn'] = str(_DSm['DECIGO|' + HSK]['n_rho_fo_gt1']); N['inDEChsnall'] = str(_DSm['DECIGO|' + HSK]['n_events'])
N['sbhsnDEC'] = f"{NM('figs_fixedspin', 'DECIGO')[HSK]/NM('figs', 'DECIGO')[HSK]:.1f}"; N['gNhsnDEC'] = f"{NM('figs', 'DECIGO')[HSK]/NM('figs_single', 'DECIGO')[HSK]:.1f}"
N['hsnsingleDEC'] = nfmt(NM('figs_single', 'DECIGO')[HSK]); N['clhsnDEC'] = _clrange('DECIGO', HSK)
# effect of replacing the GW150914-like and GW231123-like runs by generic templates in the massive-BH grid (set figs_mbh_oldgrid: old grid, catalogues only, median phase)
_og = PRS['figs_mbh_oldgrid']; assert _og['meta']['catalogues_only'] and set(_og['meta']['templates_mbh']) >= {'V0', 'GW231123'} and _og['meta']['gain_stat'] == 'median'
_sw = [NM('figs', d_, t_)[mo]/NM('figs_mbh_oldgrid', d_, t_)[mo] - 1 for d_ in ('LISA', 'Taiji', 'TianQin', 'DECIGO') for t_ in (None, '5') for mo in MOK if NM('figs_mbh_oldgrid', d_, t_)[mo] > 0.01]
N['tplswapmax'] = f'{np.ceil(100*max(abs(x) for x in _sw)):.0f}'; assert max(abs(x) for x in _sw) < 0.10, f'template replacement changes the massive-BH counts by more than 10%: {_sw}'
_swD = [NM('figs', 'DECIGO', t_)[mo]/NM('figs_mbh_oldgrid', 'DECIGO', t_)[mo] - 1 for t_ in (None, '5') for mo in MOK]; N['tplswapDEC'] = f'{100*max(abs(x) for x in _swD):.1f}'
# Appendix table: every model of the Barausse et al. (2023) release (sets figs_b23all, _min, _max; catalogues only)
B23L = (('HS_nod_SN_high_accr', 'HS-nod-SN-high-accr (B+20)', None), ('HSnodB20SN', 'HS-nod-SN (B+20)', 'HSnodB20SN_extrapolated'), ('HSnodB20noSN', 'HS-nod-noSN (B+20)', 'HSnodB20noSN_extrapolated'),
        ('LSnodB20SN', 'LS-nod-SN (B+20)', 'LSnodB20SN_extrapolated'), ('LSnodB20noSN', 'LS-nod-noSN (B+20)', 'LSnodB20noSN_extrapolated'), ('HS_nod_B12', 'HS-nod (B12)', 'HS_nod_B12_extrapolated'),
        ('LS_nod_B12', 'LS-nod (B12)', 'LS_nod_B12_extrapolated'), ('Q3nod_K16', 'Q3-nod (K+16)', 'Q3nod_K16_extrapolated'), ('Q3d_K16', 'Q3-d (K+16)', 'Q3d_K16_extrapolated'), ('popIII_K16', 'popIII-d (K+16)', 'popIII_K16_extrapolated'))
_BA = {s_: PRS[n_] for s_, n_ in (('med', 'figs_b23all'), ('min', 'figs_b23all_min'), ('max', 'figs_b23all_max'))}
for s_, d_ in _BA.items(): assert d_['meta']['catalogues_only'] and d_['meta']['reformed'] and d_['meta']['gain_stat'] == {'med': 'median'}.get(s_, s_) and d_['meta']['ref_mbh'] == 'T_chi0p73' and len(d_['meta']['weighted_catalogues']) == 19
def _bn(key, det, thr=None, st='med'): return (_BA[st]['rates'] if thr is None else _BA[st]['rates_by_threshold'][thr])[f'{det}|Boltzmann']['N_mission'][key]
def _br(key, det, thr=None):
    a_, b_ = nfmt(_bn(key, det, thr, 'min')), nfmt(_bn(key, det, thr, 'max')); return f'${a_}$' if a_ == b_ else f'${a_}$--${b_}$'
assert abs(_bn(HSK, 'DECIGO')/NM('figs', 'DECIGO')[HSK] - 1) < 1e-9 and abs(_bn(HSK, 'LISA', '5', 'max')/NM('figs_reformed_max', 'LISA', '5')[HSK] - 1) < 1e-9, 'figs_b23all must reproduce the default sets for the default model'
brow = []; browB = []
for key, lab, ext in B23L:
    m_ = _BA['med']['meta']
    for k_, res in ((key, 'finite'), (ext, 'extrap.')):
        if k_ is None: continue
        brow.append(f"{lab.replace(' (B+20)', '').replace(' (B12)', ' (B12)') if res == 'finite' else ''} & {res} & {sig(m_['catalogue_rates_per_yr'][k_], 3)} & {m_['chi_f_quantiles'][k_][2]:.2f} & {_br(k_, 'LISA')} & {_br(k_, 'LISA', '5')} & {_chg(_br(k_, 'Taiji'))} & {_chg(_br(k_, 'Taiji', '5'))}\\\\")
        browB.append(f"{lab.replace(' (B+20)', '').replace(' (B12)', ' (B12)') if res == 'finite' else ''} & {res} & {_br(k_, 'TianQin', '5')} & {_br(k_, 'DECIGO')} & {_br(k_, 'DECIGO', '5')}\\\\")
N['TABLE_BTWENTYTHREE'] = '\n'.join(brow); N['TABLE_BTWENTYTHREEB'] = '\n'.join(browB)        # two blocks since the Taiji columns were added: the eleven columns do not fit the page width
# the Klein et al. (2016) models in the two distributions: GWToolbox realisations (main text) against the weighted files of the 2023 release (same template grid, median phase)
_kk = {'Q3_nodelays': 'Q3nod_K16', 'Q3_delays': 'Q3d_K16', 'pop3': 'popIII_K16'}
_kr = {mo: _bn(k_, 'DECIGO')/NM('figs', 'DECIGO')[mo] for mo, k_ in _kk.items()}; N['kcmpqnd'], N['kcmpqd'], N['kcmppthree'] = (f"{_kr[mo]:.2f}" for mo in ('Q3_nodelays', 'Q3_delays', 'pop3'))
_allD = [_bn(k_, 'DECIGO', '5', s_) for s_ in ('min', 'max') for key, lab, ext in B23L for k_ in (key, ext) if k_]; N['btDECmin'], N['btDECmax'] = nfmt(min(_allD)), nfmt(max(_allD))
_allT = [_bn(k_, 'Taiji', '5', s_) for s_ in ('min', 'max') for key, lab, ext in B23L for k_ in (key, ext) if k_]; N['btTJmin'], N['btTJmax'] = nfmt(min(_allT)), nfmt(max(_allT))
_allL = [_bn(k_, 'LISA', '5', s_) for s_ in ('min', 'max') for key, lab, ext in B23L for k_ in (key, ext) if k_]; N['btLISAmin'], N['btLISAmax'] = nfmt(min(_allL)), nfmt(max(_allL))
N['btLSSNDEC'] = _br('LSnodB20SN', 'DECIGO', '5');   # a range keeps its own math delimiters ('$a$--$b$'): '--' inside one math expression prints two minus signs
N['btHSSNDEC'] = _br('HSnodB20SN', 'DECIGO', '5').replace('$', ''); N['btHSSNxDEC'] = _br('HSnodB20SN_extrapolated', 'DECIGO', '5').replace('$', '')
_decq = PRS['figs']['rates']['DECIGO|Boltzmann']['pop3_detected_quantiles']; N['DECpthreeChiMed'] = f"{_decq['chi_f'][1]:.3f}"; N['DECpthreeChi95'] = f"{_decq['chi_f'][2]:.3f}"
def _valid(run, det, mo): return NM(run, det)[mo]*(1 - (_cl(run, det, mo) or 0.0))     # no detections: share undefined, count zero
def _vfmt(v): return '0' if v <= 0 else sig(v, 2)
N['RpthreeDECvalid'] = f"{_vfmt(_valid('figs_reformed_min', 'DECIGO', 'pop3'))}--{_vfmt(_valid('figs_reformed_max', 'DECIGO', 'pop3'))}"
N['RpthreeTJvalid'] = f"{_vfmt(_valid('figs_reformed_min', 'Taiji', 'pop3'))}--{_vfmt(_valid('figs_reformed_max', 'Taiji', 'pop3'))}"
N['RpthreeLISAvalid'] = f"{_vfmt(_valid('figs_reformed_min', 'LISA', 'pop3'))}--{_vfmt(_valid('figs_reformed_max', 'LISA', 'pop3'))}"
N['chiTmax'] = f"{PM['templates']['T_chi0p95']['chi_f']:.3f}"

SCEN = (('single', 'figs_single', 'figs_single'), ('re-formed', 'figs_reformed_min', 'figs_reformed_max'),
        ('$k_c\\to0.5k_c$', 'figs_kc05', 'figs_kc05'), ('$k_c\\to2k_c$', 'figs_kc2', 'figs_kc2'), ('wide-band norm.', 'figs_wideband', 'figs_wideband'), ('no $\\chi_f=0.90$ template', 'figs_drop90', 'figs_drop90'), (f"all $\\chi_f={P['chif']:.2f}$", 'figs_fixedspin', 'figs_fixedspin'))
srows = []
for det in ('ET-D', 'CE', 'LISA', 'Taiji', 'TianQin', 'DECIGO'):
    for i_, (lab, lo, hi) in enumerate(SCEN):
        za, zb = reach(lo, det), reach(hi, det)
        srows.append(f"{det if i_ == 0 else ''} & {lab} & " + ' & '.join(rr_(det, key, lo, hi) for key in KEYS) + f" & {zr(min(za, zb), max(za, zb))}\\\\")
        if det == 'Taiji': srows[-1] = chgrow(srows[-1])
    srows.append('\\hline')
N['TABLE_REFORMED'] = '\n'.join(srows[:-1])
# ---------------- in-band phase and absorption time (inband_phase_checks.py), window table (window_sensitivity.py), population bracket
# ---------------- which hole carries the reflection: timing and the arrival variant (arrival_reflection_check.py)
AR = json.load(open(f'{O}/figs/arrival_reflection.json'))
for _p, _n in (('', 'GW150914-like'), ('G', 'GW231123-like')):
    _a = AR[_n]; _v = _a['variant']; assert _a['front']['spacelike'] and _a['threshold']['spacelike'] and abs(_v['snr_ratio_max'] - _v['snr_ratio_min']) < 0.01 and abs(_v['peak_ratio'] - _v['snr_ratio_min']) < 0.01
    N[_p + 'arLP'] = f"{_a['layer_over_packet']:.1f}"; N[_p + 'arPlen'] = f"{_a['packet_len']:.0f}"; N[_p + 'arMeetThr'] = f"{_a['threshold']['meets_tail_within']:.0f}"; N[_p + 'arMeetFront'] = f"{_a['front']['meets_tail_within']:.0f}"
    N[_p + 'arLeft'] = f"{_a['front']['layer_left_settled']:.0f}"; N[_p + 'arDtBL'] = f"{_a['front']['dt_BL']:.0f}"; N[_p + 'arDr'] = f"{_a['front']['drstar']:.0f}"
    N[_p + 'arBset'] = f"{_v['boltzmann_settled_edge']:.2f}"; N[_p + 'arBmin'] = f"{_v['boltzmann_arrival_min']:.2f}"; N[_p + 'arBmax'] = f"{_v['boltzmann_arrival_max']:.2f}"
    N[_p + 'arPeak'] = f"{_v['peak_ratio']:.2f}"; N[_p + 'arSnr'] = f"{_v['snr_ratio']['aLIGO O4']:.2f}"; N[_p + 'arDip'] = f"{_v['dip_variant']:.3f}"; N[_p + 'arDipDef'] = f"{_v['dip_default']:.3f}"
assert abs(AR['GW150914-like']['variant']['dip_default'] - DN['survivor']['Boltzmann']['dip_depth']) < 3e-3, 'default of arrival_reflection_check.py must reproduce the survivor dip of the paper'
R2 = json.load(open(f'{O}/inband_phase_checks.json')); WS_ = json.load(open(f'{O}/figs/window_sensitivity.json'))   
_ab = R2['absorption']; N['dtabs'] = f"{_ab['dt_abs_M']:.0f}"; N['invkc'] = f"{_ab['inv_kc_M']:.0f}"
N['qad'] = f"{float(N['dOmHkc'])/(R2['k_c']*_ab['dt_abs_M']):.0f}" if 'dOmHkc' in N else '--'
_ph = {(r['n'], round(r['beta'], 3)): r for r in R2['phase']['rows']}
N['phqhalf'] = f"{_ph[(2, 0.5)]['match_to_const_B']:.3f}"; N['phqone'] = f"{_ph[(2, 1.0)]['match_to_const_B']:.3f}"; N['phqpi'] = f"{_ph[(2, 3.142)]['match_to_const_B']:.2f}"
N['phqhalfrho'] = f"{_ph[(2, 0.5)]['rho_dist_to_const']:.0f}"; N['phqpidip'] = f"{_ph[(2, 3.142)]['dip_depth']:.2f}"; N['phqpihalfsep'] = f"{_ph[(2, 1.571)]['hump_sep_M']:.0f}"
N['phcpihr'] = f"{_ph[(3, 3.142)]['hump_ratio']:.2f}"; N['phcone'] = f"{_ph[(3, 1.0)]['match_to_const_B']:.3f}"; N['phlinshift'] = f"{_ph[(1, 1.0)]['node_minus_echo_M'] - R2['phase']['constant']['node_minus_echo_M']:.0f}"
_w0 = WS_['V0']; N['bandshare'] = f"{100*_w0['band_share']:.1f}"
assert abs(_w0['L_star'] - DN['L_star']) < 0.02 and abs(_w0['k_c']/DN['k_c'] - 1) < 1e-4, 'window_sensitivity.py must use the mapping of the run (pre_absorption_mapping): its nominal L_* differs from the default run'
N['wERDnom'], N['wERDzero'], N['wERDten'] = (f"{WS_[k_]['E_RD_Msun']:.2f}" for k_ in ('V0', 'W_start0', 'W_start10')); assert N['wERDnom'] == N['ERD']      # energies quoted in Appendix C and in the error budget (were hard-coded)
N['wstartzero'] = f"{WS_['W_start0']['equalE']['peak_rel_nominal']:.2f}"; N['wstartten'] = f"{WS_['W_start10']['equalE']['peak_rel_nominal']:.2f}"
_wl = [WS_[k]['equalE']['peak_rel_nominal'] for k in ('W_len4', 'W_len16')]; N['wlenmin'] = f"{min(_wl):.3f}"; N['wlenmax'] = f"{max(_wl):.3f}"
_eq = [WS_[k]['equalPsi4']['peak_rel_nominal'] for k in WS_]; N['eqpsimin'] = f"{min(_eq):.3f}"; N['eqpsimax'] = f"{max(_eq):.3f}"
_bs = [WS_[k]['band_share'] for k in WS_]; N['bandsharemin'] = f"{100*min(_bs):.1f}"; N['bandsharemax'] = f"{100*max(_bs):.1f}"
wrow = []
for k in ('V0', 'W_len4', 'W_len16', 'W_start0', 'W_start10'):
    e = WS_[k]; q = e['equalE']; p4 = e['equalPsi4']
    SHORT = {'V0': 'nominal', 'W_len4': 'short ramp', 'W_len16': 'long ramp', 'W_start0': 'start at peak', 'W_start10': 'start $+10M_f$'}
    wrow.append(f"{SHORT[k]} & ${e['tau0']:+.0f}$ & ${e['wlen']:.0f}$ & {e['E_RD_Msun']:.2f} & {100*e['band_share']:.1f} & {e['L_star']:.1f} & {q['peak_rel_nominal']:.3f} & "
                f"{q['snrB CE 300']:.2f} & {q['snrB DECIGO 100000']:.0f} & {p4['peak_rel_nominal']:.3f}\\\\")
N['TABLE_WINDOW'] = '\n'.join(wrow)
N['fcsup'] = f"{1.3*float(N['fc']):.1f}" if 'fc' in N else '--'
# ---------------- re-formed surface and cavity modes (cavity_modes.py, reformed_cavity.py, run_reformed_populations.py, maggio_modes_quick.py)
CM = json.load(open(f'{O}/cavity_modes.json')); RC0 = json.load(open(f'{O}/reformed_cavity.json')); RCpre = json.load(open(f'{OPRE}/reformed_cavity.json'))
MM = json.load(open(f'{O}/maggio_modes.json'))
_r = CM['rows']; N['isoAmin'] = f"{100*min(x['modesA_sum_snr2_frac'] for x in _r):.0f}"; N['isoAmax'] = f"{100*max(x['modesA_sum_snr2_frac'] for x in _r):.0f}"
N['nearAmin'] = f"{100*min(x['nearA_sum_snr2_frac'] for x in _r):.2f}"; N['nearAmax'] = f"{100*max(x['nearA_sum_snr2_frac'] for x in _r):.1f}"
_Q = [m['Q'] for x in _r for m in x['modesC'] if m['Q'] < 1e6]; N['Qmin'] = f"{min(_Q):.0f}"; N['Qmax'] = f"{max(_Q):.0f}"
N['Csummin'] = f"{100*min(x['C_sum_snr2_frac'] for x in _r):.0f}"; N['Csummax'] = f"{100*max(x['C_sum_snr2_frac'] for x in _r):.0f}"
def _best(det):
    rr = [x for x in _r if x['det'] == det]; b = [max(m['snr'] for m in x['modesC']) for x in rr]
    return min(b), max(b), rr[0]['snr_survivor_B'], [m['snr'] for x in rr for m in x['modesC'] if abs(m['k_over_kc']) > 1.1 and m['Q'] < 1e6]   # band-edge modes; unresolved threshold crossings (Q > 1e6) excluded
for det, kk in (('CE', 'CE'), ('DECIGO', 'DEC')):
    lo, hi, sb, weak = _best(det); N[f'best{kk}lo'] = sig(lo, 2); N[f'best{kk}hi'] = sig(hi, 2); N[f'surv{kk}'] = sig(sb, 2)
    N[f'weak{kk}lo'] = sig(min(weak), 2); N[f'weak{kk}hi'] = sig(max(weak), 2)
_k0 = [m for x in _r if x['det'] == 'CE' for m in x['modesC'] if m['Q'] > 1e6]; N['QzeroCE'] = sci(_k0[0]['Q'], 1) if _k0 else '--'; N['snrzeroCE'] = sig(_k0[0]['snr'], 2) if _k0 else '--'
N['eqthirtymin'] = f"{min(x['ratio_exact_eq30'] for x in MM['rows']):.0f}"; N['eqthirtymax'] = f"{max(x['ratio_exact_eq30'] for x in MM['rows']):.0f}"
MMG = json.load(open(f'{A.gw_run}/maggio_modes.json'))      # the same comparison for the GW231123-like remnant (python maggio_modes_quick.py ../runs/GW231123)
N['Geqthirtymin'] = f"{min(x['ratio_exact_eq30'] for x in MMG['rows']):.0f}"; N['Geqthirtymax'] = f"{max(x['ratio_exact_eq30'] for x in MMG['rows']):.0f}"
for _p, _m in (('', MM), ('G', MMG)):      # exact amplification Z = |R_BH|^2 - 1 at the modes q = 1-5 [%], their frequency, and Boltzmann damping rate over perfect-surface growth rate
    _zz = [100*x['Z_exact'] for x in _m['rows']]; _dd = [x['damping_over_growth'] for x in _m['rows']]; _ww = [x['MwR'] for x in _m['rows']]
    N[_p + 'magZlo'], N[_p + 'magZhi'] = sig(min(_zz), 2), sig(max(_zz), 2); N[_p + 'magDampLo'], N[_p + 'magDampHi'] = f"{min(_dd):.0f}", f"{max(_dd):.0f}"; N[_p + 'magMw'] = f"{np.mean(_ww):.2f}"
    assert all(x['MwI_exact_perfect'] > 0 > x['MwI_exact_boltzmann'] and x['MwR'] < _m['mOmega_H'] for x in _m['rows']), 'modes q = 1-5 must lie below threshold, grow with a perfect surface and decay with the Boltzmann surface'
    assert all(abs(x['Z_exact']/x['Z_lowfreq']/x['ratio_exact_eq30'] - 1) < 0.02 for x in _m['rows']), 'the ratio of growth rates must be the ratio of amplifications (round-trip delay within 2% of 2|r*_wall|)'
    assert max(abs(w_ - np.mean(_ww)) for w_ in _ww) < 0.012, 'modes q = 1-5 are quoted at one frequency'
assert N['magMw'] == '0.42', N['magMw']
N['gainBmin'], N['gainBmax'] = (f"{v:.2f}" for v in RC0['gain_boltzmann_range']); N['gainBpremin'], N['gainBpremax'] = (f"{v:.2f}" for v in RCpre['gain_boltzmann_range'])
N['gainBmed'] = f"{np.median(np.array(RC0['gain_boltzmann'])):.2f}"
_dc = RC0['detector_check']; N['gaindetdiff'] = f"{100*max(abs(c['gain_det']/c['gain_flat'] - 1) for c in _dc):.1f}"
_cb = RC0['vs_N']['Boltzmann']; _N = _cb['N']
def _gp(c, n, s): return c['gain_min' if s == 'min' else 'gain_max'][_N.index(n)]
N['gBtenmin'], N['gBtenmax'] = sig(_gp(_cb, 10, 'min'), 2), sig(_gp(_cb, 10, 'max'), 2)
_F0 = json.load(open(f'{O}/figs/fig0_imr_echo.json')); N['hpeak'] = sci(_F0['h_peak_410Mpc'], 2)
_dp = _F0['dip']; N['dipsingle'] = f"{_dp['single_B_zero']['depth']:.3f}"; N['diprf'] = f"{_dp['reformed_B_zero']['depth']:.3f}"
# dip of the FIRST echo with the causal filter: taken from the single reflection (in the re-formed train of the GW231123-like source the two largest lobes are later bounces)
N['figCausalDip'] = f"{_dp['single_B_causal']['u_min_minus_ue']:.0f}"; N['GfigCausalDip'] = f"{_F0['event2']['dip']['single_B_causal']['u_min_minus_ue']:.0f}"
N['diff2ue'] = f"{100*_F0['diff_before_2ue']['max_abs_diff_over_single_peak']:.0f}"; N['Gdiff2ue'] = f"{100*_F0['event2']['diff_before_2ue']['max_abs_diff_over_single_peak']:.0f}"
N['dipshift'] = f"{_dp['reformed_B_zero']['u_min_minus_ue'] - _dp['single_B_zero']['u_min_minus_ue']:+.0f}"
# stability of the re-formed Boltzmann surface versus spin (reformed_cavity.py --loop-runs)
_LG = {x['run']: x for x in RC0['loop_gain_vs_spin']}; _ok = [x for x in RC0['loop_gain_vs_spin'] if x['run'] != 'T_chi0p97']
N['stabV0'] = sig(_LG['V0']['s_flux'], 2); N['stabG'] = sig(_LG['GW231123']['s_flux'], 2); _sm = max(_ok, key=lambda x: x['s_flux'])
N['stabmax'] = sig(_sm['s_flux'], 2); N['stabmaxchi'] = f"{_sm['chi_f']:.3f}".rstrip('0'); assert _sm['chi_f'] == max(x['chi_f'] for x in _ok), 'largest stability index is expected at the highest remnant spin'
# a chi_f = 0.975 template is not part of the paper: its barrier data violate |R_BH|^2 + Gamma = 1 by ~8% in band
assert 'T_chi0p97' not in _LG and all(x['s_flux'] < 1 and x['s_raw'] < 1 for x in RC0['loop_gain_vs_spin']) and max(x['flux_residual_band'] for x in RC0['loop_gain_vs_spin']) < 0.01, 'stability panel of Fig. 6 must contain only the validated templates'
# ================= RE-FORMED SURFACE AS THE DEFAULT (Boltzmann N -> inf, range over phi0; single reflection = comparison, suffix s)
import sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import echo_common as _ec
def gB(M, st='median', det=None): return float(_ec.reformed_gain(M, 'Boltzmann', st, path=os.path.abspath(f"{OS73 if det in SPACE_ else O}/reformed_cavity.json")))
def rng2(a, b, n=2):
    a_, b_ = sig(min(a, b), n), sig(max(a, b), n); return a_ if a_ == b_ else f'{a_}--{b_}'
def rfB(det, M): v = snr(det, M, 'snr_survivor_boltzmann'); return [v*gB(M, st, det) for st in ('min', 'median', 'max')]
# generic template against the rescaled GW150914-like run in the space detectors: re-formed SNR (min, median, max over phi0) wherever the SNR exceeds 0.01
_ss = [float(r['snr_survivor_BR'])*gB(float(r['M_msun']), st_, r['detector'])/(snr_ref(r['detector'], float(r['M_msun']), 'snr_survivor_boltzmann')*gB(float(r['M_msun']), st_)) - 1
       for r in PD for st_ in ('min', 'median', 'max') if r['detector'] in SPACE_ and snr_ref(r['detector'], float(r['M_msun']), 'snr_survivor_boltzmann') > 1e-2]
N['spaceswapmax'] = f'{max(0.1, np.ceil(1000*max(abs(x) for x in _ss))/10):.1f}'; assert max(abs(x) for x in _ss) < 0.05; print('generic vs reference space SNR, max rel diff:', max(abs(x) for x in _ss))
# Table I (ET-D and CE, both reference shapes) is built further down, after the GW231123-like run is loaded (TABLE_SNR)
def spacelist(det, Ms): return ', '.join(f"{sig(rfB(det, M)[1])} [{sig(snr(det, M, 'snr_survivor_boltzmann'))}]" for M in Ms)
N['LISAlist'] = spacelist('LISA', [1e6, 3e6, 1e7, 3e7]); N['TJlist'] = spacelist('Taiji', [1e6, 3e6, 1e7, 3e7]); N['TQlist'] = spacelist('TianQin', [1e6, 3e6, 1e7]); N['DEClist'] = spacelist('DECIGO', [1e4, 3e4, 1e5, 3e5, 1e6])
for d, key in (('aLIGO O4', 'O4'), ('aLIGO design', 'Des'), ('A+', 'Ap'), ('Adv. Virgo', 'AdV'), ('KAGRA', 'KAG'), ('ET-D', 'ET'), ('CE', 'CE')):
    N[f'S62{key}s'] = sig(snr(d, 67.0, 'snr_survivor_boltzmann')); N[f'S62{key}'] = sig(rfB(d, 67.0)[1])
    N[f'D8{key}'] = sig(410.0*rfB(d, 67.0)[1]/8.0); N[f'D8{key}s'] = sig(410.0*snr(d, 67.0, 'snr_survivor_boltzmann')/8.0)
N['gsixtwomed'], N['gsixtwomin'], N['gsixtwomax'] = (f'{gB(67.0, st):.2f}' for st in ('median', 'min', 'max'))
for nm_, det, M in (('CE300', 'CE', 300.0), ('CE500', 'CE', 500.0), ('ET1200', 'ET-D', 1200.0), ('ET2000', 'ET-D', 2000.0), ('LISA3e6', 'LISA', 3e6), ('TJ3e6', 'Taiji', 3e6), ('DEC1e5', 'DECIGO', 1e5)):
    b = rfB(det, M); N[f'{nm_}B'] = rng2(b[0], b[2]); N[f'{nm_}Bs'] = sig(snr(det, M, 'snr_survivor_boltzmann'))
def window8(det):
    Ms = sorted({float(r['M_msun']) for r in PD if r['detector'] == det}); ok = [M for M in Ms if rfB(det, M)[1] > 8]
    return (ok[0], ok[-1]) if ok else (float('nan'), float('nan'))
def mtex(M): e = int(np.floor(np.log10(M))); m = M/10**e; return f'10^{{{e}}}' if abs(m - 1) < 1e-6 else f'{m:.0f}\\times10^{{{e}}}'
for det, kk in (('DECIGO', 'DEC'), ('TianQin', 'TQ'), ('LISA', 'LISA'), ('Taiji', 'TJ')):
    a, b = window8(det); N[f'win{kk}'] = f'${mtex(a)}$--${mtex(b)}$' if np.isfinite(a) else '--'
    N[f'max{kk}'] = sig(max(rfB(det, float(r['M_msun']))[1] for r in PD if r['detector'] == det), 2)
assert max(rfB('TianQin', M)[1] for M in (1e6, 3e6)) > 8, 'TianQin statement in the text no longer holds'
_tqs = max(snr('TianQin', M, 'snr_survivor_boltzmann') for M in (1e6, 3e6, 1e7)); N['TQsingle'] = ('stays below 8 for a single reflection and' if _tqs < 8 else f'reaches {sig(_tqs, 2)} at $3\\times10^6\\,\\Msun$ for a single reflection and')
_GBa = np.array(RC0['gain_boltzmann']); N['rgBlo'] = f"{(_GBa.min(1)/np.median(_GBa, 1)).min():.2f}"; N['rgBhi'] = f"{(_GBa.max(1)/np.median(_GBa, 1)).max():.2f}"
# Table III (cosmology): re-formed (range over phi0), single reflection
crow = []
for key, lab in (('CE 300', 'CE, $300$'), ('CE 600', 'CE, $600$'), ('ET-D 1200', 'ET-D, $1200$'), ('LISA 3e+06', 'LISA, $3\\times10^6$'), ('LISA 1e+07', 'LISA, $10^7$'), ('Taiji 3e+06', 'Taiji, $3\\times10^6$'), ('DECIGO 100000', 'DECIGO, $10^5$')):
    if key not in CO: continue                # Taiji row: needs robustness_checks.py rerun with the Taiji curve
    c = CO[key]; b = c['Boltzmann']; rb = c['reformed_Boltzmann']
    crow.append(f"{lab} & {rng2(rb['min']['snr'][2], rb['max']['snr'][2])} & {sig(b['snr'][2])} & {zr(rb['min']['z_horizon'], rb['max']['z_horizon'])} & {sig(b['z_horizon'], 2)} & "
                f"{rng2(rb['min']['DL_horizon_Mpc']/1e3, rb['max']['DL_horizon_Mpc']/1e3)}\\\\")
    if key.startswith('Taiji'): crow[-1] = chgrow(crow[-1])
N['TABLE_COSMO'] = '\n'.join(crow)
for key, kk in (('CE 300', 'CE300'), ('LISA 3e+06', 'LISA'), ('DECIGO 100000', 'DEC')):
    c = CO[key]; N[f'z{kk}'] = zr(c['reformed_Boltzmann']['min']['z_horizon'], c['reformed_Boltzmann']['max']['z_horizon']); N[f'z{kk}s'] = sig(c['Boltzmann']['z_horizon'], 2)
_dd = CO['DECIGO 100000']['reformed_Boltzmann']; N['DLDEC'] = rng2(_dd['min']['DL_horizon_Mpc']/1e3, _dd['max']['DL_horizon_Mpc']/1e3)
# Table IV (waterfall) for three spins
WFG = json.load(open(f'{A.gw_run}/figs/waterfall_summary.json')); WFN = json.load(open(f'{A.runs}/T_chi0p90/figs/waterfall_summary.json'))
WFGS = json.load(open(f'{OS84}/figs/waterfall_summary.json')); assert abs(WFGS['template']['chi_f'] - 0.84) < 1e-3; WFG = {**WFG, **{k: v for k, v in WFGS.items() if k.split('|')[0] in SPACE_}}
assert abs(WFN['template']['chi_f'] - 0.90) < 1e-3 and abs(WFG['template']['chi_f'] - 0.84) < 1e-3 and abs(WF['template']['chi_f'] - P['chif']) < 1e-6, 'waterfall summaries must come from the settled-remnant templates'
def wz(W, det): return zr(W[f'{det}|Boltzmann|reformed_min']['z8_max'], W[f'{det}|Boltzmann|reformed_max']['z8_max'])
wrows = []
for det, k in WKEY.items():
    sb = WF[f'{det}|Boltzmann']; bm = WF[f'{det}|Boltzmann|reformed_median']
    N[f'wfz{k}'] = wz(WF, det); N[f'wfzS{k}'] = sig(sb['z8_max'], 2); N[f'wfz{k}G'] = wz(WFG, det); N[f'wfz{k}N'] = wz(WFN, det)
    N[f'wfD{k}'] = sig(bm['D_L8_Mpc'], 2); N[f'wfM{k}'] = sig(bm['M_at_z8_max'], 2) if bm['M_at_z8_max'] < 1e4 else sci(bm['M_at_z8_max'], 2)
    Mexp = f"{bm['M_at_z8_max']:.1e}".split('e'); Mtex = f"${float(Mexp[0]):.1f}\\times10^{{{int(Mexp[1])}}}$" if bm['M_at_z8_max'] >= 1e4 else f"{bm['M_at_z8_max']:.0f}"
    wrows.append(f"{WLAB[det]} & {N[f'wfz{k}']} & {N[f'wfzS{k}']} & {Mtex} & {N[f'wfz{k}G']} & {N[f'wfz{k}N']}\\\\")
    if det == 'Taiji': wrows[-1] = chgrow(wrows[-1])
N['TABLE_WATERFALL'] = '\n'.join(wrows)
# ---------------- Taiji phrases that depend on the regenerated reach, cosmology and noise-curve outputs (empty until those outputs contain Taiji)
N['TJndet'] = _chg('eleven') if TJ_WF else 'ten'
if TJ_WF: N['TJwfA'] = _chg(f" Taiji $z=${N['wfzTJ']} near ${N['wfMTJ']}\\,\\Msun$,"); N['TJwfN'] = _chg(f", Taiji {N['wfzTJN']}"); N['TJwfC'] = _chg(f", {N['wfzTJ']} for Taiji")
else: N['TJwfA'] = N['TJwfN'] = N['TJwfC'] = ''
if 'Taiji 3e+06' in CO:
    _c = CO['Taiji 3e+06']; N['TJcosmoA'] = _chg(f" and $z=${zr(_c['reformed_Boltzmann']['min']['z_horizon'], _c['reformed_Boltzmann']['max']['z_horizon'])} in Taiji"); N['TJcosmoB'] = _chg(f", {sig(_c['Boltzmann']['z_horizon'], 2)}")
    _cl_ = CO['LISA 3e+06']; assert _c['reformed_Boltzmann']['max']['z_horizon'] < _cl_['reformed_Boltzmann']['min']['z_horizon'] and _c['Boltzmann']['snr'][2] > _cl_['Boltzmann']['snr'][2], 'Taiji/LISA remark of the cosmology paragraph no longer holds'
    N['TJcosmoC'] = ' ' + _chg(f"At this mass the Taiji reach is smaller than that of LISA although its SNR at low redshift is larger, because the redshifted line moves to ${1e3*DN['f_H_Hz']*P['Mf']/3e6/(1 + _c['reformed_Boltzmann']['max']['z_horizon']):.1f}$~mHz, where its confusion-noise fit is the higher one [Fig.~\\ref{{fig:robust}}(c)].")
else: N['TJcosmoA'] = N['TJcosmoB'] = N['TJcosmoC'] = ''
_pvp = f'{A.runs}/psd_validation/space_curve_ratios.json'; _pv = {r_['check']: r_ for r_ in json.load(open(_pvp))['space_ratios']} if os.path.exists(_pvp) else {}
if 'Taiji (4-yr confusion)' in _pv and 'Taiji (instrument)' in _pv:
    _dv = max(abs(v_ - 1) for c_ in ('Taiji (instrument)', 'Taiji (4-yr confusion)') for k_, v_ in _pv[c_].items() if k_.startswith('ratio_at_')); assert _dv < 0.01, f'Taiji curve differs from the pycbc model by {_dv}'
    N['TJpsdSentence'] = _chg(f"Our Taiji curve agrees with the \\texttt{{pycbc}} analytical Taiji model, without and with the four-year confusion noise, to within ${max(0.1, np.ceil(1000*_dv)/10):.1f}\\%$.") + ' '; N['TJpsdCap'] = _chg(', Taiji (without and with the confusion noise)')
else: N['TJpsdSentence'] = N['TJpsdCap'] = ''
N['TJfTen'] = f"{1e3*DN['f_H_Hz']*P['Mf']/1e7:.1f}"
_tc = [NM('figs', 'Taiji', '5')[mo]/NM('figs', 'LISA', '5')[mo] for mo in ('Q3_nodelays', 'Q3_delays', HSK)]; N['TJcntLo'], N['TJcntHi'] = f'{min(_tc):.0f}', f'{max(_tc):.0f}'; assert min(_tc) > 2
_wg = [WF[f'{d}|Boltzmann|reformed_median']['z8_max']/WF[f'{d}|Boltzmann']['z8_max'] for d in WKEY if WF[f'{d}|Boltzmann|reformed_median']['z8_max'] < 19.9]; N['wfgainmin'] = f'{min(_wg):.1f}'; N['wfgainmax'] = f'{max(_wg):.1f}'
_ws = [WFN[f'{d}|Boltzmann|reformed_median']['z8_max']/WF[f'{d}|Boltzmann|reformed_median']['z8_max'] for d in WKEY if WFN[f'{d}|Boltzmann|reformed_median']['z8_max'] < 19.9]; N['wfspinmin'] = f'{min(_ws):.1f}'; N['wfspinmax'] = f'{max(_ws):.1f}'
# ================= GW231123-like reference source (runs/GW231123)
_GO = A.gw_run; PG = json.load(open(f'{_GO}/params.json')); BG = json.load(open(f'{_GO}/params_for_backreaction.json'))
_GPRE = A.gw_pre_run; PGI = json.load(open(f'{_GPRE}/params.json')); BGI = json.load(open(f'{_GPRE}/params_for_backreaction.json')); E2pre = json.load(open(f'{OPRE}/figs/dip_numbers_event2.json'))   # PGI, BGI, E2pre: GW231123-like source on the hole before absorption (run IG)
GMAP = BG['pre_absorption_mapping']; GRATIO = GMAP['ratio']; assert GMAP.get('settled_is_remnant') and PGI.get('absorbing_hole') and abs(GMAP['M_pre_msun'] - PGI['Mf']) < 1e-9*PGI['Mf'] and abs(GMAP['chi_pre'] - PGI['chif']) < 1e-9
assert abs(GMAP['eps_E_cap'] - 1) < 1e-12 and GMAP['n_roots'] == 1
N['GMiratio'] = f'{1/GRATIO:.4f}'; N['GMi'] = f"{PG['Mf']/GRATIO:.1f}"; N['Gchii'] = f"{GMAP['chi_pre']:.3f}"; N['GdMpct'] = f"{100*abs(GMAP['dM_over_Mf']):.1f}"; assert GMAP['dM_over_Mf'] < 0 and GMAP['dJ_over_Mf2'] < 0
N['GmOmi'] = f"{GMAP['mOmH_pre_units']*GRATIO:.3f}"; N['GfHi'] = f"{E2pre['f_H_Hz']:.1f}"; N['Gampfac'] = f"{GMAP['amp_factor']:.3f}"; N['Gdtechosi'] = f"{PGI['dt_echo_s']:.2f}"
E2 = json.load(open(f'{O}/figs/dip_numbers_event2.json')); F0e = _F0['event2']; SG = json.load(open(f'{_GO}/snr_ground_detectors.json')); SV = json.load(open(f'{O}/snr_ground_detectors.json'))
RCG = json.load(open(f'{_GO}/reformed_cavity.json'))
N['Gchif'] = f"{PG['chif']:.2f}"; N['Gwtwo'] = f"{PG['w220'][0]:.3f}"; N['Gwtwoi'] = f"{abs(PG['w220'][1]):.3f}"; N['GmOm'] = f"{2*PG['OmH']:.3f}"   # remnant of the merger = settled hole
N['GMfsrc'] = f"{E2['M_f_src']:.0f}"; N['GMfdet'] = f"{E2['M_f_det']:.0f}"; N['Gz'] = f"{PG['redshift']:.2f}"; N['GDL'] = sig(PG['source'][4]/1e3, 2); N['GDLratio'] = f"{PG['source'][4]/410.0:.1f}"
N['Gpeak'] = sci(E2['survivor']['peak'], 2); N['Gpkratio'] = f"{E2['survivor']['peak']/DN['survivor']['Boltzmann']['peak']:.1f}"
N['peakBc'] = sci(_F0['peak_reformed_B'], 1); N['Gpeakc'] = sci(F0e['peak_reformed_B'], 1); N['Ghpeak'] = sci(F0e['h_peak'], 2)
N['Gdtecho'] = f"{PG['dt_echo_M']:.0f}"; N['Gdtechos'] = f"{PG['dt_echo_s']:.2f}"; N['Guechos'] = f"{E2['u_echo_s']:.3f}"
N['Gh1B'] = f"{100*PG['first_echo_peak_eps1']:.2f}"
_mO, _mOG = 2*P['OmH'], 2*PG['OmH']
# ringdown frequency against the thresholds: of the remnant (where the packet is reflected) and of the hole before absorption (where it is absorbed); all in units of 1/M_f
_wq, _wqG = P['w220'][0], PG['w220'][0]; _xs, _xsG = (_wq - _mO)/P['T_H'], (_wqG - _mOG)/PG['T_H']
N['wtwo'] = f'{_wq:.3f}'; N['dwT'] = f'{_xs:.1f}'; N['Rwtwo'] = f'{math.exp(-_xs):.3f}'; N['GdwT'] = f'{_xsG:.1f}'; N['GRwtwo'] = f'{math.exp(-_xsG):.3f}'   # |R|^2 = exp(-k/T_H) at the ringdown frequency
N['GwtwoBelow'] = f"{100*(1 - _wqG/(GMAP['mOmH_pre_units']*GRATIO)):.0f}"; assert _wqG < GMAP['mOmH_pre_units']*GRATIO and _wq > MAP['mOmH_pre_units']*RATIO   # GW231123: the ringdown frequency lies below the threshold of the hole before absorption
N['erdMpct'] = f"{100*P['E_RD_phys_Msun']/P['Mf']:.2f}"; N['GerdMpct'] = f"{100*PG['E_RD_phys_Msun']/PG['Mf']:.2f}"
def _inband(run, kc):
    d_ = np.load(f'{run}/echo_spectra.npz'); I2 = np.abs(d_['incident_psi4_spectrum_rstar_m20'])**2; return 100*I2[np.abs(d_['k']) < 1.3*kc].sum()/I2.sum(), float(np.sum(d_['omega']*I2)/I2.sum()), float(d_['omega'][-1])
def _pk(run):   # incident |psi4|^2 spectrum of a run: peak, weighted mean, threshold, T_H, share below threshold (units of that run's mass)
    d_ = np.load(f'{run}/echo_spectra.npz'); b_ = json.load(open(f'{run}/params_for_backreaction.json')); w_ = d_['omega']; k_ = d_['k']; I2 = np.abs(d_['incident_psi4_spectrum_rstar_m20'])**2
    thr = float(w_[0] - k_[0]); TH_ = b_['T_H_over_Minv']; pk = float(w_[np.argmax(I2)]); return dict(pk=pk, mean=float(np.sum(w_*I2)/I2.sum()), thr=thr, TH=TH_, pkT=(pk - thr)/TH_, below=100*I2[k_ < 0].sum()/I2.sum())
_pst, _gpst = _pk(O), _pk(_GO)
assert abs(_pst['mean'] - float(N['wbar'])) < 1e-3 and abs(_pst['thr'] - float(N['mOmH'])) < 1e-3 and abs(_gpst['thr'] - float(N['GmOm'])) < 1e-3
N['pkW'] = f"{_pst['pk']:.3f}"; N['pkWT'] = f"{_pst['pkT']:.1f}"; N['GpkW'] = f"{_gpst['pk']:.3f}"; N['GpkWT'] = f"{_gpst['pkT']:.1f}"; N['GpkBelow'] = f"{_gpst['below']:.0f}"; N['pkBelow'] = f"{_pst['below']:.0f}"
def _belowI(run, thr):   # share of the incident |psi4|^2 below the threshold of the hole before absorption
    d_ = np.load(f'{run}/echo_spectra.npz'); I2 = np.abs(d_['incident_psi4_spectrum_rstar_m20'])**2; return 100*I2[d_['omega'] < thr].sum()/I2.sum()
N['pkBelowI'] = f"{_belowI(O, MAP['mOmH_pre_units']*RATIO):.0f}"; N['GpkBelowI'] = f"{_belowI(_GO, GMAP['mOmH_pre_units']*GRATIO):.0f}"
_ib, _, _ = _inband(O, DN['k_c']); _ibG, _wbG, _whG = _inband(_GO, E2['k_c']); N['inband'] = f'{_ib:.0f}'; N['Ginband'] = f'{_ibG:.0f}'; N['Gwbar'] = f'{_wbG:.3f}'; N['GWhi'] = f'{_whG:.3f}'
# flux-weighted (gross horizon energy) band shares and the normalisation-band check
_pb, _pbG = _ec.packet_band_fractions(O, DN['k_c']), _ec.packet_band_fractions(_GO, E2['k_c'])
N['inbandE'] = f"{_pb['gross_pct']:.2f}"; N['GinbandE'] = f"{_pbG['gross_pct']:.2f}"; N['inbandF'] = f"{_pb['field_pct']:.1f}"; N['GinbandF'] = f"{_pbG['field_pct']:.1f}"
N['bandlo'] = f"{_pb['band'][0]:.2f}"; N['bandhi'] = f"{_pb['band'][1]:.2f}"
if 'gross_wide_over_band' in _pb and 'gross_wide_over_band' in _pbG:
    # effect of the flux definition on k_c, estimated with forward mappings from the remnant (flux weights of the remnant) for the wide-band and the in-band fluxes
    _brw = _ec.backreaction(P['Mf'], P['chif'], P['E_RD_phys_Msun']/P['Mf'], _pb['wide_J_over_E'], net_frac=_pb['wide_net_over_gross']); _kcf = _ec.backreaction(P['Mf'], P['chif'], P['E_RD_phys_Msun']/P['Mf'], B['J_over_E_spectral'], net_frac=B['E_net_over_gross'])['kc']
    _brwG = _ec.backreaction(PG['Mf'], PG['chif'], PG['E_RD_phys_Msun']/PG['Mf'], _pbG['wide_J_over_E'], net_frac=_pbG['wide_net_over_gross'], M_wall_msun=_ec.wall_mass(PG['Mf'], PG.get('redshift', 0)))
    _kcfG = _ec.backreaction(PG['Mf'], PG['chif'], PG['E_RD_phys_Msun']/PG['Mf'], BG['J_over_E_spectral'], net_frac=BG['E_net_over_gross'], M_wall_msun=_ec.wall_mass(PG['Mf'], PG.get('redshift', 0)))['kc']
    N['wideRatio'] = f"{_pb['gross_wide_over_band']:.2f}"; N['GwideRatio'] = f"{_pbG['gross_wide_over_band']:.2f}"
    N['wideAbove'] = f"{_pb['share_above_band_pct']:.0f}"; N['GwideAbove'] = f"{_pbG['share_above_band_pct']:.0f}"
    N['wideAmp'] = f"{1/math.sqrt(_pb['gross_wide_over_band']):.2f}"; N['GwideAmp'] = f"{1/math.sqrt(_pbG['gross_wide_over_band']):.2f}"
    N['wideKc'] = f"{100*(_brw['kc']/_kcf - 1):+.1f}"; N['GwideKc'] = f"{100*(_brwG['kc']/_kcfG - 1):+.1f}"
    N['wideSNR'] = f"{(1/math.sqrt(_pb['gross_wide_over_band']))*(_brw['kc']/_kcf)**1.44:.2f}"; N['GwideSNR'] = f"{(1/math.sqrt(_pbG['gross_wide_over_band']))*(_brwG['kc']/_kcfG)**1.44:.2f}"
    N['wideCounts'] = f"{((1/math.sqrt(_pb['gross_wide_over_band']))*(_brw['kc']/_kcf)**1.44)**3:.2f}"
else:
    raise SystemExit(f'fill_v5.py: {O}/td_run.npz and {_GO}/td_run.npz are required for the normalisation-band numbers of Appendix A')
# in-band share of E_RD itself (the pipeline's spectral E_RD on the stored band vs the full positive-frequency integral of the same windowed psi4)
def _erd_band_pct(run):
    try:
        from pycbc.waveform import get_td_waveform
        from scipy.interpolate import CubicSpline as _CS
        Pr = json.load(open(f'{run}/params.json')); td = np.load(f'{run}/td_run.npz'); z = Pr.get('redshift', 0.0); src = Pr['source']
        hp, hc = get_td_waveform(approximant=Pr['approximant'], mass1=src[0]*(1 + z), mass2=src[1]*(1 + z), spin1z=src[2], spin2z=src[3], distance=src[4], inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=Pr['f_lower'])
        h = hp.numpy() - 1j*hc.numpy(); tt = hp.sample_times.numpy(); ip = np.argmax(np.abs(h)); tau = (tt - tt[ip])/(Pr['Mf']*4.925491025543576e-06); hn = h/np.abs(h[ip])
        cr, ci = _CS(tau, hn.real), _CS(tau, hn.imag); tp = td['tp']; tau0, wlen, tend = Pr['tau0'], Pr['wlen'], Pr['tau_end']
        x = np.clip((tp - tau0)/wlen, 0, 1); win = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, 0.5 - 0.5*np.cos(np.pi*x))); et = 0.5 + 0.5*np.cos(np.pi*np.clip((tp - (tend - 20.0))/20.0, 0, 1))
        F = 0.5*(cr(tp, 2) + 1j*ci(tp, 2))*et*win*((tp > tau0) & (tp < tend)); n = len(F)*16; w = -2*np.pi*np.fft.fftfreq(n, tp[1] - tp[0]); S = np.abs(np.fft.fft(F, n)*(tp[1] - tp[0]))**2
        d_ = np.load(f'{run}/echo_spectra.npz'); lo, hi = d_['omega'][0], d_['omega'][-1]
        band = (w > max(lo - 0.05, 1e-4)) & (w < hi + 0.05); erd_spec = np.sum(S[band]/w[band]**2)*abs(w[1] - w[0])/(2*np.pi)/(4*np.pi)
        wr = np.where(tau > tau0, 0.5 - 0.5*np.cos(np.pi*np.clip((tau - tau0)/wlen, 0, 1)), 0.0)*(tau < tend)       # same window on the strain
        erd_td = np.trapezoid(np.abs(np.gradient(hn, tau)*wr)**2, tau)/(16*np.pi)                                        # time-domain energy of the windowed strain
        return 100*abs(erd_spec/erd_td - 1)
    except Exception as _e:
        raise SystemExit(f'fill_v5.py: cannot evaluate the in-band share of E_RD (pycbc/LAL waveform needed): {_e}')
_eb = _erd_band_pct(O); N['erdBand'] = f'{_eb:.1f}' if _eb is not None else '--'
N['chiQ1med'] = f"{PM['chi_f_quantiles']['stellar_q1'][1]:.2f}"

# ---- bookkeeping variant, deposited flux, frozen-eigenvalue pole, seeds, wide-band and template sensitivities, mode statistic
# (a) the earlier bookkeeping of this work: M_f taken as the hole BEFORE absorption (forward mapping from the remnant with the flux weights of the remnant)
_Ef0, _EfG0 = P['E_RD_phys_Msun']/P['Mf'], PG['E_RD_phys_Msun']/PG['Mf']
_oldV = _ec.backreaction(P['Mf'], P['chif'], _Ef0, B['J_over_E_spectral'], net_frac=B['E_net_over_gross']); _oldG = _ec.backreaction(PG['Mf'], PG['chif'], _EfG0, BG['J_over_E_spectral'], net_frac=BG['E_net_over_gross'], M_wall_msun=_ec.wall_mass(PG['Mf'], PG.get('redshift', 0)))
N['oldLstar'] = f"{_oldV['Lstar']:.0f}"; N['oldKc'] = f"{100*(_oldV['kc']/DN['k_c'] - 1):+.1f}"; N['oldMpct'] = f"{100*_oldV['dM']:.1f}"; N['oldchi'] = f"{_oldV['chi_new']:.3f}"; N['GoldKc'] = f"{100*(_oldG['kc']/E2['k_c'] - 1):+.0f}"; N['GoldLstar'] = f"{_oldG['Lstar']:.0f}"; N['Goldchi'] = f"{_oldG['chi_new']:.3f}"
# (b) remnant = hole after absorption but with the flux weights of the remnant instead of those of the absorbing hole (not self-consistent)
_altV = _ec.backreaction_final_is_remnant(P['Mf'], P['chif'], _Ef0, B['J_over_E_spectral'], net_frac=B['E_net_over_gross'])
N['altLstar'] = f"{_altV['Lstar_Mf']:.0f}"; N['altchii'] = f"{_altV['chi_i']:.3f}"; N['altKc'] = f"{100*(_altV['kc']/DN['k_c'] - 1):+.1f}"
# (c) validation of the hybrid prescription: the packet evolved on the progenitor itself (runs I0, IG) must settle on the remnant
for _t, _Pi, _Bi, _Pf, _dn, _dnI in (('', PI, BI, P, DN, DNpre), ('G', PGI, BGI, PG, E2, E2pre)):
    _v = _ec.backreaction_net(_Bi, _Pi['Mf'], _Pi['chif'], _Pi['E_RD_phys_Msun']/_Pi['Mf'], _Bi['J_over_E_spectral'], 1.0); _r = _Pi['Mf']/_Pf['Mf']
    N[f'{_t}valChi'] = f"{_v['chi_new']:.4f}"; N[f'{_t}valM'] = f"{(1 + _v['dM'])*_r:.5f}"; N[f'{_t}valMerr'] = sci(abs((1 + _v['dM'])*_r - 1), 1); N[f'{_t}valChierr'] = sci(abs(_v['chi_new'] - _Pf['chif']), 1)
    N[f'{_t}valKc'] = sci(abs(_dnI['k_c']/_r/_dn['k_c'] - 1), 1); N[f'{_t}valNet'] = f"{_Bi['E_net_over_gross']:.3f}"
    assert abs((1 + _v['dM'])*_r - 1) < 2e-4 and abs(_v['chi_new'] - _Pf['chif']) < 2e-3 and abs(_dnI['k_c']/_r/_dn['k_c'] - 1) < 5e-4, ('the run on the progenitor does not settle on the remnant', _t, (1 + _v['dM'])*_r, _v['chi_new'], _dnI['k_c']/_r/_dn['k_c'])
def _dep(run):   # net/gross flux onto the absorbing hole if only the part absorbed by its Boltzmann surface on the first pass, 1 - exp(-|k_i|/T_i), is counted
    d_ = np.load(f'{run}/echo_spectra.npz'); m_ = json.load(open(f'{run}/params_for_backreaction.json'))['pre_absorption_mapping']; w_ = d_['omega']; Mi_ = 1/m_['ratio']; ai_ = m_['chi_pre']*Mi_
    rpi_ = Mi_ + math.sqrt(Mi_**2 - ai_**2); rmi_ = Mi_ - math.sqrt(Mi_**2 - ai_**2); Ti_ = (rpi_ - rmi_)/(4*math.pi*(rpi_**2 + ai_**2)); ki_ = w_ - 2*ai_/(2*Mi_*rpi_)
    de_ = _ec.horizon_flux_weights(w_, Mi_, ai_)*np.abs(d_['incident_psi4_spectrum_rstar_m20'])**2
    assert abs(np.sum(de_)/np.sum(np.abs(de_)) - m_['net_over_gross_pre']) < 2e-3, 'flux weights of the absorbing hole do not reproduce the stored net/gross ratio'
    return float(np.sum((1 - np.exp(-np.abs(ki_)/Ti_))*de_)/np.sum(np.abs(de_)))
N['depV0'] = f"{_dep(O):.3f}"; N['GdepG'] = f"{_dep(_GO):.3f}"
N['RBmin2'] = f"{float(N['RBmin'])**2:.3f}"; N['fc13'] = f"{1.3*float(N['fc']):.2f}"
for _tag, _Pr in (('', P), ('G', PG)):   # frozen-eigenvalue pole of the time-domain evolution (default runs, on the remnant)
    _a = _Pr['chif']; _w0 = complex(*_Pr['w220'])
    _ex = _ec.qnm_pole(_a, _w0, lam_of_w=lambda w, a_=_a: _ec.spheroidal_lambda_complex(w, a_)); _fr = _ec.qnm_pole(_a, _w0, lam_frozen=_Pr['lambda_frozen'])
    assert abs(_ex - _w0) < 2e-4, (_ex, _w0)
    N[f'{_tag}poleExact'] = f"{_ex.real:.5f}{_ex.imag:+.5f}i"; N[f'{_tag}poleFrozen'] = f"{_fr.real:.5f}{_fr.imag:+.5f}i"; N[f'{_tag}dampRatio'] = f"{100*(_fr.imag/_ex.imag - 1):.0f}"
_seeds = [NM(s, 'CE')['BBH_PLPP'] for s in ('figs', 'figs_seed2', 'figs_seed3')]; N['CEseedlo'] = sig(min(_seeds), 2); N['CEseedhi'] = sig(max(_seeds), 2)
N['CEseedScatter'] = f"{100*(max(_seeds) - min(_seeds))/np.mean(_seeds):.0f}"; N['nspin'] = str(PM['nspin'])
def _pct(s, det, mo): return f"{100*NM(s, det)[mo]/NM('figs', det)[mo]:.0f}" if NM('figs', det)[mo] > 0 else '--'
N['wideCEpct'] = _pct('figs_wideband', 'CE', 'BBH_PLPP'); N['wideETpct'] = _pct('figs_wideband', 'ET-D', 'BBH_PLPP')
for _det, _tag in (('LISA', 'LISA'), ('Taiji', 'TJ'), ('TianQin', 'TQ'), ('DECIGO', 'DEC')):
    for _mo, _mt in (('pop3', 'pthree'), ('Q3_nodelays', 'qnd'), ('Q3_delays', 'qd')):
        N[f'wide{_mt}{_tag}'] = _pct('figs_wideband', _det, _mo); N[f'd90{_mt}{_tag}'] = sig(NM('figs_drop90', _det)[_mo], 2); N[f'med{_mt}{_tag}'] = sig(NM('figs', _det)[_mo], 2)
N['wideAmpScale'] = f"{json.load(open(f'{O}/population_bracket_factors.json'))['wideband']['amp_scale']:.2f}"
# E_RD target definitions (Appendix A): strict vs padded band, and the first half of the ramp
def _erd_defs(run):
    from pycbc.waveform import get_td_waveform
    from scipy.interpolate import CubicSpline as _CS
    Pr = json.load(open(f'{run}/params.json')); td = np.load(f'{run}/td_run.npz'); z = Pr.get('redshift', 0.0); src = Pr['source']
    hp, hc = get_td_waveform(approximant=Pr['approximant'], mass1=src[0]*(1 + z), mass2=src[1]*(1 + z), spin1z=src[2], spin2z=src[3], distance=src[4], inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=Pr['f_lower'])
    h = hp.numpy() - 1j*hc.numpy(); tt = hp.sample_times.numpy(); ip = np.argmax(np.abs(h)); tau = (tt - tt[ip])/(Pr['Mf']*4.925491025543576e-06); hn = h/np.abs(h[ip])
    cr, ci = _CS(tau, hn.real), _CS(tau, hn.imag); tp = td['tp']; dt = tp[1] - tp[0]; tau0, wlen, tend = Pr['tau0'], Pr['wlen'], Pr['tau_end']
    d_ = np.load(f'{run}/echo_spectra.npz'); lo, hi = d_['omega'][0], d_['omega'][-1]
    def E(tg, band):
        x = np.clip((tg - tau0)/wlen, 0, 1); win = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, 0.5 - 0.5*np.cos(np.pi*x))); et = 0.5 + 0.5*np.cos(np.pi*np.clip((tg - (tend - 20.0))/20.0, 0, 1))
        F = 0.5*(cr(tg, 2) + 1j*ci(tg, 2))*et*win*((tg > tau0) & (tg < tend)); n = len(F)*16; w = -2*np.pi*np.fft.fftfreq(n, dt); S = np.abs(np.fft.fft(F, n)*dt)**2
        mm = (w > max(band[0], 1e-4)) & (w < band[1]); return np.sum(S[mm]/w[mm]**2)*abs(w[1] - w[0])/(2*np.pi)/(4*np.pi)
    tfull = np.arange(tau0 - 2*dt, tp[-1] + dt/2, dt); ref = E(tp, (lo - 0.05, hi + 0.05))
    return dict(strict=E(tp, (lo, hi))/ref, ramp=E(tfull, (lo - 0.05, hi + 0.05))/ref, both=E(tfull, (lo, hi))/ref)
for _tag, _run in (('', O), ('G', _GO)):
    _e = _erd_defs(_run); N[f'{_tag}erdStrict'] = f"{100*_e['strict']:.1f}"; N[f'{_tag}erdRamp'] = f"{100*(_e['ramp'] - 1):+.1f}"; N[f'{_tag}erdBoth'] = f"{100*(_e['both'] - 1):+.1f}"; N[f'{_tag}erdBothAmp'] = f"{100*(np.sqrt(_e['both']) - 1):+.1f}"
N['Gnetgross'] = f"{abs(GMAP['net_over_gross_pre']):.3f}"; assert GMAP['net_over_gross_pre'] < 0; N['Gnetgrossrem'] = f"{GMAP['net_over_gross_on_remnant']:.3f}"; N['GepsPhi'] = f"{PG['E_Hgross_over_E_RD_equalPhi']/GMAP['amp_factor']**2:.4f}"
N['GJE'] = f"{GMAP['dJ_over_Mf2']/GMAP['dM_over_Mf']:.2f}"; N['GdOmHkc'] = f"{abs(E2['threshold_shift_over_kc']):.0f}"; assert E2['threshold_shift_over_kc'] < 0 and abs(E2['threshold_shift_over_kc'] - (2*PG['OmH'] - GMAP['mOmH_pre_units']*GRATIO)/E2['k_c']) < 0.05
N['Gsrgross'] = f"{50*(1 - GMAP['net_over_gross_pre']):.1f}"; N['srgross'] = f"{50*(1 - MAP['net_over_gross_pre']):.1f}"; N['Gsrgrossrem'] = f"{50*(1 - GMAP['net_over_gross_on_remnant']):.0f}"   # superradiant share of the gross flux (per cent)
assert abs(E2['k_c'] - GMAP['kc_pre_units']*GRATIO) < 1e-8 and abs(E2['chi_f'] - PG['chif']) < 1e-9
N['GLstar'] = f"{E2['L_star']:.0f}"; N['Gkc'] = sci(E2['k_c'], 3); N['Gfc'] = f"{E2['f_c_Hz']:.2f}"; N['GfH'] = f"{E2['f_H_Hz']:.1f}"; N['GRBmin'] = f"{E2['RB_min_in_escape_band']:.3f}"
N['GsepB'] = f"{E2['survivor']['hump_sep_M']:.0f}"; N['Gseps'] = f"{E2['survivor']['hump_sep_s']:.2f}"; N['GsepA'] = f"{E2['analytic_hump_sep_M']:.0f}"; N['GdipB'] = f"{E2['survivor']['dip_depth']:.3f}"
_GG = np.array(RCG['gain_boltzmann']); N['GgainBmin'], N['GgainBmax'] = (f"{v:.2f}" for v in RCG['gain_boltzmann_range']); N['GgainBmed'] = f"{np.median(_GG):.2f}"
for d, key in (('aLIGO O4', 'O4'), ('aLIGO design', 'Des'), ('A+', 'Ap'), ('Adv. Virgo', 'AdV'), ('KAGRA', 'KAG'), ('ET-D', 'ET'), ('CE', 'CE')): N[f'Gs{key}'] = sig(SG[d]['reformed_B_Ninf']['median'], 2)
assert abs(_gs_scan/SG['CE']['reformed_B_Ninf']['median'] - 1) < 0.02, 'population-grid SNR of the GW231123-like source differs from the reference value of Sec. V by more than 2 per cent'
N['GsOfourrng'] = rng2(SG['aLIGO O4']['reformed_B_Ninf']['min'], SG['aLIGO O4']['reformed_B_Ninf']['max']); N['GsCErng'] = rng2(SG['CE']['reformed_B_Ninf']['min'], SG['CE']['reformed_B_Ninf']['max']); N['GsOfours'] = sig(SG['aLIGO O4']['survivor_B'], 2); N['GsCEs'] = sig(SG['CE']['survivor_B'], 2)
N['GrelOfour'] = f"{SG['aLIGO O4']['reformed_B_Ninf']['median']/SV['aLIGO O4']['reformed_B_Ninf']['median']:.1f}"
N['Gratref'] = f"{100*SG['aLIGO O4']['ratio_reformed_to_IMR']:.2f}"; N['ratref'] = f"{100*SV['aLIGO O4']['ratio_reformed_to_IMR']:.2f}"
N['Grhoobs'] = f"{SG['rho_obs_network']:.1f}"; N['Gscaled'] = sig(SG['scaled_to_observed']['aLIGO O4']['reformed'], 2); N['Gscaleds'] = sig(SG['scaled_to_observed']['aLIGO O4']['survivor'], 1)
_PDG = list(csv.DictReader(open(f'{_GO}/backreaction/backreaction_detectability.csv')))
def _sG(det, M): return next(float(r['snr_survivor_BR']) for r in _PDG if r['detector'] == det and abs(float(r['M_msun']) - M) < 1e-6*M)
N['Gsixtwo'] = f"{_sG('aLIGO design', 67.0)/snr('aLIGO design', 67.0, 'snr_survivor_boltzmann'):.1f}"
# ---- Table I: ET-D and CE only.  Both reference shapes on the detector-frame mass grid at 410 Mpc (re-formed: median and range over phi0; single reflection),
# and the GW231123-like source itself at its own distance (snr_ground_detectors.json of that run)
def _gG(M, st): return float(_ec.reformed_gain(M, 'Boltzmann', st, path=os.path.abspath(f'{_GO}/reformed_cavity.json')))
def _cell(v): return f"${sig(v[1])}$ (${sig(v[0])}$--${sig(v[2])}$)"
_TDET = ('ET-D', 'CE'); _TM = (30.0, 67.0, 130.0, 300.0, 500.0, 800.0, 1200.0, 2000.0); rows = []
for M in _TM:
    c1, c2 = [], []
    for d in _TDET:
        b = snr(d, M, 'snr_survivor_boltzmann'); assert b >= 1e-3, (d, M); c1.append(_cell(rfB(d, M))); c2.append(sig(b))
    for d in _TDET:
        b = _sG(d, M); assert b >= 1e-3, (d, M); c1.append(_cell([b*_gG(M, st) for st in ('min', 'median', 'max')])); c2.append(sig(b))
    rows.append(f'{M:g} & ' + ' & '.join(c1) + r'\\'); rows.append(r'{\scriptsize single} & ' + ' & '.join(r'{\scriptsize $' + x + '$}' for x in c2) + r'\\[1pt]')
_rf = lambda d: [SG[d]['reformed_B_Ninf'][s_] for s_ in ('min', 'median', 'max')]
rows.append(r'\hline'); rows.append(rf"\multicolumn{{5}}{{c}}{{GW231123-like source at its own distance, $D_L={N['GDL']}$~Gpc}}\\")
rows.append(f"{N['GMfdet']} & & & " + ' & '.join(_cell(_rf(d)) for d in _TDET) + r'\\'); rows.append(r'{\scriptsize single} & & & ' + ' & '.join(r'{\scriptsize $' + sig(SG[d]['survivor_B']) + '$}' for d in _TDET) + r'\\')
N['TABLE_SNR'] = '\n'.join(rows)
# the table must carry the numbers quoted in the text and the abstract for the two reference sources
assert sig(rfB('CE', 67.0)[1]) == N['S62CE'] and sig(rfB('ET-D', 67.0)[1]) == N['S62ET'] and sig(SG['CE']['reformed_B_Ninf']['median']) == N['GsCE'] and sig(SG['ET-D']['reformed_B_Ninf']['median']) == N['GsET']
assert rng2(*[SG['CE']['reformed_B_Ninf'][s_] for s_ in ('min', 'max')]) == N['GsCErng'] and sig(SG['CE']['survivor_B']) == N['GsCEs']
# the mass grid of the GW231123-like shape at 410 Mpc, interpolated to the source's own mass and rescaled to its distance, must give the direct value (2 per cent)
_mg = np.array([[float(r['M_msun']), float(r['snr_survivor_BR'])] for r in _PDG if r['detector'] == 'CE']); assert all(float(r['D_Mpc']) == 410.0 for r in _PDG if r['detector'] in _TDET)
assert abs(np.exp(np.interp(np.log(BG['M_f_Msun']), np.log(_mg[:, 0]), np.log(_mg[:, 1])))*410.0/(1e3*float(N['GDL']))/SG['CE']['survivor_B'] - 1) < 0.02
N['IMR62ET'], N['IMR62CE'] = (f"{snr(d, 67.0, 'snr_imr'):.0f}" for d in _TDET); N['GIMRET'], N['GIMRCE'] = (f"{SG[d]['IMR_h_plus']:.0f}" for d in _TDET)
N['GTH'] = f"{BG['T_H_over_Minv']:.4f}"
N['Gprepeak'] = f"{100*(E2['survivor']['peak']/E2pre['survivor']['peak'] - 1):+.0f}"; SGpre = json.load(open(f'{_GPRE}/snr_ground_detectors.json')); _MCG = json.load(open(f'{O}/figs/metric_choice.json'))[os.path.basename(_GO.rstrip('/'))]['summary']['snr_post_over_pre']
N['Gprefac'] = f"{_MCG['aLIGO O4']:.2f}"; N['GprefacCE'] = f"{_MCG['CE']:.2f}"; assert abs(SG['aLIGO O4']['survivor_B']/SGpre['aLIGO O4']['survivor_B']/_MCG['aLIGO O4'] - 1) < 0.03
N['Gpredip'] = f"{E2pre['survivor']['dip_depth']:.3f}"; N['GprepeakB'] = sci(E2pre['survivor']['peak'], 3); N['GERDpct'] = f"{100*PG['E_RD_phys_Msun']/PG['Mf']:.2f}"
# ================= MULTI-MODE STUDY (make_modes.py, run_modes.py, modes_survivor.py, modes_factors.py; NRHybSur3dq8, all l <= 4 and (5,5), m >= 0)
_MD = f'{A.runs}/modes/NRHybSur3dq8'; MSV = json.load(open(f'{_MD}/modes_survivor.json')); MFC = json.load(open(f'{_MD}/modes_factors.json'))
_INC = MFC.pop('_inclination_worst')
def tex_sci(x, n=1):
    if x == 0: return '0'
    e = int(np.floor(np.log10(abs(x)))); mnt = x/10**e
    if round(mnt, n) >= 10: mnt /= 10; e += 1
    return f'{mnt:.{n}f}\\times10^{{{e}}}' if e != 0 else f'{mnt:.{n}f}'
_r22 = {(x['det'], x['M']): x for x in MSV['modes']['2,2']['rows']}
assert MSV['ref'].rstrip('/').endswith(os.path.basename(O.rstrip('/'))), 'the mode study must refer to the default run'
N['modeCEnr'] = sig(_r22[('CE', 300.0)]['surv_B'], 3); N['modeCEvz'] = sig(snr('CE', 300.0, 'snr_survivor_boltzmann'), 3)
N['modeDECnr'] = sig(_r22[('DECIGO', 1e5)]['surv_B'], 3); N['modeDECvz'] = sig(snr_ref('DECIGO', 1e5, 'snr_survivor_boltzmann'), 3)
assert abs(_r22[('CE', 300.0)]['surv_B']/snr('CE', 300.0, 'snr_survivor_boltzmann') - 1) < 0.01 and abs(_r22[('DECIGO', 1e5)]['surv_B']/snr_ref('DECIGO', 1e5, 'snr_survivor_boltzmann') - 1) < 0.01, 'NRHybSur3dq8 (2,2) survivor must reproduce the default run'
_tot = MSV['totals']
def share(key, lm, k_): return _tot[k_][key]['share'].get(lm, 0.0)
_oth = [1 - _tot[k_][key]['share']['2,2'] for k_ in _tot for key in ('surv_B', 'ref_B') if key in _tot[k_] and _tot[k_][key]['share'].get('2,2', 0) > 0]
N['othermax'] = tex_sci(max(_oth)); N['shthreeCE'] = tex_sci(share('ref_B', '3,3', 'CE|300')); N['shthreeDEC'] = tex_sci(share('ref_B', '3,3', 'DECIGO|100000'))
# common-phase statistic of the non-(2,2) share (per-phase orientation-averaged SNRs of every mode)
_oc = []
for _lm0, _m0 in MSV['modes'].items(): pass
_rows22 = {(_r_['det'], _r_['M']): _r_ for _r_ in MSV['modes']['2,2']['rows']}
for (_det, _M), _r22 in _rows22.items():
    _ph22 = np.array(_r22['ref_B_phi'])
    if _ph22.max() <= 0: continue
    _tot2 = sum(np.array(next(x for x in MSV['modes'][_lm]['rows'] if x['det'] == _det and x['M'] == _M)['ref_B_phi'])**2 for _lm in MSV['modes'])
    _oc.append(np.max(1 - _ph22**2/_tot2))
N['othermaxcommon'] = tex_sci(max(_oc))
N['shfourCE'] = tex_sci(share('ref_B', '4,4', 'CE|300')); N['shfourDEC'] = tex_sci(share('ref_B', '4,4', 'DECIGO|100000'))
_fo = [abs(_tot[k_]['ref_B']['faceon_m2_coherent']/_tot[k_]['ref_B']['faceon_22_only'] - 1) for k_ in _tot if _tot[k_]['ref_B'].get('faceon_22_only', 0) > 0]
N['faceonmax'] = tex_sci(max(_fo)); N['inclshare'] = tex_sci(_INC['share']); N['inclsnr'] = tex_sci(_INC['share']/2); N['inclcount'] = tex_sci(1.5*_INC['share'])
_z = MFC['2,0']['max_snr']; N['mzeromax'] = tex_sci(_z['ref_B']); N['mzeromaxdet'] = _z['det']; N['mzeromaxM'] = f"{_z['M']:g}"; N['mzerotwotwo'] = sig(_z['ref_B_22'], 2)
N['mzeroE'] = tex_sci(MFC['2,0']['E_echo_rel22']); N['mthreezeroE'] = tex_sci(MFC['3,0']['E_echo_rel22']); N['mzeroGam'] = tex_sci(MFC['2,0']['Gamma_edge'])
N['threethreeE'] = tex_sci(MFC['3,3']['E_echo_rel22']); N['fourfourE'] = tex_sci(MFC['4,4']['E_echo_rel22']); N['threethreeERD'] = tex_sci(MFC['3,3']['E_RD_rel22'])
N['fourfourERD'] = tex_sci(MFC['4,4']['E_RD_rel22']); N['threethreeGam'] = tex_sci(MFC['3,3']['Gamma_edge_rel22']); N['fourfourGam'] = tex_sci(MFC['4,4']['Gamma_edge_rel22'])
N['tuntwo'] = f"{MFC['2,2']['tunnel']:.2f}"; N['tunthree'] = f"{MFC['3,3']['tunnel']:.2f}"; N['tunfour'] = f"{MFC['4,4']['tunnel']:.2f}"
N['nmodes'] = str(len(MFC)); N['mzerofedge'] = f"{MSV['modes']['2,0']['f_band_edge_Hz_at_Mf']:.1f}"
_MSf = 1/(2*np.pi*P['Mf']*4.925491025543576e-06); N['OmHHz'] = f"{P['OmH']*_MSf:.1f}"   # thresholds m*Omega_H/2pi of the remnant (226 Hz for m = 2)
_mrows = []
for lm, o in sorted(MFC.items(), key=lambda t: -t[1]['E_echo_rel22']):
    l, m = o['l'], o['m']; e = MSV['modes'][lm]['energy_rel_22']; fthr = MSV['modes'][lm]['threshold_Mw']*_MSf
    _mrows.append(f"$({l},{m})$ & {fthr:.0f} & {o['tunnel']:.2f} & ${tex_sci(o['E_RD_rel22'])}$ & ${tex_sci(o['Gamma_edge'])}$ & "
                  f"${tex_sci(e['surv_B'])}$ & ${tex_sci(e['ref_B_median'])}$ & ${tex_sci(share('ref_B', lm, 'DECIGO|100000'))}$\\\\")
N['TABLE_MODES'] = '\n'.join(_mrows)
# ---------------- reciprocity of the barrier grid
import pickle
_BAR = _ec.barrier_list(pickle.load(open(f'{O}/barrier_grid.pkl', 'rb'))); _w = np.array([b['w'] for b in _BAR]); _d = np.array([abs(b['Gamma_up'] - b['Gamma']) for b in _BAR])
_top = np.abs(_w - 0.545) < 0.03
N['recmax'] = sci(_d.max(), 2); N['recmax2'] = sci(_d[(_w >= 0.5) & ~_top].max(), 2); N['reclow'] = sci(_d[_w < 0.5].max(), 2)
# ---------------- Appendix (step-by-step derivation of Sec. III): every number recomputed here from echo_common
from scipy.integrate import quad as _quad
# all lengths in units of M_f.  Remnant (M_f, chi_f) = hole after absorption: _a, _rp, _rm, _kp, _A0.  Hole before absorption (M_i, chi_i): _Mi, _ai, _rpi, _rmi, _kpi, _Ai.
_a = B['chi_f']; _rp = 1 + math.sqrt(1 - _a**2); _rm = 1 - math.sqrt(1 - _a**2); _kp = (_rp - _rm)/(2*(_rp**2 + _a**2)); _A0 = 4*math.pi*(_rp**2 + _a**2)
_Ef = P['E_RD_phys_Msun']/Mf; _bd = _ec.backreaction_net(B, Mf, _a, _Ef, None, 1.0); _bdA = _ec.backreaction_net(B, Mf, _a, _Ef, None, 1.0, exact_area=False)
_Mi = 1/RATIO; _ci = MAP['chi_pre']; _ai = _ci*_Mi; _rpi = _Mi*(1 + math.sqrt(1 - _ci**2)); _rmi = _Mi*(1 - math.sqrt(1 - _ci**2)); _kpi = (_rpi - _rmi)/(2*(_rpi**2 + _ai**2)); _Ai = 4*math.pi*(_rpi**2 + _ai**2)
_dMf, _dJf = MAP['dM_over_Mf'], MAP['dJ_over_Mf2']; _dA = _A0 - _Ai
assert abs(_Mi + _dMf - 1) < 1e-9 and abs(_ci*_Mi**2 + _dJf - _a) < 1e-7 and abs(_dA/_Ai - MAP['dA_rel']) < 1e-7, 'stored increments do not connect the progenitor to the remnant'
_dAdr = 8*math.pi*_rpi - (4*math.pi/3)*(_rpi - _rmi)*_ai**2/(_rpi**2 + _ai**2)
_lnMlp = math.log(Mf*_ec.Msun/_ec.M_Pl); _spacing = math.pi/abs(_bd['rs_wall'])
N['Drp'] = f'{_rp:.4f}'; N['Drm'] = f'{_rm:.4f}'; N['DmOmH'] = f"{2*_a/(2*_rp):.5f}"; N['Dkap'] = f'{_kp:.4f}'; N['DTH'] = f'{_kp/(2*math.pi):.4f}'; N['DAzero'] = f'{_A0:.3f}'
N['Dhalfinvk'] = f'{1/(2*_kp):.3f}'; N['Dinvk'] = f'{1/_kp:.3f}'; N['DlnMlp'] = f'{_lnMlp:.2f}'; N['Drsw'] = f"{_bd['rs_wall']:.1f}"
N['DMi'] = f'{_Mi:.5f}'; N['DJi'] = f'{_ci*_Mi**2:.5f}'; N['DJf'] = f'{_a:.5f}'; N['DdM'] = f'{_dMf:.5f}'; N['DdJ'] = f'{_dJf:.5f}'; N['Dchii'] = f'{_ci:.5f}'; N['Dai'] = f'{_ai:.5f}'
N['Drpi'] = f'{_rpi:.5f}'; N['Drmi'] = f'{_rmi:.5f}'; N['Dkapi'] = f'{_kpi:.4f}'; N['DAi'] = f'{_Ai:.3f}'; N['DmOmHi'] = f"{_ai/_Mi/_rpi:.5f}"; N['DdAA'] = sci(_dA/_Ai, 4); N['DdA'] = f'{_dA:.5f}'
N['DAEexact'] = f'{_kpi/(8*math.pi)*_dA/_dMf:.4f}'; N['DAElin'] = f"{1 - (_ai/_Mi/_rpi/2)*_dJf/_dMf:.4f}"
assert abs(_kpi/(8*math.pi)*_dA/_dMf/(1 - (_ai/_Mi/_rpi/2)*_dJf/_dMf) - float(N['flratio'])) < 2e-3, 'first-law ratio of robustness_checks.py disagrees with the derivation block'
N['DdAdr'] = f'{_dAdr:.3f}'; N['Ddrlin'] = sci(_dA/_dAdr, 4); N['Ddrex'] = sci(_bd['dr_eq']*_Mi, 5); N['Ddrapx'] = sci(_bdA['dr_eq']*_Mi, 5)
N['Drseq'] = f"{_bd['rs_new']:.3f}"; N['Drswi'] = f"{_bd['rs_wall_pre']:.1f}"; N['DLstar'] = f"{_bd['Lstar']:.2f}"; N['DLstarApx'] = f"{_bdA['Lstar']:.2f}"; N['DdLapx'] = f"{_bd['Lstar'] - _bdA['Lstar']:.2f}"
N['Dkc'] = sci(_bd['kc'], 4); N['DMfs'] = sci(Mf_s, 4); N['Dfc'] = f"{_bd['kc']/(2*math.pi*Mf_s):.2f}"; N['Dfsup'] = f"{1.3*_bd['kc']/(2*math.pi*Mf_s):.2f}"; N['DfH'] = f"{_bd['mOmH_new']/(2*math.pi*Mf_s):.1f}"
N['DfHi'] = f"{_bd['mOmH']/(2*math.pi*Mf_s):.1f}"
N['Dspacing'] = sci(_spacing, 3); N['Dnspace'] = f"{2.6*_bd['kc']/_spacing:.2f}"; N['DLdev'] = f"{100*(abs(_bd['rs_wall_pre']) - _bd['Lstar'])/abs(_bd['rs_wall_pre']):.1f}"
_rpu, _rmu = _rpi/_Mi, _rmi/_Mi; _fax = lambda y: math.sqrt(((_rpu + y)**2 + _ci**2)/(y*(_rpu + y - _rmu))); N['DLpropAxis'] = f"{_Mi*_quad(_fax, 0, _bd['dr_eq'], limit=200)[0]:.3f}"
N['DkcTH'] = f"{_bd['kc']/(2*_kp/(2*math.pi)):.3f}"     # k_c/(2 T_H), T_H = kappa/2pi of the remnant
N['DmOmHn'] = f"{_bd['mOmH_new']:.5f}"; N['DdOm'] = f"{_bd['mOmH_new'] - _bd['mOmH']:.4f}"; N['DdOmkc'] = f"{(_bd['mOmH_new'] - _bd['mOmH'])/_bd['kc']:.2f}"
N['Dadiab'] = f"{(_bd['mOmH_new'] - _bd['mOmH'])/_bd['kc']/(_bd['kc']*R2['absorption']['dt_abs_M']):.1f}"; N['Dkcshort'] = sci(_bd['kc'], 3)
assert abs(_bd['Lstar'] - float(N['Lstar'])) < 0.1 and abs(_bd['kc'] - DN['k_c']) < 1e-7 and abs(_bd['rs_new'] - _bd['rs_wall_pre'] - _bd['Lstar']) < 1e-6 and abs(_bd['mOmH'] - MAP['mOmH_pre_units']*RATIO) < 1e-7 and abs(_ai/_Mi/_rpi - _bd['mOmH']) < 1e-7, 'derivation block disagrees with the mapping stored in the default run'
assert abs(_bd['rs_wall'] - B['rstar_wall_M']) < 1e-6 and abs(_bd['rs_wall_pre'] - BI['rstar_wall_M']/RATIO) < 1e-3, 'walls of the remnant and of the hole before absorption'
# ---------------- relation to Boltzmann-echo searches: survivor / re-formed SNR as a fraction of the unfiltered Boltzmann train (Sec. VI)
N['Aeffmin'] = sig(float(N['survtrainmin'])*float(N['gainBmin']), 1); N['Aeffmax'] = sig(float(N['survtrainmax'])*float(N['gainBmax']), 1)
# ---------------- wall convention, scrambling time, causal-Butterworth delays, width scaling, W at k = 0, N = 1000 growth
_lp = _ec.M_Pl/(Mf*_ec.Msun)                                   # Planck length in units of M
_c1 = 2*_rp/(_rp - _rm); _c2 = 2*_rm/(_rp - _rm)
_lndr = math.log(math.sqrt(1 - _a**2)/(4*(1 + math.sqrt(1 - _a**2)))) + 2*math.log(_lp)      # ln(Delta r) of Eq. (planck)
_rswex = _rp + _c1*(_lndr - math.log(2)) - _c2*math.log((_rp - _rm)/2)                        # full Kerr r_* at exactly l_p (r - r_+ = Delta r)
_lndrw = (_bd['rs_wall'] - _rp + _c2*math.log((_rp - _rm)/2))/_c1 + math.log(2)               # Delta r of the adopted wall r_* = -Delta t_echo/2
N['wallprop'] = f'{math.exp(0.5*(_lndrw - _lndr)):.1f}'; N['rswallex'] = f'{_rswex:.1f}'; N['dtechoex'] = f'{-2*_rswex:.0f}'
# the same convention for the wall of the hole before absorption, from which L_* is measured (units of M_i, converted to M_f)
_lpi = _ec.M_Pl/(Mi*_ec.Msun); _c1i = 2*_rpu/(_rpu - _rmu); _c2i = 2*_rmu/(_rpu - _rmu); _lndri = math.log(math.sqrt(1 - _ci**2)/(4*(1 + math.sqrt(1 - _ci**2)))) + 2*math.log(_lpi)
_rswexi = _Mi*(_rpu + _c1i*(_lndri - math.log(2)) - _c2i*math.log((_rpu - _rmu)/2))
N['Lstarex'] = f"{_bd['rs_new'] - _rswexi:.1f}"; N['kcexpct'] = f"{100*(1 - _bd['Lstar']/(_bd['rs_new'] - _rswexi)):.1f}"
_tscr = math.log(8*math.pi*_rp/(4*_lp**2))/_kp; N['tscr'] = f'{_tscr:.0f}'; N['tscrpct'] = f"{100*(_tscr/(-2*_bd['rs_wall']) - 1):.1f}"
_kk = np.linspace(-3*_bd['kc'], 3*_bd['kc'], 60001); _tau = np.gradient(np.unwrap(np.angle(_ec.window(_kk, _bd['kc'], 'causal-butterworth'))), _kk)
_i0 = np.argmin(abs(_kk)); _im = np.argmax(_tau)
N['bwdcK'] = f'{_tau[_i0]*_bd["kc"]:.2f}'; N['bwdc'] = f'{_tau[_i0]:.0f}'; N['bwmaxK'] = f'{_tau[_im]*_bd["kc"]:.2f}'; N['bwmax'] = f'{_tau[_im]:.0f}'; N['bwmaxx'] = f'{abs(_kk[_im])/_bd["kc"]:.2f}'
assert _tau[_i0] < float(N['causalnode']) < _tau[_im], 'causal node shift should lie between the DC and peak group delays'
_ks = RB['kc_scale']; _ex = [math.log(_ks[s_]['Boltzmann']['snr'][d]/_ks['1.0']['Boltzmann']['snr'][d])/math.log(float(s_)) for s_ in ('0.5', '2.0') for d in _ks['1.0']['Boltzmann']['snr']]
N['kcexp'] = f'{np.mean(_ex):.2f}'; N['kcexpmin'] = f'{min(_ex):.2f}'; N['kcexpmax'] = f'{max(_ex):.2f}'
_es = np.load(f'{O}/echo_spectra.npz'); _q = _es['sqrt_fin_over_fout'][np.abs(_es['k']) < 1.3*_bd['kc']]
N['fioband'] = f'{100*np.max(np.abs(_q - 1)):.1f}'
# frozen spheroidal eigenvalue at the threshold frequency instead of Re omega_220 (runs/V8_lamthr: --lam-omega = m Omega_H)
_V8 = f'{A.runs}/V8_lamthr'; _P8 = json.load(open(f'{_V8}/params.json'))
N['lamthr'] = f"{_P8['lambda_frozen']:.3f}"; N['lamthrpct'] = f"{100*(_P8['lambda_frozen']/P['lambda_frozen'] - 1):.0f}"
def _rows(f): r_ = list(csv.DictReader(open(f))); return {(x['detector'], x['M_msun']): float(x['snr_survivor_BR']) for x in r_}
_s0, _s8 = _rows(f'{O}/backreaction/backreaction_detectability.csv'), _rows(f'{_V8}/backreaction/backreaction_detectability.csv'); assert json.load(open(f'{_V8}/params_for_backreaction.json'))['pre_absorption_mapping'].get('settled_is_remnant')
_dl = [abs(_s8[k_]/_s0[k_] - 1) for k_ in _s0 if _s0[k_] > 1e-2]; N['lamthrsnr'] = f'{100*max(_dl):.2f}'
# ================= confident LVK binary black holes on the 2G planes (gwtc_waterfall.py)
GWJ = json.load(open(f'{O}/figs/gwtc_echo_snr.json')); GWR = list(csv.DictReader(open(f'{O}/figs/gwtc_echo_snr.csv')))
def _tn(n): return n.split('-')[0].replace('_', '\\_')
_byAp = sorted(GWR, key=lambda r: -float(r['snr_Aplus_median']))
assert _byAp[0]['name'].startswith('GW231123') and all(GWJ['n_above'][d]['1.0'] == 0 for d in ('aLIGO O4', 'aLIGO design', 'A+')), 'LVK statement (no event above SNR 1 in the LIGO network) no longer holds'
# the same observed events in one ET-D or CE interferometer (gwtc_waterfall.py)
_t3 = GWJ['top5_3G']; assert _t3['CE'][0]['name'].startswith('GW231123') and _t3['ET-D'][0]['name'].startswith('GW231123') and GWJ['n_above']['CE']['5.0'] == 1 and GWJ['n_above']['ET-D']['5.0'] == 0 and [x['name'] for x in GWJ['above5']['CE']] == [_t3['CE'][0]['name']]
N['GWtopCE'] = sig(_t3['CE'][0]['median'], 2); N['GWtopCElo'], N['GWtopCEhi'] = sig(_t3['CE'][0]['min'], 2), sig(_t3['CE'][0]['max'], 2); N['GWtopET'] = sig(_t3['ET-D'][0]['median'], 2)
N['GWsecondCE'], N['GWthirdCE'] = _tn(_t3['CE'][1]['name']), _tn(_t3['CE'][2]['name']); N['GWsecondCEsnr'], N['GWthirdCEsnr'] = sig(_t3['CE'][1]['median'], 2), sig(_t3['CE'][2]['median'], 2)
N['GWnCEone'] = str(GWJ['n_above']['CE']['1.0']); N['GWnETone'] = str(GWJ['n_above']['ET-D']['1.0'])
_wn = {0: 'no event exceeds', 1: 'only one event (GW231123) exceeds', 2: 'two events exceed', 3: 'three events exceed', 4: 'four events exceed'}
N['GWn03Ap'] = _wn.get(GWJ['n_above']['A+']['0.3'], str(GWJ['n_above']['A+']['0.3']) + ' events exceed'); N['GWn03O4'] = str(GWJ['n_above']['aLIGO O4']['0.3']); N['GWnO4'] = str(GWJ['n_above']['aLIGO O4']['0.1'])
N['GWn'] = str(GWJ['n_events'])
N['GWtopOfour'], N['GWtopDes'], N['GWtopAp'] = (sig(float(_byAp[0][f'snr_{k}_median']), 2) for k in ('aLIGO_O4', 'aLIGO_design', 'Aplus'))
N['GWsecond'], N['GWthird'] = _tn(_byAp[1]['name']), _tn(_byAp[2]['name']); N['GWsecondAp'], N['GWthirdAp'] = sig(float(_byAp[1]['snr_Aplus_median']), 2), sig(float(_byAp[2]['snr_Aplus_median']), 2)
N['GWnAp'] = str(GWJ['n_above']['A+']['0.1'])
_g14 = next(r for r in GWR if r['name'].startswith('GW250114')); N['GWonefourAp'] = sig(float(_g14['snr_Aplus_median']), 2); N['GWonefourchi'] = f"{float(_g14['chi_f']):.2f}"
# ---------------- progenitors of the spin templates: the hole before absorption for every remnant spin (Appendix A table)
_PT = ['T_chi0p40', 'T_chi0p55', 'T_chi0p65', 'V0', 'T_chi0p78', 'T_chi0p795', 'T_chi0p81', 'T_chi0p825', 'GW231123', 'T_chi0p90', 'T_chi0p95']
_FOLD = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', 'progenitor_fold.json')))      # checks/progenitor_fold_check.py: all roots of the mapping across 0.78 < chi_f < 0.84
_NEWT = ('T_chi0p795', 'T_chi0p81', 'T_chi0p825')       # the three transition templates between 0.78 and 0.84
_prow = []; _shifts = {}; _TM = {}
for _t in _PT:
    _a_ = json.load(open(f'{A.runs}/{_t}/params.json')); _m = json.load(open(f'{A.runs}/{_t}/params_for_backreaction.json'))['pre_absorption_mapping']; assert _m.get('settled_is_remnant') and _m['n_roots'] == (3 if _t == 'T_chi0p81' else 1), _t      # chi_f = 0.81 lies in the narrow interval with three roots; the root nearest to chi_f is adopted
    _r = _m['ratio']; _sh = (2*_a_['OmH'] - _m['mOmH_pre_units']*_r)/(_m['kc_pre_units']*_r); _shifts[_t] = _sh; _TM[_t] = dict(_m, chif=_a_['chif'], shift=_sh, Lstar=_m['Lstar_pre_units']/_r, w220=_a_['w220'][0], mOmi=_m['mOmH_pre_units']*_r)
    _cs = f"{_a_['chif']:.3f}"; _cs = _cs[:-1] if _cs.endswith('0') else _cs; _lab = {'V0': 'GW150914-like', 'GW231123': 'GW231123-like'}.get(_t, f"$\\chi_f={_cs}$ template" + ('$^\\ast$' if _m['n_roots'] > 1 else ''))
    _prow.append(f"{_lab} & {_a_['chif']:.3f} & {100*_a_['E_RD_phys_Msun']/_a_['Mf']:.2f} & {_m['eps_E_cap']:.2f} & {_m['chi_pre']:.3f} & ${100*_m['dM_over_Mf']:+.2f}$ & ${_m['net_over_gross_pre']:+.3f}$ & ${_sh:+.1f}$ & {_m['Lstar_pre_units']/_r:.0f} & {_m['amp_factor']:.2f}\\\\")
N['TABLE_PROGENITOR'] = '\n'.join(_prow); N['shiftmin'] = f"{abs(min(_shifts.values())):.0f}"; N['shiftmax'] = f"{max(_shifts.values()):+.1f}"; assert min(_shifts.values()) < 0 < max(_shifts.values())
_m95, _m90, _m78 = _TM['T_chi0p95'], _TM['T_chi0p90'], _TM['T_chi0p78']; assert _m95['eps_E_cap'] < 1 and abs(_m95['chi_pre'] - _m95['chi_max']) < 1e-9 and all(abs(_TM[t]['eps_E_cap'] - 1) < 1e-12 for t in _PT if t != 'T_chi0p95')
N['epscap'] = f"{_m95['eps_E_cap']:.2f}"; N['chimax'] = f"{_m95['chi_max']:.3f}"; N['chi95'] = f"{_m95['chif']:.3f}"; N['amp95'] = f"{_m95['amp_factor']:.2f}"; N['Lstar95'] = f"{_m95['Lstar']:.0f}"; N['chii90'] = f"{_m90['chi_pre']:.3f}"
N['amp90'] = f"{_m90['amp_factor']:.2f}"; N['Lstar90'] = f"{_m90['Lstar']:.0f}"; N['shift90'] = f"{abs(_m90['shift']):.0f}"; N['chii78'] = f"{_m78['chi_pre']:.3f}"; N['netgross78'] = f"{_m78['net_over_gross_pre']:.2f}"
_ampl = [_TM[t]['amp_factor'] for t in _PT if _TM[t]['chif'] < 0.85]; N['ampmin'] = f'{min(_ampl):.2f}'; N['ampmax'] = f'{max(_ampl):.2f}'
for _t, _k in (('T_chi0p90', 'ninety'), ('T_chi0p95', 'ninefive')):
    _g = json.load(open(f'{A.runs}/{_t}/reformed_cavity.json'))['gain_boltzmann_range']; N[f'gain{_k}min'] = sig(_g[0], 2); N[f'gain{_k}max'] = sig(_g[1], 2)
    _bw = json.load(open(f'{A.runs}/{_t}/params_for_backreaction.json')); N[f'nres{_k}'] = f"{2.6*_TM[_t]['kc_pre_units']*_TM[_t]['ratio']/(math.pi/abs(_bw['rstar_wall_M'])):.1f}"
# spin at which the net absorbed energy changes sign on the absorbing hole (between the templates)
_lo78 = max((_TM[t] for t in _PT if _TM[t]['net_over_gross_pre'] > 0), key=lambda x: x['chif']); N['mOmiLo'] = f"{_lo78['mOmi']:.3f}"; N['wtwoLo'] = f"{_lo78['w220']:.3f}"
assert _lo78 is _TM['T_chi0p81'] and _lo78['mOmi'] < _lo78['w220'] and abs(float(N['causalnode']) - _dp['single_B_causal']['u_min_minus_ue']) < 3, 'sign-change template or causal dip of the first echo inconsistent'
_sgn = [(_TM[t]['chif'], _TM[t]['net_over_gross_pre']) for t in _PT]
def _c3(c): s_ = f'{c:.3f}'; return s_[:-1] if s_.endswith('0') else s_
N['chiflipLo'] = _c3(max(c for c, n in _sgn if n > 0)); N['chiflipHi'] = _c3(min(c for c, n in _sgn if n < 0))
_hi82 = min((_TM[t] for t in _PT if _TM[t]['net_over_gross_pre'] < 0), key=lambda x: x['chif']); assert _hi82 is _TM['T_chi0p825']
N['chiiLo'] = f"{_lo78['chi_pre']:.3f}"; N['netgrossLo'] = f"{_lo78['net_over_gross_pre']:.2f}"; N['chiiHi'] = f"{_hi82['chi_pre']:.3f}"; N['netgrossHi'] = f"{_hi82['net_over_gross_pre']:.2f}"
# the fold of the mapping (three holes before absorption for one remnant) and the interpolation test across it (checks/progenitor_fold_check.py, checks/spin_transition_check.py)
_ft = _FOLD['templates']; assert all(abs(_ft[t_]['adopted'] - _TM[t_]['chi_pre']) < 1e-6 and _ft[t_]['n_roots'] == _TM[t_]['n_roots'] for t_ in ('T_chi0p78', 'T_chi0p795', 'T_chi0p81', 'T_chi0p825')), 'checks/progenitor_fold_check.py is stale'
_sc = _FOLD['scan']; _three = [s_['chi_f'] for s_ in _sc if len(s_['roots']) == 3]; assert _three and all(len(s_['roots']) in (1, 3) for s_ in _sc)
N['foldBelow'] = _c3(max(s_['chi_f'] for s_ in _sc if s_['chi_f'] < min(_three))); N['foldAbove'] = f"{min(s_['chi_f'] for s_ in _sc if s_['chi_f'] > max(_three)):.4f}".rstrip('0')
N['foldRoots'] = ', '.join(f'{x:.3f}' for x in _ft['T_chi0p81']['roots'][:-1]) + f"\\ {{\\rm and}}\\ {_ft['T_chi0p81']['roots'][-1]:.3f}"; assert len(_ft['T_chi0p81']['roots']) == 3 and abs(_ft['T_chi0p81']['roots'][0] - _lo78['chi_pre']) < 1e-6
assert all(s_['net_frac'] > 0 for s_ in _sc if s_['chi_f'] <= max(_three)) and all(s_['net_frac'] < 0 for s_ in _sc if s_['chi_f'] > max(_three)), 'net flux across the fold: text of Sec. III no longer holds'
_ST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', 'spin_transition_templates.json'))); _sr = _ST['rho_surv_over_chi0p78']
assert all(abs(_ST['chi'][t_] - _TM[t_]['chif']) < 1e-9 for t_ in _NEWT), 'checks/spin_transition_check.py is stale'
_r8178 = _sr['T_chi0p81']; _r8184 = [a_/b_ for a_, b_ in zip(_sr['T_chi0p81'], _sr['T_chi0p84'])]; assert min(_r8184) > 1.05 and min(_r8178) > 1.3
N['rhoEOvsSE'] = f'{min(_r8178):.1f}$--${max(_r8178):.1f}'; N['rhoEOvsEF'] = f'{min(_r8184):.1f}$--${max(_r8184):.1f}'
N['dropOneMax'] = f"{100*max(abs(x - 1) for t_ in ('T_chi0p78', 'T_chi0p795', 'T_chi0p81', 'T_chi0p825', 'T_chi0p84') for x in _ST['drop_one'][t_]['total']):.0f}"
N['oldGridFac'] = f"{max(_ST['coarse']['T_chi0p81']['total']):.2f}"; assert float(N['oldGridFac']) > 1.2 and float(N['dropOneMax']) < 25
# ---------------- coherent-mode check (code/checks/coherent_modes.py <run>): interference and residual of the line reconstruction
_cmf = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', ('coherent_modes.json' if os.path.basename(O.rstrip('/')) == 'V0' else f"coherent_modes_{os.path.basename(O.rstrip('/'))}.json"))
if not os.path.exists(_cmf): raise SystemExit(f'fill_v5.py: run  python checks/coherent_modes.py {os.path.basename(O.rstrip("/"))}  first ({_cmf} missing)')
_cm = json.load(open(_cmf))['common_grid_modes']   # both frequency steps, all phi0, CE and DECIGO
N['intlo'] = f"{100*min(r_['interference_over_signal'] for r_ in _cm):.1f}"; N['inthi'] = f"{100*max(r_['interference_over_signal'] for r_ in _cm):.1f}"
N['reslo'] = f"{100*min(r_['residual_norm_over_signal'] for r_ in _cm):.0f}"; N['reshi'] = f"{100*max(r_['residual_norm_over_signal'] for r_ in _cm):.0f}"
# ---------------- which metric carries the first reflection (metric_choice_figure.py)
MC = json.load(open(f'{O}/figs/metric_choice.json'))
for _tag, _key in (('', os.path.basename(O.rstrip('/'))), ('G', os.path.basename(_GO.rstrip('/')))):
    _m = MC[_key]; _s = _m['summary']; _c = _m['cases']
    N[f'{_tag}mcPostPre'] = f"{_s['peak_post_over_pre']:.2f}"; N[f'{_tag}mcPostPrePct'] = f"{100*(_s['peak_post_over_pre'] - 1):+.0f}"; N[f'{_tag}mcShift'] = f"{_s['threshold_shift_over_kc']:+.1f}"
    assert abs(_c['post']['peak_over_hpeak']/(DN['survivor']['Boltzmann'] if not _tag else E2['survivor'])['peak'] - 1) < 0.02 and abs(_c['pre']['peak_over_hpeak']/(DNpre['survivor']['Boltzmann'] if not _tag else E2pre['survivor'])['peak'] - 1) < 0.02, 'metric_choice.json does not reproduce the pipeline survivors'
# ---------------- reach against spin, second-generation reach, spin-blind ratios, origin of the GW231123-like/GW150914-like survivor ratio
_dz = [d for d in WKEY if max(WF[f'{d}|Boltzmann|reformed_max']['z8_max'], WFG[f'{d}|Boltzmann|reformed_max']['z8_max'], WFN[f'{d}|Boltzmann|reformed_max']['z8_max']) < 19.9]
_gG = [WFG[f'{d}|Boltzmann|reformed_median']['z8_max']/WF[f'{d}|Boltzmann|reformed_median']['z8_max'] for d in _dz]; N['wfGmin'] = f'{min(_gG):.1f}'; N['wfGmax'] = f'{max(_gG):.1f}'; N['wfGmed'] = f'{np.median(_gG):.1f}'
N['wfNlo'] = f"{min(WFN[f'{d}|Boltzmann|reformed_min']['z8_max']/WF[f'{d}|Boltzmann|reformed_min']['z8_max'] for d in _dz):.1f}"; N['wfNhi'] = f"{max(WFN[f'{d}|Boltzmann|reformed_max']['z8_max']/WF[f'{d}|Boltzmann|reformed_max']['z8_max'] for d in _dz):.1f}"
_2g = sorted(['aLIGO O4', 'aLIGO design', 'A+', 'Adv. Virgo', 'KAGRA'], key=lambda d: WF[f'{d}|Boltzmann|reformed_median']['z8_max']); _lo, _hi = WF[f'{_2g[0]}|Boltzmann|reformed_median'], WF[f'{_2g[-1]}|Boltzmann|reformed_median']
_2n = {'Adv. Virgo': 'Advanced Virgo', 'aLIGO O4': 'LIGO O4', 'aLIGO design': 'LIGO design', 'A+': 'LIGO A+'}; N['wfTwoGlo'] = _2n.get(_2g[0], _2g[0]); N['wfTwoGhi'] = _2n.get(_2g[-1], _2g[-1]); N['wfTwoGDlo'] = sig(_lo['D_L8_Mpc'], 2); N['wfTwoGDhi'] = sig(_hi['D_L8_Mpc'], 2); N['wfTwoGzlo'] = sig(_lo['z8_max'], 2); N['wfTwoGzhi'] = sig(_hi['z8_max'], 2)
N['sbCE'] = f"{NM('figs_fixedspin', 'CE')['BBH_PLPP']/NM('figs', 'CE')['BBH_PLPP']:.1f}"
_sbd = [NM('figs_fixedspin', 'DECIGO')[mo]/NM('figs', 'DECIGO')[mo] for mo in MOK]; N['sbDECmin'] = (f'{min(_sbd):.1f}' if min(_sbd) >= 0.095 else sig(min(_sbd), 1)); N['sbDECmax'] = f'{max(_sbd):.1f}'
_sbl = [NM('figs_fixedspin', 'LISA')[mo]/NM('figs', 'LISA')[mo] for mo in MOK]; N['sbLISAmin'] = (f'{min(_sbl):.1f}' if min(_sbl) >= 0.095 else sig(min(_sbl), 1)); N['sbLISAmax'] = f'{max(_sbl):.1f}'; N['fixpthreeLISA'] = nfmt(NM('figs_fixedspin', 'LISA')['pop3'])
def _surv_factors(run):   # survivor peak ~ tau_1 * [packet amplitude at threshold] * (2/w_thr^2) * k_c^2 (Sec. IV): the four factors of one run
    d_ = np.load(f'{run}/echo_spectra.npz'); p_ = json.load(open(f'{run}/params.json')); b_ = json.load(open(f'{run}/params_for_backreaction.json')); w_, k_ = d_['omega'], d_['k']; z_ = p_.get('redshift', 0.0) or 0.0
    kc_ = _ec.backreaction_net(b_, b_['M_f_Msun'], b_['chi_f'], p_['E_RD_phys_Msun']/b_['M_f_Msun'], b_['J_over_E_spectral'], 1.0, M_wall_msun=_ec.wall_mass(b_['M_f_Msun'], z_))['kc']; s_ = (np.abs(k_) < kc_) & (np.abs(k_) > 0.2*kc_)
    return dict(tau=float(np.mean(np.abs(d_['T_SN_to_psi4inf'][s_]*d_['sqrt_fin_over_fout'][s_])/np.abs(k_[s_]))), amp=float(np.mean(np.abs(d_['A_trans']*d_['incident_psi4_spectrum_rstar_m20'])[np.abs(k_) < kc_]))*b_['scaleE'], band=kc_**2/float(w_[0] - k_[0])**2)
_sf, _sfG = _surv_factors(O), _surv_factors(_GO); _tr, _ar, _br_ = _sfG['tau']/_sf['tau'], _sfG['amp']/_sf['amp'], _sfG['band']/_sf['band']
assert abs(_tr*_ar*_br_/(E2['survivor']['peak']/DN['survivor']['Boltzmann']['peak']) - 1) < 0.05, ('factor decomposition of the survivor ratio fails', _tr, _ar, _br_)
N['tauratio'] = f'{_tr:.1f}'; N['athrratio'] = f'{_ar:.1f}'; N['bandratio'] = f'{_br_:.2f}'
# ---------------- GW231123 with the net absorbed-energy normalisation (net_normalisation_gw231123.py; Sec. VI and conclusion 4)
_NN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'net_normalisation', 'net_normalisation_gw231123.json'))); _nc = _NN['cases']; _O4n, _Mn = 'H-L network, projected O4', 'H-L network, noise measured at the event'
_ng = _nc['gross (paper default)']['psd'][_O4n]; _nn = _nc['net, largest consistent net energy']; _nq = _NN['net']
assert abs(_ng['reformed_median']/SG['aLIGO O4']['reformed_B_Ninf']['median'] - 1) < 0.01 and abs(_ng['scaled_reformed']/SG['scaled_to_observed']['aLIGO O4']['reformed'] - 1) < 0.01, 'net-normalisation study does not reproduce the default GW231123-like SNRs'
assert abs(_NN['net_over_gross_on_remnant'] - GMAP['net_over_gross_on_remnant']) < 1e-9 and abs(_NN['rho_obs'] - 20.7) < 1e-9 and abs(_NN['gross']['chi_i'] - GMAP['chi_pre']) < 1e-9 and not _NN['net_eps1_has_progenitor'] and _nq['n_roots'] == 1
N['netEpsMax'] = f"{100*_nq['eps_max']:.2f}"; N['netChii'] = f"{_nq['chi_i']:.3f}"; N['netNG'] = f"{_nq['net_over_gross']:.3f}"; N['netAmp'] = f"{_nq['amp_over_gross_default']:.2f}"; N['netGrossPct'] = f"{100*_nq['gross_flux_over_Mf']:.2f}"
N['netAbsPct'] = f"{100*_nq['absorbed_over_Mf']:.3f}"; N['netExtPct'] = f"{100*_nq['extracted_over_Mf']:.3f}"; N['netKc'] = sci(_nn['kc'], 2); N['netLstar'] = f"{_nn['Lstar']:.0f}"
N['netO'] = sig(_nn['psd'][_O4n]['reformed_median'], 2); N['netOrng'] = rng2(_nn['psd'][_O4n]['reformed_min'], _nn['psd'][_O4n]['reformed_max']); N['netOscaled'] = sig(_nn['psd'][_O4n]['scaled_reformed'], 1)
N['netMeas'] = sig(_nn['psd'][_Mn]['reformed_median'], 2); N['netMeasScaled'] = sig(_nn['psd'][_Mn]['scaled_reformed'], 1); N['netRatio'] = f"{_nn['psd'][_O4n]['reformed_median']/_ng['reformed_median']:.2f}"
N['GmeasO'] = sig(_nc['gross (paper default)']['psd'][_Mn]['reformed_median'], 2); N['GmeasScaled'] = sig(_nc['gross (paper default)']['psd'][_Mn]['scaled_reformed'], 2)
_nb = _nc['gross, hole before absorption (bracket)']['psd']; N['GpreO'] = sig(_nb[_O4n]['reformed_median'], 2); N['GpreOrng'] = rng2(_nb[_O4n]['reformed_min'], _nb[_O4n]['reformed_max']); N['GpreOs'] = sig(_nb[_O4n]['survivor'], 2)
# ---------------- LIGO Hanford-Livingston network (echo_common.hl_network; every LIGO number of the paper)
_HLn = _ec.hl_network(); _hle = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', 'hl_network.json')))
assert abs(_HLn['W2_opt']/_hle['W2_opt'] - 1) < 1e-9 and _hle['max_abs_diff_patterns_vs_pycbc'] < 1e-5 and abs(_NN['network']['W2_opt']/_HLn['W2_opt'] - 1) < 1e-9, 'Hanford-Livingston network constants are inconsistent'
N['hlW'] = f"{_HLn['W_opt']:.2f}"; N['hlWtwo'] = f"{_HLn['W2_opt']:.2f}"; N['hlSep'] = f"{_hle['HL_separation_deg']:.0f}"; N['hlG'] = f"{np.mean(_HLn['g_opt']):.2f}"; N['hlAvg'] = f"{1/np.sqrt(_HLn['mean_w2']):.2f}"; N['hlMeanW'] = f"{_HLn['mean_w2']:.3f}"
for _r in (O, _GO): assert all(abs(json.load(open(f'{_r}/snr_ground_detectors.json')).get('hl_W2_opt', 0)/_HLn['W2_opt'] - 1) < 1e-9 for _ in (0,)), f'{_r}/snr_ground_detectors.json was not made with the Hanford-Livingston network'
# ---------------- why the re-formed gain of the GW231123-like source can fall below one (checks/reformed_gain_phase_check.py)
_gp = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', 'reformed_gain_phase.json'))); _gpV, _gpG = _gp['GW150914-like'], _gp['GW231123-like']
assert abs(_gpV['k_c'] - DN['k_c']) < 1e-12 and abs(_gpG['k_c'] - E2['k_c']) < 1e-12 and abs(_gpG['at_min']['phi0'] - math.pi) < 0.06 and _gpV['share_phi0_gain_below_one'] == 0 and abs(_gpG['gain_flat_min']/RCG['gain_boltzmann_range'][0] - 1) < 0.03
assert all(abs(abs(x) - 0.8) < 0.05 for o in (_gpV, _gpG) for x in o['survivor_lobes_k_over_kc']) and sorted(round(abs(x), 1) for x in _gpG['at_min']['resonances_k_over_kc']) == [0.0, round(_gpG['mode_spacing_over_kc'], 1)]*1 + [round(_gpG['mode_spacing_over_kc'], 1)]
N['modesp'] = f"{_gpV['mode_spacing_over_kc']:.2f}"; N['Gmodesp'] = f"{_gpG['mode_spacing_over_kc']:.2f}"; N['GoffRes'] = f"{np.mean(_gpG['at_min']['factor_at_lobes']):.2f}"
# ---------------- phase statistics of the gain, common surface phase of the counts, DECIGO usable band, numerical checks
_gn0, _gnG = RC0['gain_native_mass'], RCG['gain_native_mass']; assert _gn0['share_below_one'] == 0 and not (np.array(RC0['gain_boltzmann']) < 1).any() and 0 < _gnG['share_below_one'] < 0.2 and RC0['n_phi_stat'] == RCG['n_phi_stat'] >= 2048
N['GshareBelow'] = sig(100*_gnG['share_below_one'], 2); N['nphistat'] = str(RCG['n_phi_stat'])
_gT = {t_: json.load(open(f'{A.runs}/{t_}/reformed_cavity.json')) for t_ in sorted(set(PM['templates']) | set(PM.get('templates_mbh', {})))}
for t_, k_ in (('T_chi0p825', 'ET'), ('T_chi0p84', 'EF'), ('T_chi0p90', 'NT'), ('T_chi0p95', 'NF')): N[f'gmin{k_}'] = f"{_gT[t_]['gain_boltzmann_range'][0]:.2f}"; assert _gT[t_]['gain_boltzmann_range'][0] < 1
assert all(g_['gain_boltzmann_range'][0] > 1 for t_, g_ in _gT.items() if g_['chi_f'] < 0.82), 'gain below one for a template below chi_f = 0.825 (text of Sec. V)'
_gc = {t_: 100*(g_['gain_native_mass']['median_16']/g_['gain_native_mass']['median'] - 1) for t_, g_ in _gT.items()}
N['gconvNF'] = sig(abs(_gc['T_chi0p95']), 2); N['gconvNT'] = sig(abs(_gc['T_chi0p90']), 2); N['gconvRest'] = sig(max(abs(v_) for t_, v_ in _gc.items() if t_ not in ('T_chi0p95', 'T_chi0p90')), 1)
assert abs(_gc['T_chi0p95']) > 5 and abs(_gc['T_chi0p90']) > 2 and float(N['gconvRest']) < 1
_BG = json.load(open(f'{_GO}/params_for_backreaction.json'))
N['RBedge'] = f"{math.exp(-1.3*DN['k_c']/(2*B['T_H_over_Minv'])):.2f}"; N['GRBedge'] = f"{math.exp(-1.3*E2['k_c']/(2*_BG['T_H_over_Minv'])):.2f}"; N['bLor'] = f"{1/(2*B['T_H_over_Minv']):.1f}"
_cA, _cB = 100*(CV['V0']['peakB']/CV['V1']['peakB'] - 1), 100*(CV['V2']['peakB']/CV['V0']['peakB'] - 1); assert _cA*_cB < 0 and abs(_cB) < abs(_cA), 'resolution sequence of the convergence table: text of the appendix no longer holds'
N['convstepA'] = f'{_cA:+.2f}'; N['convstepB'] = f'{_cB:+.3f}'
_PH = PRmed['phase']; N['nphipop'] = str(_PH['n_phase']); assert _PH['common_phase'] and _PH['n_phase'] >= 256 and all(PRS[n_]['phase']['n_phase'] == _PH['n_phase'] for n_ in ('figs_reformed_min', 'figs_reformed_max'))
_mm = [c_['mean']/c_['median'] for tk_ in ('8', '5') for d_ in PKEY for k_, c_ in _PH['counts'][tk_][d_].items() if k_ in KEYS_T and c_['median'] > 0.01]
N['meanMedLo'], N['meanMedHi'] = f'{min(_mm):.2f}', f'{max(_mm):.2f}'; N['meanMedMax'] = f'{max(max(_mm), 1/min(_mm)):.1f}'
for tk_ in ('8', '5'):                       # the three files must hold the median, the minimum and the maximum of the same common-phase counts
    for d_ in PKEY:
        for k_, c_ in _PH['counts'][tk_][d_].items():
            if k_ in KEYS_T: assert abs(NM('figs', d_, None if tk_ == '8' else tk_)[k_] - c_['median']) <= 1e-9*max(c_['median'], 1e-30) and abs(NM('figs_reformed_min', d_, None if tk_ == '8' else tk_)[k_] - c_['min']) <= 1e-9*max(c_['min'], 1e-30) and abs(NM('figs_reformed_max', d_, None if tk_ == '8' else tk_)[k_] - c_['max']) <= 1e-9*max(c_['max'], 1e-30), (tk_, d_, k_)
for mo, mk in MOK4.items(): N[f'fcFive{mk}'] = rf_(mo, '5').strip('$'); N[f'fc{mk}'] = rf_(mo).strip('$')
_fsh = {mo: 100*NF('figs', '5')[mo]/NM('figs', 'DECIGO', '5')[mo] for mo in MOK4}; N['fcShareLo'], N['fcShareHi'] = f'{min(_fsh.values()):.0f}', f'{max(_fsh.values()):.0f}'; N['fcShareHsn'] = f'{_fsh[HSK]:.0f}'
assert max(_fsh.values()) < 50, 'most of the DECIGO forecast no longer lies below 0.2 Hz (text of Sec. VI)'
# cavity modes (Sec. V): the geometric round-trip time 2|r*_wall| against the derivative of the full round-trip phase, arg(R_BH W), across the escape band
_rt = []
for _r, _kc in ((O, DN['k_c']), (_GO, E2['k_c'])):
    _d = np.load(f'{_r}/echo_spectra.npz'); _b = json.load(open(f'{_r}/params_for_backreaction.json')); _dp = np.gradient(np.unwrap(np.angle(_d['R_in_SN']*_d['sqrt_fin_over_fout'])), _d['omega'])
    _rt += list(_dp[np.abs(_d['k']) < 1.3*_kc]/(2*abs(_b['rstar_wall_M'])))
assert max(_rt) < 0 and min(_rt) > -0.02, 'phase derivative of R_BH across the band: text of Sec. V no longer holds'
N['rtPhaseLo'], N['rtPhaseHi'] = f'{100*min(abs(x) for x in _rt):.1f}', f'{100*max(abs(x) for x in _rt):.1f}'
assert abs(float(N['modesp']) - math.pi/abs(B['rstar_wall_M'])/DN['k_c']) < 0.006 and abs(float(N['nres']) - 2.6/float(N['modesp'])) < 0.06, 'cavity spacing of Sec. V and Sec. III disagree'
_cg = PM['weighted_catalogues'][HSK]['chi_gt_one']; N['hsnChiGtN'] = {k_: w_ for k_, w_ in enumerate(('no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'))}.get(_cg['n'], str(_cg['n']))
N['hsnChiGtShare'] = f"{sig(100*_cg['rate_per_yr']/_cg['total_rate_per_yr'], 1)}\\%"; N['hsnChiGtMax'] = f"{_cg['max']:.4f}"; assert 0 < _cg['n'] < 100 and _cg['max'] < 1.01
# ---------------- Taiji against LISA: ratio of the echo SNRs of the same source (generic template, single reflection), 1e6-1e8 Msun
_tjr = {M_: snr('Taiji', M_, 'snr_survivor_boltzmann')/snr('LISA', M_, 'snr_survivor_boltzmann') for M_ in (1e6, 3e6, 1e7, 3e7, 1e8)}
N['TJratLo'], N['TJratHi'] = f'{min(_tjr.values()):.1f}', f'{max(_tjr.values()):.1f}'; N['TJratThree'] = f'{_tjr[3e6]:.1f}'; N['TJratTen'] = f'{_tjr[1e7]:.2f}'
assert max(_tjr, key=_tjr.get) == 1e6 and min(_tjr, key=_tjr.get) == 1e7 and _tjr[1e7] < 1 < _tjr[3e6], 'Taiji sentence of Sec. VI no longer holds'
# ---------------- how acausal is the zero-phase survivor (checks/zero_phase_precursor.py), Appendix on filter robustness
_zp = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checks', 'evidence', 'zero_phase_precursor.json'))); _z0, _zg = _zp['V0'], _zp['GW231123']
N['zpLam'], N['GzpLam'] = f"{_z0['band_min_wavelength_M']:.0f}", f"{_zg['band_min_wavelength_M']:.0f}"; N['zpDepth'], N['GzpDepth'] = f"{-_z0['rs_wall_M']:.0f}", f"{-_zg['rs_wall_M']:.0f}"
N['zpEdge'] = f"{_z0['ue_M'] - 2*_z0['Lstar_M']:.0f}"; N['zpEdgePre'] = sig(100*_z0['frac_before_ue_minus_2Lstar'], 2); assert _z0['ue_M'] - 2*_z0['Lstar_M'] > 0 > _zg['ue_M'] - 2*_zg['Lstar_M'] and _z0['frac_before_ue_minus_2Lstar'] > _z0['frac_before_merger_peak']      # earliest arrival of a response generated inside the layer
N['zpWallPre'], N['GzpWallPre'] = (f"{z_['rs_wall_pre_M']:.0f}" for z_ in (_z0, _zg)); N['zpTopPre'], N['GzpTopPre'] = (f"{z_['layer_top_pre_rstar_M']:.1f}" for z_ in (_z0, _zg))      # layer of the hole before absorption (units of M_f)
N['zpUpre'], N['GzpUpre'] = (f"{z_['u_layer_pre_M']:.0f}" for z_ in (_z0, _zg)); N['zpPreLayer'], N['GzpPreLayer'] = (sig(100*z_['frac_before_layer_pre'], 2) for z_ in (_z0, _zg))
assert all(z_['energy_measure'] == 'int |dh/du|^2 du' and z_['u_layer_pre_M'] > 0 and z_['frac_before_layer_pre'] >= z_['frac_before_merger_peak'] and abs(z_['layer_top_pre_rstar_M'] - z_['rs_wall_pre_M'] - z_['Lstar_M']) < 1e-6*z_['Lstar_M'] for z_ in (_z0, _zg))
assert abs(_z0['rs_wall_pre_M'] - float(N['Drswi'])) < 0.06 and abs(_z0['layer_top_pre_rstar_M'] - float(N['Drseq'])) < 0.006, 'layer of the hole before absorption differs from Appendix B'
N['zpTop'] = f"{_z0['layer_top_rstar_M']:.0f}"; N['zpPre'], N['GzpPre'] = sig(100*_z0['frac_before_merger_peak'], 2), sig(100*_zg['frac_before_merger_peak'], 2)
assert all(z['band_min_wavelength_M'] > -z['rs_wall_M'] and z['frac_before_merger_peak'] < 0.05 and abs(z['frac_before_ue'] - 0.5) < 0.01 for z in (_z0, _zg)), 'zero-phase paragraph of the robustness appendix no longer holds'
assert -60 < _z0['layer_top_rstar_M'] < -20 and _zg['layer_top_rstar_M'] > 0, 'layer extent quoted in the zero-phase paragraph no longer holds'
# ---------------- substitute
T = open(A.template).read(); keys = set(re.findall(r'<<([A-Za-z0-9_]+)>>', T)); miss = sorted(k for k in keys if k not in N)
if miss: raise SystemExit(f'unknown markers: {miss}')
for k in keys: T = T.replace(f'<<{k}>>', N[k])
_abs = T[T.find('\\begin{abstract}') + len('\\begin{abstract}'):T.find('\\end{abstract}')].strip()
assert len(_abs) <= 1920, f'abstract is {len(_abs)} characters; the arXiv limit is 1920'
open(A.out.replace('.tex', '_arxiv_abstract.txt'), 'w').write(_abs.replace('~', ' ') + '\n')      # abstract as pasted into the arXiv form
assert not re.search(r'----|--\$--|(?<![0-9$])--\\%', T[T.find('\\begin{document}'):]), 'a zero or undefined value was printed as a dash in the text'
# bibliography: separate BibTeX file next to the template (apsrev4-2 numbers the references in order of citation); every cited key must be in it and every entry must be cited
_bibf = os.path.join(os.path.dirname(os.path.abspath(A.template)), 'echo_article_v5.bib'); _bibs = open(_bibf).read(); _bibk = re.findall(r'^@\w+\{([^,\s]+),', _bibs, re.M)
assert len(_bibk) == len(set(_bibk)), 'duplicate keys in echo_article_v5.bib'
_cits = []
for _m in re.finditer(r'\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}', '\n'.join(re.sub(r'(?<!\\)%.*$', '', _l) for _l in T[T.find('\\begin{document}'):].split('\n'))):
    for _k in _m.group(1).split(','):
        if _k.strip() and _k.strip() not in _cits: _cits.append(_k.strip())
assert not [k for k in _cits if k not in _bibk], ('cited but not in echo_article_v5.bib', [k for k in _cits if k not in _bibk])
assert not [k for k in _bibk if k not in _cits], ('in echo_article_v5.bib but not cited', [k for k in _bibk if k not in _cits])
assert '\\bibliography{echo_article_v5}' in T and 'thebibliography' not in T
def _math_spans(line):
    out_ = []; inm = False; st = 0; k = 0
    while k < len(line):
        if line[k] == '\\': k += 2; continue
        if line[k] == '$':
            if inm: out_.append(line[st:k])
            else: st = k + 1
            inm = not inm
        k += 1
    return out_
_dd = [(i_ + 1, sp_[:60]) for i_, l_ in enumerate(T.split('\n')) if not l_.lstrip().startswith('%') for sp_ in _math_spans(l_) if '--' in sp_]
assert not _dd, ('a range was written inside one math expression (prints two minus signs)', _dd[:5])
assert '<<' not in T; open(A.out, 'w').write(T); json.dump(N, open(A.out.replace('.tex', '_numbers.json'), 'w'), indent=0)
print(f'{A.out}: {len(keys)} markers filled; unused keys: {len(set(N) - keys)}')
