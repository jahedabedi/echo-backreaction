#!/usr/bin/env python
"""Spin-aware population counts (population_rates.py) for the re-formed Boltzmann surface (the default scenario) and its brackets, run in parallel.
Every stellar-mass source gets the SNR of the chi_f template grid (runs/T_chi0p40 ... T_chi0p95, V0, GW231123), each template with its own re-formed gain
G(M, phi0) from its reformed_cavity.json.  The massive-black-hole catalogues use the generic templates only (T_chi0p40 ... T_chi0p95 with T_chi0p73 and
T_chi0p84 in place of the GW150914-like and GW231123-like runs; population_rates.py --templates-mbh).
  figs:                     re-formed; counts = median over a surface phase phi0 common to all sources (256 phases; population_rates.py, key 'phase')
                            -> main waterfall/population figures and display numbers
  figs_reformed_{min,max}:  written by the same run (--phase-sets): counts, clamped shares and loudest signals at the least and the most favourable common
                            phase; single-source items (reach, reference events, spin scan) with the smallest / largest gain over phi0 at each mass
  figs_kc05, figs_kc2:      filter-width bracket k_c -> 0.5 k_c, 2 k_c (robustness.json; survivor-SNR factor, gain held at nominal width)
  figs_single:              single reflection (surface does not re-form)
  figs_fixedspin:           every stellar-mass source uses the GW150914-like template and every massive-BH source the generic template of the same spin
                            (chi_f = 0.73): the spin-blind estimate, for comparison
  figs_seed2, figs_seed3:   default scenario with other stellar-spin seeds (sampling scatter of the stellar counts)
  figs_wideband:            every SNR multiplied by the wide-band normalisation factor of Appendix A (echo_common.packet_band_fractions on V0), median phi0
  figs_drop90:              template grid without T_chi0p90 (spin-interpolation sensitivity)
  figs_spin084[_min,_max]:  every stellar-mass remnant with the spin of GW231123 (chi_f = 0.84 template): spin dependence of the stellar count
  figs_heavy084[_min,_max]: binaries with primary mass above 100 Msun (populated by GW231123 alone) spin like GW231123 (chi_f = 0.84), all others keep the Default-model spins
  figs_gwtc4:               default scenario with the GWTC-4.0 posterior of the LVK Default BBH model instead of the GWTC-5.0 one
  figs_mbh_oldgrid:         massive-BH catalogues only, with the earlier template grid that contained the GW150914-like and GW231123-like runs (effect of the replacement)
  figs_b23all[_min,_max]:   massive-BH catalogues only: all models of the Barausse et al. (2023) release, finite and extrapolated resolution (needs the compact files
                            ../populations/barausse23/*.npz from prepare_barausse23.py; only the default model HS-nod-SN-high-accr is shipped), run one at a time
Every set stores the counts for SNR > 8 (key rates) and SNR > 5 (key rates_by_threshold); figs and figs_reformed_{min,max} also store the loudest
expected signal (key loudest: the SNR exceeded by one expected source in the mission)."""
import subprocess, sys, json, os, csv
import numpy as np
K = ['--popdir', '../populations/klein16']
def PSETS(n): return ['--phase-sets', f'../runs/V0/{n}_min', f'../runs/V0/{n}_max']      # min/max sets come from the same run as the median set (one surface phase for all sources)
RUNS = {'figs': ['--reformed', '--gain-stat', 'median', '--loudest'] + ['--phase-sets', '../runs/V0/figs_reformed_min', '../runs/V0/figs_reformed_max'],
        'figs_single': [], 'figs_fixedspin': ['--reformed', '--gain-stat', 'median', '--fixed-spin']}
FAC = {}
# filter-width bracket
_rb = '../runs/V0/figs/robustness.json'
if os.path.exists(_rb):
    R = json.load(open(_rb)); ref = R['window_shape']['raised cosine 0.7-1.3 (paper)']['Boltzmann']['snr']
    for _s, _n in (('0.5', 'figs_kc05'), ('2.0', 'figs_kc2')):
        _f = [R['kc_scale'][_s]['Boltzmann']['snr'][d]/ref[d] for d in ref]; FAC[_n] = dict(amp_scale=float(np.mean(_f)), spread=[float(min(_f)), float(max(_f))])
        RUNS[_n] = ['--reformed', '--gain-stat', 'median', '--amp-scale', f'{np.mean(_f):.4f}']
# other spin seeds, wide-band normalisation factor (Appendix A) and template-grid sensitivity
RUNS['figs_seed2'] = ['--reformed', '--gain-stat', 'median', '--seed', '20261109']; RUNS['figs_seed3'] = ['--reformed', '--gain-stat', 'median', '--seed', '20261110']
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import echo_common as _ec
    _pb = _ec.packet_band_fractions('../runs/V0', json.load(open('../runs/V0/figs/dip_numbers.json'))['k_c']); _P = json.load(open('../runs/V0/params.json')); _B = json.load(open('../runs/V0/params_for_backreaction.json'))
    _Ef = _P['E_RD_phys_Msun']/_P['Mf']     # effect of the flux definition on k_c: forward mappings from the remnant with the wide-band and the in-band fluxes (weights of the remnant; an estimate of the relative change)
    _brw = _ec.backreaction(_P['Mf'], _P['chif'], _Ef, _pb['wide_J_over_E'], net_frac=_pb['wide_net_over_gross']); _kc0 = _ec.backreaction(_P['Mf'], _P['chif'], _Ef, _B['J_over_E_spectral'], net_frac=_B['E_net_over_gross'])['kc']
    _fw = float((1/np.sqrt(_pb['gross_wide_over_band']))*(_brw['kc']/_kc0)**1.44); FAC['wideband'] = dict(amp_scale=_fw)
    RUNS['figs_wideband'] = ['--reformed', '--gain-stat', 'median', '--amp-scale', f'{_fw:.4f}']
except Exception as _e: print('wide-band set skipped:', _e)
RUNS['figs_drop90'] = ['--reformed', '--gain-stat', 'median', '--templates', '../runs/T_chi0p40', '../runs/T_chi0p55', '../runs/T_chi0p65', '../runs/V0', '../runs/T_chi0p78', '../runs/T_chi0p795', '../runs/T_chi0p81', '../runs/T_chi0p825', '../runs/GW231123', '../runs/T_chi0p95',
                       '--templates-mbh', '../runs/T_chi0p40', '../runs/T_chi0p55', '../runs/T_chi0p65', '../runs/T_chi0p73', '../runs/T_chi0p78', '../runs/T_chi0p795', '../runs/T_chi0p81', '../runs/T_chi0p825', '../runs/T_chi0p84', '../runs/T_chi0p95']
# stellar-mass BBH population with every remnant given the spin of GW231123 (chi_f = 0.84 template for all ground sources; median, min and max over phi0): isolates the spin dependence of the count
RUNS['figs_spin084'] = ['--reformed', '--gain-stat', 'median', '--fixed-spin', '--ref-ground', '../runs/GW231123'] + PSETS('figs_spin084')
# stellar-mass BBH population in which only the binaries with primary mass above 100 Msun (the range populated by GW231123 alone) take the spin of GW231123 (chi_f = 0.84); the others keep the Default-model spins
RUNS['figs_heavy084'] = ['--reformed', '--gain-stat', 'median', '--loudest', '--heavy-m1', '100'] + PSETS('figs_heavy084')
# the same default scenario with the GWTC-4.0 posterior of the Default BBH model (comparison)
if os.path.exists('../populations/gwtc4/default_bbh_hyperposterior.npz'): RUNS['figs_gwtc4'] = ['--reformed', '--gain-stat', 'median', '--bbh-hyper', '../populations/gwtc4/default_bbh_hyperposterior.npz', '--bbh-tag', 'GWTC-4.0']
# massive-BH catalogues with the earlier template grid (GW150914-like and GW231123-like runs at chi_f = 0.73 and 0.84): effect of replacing them by generic templates
RUNS['figs_mbh_oldgrid'] = ['--reformed', '--gain-stat', 'median', '--loudest', '--catalogues-only', '--templates-mbh', '../runs/T_chi0p40', '../runs/T_chi0p55', '../runs/T_chi0p65', '../runs/V0', '../runs/T_chi0p78', '../runs/T_chi0p795', '../runs/T_chi0p81', '../runs/T_chi0p825',
                            '../runs/GW231123', '../runs/T_chi0p90', '../runs/T_chi0p95', '--ref-mbh', '../runs/V0']
# every model of the Barausse et al. (2023) release (Appendix table); memory-heavy (27 million entries), so this set runs alone after the others
B23 = ['HS-nod-SN-high-accr', 'HSnodB20SN', 'HSnodB20SN_extrapolated', 'HSnodB20noSN', 'HSnodB20noSN_extrapolated', 'LSnodB20SN', 'LSnodB20SN_extrapolated', 'LSnodB20noSN', 'LSnodB20noSN_extrapolated',
       'HS-nod_B12', 'HS-nod_B12_extrapolated', 'LS-nod_B12', 'LS-nod_B12_extrapolated', 'Q3nod_K16', 'Q3nod_K16_extrapolated', 'Q3d_K16', 'Q3d_K16_extrapolated', 'popIII_K16', 'popIII_K16_extrapolated']
SEQ = []
if all(os.path.exists(f'../populations/barausse23/{m}.npz') for m in B23):
    SEQ.append('figs_b23all')
    RUNS['figs_b23all'] = ['--reformed', '--gain-stat', 'median', '--loudest', '--catalogues-only'] + PSETS('figs_b23all') + ['--wcat'] + [f"{m.replace('-', '_')}=../populations/barausse23/{m}.npz" for m in B23]
else: print('figs_b23all sets skipped: not all ../populations/barausse23/*.npz present (python prepare_barausse23.py fetch all; python prepare_barausse23.py prepare all)')
json.dump(FAC, open('../runs/V0/population_bracket_factors.json', 'w'), indent=1); print('bracket factors:', json.dumps(FAC))
if len(sys.argv) > 1: RUNS = {n: a for n, a in RUNS.items() if n in sys.argv[1:]}   # optional: run only the named sets
NPAR = int(os.environ.get('ECHO_POP_NPAR', '4'))      # sets run at the same time (each needs a few GB; the default keeps an 18 GB laptop safe)
codes = {}; _todo = [(n, a) for n, a in RUNS.items() if n not in SEQ]; _seq = [(n, a) for n, a in RUNS.items() if n in SEQ]
for _b in [_todo[_i:_i + NPAR] for _i in range(0, len(_todo), NPAR)] + [[x] for x in _seq]:
    procs = {n: subprocess.Popen([sys.executable, 'population_rates.py'] + K + a + ['--figdir', f'../runs/V0/{n}'], stdout=open(f'../runs/V0/pop_{n}.log', 'w'), stderr=subprocess.STDOUT) for n, a in _b}
    codes.update({n: p.wait() for n, p in procs.items()}); print('finished:', list(procs), flush=True)
print('exit codes:', codes)
if any(codes.values()): sys.exit(f'population_rates.py failed for {[n for n, c in codes.items() if c]} (see ../runs/V0/pop_<set>.log)')
