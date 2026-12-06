#!/usr/bin/env python
"""Massive-black-hole-binary catalogues of Barausse, Dey, Crisostomi, Panayada, Marsat & Basak, Phys. Rev. D 108, 103034 (2023) [arXiv:2307.12245]
(semi-analytic model of Barausse 2012, updated; https://people.sissa.it/~barausse/catalogs/models_LISA_after_PTAs/, readme.pdf there).

  python prepare_barausse23.py fetch [MODEL ...]      download MODEL.dat.bz2 into ../populations/barausse23/raw/ (default: HS-nod-SN-high-accr) and check the md5 in CHECKSUMS.json
  python prepare_barausse23.py prepare [MODEL ...]    raw file -> ../populations/barausse23/MODEL.npz, the compact file read by population_rates.py (--wcat)

Columns of the raw files (readme.pdf): 0 z, 1 m1, 2 m2, 3 a1, 4 a2, 5 alpha (angle between the spins), 6 beta (tilt of spin 1 to L), 7 gamma (tilt of spin 2),
8 psi (angle between the in-plane spin components), 9 a_fin, 10 m_fin, ..., 22 W_PS = comoving number density of the event [Mpc^-3].
Every entry is one merger of the model's merger trees; its rate in the observer frame is 4 pi c W_PS D_M(z)^2 per year (D_M: comoving distance; this is the
readme formula 4 pi c W_PS D_L^2/(1+z)^2 summed over the entries).  Unlike the Klein et al. (2016) files of GWToolbox, which are Monte Carlo realisations of 5 yr,
these are the complete weighted catalogues, so expected numbers are plain weighted sums.
The compact file keeps z, m1, m2, the remnant mass m_fin and spin a_fin of the catalogue, the remnant spin chi_f of the Hofmann-Barausse-Rezzolla (2016) precessing
fit from (a1, a2, beta, gamma, psi) -- the fit used for all other sources of the paper -- and the rate of the entry per year (Planck18 distances)."""
import sys, os, json, bz2, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, '..', 'populations', 'barausse23'); RAW = os.path.join(OUT, 'raw')
URL = 'https://people.sissa.it/~barausse/catalogs/models_LISA_after_PTAs/'
ALL = ['HS-nod-SN-high-accr', 'HSnodB20SN', 'HSnodB20SN_extrapolated', 'HSnodB20noSN', 'HSnodB20noSN_extrapolated', 'LSnodB20SN', 'LSnodB20SN_extrapolated', 'LSnodB20noSN', 'LSnodB20noSN_extrapolated',
       'HS-nod_B12', 'HS-nod_B12_extrapolated', 'LS-nod_B12', 'LS-nod_B12_extrapolated', 'Q3nod_K16', 'Q3nod_K16_extrapolated', 'Q3d_K16', 'Q3d_K16_extrapolated', 'popIII_K16', 'popIII_K16_extrapolated']
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def checks(): p = os.path.join(OUT, 'CHECKSUMS.json'); return json.load(open(p)) if os.path.exists(p) else {}
def fetch(models):
    import requests
    os.makedirs(RAW, exist_ok=True); cs = checks()
    for m in models:
        p = os.path.join(RAW, m + '.dat.bz2')
        if not os.path.exists(p):
            with requests.get(URL + m + '.dat.bz2', stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(p + '.part', 'wb') as f:
                    for ch in r.iter_content(1 << 20): f.write(ch)
            os.replace(p + '.part', p)
        h = md5(p); ok = cs.get(m, {}).get('md5_bz2')
        print(f'{m}: {os.path.getsize(p)/1e6:.1f} MB, md5 {h}' + ('' if ok is None else (' (matches CHECKSUMS.json)' if ok == h else ' *** DIFFERS from CHECKSUMS.json ***')))
def prepare(models):
    from astropy.cosmology import Planck18
    from lalinference.imrtgr import nrutils as nr
    cs = checks(); C_MPC_YR = 299792.458/3.0856775814913674e19*3.15576e7       # c in Mpc per Julian year
    zg = np.linspace(0.0, 40.0, 40001); DMg = Planck18.comoving_distance(zg).value
    for m in models:
        p = os.path.join(RAW, m + '.dat.bz2'); D = np.loadtxt(bz2.open(p, 'rt')); assert D.shape[1] == 23, D.shape
        z, m1, m2, a1, a2, al, be, ga, psi, afin, mfin, W = D[:, 0], D[:, 1], D[:, 2], D[:, 3], D[:, 4], D[:, 5], D[:, 6], D[:, 7], D[:, 8], D[:, 9], D[:, 10], D[:, 22]
        assert np.median(np.abs(np.cos(al) - (np.cos(be)*np.cos(ga) + np.sin(be)*np.sin(ga)*np.cos(psi)))) < 1e-4, 'column convention (alpha, beta, gamma, psi) not as in the readme'
        chi = np.asarray(nr.bbh_final_spin_precessing_HBR2016(m1, m2, a1, a2, be, ga, psi), float)
        rate = 4*np.pi*C_MPC_YR*W*np.interp(z, zg, DMg)**2
        def wq(x, qs=(0.05, 0.5, 0.95)): o = np.argsort(x); c = np.cumsum(rate[o]); return [float(x[o][min(np.searchsorted(c, q*c[-1]), len(x) - 1)]) for q in qs]
        d = np.abs(chi - afin); mt = m1 + m2; q = np.minimum(m1, m2)/np.maximum(m1, m2)
        info = dict(md5_bz2=md5(p), bytes_bz2=os.path.getsize(p), n_entries=int(len(z)), mergers_per_yr=float(rate.sum()), z=wq(z), M_tot=wq(mt), q=wq(q), chi_f_HBR=wq(chi), a_fin=wq(afin),
                    hbr_minus_afin=dict(median_abs=float(np.median(d)), p95_abs=float(np.percentile(d, 95)), max_abs=float(d.max())), m_fin_over_Mtot=wq(mfin/mt))
        np.savez_compressed(os.path.join(OUT, m + '.npz'), z=z.astype(np.float32), m1=m1.astype(np.float32), m2=m2.astype(np.float32), m_fin=mfin.astype(np.float32), a_fin=afin.astype(np.float32),
                            chi_f=chi.astype(np.float32), rate_per_yr=rate, source_file=m + '.dat.bz2', source_md5=info['md5_bz2'], source_url=URL)
        cs[m] = info; json.dump(cs, open(os.path.join(OUT, 'CHECKSUMS.json'), 'w'), indent=1)
        print(f"{m}: {info['n_entries']} entries, {info['mergers_per_yr']:.1f} mergers/yr, z {info['z']}, chi_f {info['chi_f_HBR']}, |HBR - a_fin| median {info['hbr_minus_afin']['median_abs']:.4f}", flush=True)
if __name__ == '__main__':
    mode = sys.argv[1]; models = sys.argv[2:] or ['HS-nod-SN-high-accr']
    if models == ['all']: models = ALL
    {'fetch': fetch, 'prepare': prepare}[mode](models)
