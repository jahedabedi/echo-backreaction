#!/usr/bin/env python
"""Extract what population_rates.py needs from an LVK popsummary result file of the Default BBH model (GWTC-5.0: Zenodo 10.5281/zenodo.20292639,
member gwtc5_updated_default_mmax_..._popsummary_result.h5 of popsummary_files.tar.gz; GWTC-4.0: the file in GWTC-4.0-aux.tar.gz) and validate
gwtc_bbh_model.py against the differential rates stored in the file.
  python extract_gwtc_hyper.py RESULT.h5 OUT.npz [OUT_check.json]
OUT.npz: hyperposterior samples of the model parameters (all samples).  The check compares dR/dm1 and dR/dq at z = 0 of gwtc_bbh_model.py with
posterior/rates_on_grids (which are stored at z = 0) for 60 samples, and lists the heaviest events (population-informed primary mass)."""
import sys, os, json, hashlib
import numpy as np, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gwtc_bbh_model as gm
src, out = sys.argv[1], sys.argv[2]; chk = sys.argv[3] if len(sys.argv) > 3 else None
f = h5py.File(src, 'r'); dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
names = dec(f.attrs['hyperparameters']); S = f['posterior/hyperparameter_samples'][:]; hp = {k: S[:, names.index(k)] for k in gm.KEYS}
md5 = hashlib.md5(); 
with open(src, 'rb') as fh:
    for blk in iter(lambda: fh.read(1 << 22), b''): md5.update(blk)
np.savez_compressed(out, **hp, source_file=os.path.basename(src), source_md5=md5.hexdigest(), n_events=len(dec(f.attrs['events'])))
print('wrote', out, S.shape, 'events', len(dec(f.attrs['events'])))
if chk:
    g = f['posterior/rates_on_grids']; res = {}; rng = np.random.default_rng(1); idx = rng.choice(S.shape[0], 60, replace=False)
    m1 = g['mass_1/positions'][0]; q = g['mass_ratio/positions'][0]; qf = np.linspace(1e-3, 1, 2000)
    R1 = g['mass_1/rates'][:]; Rq = g['mass_ratio/rates'][:]
    m1f = np.geomspace(2.0, 300.0, 6000); dev1, devq, rz = [], [], []
    for i in idx:
        h = gm.sample(hp, i); p1 = gm.p_m1(m1f, h); mine = gm.rate_at(0.0, h)*np.interp(m1, m1f, p1); ref = R1[i]
        ok = (ref > 1e-6*ref.max()) & (m1 > h['mlow_1'] + h['delta_m_1']) & (m1 < 0.98*h['mmax']); dev1.append(float(np.max(np.abs(mine[ok]/ref[ok] - 1)))); rz.append(float(np.median(mine[ok]/ref[ok])))
        pq = (gm.p_m1(m1f, h)[:, None]*gm.p_q_given_m1(m1f, qf, h)*gm._trapw(m1f)[:, None]).sum(0); mineq = gm.rate_at(0.0, h)*np.interp(q, qf, pq); refq = Rq[i]
        okq = (q > 0.15) & (refq > 1e-6*refq.max()); devq.append(float(np.max(np.abs(mineq[okq]/refq[okq] - 1))))
    res['dRdm1_max_rel_dev'] = dict(median=float(np.median(dev1)), max=float(np.max(dev1))); res['dRdq_max_rel_dev'] = dict(median=float(np.median(devq)), max=float(np.max(devq)))
    res['median_ratio_mine_over_file'] = dict(min=float(np.min(rz)), max=float(np.max(rz)))
    R02 = np.array([gm.rate_at(0.2, gm.sample(hp, i)) for i in range(S.shape[0])]); res['R_z0p2'] = [float(x) for x in np.percentile(R02, [5, 50, 95])]; res['R_z0'] = [float(x) for x in np.percentile(hp['rate'], [5, 50, 95])]
    res['kappa'] = [float(x) for x in np.percentile(hp['lamb'], [5, 50, 95])]
    ev = dec(f.attrs['events']); par = dec(f.attrs['event_parameters']); E = f['posterior/reweighted_event_samples']; j1 = par.index('mass_1'); jq = par.index('mass_ratio')
    rows = []
    for k, name in enumerate(ev):
        a = E[k, 0, :, j1]; b = a*E[k, 0, :, jq]; rows.append(dict(event=name, m1=[float(x) for x in np.percentile(a, [5, 50, 95])], m2_median=float(np.median(b)), mtot_median=float(np.median(a + b)), p_m1_gt_100=float(np.mean(a > 100))))
    rows.sort(key=lambda r: -r['m1'][1]); res['heaviest_events'] = rows[:8]; res['n_events_m1_median_gt_100'] = int(sum(r['m1'][1] > 100 for r in rows)); res['n_events_m1_median_gt_80'] = int(sum(r['m1'][1] > 80 for r in rows))
    res['n_events'] = len(ev); json.dump(res, open(chk, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'heaviest_events'})); [print(r['event'], [round(x, 1) for x in r['m1']], round(r['m2_median'], 1), round(r['p_m1_gt_100'], 3)) for r in rows[:6]]
