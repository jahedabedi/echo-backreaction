# Net-energy normalisation for the GW231123-like source (Sec. VI)

Question: what is the echo SNR of GW231123 in the LIGO Hanford–Livingston network at its observing-run sensitivity if the ingoing packet is normalised by its *net* instead of its *gross* absorbed energy?

The IMR remnant (M_f, χ_f) is the hole after the absorption; the hole that absorbs the packet is (M_i, χ_i), with M_i + E_in = M_f and J_i + ΔJ = J_f, and the fluxes are evaluated on (M_i, χ_i) (`echo_common.progenitor`).

Produced by NNG from `code/`:

```bash
python net_normalisation_gw231123.py > net_normalisation/net_normalisation_gw231123.log
```

which writes `net_normalisation_gw231123.json` (read by `fill_v5.py`) and `net_normalisation_gw231123.csv` in this folder.

Results:

* Gross normalisation (paper default): χ_i = 0.919, M_i = 1.0266 M_f, net/gross on the absorbing hole = −0.986 (the packet is superradiant on it). Re-formed surface, median φ0: 0.40 (projected O4), 0.31 (noise measured at the event); scaled to the observed network SNR 20.7: 0.097 and 0.104.
* Net normalisation with net energy = E_RD: no hole before absorption exists (no hole can absorb a net energy E_RD from this packet and end at χ_f = 0.84).
* Largest net energy that has a hole before absorption: 0.34% of E_RD (χ_i = 0.841, net/gross 0.069, gross flux 0.13% of M_f, packet amplitude ×0.26 of the default, k_c = 6.14×10⁻³/M_f). Re-formed surface: 0.14 (projected O4), 0.10 (measured noise); scaled 0.033 and 0.035.
* Gross normalisation evaluated on the hole before absorption (run `IG`): 0.32 (projected O4), 0.26 (measured noise).

With either normalisation the echo stays far below the threshold of the O4 network.

Files: `psd_H1_GW231123.txt`, `psd_L1_GW231123.txt` (amplitude spectral densities around the event) and `psd_info.json`, obtained with `gwosc_event_psd.py` from the GWOSC O4a strain data (run it from this folder; it downloads the two 4096-s strain files into `gwosc/`).
