# Numerical checks quoted in the paper

Stand-alone scripts that read only the stored run products. Run them from `code/` (for example `python checks/hl_network_check.py`); set `ECHO_PROJECT` if the folder has been moved. Abbreviations as in Table XIV of the paper.

| script | what it computes | where it is used |
|---|---|---|
| TDS `check_td_solver.py` | Gaussian packet in the 1+1 evolution at two resolutions: time-domain greybody factors and the free-ringing fit | Appendix E |
| HLN `hl_network_check.py` | Hanford–Livingston network response of `echo_common.py` against `pycbc.detector` (antenna patterns, optimal network factor W, orientation average); writes `evidence/hl_network.json` | Appendix D |
| ZPP `zero_phase_precursor.py` | fraction of the zero-phase survivor (integral of \|dh/du\|²) before the merger peak, before −2 r_*(r_eq) of the hole before absorption and before the echo time; tortoise wavelength of the band against the cavity depth; writes `evidence/zero_phase_precursor.json` | Appendix G |
| PFC `progenitor_fold_check.py` | all roots χ_i of the mapping to the hole before absorption for the generic templates, and a scan of χ_f in steps of 0.0025 (three roots near χ_f = 0.81; the adopted root is the one nearest to χ_f); writes `evidence/progenitor_fold.json` | Table VII |
| STC `spin_transition_check.py` | single-reflection SNR and median re-formed gain of each template between 0.78 and 0.84 against interpolation between its neighbours; writes `evidence/spin_transition_templates.json` | Sec. VI |
| CMR `coherent_modes.py` | incoherent against coherent reconstruction of the cavity modes and its residual; writes `evidence/coherent_modes.json` (`V0`) and `evidence/coherent_modes_I0.json` (`I0`) | Sec. V |
| RGP `reformed_gain_phase_check.py` | cavity-mode spacing in units of k_c, lobes of the survivor spectrum and re-formed gain against the reflectivity phase for both reference sources (why the gain of the GW231123-like source can fall below one); writes `evidence/reformed_gain_phase.json` | Sec. V |

`evidence/gwtc5_default_bbh_check.json` and `evidence/gwtc4_default_bbh_check.json` are written by EGH (`../extract_gwtc_hyper.py`): the implementation of the LVK Default BBH model (`gwtc_bbh_model.py`) against the differential merger rates stored in the LVK result files.

All files in `evidence/` that are read by `fill_v5.py` are inserted into the paper from there.
