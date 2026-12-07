# echo-backreaction

Codes and data for the paper

> J. Abedi, *The window that survives: detectability of gravitational-wave echoes after horizon backreaction*, [arXiv:2611.41157](https://arxiv.org/abs/2611.41157) (2026).

The paper asks what echo signal survives if the backreacted geometry of a merger remnant lets through only a narrow band of frequencies around the superradiant threshold, |ω − mΩ_H| ≲ k_c, with k_c = π/L* set by the tortoise thickness L* between a Planck-distance Boltzmann surface and the equal-area sphere of the backreacted hole. This repository holds everything needed to reproduce the figures, tables and numbers of the arXiv version, and nothing else:

* the simulation code (ingoing ringdown packet → Teukolsky barrier data → first reflection → backreaction filter → re-formed surface → SNRs in eleven detectors → expected numbers from astrophysical populations),
* the outputs of every run used in the paper, so that all figures and tables can be remade without repeating the simulations,
* the input catalogues (or the scripts that download them),
* the paper source: a template with a marker for every number (`paper/echo_article_v5_template.tex`), the script that fills it from the run outputs, the figures and the compiled PDF.

## Video

A short explainer of the paper (YouTube):

[![Can black holes echo? Video explainer of arXiv:2611.41157](https://img.youtube.com/vi/5_DzBvW3aoQ/hqdefault.jpg)](https://www.youtube.com/watch?v=5_DzBvW3aoQ)

If you use these codes or data, please cite the paper and this repository:

```bibtex
@article{Abedi:2026uom,
    author = "Abedi, Jahed",
    title = "{The window that survives: detectability of gravitational-wave echoes after horizon backreaction}",
    eprint = "2611.41157",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "11",
    year = "2026"
}

@misc{EchoRepo,
  author       = {Abedi, Jahed},
  title        = {echo-backreaction: codes and data for ``The window that survives: detectability of gravitational-wave echoes after horizon backreaction''},
  year         = {2026},
  howpublished = {GitHub repository, \url{https://github.com/jahedabedi/echo-backreaction}}
}
```

## Contents

| path | content |
|---|---|
| `code/` | all Python scripts (tables below); `code/checks/` the numerical checks quoted in the paper and their output files (`code/checks/README.md`); `code/net_normalisation/` the measured H1/L1 noise spectra at GW231123 and the outputs of **NNG** (Sec. VI) |
| `runs/` | outputs of the pipeline runs (see "Runs") |
| `populations/` | Klein et al. (2016) massive-BH catalogues (`klein16/`, with SHA-256 checksums), the PTA-calibrated catalogue HS-nod-SN-high-accr of Barausse et al. (2023) in compact form (`barausse23/`), posterior samples of the LVK Default BBH population model (`gwtc5/`, `gwtc4/`), confident LVK events from GWOSC (`gwtc/`) |
| `paper/` | `echo_article_v5_template.tex` (edit this), `echo_article_v5.tex` (generated), `echo_article_v5.bib`, `echo_article_v5.bbl`, `figures/`, `echo_article_v5.pdf`, `echo_article_v5_numbers.json` (every number inserted into the text) |
| `build_v5.sh` | rebuilds every figure, table and number of the paper from the stored runs, then the PDF |
| `run_full_pipeline.sh`, `run_variant.sh`, `resume_variant.sh`, `run_convergence.sh`, `run_greybody_tests.sh` | drivers for new simulations |
| `HOW_TO_USE.md` | detailed instructions: installation, stages of the pipeline, how to remake each figure and table, conventions |
| `environment.yml` | tested Python environment (pinned versions) |
| `LICENSE` | MIT licence of the code, and what it does not cover |

## Requirements

Python 3.11 and NumPy 2.0 or later (the codes call `np.trapezoid`). `environment.yml` pins the versions with which the stored results were produced: numpy 2.3.5, scipy 1.16.3, matplotlib 3.11.2, sympy 1.14.0, h5py 3.16.0, astropy 8.0.2, numba 0.68.1, qnm 0.4.4, pycbc 2.11.0, lalsuite 7.26.16 (lal 7.7.1, lalsimulation 6.2.1, lalinference 4.1.10) and requests. The multipole study of Sec. VII also needs `gwsurrogate` with the NRHybSur3dq8 model. LaTeX: REVTeX 4.2 (`latexmk` or `tectonic`).

```bash
conda env create -f environment.yml
conda activate gwecho
```

## Reproducing the paper

```bash
./build_v5.sh          # figures, tables, numbers and PDF from the stored runs (about 1.5 h on 12 cores, mostly the population counts)
```

The shell drivers are stored with the executable bit; if your download has lost it, use `bash build_v5.sh` (or `chmod +x *.sh`).

`build_v5.sh` runs the scripts in order (see `HOW_TO_USE.md`, Sec. 3). The comparison of all models of Barausse et al. (2023) (Appendix H) needs the full release, which is not stored here because of its size: `cd code && python prepare_barausse23.py fetch all && python prepare_barausse23.py prepare all` downloads it (2 GB, with MD5 checks) and writes the compact catalogues. New simulations: `./run_full_pipeline.sh`, and `cd code && python launch_batch.py A` (then `I`, `M`, `B`; about 20 min per run on 9 cores). The launcher changes to its own directory, so it can also be called from elsewhere.

## Mass convention

`M_f` is the detector-frame (redshifted) remnant mass and `M_f^src = M_f/(1+z)` the source-frame mass. Every step of the calculation uses `M_f`: the waveform, the Kerr quantities (r_±, Ω_H, T_H, tortoise coordinate, k), the Boltzmann reflectivity, the backreaction and the Planck-distance surface, Δt_echo ≃ 4 M_f (1 + 1/sqrt(1 − χ_f²)) ln(M_f/l_p) (detector-frame mass in the prefactor and in the logarithm). The source-frame mass is used only to specify sources and populations (catalogue masses are source-frame and are multiplied by 1+z before any calculation). Switch: `echo_common.WALL_FRAME` (environment variable `ECHO_WALL_FRAME=source` puts the source-frame mass in the logarithm instead, for comparison only).

Reference sources: both are specified by source-frame masses and redshift, and every calculation uses the detector-frame masses. GW150914-like: 36 + 29 Msun at z = 0.09, D_L = 410 Mpc, detector-frame 39.24 + 31.61 Msun, M_f = 67.21 Msun (M_f^src = 61.66 Msun); it is the default source of `kerr_echo_pipeline.py` (no `--source`; `--redshift` defaults to 0.09 then). GW231123-like: 137 + 103 Msun at z = 0.39, D_L = 2.2 Gpc, M_f = 311 Msun (M_f^src = 224 Msun); `--source 137 103 0.5684 0.5053 2200 --redshift 0.39`. With `--source` and no `--redshift` the masses are taken as detector-frame masses (generic templates). The reference mass of the SNR tables is 67 Msun. Scripts take the absolute strain scale from the source of the run (`echo_common.source_peak_strain`).

## Codes

The paper refers to the codes by the abbreviations below (Table XIV of the paper, from arXiv version 2 on). All are in `code/`.

| name | file | what it computes (where it is used in the paper) |
|---|---|---|
| **Pipeline and shared library** | | |
| KEP | `kerr_echo_pipeline.py` | time window and ingoing packet, 1+1 Teukolsky evolution and leak scan, exact barrier data, first reflection and echo spectra; hole before absorption [Eq. (7)] (Secs. II, III; Appendices A, E; Tables VII, XI) |
| LBT | `launch_batch.py` | runs **KEP** for every run of the paper (`A`: V0, GW231123 and the spin templates; `M`: the templates at χ_f = 0.727, 0.795, 0.81, 0.825, 0.84; `I`: I0, IG; `B`: convergence and window variants) |
| EC | `echo_common.py` | equal-area mapping, k_c, backreaction filters, hole before absorption, noise curves, Hanford–Livingston network response, SNRs (all sections) |
| BRD | `backreaction_detectability.py` | survivor and its SNRs in all detectors against remnant mass (Sec. VI) |
| **Survivor, dip and re-formed surface** | | |
| BDF | `backreaction_dip_figures.py` | Figs. 3, 5, 7; dip depth, hump separation, x1 (Sec. IV) |
| SCF | `schematic_filter.py` | Fig. 2 |
| IEF | `imr_echo_figure.py` | Fig. 1 |
| MCF | `metric_choice_figure.py` | Fig. 4 |
| ARC | `arrival_reflection_check.py` | reflection on the hole found at arrival (Sec. III); uses **ABT** (`absorption_trajectory.py`) |
| RFC | `reformed_cavity.py` | re-formed gain G(M, χ_f, φ0) and stability index (Sec. V, Fig. 6) |
| CMS | `cavity_modes.py` | cavity (ergoregion) modes of the echo transfer function (Sec. V); **MMQ** (`maggio_modes_quick.py`) compares them with Maggio et al. (2019) |
| CMR | `checks/coherent_modes.py` | coherent reconstruction of the cavity modes and its residual (Sec. V) |
| RGP | `checks/reformed_gain_phase_check.py` | re-formed gain against the reflectivity phase; why the gain of the GW231123-like source can fall below one (Sec. V) |
| **Detectability and populations** | | |
| SNG | `snr_gw231123.py` | ground-detector SNRs of the two reference sources (Table I) |
| NNG | `net_normalisation_gw231123.py` | GW231123-like echo with the net-energy normalisation (Sec. VI); **GEP** (`net_normalisation/gwosc_event_psd.py`) the H1/L1 noise spectra measured at the event |
| RBC | `robustness_checks.py` | Tables II, XII, Fig. 16 |
| WFP | `waterfall_plot.py` | SNR-8 reach (Table III) |
| POP | `population_rates.py` | expected numbers at a common Boltzmann reflectivity phase, loudest expected signal, Fig. 8, Tables IV, V, XIII; run for all scenarios by **RRP** (`run_reformed_populations.py`) |
| GBM | `gwtc_bbh_model.py` | Default BBH population model of GWTC-5.0 and GWTC-4.0 from the released posterior samples, which **EGH** (`extract_gwtc_hyper.py`) reads from the LVK result files downloaded by **FTM** (`fetch_tar_member.py`) |
| PB23 | `prepare_barausse23.py` | weighted catalogues of Barausse et al. (2023) |
| FK16 | `fetch_klein16.py` | catalogues of Klein et al. (2016) from the GWToolbox data |
| GWW | `gwtc_waterfall.py` | confident LVK binaries (Fig. 9) |
| **Multipoles, numerical checks and text** | | |
| RMD | `run_modes.py` | single-mode pipeline runs (Sec. VII) on the single-mode waveforms of **MKM** (`make_modes.py`); **MSV** (`modes_survivor.py`) and **MFG** (`modes_figure.py`) give Table VI and Fig. 10 from the mode factors of **MFA** (`modes_factors.py`) |
| WSE | `window_sensitivity.py` | Table IX, Fig. 11; **WCO** (`window_comparison.py`) Fig. 12 |
| PSV | `psd_validation.py` | noise curves (Appendix D) |
| MKF | `make_figures.py` | Figs. 14, 15 |
| CVT | `convergence_table.py` | Table XI; **GTT** (`greybody_td_test.py`) the time-domain greybody factors (Appendix E) |
| IPC | `inband_phase_checks.py` | in-band phase of the reflectivity, absorption time (Appendix G) |
| TDS | `checks/check_td_solver.py` | free ringing of the evolution (Appendix E) |
| HLN | `checks/hl_network_check.py` | network response against `pycbc.detector` (Appendix D) |
| ZPP | `checks/zero_phase_precursor.py` | part of the zero-phase survivor before the echo time (Appendix G) |
| PFC | `checks/progenitor_fold_check.py` | roots of the mapping to the hole before absorption (Table VII); **STC** (`checks/spin_transition_check.py`) the spin interpolation (Sec. VI) |
| FIL | `fill_v5.py` | inserts every number and table of the paper from the run outputs; **SUM** (`summarize_numbers.py`) prints a summary |


## Runs

A run is one complete calculation with **KEP** for one source and one background (folder `runs/<name>`: `params.json`, `params_for_backreaction.json`, `echo_spectra.npz`, `reformed_cavity.json`, logs and figures).

| run | content |
|---|---|
| `V0` | GW150914-like source (source-frame 36 + 29 Msun at z = 0.09, 410 Mpc; detector-frame 39.24 + 31.61 Msun), evaluated on the remnant (default) |
| `GW231123` | GW231123-like source (137 + 103 Msun, z = 0.39), evaluated on the remnant (default) |
| `I0`, `IG` | the same two sources evaluated on the hole before absorption (bracket of Sec. III) |
| `T_chi0p40` ... `T_chi0p95` | generic spin templates (65 Msun, mass ratio 0.8, equal aligned spins) at χ_f = 0.40, 0.55, 0.65, 0.727, 0.78, 0.795, 0.81, 0.825, 0.84, 0.90, 0.955 for the population counts |
| `V1`–`V5`, `V7`, `V8_lamthr` | convergence and eigenvalue tests (Table XI) |
| `W_*` | other post-merger time windows (Table IX) |
| `modes/` | single-mode runs of NRHybSur3dq8 (Sec. VII) |
| `greybody_td/`, `psd_validation/` | time-domain greybody test and noise-curve validation |

## External data

* Klein et al., Phys. Rev. D 93, 024003 (2016): massive-BH catalogues as distributed with the GWToolbox supporting data (`code/fetch_klein16.py`).
* Barausse et al. (2023): catalogues of the semi-analytic model after the PTA calibration (`code/prepare_barausse23.py`).
* LVK, GWTC-5.0 and GWTC-4.0 population analyses: posterior samples of the Default BBH model (`code/extract_gwtc_hyper.py`, `code/gwtc_bbh_model.py`).
* Gravitational Wave Open Science Center: parameters of the confident events (`populations/gwtc/confident_bbh.json`) and the H1/L1 noise spectra at GW231123 (`code/net_normalisation/psd_*_GW231123.txt`).
* LIGO Document T2000012: tabulated "O4 high" noise curve (`code/aLIGO_O4_high_asd.txt`).

Please cite the original publications when you use these data. They remain under the terms of their sources and are not covered by the licence of the code.

## Licence

The software of this repository (the Python codes in `code/`, the shell drivers and the outputs they generate in `runs/`) is released under the MIT licence, see `LICENSE`. The manuscript in `paper/` (text, figures, bibliography) is copyright of the author and is not covered by that licence. The external data listed above are redistributed only so that the results can be reproduced.
